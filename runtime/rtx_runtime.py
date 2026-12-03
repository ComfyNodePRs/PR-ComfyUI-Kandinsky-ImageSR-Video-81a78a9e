"""Reuse compatible local RTX runtimes or explicitly selected private overlays."""
import contextlib
import importlib
import importlib.util
import importlib.machinery
import importlib.metadata
import sysconfig
import os
from pathlib import Path
import subprocess
import sys
import time
import json

VERSION = '1.7.1.116'
WORKER = Path(__file__).with_name('rtx_worker.py')


def inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, TypeError, OSError):
        return False


def discover(models_dir, override=None):
    root = Path(override or os.environ.get('KANDINSKY_RTX_ROOT') or os.environ.get('KANDINSKY_SHARP_RTX_ROOT') or Path(models_dir)/'sharp'/'tensorrt').expanduser().resolve()
    site = root/'isolated_python'/'Lib'/'site-packages'
    if not (site/'tensorrt_rtx').is_dir() and not (site/'tensorrt_rtx.py').is_file():
        if not (override or os.environ.get('KANDINSKY_RTX_ROOT') or os.environ.get('KANDINSKY_SHARP_RTX_ROOT')):
            try:
                spec=importlib.util.find_spec('tensorrt_rtx')
                if spec and spec.origin:
                    origin=Path(spec.origin).resolve()
                    return (origin.parent.parent if origin.name=='__init__.py' else origin.parent)
            except (ImportError,ValueError,OSError):pass
        raise RuntimeError(f'Compatible local TensorRT-RTX binding not found at {site} or in current Python')
    return site.resolve()


def _rtx_name(name):
    name=name.lower().replace('-', '_').replace('.', '_')
    return name=='tensorrt_rtx' or name.startswith('tensorrt_rtx_')


class RuntimeFinder:
    """Expose only RTX package roots, not the donor environment's dependencies."""
    def __init__(self,site):self.site=site
    def find_spec(self,fullname,path=None,target=None):
        if path is None and _rtx_name(fullname) and '.' not in fullname:
            return importlib.machinery.PathFinder.find_spec(fullname,[self.site],target)
        return None
    def find_distributions(self,context=None):
        name=getattr(context,'name',None)
        if name and _rtx_name(name):
            return importlib.metadata.MetadataPathFinder.find_distributions(
                context=importlib.metadata.DistributionFinder.Context(name=name,path=[self.site]))
        return iter(())


def _shared_site(site):
    paths=sysconfig.get_paths()
    return any(Path(site).resolve()==Path(paths[k]).resolve() for k in ('purelib','platlib') if paths.get(k))


@contextlib.contextmanager
def runtime_scope(site):
    """In production children, selectively resolve RTX imports and metadata.

    Never prepend another application's complete site-packages. The legacy
    non-isolated diagnostic path retains its original append-only behavior.
    """
    site = str(Path(site).resolve())
    isolated=os.environ.get('KANDINSKY_ISOLATED_RTX')=='1'
    added=not isolated and site not in sys.path
    removed=[]
    finder=None
    handles=[]
    old_bytecode=sys.dont_write_bytecode
    if isolated:
        # Also mask a donor path inherited from the parent, unless it is the
        # actual interpreter's own site-packages. Restore it on exit.
        if not _shared_site(site):
            for i,p in reversed(list(enumerate(sys.path))):
                if p and Path(p).resolve()==Path(site):
                    removed.append((i,p))
                    sys.path.pop(i)
        finder=RuntimeFinder(site)
        sys.meta_path.insert(0,finder)
    elif added:sys.path.append(site)
    sys.dont_write_bytecode=True
    try:
        if os.name=='nt' and isolated and (Path(site)/'_kandinsky_private_manifest.json').is_file():
            for directory in sorted({p.parent for p in Path(site).rglob('*.dll')}):
                handles.append(os.add_dll_directory(str(directory)))
        yield
    finally:
        for handle in reversed(handles):handle.close()
        sys.dont_write_bytecode=old_bytecode
        if finder is not None and finder in sys.meta_path:sys.meta_path.remove(finder)
        for i,p in sorted(removed):sys.path.insert(i,p)
        if added and site in sys.path:sys.path.remove(site)


def load_runtime(site):
    # Check resolution before loading native code, not after importing a
    # competing installed runtime. Existing matching SHARP module is allowed.
    with runtime_scope(site):
        name='tensorrt_rtx'
        # NVIDIA's split binary wheels may expose the binding directly.
        # Only permit this alias for our private, hash-verified overlay.
        if os.environ.get('KANDINSKY_ISOLATED_RTX')=='1' and (Path(site)/'_kandinsky_private_manifest.json').is_file():
            if not (Path(site)/'tensorrt_rtx').exists() and not (Path(site)/'tensorrt_rtx.py').exists():
                for candidate in ('tensorrt_rtx_bindings','tensorrt_rtx_cu13_bindings'):
                    if (Path(site)/candidate).exists():
                        name=candidate
                        break
        existing = sys.modules.get(name)
        spec = getattr(existing, '__spec__', None) if existing is not None else importlib.util.find_spec(name)
        origin = getattr(existing, '__file__', None) if existing is not None else getattr(spec, 'origin', None)
        if not inside(origin, site):
            raise RuntimeError(f'Refusing unselected TensorRT-RTX origin: {origin}')
        trt = importlib.import_module(name)
        if str(getattr(trt, '__version__', None)) != VERSION:
            raise RuntimeError(f'Refusing runtime version {getattr(trt, "__version__", None)}; Kandinsky requires {VERSION}')
        if not inside(trt.__file__, site): raise RuntimeError('Runtime origin changed during import')
        return trt


# Optional focused benchmark wall budget. Nested VAE builder children inherit it
# through the calling Python context, not through system configuration.
from contextvars import ContextVar
BENCHMARK_DEADLINE=ContextVar('kandinsky_benchmark_deadline',default=None)

def remaining_seconds():
    deadline=BENCHMARK_DEADLINE.get()
    return float('inf') if deadline is None else max(0.,deadline-time.monotonic())

def child(site, device, action, *args, timeout=900, interrupt=None, allocator=None, isolated=False):
    """Bounded subprocess; terminate on cancellation/timeout, capture native exit."""
    timeout=min(float(timeout),remaining_seconds())
    if timeout<1:raise TimeoutError('RTX benchmark wall budget exhausted')
    cmd = [sys.executable, '-B', str(WORKER), str(site), str(device), action, *map(str,args)]
    started = time.monotonic()
    env=os.environ.copy() if isolated else None
    if isolated:env['KANDINSKY_ISOLATED_RTX']='1'
    if allocator is not None:
        if allocator not in ('native','cudaMallocAsync'):raise ValueError('Unsupported child allocator')
        env=env or os.environ.copy()
        for key in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'):env[key]='backend:'+allocator
    timed_out=False
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as proc:
        try:
            while True:
                if interrupt: interrupt()
                if time.monotonic()-started > timeout: raise TimeoutError(f'RTX {action} exceeded {timeout}s')
                try:
                    output,_ = proc.communicate(timeout=1)
                    break
                except subprocess.TimeoutExpired: pass
        except TimeoutError:
            proc.kill()
            output,_=proc.communicate()
            if action not in ('native-video','validate-vae','build','vae-conv-layout','sage-real-probe','gemm-frontier','vae-kernel-frontier','sage-segmented-smoke','sparse058-smoke','sparse058-trt','winograd058','sparse059','winograd059'):raise
            timed_out=True
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
    result = {'action':action,'returncode':proc.returncode,'wall_s':time.monotonic()-started,'log_tail':output[-6000:],'timed_out':timed_out}
    if action=='sage-real-probe':
        result['sage_diagnostics']=[line[:24000] for line in output.splitlines() if line.startswith('SAGE_FRONTIER_DIAGNOSTIC ')][-12:]
    if action=='gemm-frontier':
        result['gemm_diagnostics']=[line[:12000] for line in output.splitlines() if line.startswith('GEMM_FRONTIER_DIAGNOSTIC ')][-8:]
    if action=='sparse058-trt':
        result['sparse_diagnostics']=[line[:30000] for line in output.splitlines() if line.startswith('ALGORITHM058_DIAGNOSTIC ')][-8:]
        result['builder_sparse_messages']=[line[:1000] for line in output.splitlines() if '(Sparsity)' in line or 'sparse tactic' in line.lower()][-40:]
    if action in ('sparse059','winograd059'):
        result['algorithm059_diagnostics']=[line[:24000] for line in output.splitlines() if line.startswith('ALGORITHM059_DIAGNOSTIC ')][-12:]
    if action=='native-video':
        result['fp4_codec_diagnostics']=[line[:18000] for line in output.splitlines() if line.startswith(('FP4_CODEC_DIAGNOSTIC ','FP4_LAYOUT_PROBE ','FP4_CODEC_SELECTED '))][-20:]
    for line in reversed(output.splitlines()):
        if line.startswith('KANDINSKY_RTX_RESULT '):
            try: result.update(json.loads(line.split(' ',1)[1]))
            except ValueError: pass
            break
    result['ok'] = proc.returncode == 0 and result.get('status') == 'ok'
    return result


def capability(models_dir, device, interrupt=None, site_override=None):
    result={'present':False,'onnx_present':importlib.util.find_spec('onnx') is not None,'required_version':VERSION,'install_attempted':False}
    try:
        site=Path(site_override) if site_override else discover(models_dir)
        result['site']=str(site)
    except (OSError,RuntimeError) as e:
        result['error']=str(e)
        return result
    if not result['onnx_present']:
        result['error']='ONNX not installed in ComfyUI Python; no automatic installation'
        return result
    # Do not load the parent native library until the exact interpreter and GPU
    # have passed a real native execution in a disposable child process.
    try: probe=child(site,device,'probe',timeout=180,interrupt=interrupt)
    except (OSError,TimeoutError) as e:
        result['error']=str(e)
        return result
    result['probe']=probe
    result['present']=probe['ok']
    if not probe['ok']:result['error']='Child runtime probe failed; parent native import not attempted'
    return result
