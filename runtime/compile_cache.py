"""Local, scoped compiler cache experiment. Never changes production inference.
No cache binaries are included in a report or loaded from downloaded archives.
"""
import contextlib
import hashlib
import json
import os
import platform
import sys
import uuid
from pathlib import Path
import torch
from .execution import Unavailable

PROCESS_TOKEN=uuid.uuid4().hex


def namespace(device,cap):
    # Partition by runtime/hardware/code. Inductor itself keys graph/shape/options.
    source=Path(__file__).parent
    identity={'torch':str(torch.__version__),'cuda':str(torch.version.cuda),'python':platform.python_version(),
              'platform':sys.platform,'gpu':torch.cuda.get_device_name(device),'compute_capability':list(torch.cuda.get_device_capability(device)),
              'triton':cap['triton']['version'],'schema':1,
              'source':{n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ('standalone.py','execution.py','compile_cache.py')}}
    # Reuse the previous namespace only for the exact AST-verified formatting release.
    try:
        migration=json.loads((source/'runtime_data'/'registry_format_cache_identity.json').read_text(encoding='utf-8'))
        if identity['source']==migration['current']:
            identity['source']=migration['previous']
    except (OSError, ValueError, KeyError, TypeError):
        pass
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    return key,identity


def counters():
    from torch._dynamo.utils import counters as all_counters
    # Counter keys vary across PyTorch releases; preserve all numeric Inductor counters.
    return {str(k):int(v) for k,v in all_counters.get('inductor',{}).items() if isinstance(v,int)}


def delta(before,after):
    return {k:after.get(k,0)-before.get(k,0) for k in sorted(set(before)|set(after)) if after.get(k,0)!=before.get(k,0)}


def inventory(root,limit=50000):
    count=size=0
    truncated=False
    for base,dirs,files in os.walk(root,followlinks=False):
        for name in files:
            try:
                size+=(Path(base)/name).stat().st_size
                count+=1
            except OSError:continue
            if count>=limit:
                truncated=True
                break
        if truncated:break
    return {'files':count,'bytes':size,'truncated':truncated}


@contextlib.contextmanager
def scoped_cache(root,record):
    from torch._inductor import config
    from torch._inductor.runtime.runtime_utils import cache_dir
    if getattr(config,'force_disable_caches',False):raise Unavailable('Inductor caches explicitly disabled by environment/configuration')
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    triton=root/'triton'
    triton.mkdir(exist_ok=True)
    settings={'TORCHINDUCTOR_CACHE_DIR':str(root),'TRITON_CACHE_DIR':str(triton)}
    old={k:os.environ.get(k) for k in settings}
    before=counters()
    record['inventory_before']=inventory(root)
    try:
        os.environ.update(settings)
        # Local FX graph cache, no remote cache or CUDA Graphs (existing compiler disables latter).
        options={'fx_graph_cache':True}
        for key in ('fx_graph_remote_cache','autotune_remote_cache'):
            if hasattr(config,key):options[key]=False
        with config.patch(options):
            if Path(cache_dir()).resolve()!=root:raise Unavailable('Inductor did not resolve the dedicated cache directory')
            record['config']=dict(options)
            record['resolved_directory_verified']=True
            yield
    finally:
        try:
            record['inductor_counters_delta']=delta(before,counters())
            record['inventory_after']=inventory(root)
        finally:
            for k,val in old.items():
                if val is None:os.environ.pop(k,None)
                else:os.environ[k]=val


def read_previous(root):
    path=Path(root)/'last_success.json'
    try:
        if path.stat().st_size>65536:return None
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict) or value.get('schema')!=1:return None
        return value
    except (OSError,ValueError):return None


def save_success(root,value):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    tmp=root/('last_success-'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(dict(value,schema=1),indent=2),encoding='utf-8')
        os.replace(tmp,root/'last_success.json')
    finally:tmp.unlink(missing_ok=True)


def reuse_evidence(segments):
    """Prove no additional compiler backend invocation in subsequent groups.
    Disk cache hits are separate and require Inductor counters, not merely files.
    """
    if len(segments)<2:return False
    previous=None
    for segment in segments:
        rows=segment['compiler_after_segment']
        state={r['phase']:(r.get('inductor_calls',{}).get('compiled_graphs',0),r.get('inductor_calls',{}).get('executed_graphs',0),r.get('delivered_calls',0)) for r in rows}
        if set(state)!={'encode','decode'} or any(v[0]<1 or v[1]<1 or v[2]<1 for v in state.values()):return False
        if previous and any(state[k][0]!=previous[k][0] or state[k][1]<=previous[k][1] or state[k][2]<=previous[k][2] for k in state):return False
        previous=state
    return True
