"""Hardware-adaptive production sessions; no mid-video backend switching."""
import atexit, inspect, json, math, os, shutil, subprocess, sys, tempfile, time, hashlib
from pathlib import Path
import torch
from . import video as v
from . import compile_cache as cc
from .execution import capabilities
from .rtx_runtime import discover, inside
from .standalone import unload_managed
from .production_geometry import plan,layout,MODES,TILE,native_detail_plan,valid_chunk,native_target_plan,TARGET_POLICIES
from . import hardware
from .execution import RestoreFailure
from . import universal_decoder as ud

MODE='native-graph-fp8-decode-spatial'
ROUTES={'encode':'frontier-encode-pca-strong','decode':'frontier-decode-pca-strong'}
PROFILE='kandinsky_production_profile_v1.json'
PENDING='kandinsky_production_pending_v1.json'
IDLE=180
ACTIVE=None

def diagnostics_enabled():
    return os.environ.get("KANDINSKY_VIDEO_DIAGNOSTICS", "").strip() == "1"

def atomic_json(path,value):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    os.replace(tmp,path)

def stamp(path):
    p=Path(path).resolve()
    s=p.stat()
    if not p.is_file():raise ValueError('Expected local file: '+str(p))
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)

def source_hashes():
    here=Path(__file__).parent
    names=('native_video.py','segmented_sage.py','sage_backend.py','packed_replica.py','transformer_accel.py','quantized.py','pipeline_engine.py','frontier055.py','consolidation.py','production.py','production_worker.py','production_geometry.py','hardware.py','parallel_benchmark.py','rtx_runtime.py','private_runtime.py','setup_worker.py','sage_setup.py','production_controls.py','production_progress.py','spatial.py','lifecycle.py','production_transport.py','setup_progress.py','production_diagnostics.py','runtime_data/precision_policy.json','runtime_data/final_vae_policies.json','runtime_data/frozen_vae_assignments.json','runtime_data/strong_vae_assignments.json','universal_decoder.py','rtx_vae.py','fp8_vae.py','runtime_data/universal_decoder_v1.bin')
    return {n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in names}

def user_dir(folder_paths):
    return Path(folder_paths.get_user_directory()) if callable(getattr(folder_paths,'get_user_directory',None)) else Path(folder_paths.get_output_directory()).parent/'user'

def identity(model,vae,vae_checkpoint,upstream,folder_paths):
    device=torch.device(model.patcher.load_device)
    mod=inspect.getmodule(type(upstream))
    source=inspect.getfile(mod.K)
    checkpoint=mod._resolve(model.name)
    vp=folder_paths.get_full_path('vae',vae_checkpoint)
    if not vp:raise ValueError('VAE checkpoint not found')
    key,env=cc.namespace(device,capabilities())
    return dict(cache_key=key,environment=env,checkpoint=stamp(checkpoint),vae=stamp(vp),source=stamp(source),upstream_node=stamp(inspect.getfile(type(upstream))),vae_wrapper=stamp(inspect.getfile(type(vae))),vae_dtype=str(vae.vae_dtype),precision=str(model.precision),baked=list(model.baked),code=source_hashes())

def validate_options(options):
    if options.get('vae_routes')!=ROUTES or options.get('sage')!='sage3-fused-strided-v' or options.get('segmented_sage') is not True:raise RuntimeError('Exact accepted compounded Sage3 profile unavailable; use legacy node or rerun setup')
    if set(options)!={'vae_routes','sage','sage_site','segmented_sage'}:raise ValueError('Unexpected production options')

def _profile_record(user,model,vae,vae_checkpoint,upstream,folder_paths,site,cache,cfg,options):
    validate_options(options)
    if not cfg.get('wrapper_verified'):raise RuntimeError('Production wrapper validation incomplete')
    if cfg['creativity']!=4:raise ValueError('Production requires creativity 4')
    ident=identity(model,vae,vae_checkpoint,upstream,folder_paths)
    engines={k:stamp(cfg[k]) for k in ROUTES.values()}
    for e in engines.values():
        if not inside(e['path'],user/'kandinsky_rtx_cache'):raise ValueError('Engine outside private cache')
    # Preserve exact locally validated config; no input frames or diagnostic probes.
    config={k:cfg[k] for k in ('tile','big_tile','vae_dtype','out_dtype','intermediate_dtype','wrapper_verified','baked','creativity')}
    config.update({k:e['path'] for k,e in engines.items()})
    config['frontier_options']=dict(options)
    for k in ('decoder_profile','decoder_precision'):
        if k in cfg:config[k]=cfg[k]
    if not inside(options['sage_site'],user/'kandinsky_sage_wheels'):raise ValueError('Sage site outside private cache')
    return dict(schema=1,identity=ident,engines=engines,site=str(Path(site).resolve()),cache=str(Path(cache).resolve()),config=config)

def save_pending(user,model,vae,vae_checkpoint,upstream,folder_paths,site,cache,cfg,options):
    profile=_profile_record(user,model,vae,vae_checkpoint,upstream,folder_paths,site,cache,cfg,options)
    profile['pending']=True
    user.mkdir(parents=True,exist_ok=True)
    atomic_json(user/PENDING,profile)

def publish_profile(user,model,vae,vae_checkpoint,upstream,folder_paths,site,cache,cfg,options,trial):
    if trial.get('status')!='complete' or not trial.get('compiled_graph_count_stable'):raise RuntimeError('Production validation incomplete')
    profile=_profile_record(user,model,vae,vae_checkpoint,upstream,folder_paths,site,cache,cfg,options)
    fps=float(trial['warm_fps_including_preparation'])
    if not math.isfinite(fps) or fps<=0:raise RuntimeError('Invalid production validation throughput')
    profile['warm_fps']=fps
    user.mkdir(parents=True,exist_ok=True)
    if cfg.get('decoder_profile')==ud.PROFILE_SHA256:atomic_json(user/precision_profile(cfg['decoder_precision']),profile)
    atomic_json(user/PROFILE,profile)
    (user/PENDING).unlink(missing_ok=True)
    return str(user/PROFILE)

def precision_profile(precision):return 'kandinsky_production_universal_'+ud.mode_key(precision)+'_v1.json'

def load_profile(user,ident,site,pending=False,precision=None):
    target=user/(PENDING if pending else precision_profile(precision) if precision is not None else PROFILE)
    try:p=json.loads(target.read_text(encoding='utf-8'))
    except (OSError,ValueError) as e:raise RuntimeError('No valid local production profile yet') from e
    if bool(p.get('pending'))!=pending:raise RuntimeError('Unexpected production qualification state')
    migrate=False
    if p.get('schema')!=1 or p.get('site')!=str(Path(site).resolve()):raise RuntimeError('Production profile incompatible with current model/runtime/code; rerun setup')
    if p.get('identity')!=ident:
        old=p.get('identity',{})
        previous=json.loads((Path(__file__).parent/'v075_profile_code_hashes.json').read_text())
        previous076=json.loads((Path(__file__).parent/'v076_profile_code_hashes.json').read_text())
        previous077=json.loads((Path(__file__).parent/'v077_profile_code_hashes.json').read_text())
        previous078=json.loads((Path(__file__).parent/'v078_profile_code_hashes.json').read_text())
        previous078a=json.loads((Path(__file__).parent/'v078a_profile_code_hashes.json').read_text())
        previous078b=json.loads((Path(__file__).parent/'v078b_profile_code_hashes.json').read_text())
        previous078c=json.loads((Path(__file__).parent/'v078c_profile_code_hashes.json').read_text())
        previous078d=json.loads((Path(__file__).parent/'v078d_profile_code_hashes.json').read_text())
        legacy=json.loads((Path(__file__).parent/'v010_legacy_profile_code_hashes.json').read_text())
        migrate=not pending and old.get('code') in (previous,previous076,previous077,previous078,previous078a,previous078b,previous078c,previous078d,*legacy) and 'code' in ident and {k:v for k,v in old.items() if k!='code'}=={k:v for k,v in ident.items() if k!='code'}
        if not migrate:raise RuntimeError('Production profile incompatible with current model/runtime/code; rerun setup')
    cfg=p['config']
    validate_options(cfg['frontier_options'])
    if precision is not None and not ud.matches(cfg,precision):raise RuntimeError('Requested universal decoder not qualified yet')
    if tuple(cfg.get('tile',()))!=(768,1024) or cfg.get('creativity')!=4 or cfg.get('wrapper_verified') is not True or cfg.get('baked')!=ident['baked']:
        raise RuntimeError('Incompatible production geometry or wrapper; rerun setup')
    if set(p['engines'])!=set(ROUTES.values()):raise RuntimeError('Incomplete engine profile')
    for k,e in p['engines'].items():
        if not inside(e['path'],user/'kandinsky_rtx_cache') or stamp(e['path'])!=e or cfg[k]!=e['path']:raise RuntimeError('Local engine changed; rerun setup')
    if not inside(p['cache'],user/'kandinsky_compile_cache') or not inside(cfg['frontier_options']['sage_site'],user/'kandinsky_sage_wheels'):raise RuntimeError('Invalid local cache path')
    from .sage_setup import WHEELS
    marker=Path(cfg['frontier_options']['sage_site'])/'_kandinsky_wheel_sha256.txt'
    if not marker.is_file() or marker.read_text().strip()!=WHEELS['sage3'][1]:raise RuntimeError('Private Sage3 unavailable; rerun setup')
    if migrate:
        p['identity']=ident
        atomic_json(target,p)
        v.log('Reused compatible validated neural profile (compatible earlier build); existing engines retained')
    return p

class Worker:
    def __init__(self,user,profile,device):
        geom=profile['config']['production_geometry']
        self.output_hw=tuple(geom['output_hw'])
        self.tile_count=len(layout(geom['canvas_hw'],TILE,geom['overlap'])[0])
        self.temp=tempfile.TemporaryDirectory(prefix='video-',dir=user/'kandinsky_production_jobs')
        self.root=Path(self.temp.name)
        self.proc=None
        self.index=0
        self.mapped=True
        try:
            atomic_json(self.root/'profile.json',profile)
            env=os.environ.copy()
            env['KANDINSKY_ISOLATED_RTX']='1'
            for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'):env[k]='backend:native'
            self.log=(self.root/'worker.log').open('wb')
            self.proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).with_name('production_worker.py')),str(device),str(self.root),str(IDLE)],stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,env=env)
        except BaseException:
            self.close()
            raise
    def close(self,log_path=None):
        proc=self.proc
        self.proc=None
        if proc is not None:
            try:
                if proc.stdin:proc.stdin.close()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            finally:
                if hasattr(self,'log'):self.log.close()
        elif hasattr(self,'log'):self.log.close()
        if log_path is not None and (self.root/'worker.log').is_file():
            try:shutil.copyfile(self.root/'worker.log',log_path)
            except OSError as e:v.log('Worker log copy failed: '+str(e))
        self.temp.cleanup()
    def startup_stage(self):
        path=self.root/'worker.log'
        try:
            with path.open('rb') as f:
                f.seek(max(0,path.stat().st_size-65536))
                lines=f.read().decode(errors='replace').splitlines()
            return next((line.split(' ',1)[1] for line in reversed(lines) if line.startswith('KANDINSKY_WORKER_STAGE ')), 'Starting private Python worker')
        except OSError:return 'Starting private Python worker'
    def render(self,frames,interrupt,progress=None):
        n=self.index
        root=self.root
        inp=root/f'{n}.pt'
        out=root/f'{n}.out.pt'
        done=root/f'{n}.json'
        tick=time.monotonic()
        if self.proc is None or self.proc.poll() is not None:raise RuntimeError('Persistent worker exited; restart video')
        mapped=getattr(self,'mapped',False)
        desc=None
        result=None
        timing={}
        from .production_transport import create,release_name
        mapping_file=root/f'{n}.mapping.json'
        progress_file=root/f'{n}.progress'
        seen=0
        try:
            q=time.monotonic()
            if mapped:
                result,desc=create(root,(len(frames),*self.output_hw,3))
                atomic_json(mapping_file,desc)
            elif shutil.disk_usage(root).free < max(1024**3,len(frames)*math.prod(self.output_hw)*3*4+512*1024**2):raise RuntimeError('Insufficient private temporary disk space')
            timing['output_allocate_s']=time.monotonic()-q
            q=time.monotonic()
            torch.save(frames.detach().cpu().contiguous(),inp)
            timing['input_save_s']=time.monotonic()-q
            self.proc.stdin.write(f'{n}\n'.encode())
            self.proc.stdin.flush()
            sent=time.monotonic()
            next_startup_status=sent+10
            def poll_progress():
                nonlocal seen
                if progress is None or not progress_file.is_file():return
                try:lines=progress_file.read_text(encoding='ascii').split('\n')[:-1]
                except OSError:return
                if not lines:return
                if mapped:
                    for line in lines[seen:]:
                        count,when=line.split()
                        count=int(count)
                        if count!=seen+1 or count>len(frames):raise RuntimeError('Invalid worker frame progress')
                        if hasattr(progress,'record'):progress.record(count,len(frames),float(when))
                        else:progress(count,len(frames))
                        seen=count
                else:
                    latest=int(lines[-1])
                    if not seen<=latest<=len(frames):raise RuntimeError('Invalid worker frame progress')
                    if latest>seen:
                        progress(latest,len(frames))
                        seen=latest
            while not done.is_file():
                interrupt()
                poll_progress()
                now=time.monotonic()
                if n==0 and seen==0 and now>=next_startup_status:
                    next_startup_status=now+15
                    stage=self.startup_stage()
                    if progress is not None and hasattr(progress,'startup_status'):progress.startup_status(stage,now-sent)
                if self.proc.poll() is not None:
                    with (root/'worker.log').open('rb') as f:
                        f.seek(max(0,(root/'worker.log').stat().st_size-4000))
                        tail=f.read().decode(errors='replace')
                    raise RuntimeError('Native worker exited: '+tail)
                if time.monotonic()-tick>max(240,10*len(frames),len(frames)*self.tile_count*2):raise TimeoutError('Native production chunk timeout; last startup stage: '+self.startup_stage())
                time.sleep(.05 if mapped else .2)
            timing['child_command_to_ready_s']=time.monotonic()-sent
            poll_progress()
            q=time.monotonic()
            report=json.loads(done.read_text(encoding='utf-8'))
            timing['report_read_s']=time.monotonic()-q
            q=time.monotonic()
            if mapped:
                t=report.get('transport',{})
                if t.get('kind')!='shared-mmap-float32' or t.get('frames')!=len(frames) or t.get('bytes')!=result.numel()*4:raise RuntimeError('Invalid production shared-output completion')
                # Child validates shape, dtype and all finite pixels before each exact copy.
                # Parent verifies complete ordered writes; no second full-frame scan or cat.
            else:
                ys=torch.load(out,map_location='cpu',weights_only=True)
                if not isinstance(ys,list) or len(ys)!=len(frames) or any(tuple(a.shape)!=(1,*self.output_hw,3) or a.dtype!=torch.float32 or not bool(torch.isfinite(a).all()) for a in ys):raise RuntimeError('Invalid production output')
                result=torch.cat(ys,0)
                del ys
            timing['output_receive_s']=time.monotonic()-q
            if progress is not None:progress(len(frames),len(frames))
            self.index+=1
        finally:
            q=time.monotonic()
            if done.is_file() or self.proc.poll() is not None:
                for path in (inp,out,done,progress_file,mapping_file):path.unlink(missing_ok=True)
                release_name(root,desc)
            timing['cleanup_s']=time.monotonic()-q
        report['parent_transport_s']=timing
        report['parent_chunk_wall_s']=time.monotonic()-tick
        return result,report

def close_active(status='abandoned'):
    global ACTIVE
    if ACTIVE is None:return
    state=ACTIVE
    ACTIVE=None
    worker=state.get('worker')
    if 'report_root' not in state: # default production path: no persistent reports
        try:
            if worker is not None:worker.close()
        except Exception as e:v.log('WARNING: worker cleanup failed: '+str(e))
        finally:state['worker']=None
        return
    from . import production_diagnostics as diag
    diag.capture(state,'before_worker_close')
    worker_log=state['report_root']/f'.production-{state["run_id"]}-worker.log'
    try:
        if worker is not None:
            if isinstance(worker,Worker):worker.close(log_path=worker_log)
            else:worker.close()
    except Exception as e:
        state['cleanup_error']=str(e)
        v.log('WARNING: worker cleanup failed: '+str(e))
    finally:
        state['worker']=None
        diag.capture(state,'after_worker_close')
        try:
            path=diag.pack(state,status,worker_log)
            v.log('Production report (share this): '+str(path))
        except (OSError,ValueError) as e:v.log('Production report pack failed; individual JSONs retained: '+str(e))
        finally:worker_log.unlink(missing_ok=True)
atexit.register(close_active)

def portable_render(upstream,model,vae,image,geom,standard=False,progress=None):
    """Full neural inference via Comfy's own model manager, no NVIDIA-only imports.
    Direct target needs independent timestep conditioning (grouped renderer).
    Native and exact modes retain upstream per-tile resize semantics.
    """
    factor=geom['conditioning']
    nh,nw=geom['neural_hw']
    oh,ow=geom['output_hw']
    creativity=geom['creativity']
    overlap=geom['overlap']
    mode=geom['size_mode']
    tick=time.monotonic()
    device=torch.device(model.patcher.load_device)
    if mode=='Direct target':
        data=v.resize(image,nh,nw)
        out,detail=v.grouped_candidate(upstream,model,vae,data,1,creativity,overlap,v.sync,v.interrupt,v.log,conditioning_factor=factor,**({'progress':progress} if progress is not None else {}))
    else:
        data=v.resize(image,nh//factor,nw//factor) if mode=='Exact - efficient pre-resize' else image
        if standard or device.type!='cuda':
            if progress is None:out,detail=v.run(upstream,model,vae,data,factor,creativity,overlap,'Original',None)
            else:
                outputs=[]
                details=[]
                for i,frame in enumerate(data):
                    v.interrupt()
                    y,d=v.run(upstream,model,vae,frame[None],factor,creativity,overlap,'Original',None)
                    outputs.append(y)
                    details.append(d)
                    progress(i+1,len(data))
                out=torch.cat(outputs)
                detail={'frames':len(data),'per_frame':details}
        else:
            out,detail=v.grouped_candidate(upstream,model,vae,data,factor,creativity,overlap,v.sync,v.interrupt,v.log,**({'progress':progress} if progress is not None else {}))
    out=v.resize(out,oh,ow).detach().cpu().float().contiguous()
    if tuple(out.shape)!=(len(image),oh,ow,3) or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid portable output')
    wall=time.monotonic()-tick
    return out,dict(detail,parent_chunk_wall_s=wall,delivery_fps=len(out)/max(wall,1e-9))


def _isolated_env():
    env=os.environ.copy()
    env['KANDINSKY_ISOLATED_RTX']='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    for k in ('PYTORCH_CUDA_ALLOC_CONF','PYTORCH_ALLOC_CONF'):env[k]='backend:native'
    return env

def _run_setup_process(job,timeout=2400,progress=None):
    from .private_runtime import run_process
    return run_process([sys.executable,'-B',str(Path(__file__).with_name('setup_worker.py')),str(job)],_isolated_env(),v.interrupt,progress.message if progress is not None else v.log,timeout)

def prepare_native(user,model,vae,image,vae_checkpoint,upstream,folder_paths,mode,decoder_precision=None):
    from . import private_runtime as pr
    from .rtx_runtime import child
    allowed=mode in (hardware.DOWNLOAD,hardware.LEGACY_DOWNLOAD)
    # Check an already qualified profile before requiring setup/downloads.
    ident=identity(model,vae,vae_checkpoint,upstream,folder_paths)
    # Prefer our own cache, then a compatible shared installation, then an
    # optional donor. No other custom node is required for provisioning.
    sites=[]
    cached=pr.ready(user,'rtx-cu130')
    if cached:sites.append(cached)
    import importlib.util
    try:
        spec=importlib.util.find_spec('tensorrt_rtx')
        if spec and spec.origin:
            origin=Path(spec.origin).resolve()
            shared=origin.parent.parent if origin.name=='__init__.py' else origin.parent
            if shared not in sites:sites.append(shared)
    except (ImportError,ValueError,OSError):pass
    try:
        donor=discover(folder_paths.models_dir)
        if donor not in sites:sites.append(donor)
    except (RuntimeError,OSError):pass
    reusable=None
    for site in sites:
        try:
            p=load_profile(user,ident,site,**({'precision':decoder_precision} if decoder_precision is not None else {}))
            return p
        except (RuntimeError,ValueError,KeyError,TypeError,OSError) as e:v.log('Requested local profile not reusable: '+str(e))
        if decoder_precision is not None and reusable is None:
            try:reusable=load_profile(user,ident,site)
            except (RuntimeError,ValueError,KeyError,TypeError,OSError):pass
    from .setup_progress import SetupProgress
    from .production_diagnostics import record_setup
    progress=SetupProgress(v.log,lambda line:record_setup(ACTIVE,line) if ACTIVE is not None and 'report_root' in ACTIVE else None)
    try:
        progress.start(1)
        progress.complete(1)
        return _prepare_uncached(user,model,vae,image,vae_checkpoint,folder_paths,mode,ident,sites,allowed,progress,decoder_precision=decoder_precision or ud.FP8,reusable=reusable)
    finally:progress.close()

def _prepare_uncached(user,model,vae,image,vae_checkpoint,folder_paths,mode,ident,sites,allowed,progress,decoder_precision=ud.FP8,reusable=None):
    from . import private_runtime as pr
    from .rtx_runtime import child
    device=torch.device(model.patcher.load_device)
    eligible,reason=hardware.setup_eligible(device,user,mode)
    if not eligible:raise RuntimeError(reason)
    ud.load(ident)
    if len(image)<6 and reusable is None:raise RuntimeError('First-use preparation requires at least six actual source frames in first chunk')
    import comfy.model_management as mm
    unload_managed(mm,model,vae,device,v.sync,require_clear=True)
    # Check actual isolated TRT execution, not package presence or version alone.
    def works(site):
        try:
            r=child(site,device,'probe',timeout=180,interrupt=v.interrupt,allocator='native',isolated=True)
            if not r['ok']:progress.message('TensorRT candidate failed: '+str(r.get('log_tail',''))[-1000:])
            return r['ok']
        except (RuntimeError,OSError,TimeoutError) as e:
            progress.message(str(e))
            return False
    progress.start(2)
    site=next((s for s in sites if works(s)),None)
    if reusable is not None and str(site)!=reusable.get('site'):reusable=None
    if site is None:
        site=pr.install(user,'rtx-cu130',allowed,v.interrupt,progress.message)
        if not works(site):raise RuntimeError('Private TensorRT runtime failed native probe')
    progress.message('TensorRT ready: '+str(site))
    progress.complete(2)
    progress.start(3)
    onnx_site=None
    if not pr.probe_onnx(None,v.interrupt):
        onnx_site=pr.install(user,'onnx-cp313',allowed,v.interrupt,progress.message)
        if not pr.probe_onnx(onnx_site,v.interrupt):raise RuntimeError('Private ONNX import/export probe failed')
    if not hardware.wheel_ready(user):
        if not allowed:raise RuntimeError('Private Sage3 download not authorized')
        r=child(site,device,'sage-install','sage3',user/'kandinsky_sage_wheels',timeout=180,interrupt=v.interrupt,allocator='native',isolated=True)
        if not r.get('ok') or not hardware.wheel_ready(user):raise RuntimeError('Private Sage3 setup failed: '+str(r)[-1500:])
    progress.message('ONNX and Sage3 ready')
    progress.complete(3)
    progress.start(4)
    user.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='kandinsky-setup-',dir=user) as td:
        root=Path(td)
        frames=root/'frames.pt'
        sample=image[:6].detach().cpu().contiguous()
        if len(sample)<6:sample=sample[torch.arange(6)%len(sample)]
        torch.save(sample,frames)
        job=dict(identity=ident,site=str(site),onnx_site=str(onnx_site) if onnx_site else None,device=str(device),user=str(user.resolve()),output=str(Path(folder_paths.get_output_directory()).resolve()),models_dir=str(Path(folder_paths.models_dir).resolve()),model_name=model.name,precision=str(model.precision),checkpoint=ident['checkpoint']['path'],vae_name=vae_checkpoint,vae_path=ident['vae']['path'],upstream_node=ident['upstream_node']['path'],frames=str(frames),python_paths=[str(Path(inspect.getfile(folder_paths)).resolve().parent)])
        if not diagnostics_enabled():
            # Legacy qualification may emit intermediate reports; keep them in the disposable setup directory.
            setup_output=root/'output'
            setup_output.mkdir()
            job['output']=str(setup_output.resolve())
        job.update(decoder_precision=decoder_precision,reuse_profile=reusable)
        atomic_json(root/'job.json',job)
        _run_setup_process(root/'job.json',progress=progress)
    profile=load_profile(user,ident,site,precision=decoder_precision)
    progress.complete(7)
    return profile


class KandinskyImageSRProduction:
    CATEGORY='image/upscaling/Kandinsky ImageSR Video'
    RETURN_TYPES=('IMAGE','AUDIO','FLOAT')
    RETURN_NAMES=('images','audio','fps')
    FUNCTION='upscale'
    DESCRIPTION='Universal full-neural video upscaling. Auto selects the validated native backend when compatible; otherwise uses the portable Comfy renderer. Optional private downloads require opt-in.'
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {'required':{'model':('KANDINSKY_SR',),'vae':('VAE',),'image':('IMAGE',),'vae_checkpoint':(folder_paths.get_filename_list('vae') or ['ae.safetensors'],),'fps':('FLOAT',{'default':30.,'min':.001,'max':1000.}),'upscale_by':([4,2,1],),'creativity':('INT',{'default':4,'min':0,'max':8}),'overlap':('FLOAT',{'default':.0625,'min':0.,'max':.5,'step':.0125}),'size_mode':(list(MODES),),'output_width':('INT',{'default':3840,'min':0,'max':16384}),'output_height':('INT',{'default':2160,'min':0,'max':16384})},'optional':{'audio':('AUDIO',),'meta_batch':('VHS_BatchManager',),'video_info':('VHS_VIDEOINFO',),'acceleration':(list(hardware.MODES),)},'hidden':{'prompt':'PROMPT','unique_id':'UNIQUE_ID'}}
    @classmethod
    def IS_CHANGED(cls,**kwargs):return float('nan')
    @torch.inference_mode()
    def upscale(self,model,vae,image,vae_checkpoint,fps,audio=None,meta_batch=None,video_info=None,prompt=None,unique_id=None,upscale_by=4,creativity=4,overlap=.0625,size_mode='Direct target',output_width=3840,output_height=2160,acceleration=hardware.DOWNLOAD,playback_override=False,strict_native=False,target_policy=TARGET_POLICIES[0],decoder_precision=ud.FP8):
        try:return self._upscale(model,vae,image,vae_checkpoint,fps,audio,meta_batch,video_info,prompt,unique_id,upscale_by,creativity,overlap,size_mode,output_width,output_height,acceleration,playback_override,strict_native,target_policy,decoder_precision)
        except BaseException as e:
            if ACTIVE is not None:ACTIVE['error']=f'{type(e).__name__}: {e}'
            close_active('interrupted' if v.cancellation(e) else 'failed')
            raise
    def _upscale(self,model,vae,image,vae_checkpoint,fps,audio,meta_batch,video_info,prompt,unique_id,upscale_by,creativity,overlap,size_mode,output_width,output_height,acceleration=hardware.DOWNLOAD,playback_override=False,strict_native=False,target_policy=TARGET_POLICIES[0],decoder_precision=ud.FP8):
        global ACTIVE
        from . import production_diagnostics as diag
        import folder_paths,nodes,comfy.model_management as mm
        tick=time.monotonic()
        if not valid_chunk(image):raise ValueError('Production requires at least one nonempty RGB frame')
        if acceleration not in hardware.MODES:raise ValueError('Unknown acceleration mode')
        geom=plan(*image.shape[1:3],upscale_by,size_mode,output_width,output_height,creativity,overlap)
        if target_policy not in TARGET_POLICIES:raise ValueError('Invalid target rendering preference')
        ud.mode_key(decoder_precision)
        if strict_native and size_mode=='Direct target':geom['target_policy']=target_policy
        source_fps=float(video_info.get('loaded_fps',fps) if video_info else fps)
        fps=float(fps if playback_override else source_fps)
        if not math.isfinite(source_fps) or source_fps<=0 or not math.isfinite(fps) or fps<=0:raise ValueError('Invalid FPS')
        if not bool(torch.isfinite(image).all()):raise ValueError('Nonfinite source frame')
        device=torch.device(model.patcher.load_device)
        uid=str(unique_id)
        final=meta_batch is None or bool(getattr(meta_batch,'has_closed_inputs',False))
        if meta_batch is None:requeue=0
        else:
            try:requeue=int(prompt[str(meta_batch.unique_id)]['inputs'].get('requeue',0))
            except (TypeError,KeyError,AttributeError,ValueError):raise RuntimeError('Cannot verify VHS requeue; restart with bundled workflow')
        owner=(id(meta_batch),uid)
        sig=(id(model.patcher.model),id(vae.patcher.model),vae_checkpoint,fps,source_fps,str(device),geom,acceleration,strict_native,decoder_precision)
        if requeue==0:
            if strict_native and size_mode=='Direct target':
                v.log(f'Target {geom["output_hw"][1]}x{geom["output_hw"][0]} | ratio {geom["output_hw"][0]/geom["source_hw"][0]:.3f}x | automatic conditioning {geom["conditioning"]}x')
            close_active()
            cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
            if cls is None:raise RuntimeError('Install LVNodes Kandinsky ImageSR first')
            upstream=cls()
            user=user_dir(folder_paths)
            hw=hardware.detect(device)
            state=dict(owner=owner,signature=sig,next=0,frames=0,audio=audio,worker=None,upstream=upstream,hardware=hw,backend='portable',reason='Standard compatibility selected' if acceleration==hardware.STANDARD else 'No qualified native stack for device',started=tick,render_wall_s=0.,run_id=__import__('uuid').uuid4().hex[:12])
            if diagnostics_enabled():
                report_root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'
                report_root.mkdir(parents=True,exist_ok=True)
                state['report_root']=report_root
                diag.capture(state,'job_start')
            ACTIVE=state
            if acceleration!=hardware.STANDARD and hw['native_candidate'] and str(model.precision)=='bfloat16':
                try:
                    # Only checkpoint-backed direct matching VAE is eligible for native worker.
                    try:
                        link=prompt[uid]['inputs']['vae']
                        loader=prompt[str(link[0])]
                        if link[1]!=0 or loader['class_type']!='VAELoader' or loader['inputs']['vae_name']!=vae_checkpoint:raise ValueError('VAE loader mismatch')
                    except (TypeError,KeyError,IndexError,ValueError) as e:raise ValueError('Native requires direct matching VAELoader') from e
                    profile=prepare_native(user,model,vae,image,vae_checkpoint,upstream,folder_paths,acceleration,decoder_precision=decoder_precision)
                    native_geom=native_target_plan(geom,target_policy) if strict_native else geom
                    profile['config']['production_geometry']=native_geom
                    profile['config']['creativity']=native_geom['creativity']
                    state['native_geometry']=native_geom
                    state['decoder_precision']=decoder_precision
                    v.log('Universal decoder: '+decoder_precision)
                    unload_managed(mm,model,vae,device,v.sync,require_clear=True)
                    if torch.cuda.mem_get_info(device)[0]<10*1024**3:raise RuntimeError('Native production requires 10 GiB free before startup')
                    (user/'kandinsky_production_jobs').mkdir(parents=True,exist_ok=True)
                    state['worker']=Worker(user,profile,device)
                    state['backend']='native'
                    state['reason']='Qualified local NVFP4 + Sage3 + TensorRT profile'
                except Exception as e:
                    if v.cancellation(e) or isinstance(e,RestoreFailure):raise
                    state['reason']=f'Native preparation unavailable: {type(e).__name__}: {str(e)[-3000:]}'
                    # Fail visibly on a qualified machine rather than unknowingly deliver a slow video.
                    if strict_native and hardware.setup_eligible(device,user,acceleration)[0]:raise RuntimeError(state['reason']+'; restart with Compatibility mode only if you intend to use the slower renderer.') from e
                    v.log('WARNING: '+state['reason']+'; using portable backend')
            v.log(f'Hardware {hw}; selected {state["backend"]}: {state["reason"]}')
            if state['backend']=='portable' and decoder_precision==ud.FP16:v.log('Decoder precision applies only to native acceleration; portable renderer uses its own VAE precision.')
            if state['backend']=='portable' and strict_native and size_mode=='Direct target' and target_policy==TARGET_POLICIES[1]:v.log('Maximum quality native-scale supersampling unavailable on portable backend; using standard target processing.')
            state['setup_wall_s']=time.monotonic()-tick
            diag.capture(state,'after_setup')
            if state['backend']=='native':
                ng=state['native_geometry']
                if ng.get('detail_strategy')=='2x-area':v.log('Detail enhancement: internal 2x neural processing, area downsample to source size')
                if ng.get('target_decision'):v.log(f'Target strategy: {ng["target_decision"]} | internal {ng["neural_hw"][1]}x{ng["neural_hw"][0]} | conditioning {ng["conditioning"]}x | tiles {ng["direct_tiles"]} direct / {ng["native_scale_tiles"]} native-scale')
                v.log('Native worker: loading packed weights, warming kernels and capturing graphs before first frame')
        if ACTIVE is None or ACTIVE['owner']!=owner or ACTIVE['signature']!=sig or ACTIVE['next']!=requeue:raise RuntimeError('Missing or out-of-order production session; restart video (no silent continuation)')
        state=ACTIVE
        pid=None
        from .production_progress import FrameProgress
        if 'render_started' not in state:state['render_started']=time.monotonic()
        progress=FrameProgress(state['frames'],len(image),meta_batch,final,state['render_started'],geom['output_hw'],state['backend'],requeue+1,history=state.setdefault('progress_history',[]))
        memory=diag.capture(state,f'chunk_{requeue+1}_before') if 'report_root' in state else diag.snapshot(f'chunk_{requeue+1}_before',getattr(getattr(state.get('worker'),'proc',None),'pid',None))
        # Advisory only: input is already loaded; allow for a worker-side input copy,
        # output storage and reserve for other allocations. No artificial frame cap.
        warning=diag.batch_memory_warning(len(image),image.numel()*image.element_size(),geom['output_hw'],memory)
        if warning:
            v.log(warning)
            state.setdefault('production_log',[]).append(warning)
        try:
            out,r,pid=self._render_chunk(state,image,model,vae,geom,acceleration,requeue,strict_native,progress)
        finally:progress.close()
        if 'report_root' in state:diag.capture(state,f'chunk_{requeue+1}_after')
        state['frames']+=len(out)
        state['next']+=1
        state['render_wall_s']+=r['parent_chunk_wall_s']
        au=v.resolve_audio(state['audio'],final,state['frames'],source_fps)
        if final and state['audio'] is None and video_info is not None:au=v.automatic_audio(video_info,prompt,uid,len(image),source_fps,meta_batch,state['frames'])
        if au is not None and fps!=source_fps:
            from .production_controls import retime_audio
            au=retime_audio(au,source_fps,fps)
        elapsed=time.monotonic()-state['started']
        delivery=len(out)/max(r['parent_chunk_wall_s'],1e-9)
        summary=f'Production chunk {requeue+1}: {len(out)} completed frames, {delivery:.3f} frames/s delivery ({1/delivery:.3f} s/frame); cumulative {state["frames"]/max(elapsed,1e-9):.3f} frames/s incl setup and inter-chunk gaps; backend={state["backend"]}; final={final}; worker PID={pid}'
        v.log(summary)
        state.setdefault('production_log',[]).append(summary)
        if 'report_root' in state:
            report_root=state['report_root']
            atomic_json(report_root/f'production-{state["run_id"]}-{requeue:05d}.json',dict(r,chunk=requeue+1,frames_total=state['frames'],final=final,worker_pid=pid,backend=state['backend'],decoder_precision_requested=decoder_precision,decoder_precision_effective=decoder_precision if state['backend']=='native' else 'portable VAE',reason=state['reason'],hardware=state['hardware'],geometry=state.get('native_geometry',geom) if state['backend']=='native' else state.get('portable_geometry',geom),requested_geometry=geom,source_fps=source_fps,playback_fps=fps,setup_wall_s=state['setup_wall_s'],delivery_fps=delivery,cumulative_render_wall_s=state['render_wall_s'],cumulative_node_elapsed_s=elapsed,cumulative_delivery_fps=state['frames']/max(elapsed,1e-9),timing_note='Wall-clock completed frames; cumulative node time includes setup and interchunk gaps, excludes downstream final video encoding. Not console progress-bar iterations.'))
        if final:close_active('complete')
        return out,au,fps

    def _render_chunk(self,state,image,model,vae,geom,acceleration,requeue,strict_native,progress):
        pid=None
        if state['backend']=='native':
            try:
                out,r=state['worker'].render(image,v.interrupt,progress)
                pid=state['worker'].proc.pid
            except Exception as e:
                if strict_native or v.cancellation(e) or requeue!=0 or state['frames']!=0 or progress.done:raise
                state['worker'].close()
                state['worker']=None
                state['backend']='portable'
                state['reason']='Native first chunk failed before delivery: '+str(e)[:1000]
                v.log(state['reason']+'; using portable for entire video')
        if state['backend']=='portable':
            # No partial video or mid-video backend switching. Comfy controls residency.
            detail=bool(strict_native and geom['output_hw']==geom['source_hw'])
            effective=plan(*geom['source_hw'],1,'Native scale',0,0,geom['creativity'],geom['overlap']) if detail else geom
            state['portable_geometry']=effective
            with v.quiet_loads():out,r=portable_render(state['upstream'],model,vae,image,effective,standard=detail or acceleration==hardware.STANDARD,progress=progress)
        progress(len(out),len(image))
        return out,r,pid
