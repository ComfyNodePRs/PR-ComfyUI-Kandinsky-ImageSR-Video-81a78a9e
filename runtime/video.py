"""v0.1.9: diagnostic benchmarks; original production path.
No changes to installed upstream code or global memory-management policy.
"""
import contextlib, io, inspect, json, logging, math, statistics, time, uuid, zipfile
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .video_audio import automatic_audio
from .spatial import candidate as spatial_candidate, grouped as grouped_candidate, full_frame_latent
from .engine import phase_engine
from .pareto import Correction, quality, memory_snapshot, target_geometry
from .temporal import temporal_candidate, residual_reuse, bidirectional_temporal_candidate
from .benchmark_media import encode_video
from .precision import PrecisionProbe

from . import VERSION
PREFIX = '[ImageSR Video]'

def log(message): print(f'{PREFIX} {message}', flush=True)
def sync(device):
    if torch.device(device).type == 'cuda': torch.cuda.synchronize(device)
def interrupt():
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()
def cancellation(exc):
    return 'InterruptProcessing' in type(exc).__name__ or isinstance(exc, (KeyboardInterrupt, SystemExit))

def geometry(h,w,factor,mode,width,height):
    if factor not in (1,2,4): raise ValueError('Native scale must be 1, 2 or 4')
    if mode == 'Native scale' or (width == 0 and height == 0): return h,w,h*factor,w*factor
    if not width: width=max(1,round(w*height/h))
    if not height: height=max(1,round(h*width/w))
    if min(width,height)<1 or max(width,height)>16384: raise ValueError('Invalid target dimensions')
    if mode == 'Exact - efficient pre-resize':
        return math.ceil(height/factor),math.ceil(width/factor),height,width
    if mode != 'Exact - preserve input': raise ValueError('Unknown size mode')
    return h,w,height,width

def resize(x,h,w):
    if tuple(x.shape[1:3])==(h,w): return x
    # Separate frames bound temporary memory, preserve original device/dtype.
    out=torch.empty((len(x),h,w,x.shape[-1]),dtype=x.dtype,device=x.device)
    for i in range(len(x)):
        out[i:i+1]=F.interpolate(x[i:i+1].movedim(-1,1).float(),size=(h,w),mode='bicubic',align_corners=False,antialias=True).movedim(1,-1).clamp_(0,1).to(x.dtype)
    return out

def diff(a,b):
    if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor) or a.shape!=b.shape: return {'same_shape':False,'exact':False}
    # Chunk on leading dimension; avoid huge extra video allocations.
    total=0.
    maximum=0.
    count=0
    exact=True
    for x,y in zip(a,b):
        d=(x.detach().float().cpu()-y.detach().float().cpu()).abs()
        if not torch.isfinite(d).all(): return {'same_shape':True,'exact':False,'nonfinite':True}
        total+=float(d.sum())
        maximum=max(maximum,float(d.max()))
        count+=d.numel()
        exact=exact and torch.equal(x.detach().cpu(),y.detach().cpu())
    return {'same_shape':True,'exact':exact,'mae':total/max(1,count),'max':maximum}

class RepeatedLoads(logging.Filter):
    def __init__(self):
        super().__init__()
        self.seen=set()
        self.suppressed=0
    def filter(self,record):
        msg=record.getMessage()
        if record.levelno==logging.INFO and 'prepared for dynamic VRAM loading' in msg and ('KandinskySRTransformer' in msg or 'AutoencodingEngine' in msg):
            if msg in self.seen:
                self.suppressed+=1
                return False
            self.seen.add(msg)
        return True

@contextlib.contextmanager
def quiet_loads():
    # Scope narrowly to matching INFO messages on current root handlers.
    filters=[(h,RepeatedLoads()) for h in logging.getLogger().handlers]
    for h,f in filters: h.addFilter(f)
    try: yield
    finally:
        for h,f in filters: h.removeFilter(f)
        count=max((f.suppressed for h,f in filters),default=0)
        if count: log(f'Suppressed {count} repeated model-preparation INFO lines')

def count_tiles(upstream,model,x,factor,overlap):
    k=getattr(inspect.getmodule(type(upstream)),'K',None)
    try: return int(k.count_tiles(int(x.shape[1]),int(x.shape[2]),factor,int(getattr(model,'tile',1024)),overlap))
    except (AttributeError,TypeError,ValueError): return None

class ProgressVAE:
    def __init__(self,vae,tiles,frames,label,cap=None):
        self.vae=vae
        self.tiles=tiles
        self.n=0
        self.cap=cap
        self.bar=None
        self.pbar=None
        self.started=time.perf_counter()
        self.stage=defaultdict(list)
        try:
            from tqdm.auto import tqdm
            self.bar=tqdm(total=tiles*frames if tiles else None,desc=label,unit='tile',dynamic_ncols=True)
        except ImportError: pass
        try:
            from comfy.utils import ProgressBar
            self.pbar=ProgressBar(frames) if tiles else None
        except ImportError: pass
    def __getattr__(self,n): return getattr(self.vae,n)
    def encode(self,*a,**kw):
        interrupt()
        t=time.perf_counter()
        out=self.vae.encode(*a,**kw)
        self.stage['vae_encode'].append(time.perf_counter()-t)
        if self.cap: self.cap.record('vae_encode',a,kw,out)
        return out
    def decode(self,*a,**kw):
        interrupt()
        t=time.perf_counter()
        out=self.vae.decode(*a,**kw)
        self.stage['vae_decode'].append(time.perf_counter()-t)
        if self.cap: self.cap.record('vae_decode',a,kw,out)
        self.n+=1
        if self.bar is not None:
            self.bar.update(1)
            if self.tiles and self.n%self.tiles==0:
                self.bar.set_postfix_str(f"{self.n//self.tiles} frames | {(self.n//self.tiles)/max(time.perf_counter()-self.started,1e-9):.2f} frame/s")
        if self.pbar is not None and self.n%self.tiles==0: self.pbar.update(1)
        return out
    def close(self):
        if self.bar is not None: self.bar.close()

# Use the public Comfy manager only. No direct model.to(), unload overrides, or patcher replacement.
def residency(model,vae):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    if device.type!='cuda': raise RuntimeError('Joint residency trial requires CUDA')
    vp=getattr(vae,'patcher',None)
    if vp is None or torch.device(vp.load_device)!=device: raise RuntimeError('VAE patcher/device unavailable or different')
    sig=inspect.signature(mm.load_models_gpu)
    if 'force_full_load' not in sig.parameters: raise RuntimeError('Installed Comfy manager lacks force_full_load')
    size=int(model.patcher.model_size())+int(vp.model_size())
    total=torch.cuda.get_device_properties(device).total_memory
    reserve=3*1024**3
    if size+reserve>total: raise RuntimeError('Conservative VRAM gate: weights + 3 GiB headroom exceed device memory')
    t=time.perf_counter()
    mm.load_models_gpu([model.patcher,vp],memory_required=reserve,force_full_load=True)
    sync(device)
    return {'preload_s':time.perf_counter()-t,'weight_bytes':size,'headroom_bytes':reserve,'loaded_sizes':[int(p.loaded_size()) if hasattr(p,'loaded_size') else None for p in (model.patcher,vp)]}

def clear_cache():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception: pass

def run(upstream,model,vae,x,factor,creativity,overlap,backend,label,cap=None):
    device=torch.device(model.patcher.load_device)
    sync(device)
    start=time.perf_counter()
    pre=None
    hooks=[]
    proxy=None
    forward_times=[]
    forward_starts=[]
    if backend=='Joint residency': pre=residency(model,vae)
    try:
        if label is not None or cap is not None:
            def before(m,a): forward_starts.append(time.perf_counter())
            def after(m,a,o): forward_times.append(time.perf_counter()-forward_starts.pop())
            hooks.append(model.patcher.model.register_forward_pre_hook(before))
            hooks.append(model.patcher.model.register_forward_hook(after))
        if cap:
            hooks.append(model.patcher.model.register_forward_pre_hook(lambda m,a,k: cap.before('transformer',a,k),with_kwargs=True))
            hooks.append(model.patcher.model.register_forward_hook(lambda m,a,k,o: cap.after('transformer',o),with_kwargs=True))
        tiles=count_tiles(upstream,model,x,factor,overlap)
        # Benchmark trials are wall-only; no hooks or proxy unless explicitly requested.
        if label is not None or cap is not None: proxy=ProgressVAE(vae,tiles,len(x),label or 'Probe',cap)
        interrupt()
        result=upstream.upscale(model=model,vae=proxy if proxy is not None else vae,image=x,upscale_by=factor,creativity=creativity,overlap=overlap)
        sync(device)
        wall=time.perf_counter()-start
    finally:
        for hook in hooks: hook.remove()
        if proxy is not None: proxy.close()
    out=result[0]
    if not isinstance(out,torch.Tensor) or tuple(out.shape[:3])!=(len(x),x.shape[1]*factor,x.shape[2]*factor): raise RuntimeError('Upstream frame count/geometry mismatch')
    stages={}
    if proxy is not None:
        stages={k:{'calls':len(v),'wall_s_per_frame':sum(v)/len(x)} for k,v in dict(proxy.stage,transformer=forward_times).items()}
        if cap is None: log('Stage host-wall seconds/frame (unsynchronized, not pure GPU time): '+', '.join(f'{k}={v["wall_s_per_frame"]:.3f}' for k,v in stages.items()))
    return out,{'stage_host_wall':stages,'backend':backend,'wall_s':wall,'fps':len(x)/wall,'frames':len(x),'tiles_per_frame':tiles,'preload':pre,'allocated_bytes':torch.cuda.memory_allocated(device) if device.type=='cuda' else None,'reserved_bytes':torch.cuda.memory_reserved(device) if device.type=='cuda' else None}

@dataclass
class TensorSnapshot:
    value: torch.Tensor
    device: torch.device

def snapshot(x):
    if isinstance(x,torch.Tensor): return TensorSnapshot(x.detach().cpu().clone(),x.device)
    if isinstance(x,tuple): return tuple(snapshot(y) for y in x)
    if isinstance(x,list): return [snapshot(y) for y in x]
    if isinstance(x,dict): return {k:snapshot(v) for k,v in x.items()}
    if x is None or isinstance(x,(int,float,bool,str,torch.dtype,torch.device)): return x
    raise TypeError(f'Unsupported captured argument: {type(x).__name__}')

def restore(x):
    if isinstance(x,TensorSnapshot): return x.value.to(x.device)
    if isinstance(x,tuple): return tuple(restore(y) for y in x)
    if isinstance(x,list): return [restore(y) for y in x]
    if isinstance(x,dict): return {k:restore(v) for k,v in x.items()}
    return x

def merge(xs):
    """Conservative candidate: concatenate leading singleton tensors, preserve identical shared tensors.
    Model-specific meaning of axes is unproven; a probe must compare outputs, never use for delivery.
    """
    x=xs[0]
    if isinstance(x,TensorSnapshot):
        if not all(isinstance(y,TensorSnapshot) and y.value.shape==x.value.shape and y.value.dtype==x.value.dtype and y.device==x.device for y in xs): raise ValueError('Tensor metadata mismatch')
        if x.value.ndim and x.value.shape[0]==1: return torch.cat([y.value for y in xs],dim=0).to(x.device)
        if all(torch.equal(x.value,y.value) for y in xs[1:]): return x.value.to(x.device)
        raise ValueError('Non-singleton varying argument')
    if isinstance(x,(tuple,list)):
        if not all(type(y)==type(x) and len(y)==len(x) for y in xs): raise ValueError('Sequence mismatch')
        return type(x)(merge([y[i] for y in xs]) for i in range(len(x)))
    if isinstance(x,dict):
        if not all(isinstance(y,dict) and y.keys()==x.keys() for y in xs): raise ValueError('Dict mismatch')
        return {k:merge([y[k] for y in xs]) for k in x}
    if all(type(y)==type(x) and y==x for y in xs): return x
    raise ValueError('Varying scalar argument')

class Capture:
    def __init__(self):
        self.calls=defaultdict(list)
        self.errors={}
        self.pending={}
    def before(self,name,args,kwargs):
        if len(self.calls[name])>=4 or name in self.errors: return
        try: self.pending[name]=(snapshot(args),snapshot(kwargs))
        except (TypeError,ValueError) as e: self.errors[name]=str(e)
    def after(self,name,out):
        pair=self.pending.pop(name,None)
        if pair is None: return
        try:
            if not isinstance(out,torch.Tensor) or not out.ndim or out.shape[0]!=1: raise ValueError('Expected singleton tensor output')
            self.calls[name].append((*pair,snapshot(out)))
        except (TypeError,ValueError) as e: self.errors[name]=str(e)
    def record(self,name,args,kwargs,out):
        if len(self.calls[name])>=4 or name in self.errors: return
        try:
            if not isinstance(out,torch.Tensor) or not out.ndim or out.shape[0]!=1: raise ValueError('Expected singleton tensor output')
            self.calls[name].append((snapshot(args),snapshot(kwargs),snapshot(out)))
        except (TypeError,ValueError) as e: self.errors[name]=str(e)

def probe_stage(fn,calls,n,device):
    group=calls[:n]
    a=merge([c[0] for c in group])
    k=merge([c[1] for c in group])
    prepared=[(restore(aa),restore(kk)) for aa,kk,_ in group]
    expected=torch.cat([c[2].value for c in group],0)
    # Both inputs prepared before timing; serial and batch both include output transfer. Stage-only.
    sync(device)
    start=time.perf_counter()
    serial=[]
    for aa,kk in prepared:
        interrupt()
        serial.append(fn(*aa,**kk).detach().cpu())
    sync(device)
    serial_s=time.perf_counter()-start
    serial=torch.cat(serial,0)
    interrupt()
    sync(device)
    start=time.perf_counter()
    batch=fn(*a,**k).detach().cpu()
    sync(device)
    batch_s=time.perf_counter()-start
    return {'batch':n,'serial_s':serial_s,'batch_s':batch_s,'speedup':serial_s/max(batch_s,1e-9),'serial_vs_original':diff(serial,expected),'batch_vs_serial':diff(batch,serial),'batch_vs_original':diff(batch,expected),'note':'Stage-only probe; batching not used in delivered video. Input preparation excluded for both timings; not end-to-end throughput.'}

def probes(upstream,model,vae,x,factor,creativity,overlap):
    device=torch.device(model.patcher.load_device)
    cap=Capture()
    results={}
    if device.type!='cuda': return {'skipped':'CUDA probe only'}
    # A singleton source frame with multiple tiles supplies real arguments.
    try: run(upstream,model,vae,x[:1],factor,creativity,overlap,'Original','Capture probe',cap)
    except Exception as e:
        if cancellation(e): raise
        return {'capture_error':type(e).__name__+': '+str(e)[:300]}
    for name,fn in [('vae_encode',vae.encode),('transformer',model.patcher.model),('vae_decode',vae.decode)]:
        results[name]=[]
        if name in cap.errors: results[name].append({'capture_error':cap.errors[name]})
        if len(cap.calls[name])<2: continue
        for n in (2,4):
            if len(cap.calls[name])<n: continue
            try:
                if name=='transformer':
                    import comfy.model_management as mm
                    mm.load_models_gpu([model.patcher])
                r=probe_stage(fn,cap.calls[name],n,device)
                results[name].append(r)
                log(f'{name} batch {n}: {r["speedup"]:.2f}x stage-only; delta={r["batch_vs_original"]}')
                if not r['batch_vs_original'].get('same_shape'): break
            except Exception as e:
                if cancellation(e): raise
                results[name].append({'batch':n,'error':type(e).__name__+': '+str(e)[:300]})
                clear_cache()
                break
    return results

def resolve_audio(audio,final,frames,fps):
    if not final or audio is None: return None
    try:
        waveform=audio['waveform']
        rate=int(audio['sample_rate'])
    except Exception as e:
        if 'Output file does not contain any stream' in str(e) or 'matches no streams' in str(e):
            log('No audio stream; video only')
            return None
        raise
    if not isinstance(waveform,torch.Tensor) or rate<=0: raise ValueError('Invalid audio input')
    return {'waveform':waveform[..., :round(frames/fps*rate)],'sample_rate':rate}

def batch_state(meta,prompt,uid,audio,signature):
    if meta is None: return {'frames':0,'chunks':0,'backend':None,'audio':audio,'signature':signature},True,None
    store=getattr(meta,'_imagesr_video_state',None)
    if store is None:
        store={}
        setattr(meta,'_imagesr_video_state',store)
    # VHS reset() calls __init__ on the same object, so use prompt requeue to reset custom state.
    requeue=None
    try: requeue=int(prompt[str(meta.unique_id)]['inputs'].get('requeue',0))
    except (TypeError,KeyError,AttributeError,ValueError): pass
    if requeue==0 or uid not in store: store[uid]={'frames':0,'chunks':0,'backend':None,'audio':audio,'signature':signature}
    state=store[uid]
    if state['signature']!=signature: raise ValueError('Video settings changed during Meta Batch; restart the video')
    return state,bool(getattr(meta,'has_closed_inputs',False)),store

REPORT_MAX_BYTES = 5_000_000

def save_report(upstream,report):
    import folder_paths
    root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'
    root.mkdir(parents=True,exist_ok=True)
    run_id=f'v{VERSION}-{uuid.uuid4().hex[:10]}'
    path=root/f'{run_id}-report.zip'
    evaluation=root/f'{run_id}-evaluation.zip'
    report['run_id']=run_id
    report['report_max_bytes']=REPORT_MAX_BYTES
    module=inspect.getmodule(type(upstream))
    k=getattr(module,'K',None)
    sources={}
    source_text={}
    try:
        import comfy.sd as sd
        source_text['comfy_vae_class.py']=inspect.getsource(sd.VAE)
    except (ImportError,TypeError,OSError,AttributeError): sources['comfy_vae_class.py']='unavailable'
    for name,mod in [('upstream_node.py',module),('upstream_ksr_torch.py',k)]:
        try: source_text[name]=inspect.getsource(mod)
        except (TypeError,OSError): sources[name]='unavailable'
    assets=[]
    wants_evaluation=False
    for row in report.get('trials',[]):
        if 'diagnostic_media' in row or 'comparison_png' in row or 'diagnostic_media_errors' in row:
            wants_evaluation=True
        for media in row.get('diagnostic_media', {}).values():
            p=Path(media['path'])
            if p.is_file(): assets.append((p,media['archive_name']))
            else: media['archive_error']='file missing'
        preview=row.get('comparison_png')
        if preview:
            p=Path(preview)
            if p.is_file(): assets.append((p,'comparison/'+row['backend'].replace(' ','_')+'-reference-left_candidate-right.png'))
            else: row['comparison_png_error']='file missing'
    if wants_evaluation:
        report['evaluation_pack']={'filename':evaluation.name,'status':'included','media_files':len(assets)}
        try:
            with zipfile.ZipFile(evaluation,'w',zipfile.ZIP_DEFLATED) as z:
                for p,name in assets: z.write(p,name,compress_type=zipfile.ZIP_STORED)
                z.writestr('report.json',json.dumps(report,indent=2,default=str))
                z.writestr('START_HERE.txt',report.get('evaluation_instructions','Local evaluation only. Compare standalone and SBS clips (reference on left), plus lossless PNG crops where available. See report.json for actual results and errors. Rate each temporal candidate 1-5. Share only the matching -report.zip and your ratings.\n'))
            log(f'Evaluation (keep local): {evaluation}')
        except Exception as e:
            evaluation.unlink(missing_ok=True)
            report['evaluation_pack'].update(status='failed',error=f'{type(e).__name__}: {str(e)[:1000]}')
            log(f'Evaluation write failed; individual media retained: {e}')
    def compact_zip(included):
        report['installed_source']={**sources,**{name:('included' if name in included else 'omitted: report size cap') for name in source_text}}
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for name in included: z.writestr('installed_source/'+name,source_text[name])
            z.writestr('report.json',json.dumps(report,indent=2,default=str))
        return buf.getvalue()
    # Always prioritize complete telemetry; never put media in the shareable report.
    included=list(source_text)
    payload=compact_zip(included)
    while len(payload)>REPORT_MAX_BYTES and included:
        included.remove(max(included,key=lambda name:len(source_text[name])))
        payload=compact_zip(included)
    if len(payload)>REPORT_MAX_BYTES:
        # Do not silently truncate telemetry or produce an oversized shareable ZIP.
        overflow=root/f'{run_id}-full-report.json'
        overflow.write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
        raise RuntimeError(f'Telemetry alone exceeds 5 MB compressed; full JSON retained locally at {overflow}')
    path.write_bytes(payload)
    log(f'Report (share this, {len(payload):,} bytes): {path}')
    return path

def save_comparison(ref,cand):
    # Downscaled overview plus 1:1 detail crops, including the largest mean-error region.
    from PIL import Image
    import folder_paths
    root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'
    root.mkdir(parents=True,exist_ok=True)
    h0,w0=ref.shape[1:3]
    scale=min(1.,1280/max(h0,w0))
    h,w=max(1,round(h0*scale)),max(1,round(w0*scale))
    a=ref[:1].detach().cpu().float()[...,:3]
    b=cand[:1].detach().cpu().float()[...,:3]
    top=torch.cat([resize(a,h,w)[0],resize(b,h,w)[0]],dim=1)
    side=min(384,h0,w0,w)
    crop=side
    # Pool error over non-overlapping windows to avoid selecting a single outlier pixel.
    error=(a-b).abs().mean(-1)[:,None]
    pool=F.avg_pool2d(error,kernel_size=crop,stride=max(1,crop//2))
    idx=int(pool.flatten().argmax())
    ny,nx=pool.shape[-2:]
    y=idx//nx*max(1,crop//2)
    x=idx%nx*max(1,crop//2)
    canvas=torch.ones((h+crop+8,w*2,3),dtype=torch.float32)
    canvas[:h]=top
    for offset,img in ((0,a),(w,b)):
        canvas[h+8:,offset:offset+crop]=img[0,y:y+crop,x:x+crop]
    path=root/f'v{VERSION}-comparison-{uuid.uuid4().hex[:10]}.png'
    Image.fromarray((canvas.clamp(0,1)*255).round().to(torch.uint8).numpy()).save(path,format="PNG")
    return str(path)

def export_temporal_media(items):
    import folder_paths
    root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{VERSION}-media-{uuid.uuid4().hex[:10]}'
    for name,frames,row,ref in items:
        row['diagnostic_media']={}
        for kind, left, right in [('standalone',frames,None)]+([('sbs',ref,frames)] if ref is not None else []):
            filename=f'{name}.mp4' if kind=='standalone' else f'{name}-reference-left.mp4'
            archive_name=f'{kind}/{filename}'
            try:
                interrupt()
                log(f'Encoding benchmark {archive_name} (HEVC CRF 8, native size)')
                media=encode_video(left,root/kind/filename,right,check_interrupt=interrupt)
                row['diagnostic_media'][kind]=dict(media,archive_name=archive_name)
            except Exception as e:
                if cancellation(e): raise
                row.setdefault('diagnostic_media_errors',{})[kind]=f'{type(e).__name__}: {str(e)[:1500]}'
                log(f'Benchmark media unavailable: {row["diagnostic_media_errors"][kind]}')
        if ref is not None:
            ix=next((e['frame'] for e in row['events'] if e['mode']=='reuse'),None)
            if ix is not None:
                try: row['comparison_png']=save_comparison(ref[ix:ix+1],frames[ix:ix+1])
                except Exception as e:
                    if cancellation(e): raise
                    row['comparison_png_error']=f'{type(e).__name__}: {str(e)[:500]}'
                    log(f'Comparison crop unavailable: {type(e).__name__}')


class KandinskyImageSRVideo:
    CATEGORY='image/upscaling/Kandinsky ImageSR Video'
    RETURN_TYPES=('IMAGE','AUDIO','FLOAT')
    RETURN_NAMES=('images','audio','fps')
    FUNCTION='upscale'
    DESCRIPTION='Local ImageSR video companion. Auto compares original math and joint model residency once per video. Temporal benchmark screens motion-guided residual reuse; reference frames are delivered. Connect VHS video_info (not its lazy AUDIO output) for automatic local-file audio.'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('KANDINSKY_SR',),'vae':('VAE',),'image':('IMAGE',),'upscale_by':([2,1,4],),'creativity':('INT',{'default':4,'min':0,'max':8}),'overlap':('FLOAT',{'default':.25,'min':0.,'max':.5,'step':.05}),'size_mode':(['Native scale','Exact - preserve input','Exact - efficient pre-resize'],),'output_width':('INT',{'default':0,'min':0,'max':16384}),'output_height':('INT',{'default':0,'min':0,'max':16384}),'execution':(['Auto','Original','Benchmark','Temporal benchmark','Precision benchmark'],),'fps':('FLOAT',{'default':30.,'min':.001,'max':1000.,'step':.001})},'optional':{'audio':('AUDIO',),'meta_batch':('VHS_BatchManager',),'video_info':('VHS_VIDEOINFO',)},'hidden':{'prompt':'PROMPT','unique_id':'UNIQUE_ID'}}
    @torch.inference_mode()
    def upscale(self,model,vae,image,upscale_by,creativity,overlap,size_mode,output_width,output_height,execution,fps,audio=None,meta_batch=None,video_info=None,prompt=None,unique_id=None):
        # Guard diagnostic work before any model inference or Meta Batch state changes.
        if execution == 'Temporal benchmark':
            if meta_batch is not None: raise ValueError('Temporal benchmark requires no Meta Batch')
            image=image[:8]
            if video_info is not None: video_info=dict(video_info,loaded_frame_count=len(image))
            if image.shape[-1]!=3: raise ValueError('Temporal benchmark requires RGB')
        if execution in ('Benchmark','Precision benchmark'):
            if meta_batch is not None: raise ValueError('Benchmark requires no Meta Batch connection')
            if len(image)>2:
                log(f'Benchmark: selecting first 2 of {len(image)} input frames; use fixed benchmark clip loader to avoid decoding extra frames')
                image=image[:2]
                # Metadata describes the original oversized input; avoid ambiguous audio.
                if video_info is not None:
                    video_info=dict(video_info)
                    video_info['loaded_frame_count']=len(image)
        if execution=='Precision benchmark' and (image.shape[-1]!=3 or size_mode!='Native scale' or upscale_by!=2): raise ValueError('Precision screen requires native x2 RGB')
        import nodes
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        if cls is None: raise RuntimeError('Install original LVNodes Kandinsky ImageSR first')
        upstream=cls()
        factor=int(upscale_by)
        h,w=map(int,image.shape[1:3])
        ih,iw,oh,ow=geometry(h,w,factor,size_mode,output_width,output_height)
        if len(image)==0: raise ValueError('Empty batch')
        fps=float(video_info.get('loaded_fps',fps)) if video_info is not None else float(fps)
        if not math.isfinite(fps) or fps<=0: raise ValueError('Invalid FPS')
        sig=(h,w,ih,iw,oh,ow,factor,creativity,overlap,execution,fps)
        state,final,store=batch_state(meta_batch,prompt,str(unique_id),audio,sig)
        frames_before=state['frames']
        first=state['chunks']==0
        total=getattr(meta_batch,'total_frames',len(image)) if meta_batch is not None else len(image)
        total=int(total) if isinstance(total,(int,float)) and math.isfinite(total) and total>0 else None
        log(f'v{VERSION} | chunk {state["chunks"]+1}, frames {frames_before+1}-{frames_before+len(image)} / {total or "?"}; final={final}')
        log(f'{w}x{h} -> neural input {iw}x{ih} -> {iw*factor}x{ih*factor} -> {ow}x{oh}; factor={factor}, creativity={creativity}, overlap={overlap}; playback={fps:.3f} fps')
        if (ih,iw)!=(h,w): log('Efficient target pre-resizes source; output detail may differ from native-scale processing')
        if abs(ow/oh-w/h)>0.005: log('Requested target changes aspect ratio (stretch, no hidden crop)')
        x=resize(image,ih,iw)
        device=torch.device(model.patcher.load_device)
        rows=[]
        chunks=[]
        done=0
        decision='Original'
        stage_probes=None
        temporal_media=[]
        if execution in ('Temporal benchmark','Precision benchmark') and (device.type!='cuda' or ih*iw*factor*factor>4_000_000): raise ValueError('Diagnostic screen requires CUDA and native neural output <=4 MP; use 720p x2')
        t0=time.perf_counter()
        backend=state['backend'] or 'Original'
        try:
            with quiet_loads():
                if first and execution=='Precision benchmark':
                    log('Precision screen: capture one real tile during warmup; independent FP8/NVFP4 layer probes; separate uninstrumented BF16 control')
                    probe=PrecisionProbe(interrupt,log)
                    warm,wr=phase_engine(grouped_candidate,upstream,model,vae,x[:1],factor,creativity,overlap,sync,interrupt,log,rectangular=True,transformer_fn=probe)
                    rows.append(dict(wr,trial='instrumented_warmup',note='Includes capture and precision replay; not baseline throughput'))
                    del warm
                    stage_probes=probe.report
                    correction=Correction(1.,'cuDNN')
                    base,br=phase_engine(grouped_candidate,upstream,model,vae,x,factor,creativity,overlap,sync,interrupt,log,rectangular=True,transformer_fn=correction)
                    rows.append(dict(br,trial='precision_bf16_control',correction=correction.telemetry()))
                    chunks.append(base)
                    done=len(x)
                    backend='Rectangular cuDNN BF16'
                    decision='Read-only layer probes; BF16 control delivered; no quantized full-model inference'
                elif first and execution=='Temporal benchmark':
                    log('Temporal screen: warm rectangle/cuDNN, full-frame reference, sharp residual transfer: phase-detail-sharp, bidirectional-sharp and adaptive-sharp (same max interval 4)')
                    def render(data):
                        correction=Correction(1.,'cuDNN')
                        out,row=phase_engine(grouped_candidate,upstream,model,vae,data,factor,creativity,overlap,sync,interrupt,log,rectangular=True,transformer_fn=correction)
                        row['correction']=correction.telemetry()
                        return out,row
                    warm,wr=render(x[:1])
                    rows.append(dict(wr,backend='Rectangular cuDNN warmup',trial='warmup'))
                    del warm
                    base,br=render(x)
                    rows.append(dict(br,backend='Rectangular cuDNN all frames',trial='temporal_control'))
                    base=base.detach().cpu().float()
                    temporal_media.append(('reference',base,rows[-1],None))
                    for name in ('phase-detail-sharp','bidirectional-sharp','adaptive-sharp'):
                        label='Temporal '+name
                        try:
                            if name=='phase-detail-sharp':
                                cand,cr=temporal_candidate(x,render,4,interrupt,lambda:sync(device),log,reuse=lambda a,y,b: residual_reuse(a,y,b,method='phase-detail',sharpen=True))
                                cr.update(transfer_method='phase-detail',temporal_direction='previous',sharpen=True)
                            else:
                                cand,cr=bidirectional_temporal_candidate(x,render,4,interrupt,lambda:sync(device),log,method='phase-detail',sharpen=True,adaptive=(name=='adaptive-sharp'))
                            cr.update(backend=label,trial=label,difference=diff(base,cand),quality=quality(base,cand,x))
                            for event in cr['events']:
                                ix=event['frame']
                                event['quality_vs_reference']=quality(base[ix:ix+1],cand[ix:ix+1],x[ix:ix+1])
                            cr['sharpen_active_frames']=sum(e.get('sharpen_active_fraction',0)>0 for e in cr['events'])
                            cr['adaptive_fast_frames']=sum(e.get('reuse_mode')=='adaptive-previous-only' for e in cr['events'])
                            temporal_media.append((name,cand,cr,base))
                            rows.append(cr)
                            log(f'{label}: {cr["fps"]:.3f} FPS; neural={cr["neural_frames"]}, reused={cr["reused_frames"]}; MAE={cr["difference"].get("mae")}')
                            del cand
                        except Exception as e:
                            if cancellation(e): raise
                            rows.append({'backend':label,'trial':label,'error':type(e).__name__+': '+str(e)[:500]})
                            clear_cache()
                            log(f'{label} rejected: {e}')
                    chunks.append(base)
                    done=len(x)
                    backend='Rectangular cuDNN all frames'
                    decision='User-rated 5/5 reference; temporal outputs diagnostic only; production unchanged'
                elif first and execution=='Benchmark' and device.type=='cuda':
                    log('Pareto screen: warm square control, matched full-resolution attention / rectangular / reduced-correction candidates, direct 3x target, trailing square control')
                    # Same 2 frames for native-resolution candidates. One-frame warmup and 3x tests.
                    def evaluate(label, data, f, rect=False, scale=1., att='default', conditioning=None, source=None, expected=None, pre_s=0.):
                        interrupt()
                        log(f'Benchmark: {label}, {len(data)} frame(s)')
                        correction=Correction(scale,att)
                        try:
                            before=memory_snapshot(device)
                            cand,cr=phase_engine(grouped_candidate,upstream,model,vae,data,f,creativity,overlap,sync,interrupt,log,rectangular=rect,conditioning_factor=conditioning,transformer_fn=correction)
                            cr.update(backend=label,trial=label,correction=correction.telemetry(),conditioning_factor=conditioning or f,output_hw=list(cand.shape[1:3]),preparation_s=pre_s,total_wall_s=cr['wall_s']+pre_s,memory_before=before,memory_after=memory_snapshot(device))
                            if expected is not None:
                                cr['difference']=diff(expected,cand)
                                cr['quality']=quality(expected,cand,source if source is not None else data)
                                if cr['difference'].get('same_shape') and not cr['difference'].get('exact'):
                                    try: cr['comparison_png']=save_comparison(expected,cand)
                                    except Exception as e: log(f'Comparison preview unavailable: {type(e).__name__}')
                            rows.append(cr)
                            log(f'{label}: {cr["total_wall_s"]/len(data):.3f}s/frame; tokens={correction.tokens}; MAE={cr.get("difference",{}).get("mae")}')
                            return cand
                        except Exception as e:
                            if cancellation(e): raise
                            rows.append({'trial':label,'backend':label,'error':type(e).__name__+': '+str(e)[:500],'engine':getattr(e,'engine_telemetry',None)})
                            log(f'{label}: rejected ({type(e).__name__}: {str(e)[:200]})')
                            clear_cache()
                            return None
                    warm=evaluate('Square warmup',x[:1],factor)
                    del warm
                    base=evaluate('Square control',x,factor)
                    if base is None:
                        base,br=grouped_candidate(upstream,model,vae,x,factor,creativity,overlap,sync,interrupt,log,group_size=2)
                        rows.append(dict(br,trial='grouped_fallback'))
                        backend='Grouped CPU'
                        decision='Direct engine failed; grouped fallback; candidates skipped'
                    else:
                        backend='Phase-managed VAE engine'
                        decision='Previously pixel-exact square engine delivery; all alternative candidates diagnostic only'
                        # Full square isolates SDPA. Rectangular cuDNN isolates geometry relative to it.
                        cand=evaluate('Square cuDNN',x,factor,att='cuDNN',expected=base)
                        attention='cuDNN' if cand is not None else 'default'
                        del cand
                        cand=evaluate('Rectangular '+attention,x,factor,rect=True,att=attention,expected=base)
                        rect_ok=cand is not None
                        del cand
                        for scale in (.75,.5):
                            cand=evaluate(f'Reduced correction {int(scale*100)}%',x,factor,rect=rect_ok,scale=scale,att=attention,expected=base)
                            del cand
                        # Compare equal target dimensions and same native x4 conditioning, not an invented timestep.
                        # Independent of the native-factor screen; one source frame only.
                        try:
                            H,W=target_geometry(h,w)
                            if H%4 or W%4: raise ValueError('3x screen requires target sides divisible by 4 for matched x4 control')
                            tick=time.perf_counter()
                            pre=resize(image[:1],H//4,W//4)
                            prep=time.perf_counter()-tick
                            target_ref=evaluate('3x target via x4 pre-resize',pre,4,att=attention,pre_s=prep)
                            del pre
                            tick=time.perf_counter()
                            direct=resize(image[:1],H,W)
                            prep=time.perf_counter()-tick
                            cand=evaluate('Direct 3x target x4 conditioning',direct,1,att=attention,conditioning=4,source=image[:1],expected=target_ref,pre_s=prep)
                            if target_ref is None and cand is not None: rows[-1]['quality_note']='No matched 4K control; speed/shape only'
                            del direct,cand,target_ref
                        except Exception as e:
                            if cancellation(e): raise
                            rows.append({'trial':'3x target screen','backend':'3x target screen','error':type(e).__name__+': '+str(e)[:500]})
                            clear_cache()
                        cand=evaluate('Square trailing control',x,factor,expected=base)
                        del cand
                    chunks.append(base)
                    done=len(x)
                elif first and execution=='Auto' and len(x)>=3 and device.type=='cuda':
                    # Warm-up is output frame 1, not thrown away. The next two frames are identical A/B inputs.
                    warm,wr=run(upstream,model,vae,x[:1],factor,creativity,overlap,'Original','Warmup')
                    chunks.append(warm)
                    rows.append(dict(wr,trial='warmup'))
                    done=1
                    sample=x[1:3]
                    log('A/B: original (wall only), 2 frames')
                    base,br=run(upstream,model,vae,sample,factor,creativity,overlap,'Original',None)
                    rows.append(dict(br,trial='baseline'))
                    chosen=base
                    log('A/B: joint residency (wall only), same 2 frames')
                    try:
                        cand,cr=run(upstream,model,vae,sample,factor,creativity,overlap,'Joint residency',None)
                        d=diff(base,cand)
                        rows.append(dict(cr,trial='candidate',difference=d))
                        if d.get('exact') and cr['wall_s']<.95*br['wall_s']:
                            backend='Joint residency'
                            chosen=cand
                            decision='Exact and >5% faster'
                        else: decision='Original retained: no exact >5% win'
                        log(f'A/B original={br["fps"]:.3f} FPS, residency={cr["fps"]:.3f} FPS, exact={d.get("exact")}; selected={backend}')
                        del cand
                    except Exception as e:
                        if cancellation(e): raise
                        rows.append({'trial':'candidate','error':type(e).__name__+': '+str(e)[:500]})
                        clear_cache()
                        decision='Residency unavailable; original fallback'
                        log(decision)
                    chunks.append(chosen)
                    done=3
                    del base,chosen
                elif first: decision='Original requested or insufficient frames/CUDA for A/B'
                state['backend']=backend
                if done<len(x):
                    log(f'Backend: {backend}; {len(x)-done} remaining frame(s)')
                    try: tail,tr=run(upstream,model,vae,x[done:],factor,creativity,overlap,backend,'ImageSR')
                    except Exception as e:
                        if cancellation(e) or backend=='Original': raise
                        log('Joint residency failed; retrying original on same remaining frames')
                        clear_cache()
                        backend='Original'
                        state['backend']=backend
                        tail,tr=run(upstream,model,vae,x[done:],factor,creativity,overlap,backend,'ImageSR fallback')
                    chunks.append(tail)
                    rows.append(dict(tr,trial='delivery'))
                out=chunks[0] if len(chunks)==1 else torch.cat(chunks,0)
                del chunks
                out=resize(out,oh,ow)
                sync(device)
                elapsed=time.perf_counter()-t0
                if len(out)!=len(image): raise RuntimeError('Frame count changed')
                # No probe tensors enter delivery or alter audio/video ordering.
                probe_s=0.0
            media_wall=0.0
            if temporal_media:
                media_start=time.perf_counter()
                export_temporal_media(temporal_media)
                temporal_media.clear()
                media_wall=time.perf_counter()-media_start
            state['frames']+=len(out)
            state['chunks']+=1
            result_audio=resolve_audio(state['audio'],final,state['frames'],fps)
            if final and state['audio'] is None and video_info is not None and execution not in ('Temporal benchmark','Precision benchmark'):
                result_audio=automatic_audio(video_info,prompt,str(unique_id),len(image),fps,meta_batch,state['frames'])
            report={'version':VERSION,'input_shape':list(image.shape),'neural_input':[ih,iw],'output_shape':list(out.shape),'factor':factor,'creativity':creativity,'overlap':overlap,'fps_playback':fps,'device':str(device),'backend':backend,'decision':decision,'chunk':state['chunks'],'frames_total_so_far':state['frames'],'final':final,'audio_present':result_audio is not None,'trials':rows,'stage_probes':stage_probes,'stage_probe_wall_s':(stage_probes.get('probe_wall_s',0.) if execution=='Precision benchmark' and stage_probes else probe_s),'diagnostic_media_wall_s':media_wall,'delivery_wall_including_ab_s':elapsed,'delivery_fps_including_ab':len(out)/elapsed,'torch_version':torch.__version__}
            if device.type=='cuda':
                report['gpu_name']=torch.cuda.get_device_name(device)
                report['gpu_total_bytes']=torch.cuda.get_device_properties(device).total_memory
            log(f'Output: {len(out)} frames, {fps:.3f} fps, audio={"present" if result_audio is not None else "None"}; delivery wall {elapsed:.2f}s ({len(out)/elapsed:.3f} FPS, includes A/B if first chunk; excludes stage probes)')
            if first or execution=='Benchmark':
                try: save_report(upstream,report)
                except Exception as e: log(f'Report write failed: {type(e).__name__}: {e}')
            if final and store is not None: store.pop(str(unique_id),None)
            return out,result_audio,fps
        except BaseException:
            if store is not None: store.pop(str(unique_id),None)
            raise
