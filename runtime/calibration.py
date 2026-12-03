"""Multi-clip sensitivity screen. BF16 activations, read-only independent native GEMMs.
One real center tile per clip; no activation archive or image reconstruction.
"""
import hashlib
import importlib.metadata
import inspect
import math
import statistics
import subprocess
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from . import precision
from .pareto import Correction
from .spatial import grouped_tile_plan
from .engine import PhaseVAE
from . import video as v
from .video_audio import _ffmpeg

ROLES=('self_attention.to_query','self_attention.to_key','self_attention.to_value',
       'self_attention.out_layer','feed_forward.in_layer','feed_forward.out_layer')
MIN_CASES=4
MAX_CASES=8
THRESHOLDS={'NVFP4':.04,'FP8':.02}
MIN_GPU_SPEEDUP=1.10

def parse_cases(text):
    cases=[]
    seen=set()
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('#'): continue
        fields=[p.strip() for p in line.split('|')]
        if len(fields)==1: label,path,frame=f'clip {len(cases)+1}',fields[0],0
        elif len(fields) in (2,3):
            label,path=fields[:2]
            frame=int(fields[2]) if len(fields)==3 else 0
        else: raise ValueError('Use path OR label | path | zero-based frame index')
        p=Path(path.strip('"')).expanduser().resolve()
        if not label or len(label)>100 or frame<0 or not p.is_file(): raise ValueError(f'Invalid calibration case {len(cases)+1}: check label, path and frame index')
        if p in seen: raise ValueError('Use different video files for independent calibration cases')
        seen.add(p)
        cases.append((label,p,frame))
    if not MIN_CASES<=len(cases)<=MAX_CASES: raise ValueError('Enter 4-8 distinct videos (6 recommended), one per line')
    return cases

def select_all(core):
    blocks=getattr(core,'visual_transformer_blocks',None)
    if blocks is None or not len(blocks): raise ValueError('Unknown transformer block layout')
    layers=[]
    for i,block in enumerate(blocks):
        found={name:mod for name,mod in block.named_modules() if isinstance(mod,torch.nn.Linear)}
        if set(found)!=set(ROLES) or any(type(m) is not torch.nn.Linear for m in found.values()):
            raise ValueError(f'Block {i}: unrecognized linear layout; refusing incomplete calibration')
        layers.extend((f'visual_transformer_blocks.{i}.{role}',found[role]) for role in ROLES)
    return layers

class TileProbe:
    def __init__(self,interrupt,log,timing=False):
        self.interrupt=interrupt
        self.log=log
        self.timing=timing
        self.rows=[]
        self.expected=[]
    def __call__(self,core,z,ti):
        selected=select_all(core)
        self.expected=[n for n,_ in selected]
        handles=[]
        seen=set()
        traced=set()
        def hook(name):
            def run(mod,args,out):
                self.interrupt()
                if name in seen: raise RuntimeError('Unexpected repeat linear call: '+name)
                seen.add(name)
                try:
                    if len(args)!=1 or not isinstance(args[0],torch.Tensor) or not isinstance(out,torch.Tensor): raise ValueError('Unexpected linear input/output')
                    with torch.cuda.device(mod.weight.device):
                        row=precision.probe_layer(name,mod,args[0].detach(),out.detach(),self.interrupt,
                            trace_modes=({'FP8','NVFP4'}-traced) if self.timing else (),
                            timing_warm=1,timing_reps=3 if self.timing else 0)
                    traced.update(k for k,val in row['modes'].items() if 'trace' in val)
                except Exception as e:
                    if v.cancellation(e): raise
                    row={'layer':name,'error':f'{type(e).__name__}: {str(e)[:300]}'}
                self.rows.append(row)
                if len(self.rows)%30==0 or len(self.rows)==len(selected): self.log(f'Calibration layers {len(self.rows)}/{len(selected)}')
            return run
        try:
            for name,mod in selected: handles.append(mod.register_forward_hook(hook(name)))
            return Correction(1.,'cuDNN')(core,z,ti)
        finally:
            for h in handles:h.remove()
            self.rows.extend({'layer':n,'error':'not reached'} for n in self.expected if n not in seen)


def normalize_frame(image,count,meta):
    if not isinstance(image,torch.Tensor): raise ValueError('Decoder did not return an IMAGE tensor')
    meta['decoded_shape']=list(image.shape)
    meta['decoded_count']=count
    if image.ndim!=4 or len(image)!=1 or count!=1 or min(image.shape[1:3])<1 or image.shape[-1] not in (1,3,4):
        raise ValueError(f'Expected one HWC frame with 1, 3 or 4 channels; got {list(image.shape)}, count={count}')
    image=image.detach().to('cpu',torch.float32)
    if not torch.isfinite(image).all():raise ValueError('Nonfinite decoded pixels')
    channels=image.shape[-1]
    if channels==1:image=image.repeat(1,1,1,3)
    elif channels==4:image=image[...,:3]
    meta['channel_conversion']={1:'grayscale repeated to RGB',3:'none',4:'alpha discarded; RGB retained'}[channels]
    return image.contiguous()


def decode_ffmpeg(path,frame):
    # PNG carries the exact decoded dimensions without requiring ffprobe.
    # Select by decoded frame number (not time); no audio, scaling, or FPS conversion.
    import cv2
    import numpy as np
    exe=_ffmpeg()
    if not exe:raise RuntimeError('FFmpeg executable not available')
    args=[exe,'-nostdin','-hide_banner','-loglevel','error','-protocol_whitelist','file,pipe',
          '-i',str(path),'-map','0:V:0','-an','-sn','-dn','-vf',f'select=eq(n\\,{frame})',
          '-frames:v','1','-vsync','0','-pix_fmt','rgb24','-c:v','png','-threads','1','-f','image2pipe','pipe:1']
    result=subprocess.run(args,capture_output=True,timeout=300,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode or not result.stdout:
        raise RuntimeError('FFmpeg frame decode failed or frame index beyond end: '+result.stderr.decode('utf-8','replace')[-400:])
    decoded=cv2.imdecode(np.frombuffer(result.stdout,np.uint8),cv2.IMREAD_COLOR)
    if decoded is None:raise RuntimeError('FFmpeg returned unreadable PNG')
    rgb=cv2.cvtColor(decoded,cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).unsqueeze(0).float().div_(255)


def decode_case(loader,path,frame,case):
    attempts=[]
    case['decode_attempts']=attempts
    case['container_extension']=path.suffix.lower()
    if loader is not None:
        attempt={'decoder':'VHS'}
        attempts.append(attempt)
        try:
            data=loader().load_video(video=str(path),force_rate=0,custom_width=0,custom_height=0,frame_load_cap=1,skip_first_frames=frame,select_every_nth=1,format='AnimateDiff')
            image,count,_,info=data
            del data,_
            image=normalize_frame(image,count,attempt)
            attempt['status']='complete'
            case['decoder']='VHS'
            case['loaded_fps']=info.get('loaded_fps') if isinstance(info,dict) else None
            if isinstance(info,dict):case['source_metadata']={k:info[k] for k in ('source_width','source_height','source_fps','loaded_width','loaded_height') if k in info}
            return image
        except Exception as e:
            if v.cancellation(e):raise
            attempt.update(status='failed',error=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:500]}')
    v.interrupt()
    attempt={'decoder':'FFmpeg'}
    attempts.append(attempt)
    try:
        image=normalize_frame(decode_ffmpeg(path,frame),1,attempt)
        attempt['status']='complete'
        case['decoder']='FFmpeg'
        case['loaded_fps']=None
        return image
    except Exception as e:
        if v.cancellation(e):raise
        attempt.update(status='failed',error=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:500]}')
        raise RuntimeError('No decoder produced the requested frame; see decode_attempts') from e


def center_tile(K,image,tile,overlap):
    h,w=map(int,image.shape[1:3])
    rectangular=True
    try:th,tw,lh,lw,ph,pw,tops,lefts=grouped_tile_plan(K,h,w,2,tile,overlap,True)
    except ValueError as e:
        if 'No smaller aligned tile shape' not in str(e):raise
        rectangular=False
        th,tw,lh,lw,ph,pw,tops,lefts=grouped_tile_plan(K,h,w,2,tile,overlap,False)
    top=min(tops,key=lambda t:abs(t+lh/2-h/2))
    left=min(lefts,key=lambda t:abs(t+lw/2-w/2))
    x=image[0,top:top+lh,left:left+lw,:3].detach().to('cpu',torch.float32).permute(2,0,1)[None]
    if x.shape[-2:]!=(lh,lw):x=F.pad(x,(0,lw-x.shape[-1],0,lh-x.shape[-2]),mode='replicate')
    px=F.interpolate(x,size=(th,tw),mode='bicubic',align_corners=False).clamp(0,1).permute(0,2,3,1).contiguous()
    return px,{'source_tile_xywh':[left,top,lw,lh],'neural_tile_hw':[th,tw],'source_hw':[h,w],'tiles_in_reference':len(tops)*len(lefts),'rectangular_tile':rectangular}


def calibrate_tile(upstream,model,vae,image,creativity,overlap,probe):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    mod=inspect.getmodule(type(upstream))
    K=mod.K
    px,geometry=center_tile(K,image,int(model.tile),overlap)
    proxy=PhaseVAE(vae,device,mm,v.sync)
    z=(proxy.encode(px).float()*K.VAE_SCALE).to('cpu',torch.float32)
    t=K.resolve_t(2,creativity,model.baked)
    ti=torch.tensor([K.t_index(t,model.baked)],dtype=torch.long,device=device)
    mm.load_models_gpu([model.patcher],memory_required=mod.STEP_MEMORY,force_full_load=True)
    v.sync(device)
    started=time.perf_counter()
    y=probe(model.patcher.model,z.to(device,torch.float32),ti)
    v.sync(device)
    if not torch.isfinite(y).all(): raise ValueError('Nonfinite original BF16 correction')
    return dict(geometry,latent_shape=list(z.shape),timestep=ti.cpu().tolist(),instrumented_transformer_wall_s=time.perf_counter()-started,vae=proxy.telemetry())


def summarize(cases,expected,thresholds=None):
    thresholds=THRESHOLDS if thresholds is None else thresholds
    # Every requested case must be valid and independently decoded. Missing results are never treated as low error.
    valid=[c for c in cases if c.get('status')=='complete']
    enough=len(valid)>=MIN_CASES and len(valid)==len(cases)
    indexes=[{r['layer']:r for r in c.get('layers',[])} for c in valid]
    results=[]
    totals={'BF16':0,'FP8':0,'NVFP4':0}
    for name in expected:
        rows=[i.get(name,{}) for i in indexes]
        macs=sum(math.prod(r['mkn']) for r in rows if 'mkn' in r)
        entry={'layer':name,'sampled_linear_macs':macs,'cases_expected':len(cases),'modes':{}}
        for mode,limit in thresholds.items():
            vals=[]
            speeds=[]
            hosts=[]
            case_errors=[]
            for c,r in zip(valid,rows):
                d=r.get('modes',{}).get(mode,{})
                err=d.get('error_vs_captured',{}).get('relative_rmse')
                if d.get('error') or not d.get('status') or err is None or not math.isfinite(err): continue
                vals.append(err)
                case_errors.append({'case_id':c['case_id'],'relative_rmse':err})
                if isinstance(d.get('speedup_dynamic_gpu'),(int,float)):speeds.append(d['speedup_dynamic_gpu'])
                if isinstance(d.get('speedup_dynamic_host'),(int,float)):hosts.append(d['speedup_dynamic_host'])
            worst=max(vals,default=None)
            ok=enough and len(vals)==len(cases) and worst is not None and worst<=limit and bool(speeds) and min(speeds)>=MIN_GPU_SPEEDUP
            entry['modes'][mode]={'successful_cases':len(vals),'worst_relative_rmse':worst,'median_relative_rmse':statistics.median(vals) if vals else None,'min_relative_rmse':min(vals,default=None),'worst_case_id':max(case_errors,key=lambda a:a['relative_rmse'])['case_id'] if vals else None,'gpu_speedup_min_measured':min(speeds,default=None),'host_speedup_min_measured':min(hosts,default=None),'eligible':ok}
        # Prefer faster format when both qualify; numerical threshold is deliberately provisional.
        eligible=[m for m in thresholds if entry['modes'][m]['eligible']]
        chosen=max(eligible,key=lambda m:entry['modes'][m]['gpu_speedup_min_measured']) if eligible else 'BF16'
        entry['proposed_precision']=chosen
        totals[chosen]+=macs
        results.append(entry)
    total=sum(totals.values())
    return {'policy_status':'provisional; independent layer screen only' if enough else 'incomplete; no low-precision assignments',
            'rules':{'min_distinct_cases':MIN_CASES,'all_requested_cases_required':True,'worst_relative_rmse_limits':thresholds,'minimum_measured_gpu_speedup':MIN_GPU_SPEEDUP,'timing_scope':'first completed case only; 1 warmup / 3 samples per layer, not full-model speed'},
            'completed_cases':len(valid),'requested_cases':len(cases),'layers':results,
            'proposed_layer_counts':{m:sum(r['proposed_precision']==m for r in results) for m in totals},
            'observed_macs_by_precision':totals,'observed_linear_mac_fraction':{m:n/total if total else None for m,n in totals.items()},'mac_scope':'sum of observed M*K*N per linear across completed cases, excludes attention matmul and other transformer operations'}

class ImageSRPrecisionCalibration:
    CATEGORY='image/upscaling/Kandinsky ImageSR Video'
    RETURN_TYPES=()
    FUNCTION='calibrate'
    OUTPUT_NODE=True
    DESCRIPTION='Read-only precision calibration across 4-8 different clips. Paste one local path per line, or label | path | zero-based frame index. Produces a single diagnostic ZIP; no images or checkpoint writes.'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('KANDINSKY_SR',),'vae':('VAE',),'clips':('STRING',{'default':'','multiline':True}), 'creativity':('INT',{'default':4,'min':0,'max':8}),'overlap':('FLOAT',{'default':.25,'min':0.,'max':.5,'step':.05})}}
    @classmethod
    def IS_CHANGED(cls,**kwargs):return float('nan')
    @torch.inference_mode()
    def calibrate(self,model,vae,clips,creativity,overlap):
        import nodes
        cases=parse_cases(clips)
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('Calibration requires CUDA BF16 model')
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install existing LVNodes')
        upstream=cls()
        expected=[n for n,_ in select_all(model.patcher.model)]
        report={'version':v.VERSION,'kind':'multiclip_precision_calibration','scope':'one actual center tile per video, native x2, independent BF16-input layer comparisons; not end-to-end quantization','expected_layers':expected,'block_count':len(expected)//6,'creativity':creativity,'overlap':overlap,'torch_version':torch.__version__,'gpu_name':torch.cuda.get_device_name(device),'cases':[],'trials':[]}
        try:report['comfy_kitchen_version']=importlib.metadata.version('comfy-kitchen')
        except importlib.metadata.PackageNotFoundError:report['comfy_kitchen_version']='not installed'
        fingerprints=set()
        timing_done=False
        started=time.perf_counter()
        for idx,(label,path,frame) in enumerate(cases):
            v.interrupt()
            v.log(f'Calibration case {idx+1}/{len(cases)}: {label} (frame {frame})')
            tick=time.perf_counter()
            case={'case_id':idx+1,'label':label,'frame_index_requested':frame,'status':'failed'}
            probe=TileProbe(v.interrupt,v.log,timing=not timing_done)
            try:
                image=decode_case(loader,path,frame,case)
                case['source_shape']=list(image.shape)
                v.log(f"Calibration decoded {image.shape[2]}x{image.shape[1]} via {case['decoder']}; one native tile only")
                fingerprint=hashlib.sha256(image.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
                if fingerprint in fingerprints:raise ValueError('Duplicate decoded frame; choose distinct material')
                case['frame_sha256']=fingerprint
                case.update(calibrate_tile(upstream,model,vae,image,creativity,overlap,probe))
                if {r['layer'] for r in probe.rows}!=set(expected) or len(probe.rows)!=len(expected):raise RuntimeError('Incomplete layer coverage')
                fingerprints.add(fingerprint)
                case['status']='complete'
                timing_done=True
            except Exception as e:
                if v.cancellation(e):raise
                case['error']=f'{type(e).__name__}: {str(e).replace(str(path), "<clip>")[:500]}'
                v.clear_cache()
                v.log('Calibration case failed: '+case['error'])
            finally:
                case['layers']=probe.rows
                case['layer_rows']=len(probe.rows)
                case['expected_layer_rows']=len(expected)
                case['timing_attempted']=probe.timing
                case['wall_s']=time.perf_counter()-tick
                report['cases'].append(case)
        report['calibration_wall_s']=time.perf_counter()-started
        report['summary']=summarize(report['cases'],expected)
        report['policy_sweep']={}
        for name,limits in [('conservative',THRESHOLDS),('balanced',{'NVFP4':.06,'FP8':.03}),('aggressive',{'NVFP4':.10,'FP8':.04})]:
            r=summarize(report['cases'],expected,limits)
            report['policy_sweep'][name]={k:r[k] for k in ('policy_status','rules','proposed_layer_counts','observed_linear_mac_fraction')}
            report['policy_sweep'][name]['assignments']={x['layer']:x['proposed_precision'] for x in r['layers']}
        path=v.save_report(upstream,report)
        v.log(f"Calibration coverage: {report['summary']['completed_cases']}/{len(cases)} clips; "+report['summary']['policy_status'])
        v.log('Calibration proposed layer counts: '+str(report['summary']['proposed_layer_counts']))
        return {'ui':{'text':[str(path)]},'result':()}
