"""Held-out still-frame screen. Full-frame reference plus five independent precision modes."""
import hashlib
import importlib.metadata
import math
import time
import uuid
from pathlib import Path
import torch
from . import video as v
from .calibration import decode_case
from .quantized import MODES, load_policy, validate_layout, QuantizedCorrection
from .spatial import grouped, grouped_tile_plan
from .engine import phase_engine
from .pareto import Correction, quality, memory_snapshot
import inspect

LIMITS=('Fit 720p (no upscale)','Native (up to 4 MP output)')

def parse_clips(text):
    cases=[]
    seen=set()
    for line in text.splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        fields=[p.strip() for p in line.split('|')]
        if len(fields)==1:label,path,frame=f'clip {len(cases)+1}',fields[0],0
        elif len(fields) in (2,3):
            label,path=fields[:2]
            frame=int(fields[2]) if len(fields)==3 else 0
        else:raise ValueError('Use path OR label | path | zero-based first frame index')
        path=Path(path.strip('"')).expanduser().resolve()
        if not path.is_file() or path in seen or frame<0 or not label or len(label)>100:raise ValueError(f'Invalid or duplicate clip {len(cases)+1}')
        seen.add(path)
        cases.append((label,path,frame))
    if not 1<=len(cases)<=3:raise ValueError('Enter 1-3 distinct held-out video paths (3 recommended)')
    return cases

def working_size(h,w,limit):
    if limit==LIMITS[0]:
        H,W=(720,1280) if w>=h else (1280,720)
        scale=min(1,H/h,W/w)
        return max(1,math.floor(h*scale)),max(1,math.floor(w*scale))
    if limit!=LIMITS[1]:raise ValueError('Unknown size limit')
    if 4*h*w>4_000_000:raise ValueError('Native mode exceeds 4 MP output; select Fit 720p')
    return h,w

def decode_pair(loader,path,first,limit,case,calibration_hashes):
    frames=[]
    case['decodes']=[]
    for index in (first,first+1):
        v.interrupt()
        meta={'frame_index':index}
        case['decodes'].append(meta)
        x=decode_case(loader,path,index,meta)
        digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        meta['frame_sha256']=digest
        if digest in calibration_hashes:raise ValueError('Exact calibration frame reused; choose held-out footage')
        h,w=x.shape[1:3]
        meta['source_hw']=[h,w]
        H,W=working_size(h,w,limit)
        meta['working_hw']=[H,W]
        frames.append(v.resize(x,H,W))
    if frames[0].shape!=frames[1].shape:raise ValueError('Frame dimensions changed within selected pair')
    return torch.cat(frames,dim=0)

def write_png(path,arr):
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True)
    # OpenCV encodes RGB via BGR; explicit conversion. imencode handles Unicode Windows paths.
    ok,buf=cv2.imencode('.png',np.ascontiguousarray(arr[...,::-1]),[cv2.IMWRITE_PNG_COMPRESSION,3])
    if not ok:raise RuntimeError('PNG encoding failed')
    path.write_bytes(buf.tobytes())

def export_images(root,case_id,first,mode,out,reference,row):
    tick=time.perf_counter()
    row['diagnostic_media']={}
    row['diagnostic_media_errors']=[]
    for i,image in enumerate(out):
        v.interrupt()
        stem=f'clip-{case_id:02d}/frame-{first+i:06d}'
        files=[(f'{stem}/{mode}.png',image)]
        # Separate, fixed-scale grayscale absolute-error maps: white = 0.0625 mean RGB error.
        if reference is not None:
            err=(image-reference[i]).abs().mean(-1,keepdim=True).mul(16).clamp(0,1).expand_as(image)
            files.append((f'diagnostics/{stem}/{mode}-error-x16.png',err))
        for rel,tensor in files:
            try:
                path=root/rel
                arr=tensor.detach().cpu().float().clamp(0,1).mul(255).round().to(torch.uint8).numpy()
                write_png(path,arr)
                row['diagnostic_media'][rel]={'path':str(path),'archive_name':rel,'bytes':path.stat().st_size,'width':int(arr.shape[1]),'height':int(arr.shape[0]),'encoding':'lossless PNG RGB8'}
            except Exception as e:
                if v.cancellation(e):raise
                row['diagnostic_media_errors'].append({'file':rel,'error':f'{type(e).__name__}: {str(e)[:300]}'})
    row['diagnostic_media_wall_s']=time.perf_counter()-tick

def render(upstream,model,vae,x,creativity,overlap,mode,policy,rectangular,share_qkv=False,vae_optimization="existing"):
    device=torch.device(model.patcher.load_device)
    fn=Correction(1.,'cuDNN') if mode=='BF16' else QuantizedCorrection(mode,policy,v.interrupt,v.sync,share_qkv=share_qkv)
    v.sync(device)
    start=time.perf_counter()
    before=memory_snapshot(device)
    y,row=phase_engine(grouped,upstream,model,vae,x,2,creativity,overlap,v.sync,v.interrupt,v.log,rectangular=rectangular,transformer_fn=fn,vae_optimization=vae_optimization)
    y=y.detach().cpu().float()
    v.sync(device)
    elapsed=time.perf_counter()-start
    if y.shape!=(len(x),x.shape[1]*2,x.shape[2]*2,3) or not torch.isfinite(y).all():raise ValueError('Invalid full-frame reconstruction')
    info=fn.telemetry()
    pack=info.get('weight_pack_wall_s',0.)
    if mode!='BF16':
        expected=len(x)*row['tiles_per_frame']
        if info['transformer_tiles']!=expected:raise RuntimeError('Unexpected number of quantized transformer invocations')
        for fmt,count in info['assigned_layers'].items():
            if fmt!='BF16' and info['quantized_calls'].get(fmt,0)!=count*expected:raise RuntimeError('Incomplete format execution')
    if share_qkv and mode!='BF16':
        if not sum(info['activation_cache_hits'].values()):raise RuntimeError('No QKV quantization sharing occurred')
        if sum(info['activation_pack_calls'].values())+sum(info['activation_cache_hits'].values())!=sum(info['quantized_calls'].values()):raise RuntimeError('Activation quantization accounting mismatch')
    if vae_optimization!='existing':
        batches=row['engine']['core_batch_sizes']
        expected=len(x)*row['tiles_per_frame']
        if any(sum(batches[p])!=expected for p in ('encode','decode')):raise RuntimeError('Incomplete VAE tile execution')
        if vae_optimization=='channels-last-b2' and not all(2 in batches[p] for p in ('encode','decode')):raise RuntimeError('Batch-2 VAE was not exercised in both phases')
        if vae_optimization=='channels-last-encode-b2' and (2 not in batches['encode'] or any(b!=1 for b in batches['decode'])):raise RuntimeError('Encode-only batch-2 VAE was not exercised')
    row.update(precision=mode,vae_optimization=vae_optimization,quantization=info,measured_wall_including_pack_s=elapsed,weight_pack_wall_s=pack,
               estimated_wall_excluding_pack_s=max(elapsed-pack,0),fps_including_pack=len(x)/elapsed,
               estimated_fps_excluding_pack=len(x)/max(elapsed-pack,1e-9),memory_before=before,memory_after=memory_snapshot(device))
    return y,row

class ImageSRPrecisionImages:
    CATEGORY='image/upscaling/Kandinsky ImageSR Video'
    RETURN_TYPES=()
    FUNCTION='evaluate'
    OUTPUT_NODE=True
    DESCRIPTION='Full-frame held-out precision benchmark. BF16 and five independently quantized candidates. Standalone PNG evaluation and compact report; no model writes.'
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'model':('KANDINSKY_SR',),'vae':('VAE',),'clips':('STRING',{'default':'','multiline':True}),'input_limit':(list(LIMITS),),'creativity':('INT',{'default':4,'min':0,'max':8}),'overlap':('FLOAT',{'default':.25,'min':0.,'max':.5,'step':.05})}}
    @classmethod
    def IS_CHANGED(cls,**kwargs):return float('nan')
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap):
        import nodes,folder_paths
        cases=parse_clips(clips)
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('Precision reconstruction requires CUDA BF16 model')
        policy=load_policy()
        validate_layout(model.patcher.model,policy)
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install original LVNodes')
        upstream=cls()
        K=inspect.getmodule(type(upstream)).K
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-stills-{uuid.uuid4().hex[:10]}'
        report={'version':v.VERSION,'kind':'heldout_full_transformer_precision','calibration_run_id':policy['calibration_run_id'],'calibration_report_sha256':policy['calibration_report_sha256'],'input_limit':input_limit,'creativity':creativity,'overlap':overlap,'factor':2,'torch_version':torch.__version__,'gpu_name':torch.cuda.get_device_name(device),'cases':[],'trials':[],'evaluation_instructions':'Open PNGs from the same clip/frame directory in separate maximized windows and Alt-Tab. BF16.png is the reference. All variants use the same RGB8 PNG encoding, dimensions and framing. No SBS or crops. Diagnostics directory contains absolute RGB difference maps (16x, white means mean absolute error >= 0.0625); not a perceptual quality score. Share only the matching -report.zip plus ratings 1-5 for each successful precision mode. See report.json for failed candidates and decode/resizing information.\n'}
        try:report['comfy_kitchen_version']=importlib.metadata.version('comfy-kitchen')
        except importlib.metadata.PackageNotFoundError:report['comfy_kitchen_version']='not installed'
        report['calibration_settings_match']=creativity==policy['creativity'] and overlap==policy['overlap'] and torch.__version__==policy['torch_version'] and report['comfy_kitchen_version']==policy['comfy_kitchen_version']
        start=time.perf_counter()
        warm_done=False
        for case_id,(label,path,first) in enumerate(cases,1):
            case={'case_id':case_id,'label':label,'first_frame':first,'status':'failed'}
            report['cases'].append(case)
            try:
                v.interrupt()
                x=decode_pair(loader,path,first,input_limit,case,set(policy['calibration_frame_sha256']))
                h,w=x.shape[1:3]
                rect=True
                try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
                except ValueError as e:
                    if 'No smaller aligned tile shape' not in str(e):raise
                    rect=False
                case['working_shape']=list(x.shape)
                case['rectangular']=rect
                if not warm_done:
                    v.log('Warmup: BF16, one frame')
                    warm,wr=render(upstream,model,vae,x[:1],creativity,overlap,'BF16',policy,rect)
                    del warm
                    report['trials'].append(dict(wr,case_id=case_id,trial='warmup'))
                    warm_done=True
                v.log(f'Precision clip {case_id}/{len(cases)}: BF16 reference, {w}x{h} -> {w*2}x{h*2}')
                base,br=render(upstream,model,vae,x,creativity,overlap,'BF16',policy,rect)
                br.update(case_id=case_id,trial='reference',status='complete')
                report['trials'].append(br)
                export_images(root,case_id,first,'BF16',base,None,br)
                for mode in MODES:
                    v.interrupt()
                    v.log(f'Precision clip {case_id}: {mode}')
                    try:
                        cand,row=render(upstream,model,vae,x,creativity,overlap,mode,policy,rect)
                        row.update(case_id=case_id,trial=mode,status='complete',quality=quality(base,cand,x),per_frame=[quality(base[i:i+1],cand[i:i+1],x[i:i+1]) for i in range(len(x))],speedup_including_pack=br['measured_wall_including_pack_s']/row['measured_wall_including_pack_s'],estimated_speedup_excluding_pack=br['measured_wall_including_pack_s']/max(row['estimated_wall_excluding_pack_s'],1e-9))
                        report['trials'].append(row)
                        export_images(root,case_id,first,mode,cand,base,row)
                        del cand
                    except Exception as e:
                        if v.cancellation(e):raise
                        report['trials'].append({'case_id':case_id,'trial':mode,'status':'failed','error':f'{type(e).__name__}: {str(e)[:600]}'})
                        v.log(f'{mode} failed: {e}')
                        v.clear_cache()
                # Detect leaked patches and run-order variation without exporting redundant images.
                trailing,tr=render(upstream,model,vae,x,creativity,overlap,'BF16',policy,rect)
                tr.update(case_id=case_id,trial='trailing_BF16',status='complete',difference=v.diff(base,trailing))
                report['trials'].append(tr)
                del trailing,base,x
                case['status']='complete' if all(any(r.get('case_id')==case_id and r.get('trial')==m and r.get('status')=='complete' and not r.get('diagnostic_media_errors') for r in report['trials']) for m in ('reference',*MODES)) else 'partial'
            except Exception as e:
                if v.cancellation(e):raise
                case['error']=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:600]}'
                v.log('Precision clip failed: '+case['error'])
                v.clear_cache()
        report['total_wall_before_archive_s']=time.perf_counter()-start
        path=v.save_report(upstream,report)
        return {'ui':{'text':[str(path)]},'result':()}
