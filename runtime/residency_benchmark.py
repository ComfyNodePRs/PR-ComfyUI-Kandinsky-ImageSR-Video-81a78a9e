"""Private packed residency and strict compiled-VAE screen. No CUDA Graphs."""
import inspect
import time
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p, lifecycle as life
from .execution import capabilities, Unavailable, RestoreFailure, ExecutionVAE
from .execution_benchmark import render
from .quantized import load_policy,validate_layout
from .packed_replica import PackedReplica
from .engine import PhaseVAE
from .spatial import grouped,grouped_tile_plan
from .pareto import quality,memory_snapshot
from .combined import acceptable_vae

FRAMES=8
GROUP=4

def source_stats(x):
    return [{'mean':float(f.mean()),'std':float(f.std()),'near_black_fraction':float((f.amax(-1)<.025).float().mean())} for f in x]

def private_render(upstream,model,vae,x,creativity,overlap,rect,replica,backend="existing"):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    proxy=PhaseVAE(vae,device,mm,v.sync) if backend=="existing" else ExecutionVAE(vae,device,mm,v.sync,backend=backend)
    before=memory_snapshot(device)
    tick=time.perf_counter()
    try:
        out,row=grouped(upstream,model,proxy,x,2,creativity,overlap,v.sync,v.interrupt,v.log,group_size=GROUP,rectangular=rect,transformer_fn=replica,private_transformer=replica.core)
        out=out.detach().cpu().float()
        v.sync(device)
    finally:
        if isinstance(proxy,ExecutionVAE):proxy.close_acceleration()
    elapsed=time.perf_counter()-tick
    if tuple(out.shape)!=(len(x),x.shape[1]*2,x.shape[2]*2,3) or not torch.isfinite(out).all():raise RuntimeError('Invalid packed reconstruction')
    info=replica.telemetry()
    q=info['quantization']
    expected=len(x)*row['tiles_per_frame']
    if q['transformer_tiles']!=expected or q['quantized_calls'].get('NVFP4')!=expected*q['packed_layers'] or row['explicit_transformer_load_calls']!=0:raise RuntimeError('Private execution accounting mismatch')
    if backend!='existing' and any(sum(r['delivered_calls'] for r in proxy.accel_rows if r['phase']==phase)!=expected for phase in ('encode','decode')):raise RuntimeError('Incomplete compiled VAE execution')
    row.update(precision='private-NVFP4',engine=proxy.telemetry(),replica=info,measured_wall_including_pack_s=elapsed,setup_wall_s=info['setup_wall_s'],cold_total_wall_s=elapsed+info['setup_wall_s'],memory_before=before,memory_after=memory_snapshot(device))
    return out,row


def run_screen(x,run,make_private,run_private,report,device,cleanup=life.release):
    trials=report['trials']
    controls=report['controls']
    sample=x[:GROUP]
    saved={}
    def trial(name,data,mode='BF16',backend='existing',ref=None,private=False):
        v.interrupt()
        v.log('Residency '+name)
        row={'trial':name,'status':'running','frames':len(data)}
        trials.append(row)
        try:
            if private:
                replica=make_private()
                try:out,detail=run_private(data,replica,backend)
                finally:
                    t=time.perf_counter()
                    replica.close()
                    release_s=time.perf_counter()-t
                detail['release_wall_s']=release_s
                detail['cold_total_wall_s']+=release_s
                row['memory_after_private_close']=life.snapshot(device)
            else:out,detail=run(data,mode,backend)
            row.update(detail,status='complete',output_sha256=life.hashes(out))
            if ref is not None:
                row['per_frame']=[quality(ref[i:i+1],out[i:i+1],data[i:i+1]) for i in range(len(out))]
                row['exact_vs_reference']=all(q.get('exact',False) for q in row['per_frame'])
            return out,row
        except BaseException as e:
            row.update(status='interrupted' if v.cancellation(e) else 'skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:800]}',execution_telemetry=getattr(e,'execution_telemetry',None))
            if not isinstance(e,Exception) or v.cancellation(e) or isinstance(e,RestoreFailure):raise
            return None,row
    warm,wr=trial('warmup-BF16',sample)
    del warm
    if wr['status']!='complete':return saved
    initial,ir=trial('initial-BF16',sample)
    if initial is None:return saved
    def control(name):
        y,r=trial(name,sample)
        if y is None:
            report['stop_reason']='Recovery control failed'
            return False
        r['exact_vs_initial']=r['output_sha256']==ir['output_sha256']
        result=life.recovery_check(r,ir)
        controls.append(dict(trial=name,**result))
        if not result['passed']:
            report['stop_reason']='Matched BF16 control degraded; restart ComfyUI before new experiment'
            report['recovery_cleanup']=cleanup(device)
        return result['passed']
    base,br=trial('BF16',x)
    if base is None:return saved
    saved['BF16']=base[:2].clone()
    if not control('control-after-BF16'):return saved
    eager,er=trial('eager-NVFP4',x,'NVFP4',ref=base)
    if eager is not None:saved['eager-NVFP4']=eager[:2].clone()
    if not control('control-after-eager'):return saved
    if eager is None:return saved
    private,pr=trial('private-NVFP4',x,'NVFP4',ref=eager,private=True)
    if private is not None:
        saved['private-NVFP4']=private[:2].clone()
        pr['speedup_steady_vs_eager']=er['measured_wall_including_pack_s']/pr['measured_wall_including_pack_s']
        pr['speedup_cold_vs_eager']=er['measured_wall_including_pack_s']/pr['cold_total_wall_s']
        pr['qualified']=pr['exact_vs_reference'] and pr['speedup_steady_vs_eager']>1.05
        del private
    if not control('control-after-private'):return saved
    options=[]
    cap=report['capabilities']
    for backend,available in [('tensorrt',cap['torch_tensorrt']['present'] and cap['tensorrt']['present']),('inductor',cap['torch_compile_api'] and cap['triton']['present'])]:
        if not available:
            trials.append({'trial':'VAE-'+backend,'status':'skipped','reason':'Required runtime not detected; no automatic installation'})
            continue
        y,r=trial('VAE-'+backend,sample,backend=backend,ref=initial)
        if y is not None:
            saved['VAE-'+backend]=y[:2].clone()
            r['warm_wall_estimate_s']=r['estimated_wall_excluding_setup_s']
            r['qualified']=acceptable_vae(r) and r['warm_wall_estimate_s']<.95*ir['measured_wall_including_pack_s']
            if r['qualified']:options.append((r['warm_wall_estimate_s'],backend))
            del y
        if not control('control-after-'+backend):return saved
    if options:
        _,backend=min(options)
        y,r=trial('stacked-NVFP4-'+backend,sample,'NVFP4',backend,ref=initial)
        if y is not None:saved['stacked-NVFP4-'+backend]=y[:2].clone()
        if control('control-after-stack') and pr.get('qualified'):
            y,r=trial('stacked-private-NVFP4-'+backend,sample,'NVFP4',backend,ref=eager[:GROUP],private=True)
            if y is not None:saved['stacked-private-NVFP4-'+backend]=y[:2].clone()
            control('control-after-private-stack')
    else:trials.append({'trial':'stacked-NVFP4','status':'skipped','reason':'No compiled VAE passed preliminary quality and warm-wall speed gate'})
    return saved


class ImageSRResidencyBenchmark(p.ImageSRPrecisionImages):
    DESCRIPTION='Private packed-only NVFP4 residency, optional strict compiled VAE, matched controls; eight frames. No CUDA Graphs or model writes.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        if len(cases)!=1:raise ValueError('Enter one video with at least 8 informative frames')
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('CUDA required')
        policy=load_policy()
        validate_layout(model.patcher.model,policy)
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install original LVNodes')
        upstream=cls()
        K=inspect.getmodule(type(upstream)).K
        label,path,first=cases[0]
        case={'label':label,'first_frame':first,'status':'running'}
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-residency-{uuid.uuid4().hex[:10]}'
        report={'version':v.VERSION,'kind':'private_residency_compiled_vae','capabilities':capabilities(),'allocator_backend':life.allocator_name(),'patcher_type':type(model.patcher).__name__,'gpu_name':torch.cuda.get_device_name(device),'torch_version':torch.__version__,'vae_dtype':str(vae.vae_dtype),'input_limit':input_limit,'factor':2,'creativity':creativity,'overlap':overlap,'case':case,'requested_frames':FRAMES,'group_size':GROUP,'trials':[],'controls':[],'evaluation_instructions':'Standalone first two frames of completed candidates. Compare with BF16 and eager NVFP4, rate any new visible changes. Report ZIP is separate. No CUDA Graphs. Compiler setup-excluded timings are estimates, not sustained throughput.\n'}
        tick=time.perf_counter()
        report_path=None
        try:
            x=life.decode_sequence(loader,path,first,input_limit,case,frames_requested=FRAMES)
            case['source_stats']=source_stats(x)
            if any(s['near_black_fraction']>.98 and s['mean']<.025 for s in case['source_stats'][:2]):
                raise ValueError('First two source frames are nearly black; trim video or specify label | path | first frame index')
            h,w=x.shape[1:3]
            rect=True
            try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
            except ValueError as e:
                if 'No smaller aligned tile shape' not in str(e):raise
                rect=False
            case['rectangular']=rect
            def run(data,mode,backend):return render(upstream,model,vae,data,creativity,overlap,mode,policy,rect,False,False,backend,group_size=GROUP)
            def make_private():return PackedReplica(model,upstream,policy,device,v.sync,v.interrupt,v.log)
            def rp(data,replica,backend):return private_render(upstream,model,vae,data,creativity,overlap,rect,replica,backend)
            saved=run_screen(x,run,make_private,rp,report,device)
            for name,out in saved.items():
                row={'trial':'sample-'+name,'status':'complete'}
                report['trials'].append(row)
                p.export_images(root,1,first,name,out,None,row)
            case['status']='stopped' if report.get('stop_reason') else 'partial' if any(t['status']=='failed' for t in report['trials']) else 'complete'
        except BaseException as e:
            case.update(status='interrupted' if v.cancellation(e) else 'failed',error=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:800]}')
            raise
        finally:
            report['total_wall_before_archive_s']=time.perf_counter()-tick
            try:report_path=v.save_report(upstream,report)
            except Exception as e:v.log('Residency report write failed: '+str(e))
        if report_path is None:raise RuntimeError('Report not saved; see console')
        return {'ui':{'text':[str(report_path)]},'result':()}
