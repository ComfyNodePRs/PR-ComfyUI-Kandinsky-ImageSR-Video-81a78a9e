"""Matched direct-UHD Pareto screen. Fresh neural reconstruction on every frame.
Four independent architectural tracks; no reference pixels used in candidates.
"""
import contextlib
import copy
import inspect
import time
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p, lifecycle as life, compile_cache as cc
from .execution import Unavailable, RestoreFailure, capabilities
from .execution_benchmark import render
from .standalone_benchmark import ImageSRStandaloneBenchmark
from .temporal_uhd_benchmark import isolated_session
from .quantized import load_policy, validate_layout
from .spatial import grouped_tile_plan, explicit_tile_plan
from .spatial_pareto import LocalAttention, atlas_frame
from .vae_pareto import calibrate, choose_policy, packed_scope
from .pareto import quality, memory_snapshot
from .residency_benchmark import source_stats

FRAMES=4


def geometry(K,tile,overlap):
    plan=explicit_tile_plan(K,2160,3840,1,tile,overlap)
    ys,xs=plan[-2:]
    return dict(tile_hw=list(tile),overlap=overlap,tiles_per_frame=len(ys)*len(xs),processed_pixels=len(ys)*len(xs)*tile[0]*tile[1],positions=[list(ys),list(xs)])


def actual_render(s,x,*,overlap=None,attention=None,atlas=None,placement=None,blend_window=None):
    old=s.overlap
    before=s.replica.controller.tile_calls
    gemms=s.replica.controller.calls['NVFP4']
    enc=s.proxy.calls['encode']
    dec=s.proxy.calls['decode']
    compiler_before=s.compiler_state()
    times=[]
    stages=[]
    out=[]
    if overlap is not None:s.overlap=overlap
    try:
        # Same singleton warmup/measurement scheduling across all candidates.
        # First candidate frame remains in output; its wall is separately recorded.
        with attention.scope() if attention else contextlib.nullcontext():
            for i in range(len(x)):
                v.interrupt()
                tick=time.perf_counter()
                if atlas is None:
                    y=s.full(x[i:i+1],transformer=attention,**({"placement":placement,"blend_window":blend_window} if placement or blend_window else {}))
                    detail=s.rows[-1]
                else:
                    y,detail=atlas_frame(s,x[i:i+1],*atlas)
                    if y.shape!=x[i:i+1].shape or not torch.isfinite(y).all():raise RuntimeError('Invalid atlas reconstruction')
                v.sync(s.device)
                times.append(time.perf_counter()-tick)
                stages.append(detail)
                y=y.detach().cpu().float()
                if y.shape!=x[i:i+1].shape or not torch.isfinite(y).all():raise RuntimeError('Invalid direct UHD result')
                out.append(y)
        tiles=geometry(s.K,s.tile,s.overlap)['tiles_per_frame']
        actual=s.replica.controller.tile_calls-before
        ne=len(x)*tiles
        if actual!=ne or s.replica.controller.calls['NVFP4']-gemms!=ne*300:raise RuntimeError('Not every requested neural transformer tile executed all 300 native linear calls')
        counts={'encode':s.proxy.calls['encode']-enc,'decode':s.proxy.calls['decode']-dec,'transformer':actual}
        if atlas is None and any(counts[k]!=ne for k in ('encode','decode')):raise RuntimeError('Incomplete VAE execution')
        if atlas is not None:
            for phase in ('encode','decode'):
                if counts[phase]!=sum(a[phase] for a in stages):raise RuntimeError('Atlas VAE accounting mismatch')
        if attention is not None and attention.counts['window_block_calls']!=ne*attention.sparse_blocks:raise RuntimeError('Incomplete windowed attention execution')
        compiler_after=s.compiler_state()
        if getattr(s.proxy,'backend',None)=='inductor':
            def state(rows):return {r['phase']:(r['delivered_calls'],r.get('inductor_calls',{}).get('compiled_graphs',0),r.get('inductor_calls',{}).get('executed_graphs',0)) for r in rows}
            a,b=state(compiler_before),state(compiler_after)
            if set(a)!=set(b) or set(b)!={'encode','decode'} or any(b[k][0]-a[k][0]!=counts[k] or b[k][2]<=a[k][2] for k in b):raise RuntimeError('Compiled VAE delivery not verified')
            stable=all(a[k][1]==b[k][1] for k in b)
        else:stable=None
        geo=geometry(s.K,s.tile,s.overlap)
        if placement:geo["positions"]=stages[0]["positions"]
        return torch.cat(out),dict(geo,actual_calls=counts,frame_wall_s=times,warm_wall_s=sum(times[1:]),wall_s=sum(times),frames=len(x),warm_fps=(len(x)-1)/sum(times[1:]),fps=len(x)/sum(times),per_frame_stages=stages,attention=attention.telemetry() if attention else None,atlas=atlas,compiler_state=compiler_after,compiled_graph_count_stable=stable,memory_after=memory_snapshot(s.device))
    finally:s.overlap=old


def quality_gate(rows):
    # Coarse screening only, not perceptual approval. Export all completed candidates.
    return all(r.get('same_shape') and (r.get('exact') or ((r.get('psnr_db') or 0)>=30 and r.get('rgb_mae',1)<=.025)) for r in rows)


class ImageSRFullNeuralPareto(ImageSRStandaloneBenchmark):
    DESCRIPTION='Direct 4K full-neural Pareto benchmark: overlap, real windowed attention, spatially shared VAE atlas, selective FP8/NVFP4 VAE convolution calibration.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap,vae_checkpoint):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        if len(cases)!=1:raise ValueError('Use one trimmed moving 720p video with 4 consecutive frames')
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('CUDA required')
        policy=load_policy()
        validate_layout(model.patcher.model,policy)
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install original LVNodes')
        upstream=cls()
        K=inspect.getmodule(type(upstream)).K
        path=folder_paths.get_full_path('vae',vae_checkpoint)
        if not path or not str(path).lower().endswith('.safetensors'):raise ValueError('Select matching conventional FLUX ae.safetensors')
        cap=capabilities()
        key,identity=cc.namespace(device,cap)
        user=Path(folder_paths.get_user_directory()) if callable(getattr(folder_paths,'get_user_directory',None)) else Path(folder_paths.get_output_directory()).parent/'user'
        cache=user/'kandinsky_compile_cache'/key
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-full-neural-{uuid.uuid4().hex[:10]}'
        label,clip,first=cases[0]
        case={'label':label,'first_frame':first}
        report=dict(version=v.VERSION,kind='full_neural_pareto',case=case,cache_namespace=key,cache_identity=identity,capabilities=cap,vae_checkpoint=vae_checkpoint,gpu_name=torch.cuda.get_device_name(device),torch_version=str(torch.__version__),vae_dtype=str(vae.vae_dtype),creativity=creativity,overlap=overlap,requested_frames=FRAMES,trials=[],controls=[],sessions={},calibration={},status='running',evaluation_instructions='Standalone full-resolution lossless PNGs of first and last measured frames. Compare each with compiled-control (eager-control is an additional matched numerical VAE quantization reference). Flag only unacceptable candidates. No SBS. All candidates reconstruct every frame. Share only report ZIP; numerical gates are not perceptual approval.\n')
        started=time.perf_counter()
        reference=None
        baseline=None
        stop=False
        def trial(name,fn,ref=None,base=None):
            v.interrupt()
            v.log('Full neural Pareto: '+name)
            r={'trial':name,'status':'running'}
            report['trials'].append(r)
            try:
                y,detail=fn()
                r.update(detail,status='complete',output_sha256=life.hashes(y),warm_fps_including_preparation=(FRAMES-1)/(detail['warm_wall_s']+sum(prep_times[1:])))
                if ref is not None:
                    r['per_frame']=[quality(ref[i:i+1],y[i:i+1],x[i:i+1]) for i in range(len(y))]
                    r['quality_gate']=quality_gate(r['per_frame'])
                    if base is not None:
                        r['warm_speedup_vs_matched_control']=r['warm_fps_including_preparation']/base['warm_fps_including_preparation']
                        r['provisional_speed_quality_gate']=r['quality_gate'] and r['warm_speedup_vs_matched_control']>1.05 and r.get('compiled_graph_count_stable') is not False
                if reference is not None and ref is not reference:r['vs_compiled_control']=[quality(reference[i:i+1],y[i:i+1],x[i:i+1]) for i in range(len(y))]
                # Preserve actual indices, no labels/crops/overlays in delivered images.
                media={}
                errs=[]
                for i in (0,len(y)-1):
                    tmp={}
                    p.export_images(root,1,first+i,name,y[i:i+1],None,tmp)
                    media.update(tmp['diagnostic_media'])
                    errs.extend(tmp['diagnostic_media_errors'])
                r.update(diagnostic_media=media,diagnostic_media_errors=errs)
                return y,r
            except Exception as e:
                if v.cancellation(e) or isinstance(e,RestoreFailure):raise
                r.update(status='skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:1000]}',execution_telemetry=getattr(e,'execution_telemetry',None))
            return None,r
        def sentinel(name,initial=None):
            y,r=render(upstream,model,vae,x[:1],creativity,overlap,'BF16',policy,rect,False,False,'existing',group_size=1)
            r.update(trial=name,status='complete',output_sha256=life.hashes(y))
            report['controls'].append(r)
            if initial is not None:
                r['exact_vs_initial']=r['output_sha256']==initial['output_sha256']
                r['recovery']=life.recovery_check(r,initial)
                if not r['recovery']['passed']:raise RestoreFailure('BF16 recovery failed; restart ComfyUI')
            return r
        try:
            x=life.decode_sequence(loader,clip,first,input_limit,case,frames_requested=FRAMES)
            case['source_stats']=source_stats(x)
            if tuple(x.shape[1:])!=(720,1280,3):raise ValueError('Requires 1280x720 RGB working frames')
            if any(s['near_black_fraction']>.98 and s['mean']<.025 for s in case['source_stats'][:2]):raise ValueError('Trim black opening')
            rect=True
            try:plan=grouped_tile_plan(K,720,1280,2,int(model.tile),overlap,True)
            except ValueError as e:
                if 'No smaller aligned' not in str(e):raise
                rect=False
                plan=grouped_tile_plan(K,720,1280,2,int(model.tile),overlap,False)
            tile=plan[:2]
            parts=[]
            prep_times=[]
            for i in range(FRAMES):
                tick=time.perf_counter()
                parts.append(v.resize(x[i:i+1],2160,3840))
                prep_times.append(time.perf_counter()-tick)
            prepared=torch.cat(parts)
            del parts
            report['preparation_wall_s']=prep_times
            report['baseline_geometry']=geometry(K,tile,overlap)
            sentinel('warmup-BF16')
            initial=sentinel('initial-BF16')
            def track(name,fn,*,eager=False):
                info={}
                report['sessions'][name]=info
                try:
                    with isolated_session(upstream,model,vae,path,device,tile,creativity,overlap,policy,cache,info,phase='eager' if eager else None) as s:
                        th,tw=tile
                        tick=time.perf_counter()
                        s.full(prepared[:1,:th,:tw])
                        info['warmup_tile_wall_s']=time.perf_counter()-tick
                        fn(s)
                    info['status']='complete'
                except Exception as e:
                    if v.cancellation(e) or isinstance(e,RestoreFailure):raise
                    info.update(status='failed',error=f'{type(e).__name__}: {str(e)[:1200]}')
                # Leave traceback scope before cleanup, then verify original BF16 control.
                info['post_track_cleanup']=life.release(device)
                sentinel('recovery-after-'+name,initial)
            def spatial(s):
                nonlocal reference,baseline
                reference,baseline=trial('compiled-control',lambda:actual_render(s,prepared))
                if reference is None:raise RuntimeError('Compiled baseline unavailable')
                for ov in (.125,.0625):
                    if ov>=overlap:continue
                    y,r=trial(f'overlap-{ov:g}',lambda:actual_render(s,prepared,overlap=ov),reference,baseline)
                    del y
                    if r['status']!='complete':raise Unavailable('Spatial session stopped after candidate failure')
            def sparse(s):
                for every in (2,5):
                    y,r=trial(f'local-attention-global-every-{every}',lambda:actual_render(s,prepared,attention=LocalAttention(s.replica,tile,32,every)),reference,baseline)
                    del y
                    if r['status']!='complete':raise Unavailable('Spatial session stopped after candidate failure')
            track('geometry',spatial)
            if reference is None:raise Unavailable('Cannot compare without direct UHD compiled control')
            track('attention',sparse)
            def atlas(s):
                for e,d in ((True,False),(False,True),(True,True)):
                    name='atlas-'+('encode-decode' if e and d else 'encode' if e else 'decode')
                    y,r=trial(name,lambda:actual_render(s,prepared,atlas=(e,d)),reference,baseline)
                    del y
                    if r['status']!='complete':raise Unavailable('Atlas session stopped after candidate failure')
            track('spatial-vae-atlas',atlas)
            def quant(s):
                eager,er=trial('eager-control',lambda:actual_render(s,prepared),reference,baseline)
                if eager is None:raise Unavailable('Matched eager VAE control unavailable')
                for phase in ('encode','decode'):
                    try:report['calibration'][phase]=calibrate(s,prepared,phase)
                    except Exception as e:
                        if v.cancellation(e):raise
                        report['calibration'][phase]={'error':f'{type(e).__name__}: {str(e)[:700]}','rows':[]}
                previous=None
                for aggressive in (False,True):
                    pol={phase:choose_policy(report['calibration'][phase],aggressive) for phase in ('encode','decode')}
                    name='vae-mixed-aggressive' if aggressive else 'vae-mixed-conservative'
                    if not any(pol.values()) or pol==previous:
                        report['trials'].append(dict(trial=name,status='skipped',reason='No distinct policy meeting layer speed/error gates',assignments=pol))
                        continue
                    previous=pol
                    def packed():
                        tick=time.perf_counter()
                        with packed_scope(s.eager.core,pol,device) as q:
                            setup=time.perf_counter()-tick
                            y,r=actual_render(s,prepared)
                            r.update(assignments=pol,pack_setup_wall_s=setup,packed_layer_calls={n:m.calls for n,m in q.items()},packed_gemms={n:m.gemms for n,m in q.items()})
                            if any(m.calls!=r['actual_calls'][n.split('.')[0]] for n,m in q.items()):raise RuntimeError('Packed convolution execution count mismatch')
                            return y,r
                    y,r=trial(name,packed,eager,er)
                    del y
                    if r['status']!='complete':raise Unavailable('Quantization session stopped after candidate failure')
            track('vae-low-precision',quant,eager=True)
            report['status']='partial' if any(t['status']=='failed' for t in report['trials']) or any(s['status']=='failed' for s in report['sessions'].values()) else 'complete'
        except Exception as e:
            report.update(status='interrupted' if v.cancellation(e) else 'partial',stop_reason=f'{type(e).__name__}: {str(e).replace(str(clip),"<clip>")[:1000]}')
            if v.cancellation(e):raise
        finally:
            report['total_wall_before_archive_s']=time.perf_counter()-started
            report_path=v.save_report(upstream,report)
        return {'ui':{'text':[str(report_path)]},'result':()}
