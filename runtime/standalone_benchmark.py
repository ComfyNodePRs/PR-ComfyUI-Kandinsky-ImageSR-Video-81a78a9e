"""Matched standalone VAE and isolated packed transformer benchmark."""
import inspect
import copy
import time
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p, lifecycle as life
from .execution import Unavailable, RestoreFailure, capabilities
from .execution_benchmark import render
from .residency_benchmark import source_stats, private_render
from .standalone import build_core, unload_managed, StandaloneVAE
from .packed_replica import PackedReplica
from .quantized import load_policy, validate_layout
from .spatial import grouped, grouped_tile_plan
from .pareto import Correction, quality, memory_snapshot
from .combined import acceptable_vae

GROUP=4
FRAMES=8


def render_separate_groups(x,render_group,proxy,device):
    """Two or more independent scheduler invocations sharing a scoped model session.
    Each group has its own tile plan, time conditioning and output accumulator.
    Only model weights and compiled callables survive the invocation boundary.
    """
    if len(x)<GROUP or len(x)%GROUP:raise ValueError('Expected whole four-frame segments')
    outputs=[]
    rows=[]
    sessions=[]
    started=time.perf_counter()
    for i in range(0,len(x),GROUP):
        v.interrupt()
        v.log(f'Separate render segment {i//GROUP+1}/{len(x)//GROUP}')
        tick=time.perf_counter()
        y,r=render_group(x[i:i+GROUP])
        y=y.detach().cpu().float()
        v.sync(device)
        wall=time.perf_counter()-tick
        if len(y)!=GROUP:raise RuntimeError('Incomplete separate render segment')
        outputs.append(y)
        rows.append(r)
        sessions.append({'segment':i//GROUP+1,'frames':len(y),'wall_s':wall,'tiles_per_frame':r['tiles_per_frame'],
                         'compiler_after_segment':copy.deepcopy(proxy.telemetry()['accelerated_phases'])})
    if any(r['tile_hw']!=rows[0]['tile_hw'] or r['tiles_per_frame']!=rows[0]['tiles_per_frame'] for r in rows):raise RuntimeError('Separate render tile geometry changed')
    row=dict(rows[0])
    row['frames']=len(x)
    row['wall_s']=time.perf_counter()-started
    row['fps']=len(x)/row['wall_s']
    row['stage_host_wall_s']={k:sum(r['stage_host_wall_s'].get(k,0.) for r in rows) for k in set().union(*(r['stage_host_wall_s'] for r in rows))}
    row['explicit_transformer_load_calls']=sum(r['explicit_transformer_load_calls'] for r in rows)
    row['group_wall']=[g for r in rows for g in r['group_wall']]
    row['render_segments']=sessions
    return torch.cat(outputs),row


def isolated_render(upstream,model,vae,path,x,creativity,overlap,rect,policy,packed,backend,standalone,*,separate_groups=False):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    before=memory_snapshot(device)
    start=time.perf_counter()
    replica=None
    proxy=None
    core=None
    info={}
    try:
        info['managed_unload']=unload_managed(mm,model,vae,device,v.sync,require_clear=packed)
        if packed:
            replica=PackedReplica(model,upstream,policy,device,v.sync,v.interrupt,v.log)
        if not standalone:
            out,row=private_render(upstream,model,vae,x,creativity,overlap,rect,replica)
            # Existing VAE must not trigger a managed transformer reload.
            if int(model.patcher.loaded_size())!=0:raise RuntimeError('Original transformer reloaded during private trial')
            info['private']=replica.telemetry()
        else:
            m=memory_snapshot(device)
            if m['device_free_bytes']+max(0,m['reserved_bytes']-m['allocated_bytes'])<5*1024**3:raise Unavailable('Standalone VAE build requires >=5 GiB available CUDA memory')
            t=time.perf_counter()
            core,replaced=build_core(path,vae.vae_dtype,device)
            v.sync(device)
            info.update(vae_build_wall_s=time.perf_counter()-t,plain_modules=replaced,vae_parameter_bytes=sum(t.numel()*t.element_size() for t in core.parameters()),after_vae_build=memory_snapshot(device))
            proxy=StandaloneVAE(vae,device,mm,v.sync,core,backend)
            fn=replica if packed else Correction(1.,'cuDNN')
            t=time.perf_counter()
            def render_group(data):
                return grouped(upstream,model,proxy,data,2,creativity,overlap,v.sync,v.interrupt,v.log,group_size=GROUP,rectangular=rect,transformer_fn=fn,private_transformer=replica.core if packed else None,record_group_wall=True)
            if separate_groups:
                out,row=render_separate_groups(x,render_group,proxy,device)
            else:
                out,row=render_group(x)
            out=out.detach().cpu().float()
            v.sync(device)
            row['measured_wall_including_pack_s']=time.perf_counter()-t
            row['engine']=proxy.telemetry()
            expected=len(x)*row['tiles_per_frame']
            if any(row['engine']['direct_calls'][ph]!=expected for ph in ('encode','decode')):raise RuntimeError('Incomplete standalone VAE calls')
            if backend!='existing' and any(sum(r['delivered_calls'] for r in row['engine']['accelerated_phases'] if r['phase']==ph)!=expected for ph in ('encode','decode')):raise RuntimeError('Incomplete compiled VAE calls')
            if packed:
                info['private']=replica.telemetry()
                q=info['private']['quantization']
                if q['transformer_tiles']!=expected or q['quantized_calls'].get('NVFP4')!=expected*q['packed_layers'] or row['explicit_transformer_load_calls']!=0:raise RuntimeError('Incomplete native packed execution')
                if int(model.patcher.loaded_size())!=0 or int(vae.patcher.loaded_size())!=0:raise RuntimeError('Managed model reloaded during isolated stack')
            row['setup_wall_s']=sum(r['setup_wall_s'] for r in row['engine']['accelerated_phases'])
            row['estimated_wall_excluding_setup_s']=max(0,row['measured_wall_including_pack_s']-row['setup_wall_s'])
        if tuple(out.shape)!=(len(x),x.shape[1]*2,x.shape[2]*2,3) or not torch.isfinite(out).all():raise RuntimeError('Invalid standalone reconstruction')
        row.update(isolated=info,memory_before=before,memory_after=memory_snapshot(device),standalone_vae=standalone,packed_transformer=packed,vae_backend=backend)
    except Exception as e:
        e.execution_telemetry=dict(getattr(e,'execution_telemetry',None) or {},**info)
        if proxy is not None:e.execution_telemetry['engine']=proxy.telemetry()
        raise
    finally:
        if proxy is not None:proxy.close()
        if replica is not None:replica.close()
        del proxy,replica,core
        life.release(device)
    row['cold_total_wall_s']=time.perf_counter()-start
    row['memory_after_release']=memory_snapshot(device)
    return out,row


def screen(x,run,isolated,report,device):
    rows=report['trials']
    saved={}
    sample=x[:GROUP]
    def trial(name,data,fn,ref=None):
        v.interrupt()
        v.log('Standalone '+name)
        r={'trial':name,'status':'running','frames':len(data)}
        rows.append(r)
        try:
            y,detail=fn(data)
            r.update(detail,status='complete',output_sha256=life.hashes(y))
            if ref is not None:
                r['per_frame']=[quality(ref[i:i+1],y[i:i+1],data[i:i+1]) for i in range(len(data))]
                r['exact_vs_reference']=all(q.get('exact',False) for q in r['per_frame'])
            return y,r
        except BaseException as e:
            r.update(status='interrupted' if v.cancellation(e) else 'skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:1200]}',execution_telemetry=getattr(e,'execution_telemetry',None))
            if not isinstance(e,Exception) or v.cancellation(e) or isinstance(e,RestoreFailure):raise
            return None,r
    def skip(name,reason):rows.append({'trial':name,'status':'skipped','reason':reason})
    warm,wr=trial('warmup-BF16',sample,run)
    del warm
    if wr['status']!='complete':return saved
    initial,ir=trial('initial-BF16',sample,run)
    if initial is None:return saved
    def control(name):
        y,r=trial(name,sample,run)
        if y is None:
            report['stop_reason']='Recovery control failed'
            return False
        r['exact_vs_initial']=r['output_sha256']==ir['output_sha256']
        check=life.recovery_check(r,ir)
        report['controls'].append(dict(trial=name,**check))
        if not check['passed']:
            report['stop_reason']='Matched BF16 control degraded; restart ComfyUI'
            report['recovery_cleanup']=life.release(device)
        return check['passed']
    base,br=trial('BF16',x,run)
    if base is None:return saved
    saved['BF16']=base[:2].clone()
    if not control('control-after-BF16'):return saved
    eager,er=trial('eager-NVFP4',x,lambda d:run(d,'NVFP4'),base)
    if eager is None:return saved
    saved['eager-NVFP4']=eager[:2].clone()
    if not control('control-after-eager'):return saved
    packed,pr=trial('isolated-packed-NVFP4',x,lambda d:isolated(d,True,'existing',False),eager)
    if packed is not None:
        saved['isolated-packed-NVFP4']=packed[:2].clone()
        pr['qualified']=pr['exact_vs_reference'] and pr['measured_wall_including_pack_s']<.95*er['measured_wall_including_pack_s']
    if not control('control-after-packed'):return saved
    plain,vr=trial('standalone-VAE',x,lambda d:isolated(d,False,'existing',True),base)
    if plain is not None:
        saved['standalone-VAE']=plain[:2].clone()
        vr['quality_gate']=acceptable_vae(vr)
    if not control('control-after-standalone'):return saved
    if not vr.get('quality_gate'):
        skip('standalone-compilation','Standalone VAE failed preliminary numerical gate or unavailable')
        return saved
    stack=None
    if packed is not None and pr.get('exact_vs_reference'):
        stack,sr=trial('isolated-stack-eager',x,lambda d:isolated(d,True,'existing',True),eager)
        if stack is not None:
            saved['isolated-stack-eager']=stack[:2].clone()
            sr['quality_gate']=acceptable_vae(sr)
        if not control('control-after-stack-eager'):return saved
    else:skip('isolated-stack-eager','Isolated packed path unavailable or not exact')
    # Use independent BF16 transformer if isolated stack cannot be established.
    use_packed=stack is not None and sr.get('quality_gate',False)
    target=stack if use_packed else plain
    baseline=sr if use_packed else vr
    cap=report['capabilities']
    for backend,available in [('inductor',cap['torch_compile_api'] and cap['triton']['present']),('tensorrt',cap['torch_tensorrt']['present'] and cap['tensorrt']['present'])]:
        name=('isolated-stack-' if use_packed else 'standalone-VAE-')+backend
        if not available:
            skip(name,'Required compiler runtime not detected; no automatic installation')
            continue
        y,r=trial(name,x,lambda d:isolated(d,use_packed,backend,True),target)
        if y is not None:
            saved[name]=y[:2].clone()
            r['quality_gate']=acceptable_vae(r)
            r['estimated_warm_speedup']=baseline['measured_wall_including_pack_s']/max(r['estimated_wall_excluding_setup_s'],1e-9)
            r['qualified']=r['quality_gate'] and r['estimated_warm_speedup']>1.05
            if len(r.get('group_wall',[]))>=2 and len(baseline.get('group_wall',[]))>=2:
                r['actual_second_group_speedup']=baseline['group_wall'][1]['wall_s']/r['group_wall'][1]['wall_s']
                r['qualified']=r['qualified'] and r['actual_second_group_speedup']>1.05
        if not control('control-after-'+backend):return saved
    return saved


class ImageSRStandaloneBenchmark(p.ImageSRPrecisionImages):
    DESCRIPTION='Standalone FLUX VAE and isolated checkpoint-backed packed NVFP4; optional strict compiler; unloads managed model caches between candidates.'
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        d=super().INPUT_TYPES()
        d['required']['vae_checkpoint']=(folder_paths.get_filename_list('vae') or ['ae.safetensors'],)
        return d
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap,vae_checkpoint):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        if len(cases)!=1:raise ValueError('Enter one trimmed video with at least 8 frames')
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
        if not path or not str(path).lower().endswith('.safetensors'):raise ValueError('Select the same conventional FLUX VAE safetensors as Load VAE')
        label,clip,first=cases[0]
        case={'label':label,'first_frame':first,'status':'running'}
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-standalone-{uuid.uuid4().hex[:10]}'
        report={'version':v.VERSION,'kind':'isolated_packed_standalone_vae','capabilities':capabilities(),'allocator_backend':life.allocator_name(),'patcher_type':type(model.patcher).__name__,'gpu_name':torch.cuda.get_device_name(device),'torch_version':torch.__version__,'vae_dtype':str(vae.vae_dtype),'vae_checkpoint':vae_checkpoint,'case':case,'requested_frames':FRAMES,'group_size':GROUP,'input_limit':input_limit,'factor':2,'creativity':creativity,'overlap':overlap,'trials':[],'controls':[],'evaluation_instructions':'Compare standalone PNGs against BF16 and eager NVFP4. Share matching report ZIP. Compiler cold times and warm estimates are separate. No CUDA Graphs.\n'}
        tick=time.perf_counter()
        report_path=None
        try:
            x=life.decode_sequence(loader,clip,first,input_limit,case,frames_requested=FRAMES)
            case['source_stats']=source_stats(x)
            if any(s['near_black_fraction']>.98 and s['mean']<.025 for s in case['source_stats'][:2]):raise ValueError('Trim black opening or select later first frame')
            h,w=x.shape[1:3]
            rect=True
            try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
            except ValueError as e:
                if 'No smaller aligned tile shape' not in str(e):raise
                rect=False
            case['rectangular']=rect
            def run(data,mode='BF16'):return render(upstream,model,vae,data,creativity,overlap,mode,policy,rect,False,False,'existing',group_size=GROUP)
            def isolated(data,packed,backend,standalone):return isolated_render(upstream,model,vae,path,data,creativity,overlap,rect,policy,packed,backend,standalone)
            saved=screen(x,run,isolated,report,device)
            for name,out in saved.items():
                row={'trial':'sample-'+name,'status':'complete'}
                report['trials'].append(row)
                p.export_images(root,1,first,name,out,None,row)
            case['status']='stopped' if report.get('stop_reason') else 'partial' if any(t['status']=='failed' for t in report['trials']) else 'complete'
        except BaseException as e:
            case.update(status='interrupted' if v.cancellation(e) else 'failed',error=f'{type(e).__name__}: {str(e).replace(str(clip),"<clip>")[:800]}')
            raise
        finally:
            report['total_wall_before_archive_s']=time.perf_counter()-tick
            try:report_path=v.save_report(upstream,report)
            except Exception as e:v.log('Standalone report write failed: '+str(e))
        if report_path is None:raise RuntimeError('Report not saved; see console')
        return {'ui':{'text':[str(report_path)]},'result':()}
