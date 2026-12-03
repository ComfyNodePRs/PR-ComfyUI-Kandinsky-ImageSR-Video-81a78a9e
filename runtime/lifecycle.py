"""Controlled 32-frame execution/lifecycle screen. No VAE graph or manager mutation."""
import gc
import hashlib
import inspect
import time
import sys
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p
from .calibration import decode_case, normalize_frame
from .execution import capabilities, RestoreFailure
from .execution_benchmark import render
from .quantized import load_policy, validate_layout
from .spatial import grouped_tile_plan
from .pareto import memory_snapshot, quality

FRAMES=32
GROUP=4
GIB=1024**3


def allocator_name():
    try:return torch.cuda.get_allocator_backend()
    except Exception:return 'unknown'


def snapshot(device):
    row=memory_snapshot(device)
    try:
        st=torch.cuda.memory_stats(device)
        row['allocator_stats']={k:int(st[k]) for k in ('num_alloc_retries','num_ooms','active_bytes.all.current','inactive_split_bytes.all.current','segment.all.current') if k in st}
    except Exception as e:row['allocator_stats_error']=str(e)[:200]
    row['allocator_backend']=allocator_name()
    return row


def recovery_check(control, baseline):
    """Use same input/group for all sentinel controls; device free alone is not proof of a leak."""
    s=control['stage_host_wall_s']
    b=baseline['stage_host_wall_s']
    old=sum(b.get(k,0.) for k in ('vae_encode','vae_decode'))
    new=sum(s.get(k,0.) for k in ('vae_encode','vae_decode'))
    if old<=0:raise ValueError('Missing VAE control timing')
    ratio=new/old
    wall_ratio=control['measured_wall_including_pack_s']/baseline['measured_wall_including_pack_s']
    a=control['memory_after']
    r=baseline['memory_after']
    def available(m):return m['device_free_bytes']+max(0,m['reserved_bytes']-m['allocated_bytes'])
    free_loss=r['device_free_bytes']-a['device_free_bytes']
    avail_loss=available(r)-available(a)
    # A persistent available-memory drop is a conservative stop condition, not a leak diagnosis.
    reasons=[]
    if ratio>1.50:reasons.append('VAE stages >1.50x initial sentinel')
    if wall_ratio>1.50:reasons.append('Total wall >1.50x initial sentinel')
    if avail_loss>GIB:reasons.append('Estimated free + unused reserved memory fell >1 GiB')
    if not control.get('exact_vs_initial',False):reasons.append('BF16 sentinel not pixel-exact')
    return {'passed':not reasons,'vae_wall_ratio':ratio,'total_wall_ratio':wall_ratio,'device_free_loss_bytes':free_loss,'estimated_available_loss_bytes':avail_loss,'reasons':reasons}


# Qualification in a disposable production setup process has a different
# contract from matched experimental benchmarks. Preserve the strict legacy
# gate and separate timing-only observations from recovery integrity failures.
_RECOVERY_TIMING_REASONS = frozenset((
    'VAE stages >1.50x initial sentinel',
    'Total wall >1.50x initial sentinel',
))


def qualify_production_recovery(first, baseline, retry):
    """One warm retry on timing-only failure. Never waive a hard failure.

    Each observation has already passed render's shape and finite gates.
    Hash equality and the existing available-memory budget remain mandatory.
    Final optimized child validation is independent and still required.
    """
    def classify(row):
        result = recovery_check(row, baseline)
        hard = [r for r in result['reasons'] if r not in _RECOVERY_TIMING_REASONS]
        timing = [r for r in result['reasons'] if r in _RECOVERY_TIMING_REASONS]
        # Fail closed for non-finite/invalid timing or memory telemetry.
        import math
        if not all(math.isfinite(result[k]) for k in ('vae_wall_ratio','total_wall_ratio','device_free_loss_bytes','estimated_available_loss_bytes')) or min(result['vae_wall_ratio'],result['total_wall_ratio'])<=0:
            hard.append('Invalid recovery telemetry')
        row['recovery'] = dict(result, hard_reasons=hard, timing_reasons=timing)
        return hard, timing
    hard,timing=classify(first)
    if hard:
        return {'passed':False,'decision':'hard-failure','attempts':1,'hard_reasons':hard,'timing_reasons':timing}
    if not timing:
        return {'passed':True,'decision':'clean','attempts':1,'hard_reasons':[],'timing_reasons':[]}
    warmed=retry()
    hard,timing=classify(warmed)
    return {'passed':not hard,'decision':'hard-failure' if hard else 'timing-advisory' if timing else 'warm-retry-passed','attempts':2,'hard_reasons':hard,'timing_reasons':timing}


def decode_sequence(loader,path,first,limit,case,frames_requested=FRAMES):
    """Bound raw source storage to four frames; reuse existing per-frame fallback."""
    frames=[]
    case['decode_groups']=[]
    t=time.perf_counter()
    if frames_requested<GROUP or frames_requested%GROUP:raise ValueError('Sequence must contain whole four-frame groups')
    for offset in range(0,frames_requested,GROUP):
        v.interrupt()
        start=first+offset
        row={'first_frame':start,'requested':GROUP}
        case['decode_groups'].append(row)
        batch=None
        if loader is not None:
            try:
                data=loader().load_video(video=str(path),force_rate=0,custom_width=0,custom_height=0,frame_load_cap=GROUP,skip_first_frames=start,select_every_nth=1,format='AnimateDiff')
                raw,count,lazy,info=data
                del data,lazy
                if count!=GROUP or len(raw)!=GROUP:raise ValueError('Clip is too short or returned wrong frame count')
                batch=[normalize_frame(raw[i:i+1],1,{}) for i in range(GROUP)]
                del raw
                row['decoder']='VHS'
                row['loaded_fps']=info.get('loaded_fps') if isinstance(info,dict) else None
            except Exception as e:
                if v.cancellation(e):raise
                row['VHS_error']=str(e).replace(str(path),'<clip>')[:400]
                batch=None
        if batch is None:
            row['decoder']='individual-frame fallback'
            row['fallback_frames']=[]
            batch=[]
            for i in range(GROUP):
                v.interrupt()
                meta={}
                row['fallback_frames'].append(meta)
                batch.append(decode_case(loader,path,start+i,meta))
        for frame in batch:
            h,w=frame.shape[1:3]
            H,W=p.working_size(h,w,limit)
            if frames and tuple(frames[0].shape[1:3])!=(H,W):raise ValueError('Video dimensions changed within test window')
            frames.append(v.resize(frame,H,W))
        row['source_hw']=[h,w]
        row['working_hw']=[H,W]
        row['decoded']=len(batch)
        del batch
    result=torch.cat(frames,dim=0)
    case['decode_wall_s']=time.perf_counter()-t
    case['working_shape']=list(result.shape)
    return result


def hashes(x):return [hashlib.sha256(a.contiguous().numpy().tobytes()).hexdigest() for a in x.detach().cpu().float()]


def release(device):
    before=snapshot(device)
    tick=time.perf_counter()
    v.sync(device)
    gc.collect()
    torch.cuda.empty_cache()
    v.sync(device)
    return {'before':before,'after':snapshot(device),'wall_s':time.perf_counter()-tick}


def run_screen(run,x,report,device,cleanup=release,mem=snapshot):
    """Actual wall with graph preparation, packing and all groups, never estimated FPS."""
    trials=report['trials']
    controls=report['controls']
    sample=x[:GROUP]
    saved={}
    baseline=None
    baseline_hashes=None
    def short(name,mode='BF16',graph=False):
        v.interrupt()
        v.log('Lifecycle '+name)
        out,row=run(sample,mode,graph)
        row.update(trial=name,status='complete',frames=len(out),output_sha256=hashes(out))
        trials.append(row)
        return out,row
    def control(name):
        out,row=short(name)
        row['exact_vs_initial']=row['output_sha256']==baseline_hashes
        result=recovery_check(row,baseline)
        controls.append({'trial':name,**result})
        if result['passed']:return True
        v.log('Lifecycle gate failed: '+', '.join(result['reasons']))
        # Attempt recovery once, but never continue accelerated trials on a contaminated run.
        report['recovery_cleanup']=cleanup(device)
        out2,row2=short(name+'-after-cleanup')
        row2['exact_vs_initial']=row2['output_sha256']==baseline_hashes
        controls.append({'trial':row2['trial'],**recovery_check(row2,baseline)})
        report['stop_reason']='Matched control degraded; restart ComfyUI before new experiment'
        return False
    def sustained(name,mode,graph=False,ref_rows=None,expected_hashes=None):
        rec={'trial':name,'status':'running','groups':[],'frames':0,'output_sha256':[],'memory_before':mem(device)}
        trials.append(rec)
        start=time.perf_counter()
        first_out=None
        try:
            for i in range(0,len(x),GROUP):
                v.interrupt()
                v.log(f'Lifecycle {name}: frames {i+1}-{i+GROUP}/{len(x)}')
                out,row=run(x[i:i+GROUP],mode,graph)
                d=hashes(out)
                if len(out)!=GROUP:raise RuntimeError('Incomplete sustained group')
                rec['groups'].append(row)
                rec['frames']+=len(out)
                rec['output_sha256'].extend(d)
                if i==0:first_out=out.clone()
                if expected_hashes is not None and d!=expected_hashes[i:i+GROUP]:raise RuntimeError('Graph output differs from matched eager NVFP4')
                if ref_rows is not None:
                    ref=ref_rows[i//GROUP]['stage_host_wall_s']
                    actual=row['stage_host_wall_s']
                    vae=lambda r:sum(r.get(k,0.) for k in ('vae_encode','vae_decode'))
                    if vae(ref)>0 and vae(actual)>1.50*vae(ref):raise RuntimeError('VAE >1.50x corresponding BF16 group; stop sustained run')
                del out
            rec['status']='complete'
        except BaseException as e:
            rec.update(status='interrupted' if v.cancellation(e) else 'failed',error=f'{type(e).__name__}: {str(e)[:700]}',execution_telemetry=getattr(e,'execution_telemetry',None))
            if not isinstance(e,Exception) or v.cancellation(e) or isinstance(e,RestoreFailure):raise
        finally:
            rec['loop_wall_s']=time.perf_counter()-start
            rec['measured_render_wall_s']=sum(r['measured_wall_including_pack_s'] for r in rec['groups'])
            rec['fps_including_diagnostics']=rec['frames']/max(rec['loop_wall_s'],1e-9)
            rec['fps_render_only']=rec['frames']/max(rec['measured_render_wall_s'],1e-9)
            rec['memory_after']=mem(device)
        return first_out,rec
    warm_out,warm=short('warmup-BF16')
    del warm_out
    base,baseline=short('initial-BF16')
    baseline_hashes=baseline['output_sha256']
    saved['BF16']=base
    bf,br=sustained('sustained-BF16','BF16')
    if not control('BF16-after-sustained-BF16'):return saved
    if br['status']!='complete':
        report['stop_reason']='Sustained BF16 trial failed'
        return saved
    del bf
    if br['output_sha256'][:GROUP]!=baseline_hashes:
        report['stop_reason']='Sustained BF16 initial group differs from sentinel'
        return saved
    nv,nr=sustained('sustained-eager-NVFP4','NVFP4',ref_rows=br['groups'])
    if nv is not None:saved['eager-NVFP4']=nv
    if not control('BF16-after-eager-NVFP4'):return saved
    if nr['status']!='complete':
        report['stop_reason']='Sustained eager NVFP4 trial failed'
        return saved
    # Deliberately probe graphs last, after usable non-graph sustained data exists.
    try:
        if not report['capabilities']['cuda_graph_api']:
            trials.append({'trial':'graph-probe','status':'skipped','reason':'CUDA Graph API unavailable'})
            return saved
        go,gr=short('graph-probe','NVFP4',True)
        saved['graph-NVFP4']=go
        gr['exact_vs_eager']=gr['output_sha256']==nr['output_sha256'][:GROUP]
    except RestoreFailure:raise
    except Exception as e:
        if v.cancellation(e):raise
        trials.append({'trial':'graph-probe','status':'failed','error':f'{type(e).__name__}: {str(e)[:700]}','execution_telemetry':getattr(e,'execution_telemetry',None)})
        control('BF16-after-failed-graph-probe')
        return saved
    if not control('BF16-after-graph-probe'):return saved
    if not gr['exact_vs_eager'] or gr['measured_wall_including_pack_s']>=.95*nr['groups'][0]['measured_wall_including_pack_s']:
        trials.append({'trial':'sustained-graph-NVFP4','status':'skipped','reason':'Short graph probe must be exact and at least 5% faster including capture/validation/cleanup'})
        return saved
    _,sr=sustained('sustained-graph-NVFP4','NVFP4',True,br['groups'],nr['output_sha256'])
    control('BF16-after-sustained-graph')
    if sr['status']!='complete':report.setdefault('stop_reason','Sustained graph trial failed')
    return saved


class ImageSRLifecycleBenchmark(p.ImageSRPrecisionImages):
    DESCRIPTION='32 consecutive frames; matched BF16 recovery controls, eager NVFP4 and gated scoped transformer CUDA Graphs. VAE graphs disabled. No model writes.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        if len(cases)!=1:raise ValueError('Enter exactly one video with at least 32 consecutive frames')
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
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-lifecycle-{uuid.uuid4().hex[:10]}'
        dynamic=getattr(model.patcher,'is_dynamic',None)
        report={'version':v.VERSION,'kind':'sustained_lifecycle_screen','capabilities':capabilities(),'allocator_backend':allocator_name(),'relevant_launch_flags':[a for a in sys.argv if a in ('--cuda-malloc','--disable-cuda-malloc','--disable-dynamic-vram','--highvram','--lowvram','--novram','--normalvram','--disable-async-offload','--disable-pinned-memory')],'patcher_type':type(model.patcher).__name__,'patcher_dynamic':dynamic() if callable(dynamic) else None,'gpu_name':torch.cuda.get_device_name(device),'torch_version':torch.__version__,'vae_dtype':str(vae.vae_dtype),'input_limit':input_limit,'factor':2,'creativity':creativity,'overlap':overlap,'case':case,'requested_frames':FRAMES,'group_size':GROUP,'trials':[],'controls':[],'deferred':{'VAE-graph':'disabled after v0.2.1 slowdown','TensorRT':'separate runtime/build experiment; capability recorded, not attempted','packed-only':'native loader not implemented; no parameter relocation','persistent_graph':'no replay across model-manager phases'},'evaluation_instructions':'Optional standalone PNGs of first four frames only. No ratings required for lifecycle screen. Share report ZIP. Sustained render FPS includes pack, capture, validation, and cleanup inside render; loop FPS also includes hash checks. No video encode/audio/IO in render timings.\n'}
        started=time.perf_counter()
        report_path=None
        try:
            x=decode_sequence(loader,path,first,input_limit,case)
            h,w=x.shape[1:3]
            rect=True
            try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
            except ValueError as e:
                if 'No smaller aligned tile shape' not in str(e):raise
                rect=False
            case['rectangular']=rect
            def run(data,mode,graph=False):return render(upstream,model,vae,data,creativity,overlap,mode,policy,rect,graph,False,'existing',group_size=GROUP)
            saved=run_screen(run,x,report,device)
            for name,out in saved.items():
                row={'trial':'sample-'+name,'status':'complete'}
                report['trials'].append(row)
                if name!='BF16':row['quality']=quality(saved['BF16'],out,x[:GROUP])
                p.export_images(root,1,first,name,out,None,row)
            case['status']='stopped' if report.get('stop_reason') else ('partial' if any(t['status']=='failed' for t in report['trials']) else 'complete')
        except BaseException as e:
            case.update(status='interrupted' if v.cancellation(e) else 'failed',error=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:800]}')
            if isinstance(e,RestoreFailure):report['stop_reason']='Fatal cleanup failure; restart ComfyUI'
            raise
        finally:
            report['total_wall_before_archive_s']=time.perf_counter()-started
            try:report_path=v.save_report(upstream,report)
            except Exception as e:v.log('Lifecycle report write failed: '+str(e))
        if report_path is None:raise RuntimeError('Lifecycle report could not be saved; see console')
        return {'ui':{'text':[str(report_path)]},'result':()}
