"""UHD architecture experiments on the validated private NVFP4/compiled VAE stack.
All paths are diagnostic, never used by the production node.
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
from .standalone_benchmark import ImageSRStandaloneBenchmark
from .standalone import build_core, unload_managed, StandaloneVAE
from .packed_replica import PackedReplica
from .quantized import load_policy, validate_layout
from .spatial import grouped, grouped_tile_plan, explicit_tile_plan
from .execution_benchmark import render
from .pareto import quality, memory_snapshot
from .residency_benchmark import source_stats
from .benchmark_media import encode_video
from .region_reconstruction import VelocityReuse, temporal_rgb, temporal_latent
from .motion_adaptive import adaptive_sequence

FRAMES=8
GROUP=4
PATCH_SIZES=(128,256,384,512,768)


class TinyDirect:
    """Use the installed TAESD wrapper's exact transforms and latent convention.
    No normal VAE wrapper OOM->tiled fallback; explicit managed load of tiny VAE only.
    """
    def __init__(self,vae,device,mm):
        if type(vae.first_stage_model).__name__!='TAESD' or vae.latent_channels!=16 or vae.latent_dim!=2 or vae.downscale_ratio!=8 or vae.upscale_ratio!=8 or getattr(vae,'output_channels',3)!=3:
            raise Unavailable('Candidate is not a recognized 16-channel 8x TAESD/TAEF1')
        if torch.device(vae.device)!=device or torch.device(vae.patcher.load_device)!=device:raise Unavailable('Tiny VAE device mismatch')
        self.vae=vae
        self.device=device
        self.mm=mm
        self.phase=None
        self.calls={'encode':0,'decode':0}
        self.loads=[]
    def _call(self,phase,x):
        a=self.vae
        expected=(len(x),16,x.shape[2]//8,x.shape[3]//8) if phase=='encode' else (len(x),3,x.shape[2]*8,x.shape[3]*8)
        if phase!=self.phase:
            estimate=int(getattr(a,'memory_used_'+phase)(x.shape,a.vae_dtype))
            tick=time.perf_counter()
            self.mm.load_models_gpu([a.patcher],memory_required=estimate,force_full_load=True)
            v.sync(self.device)
            self.loads.append(dict(phase=phase,estimate=estimate,wall_s=time.perf_counter()-tick))
            self.phase=phase
            m=memory_snapshot(self.device)
            if m['device_free_bytes']+max(0,m['reserved_bytes']-m['allocated_bytes'])<estimate+256*1024**2:raise Unavailable('Tiny VAE scratch gate')
        ctx=getattr(self.mm,'cuda_device_context',None)
        with ctx(self.device) if ctx else contextlib.nullcontext():
            y=getattr(a.first_stage_model,phase)(x.to(device=self.device,dtype=a.vae_dtype))
            if tuple(y.shape)!=expected or not torch.isfinite(y).all():raise RuntimeError('Tiny VAE output shape/finite gate')
            self.calls[phase]+=len(x)
            return y.to(device=a.output_device,dtype=a.vae_output_dtype(),copy=True)
    def encode(self,x):return self._call('encode',self.vae.process_input(self.vae.vae_encode_crop_pixels(x).movedim(-1,1)))
    def decode(self,z):
        y=self._call('decode',z)
        self.vae.process_output(y)
        return y.movedim(1,-1)
    def telemetry(self):return {'calls':dict(self.calls),'loads':self.loads,'core_type':type(self.vae.first_stage_model).__name__}


class MixedVAE:
    latent_channels=16
    def __init__(self,normal,tiny,phase):
        if phase not in ('encode','decode'):raise ValueError('One alternate phase only')
        self.encoder=tiny if phase=='encode' else normal
        self.decoder=tiny if phase=='decode' else normal
    def encode(self,x):return self.encoder.encode(x)
    def decode(self,x):return self.decoder.decode(x)


class Session:
    def __init__(self,upstream,model,proxy,eager,replica,device,tile,creativity,overlap):
        self.upstream=upstream
        self.model=model
        self.proxy=proxy
        self.eager=eager
        self.replica=replica
        self.device=device
        self.tile=tuple(tile)
        self.creativity=creativity
        self.overlap=overlap
        self.rows=[]
        self.K=inspect.getmodule(type(upstream)).K
        self.normal=proxy.encoder if isinstance(proxy,MixedVAE) and isinstance(proxy.encoder,StandaloneVAE) else proxy.decoder if isinstance(proxy,MixedVAE) else proxy
    def compiler_state(self):
        return copy.deepcopy(self.normal.telemetry()['accelerated_phases'])
    def full(self,x,transformer=None,*,patch=False,placement=None,blend_window=None):
        size=tuple(x.shape[1:3]) if patch else self.tile
        proxy=self.eager if patch else self.proxy
        before=self.replica.controller.tile_calls
        calls_before=self.replica.controller.calls['NVFP4']
        enc=proxy.encoder if isinstance(proxy,MixedVAE) else proxy
        dec=proxy.decoder if isinstance(proxy,MixedVAE) else proxy
        enc_before=enc.calls['encode']
        dec_before=dec.calls['decode']
        y,r=grouped(self.upstream,self.model,proxy,x,1,self.creativity,self.overlap,v.sync,v.interrupt,v.log,
                    group_size=1 if patch else min(GROUP,len(x)),rectangular=False,conditioning_factor=4,
                    transformer_fn=self.replica if transformer is None else transformer,private_transformer=self.replica.core,tile_hw=size,record_group_wall=True,placement=placement,blend_window=blend_window)
        y=y.detach().cpu().float()
        v.sync(self.device)
        actual=self.replica.controller.tile_calls-before
        expected=len(x)*r['tiles_per_frame']
        if self.replica.controller.calls['NVFP4']-calls_before!=300*actual or (transformer is None and actual!=expected) or actual>expected or (patch and expected!=1):raise RuntimeError('Native tile accounting failed')
        if enc.calls['encode']-enc_before!=expected or dec.calls['decode']-dec_before!=expected:raise RuntimeError('VAE tile accounting failed')
        if y.shape!=x.shape or not torch.isfinite(y).all():raise RuntimeError('Invalid UHD delivery')
        r.update(actual_neural_tiles=actual,requested_tiles=expected,patch=patch)
        self.rows.append(r)
        return y
    def patch(self,x):return self.full(x,patch=True)
    def velocity_adapter(self):
        th,tw,_,_,ph,pw,ys,xs=explicit_tile_plan(self.K,2160,3840,1,self.tile,self.overlap)
        if (ph,pw)!=(2160,3840):raise RuntimeError('Unexpected padded UHD geometry')
        positions=[]
        windows=[]
        for r,y in enumerate(ys):
            for c,x in enumerate(xs):
                positions.append((y,x))
                windows.append(self.K.window(th//8,tw//8,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1)[None,None])
        return VelocityReuse(self.replica,positions,windows,(ph,pw),(th,tw))


@contextlib.contextmanager
def isolated_session(upstream,model,vae,path,device,tile,creativity,overlap,policy,cache_root,info,tiny=None,phase=None,defer_replica=False,fuse_qkv=False):
    import comfy.model_management as mm
    replica=core=normal=eager=alt=session=None
    tick=time.perf_counter()
    try:
        info['managed_unload']=unload_managed(mm,model,vae,device,v.sync,require_clear=True)
        if not defer_replica:replica=PackedReplica(model,upstream,policy,device,v.sync,v.interrupt,v.log,fuse_qkv=fuse_qkv)
        m=memory_snapshot(device)
        if m['device_free_bytes']+max(0,m['reserved_bytes']-m['allocated_bytes'])<5*1024**3:raise Unavailable('Standalone VAE build requires >=5 GiB available')
        core,replaced=build_core(path,vae.vae_dtype,device)
        v.sync(device)
        info['plain_modules']=replaced
        normal=StandaloneVAE(vae,device,mm,v.sync,core,'existing' if phase else 'inductor')
        eager=StandaloneVAE(vae,device,mm,v.sync,core,'existing')
        if phase in ('encode','decode'):alt=TinyDirect(tiny,device,mm)
        session=Session(upstream,model,MixedVAE(normal,alt,phase) if alt else normal,eager,replica,device,tile,creativity,overlap)
        def load_replica():
            nonlocal replica
            if replica is None:
                t=time.perf_counter()
                replica=PackedReplica(model,upstream,policy,device,v.sync,v.interrupt,v.log,fuse_qkv=fuse_qkv)
                session.replica=replica
                info['deferred_replica_build_wall_s']=time.perf_counter()-t
            return replica
        session.load_replica=load_replica
        info['model_build_wall_s']=time.perf_counter()-tick
        info['cache']={}
        with cc.scoped_cache(cache_root,info['cache']):
            try:yield session
            finally:
                info['compiled_vae']=normal.telemetry()
                info['patch_vae']=eager.telemetry()
                info['private']=replica.telemetry() if replica is not None else None
                info['scheduler_calls']=session.rows
                if alt:info['tiny']=alt.telemetry()
                info['managed_loaded_sizes']=[int(z.patcher.loaded_size()) for z in (model,vae)]
        if any(info['managed_loaded_sizes']):raise RuntimeError('Managed primary weights reloaded in isolated trial')
    finally:
        if normal:normal.close()
        if eager:eager.close()
        if replica:replica.close()
        session=replica=normal=eager=core=alt=None
        if phase: mm.unload_all_models()
        info['release']=life.release(device)
        info['cold_total_wall_s']=time.perf_counter()-tick


def auto_tiny(nodes):
    cls=nodes.NODE_CLASS_MAPPINGS.get('VAELoader') or getattr(nodes,'VAELoader',None)
    if cls is None:raise Unavailable('Built-in VAELoader unavailable')
    choices=cls.INPUT_TYPES()['required']['vae_name'][0]
    if 'taef1' not in choices:raise Unavailable('TAEF1 not installed (both taef1_encoder.pth and taef1_decoder.pth in models/vae_approx); no download attempted')
    tiny=cls().load_vae('taef1')[0]
    return tiny


def full_sequence(session,prepared):
    results=[]
    groups=[]
    for i in range(0,len(prepared),GROUP):
        v.interrupt()
        tick=time.perf_counter()
        results.append(session.full(prepared[i:i+GROUP]))
        groups.append(time.perf_counter()-tick)
    return torch.cat(results),{'group_wall_s':groups}


def patch_probe(session,prepared,reference,rows):
    """Actual eager-VAE/NVFP4 patch cost and central quality, no oracle scheduling."""
    frame=prepared[0]
    H,W=frame.shape[:2]
    # Select textured area from source alone; rank on a coarse grid, not the reference.
    gray=frame[::8,::8].mean(-1)
    energy=torch.zeros_like(gray)
    energy[:-1,:]+=(gray[1:,:]-gray[:-1,:]).abs()
    energy[:,:-1]+=(gray[:,1:]-gray[:,:-1]).abs()
    s=torch.nn.functional.avg_pool2d(energy[None,None],kernel_size=16,stride=8)[0,0]
    ind=int(s.argmax())
    cy=(ind//s.shape[1]*8+8)*8
    cx=(ind%s.shape[1]*8+8)*8
    for size in PATCH_SIZES:
        v.interrupt()
        y=max(0,min(H-size,cy-size//2))
        x=max(0,min(W-size,cx-size//2))
        crop=frame[y:y+size,x:x+size][None]
        row=dict(size=size,rect=[y,x,size,size],status='running')
        rows.append(row)
        tick=time.perf_counter()
        out=session.patch(crop)
        row['first_wall_s']=time.perf_counter()-tick
        del out
        tick=time.perf_counter()
        out=session.patch(crop)
        row['warm_wall_s']=time.perf_counter()-tick
        margin=32 if size==128 else 64
        inner=(slice(None),slice(margin,size-margin),slice(margin,size-margin))
        row.update(status='complete',context=margin,central_quality=quality(reference[0:1,y:y+size,x:x+size][inner],out[inner],crop[inner]))
        del out


def metrics(ref,y,x):
    rows=[quality(ref[i:i+1],y[i:i+1],x[i:i+1]) for i in range(len(y))]
    delta=[float(((y[i]-y[i-1])-(ref[i]-ref[i-1])).abs().mean()) for i in range(1,len(y))]
    return rows,delta


def export(root,first,name,y,row,ref=None,temporal=False):
    # Still comparisons are separate PNGs, never SBS. For temporal candidates
    # include standalone video and matched reference-left SBS at native resolution.
    p.export_images(root,1,first,name,y[:2],None,row)
    if not temporal:return
    tick=time.perf_counter()
    for suffix,right in (('standalone',None),('SBS',y)) if ref is not None else (('standalone',None),):
        rel=f'videos/{name}-{suffix}.mp4'
        try:
            item=encode_video(ref if right is not None else y,root/rel,right=right,check_interrupt=v.interrupt)
            item['archive_name']=rel
            row['diagnostic_media'][rel]=item
        except Exception as e:
            if v.cancellation(e):raise
            row['diagnostic_media_errors'].append(dict(file=rel,error=f'{type(e).__name__}: {str(e)[:500]}'))
    row['video_export_wall_s']=time.perf_counter()-tick


def run_experiments(x,prepared,prep_wall,session_factory,run_control,report,device,export_fn,load_tiny,run_uhd_bf16=None):
    rows=report['trials']
    sample=x[:GROUP]
    def trial(name,fn):
        v.interrupt()
        v.log('UHD temporal '+name)
        r={'trial':name,'status':'running'}
        rows.append(r)
        try:
            y=fn(r)
            r['status']='complete'
            if y is not None:r['output_sha256']=life.hashes(y)
            return y,r
        except BaseException as e:
            r.update(status='interrupted' if v.cancellation(e) else 'skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:1200]}')
            if not isinstance(e,Exception) or v.cancellation(e) or isinstance(e,RestoreFailure):raise
        r['post_failure_cleanup']=life.release(device)
        return None,r
    def sentinel(r):
        y,d=run_control(sample)
        r.update(d)
        return y
    y,r=trial('warmup-BF16',sentinel)
    del y
    if r['status']!='complete':return
    y,initial=trial('initial-BF16-sentinel',sentinel)
    del y
    if initial['status']!='complete':return
    def recover(name):
        y,r=trial('recovery-after-'+name,sentinel)
        del y
        if r['status']!='complete':
            report['stop_reason']='BF16 sentinel failed'
            return False
        r['exact_vs_initial']=r['output_sha256']==initial['output_sha256']
        check=life.recovery_check(r,initial)
        report['controls'].append(dict(trial=name,**check))
        if not check['passed']:report['stop_reason']='BF16 recovery degraded; restart ComfyUI'
        return check['passed']
    def session_trial(r,operation,phase=None,tiny=None):
        info={}
        r['session']=info
        with session_factory(info,tiny,phase) as session:
            # Warm one representative tile at the exact baseline signature (not
            # a whole frame); warmup/setup kept separate from measured inference.
            th,tw=session.tile
            tick=time.perf_counter()
            session.full(prepared[:1,:th,:tw])
            r['warmup_wall_s']=time.perf_counter()-tick
            warm_snapshot=session.compiler_state()
            tick=time.perf_counter()
            out,detail=operation(session)
            v.sync(device)
            wall=time.perf_counter()-tick
            r.update(detail,wall_s=wall,frames=len(out),fps=len(out)/wall,wall_including_preparation_s=wall+prep_wall,fps_including_preparation=len(out)/(wall+prep_wall))
            g=r['group_wall_s']
            if not r.get('lookahead'):r['last_group_fps']=GROUP/g[-1]
            after=session.compiler_state()
            r['compiled_before']=warm_snapshot
            r['compiled_after']=after
            expected=set() if phase else {'encode','decode'}
            def state(rows):return {z['phase']:(z.get('inductor_calls',{}).get('compiled_graphs',0),z.get('inductor_calls',{}).get('executed_graphs',0),z['delivered_calls']) for z in rows}
            a,b=state(warm_snapshot),state(after)
            r['vae_execution']='eager' if phase else 'compiled'
            r['compiled_reuse_verified']=None if phase else set(a)==set(b)==expected and all(a[k][0]>0 and a[k][0]==b[k][0] and b[k][1]>a[k][1] and b[k][2]>a[k][2] for k in expected)
            if phase and (a or b):raise RuntimeError('Unexpected compiled calls in eager VAE experiment')
            if not phase and not r['compiled_reuse_verified']:raise RuntimeError('Expected compiled VAE phase reuse not verified')
        return out
    base,br=trial('4K-direct-compiled-control',lambda r:session_trial(r,lambda s:full_sequence(s,prepared)))
    if base is not None:export_fn('4K-direct-compiled-control',base,br,None,True)
    if not recover('4K-direct-compiled-control') or base is None:return
    if run_uhd_bf16 is not None:
        def check_bf16(r):
            y,d=run_uhd_bf16(prepared[:2])
            r.update(d)
            r['compiled_vs_BF16'],_=metrics(y,base[:2],x[:2])
            return y
        y,r=trial('4K-direct-BF16-quality-anchor',check_bf16)
        if y is not None:export_fn('4K-direct-BF16-quality-anchor',y,r,None,False)
        del y
        if not recover('4K-direct-BF16-quality-anchor'):return
    def candidate(name,op,temporal=True,phase=None,tiny=None):
        y,r=trial(name,lambda r:session_trial(r,op,phase,tiny))
        if y is not None:
            r['per_frame'],r['adjacent_delta_mae_vs_reference']=metrics(base,y,x)
            r['speedup_including_preparation']=r['fps_including_preparation']/br['fps_including_preparation']
            export_fn(name,y,r,base,temporal)
        del y
        return recover(name)
    # Establish actual patch costs on the current device/clip, not historical guesses.
    def probe(r):
        info={}
        r['session']=info
        r['patch_probes']=[]
        with session_factory(info,None,None) as session:patch_probe(session,prepared,base,r['patch_probes'])
    _,r=trial('4K-patch-size-probe',probe)
    if not recover('4K-patch-size-probe'):return
    if r['status']=='complete':
        costs={int(p['size']):1.20*float(p['warm_wall_s']) for p in r['patch_probes'] if p['status']=='complete'}
        report['patch_cost_model']={'costs_s':costs,'margin':1.20,'reference_full_frame_s':br['wall_s']/len(base)}
        for name,bidir in [('4K-adaptive-causal',False),('4K-adaptive-lookahead',True)]:
            if not candidate(name,lambda s,b=bidir:adaptive_sequence(x,prepared,s,costs,br['wall_s']/len(base),v.interrupt,bidirectional=b,interval=8,sync=v.sync)):return
    else:
        rows.extend(dict(trial=name,status='skipped',reason='Patch size probe failed') for name in ('4K-adaptive-causal','4K-adaptive-lookahead'))
    # Tiny experiments are explicitly eager, including the matched conventional
    # VAE baseline. No new compiled signatures after the moving-footage trials.
    try:
        tiny=load_tiny()
        report['tiny_vae']='TAEF1 auto-loaded'
    except Exception as e:
        if v.cancellation(e):raise
        report['tiny_vae']=f'{type(e).__name__}: {str(e)[:500]}'
        rows.extend(dict(trial='4K-tiny-'+ph,status='skipped',reason=report['tiny_vae']) for ph in ('encode','decode'))
        return
    eager,er=trial('4K-eager-vae-control',lambda r:session_trial(r,lambda s:full_sequence(s,prepared),phase='eager-control'))
    if eager is not None:
        er['per_frame'],er['adjacent_delta_mae_vs_reference']=metrics(base,eager,x)
        export_fn('4K-eager-vae-control',eager,er,base,False)
    if not recover('4K-eager-vae-control') or eager is None:return
    for phase in ('encode','decode'):
        name='4K-tiny-'+phase
        y,r=trial(name,lambda r,ph=phase:session_trial(r,lambda s:full_sequence(s,prepared),ph,tiny))
        if y is not None:
            r['per_frame'],r['adjacent_delta_mae_vs_reference']=metrics(base,y,x)
            r['per_frame_vs_eager'],_=metrics(eager,y,x)
            r['speedup_vs_eager']=r['fps_including_preparation']/er['fps_including_preparation']
            r['speedup_including_preparation']=r['fps_including_preparation']/br['fps_including_preparation']
            export_fn(name,y,r,base,False)
        del y
        if not recover(name):return


class ImageSRTemporalUHDBenchmark(ImageSRStandaloneBenchmark):
    DESCRIPTION='Direct 4K control, GPU detail transport, cost-aware local neural repair, causal/lookahead comparison, eager TAEF1 phase tests.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap,vae_checkpoint):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        if len(cases)!=1:raise ValueError('Use one trimmed 1280x720 video with at least 8 frames')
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
        if not path or not str(path).lower().endswith('.safetensors'):raise ValueError('Select matching conventional FLUX VAE safetensors')
        cap=capabilities()
        key,identity=cc.namespace(device,cap)
        user=Path(folder_paths.get_user_directory()) if callable(getattr(folder_paths,'get_user_directory',None)) else Path(folder_paths.get_output_directory()).parent/'user'
        cache_root=user/'kandinsky_compile_cache'/key
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-uhd-temporal-{uuid.uuid4().hex[:10]}'
        label,clip,first=cases[0]
        case={'label':label,'first_frame':first}
        report=dict(version=v.VERSION,kind='uhd_motion_adaptive',case=case,cache_namespace=key,cache_identity=identity,capabilities=cap,vae_checkpoint=vae_checkpoint,gpu_name=torch.cuda.get_device_name(device),torch_version=str(torch.__version__),input_limit=input_limit,creativity=creativity,overlap=overlap,requested_frames=FRAMES,trials=[],controls=[],status='running',evaluation_instructions='Direct 4K control and two adaptive modes: compare standalone PNGs and full-resolution HEVC CRF8 4:4:4 8fps videos (SBS reference left). Tiny VAE candidates have PNG samples only, compared to eager and compiled controls numerically. Flag unacceptable outputs only. Send report ZIP, keep evaluation local. No quality score inferred. Total throughput includes all scheduled future anchors; not sustained streaming FPS.\n')
        tick=time.perf_counter()
        report_path=None
        try:
            if not cap['torch_compile_api'] or not cap['triton']['present']:raise Unavailable('Validated compiled baseline needs Inductor/Triton')
            x=life.decode_sequence(loader,clip,first,input_limit,case,frames_requested=FRAMES)
            case['source_stats']=source_stats(x)
            if tuple(x.shape[1:3])!=(720,1280):raise ValueError('This UHD screen requires actual 1280x720 working frames')
            if any(s['near_black_fraction']>.98 and s['mean']<.025 for s in case['source_stats'][:2]):raise ValueError('Trim black opening')
            rect=True
            try:plan=grouped_tile_plan(K,720,1280,2,int(model.tile),overlap,True)
            except ValueError as e:
                if 'No smaller aligned' not in str(e):raise
                rect=False
                plan=grouped_tile_plan(K,720,1280,2,int(model.tile),overlap,False)
            tile=plan[:2]
            prep=time.perf_counter()
            prepared=v.resize(x,2160,3840)
            prep_wall=time.perf_counter()-prep
            report['geometry']=dict(tile_hw=list(tile),source_hw=[720,1280],output_hw=[2160,3840],factor=1,conditioning_factor=4,prep_wall_s=prep_wall,tiles_per_frame=len(explicit_tile_plan(K,2160,3840,1,tile,overlap)[-2])*len(explicit_tile_plan(K,2160,3840,1,tile,overlap)[-1]))
            def factory(info,tiny,phase):return isolated_session(upstream,model,vae,path,device,tile,creativity,overlap,policy,cache_root,info,tiny,phase)
            def control(d):return render(upstream,model,vae,d,creativity,overlap,'BF16',policy,rect,False,False,'existing',group_size=GROUP)
            def uhd_bf16(d):
                import comfy.model_management as mm
                from .engine import PhaseVAE
                from .pareto import Correction
                proxy=PhaseVAE(vae,device,mm,v.sync)
                y,r=grouped(upstream,model,proxy,d,1,creativity,overlap,v.sync,v.interrupt,v.log,group_size=2,conditioning_factor=4,transformer_fn=Correction(1.,'cuDNN'),tile_hw=tile)
                return y.detach().cpu().float(),r
            run_experiments(x,prepared,prep_wall,factory,control,report,device,lambda n,y,r,ref,t:export(root,first,n,y,r,ref,t),lambda:auto_tiny(nodes),uhd_bf16)
            report['status']='stopped' if report.get('stop_reason') else 'partial' if any(r['status'] in ('skipped','failed') for r in report['trials']) else 'complete'
        except BaseException as e:
            report.update(status='interrupted' if v.cancellation(e) else 'failed',error=f'{type(e).__name__}: {str(e).replace(str(clip),"<clip>")[:1200]}')
            raise
        finally:
            report['total_wall_before_archive_s']=time.perf_counter()-tick
            try:report_path=v.save_report(upstream,report)
            except Exception as e:v.log('UHD temporal report failed: '+str(e))
        if report_path is None:raise RuntimeError('Report not saved; see console')
        return {'ui':{'text':[str(report_path)]},'result':()}
