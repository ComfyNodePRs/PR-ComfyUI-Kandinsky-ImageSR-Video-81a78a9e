"""Matched execution-engine benchmark; final VAE architecture is frozen."""
import inspect,time,uuid,importlib.util
from pathlib import Path
import torch
from . import video as v, precision_images as image_helpers, lifecycle as life, compile_cache as cc
from .execution import Unavailable,RestoreFailure,capabilities,CoreMethod,ExecutionVAE
from .execution_benchmark import render
from .standalone_benchmark import ImageSRStandaloneBenchmark
from .temporal_uhd_benchmark import isolated_session
from .quantized import load_policy,validate_layout
from .spatial import grouped_tile_plan
from .full_neural_benchmark import geometry
from .final_vae import final_policies
from .pipeline_engine import ResidentPipeline, HardwareSampler, sequence, prep_frame
from .parallel_engine import ParallelPipeline, PLANS, expected_counts
from .rtx_vae import RTXPhase
from .fp8_vae import EXPERIMENTS,engine_key,engine_plan,candidate_modes,dark_gradient_diagnostics,FOCUSED_EXPERIMENTS,FOCUSED_MODES
from .rtx_runtime import capability as rtx_capability, runtime_scope, child as rtx_child, BENCHMARK_DEADLINE, remaining_seconds
from contextlib import nullcontext, ExitStack
from .pareto import memory_snapshot
from .report_checkpoint import ReportCheckpoint, CheckpointError
from .critical_path import WINNER,CANDIDATES,TILE8,OPTIMIZED,FUSED_MODES,BATCH_MODES,budget,profile_native_ops
from .transformer_accel import activation_scope, compiled_math_scope, profile_blocks

FRAMES=32
# Batching/stream experiments parked after v0.3.9a. Keep identical resident
# runner for every measured trial; each phase gets independent eligibility.
STACKED_CONTROL='tensorrt-rtx-encode-fp16'
# Keep backend, precision and architecture independently visible. Each decoder
# candidate is measured against the same BF16 Inductor decoder and FP16 encoder.
NATIVE_DECODER_CONTROL='decoder-native-original'
REPEAT_CONTROL='optimized-control-repeat'
DECODER_VARIANTS={
    NATIVE_DECODER_CONTROL:('native','original'),
    'decoder-fp16-original':('fp16','original'),
    'decoder-fp16-scaled-scores':('half-scaled-scores','original'),
    'decoder-fp16-bf16-scores':('half-bf16-scores','original'),
    'decoder-fp16-fp32-scores':('half-fp32-scores','original'),
    'decoder-fp16-bf16-math':('half-bf16-attention-math','original'),
    'decoder-fp16-fp32-math':('half-fp32-attention-math','original'),
    'decoder-fp16-bf16-block':('half-bf16-attention-block','original'),
    'decoder-fp16-bf16-block-norms':('half-bf16-attention-norms','original'),
}
SAFE_ORDER=(STACKED_CONTROL,)+tuple(DECODER_VARIANTS)


def decoder_video_screen(candidate,control):
    """Normalized matched speed comparison; 2% allowance for timing noise.
    Numerical similarity is deliberately NOT an input to this decision.
    """
    relative=candidate['speedup']/control['speedup']
    return relative,relative>=.98


def phase_policy(mode):
    if mode in CANDIDATES or mode==REPEAT_CONTROL:return {'encode':'fp16','decode':DECODER_VARIANTS[WINNER][0]}
    if mode==STACKED_CONTROL:return {'encode':'fp16'}
    if mode in DECODER_VARIANTS:return {'encode':'fp16','decode':DECODER_VARIANTS[mode][0]}
    return {}

DISABLED_GRAPH_REASON=('Deferred after v0.3.9 native CUDA allocation/capture abort; '
                       'not safe to repeat whole-tile capture in this process.')
from .pareto import quality
from .deep_vae import collect_phase
from .stage_vae import build,summarize,POLYPHASE
from .residency_benchmark import source_stats
from .consolidation import balanced_placement,module_scope,fused_calibration,phase_data

class ImageSRParallelBenchmark(ImageSRStandaloneBenchmark):
    DESCRIPTION = 'Direct 4K: accepted compounded VAE and segmented Sage3; final bounded sparse FP4 experiment.'

    @torch.inference_mode()
    def evaluate(self, model, vae, clips, input_limit, creativity, overlap, vae_checkpoint):
        import nodes, folder_paths
        auto_frames=getattr(self,"auto_frames",None)
        production_auto=auto_frames is not None and getattr(self,"production_setup",False)
        def setup_stage(n):
            if production_auto:print(f"KANDINSKY_SETUP_STAGE {n}",flush=True)
        cases = [("first-chunk-calibration","<in-memory>",0)] if auto_frames is not None else image_helpers.parse_clips(clips)
        if len(cases) != 1:
            raise ValueError('Use one trimmed moving 720p video with 32 consecutive frames')
        device = torch.device(model.patcher.load_device)
        if device.type != 'cuda':
            raise ValueError('CUDA required')
        policy = load_policy()
        validate_layout(model.patcher.model, policy)
        cls = nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader = nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:
            raise RuntimeError('Install original LVNodes')
        upstream = cls()
        K = inspect.getmodule(type(upstream)).K
        path = folder_paths.get_full_path('vae', vae_checkpoint)
        if not path or not str(path).lower().endswith('.safetensors'):
            raise ValueError('Select matching conventional FLUX ae.safetensors')
        cap = capabilities()
        key, identity = cc.namespace(device, cap)
        user = Path(folder_paths.get_user_directory()) if callable(getattr(folder_paths, 'get_user_directory', None)) else Path(folder_paths.get_output_directory()).parent / 'user'
        cache = user / 'kandinsky_compile_cache' / key
        root = Path(folder_paths.get_output_directory()) / 'kandinsky_imagesr_video_reports' / f'v{v.VERSION}-parallel-{uuid.uuid4().hex[:10]}'
        label, clip, first = cases[0]
        case = {'label': label, 'first_frame': first}
        report = dict(version=v.VERSION, kind='critical_path_native_execution', case=case, cache_namespace=key, cache_identity=identity, capabilities=cap,
                      vae_checkpoint=vae_checkpoint, gpu_name=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                      vae_dtype=str(vae.vae_dtype), creativity=creativity, overlap=overlap, requested_frames=FRAMES,
                      trials=[], controls=[], sessions={}, calibration={}, status='running',
                      evaluation_instructions='Standalone full-resolution PNGs. Compare candidates to native-graph-fp8-decode-spatial (accepted compounded VAE + segmented Sage3 stack; any fallback explicitly reported). Original resident reference also included. Flag visible artifacts only. Numerical metrics advisory; nonfinite/shape/dtype failures are hard stops. Short screens use 6 fresh frames; finalists use 32. All output frames use full-resolution neural inference and full global attention. SageAttention quantization is experimental. No SBS. Share report ZIP only.\n')
        from .sage_backend import inventory as sage_inventory
        report['capabilities']['sageattention']=sage_inventory()
        report['capabilities']['tensorrt_rtx']={'status':'not_probed_yet'}
        report['allocator_backend']=life.allocator_name()
        for name in ('cupy','pynvml','psutil'):
            try:report['capabilities'][name]={'present':importlib.util.find_spec(name) is not None}
            except Exception:report['capabilities'][name]={'present':False}
        report['frozen_policy']='pca-deep-encode25-decode50'
        report['previous_warm_fps']=0.80594
        report['previous_compounded_vae_fps']=0.7788862627444072
        report['quality_policy']='shape/dtype/finite hard gates; PSNR, RMSE, MAE, max pixel and edge metrics advisory; no automatic adoption'
        started = time.perf_counter()
        reference = None
        baseline = None
        journal=ReportCheckpoint(root.parent/(root.name+'-checkpoint-report.zip'), v.REPORT_MAX_BYTES)
        report['checkpoint_filename']=journal.path.name
        report['candidate_order']=[OPTIMIZED,'accepted graph control','matched 6-frame control','validated strong VAE route restoration','real QKV capture','real packed projection GEMMs','full-size sparse FP4 native kernels','final sparse speed decision','repeat control']
        report['benchmark_budget']={'target_total_s':1800,'optional_gpu_cutoff_s':1560,'reserve_s':240,'note':'Bounded child timeouts; parent calibration, cleanup and archive IO can overrun.'}
        report['trials'].append({'trial':'tile-cuda-graph','status':'skipped','reason':DISABLED_GRAPH_REASON})
        def checkpoint(stage, active_trial=None):
            report['total_wall_before_archive_s']=time.perf_counter()-started
            saved=journal.save(report,stage,active_trial=active_trial)
            if saved!=journal.path:v.log('Checkpoint exceeds ZIP cap; latest full JSON: '+str(saved))
            return saved
        checkpoint('initialization')
        v.log('Crash checkpoint (send if process terminates): '+str(journal.path))

        def trial(name, fn, ref=None, base=None):
            v.interrupt()
            v.log('Execution pipeline: '+name)
            r={'trial':name,'status':'running'}
            report['trials'].append(r)
            checkpoint('measurement-start',name)
            try:
                torch.cuda.reset_peak_memory_stats(device)
                with HardwareSampler(report['gpu_name']) as sampler:
                    y,detail=fn()
                r.update(detail,status='complete',hardware=sampler.result(),peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),memory_after=memory_snapshot(device))
                # Preserve performance data before expensive image metrics/export.
                r['status']='measured'
                checkpoint('measurement-complete',name)
                r['output_sha256']=[life.hashes(a)[0] for a in y]
                if ref is not None:
                    r['per_frame']=[quality(a,b,x[i:i+1]) for i,(a,b) in enumerate(zip(ref,y))]
                    if 'fp8' in name or name.startswith('frontier-'):r['dark_gradient_diagnostics']=[dark_gradient_diagnostics(ref[i],y[i]) for i in (0,len(y)//2,len(y)-1)]
                    # Execution-only changes should be substantially closer than architectural variants.
                    # Exact is reported separately; numerical gate is not proof of bitwise equivalence.
                    r['exact_frames']=sum(q.get('exact',False) for q in r['per_frame'])
                    r['execution_quality_gate']=all(q.get('same_shape') and (q.get('exact') or ((q.get('psnr_db') or 0)>=45 and q.get('rgb_mae',1)<=.003 and q.get('rgb_max',1)<=.08)) for q in r['per_frame'])
                    r['matched_control']=base['trial']
                    r['warm_speedup_vs_matched_control']=r['warm_fps_including_preparation']/base['warm_fps_including_preparation']
                    r['provisional_speed_quality_gate']=r['warm_speedup_vs_matched_control']>1.03 and r['compiled_graph_count_stable'] is True  # legacy field; visual review required
                    r['visual_review_required']=True
                    r['numerical_gate_advisory_only']=True
                    r['performance_candidate']=r['warm_speedup_vs_matched_control']>1.0 and r['compiled_graph_count_stable'] is True
                media={}
                errs=[]
                for i in (0,len(y)//2,len(y)-1):
                    tmp={}
                    image_helpers.export_images(root,1,first+i,name,y[i],None,tmp)
                    media.update(tmp['diagnostic_media'])
                    errs.extend(tmp['diagnostic_media_errors'])
                r.update(diagnostic_media=media,diagnostic_media_errors=errs,status='complete')
                checkpoint('trial-complete-before-teardown',name)
                return y,r
            except Exception as e:
                if v.cancellation(e) or isinstance(e,(RestoreFailure,CheckpointError)):raise
                r.update(status='skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:1000]}')
                checkpoint('trial-failed-before-teardown',name)
            return None,r

        def sentinel(name, initial=None):
            def observe(label):
                y, r = render(upstream, model, vae, x[:1], creativity, overlap, 'BF16', policy, rect, False, False, 'existing', group_size=1)
                r.update(trial=label, status='complete', output_sha256=life.hashes(y))
                report['controls'].append(r)
                if initial is not None:r['exact_vs_initial'] = r['output_sha256'] == initial['output_sha256']
                return r
            r=observe(name)
            if initial is not None:
                if getattr(self,'production_setup',False) and auto_frames is not None:
                    def warm_retry():
                        v.interrupt()
                        v.log('Setup recovery: timing-only slowdown after model reload; checking one warm repeat')
                        checkpoint('recovery-warm-retry',name)
                        return observe(name+'-warm-retry')
                    decision=life.qualify_production_recovery(r,initial,warm_retry)
                    report.setdefault('production_recovery',{})[name]=decision
                    if not decision['passed']:
                        checkpoint('recovery-failed',name)
                        raise RestoreFailure('Production recovery integrity gate failed: '+ '; '.join(decision['hard_reasons']))
                    if decision['decision']=='timing-advisory':
                        v.log('Setup recovery: identical BF16 output and available memory within budget; timing slowdown recorded as advisory. Optimized child qualification still required.')
                    elif decision['decision']=='warm-retry-passed':
                        v.log('Setup recovery: warm repeat passed')
                else:
                    r['recovery']=life.recovery_check(r,initial)
                    if not r['recovery']['passed']:
                        checkpoint('recovery-failed',name)
                        raise RestoreFailure('BF16 recovery failed; restart ComfyUI')
            checkpoint('sentinel-complete',name)
            return r

        deadline_token=BENCHMARK_DEADLINE.set(time.monotonic()+1560.)
        try:
            x = life.decode_sequence(loader, clip, first, input_limit, case, frames_requested=FRAMES) if auto_frames is None else v.resize(auto_frames.detach().cpu().float().contiguous(),720,1280)
            case['source_stats'] = source_stats(x)
            report['requested_frames']=len(x)
            if auto_frames is not None and len(x)!=6:raise ValueError('Automatic preparation requires six real frames')
            if tuple(x.shape[1:]) != (720, 1280, 3):
                raise ValueError('Requires 1280x720 RGB working frames')
            if any(s['near_black_fraction'] > .98 and s['mean'] < .025 for s in case['source_stats'][:2]):
                raise ValueError('Trim black opening')
            rect = True
            try:
                plan = grouped_tile_plan(K, 720, 1280, 2, int(model.tile), overlap, True)
            except ValueError as e:
                if 'No smaller aligned' not in str(e):
                    raise
                rect = False
                plan = grouped_tile_plan(K, 720, 1280, 2, int(model.tile), overlap, False)
            tile = plan[:2]
            if tuple(tile)!=(832,1024) or abs(overlap-.25)>1e-6 or geometry(K,tile,.0625)["tiles_per_frame"]!=12:raise ValueError("Use established 832x1024 geometry and overlap .25 for matched v0.3.4 screen")
            # Only the calibration frames are pre-resized; measured trials include actual preparation.
            x=x.detach().cpu().float().contiguous()
            try:
                import psutil
                if psutil.virtual_memory().available<12*1024**3:raise Unavailable('32-frame reference and candidate tensors require at least 12 GiB available host RAM before sessions')
            except ImportError:pass
            prepared=torch.cat([v.resize(x[i:i+1],2160,3840) for i in range(4)])
            report['baseline_geometry']=geometry(K,tile,overlap)
            sentinel('warmup-BF16')
            initial=sentinel('initial-BF16')
            tile=(768,1024)
            report['screen_geometry']=geometry(K,tile,.0625)
            def track(name,fn,defer_replica=False,tile_override=None):
                if remaining_seconds()<60:raise Unavailable('Focused benchmark budget exhausted before '+name)
                info={'status':'running','stage':'setup'}
                report['sessions'][name]=info
                v.log('Execution session setup: '+name)
                checkpoint('session-setup',name)
                try:
                    from torch._dynamo import reset_code
                    reset_code(CoreMethod.forward.__code__)
                    info['private_wrapper_reset_before']=True
                    with isolated_session(upstream,model,vae,path,device,tuple(tile_override) if tile_override else TILE8 if name=='critical-eight-tiles' or name.startswith('native-big-vae-') else tile,creativity,overlap,policy,cache,info,phase=None,defer_replica=defer_replica,fuse_qkv=name in FUSED_MODES) as s:
                        fn(s,info)
                        info['stage']='model-teardown'
                        checkpoint('session-before-model-teardown',name)
                    info['status']='complete'
                    info['stage']='cleanup'
                except Exception as e:
                    if v.cancellation(e) or isinstance(e,(RestoreFailure,CheckpointError)):raise
                    info.update(status='skipped' if isinstance(e,Unavailable) else 'failed',error=f'{type(e).__name__}: {str(e)[:1200]}')
                    if name!='calibration' and not any(r['trial']==name for r in report['trials']):report['trials'].append({'trial':name,'status':info['status'],'error':info['error'],'where':'setup/warmup','diagnostic_media':info.get('diagnostic_media',{}),'diagnostic_media_errors':info.get('diagnostic_media_errors',[])})
                checkpoint('session-before-cleanup',name)
                try:
                    from torch._dynamo import reset_code
                    reset_code(CoreMethod.forward.__code__)
                    info['private_wrapper_reset_after']=True
                except Exception as e:info['private_wrapper_reset_error']=str(e)[:300]
                info['post_track_cleanup']=life.release(device)
                info['stage']='recovery'
                checkpoint('session-before-recovery',name)
                sentinel('recovery-after-'+name,initial)
                info['stage']='finished'
                checkpoint('session-finished',name)

            bases={}
            cal={}
            poly_names=[]
            screen_inputs={}
            graph_samples=[]
            graph_ti=[]
            engine_files={}
            child_config={}
            def calibrate(s,info):
                for phase in ('encode','decode'):
                    bases[phase],cal[phase]=collect_phase(s,prepared,phase,ranks=(.75,.5,.25),widths=(),exclude_upsample=True,probe_residuals=False)
                    report['calibration'][phase]=cal[phase]
                modules,rows=fused_calibration(s,prepared)
                report['calibration']['polyphase']=rows
                poly_names.extend(n for n in POLYPHASE if n in modules)
                report['qualified_polyphase']=list(poly_names)
                # Hold out real corrected latents from calibration; do not load a transformer during RTX engine build.
                screen_inputs['decode']=[z.detach().cpu().contiguous() for z in phase_data(s,prepared,'decode',True)]
            track('calibration',calibrate)
            if len(cal)!=2 or set(poly_names)!=set(POLYPHASE):raise Unavailable('Frozen VAE requires complete calibration and all three validated polyphase replacements')
            rows=final_policies(cal)['pca-deep-encode25-decode50']
            report['frozen_assignments']=summarize(rows)
            import json,zipfile
            prior=json.loads((Path(__file__).parent/'runtime_data/frozen_vae_assignments.json').read_text())
            if report['frozen_assignments']!=prior:raise Unavailable('Frozen architecture assignments differ from v0.3.8')

            def execute(s,info,mode):
                if mode=='tile-cuda-graph':raise Unavailable(DISABLED_GRAPH_REASON)
                if s.normal.adapters:raise RuntimeError('Install architecture before compile')
                tick=time.perf_counter()
                originals={"decoder."+n:s.eager.core.get_submodule("decoder."+n) for n in poly_names}
                mods=build(s.eager.core,rows,bases,poly_names)
                v.sync(device)
                info['policy_setup_wall_s']=time.perf_counter()-tick
                s.overlap=.0625
                is_ref=mode=='resident-prefetch-reference'
                batch=BATCH_MODES.get(mode,1)
                plan=(1,batch,1,batch,False,False)
                graph=False
                rtx_config=phase_policy(mode)
                rtx_phases=tuple(rtx_config)
                decoder_arch='original' if mode in CANDIDATES or mode==REPEAT_CONTROL else DECODER_VARIANTS.get(mode,('native','polyphase'))[1]
                nt=8 if mode=='critical-eight-tiles' else 12
                fused=mode in FUSED_MODES
                streamed=lookahead=mode=='critical-lookahead-compiled'
                def counters():
                    return {'encode':s.normal.calls['encode'],'decode':s.normal.calls['decode'],'transformer':s.replica.controller.tile_calls,'native_gemms':s.replica.controller.calls['NVFP4']}
                def compiled_counts():
                    return {r['phase']:(r['delivered_calls'],r.get('inductor_calls',{}).get('compiled_graphs',0),r.get('inductor_calls',{}).get('executed_graphs',0),r.get('engine_executions',0)) for r in s.compiler_state()}
                runner=None
                with module_scope(s.eager.core,mods), ExitStack() as scopes:
                    try:
                        tick=time.perf_counter()
                        th,tw=s.tile
                        eligible=True
                        if rtx_phases:
                            site=report['capabilities']['tensorrt_rtx']['site']
                            for phase in rtx_phases:
                                adapter=RTXPhase(s.eager.core,phase,device,site,user/'kandinsky_rtx_cache',
                                                 checkpoint=lambda stage:checkpoint(stage,mode),precision=rtx_config[phase],architecture=decoder_arch if phase=='decode' else 'polyphase',originals=originals if phase=='decode' else None)
                                s.normal.adapters[phase]=adapter
                                info.setdefault('rtx_phases',[]).extend(adapter.accel_rows)
                                if phase=='encode':
                                    w=s.normal.vae
                                    samples=[w.process_input(w.vae_encode_crop_pixels(px).movedim(-1,1)).to(device=device,dtype=w.vae_dtype) for px in phase_data(s,prepared,'encode',True)]
                                else:
                                    samples=[z.to(device=device,dtype=s.normal.vae.vae_dtype) for z in screen_inputs['decode-eight' if nt==8 else 'decode']]
                                # Build with only VAE resident. Compare identical inputs to the frozen Inductor backend.
                                comparator=ExecutionVAE(s.normal.vae,device,s.normal.mm,s.normal.sync,backend='inductor')
                                comparator.core=s.eager.core
                                try:
                                    with s.normal.context():adapter.screen(samples,lambda z:comparator.core_call(phase,z))
                                finally:
                                    comparator.close_acceleration()
                                    comparator.core=None
                                    del comparator,samples
                                torch.cuda.empty_cache()
                            if mode==OPTIMIZED:
                                for phase in rtx_phases:engine_files[phase]=str(s.normal.adapters[phase].cached_engine)
                                child_config.update(tile=list(s.tile),vae_dtype=str(s.normal.vae.vae_dtype),out_dtype=str(s.normal.out_dtype),intermediate_dtype=str(s.normal.mm.intermediate_dtype()))
                                # Verify the standalone child boundary arithmetic against the live wrapper.
                                px=prepared[:1,:th,:tw].to(device).contiguous().clamp(0,1)
                                w=s.normal.vae
                                rgb=px.movedim(-1,1)
                                a=w.process_input(w.vae_encode_crop_pixels(px).movedim(-1,1))
                                b=rgb*2.-1.
                                input_ok=torch.equal(a,b)
                                a=torch.linspace(-2,2,33,device=device,dtype=s.normal.out_dtype)
                                b=a.clone()
                                w.process_output(a)
                                b.add_(1.).div_(2.).clamp_(0.,1.)
                                output_ok=torch.equal(a,b)
                                child_config['wrapper_verified']=input_ok and output_ok
                                info['native_child_boundary_check']={'input':input_ok,'output':output_ok}
                                del px,rgb,a,b
                            if production_auto and mode==OPTIMIZED:
                                info['production_comparison_engines_only']=True
                                return None,None
                            info['rtx_pre_replica_memory']=memory_snapshot(device)
                            checkpoint('before-deferred-transformer-load',mode)
                            s.load_replica()
                        checkpoint('pipeline-warmup',mode)
                        # Warm both selected backends and native transformer, as in the reference.
                        s.full(prepared[:1,:th,:tw])
                        info['warmup_tile_wall_s']=time.perf_counter()-tick
                        runner=ParallelPipeline(s,plan) if batch>1 else ResidentPipeline(s,2 if streamed else 1,False,validate_raw_decode=True,lookahead=lookahead,expected_tiles=nt)
                        info['memory_gate']=runner.memory_gate
                        use_math=mode in CANDIDATES or mode==REPEAT_CONTROL
                        scale_mode='compiled' if mode=='critical-compiled-dynamic' else 'static' if use_math else 'dynamic'
                        scale_plan=scopes.enter_context(activation_scope(s.replica,scale_mode,margin=1.25 if mode.endswith('headroom') else 1.0))
                        math_counts=scopes.enter_context(compiled_math_scope(s.replica,runner.ti,use_math))
                        if scale_mode=='static':
                            # Four actual, spatially distinct tiles from the first four frames.
                            # Static global scale only; native per-block scales remain dynamic.
                            for j in range(len(prepared)):
                                v.interrupt()
                                zs=[]
                                for k in range(batch):
                                    _,_,cy,cx=runner.tiles[(j*3+k)%len(runner.tiles)]
                                    px=prepared[j:j+1,cy:cy+th,cx:cx+tw].to(device).contiguous().clamp(0,1)
                                    zs.append(runner.encode(px))
                                z=torch.cat(zs,dim=0) if batch>1 else zs[0]
                                if mode==OPTIMIZED:graph_samples.append(z.detach().cpu().contiguous())
                                velocity=s.replica(s.replica.core,z,runner.ti)
                                if not bool(torch.isfinite(velocity).all()):raise RuntimeError('Nonfinite scale calibration velocity')
                                del px,z,velocity,zs
                            scale_plan.freeze()
                            info['static_calibration']=dict(scale_plan.telemetry(),calibration_source_tiles=len(prepared)*batch,transformer_batch=batch)
                            if mode==OPTIMIZED:graph_ti.append(int(runner.ti[0].item()))
                        tick=time.perf_counter()
                        warm_px,_=prep_frame(x[:1],True)
                        warm_out,_=runner(warm_px)
                        if not torch.isfinite(warm_out).all():raise RuntimeError('Nonfinite pipeline warmup output')
                        if reference is not None:
                            info['warmup_quality']=quality(reference[0],warm_out,x[:1])
                            q=info['warmup_quality']
                            if rtx_phases:
                                # Standalone full-frame evidence even if later sustained run is rejected.
                                tmp={}
                                image_helpers.export_images(root,1,first,mode+'-screen',warm_out,None,tmp)
                                info.update(tmp)
                                checkpoint('full-frame-screen',mode)
                            if not q.get('same_shape') or q.get('nonfinite'):raise Unavailable('Invalid warmup shape or nonfinite output')
                            info['warmup_quality_advisory']=True
                        del warm_px,warm_out
                        v.sync(device)
                        info['pipeline_warmup_wall_s']=time.perf_counter()-tick
                        from torch._dynamo.utils import counters as dynamo_counters
                        graph_before=dynamo_counters['stats']['unique_graphs']
                        before=counters()
                        a=compiled_counts()
                        physical_before=s.replica.controller.physical_gemms
                        pack_before=s.replica.controller.activation_packs['NVFP4']
                        scale_before=scale_plan.telemetry() if scale_plan else None
                        math_before=dict(math_counts) if math_counts is not None else None
                        def measured():
                            y,r=sequence(x,runner,prefetch=True,pin=True)
                            after=counters()
                            b=compiled_counts()
                            actual={k:after[k]-before[k] for k in before}
                            expected=expected_counts(plan,len(x),nt)
                            n=expected['transformer']
                            if actual!=expected:raise RuntimeError('Incomplete fresh neural batch delivery: '+str(actual)+' expected '+str(expected))
                            physical=s.replica.controller.physical_gemms-physical_before
                            packs=s.replica.controller.activation_packs['NVFP4']-pack_before
                            if physical!=n*(200 if fused else 300) or packs!=n*200:raise RuntimeError('Physical GEMM/activation pack accounting mismatch')
                            if scale_plan is not None:
                                sc=scale_plan.telemetry()
                                reductions=sc['dynamic_reductions']-scale_before['dynamic_reductions']
                                static=sc['static_scale_calls']-scale_before['static_scale_calls']
                                if reductions+static!=packs or (scale_mode=='static' and reductions!=0):raise RuntimeError('Activation scale execution accounting mismatch')
                                r['scale_execution']={'mode':scale_mode,'dynamic_reductions':reductions,'static_scale_calls':static,'calibration':scale_before}
                            if math_counts is not None:
                                delta={k:math_counts[k]-math_before[k] for k in math_counts}
                                if delta!={'blocks':n*50,'attention':n*50}:raise RuntimeError('Compiled math execution accounting mismatch')
                                r['compiled_math_calls']=delta
                            import statistics
                            stages={k:statistics.mean(f['stage_event_ms'].get(k,0) for f in r['per_frame_stages'][1:]) for k in ('encode','transformer','decode_blend')}
                            r.update(physical_native_gemms=physical,logical_projection_calls=len(x)*nt*300,host_projection_calls=actual['native_gemms'],physical_activation_packs=packs,
                                     fused_qkv=fused,critical_path_budget=budget(nt,s.tile,stages),
                                     transformer_backend='private native comfy-kitchen NVFP4 GEMMs; '+('compiled pure surrounding math' if math_counts is not None else 'eager surrounding operations'),
                                     stage_schedule='encode-lookahead-2' if lookahead else 'stage-major-batch-'+str(batch) if batch>1 else 'serial')
                            if set(a)!=set(b) or set(b)!={'encode','decode'}:raise RuntimeError('VAE phase accounting mismatch')
                            for k in b:
                                want=0 if graph else expected[k]
                                if b[k][0]-a[k][0]!=want or b[k][3 if k in rtx_phases else 2]-a[k][3 if k in rtx_phases else 2]!=want:raise RuntimeError('VAE backend execution count mismatch: '+k)
                            stable=all(a[k][1]==b[k][1] for k in b)
                            if scale_mode=='compiled' or math_counts is not None:
                                r['surrounding_new_dynamo_graphs_during_measurement']=dynamo_counters['stats']['unique_graphs']-graph_before
                                stable=stable and r['surrounding_new_dynamo_graphs_during_measurement']==0
                            if not stable:raise RuntimeError('Compiled graphs changed during measured sequence')
                            r.update(rtx_phases=list(rtx_phases),rtx_precision=rtx_config,decoder_export_architecture=decoder_arch,actual_calls=actual,expected_host_calls=({k:0 for k in expected} if graph else expected),tiles_per_frame=nt,logical_neural_tiles=len(x)*nt,transformer_batch_calls=n,tile_hw=list(s.tile),compiled_graph_count_stable=stable,compiler_state=s.compiler_state(),mode=mode,stage_batches=list(plan[:3]),wave_size=plan[3],architecture=summarize(rows),polyphase=list(poly_names),batch_quantization='shared per activation tensor; may differ from singleton quantization' if plan[1]>1 else 'singleton')
                            return y,r
                        result=trial(mode,measured,reference,baseline)
                        if result[1]['status']=='complete' and mode=='critical-qkv-compiled':
                            checkpoint('before-isolated-timing-diagnostic',mode)
                            try:
                                with torch.cuda.stream(runner.main):
                                    px=prepared[:1,:th,:tw].to(device).contiguous().clamp(0,1)
                                    z=runner.encode(px)
                                    info['native_op_profile']=profile_native_ops(s.replica,z,runner.ti)
                                    info['block_profile']=profile_blocks(s.replica,z,runner.ti)
                            except Exception as e:
                                if v.cancellation(e):raise
                                info['native_op_profile']={'error':f'{type(e).__name__}: {str(e)[:400]}'}
                            checkpoint('after-isolated-timing-diagnostic',mode)
                        return result
                    finally:
                        if isinstance(runner,ParallelPipeline):runner.close()
            def control(s,info):
                nonlocal reference,baseline
                reference,baseline=execute(s,info,'resident-prefetch-reference')
                if reference is None:raise Unavailable('Matched resident baseline failed')
            if not production_auto:
                track('resident-prefetch-reference',control)
                if reference is None:raise Unavailable('No matched baseline; no substitute')
            checkpoint('before-isolated-rtx-probe')
            v.log('Checking selected TensorRT-RTX runtime (no installation)')
            report['capabilities']['tensorrt_rtx']=rtx_capability(folder_paths.models_dir,device,interrupt=v.interrupt,site_override=getattr(self,"production_rtx_site",None))
            checkpoint('after-isolated-rtx-probe')
            rtx_cap=report['capabilities']['tensorrt_rtx']
            for mode in (OPTIMIZED,):
                if not rtx_cap.get('present'):
                    report['trials'].append({'trial':mode,'status':'skipped','reason':rtx_cap.get('error','Runtime probe failed')})
                    checkpoint('optional-rtx-skipped',mode)
                    continue
                if mode not in (WINNER,OPTIMIZED) and baseline['trial']!=OPTIMIZED:
                    report['trials'].append({'trial':mode,'status':'skipped','reason':'Required matched stacked control did not complete'})
                    checkpoint('stacked-control-missing',mode)
                    continue
                if mode=='critical-eight-tiles' and 'decode-eight' not in screen_inputs:
                    report['trials'].append({'trial':mode,'status':'skipped','reason':'Real heldout eight-tile calibration unavailable'})
                    checkpoint('eight-tile-calibration-missing',mode)
                    continue
                def candidate(s,info,mode=mode):
                    nonlocal reference,baseline
                    y,r=execute(s,info,mode)
                    if production_auto:return
                    if r['status']!='complete':raise Unavailable('Execution trial failed')
                    if mode in (WINNER,OPTIMIZED):
                        report['optimized_control_visual_acceptance']='User accepted v0.4.6 non-atlas samples and v0.4.8 decoder spatial; this parent control remains FP16 VAE.' if mode==OPTIMIZED else 'User accepted v0.4.2 rendered samples; intermediate reference only.'
                        reference,baseline=y,r
                    else:del y
                with runtime_scope(rtx_cap['site']):
                    track(mode,candidate,defer_replica=True)
            # Build FP8 convolution variants on the accepted geometry, independently of each other.
            if ((production_auto and report['sessions'].get(OPTIMIZED,{}).get('status')=='complete') or (baseline is not None and baseline['trial']==OPTIMIZED)) and child_config.get('wrapper_verified') and len(engine_files)==2:
                def prepare_fp8(s,info,phase,policy,representation,pair=False,tuned=False):
                    th,tw=s.tile
                    originals={"decoder."+n:s.eager.core.get_submodule("decoder."+n) for n in poly_names}
                    mods=build(s.eager.core,rows,bases,poly_names)
                    with module_scope(s.eager.core,mods):
                        for phase in (phase,):
                            name='native-fp8-vae-'+phase+'-'+policy+('-b2' if pair else '-tuned' if tuned else '')
                            checkpoint('fp8-vae-'+phase,name)
                            if phase=='encode':
                                w=s.normal.vae
                                samples=[w.process_input(w.vae_encode_crop_pixels(px).movedim(-1,1)).to(device=device,dtype=w.vae_dtype) for px in phase_data(s,prepared,'encode',True)]
                            else:
                                samples=[z.to(device=device,dtype=s.normal.vae.vae_dtype) for z in screen_inputs['decode']]
                            if pair:
                                from .frontier054 import paired_samples
                                samples=paired_samples(samples)
                            # Per-channel only: the actual v0.4.8 resampling probes rejected scalar weight scaling.
                            representations=(representation,)  # scalar FP8 path proven corrupt; never retry it
                            for rep in representations:
                                adapter=RTXPhase(s.eager.core,phase,device,rtx_cap['site'],user/'kandinsky_rtx_cache',checkpoint=lambda stage:checkpoint(stage,name),precision=phase_policy(OPTIMIZED)[phase],architecture='original' if phase=='decode' else 'polyphase',originals=originals if phase=='decode' else None,fp8=(policy,rep) if phase=='decode' or not pair else False)
                                if pair or tuned:adapter.experimental_build_timeout=65
                                if tuned:adapter.experimental_tuning='level5'
                                s.normal.adapters[phase]=adapter
                                info.setdefault('rtx_phases',[]).extend(adapter.accel_rows)
                                try:
                                    with s.normal.context():adapter.build(samples[0],samples)
                                except Exception as e:
                                    if v.cancellation(e) or isinstance(e,(RestoreFailure,CheckpointError)):raise
                                    adapter.accel_rows[0]['variant_error']=f'{type(e).__name__}: {str(e)[:1000]}'
                                    if rep==representations[-1]:raise
                                    adapter.close_acceleration()
                                    s.normal.adapters.pop(phase,None)
                                    torch.cuda.empty_cache()
                                    continue
                                engine_files[('encode' if phase=='encode' else engine_key(phase,policy))+'-b2' if pair else engine_key(phase,policy)+'-tuned' if tuned else engine_key(phase,policy)]=str(adapter.cached_engine)
                                if False:  # Previous profiles already available; do not repeat in focused run.
                                    try:
                                        import tempfile
                                        if torch.cuda.mem_get_info(device)[0]<3*1024**3:raise OSError('Less than 3 GiB free for isolated profiling')
                                        with tempfile.TemporaryDirectory(prefix='k49-profile-',dir=cache) as td:
                                            sample_path=Path(td)/'sample.pt'
                                            torch.save(samples[0].detach().to(dtype=adapter.io_dtype).cpu(),sample_path)
                                            adapter.accel_rows[0]['layer_profile']=rtx_child(rtx_cap['site'],device,'profile',adapter.cached_engine,sample_path,allocator='native',timeout=120,interrupt=v.interrupt)
                                    except Exception as e:
                                        if v.cancellation(e):raise
                                        adapter.accel_rows[0]['layer_profile']={'status':'failed','error':str(e)[:400]}
                                torch.cuda.empty_cache()
                                break
                with runtime_scope(rtx_cap['site']):
                    for phase,coverage,representation in (() if production_auto else FOCUSED_EXPERIMENTS):
                        track('native-fp8-vae-'+phase+'-'+coverage,lambda s,info,phase=phase,coverage=coverage,representation=representation:prepare_fp8(s,info,phase,coverage,representation),defer_replica=True)
                checkpoint('before-native-video-child')
                try:
                    import tempfile,shutil
                    import comfy.model_management as mm
                    from .standalone import unload_managed
                    mod=inspect.getmodule(type(upstream))
                    checkpoint_path=mod._resolve(model.name)
                    source=inspect.getfile(K)
                    att=getattr(model.patcher.model,'visual_transformer_blocks',None)
                    sage_heads=int(att[0].self_attention.heads) if att is not None else 20
                    unload_managed(mm,model,vae,device,v.sync,require_clear=True)
                    child_config.update(engine_files,big_tile=list(TILE8),frames=x,baked=list(model.baked),creativity=creativity)
                    from .frontier051 import rank_screens
                    child_controls={}
                    report['native_video_workers']={}
                    report['fp4_chain_builds']={}
                    report['adaptive_screening']={'frame_count':6,'results':[],'note':'Short screens select performance candidates, not visual acceptance. Full 32-frame comparisons are separately labelled.'}
                    with tempfile.TemporaryDirectory(prefix='kandinsky-native-video-',dir=cache) as td:
                        td=Path(td)
                        config_path=td/'config.pt'
                        output_path=td/'output.pt'
                        if shutil.disk_usage(td).free<8*1024**3:raise Unavailable('At least 8 GiB free required for native cache and lossless outputs')
                        sample_path=td/'real_block_samples.pt'
                        if len(graph_samples)==4 and graph_ti:
                            torch.save({'latents':torch.cat(graph_samples),'ti':graph_ti[0],'baked':list(model.baked)},sample_path)
                        control_mode='native-graph-fp8-decode-spatial'
                        if production_auto:
                            from . import universal_decoder as ud
                            from .production import identity as production_identity
                            precision=getattr(self,'decoder_precision',ud.FP8)
                            control_mode=ud.native_mode(precision)
                            child_config.update(decoder_precision=precision,decoder_profile=ud.PROFILE_SHA256)
                            frozen_ident=production_identity(model,vae,vae_checkpoint,upstream,folder_paths)
                        chain_mode=control_mode+'-trt-fp4'
                        manifests={}
                        specs={}
                        screens=[]
                        screen_ref=None
                        screen_base=None
                        def run_child(label,options,manifest=None,ref=None,base=None):
                            nonlocal reference,baseline
                            frames=int(options.get('screen_frames',len(x) if auto_frames is not None else 32))
                            mode=chain_mode if manifest and not options.get("hybrid_group") else control_mode
                            def measure():
                                output_path.unlink(missing_ok=True)
                                if shutil.disk_usage(td).free<4*1024**3:raise Unavailable('Insufficient temporary disk for lossless output')
                                # Optional phase builders run after the matched control.
                                # Recovery sentinel may have loaded managed weights.
                                unload_managed(mm,model,vae,device,v.sync,require_clear=True)
                                cfg=dict(child_config,frontier_options=options)
                                cfg.update(engine_files)
                                if auto_frames is not None:cfg['production_setup_screen']=True
                                if manifest:cfg['fp4_chain']=manifest
                                torch.save(cfg,config_path)
                                checkpoint('before-native-video-worker',label)
                                res=rtx_child(rtx_cap['site'],device,'native-video',source,checkpoint_path,config_path,cache,output_path,mode,allocator='native',timeout=min(240. if frames==32 else 180. if options.get('segmented_sage') else 175. if options.get('vae_geometry') else 110.,remaining_seconds()),interrupt=v.interrupt)
                                report['native_video_workers'][label]={k:a for k,a in res.items() if k!='result'}
                                if not res['ok'] or not output_path.is_file():
                                    log=str(res.get('log_tail',''))
                                    if 'No clip-wide smooth tiles qualify' in log:raise Unavailable('No clip-wide smooth tiles qualify; no neural work can be eliminated')
                                    raise RuntimeError('Native video child failed: '+log[-1400:])
                                detail=res['result']
                                detail['child_total_wall_s']=res['wall_s']
                                detail['timing_scope']='Warm '+str(frames)+'-frame worker; excludes startup, capture and output archive IO'
                                detail['worker_isolation']=True
                                detail['total_child_including_output_transfer_fps']=frames/max(res['wall_s'],1e-9)
                                detail['screen_only']=frames!=32
                                tick=time.perf_counter()
                                y=torch.load(output_path,map_location='cpu',weights_only=True)
                                detail['parent_output_load_wall_s']=time.perf_counter()-tick
                                detail['total_child_and_parent_load_fps']=frames/max(res['wall_s']+detail['parent_output_load_wall_s'],1e-9)
                                if not isinstance(y,list) or len(y)!=frames or any(tuple(a.shape)!=(1,2160,3840,3) or not bool(torch.isfinite(a).all()) for a in y):raise RuntimeError('Invalid child output sequence')
                                return y,detail
                            y,r=trial(label,measure,ref,base)
                            output_path.unlink(missing_ok=True)
                            checkpoint('after-native-video-worker',label)
                            return y,r
                        def screen(label,options,manifest=None):
                            if remaining_seconds()<380:
                                report['adaptive_screening']['results'].append(dict(label=label,status='skipped',reason='Finalist time reserve'))
                                return None
                            opts=dict(options,screen_frames=6)
                            specs[label]=(dict(options),manifest)
                            y,r=run_child(label+'-screen',opts,manifest,screen_ref,screen_base)
                            worker=report['native_video_workers'].get(label+'-screen',{})
                            if r['status']!='complete' and worker.get('timed_out') and remaining_seconds()>600:
                                # New shape compiler cache may now be populated. Retry
                                # the identical route once without changing its quality.
                                y,r=run_child(label+'-retry-screen',opts,manifest,screen_ref,screen_base)
                            if r['status']=='complete':
                                r['candidate_label']=label
                                screens.append(r)
                            report['adaptive_screening']['results'].append(dict(label=label,status=r['status'],fps=r.get('warm_fps_including_preparation'),options=opts))
                            del y
                            return r
                        # Reuse the accepted Sage2 path as the actual matched baseline.
                        from .sage_setup import prepare as prepare_sage
                        v.log('SageAttention2: revalidate accepted graph backend only; private pinned wheel fallback')
                        def sage_child(action,*args,timeout):
                            return rtx_child(rtx_cap['site'],device,action,*args,allocator='native',timeout=timeout,interrupt=v.interrupt)
                        th,tw=child_config['tile']
                        sage_setup={'ready':{},'policy':'production uses accepted Sage3 only'} if auto_frames is not None else prepare_sage(sage_child,user/'kandinsky_sage_wheels',device,(th//16)*(tw//16),sage_heads,min(100.,max(0.,remaining_seconds()-650.)),v.interrupt,families=('sage2',))
                        report['sage_setup']=sage_setup
                        checkpoint('sage-preflight-complete')
                        accepted=next((n for n in ('sage-auto','sage-fp8') if n in sage_setup['ready']),None)
                        control_opts={'sage':accepted,'sage_site':sage_setup['ready'][accepted]} if accepted else {}
                        report['accepted_sage_control']=dict(mode=accepted,options=control_opts,warning=None if accepted else 'Accepted Sage2 graph could not be revalidated; fallback baseline is pre-Sage')
                        from .frontier055 import GEOMETRIES,geometry_record
                        from .sage_frontier import probe_result,choose_video_candidates,restore_rank_rows
                        report['vae_frontier']={'builds':{},'policy':'Restore approved v0.5.5 strong assignments; qualify selected Winograd layer replacement against FP8 control.'}
                        frontier=report['vae_frontier']
                        builds=frontier['builds']
                        accepted_vae=json.loads((Path(__file__).parent/'runtime_data/strong_vae_assignments.json').read_text())
                        def optional_engine(key,phase,*,strength=None,pointwise=None,resample_rank=None,geom=None,probe=False,minimum=450,winograd=None):
                            if remaining_seconds()<minimum:
                                builds[key]={'status':'budget-not-run','reason':'Reserve full-video validation and repeat control'}
                                checkpoint('vae-build-budget',key)
                                return False
                            selected=dict(rows)
                            chosen=[]
                            if strength and not (production_auto and phase=='decode'):
                                try:selected[phase],chosen=restore_rank_rows(rows[phase],cal[phase],accepted_vae[phase])
                                except (KeyError,ValueError) as e:
                                    builds[key]={'status':'unavailable','error':str(e)}
                                    checkpoint('vae-compression-unavailable',key)
                                    return False
                            hw=GEOMETRIES[geom][0] if geom else tuple(child_config['tile'])
                            info_key='v055-build-'+key
                            def one(s,info):
                                if production_auto and phase=='decode':
                                    samples=[z.to(device=device,dtype=s.normal.vae.vae_dtype) for z in screen_inputs['decode']]
                                    engine_files[key],info['rtx_phases']=ud.build_decoder(s,samples,device,rtx_cap['site'],user,frozen_ident,precision,lambda stage:checkpoint(stage,key))
                                    return
                                info['geometry']=list(hw)
                                info['compression_policy']=strength
                                info['pointwise_layout']=pointwise
                                info['resample_rank']=resample_rank
                                info['assignments']=summarize(selected)
                                info['changed_layers']=[r['name'] for r in chosen]
                                if phase=='encode':
                                    w=s.normal.vae
                                    samples=[w.process_input(w.vae_encode_crop_pixels(px).movedim(-1,1)).to(device=device,dtype=w.vae_dtype) for px in phase_data(s,prepared,'encode',True)]
                                else:
                                    samples=[z.to(device=device,dtype=s.normal.vae.vae_dtype) for z in screen_inputs['decode-'+geom if geom else 'decode']]
                                if len(samples)<2:raise Unavailable('Two independent real VAE samples required')
                                expected=(1,3,*hw) if phase=='encode' else (1,16,hw[0]//8,hw[1]//8)
                                if any(tuple(z.shape)!=expected for z in samples):raise ValueError('Optional calibration shape mismatch: '+str([tuple(z.shape) for z in samples]))
                                originals={'decoder.'+n:s.eager.core.get_submodule('decoder.'+n) for n in poly_names}
                                mods=build(s.eager.core,selected,bases,poly_names)
                                adapter=RTXPhase(s.eager.core,phase,device,rtx_cap['site'],user/'kandinsky_rtx_cache'/'frontier055',checkpoint=lambda stage:checkpoint(stage,key),precision=phase_policy(OPTIMIZED)[phase],architecture='original' if phase=='decode' else 'polyphase',originals=originals if phase=='decode' else None,fp8=('spatial','packed-channel') if phase=='decode' else False)
                                adapter.isolated_validation=True
                                adapter.experimental_build_timeout=min(85.,max(15.,remaining_seconds()-360.))
                                adapter.experimental_pointwise=pointwise
                                adapter.experimental_layout_probe=probe
                                adapter.experimental_resample_rank=resample_rank
                                adapter.experimental_winograd=winograd
                                if winograd:adapter.comparison_engine=engine_files[control_opts['vae_routes']['decode']]
                                if not geom and not winograd:adapter.comparison_engine=engine_files['encode' if phase=='encode' else 'fp8_decode_spatial']
                                info['rtx_phases']=adapter.accel_rows
                                # Bound child work for one engine; leave a screen and
                                # finalist reserve even on a slow builder/validation.
                                outer_deadline=BENCHMARK_DEADLINE.get()
                                allowance=min(150.,max(15.,remaining_seconds()-385.))
                                token=BENCHMARK_DEADLINE.set(min(outer_deadline,time.monotonic()+allowance))
                                try:
                                    with module_scope(s.eager.core,mods),s.normal.context():adapter.build(samples[0],samples)
                                    if not adapter.cached_engine.is_file():raise RuntimeError('Validated engine not published')
                                    engine_files[key]=str(adapter.cached_engine)
                                finally:
                                    BENCHMARK_DEADLINE.reset(token)
                                    adapter.close_acceleration()
                            with runtime_scope(rtx_cap['site']):track(info_key,one,defer_replica=True,tile_override=hw)
                            session=report['sessions'][info_key]
                            builds[key]={'status':session['status'],'phase':phase,'geometry':list(hw),'session':info_key,'error':session.get('error'),'engine_ready':key in engine_files}
                            checkpoint('vae-build-finished',key)
                            return key in engine_files and session['status']=='complete'
                        # Restore accepted routes before matched control. A failed optional
                        # engine never removes the known-good original engine.
                        routes={}
                        for phase in ('encode','decode'):
                            setup_stage(5 if phase=='encode' else 6)
                            label='frontier-'+phase+'-pca-strong'
                            if optional_engine(label,phase,strength='strong',minimum=450):routes[phase]=label
                        frontier['phase_winners']=routes
                        if len(routes)!=2:frontier['warning']='Could not restore both accepted v0.5.5 VAE routes; all compared trials use the same available routes.'
                        control_opts=dict(control_opts,vae_routes=routes)
                        sample_file=td/'actual-qkv.pt'
                        gemm_file=td/'actual-gemms.pt'
                        sage2_opts=dict(control_opts)
                        report['accepted_sage3']={'policy':'Use visually accepted v0.5.7a segmented Sage3; fallback explicitly labeled'}
                        try:
                            if auto_frames is not None and not getattr(self,'allow_private_downloads',False):
                                from .hardware import wheel_site
                                cached=wheel_site(user)
                                ins={'ok':True,'site':str(cached),'cached':True} if cached else {'ok':False,'error':'Private wheel not cached; downloads not authorized'}
                            else:ins=sage_child('sage-install','sage3',user/'kandinsky_sage_wheels',timeout=30)
                            report['accepted_sage3']['provision']=ins
                            if ins.get('ok'):control_opts=dict(control_opts,sage='sage3-fused-strided-v',sage_site=ins['site'],segmented_sage=True)
                            else:report['accepted_sage3']['warning']='Private Sage3 unavailable; using Sage2 fallback'
                        except Exception as e:
                            if v.cancellation(e):raise
                            report['accepted_sage3']['error']=str(e)[:600]
                        if auto_frames is not None:
                            from .production import validate_options
                            validate_options(control_opts)
                        if production_auto:
                            from .production import save_pending
                            save_pending(user,model,vae,vae_checkpoint,upstream,folder_paths,rtx_cap['site'],cache,child_config|engine_files,control_opts)
                        setup_stage(7)
                        y,r=run_child(control_mode,dict(control_opts) if auto_frames is not None else dict(control_opts,sage_sample_path=str(sample_file),gemm_sample_path=str(gemm_file)),ref=reference,base=baseline)
                        if auto_frames is not None and r['status']!='complete':raise Unavailable('Automatic native validation failed')
                        if r['status']!='complete' and control_opts.get('segmented_sage'):
                            report['accepted_sage3']['warning']='Segmented Sage3 failed; explicitly fall back to Sage2 control'
                            control_opts=sage2_opts
                            sample_file.unlink(missing_ok=True)
                            gemm_file.unlink(missing_ok=True)
                            y,r=run_child(control_mode+'-sage2-fallback',dict(control_opts,sage_sample_path=str(sample_file),gemm_sample_path=str(gemm_file)),ref=reference,base=baseline)
                        if r['status']!='complete' and routes:
                            frontier['warning']='Compounded native control failed; retry original VAE with accepted Sage2'
                            control_opts=dict(control_opts,vae_routes={})
                            sample_file.unlink(missing_ok=True)
                            gemm_file.unlink(missing_ok=True)
                            y,r=run_child(control_mode+'-vae-fallback',dict(control_opts,sage_sample_path=str(sample_file),gemm_sample_path=str(gemm_file)),ref=reference,base=baseline)
                        if r['status']!='complete' and accepted:
                            report['accepted_sage_control']['warning']='Full Sage2 graph control failed; fallback baseline is pre-Sage'
                            control_opts={'vae_routes':control_opts.get('vae_routes',{})}
                            sample_file.unlink(missing_ok=True)
                            gemm_file.unlink(missing_ok=True)
                            y,r=run_child(control_mode+'-fallback',dict(control_opts,sage_sample_path=str(sample_file),gemm_sample_path=str(gemm_file)),ref=reference,base=baseline)
                        if r['status']!='complete':raise Unavailable('Accepted full graph control unavailable')
                        report['accepted_sage_control']['actual_options']=control_opts
                        report['accepted_sage3']['active']=bool(control_opts.get('segmented_sage'))
                        frontier['actual_routes']=control_opts.get('vae_routes',{})
                        reference,baseline=y,r
                        child_controls[control_mode]=r['warm_fps_including_preparation']
                        if getattr(self,'production_setup',False):
                            from .production import publish_profile
                            # Publish only after managed-model recovery integrity and native validation succeed.
                            production_candidate=(child_config|engine_files,dict(control_opts),r)
                        else:
                            # If the full control was valid, the same backend can collect
                            # actual QKV during calibration outside the timed screen.
                            screen_opts=dict(control_opts,screen_frames=6)
                            if not sample_file.is_file():screen_opts['sage_sample_path']=str(sample_file)
                            if not gemm_file.is_file():screen_opts['gemm_sample_path']=str(gemm_file)
                            screen_ref,screen_base=run_child(control_mode+'-screen',screen_opts,ref=reference[:6],base=baseline)
                            if screen_base['status']!='complete':
                                report['screen_control_fallback']='Use first 6 frames of completed full control; compare warm FPS cautiously.'
                                screen_ref=reference[:6]
                                screen_base=baseline
                            fps0=screen_base['warm_fps_including_preparation']
                            def optional_probe(action,path,mode,limit,reserve=200):
                                if not path.is_file() or remaining_seconds()<reserve+10:return {'ok':False,'status':'not-run','reason':'Missing actual samples or budget reserve'}
                                checkpoint('before-'+action,mode)
                                try:res=rtx_child(rtx_cap['site'],device,action,path,mode,allocator='native',timeout=min(limit,remaining_seconds()-reserve),interrupt=v.interrupt)
                                except Exception as e:
                                    if v.cancellation(e):raise
                                    res={'ok':False,'error':str(e)[:700]}
                                return res
                            sparse=report['sparse_frontier']={'policy':'Full-sized native SM120a pairwise 4:8 FP4, nonuniform metadata and scale calibration; actual FFN dimensions, raw and packing-inclusive timing; no sparse TensorRT tactic requests.'}
                            sparse['native_full']=optional_probe('sparse059',gemm_file,'full',210,reserve=180)
                            checkpoint('sparse-full-complete')
                            report['spatial_kernel_frontier']={'status':'parked','reason':'v0.5.9 Winograd lost to actual FP8 control; no retry'}
                            sparse['decision']=sparse['native_full'].get('decision',{'complete':False,'decision':'inconclusive-stop','note':'Probe failed, timed out or was not run. Preserve diagnostics; no automatic retry.'})
                            report['adaptive_screening']['finalists']=[]
                            report['adaptive_screening']['note']='Sparse is a bounded actual-shape projection experiment, not a video candidate. No sparse output or quality claim. Accepted baseline repeated only.'
                            checkpoint('sparse-decision')
                            if remaining_seconds()>150:
                                y,r=run_child(control_mode+'-repeat',control_opts,ref=reference,base=baseline)
                                del y
                            del screen_ref
                except Exception as e:
                    if v.cancellation(e) or isinstance(e,RestoreFailure):raise
                    report['native_video_error']=f'{type(e).__name__}: {str(e)[:800]}'
                sentinel('recovery-native-video',initial)
                if getattr(self,'production_setup',False) and not report.get('native_video_error'):
                    from .production import publish_profile
                    cfg,opts,validated=production_candidate
                    report['production_profile']=publish_profile(user,model,vae,vae_checkpoint,upstream,folder_paths,rtx_cap['site'],cache,cfg,opts,validated)
                    v.log('Production profile published: '+report['production_profile'])
                    checkpoint('production-profile-published')
            else:
                report['native_video_error']='Accepted control, validated engine files or VAE boundary check unavailable; native worker not attempted.'
            del bases
            qualified_mode=control_mode if production_auto and 'control_mode' in locals() else 'native-graph-fp8-decode-spatial'
            report['status'] = 'partial' if report.get('native_video_error') or not any(t['trial']==qualified_mode and t['status']=='complete' for t in report['trials']) or any(t['status'] == 'failed' or t.get('diagnostic_media_errors') for t in report['trials']) or any(s['status'] != 'complete' for s in report['sessions'].values()) else 'complete'
        except Exception as e:
            report.update(status='interrupted' if v.cancellation(e) else 'partial', stop_reason=f'{type(e).__name__}: {str(e).replace(str(clip), "<clip>")[:1000]}')
            if v.cancellation(e) or isinstance(e,RestoreFailure):
                raise
        finally:
            BENCHMARK_DEADLINE.reset(deadline_token)
            report['total_wall_before_archive_s'] = time.perf_counter() - started
            checkpoint('before-final-archive')
            report_path = v.save_report(upstream, report)
            journal.remove_after_final()
        if getattr(self,'production_setup',False) and not report.get('production_profile'):
            reason=report.get('stop_reason') or report.get('native_video_error') or 'No qualified native candidate'
            raise RuntimeError('Production setup did not publish a profile: '+str(reason)+'; inspect report: '+str(report_path))
        return {'ui': {'text': [str(report_path)]}, 'result': ()}


class ImageSRProductionSetup(ImageSRParallelBenchmark):
    DESCRIPTION='One-time local preparation of accepted 4K production backend. Uses a moving 32-frame 720p clip and existing caches. No sparse experiments.'
    CATEGORY='image/upscaling/Kandinsky ImageSR Video'
    production_setup=True
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap,vae_checkpoint):
        from .production import close_active
        if getattr(self,"auto_frames",None) is None:close_active()
        if creativity!=4 or overlap!=.25:raise ValueError('Production setup requires creativity 4 and overlap .25')
        return super().evaluate(model,vae,clips,input_limit,creativity,overlap,vae_checkpoint)
