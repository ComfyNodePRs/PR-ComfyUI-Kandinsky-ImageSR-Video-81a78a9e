"""Combined fixed-shape execution feasibility and matched reconstruction screen."""
import inspect
import time
import uuid
from pathlib import Path
import torch
from . import video as v, precision_images as p
from .execution import ExecutionCorrection,ExecutionVAE,Unavailable,RestoreFailure,capabilities
from .quantized import load_policy,validate_layout,QuantizedCorrection
from .engine import PhaseVAE
from .spatial import grouped,grouped_tile_plan
from .pareto import Correction,quality,memory_snapshot
from .combined import acceptable_vae


def render(upstream,model,vae,x,creativity,overlap,mode,policy,rect,graph=False,packed=False,vae_backend='existing',group_size=2):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    if packed:
        dynamic=getattr(model.patcher,'is_dynamic',None)
        if not callable(dynamic) or dynamic():raise Unavailable('Packed-only parameter relocation refused for dynamic or unknown Comfy model patcher; no manager mutation')
    fn=Correction(1.,'cuDNN') if mode=='BF16' else ExecutionCorrection(mode,policy,v.interrupt,v.sync,share_qkv=True,graph=graph,packed_only=packed)
    proxy=PhaseVAE(vae,device,mm,v.sync) if vae_backend=='existing' else ExecutionVAE(vae,device,mm,v.sync,backend=vae_backend)
    v.sync(device)
    before=memory_snapshot(device)
    t=time.perf_counter()
    try:
        out,row=grouped(upstream,model,proxy,x,2,creativity,overlap,v.sync,v.interrupt,v.log,group_size=group_size,rectangular=rect,transformer_fn=fn)
        out=out.detach().cpu().float()
        v.sync(device)
    except Exception as e:
        e.execution_telemetry={'quantization':fn.telemetry(),'engine':proxy.telemetry()}
        raise
    finally:
        if isinstance(proxy,ExecutionVAE):proxy.close_acceleration()
    elapsed=time.perf_counter()-t
    info=fn.telemetry()
    vi=proxy.telemetry()
    expected=len(x)*row['tiles_per_frame']
    if tuple(out.shape)!=(len(x),x.shape[1]*2,x.shape[2]*2,3) or not torch.isfinite(out).all():raise RuntimeError('Invalid reconstruction')
    if mode!='BF16':
        actual=info['delivered_graph_tiles'] if graph else info['transformer_tiles']
        if actual!=expected:raise RuntimeError('Incomplete quantized tile execution')
        if not sum(info['activation_cache_hits'].values()):raise RuntimeError('QKV sharing not observed')
        for fmt,n in info['assigned_layers'].items():
            if fmt!='BF16' and info['quantized_calls'].get(fmt,0)!=n*info['transformer_tiles']:raise RuntimeError('Incomplete format execution in eager/capture calls')
    if vae_backend!='existing':
        for phase in ('encode','decode'):
            if sum(r['delivered_calls'] for r in vi['accelerated_phases'] if r['phase']==phase)!=expected:raise RuntimeError('Incomplete accelerated VAE execution')
    setup=sum(r['setup_wall_s'] for r in info.get('graphs',[]))+sum(r['setup_wall_s'] for r in vi.get('accelerated_phases',[]))
    pack=info.get('weight_pack_wall_s',0.)
    row.update(precision=mode,vae_optimization=vae_backend,quantization=info,engine=vi,measured_wall_including_pack_s=elapsed,weight_pack_wall_s=pack,setup_wall_s=setup,estimated_wall_excluding_setup_s=max(elapsed-setup,0),memory_before=before,memory_after=memory_snapshot(device))
    return out,row


def steady(row):return row.get('estimated_wall_excluding_setup_s',float('inf'))

def choose_vae(rows,reference):
    # Must pass objective quality AND improve estimated warm wall vs matched control.
    eligible=[r for r in rows if acceptable_vae(r) and steady(r)<.95*steady(reference)]
    return min(eligible,key=steady)['vae_optimization'] if eligible else None

class ImageSRExecutionBenchmark(p.ImageSRPrecisionImages):
    DESCRIPTION='Execution engine benchmark: strict TensorRT VAE (if installed), scoped CUDA Graphs, packed-only GPU residency probe and stacked trials. No production changes.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('CUDA required')
        policy=load_policy()
        validate_layout(model.patcher.model,policy)
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install original LVNodes')
        upstream=cls()
        K=inspect.getmodule(type(upstream)).K
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-execution-{uuid.uuid4().hex[:10]}'
        cap=capabilities()
        report={'version':v.VERSION,'kind':'execution_engine_screen','capabilities':cap,'patcher_type':type(model.patcher).__name__,'patcher_dynamic':model.patcher.is_dynamic() if callable(getattr(model.patcher,'is_dynamic',None)) else None,'gpu_name':torch.cuda.get_device_name(device),'torch_version':torch.__version__,'vae_dtype':str(vae.vae_dtype),'input_limit':input_limit,'factor':2,'creativity':creativity,'overlap':overlap,'cases':[],'trials':[],'selection':None,'evaluation_instructions':'Compare standalone PNGs within each clip/frame folder. BF16 is reference. Missing candidates are skipped/failed; see report.json. Send only matching report ZIP and ratings. Setup-inclusive wall and setup-excluded estimates are distinct.\n'}
        selected=None
        graph_ok=False
        packed_ok=False
        screened=False
        started=time.perf_counter()
        for cid,(label,path,first) in enumerate(cases,1):
            case={'case_id':cid,'label':label,'first_frame':first,'status':'failed'}
            report['cases'].append(case)
            try:
                x=p.decode_pair(loader,path,first,input_limit,case,set(policy['calibration_frame_sha256']))
                h,w=x.shape[1:3]
                rect=True
                try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
                except ValueError as e:
                    if 'No smaller aligned tile shape' not in str(e):raise
                    rect=False
                case['working_shape']=list(x.shape)
                case['rectangular']=rect
                def run(mode,graph=False,packed=False,vm='existing',data=x):return render(upstream,model,vae,data,creativity,overlap,mode,policy,rect,graph,packed,vm)
                if not screened:
                    warm,wr=run('BF16',data=x[:1])
                    del warm
                    report['trials'].append(dict(wr,case_id=cid,trial='warmup',status='complete'))
                base,br=run('BF16')
                br.update(case_id=cid,trial='reference',status='complete')
                report['trials'].append(br)
                p.export_images(root,cid,first,'BF16',base,None,br)
                def skip(name,reason):
                    row={'case_id':cid,'trial':name,'status':'skipped','reason':reason}
                    report['trials'].append(row)
                    return row
                nv_ref=None
                def trial(name,mode,graph=False,packed=False,vm='existing'):
                    nonlocal nv_ref
                    v.interrupt()
                    v.log(f'Execution clip {cid}: {name}')
                    try:
                        cand,row=run(mode,graph,packed,vm)
                        row.update(case_id=cid,trial=name,status='complete',quality=quality(base,cand,x),per_frame=[quality(base[i:i+1],cand[i:i+1],x[i:i+1]) for i in range(len(x))],speedup_including_setup=br['measured_wall_including_pack_s']/row['measured_wall_including_pack_s'])
                        if name=='optimized-NVFP4':nv_ref=cand
                        elif mode=='NVFP4' and vm=='existing' and nv_ref is not None:row['difference_vs_eager_NVFP4']=v.diff(nv_ref,cand)
                        p.export_images(root,cid,first,name,cand,base,row)
                        del cand
                    except RestoreFailure as e:
                        report['trials'].append({'case_id':cid,'trial':name,'status':'fatal','error':str(e)})
                        path=v.save_report(upstream,report)
                        v.log('Fatal restoration diagnostic: '+str(path))
                        raise
                    except Exception as e:
                        if v.cancellation(e):raise
                        row={'case_id':cid,'trial':name,'status':'skipped' if isinstance(e,Unavailable) else 'failed','vae_optimization':vm,'error':f'{type(e).__name__}: {str(e)[:1000]}','execution_telemetry':getattr(e,'execution_telemetry',None)}
                        v.log(f'{name}: {row["error"]}')
                        v.clear_cache()
                    report['trials'].append(row)
                    return row
                nr=trial('optimized-NVFP4','NVFP4')
                if not screened:
                    gr=trial('graph-NVFP4','NVFP4',graph=True) if cap['cuda_graph_api'] else skip('graph-NVFP4','CUDA Graph API unavailable')
                    graph_ok=gr['status']=='complete' and (gr.get('difference_vs_eager_NVFP4',{}).get('mae',1)<=.001)
                    pr=trial('packed-only-NVFP4','NVFP4',packed=True) if cap['swap_tensors_api'] else skip('packed-only-NVFP4','Parameter swap API unavailable')
                    packed_ok=pr['status']=='complete' and pr.get('difference_vs_eager_NVFP4',{}).get('exact',False)
                    options=[]
                    if cap['cuda_graph_api']:options.append(trial('VAE-graph','BF16',vm='graph'))
                    else:skip('VAE-graph','CUDA Graph API unavailable')
                    if cap['torch_tensorrt']['present']:options.append(trial('VAE-tensorrt','BF16',vm='tensorrt'))
                    else:skip('VAE-tensorrt','torch_tensorrt not installed; no implicit installation or fallback')
                    selected=choose_vae(options,br)
                    # Attempt stacks for a successful VAE even if no warm speed winner; report this distinctly.
                    if selected is None:
                        compatible=[r for r in options if acceptable_vae(r)]
                        stack_vae=min(compatible,key=steady)['vae_optimization'] if compatible else None
                    else:stack_vae=selected
                    report['selection']={'graph_compatible':graph_ok,'packed_only_compatible':packed_ok,'vae_warm_speed_winner':selected,'stack_vae_first_clip':stack_vae,'rule':'Per-frame exact or PSNR>=40 dB and MAE<=.005; >5% setup-excluded estimated wall improvement for winner; compatible slower VAE may be stacked first clip only.'}
                    if graph_ok and packed_ok:trial('graph-packed-NVFP4','NVFP4',True,True)
                    if stack_vae:
                        trial('stacked-NVFP4','NVFP4',graph_ok,packed_ok,stack_vae)
                        trial('stacked-aggressive','aggressive',graph_ok,packed_ok,stack_vae)
                    else:
                        skip('stacked-NVFP4','No VAE candidate passed quality gate')
                        skip('stacked-aggressive','No VAE candidate passed quality gate')
                    screened=True
                else:
                    if graph_ok:trial('graph-NVFP4','NVFP4',True)
                    if packed_ok:trial('packed-only-NVFP4','NVFP4',packed=True)
                    if graph_ok and packed_ok:trial('graph-packed-NVFP4','NVFP4',True,True)
                    # Expensive TensorRT builds are deliberately limited to clip 1.
                    if selected=='graph':
                        trial('VAE-graph','BF16',vm='graph')
                        trial('stacked-NVFP4','NVFP4',graph_ok,packed_ok,'graph')
                        trial('stacked-aggressive','aggressive',graph_ok,packed_ok,'graph')
                    elif selected=='tensorrt':
                        skip('stacked-NVFP4','TensorRT compilation feasibility screened on first clip only')
                        skip('stacked-aggressive','TensorRT compilation feasibility screened on first clip only')
                trailing,tr=run('BF16')
                tr.update(case_id=cid,trial='trailing_BF16',status='complete',difference=v.diff(base,trailing))
                report['trials'].append(tr)
                del trailing,base,x,nv_ref
                case['status']='partial' if any(r.get('case_id')==cid and r.get('status')=='failed' for r in report['trials']) else 'complete'
            except RestoreFailure:
                raise
            except Exception as e:
                if v.cancellation(e):raise
                case['error']=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:800]}'
                v.clear_cache()
        report['total_wall_before_archive_s']=time.perf_counter()-started
        path=v.save_report(upstream,report)
        return {'ui':{'text':[str(path)]},'result':()}
