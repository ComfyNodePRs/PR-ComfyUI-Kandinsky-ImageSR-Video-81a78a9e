"""Matched full-neural screen; no model writes, no production path changes."""
import inspect
import time
import uuid
from pathlib import Path
import torch
from . import video as v
from . import precision_images as p
from .quantized import load_policy,validate_layout
from .spatial import grouped_tile_plan
from .pareto import quality

VAE_MODES=('channels-last','channels-last-encode-b2','channels-last-b2','channels-last-fp16')

def acceptable_vae(row):
    # A provisional objective screen for the BF16-transformer VAE-only trial,
    # not a perceptual acceptance claim. Compare each frame individually.
    return row.get('status')=='complete' and all(
        m.get('same_shape') and (m.get('exact') or
        (m.get('psnr_db') is not None and m['psnr_db']>=40 and m.get('rgb_mae',1)<=.005))
        for m in row.get('per_frame',[])) and bool(row.get('per_frame'))

def choose_vae(rows):
    eligible=[r for r in rows if acceptable_vae(r)]
    return min(eligible,key=lambda r:r['measured_wall_including_pack_s'])['vae_optimization'] if eligible else None

class ImageSRCombinedBenchmark(p.ImageSRPrecisionImages):
    DESCRIPTION='Combined neural acceleration screen: QKV activation sharing, direct VAE layout/batching/autocast, and matched stacked trials. Standalone PNGs; no model writes.'
    @torch.inference_mode()
    def evaluate(self,model,vae,clips,input_limit,creativity,overlap):
        import nodes,folder_paths
        cases=p.parse_clips(clips)
        device=torch.device(model.patcher.load_device)
        if device.type!='cuda':raise ValueError('Combined benchmark requires CUDA')
        policy=load_policy()
        validate_layout(model.patcher.model,policy)
        cls=nodes.NODE_CLASS_MAPPINGS.get('LVKandinskySRUpscale')
        loader=nodes.NODE_CLASS_MAPPINGS.get('VHS_LoadVideoPath')
        if cls is None:raise RuntimeError('Install original LVNodes')
        upstream=cls()
        K=inspect.getmodule(type(upstream)).K
        root=Path(folder_paths.get_output_directory())/'kandinsky_imagesr_video_reports'/f'v{v.VERSION}-combined-{uuid.uuid4().hex[:10]}'
        report={'version':v.VERSION,'kind':'combined_neural_acceleration','input_limit':input_limit,'creativity':creativity,'overlap':overlap,'factor':2,'torch_version':torch.__version__,'gpu_name':torch.cuda.get_device_name(device),'vae_dtype':str(getattr(vae,'vae_dtype',None)),'calibration_run_id':policy['calibration_run_id'],'cases':[],'trials':[],'vae_selection':None,'evaluation_instructions':'Open individual PNGs from the same clip/frame directory in maximized windows and Alt-Tab. BF16.png is reference. First clip has the VAE-only screen; subsequent clips use the selected VAE mode. Compare optimized-NVFP4, optimized-aggressive, selected VAE-only and stacked variants. Legacy NVFP4 is timed, not exported (compare its numeric parity). Diagnostics are x16 absolute RGB error maps. Send only matching -report.zip and ratings.\n'}
        start=time.perf_counter()
        selected=None
        screened=False
        warm_done=False
        for case_id,(label,path,first) in enumerate(cases,1):
            case={'case_id':case_id,'label':label,'first_frame':first,'status':'failed'}
            report['cases'].append(case)
            try:
                v.interrupt()
                x=p.decode_pair(loader,path,first,input_limit,case,set(policy['calibration_frame_sha256']))
                h,w=x.shape[1:3]
                rect=True
                try:grouped_tile_plan(K,h,w,2,int(model.tile),overlap,True)
                except ValueError as e:
                    if 'No smaller aligned tile shape' not in str(e):raise
                    rect=False
                case.update(working_shape=list(x.shape),rectangular=rect)
                def run(mode,sharing=False,vm='existing',data=x):
                    return p.render(upstream,model,vae,data,creativity,overlap,mode,policy,rect,share_qkv=sharing,vae_optimization=vm)
                if not warm_done:
                    warm,wr=run('BF16',data=x[:1])
                    del warm
                    report['trials'].append(dict(wr,case_id=case_id,trial='warmup',status='complete'))
                    warm_done=True
                v.log(f'Combined clip {case_id}/{len(cases)}: BF16 reference')
                base,br=run('BF16')
                br.update(case_id=case_id,trial='reference',status='complete')
                report['trials'].append(br)
                p.export_images(root,case_id,first,'BF16',base,None,br)
                attempted=[]
                def trial(name,mode,sharing=False,vm='existing',export=True):
                    v.interrupt()
                    v.log(f'Combined clip {case_id}: {name}')
                    attempted.append(name)
                    try:
                        if vm=='channels-last-fp16' and getattr(vae,'vae_dtype',None)==torch.float16:
                            row={'case_id':case_id,'trial':name,'status':'skipped','vae_optimization':vm,'reason':'VAE already FP16'}
                            report['trials'].append(row)
                            return None,row
                        cand,row=run(mode,sharing,vm)
                        row.update(case_id=case_id,trial=name,status='complete',quality=quality(base,cand,x),per_frame=[quality(base[i:i+1],cand[i:i+1],x[i:i+1]) for i in range(len(x))],speedup_including_pack=br['measured_wall_including_pack_s']/row['measured_wall_including_pack_s'])
                        report['trials'].append(row)
                        if export:p.export_images(root,case_id,first,name,cand,base,row)
                        return cand,row
                    except Exception as e:
                        if v.cancellation(e):raise
                        row={'case_id':case_id,'trial':name,'status':'failed','vae_optimization':vm,'error':f'{type(e).__name__}: {str(e)[:600]}','engine':getattr(e,'engine_telemetry',None)}
                        report['trials'].append(row)
                        v.log(f'{name} failed: {e}')
                        v.clear_cache()
                        return None,row
                legacy,lr=trial('legacy-NVFP4','NVFP4',export=False)
                cand,cr=trial('optimized-NVFP4','NVFP4',True)
                if legacy is not None and cand is not None:cr['difference_vs_legacy_NVFP4']=v.diff(legacy,cand)
                del legacy,cand
                cand,_=trial('optimized-aggressive','aggressive',True)
                del cand
                if not screened:
                    options=[]
                    for vm in VAE_MODES:
                        cand,row=trial('VAE-'+vm,'BF16',vm=vm)
                        options.append(row)
                        del cand
                    selected=choose_vae(options)
                    screened=True
                    report['vae_selection']={'screen_case':case_id,'selected':selected,'rule':'Fastest successful VAE-only full wall with per-frame exact or PSNR >=40 dB and RGB MAE <=0.005. May select a slower-than-reference candidate to test stacking; not perceptual approval. No eligible candidate means stacks skipped. Selection locked for all later clips.','candidates':[{'mode':r['vae_optimization'],'status':r['status'],'quality_gate':acceptable_vae(r),'wall_s':r.get('measured_wall_including_pack_s')} for r in options]}
                elif selected is not None:
                    cand,_=trial('VAE-'+selected,'BF16',vm=selected)
                    del cand
                if selected is not None:
                    for mode in ('NVFP4','aggressive'):
                        cand,_=trial('stacked-'+mode,mode,True,selected)
                        del cand
                else:
                    for mode in ('NVFP4','aggressive'):
                        report['trials'].append({'case_id':case_id,'trial':'stacked-'+mode,'status':'skipped','reason':'No VAE candidate passed objective screen'})
                trailing,tr=run('BF16')
                tr.update(case_id=case_id,trial='trailing_BF16',status='complete',difference=v.diff(base,trailing))
                report['trials'].append(tr)
                del trailing,base,x
                case['status']='complete' if all(any(r.get('case_id')==case_id and r.get('trial')==name and r.get('status') in ('complete','skipped') and not r.get('diagnostic_media_errors') for r in report['trials']) for name in attempted) else 'partial'
            except Exception as e:
                if v.cancellation(e):raise
                case['error']=f'{type(e).__name__}: {str(e).replace(str(path),"<clip>")[:600]}'
                v.log('Combined clip failed: '+case['error'])
                v.clear_cache()
        report['total_wall_before_archive_s']=time.perf_counter()-start
        path=v.save_report(upstream,report)
        return {'ui':{'text':[str(path)]},'result':()}
