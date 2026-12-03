"""First-use qualification in a private interpreter; no custom-node discovery."""
import json,os,sys,types,importlib.util
from pathlib import Path
# Embedded Python ._pth / isolated mode does not guarantee script-directory imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))

def main():
    job=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    sys.argv=[sys.argv[0]]
    # Embedded Python may ignore PYTHONPATH. Add only the Comfy source root;
    # do not copy the parent custom-node/private overlay search paths.
    for p in job['python_paths']:
        if p and p not in sys.path:sys.path.append(p)
    import torch
    torch.cuda.set_device(job['device'])
    from rtx_runtime import runtime_scope
    with runtime_scope(job['site']):
        # Import the actual Comfy core before any optional ONNX overlay.
        import importlib.metadata as metadata
        import importlib.util as util
        for name,package in [('transformers','transformers'),('huggingface_hub','huggingface-hub')]:
            spec=util.find_spec(name)
            try:version=metadata.version(package)
            except metadata.PackageNotFoundError:version='not installed'
            print(f'Core dependency: {package} {version}; origin={getattr(spec,"origin",None)}',flush=True)
        import folder_paths
        folder_paths.set_user_directory(job['user'])
        folder_paths.set_output_directory(job['output'])
        folder_paths.models_dir=job['models_dir']
        original=folder_paths.get_full_path
        def exact(kind,name):
            if kind=='diffusion_models' and name==job['model_name']:return job['checkpoint']
            if kind=='vae' and name==job['vae_name']:return job['vae_path']
            return original(kind,name)
        folder_paths.get_full_path=exact
        import nodes
        if job.get('onnx_site'):sys.path.insert(0,job['onnx_site'])
        import onnx
        if job.get('onnx_site'):Path(onnx.__file__).resolve().relative_to(Path(job['onnx_site']).resolve())
        from full_graph_probe import load_local
        # Load only the exact installed upstream node module with its relative
        # ksr_torch import; no unrelated third-party node initialization.
        src=Path(job['upstream_node'])
        pkg=types.ModuleType('_kandinsky_setup_upstream')
        pkg.__path__=[str(src.parent)]
        sys.modules[pkg.__name__]=pkg
        up=load_local(pkg.__name__+'.'+src.stem,src)
        nodes.NODE_CLASS_MAPPINGS['LVKandinskySRUpscale']=up.LVKandinskySRUpscale
        lab=load_local('_kandinsky_setup_lab',Path(__file__).with_name('__init__.py'),True)
        from _kandinsky_setup_lab.parallel_benchmark import ImageSRProductionSetup
        from _kandinsky_setup_lab.production import identity,load_profile,publish_profile,PENDING,save_pending,ROUTES
        from _kandinsky_setup_lab import universal_decoder as ud
        model=up.LVKandinskySRModel().load(job['model_name'],job['precision'])[0]
        vae=nodes.VAELoader().load_vae(job['vae_name'])[0]
        if identity(model,vae,job['vae_name'],up.LVKandinskySRUpscale(),folder_paths)!=job['identity']:
            raise RuntimeError('Isolated loader identity differs from parent; refusing profile')
        frames=torch.load(job['frames'],map_location='cpu',weights_only=True)
        user=Path(job['user'])
        upstream=up.LVKandinskySRUpscale()
        if (user/PENDING).is_file():
            try:pending=load_profile(user,job['identity'],job['site'],pending=True)
            except (RuntimeError,ValueError,KeyError,TypeError,OSError) as e:
                print('Pending setup not reusable: '+str(e),flush=True)
            else:
                if ud.matches(pending['config'],job.get('decoder_precision',ud.FP8)):
                    resume_native(job,model,vae,upstream,folder_paths,frames,pending,publish_profile)
                    return
        if job.get('reuse_profile'):
            from _kandinsky_setup_lab import video as v
            from _kandinsky_setup_lab.temporal_uhd_benchmark import isolated_session
            from _kandinsky_setup_lab.quantized import load_policy,validate_layout
            from _kandinsky_setup_lab.consolidation import phase_data
            import copy
            base=job['reuse_profile']
            cfg=copy.deepcopy(base['config'])
            precision=job.get('decoder_precision',ud.FP8)
            policy=load_policy()
            validate_layout(model.patcher.model,policy)
            device=torch.device(job['device'])
            info={}
            print('KANDINSKY_SETUP_STAGE 6',flush=True)
            print('Reusing qualified encoder; building requested universal decoder',flush=True)
            prepared=v.resize(frames[:4].cpu().float().contiguous(),2160,3840)
            # Actual latents are only for local engine validation, not PCA/FP8 fitting.
            with isolated_session(upstream,model,vae,job['vae_path'],device,(768,1024),4,.0625,policy,Path(base['cache']),info) as s:
                samples=[z.detach().cpu().contiguous() for z in phase_data(s,prepared,'decode',True)]
            del prepared
            with isolated_session(upstream,model,vae,job['vae_path'],device,(768,1024),4,.0625,policy,Path(base['cache']),{},defer_replica=True) as s:
                samples=[z.to(device=device,dtype=vae.vae_dtype) for z in samples]
                cfg[ROUTES['decode']],_=ud.build_decoder(s,samples,device,job['site'],user,job['identity'],precision,lambda t:print(t,flush=True))
            del samples
            cfg.update(decoder_profile=ud.PROFILE_SHA256,decoder_precision=precision)
            save_pending(user,model,vae,job['vae_name'],upstream,folder_paths,job['site'],Path(base['cache']),cfg,cfg['frontier_options'])
            pending=load_profile(user,job['identity'],job['site'],pending=True)
            resume_native(job,model,vae,upstream,folder_paths,frames,pending,publish_profile)
            return
        node=ImageSRProductionSetup()
        node.auto_frames=frames
        node.allow_private_downloads=False
        node.production_rtx_site=job['site']
        node.decoder_precision=job.get('decoder_precision',ud.FP8)
        node.evaluate(model,vae,'','Fit 720p',4,.25,job['vae_name'])
def resume_native(job,model,vae,upstream,folder_paths,frames,pending,publish):
    import tempfile,torch,math
    import comfy.model_management as mm
    from _kandinsky_setup_lab import video as v, universal_decoder as ud
    from _kandinsky_setup_lab.standalone import unload_managed
    from rtx_runtime import child
    print('KANDINSKY_SETUP_STAGE 7',flush=True)
    print('Resuming from validated VAE engine checkpoint; final native verification only',flush=True)
    device=torch.device(job['device'])
    unload_managed(mm,model,vae,device,v.sync,require_clear=True)
    user=Path(job['user'])
    cache=Path(pending['cache'])
    cfg=dict(pending['config'])
    opts=cfg['frontier_options']
    with tempfile.TemporaryDirectory(prefix='kandinsky-validate-',dir=user) as td:
        root=Path(td)
        inp=root/'config.pt'
        out=root/'out.pt'
        torch.save(dict(cfg,frames=v.resize(frames.cpu().float().contiguous(),720,1280),production_setup_screen=True),inp)
        res=child(job['site'],device,'native-video',job['identity']['source']['path'],job['checkpoint'],inp,cache,out,ud.native_mode(cfg.get('decoder_precision',ud.FP8)),timeout=240,allocator='native',isolated=True,interrupt=v.interrupt)
        if not res.get('ok') or not out.is_file():raise RuntimeError('Resumed native verification failed: '+str(res.get('log_tail',''))[-2000:])
        ys=torch.load(out,map_location='cpu',weights_only=True)
        r=res['result']
        if not isinstance(ys,list) or len(ys)!=len(frames) or any(tuple(y.shape)!=(1,2160,3840,3) or y.dtype!=torch.float32 or not bool(torch.isfinite(y).all()) for y in ys):raise RuntimeError('Resumed native output invalid')
        if not r.get('compiled_graph_count_stable') or not math.isfinite(float(r['warm_fps_including_preparation'])) or r['warm_fps_including_preparation']<=0:raise RuntimeError('Resumed native graph verification failed')
        del ys
        profile=publish(user,model,vae,job['vae_name'],upstream,folder_paths,job['site'],cache,cfg,opts,dict(r,status='complete'))
        v.save_report(upstream,dict(version=v.VERSION,kind='production_resume_native',status='complete',production_profile=profile,trials=[dict(r,status='complete',trial=ud.native_mode(cfg.get('decoder_precision',ud.FP8)))]))
        print('Production profile published: '+profile,flush=True)

if __name__=='__main__':main()
