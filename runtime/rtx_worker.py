"""Disposable native builder/probe. Run with ComfyUI's own Python -B."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rtx_runtime import load_runtime, runtime_scope


def make_engine(trt, logger, model=None, workspace=1024**3, tuning=None):
    builder=trt.Builder(logger)
    flag=getattr(trt.NetworkDefinitionCreationFlag,'STRONGLY_TYPED',None)
    network=builder.create_network(0 if flag is None else 1<<int(flag))
    if model is None:
        x=network.add_input('input',trt.DataType.FLOAT,(1,4))
        y=network.add_identity(x).get_output(0)
        y.name='output'
        network.mark_output(y)
    else:
        parser=trt.OnnxParser(network,logger)
        if not parser.parse_from_file(str(model)):
            raise RuntimeError('ONNX parse failed: '+'; '.join(str(parser.get_error(i)) for i in range(min(parser.num_errors,8))))
    config=builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,workspace if model else 64*1024**2)
    if hasattr(trt,'ProfilingVerbosity'):config.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    if tuning is not None:
        if tuning!='level5':raise ValueError('Unknown VAE tuning plan')
        config.builder_optimization_level=5
        config.avg_timing_iterations=3
        if hasattr(config,'tiling_optimization_level') and hasattr(trt,'TilingOptimizationLevel'):
            config.tiling_optimization_level=trt.TilingOptimizationLevel.MODERATE
        print('VAE_TACTIC_CONFIG '+json.dumps(dict(builder_optimization_level=int(config.builder_optimization_level),avg_timing_iterations=int(config.avg_timing_iterations),tiling=str(getattr(config,'tiling_optimization_level','unavailable')))),flush=True)
    blob=builder.build_serialized_network(network,config)
    if blob is None:raise RuntimeError('Native engine build returned None')
    return bytes(blob)


def main():
    site,device,action,*args=sys.argv[1:]
    if action in ('sparse059','sparse058-smoke','sparse058-trt','winograd058','winograd059') and not Path(__file__).with_name('sparse059.py').is_file():
        raise ValueError('Research-only diagnostic is not included in the public build')
    import torch
    with runtime_scope(site),torch.cuda.device(device):
        if action in ('sage-probe','sage-install'):
            import sage_setup
            result=sage_setup.probe(*args[:2],device,*args[2:]) if action=='sage-probe' else sage_setup.install(*args,device)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action=='sage-real-probe':
            import sage_frontier
            result=sage_frontier.probe(args[0],args[1],device,*args[2:])
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action=='sage-segmented-smoke':
            from full_graph_probe import load_local
            here=Path(__file__).resolve().parent
            load_local('kandinsky_graph_lab',here/'__init__.py',True)
            from kandinsky_graph_lab.segmented_sage import smoke
            result=smoke(device,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action in ('gemm-frontier','vae-kernel-frontier'):
            if action=='gemm-frontier':
                import gemm_frontier as frontier
            else:
                import vae_kernel_frontier as frontier
            result=frontier.probe(device,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action=='sparse059':
            import sparse059
            result=sparse059.probe(device,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action in ('sparse058-smoke','winograd058'):
            if action=='sparse058-smoke':
                import sparse058
                result=sparse058.smoke(device)
            else:
                import algorithm058
                result=algorithm058.probe(device,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action=='native-video':
            import native_video
            result=native_video.run(device,site,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        if action=='full-transformer-graph':
            import full_graph_probe
            result=full_graph_probe.probe(device,*args)
            print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)
            return
        trt=load_runtime(site)
        logger=trt.Logger(trt.Logger.WARNING)
        if action=='winograd059':
            import winograd059
            result=winograd059.probe(device,trt,logger,*args)
        elif action=='sparse058-trt':
            import sparse058
            result=sparse058.trt_probe(device,trt,trt.Logger(trt.Logger.VERBOSE),*args)
        elif action=='fp8-conv':
            import fp8_conv_probe
            result=fp8_conv_probe.run(device,trt,logger,*args)
        elif action=='fp4-chain':
            import native_chain
            result=native_chain.build_chain(device,trt,logger,*args)
        elif action=='real-block':
            import native_block
            result=native_block.run(device,trt,logger,*args)
        elif action=='probe':
            blob=make_engine(trt,logger)
            runtime=trt.Runtime(logger)
            engine=runtime.deserialize_cuda_engine(blob)
            if engine is None:raise RuntimeError('Probe deserialization failed')
            ctx=engine.create_execution_context()
            if ctx is None:raise RuntimeError('Probe context failed')
            x=torch.arange(4,device=device,dtype=torch.float32).reshape(1,4)
            y=torch.empty_like(x)
            for name,t in [('input',x),('output',y)]:
                if engine.get_tensor_location(name)!=trt.TensorLocation.DEVICE:raise RuntimeError('Probe requires GPU bindings')
                if not ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Probe binding failed')
            stream=torch.cuda.current_stream(device)
            if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('Probe enqueue failed')
            stream.synchronize()
            if not torch.equal(x,y):raise RuntimeError('Probe output mismatch')
            result=dict(status='ok',version=str(trt.__version__),origin=str(trt.__file__),torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(device),python=sys.version.split()[0],gpu_pointer_inference=True)
        elif action in ('nvfp4-matmul','nvfp4-matmul-fp16','nvfp4-matmul-fp32','nvfp4-graph','nvfp4-concurrency'):
            import native_probe
            with torch.inference_mode():
                if action.startswith('nvfp4-matmul'):result=native_probe.trt_matmul(torch,trt,logger,device,precision=action.rsplit('-',1)[-1] if action!='nvfp4-matmul' else 'bf16')
                elif action=='nvfp4-graph':result=native_probe.graph_probe(torch,device)
                else:result=native_probe.concurrency_probe(torch,device)
            result['version']=str(trt.__version__)
        elif action=='build':
            model,out,workspace,*tuning=args
            workspace=int(workspace)
            if workspace not in (1024**3, 2*1024**3, 4*1024**3):raise ValueError('Unsupported workspace')
            print('RTX build workspace bytes '+str(workspace)+'; GPU free/total '+str(torch.cuda.mem_get_info(device)),flush=True)
            blob=make_engine(trt,logger,model,workspace,tuning[0] if tuning else None)
            Path(out).write_bytes(blob)
            result=dict(status='ok',version=str(trt.__version__),serialized_bytes=len(blob),workspace=workspace)
        elif action=='vae-conv-layout':
            from frontier055 import layout_probe_worker
            result=layout_probe_worker(device,torch.load(args[0],map_location='cpu',weights_only=True))
        elif action=='validate-vae':
            from native_video import Engine
            from frontier055 import reject_stale_reference
            import statistics
            engine_path,data_path=args
            payload=torch.load(data_path,map_location='cpu',weights_only=True)
            samples=payload['samples']
            refs=payload['references']
            phase=payload['phase']
            if len(samples)<2 or len(samples)!=len(refs):raise ValueError('Need two real VAE samples')
            runtime=trt.Runtime(logger)
            checks=[]
            def run_engine(engine_path,validate=False):
                e=Engine(trt,runtime,engine_path,device,samples[0].shape,refs[0].shape,samples[0].dtype)
                times=[]
                previous=None
                try:
                    for x,r in zip(samples,refs):
                        x=x.to(device)
                        ref=r.to(device)
                        out=e(x)
                        torch.cuda.synchronize(device)
                        if out.shape!=ref.shape or out.dtype!=ref.dtype or not bool(torch.isfinite(out).all()):raise RuntimeError('Invalid native VAE output')
                        if validate:
                            previous=reject_stale_reference(previous,r,out.detach().cpu())
                            d=out.float()-ref.float()
                            rmse=float(d.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8))
                            mae=float(d.abs().mean())
                            checks.append(dict(relative_rmse=rmse,mae=mae,reference_rms=float(ref.float().square().mean().sqrt()),output_min=float(out.min()),output_max=float(out.max())))
                            if payload['fp8'] and rmse>20 and mae>10:raise RuntimeError('Catastrophic FP8 corruption: '+str(checks[-1]))
                            del d
                        del ref,out
                        for _ in range(3):
                            a=torch.cuda.Event(enable_timing=True)
                            b=torch.cuda.Event(enable_timing=True)
                            a.record()
                            out=e(x)
                            b.record()
                            b.synchronize()
                            times.append(a.elapsed_time(b))
                            del out
                        del x
                finally:e.close()
                return statistics.median(times),times
            candidate,times=run_engine(engine_path,True)
            result=dict(status='ok',version=str(trt.__version__),phase=phase,validation=checks,candidate_median_ms=candidate,candidate_samples_ms=times)
            # Matched engine only for the same geometry. A diagnostic comparator
            # error must not discard a valid candidate; compare full video next.
            if payload.get('control_engine'):
                try:
                    torch.cuda.empty_cache()
                    base,vals=run_engine(payload['control_engine'])
                    result.update(control_median_ms=base,control_samples_ms=vals,phase_speedup=base/max(candidate,1e-9))
                except Exception as exc:result['comparison_error']=str(exc)[:500]
        elif action=='profile':
            engine_path,sample_path=args
            runtime=trt.Runtime(logger)
            engine=runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
            if engine is None:raise RuntimeError('Profile engine load failed')
            ctx=engine.create_execution_context()
            if ctx is None:raise RuntimeError('Profile context failed')
            sample=torch.load(sample_path,map_location='cpu',weights_only=True).to(device).contiguous()
            dtypes={getattr(trt.DataType,n):d for n,d in [('FLOAT',torch.float32),('HALF',torch.float16),('BF16',torch.bfloat16)] if hasattr(trt.DataType,n)}
            out=torch.empty(tuple(ctx.get_tensor_shape('output')),device=device,dtype=dtypes[engine.get_tensor_dtype('output')])
            for name,t in [('input',sample),('output',out)]:
                if not ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Profile binding failed')
            stream=torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            for _ in range(2):
                if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('Profile warmup failed')
                stream.synchronize()
            class Profiler(trt.IProfiler):
                def __init__(self):
                    super().__init__()
                    self.rows=[]
                def report_layer_time(self,name,ms):self.rows.append((str(name),float(ms)))
            profiler=Profiler()
            ctx.profiler=profiler
            ctx.enqueue_emits_profile=True
            if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('Profile enqueue failed')
            stream.synchronize()
            rows=profiler.rows
            result=dict(status='ok',version=str(trt.__version__),layer_count=len(rows),layer_ms_sum=sum(x[1] for x in rows),top_layers=sorted(rows,key=lambda x:-x[1])[:20])
        else:raise ValueError('Unknown worker action')
        print('KANDINSKY_RTX_RESULT '+json.dumps(result),flush=True)

if __name__=='__main__':main()
