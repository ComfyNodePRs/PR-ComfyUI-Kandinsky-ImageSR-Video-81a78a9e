"""Disposable representative Blackwell microbenchmarks, no external dependencies.
These do NOT substitute for full-model measurements or prove native FP4 MMA.
"""
import statistics
import time
import json


def timed(torch, fn, device, n=12):
    for _ in range(3):fn()
    torch.cuda.synchronize(device)
    samples=[]
    wall=[]
    for _ in range(n):
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        tick=time.perf_counter()
        a.record()
        fn()
        b.record()
        b.synchronize()
        wall.append((time.perf_counter()-tick)*1000)
        samples.append(a.elapsed_time(b))
    return dict(gpu_ms_median=statistics.median(samples),wall_ms_median=statistics.median(wall),gpu_ms_samples=samples)


def data(torch,device):
    # Representative actual 3072-token / 2560-input / 1536-output shape.
    g=torch.Generator(device=device).manual_seed(8402)
    x=torch.randn((3072,2560),device=device,dtype=torch.bfloat16,generator=g)
    w=torch.randn((1536,2560),device=device,dtype=torch.bfloat16,generator=g)*.025
    return x,w


def native(torch):
    import comfy_kitchen as ck
    q=ck.registry.get_implementation('quantize_nvfp4',backend='cuda')
    mm=ck.registry.get_implementation('scaled_mm_nvfp4',backend='cuda')
    def pack(x,scale=None):
        if scale is None:scale=(x.abs().amax().float()/2688.).clamp_min(1e-12)
        a,b=q(x.contiguous(),scale)
        return a,scale,b
    def gemm(a,b):return mm(a[0],b[0],a[1],b[1],a[2],b[2],bias=None,out_dtype=torch.bfloat16)
    return pack,gemm


def compare(torch,a,b):
    if a.shape!=b.shape or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):raise RuntimeError('Nonfinite or mismatched native probe output')
    return dict(relative_rmse=float((a.float()-b.float()).square().mean().sqrt()/a.float().square().mean().sqrt().clamp_min(1e-12)),max_abs=float((a.float()-b.float()).abs().max()))


def trt_matmul(torch,trt,logger,device,precision='bf16'):
    import numpy as np
    x,w=data(torch,device)
    pack,gemm=native(torch)
    sx=(x.abs().amax().float()/2688.).clamp_min(1e-12)
    sw=(w.abs().amax().float()/2688.).clamp_min(1e-12)
    weights=pack(w,sw)
    a=pack(x,sx)
    ref=gemm(a,weights)
    dense=torch.nn.functional.linear(x,w)
    builder=trt.Builder(logger)
    flag=trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
    net=builder.create_network(1<<int(flag))
    cfg=builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1024**3)
    if hasattr(trt,'ProfilingVerbosity'):cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    td,dt={'bf16':(trt.DataType.BF16,torch.bfloat16),'fp16':(trt.DataType.HALF,torch.float16),'fp32':(trt.DataType.FLOAT,torch.float32)}[precision]
    x_in=x.to(dt).contiguous()
    inp=net.add_input('input',td,tuple(x.shape))
    # Weight constant and explicit NVFP4 dynamic double-quantization + DQ pattern.
    # The builder may choose fallback kernels; report inspector rather than assert native MMA.
    w_np=w.float().cpu().numpy()
    wt=net.add_constant(tuple(w.shape),w_np).get_output(0)
    wt=net.add_cast(wt,td).get_output(0) if precision!='fp32' else wt
    def dq(t,scale):
        sf=net.add_constant((1,),np.asarray([float(scale)],dtype=np.float32)).get_output(0)
        q=net.add_dynamic_quantize(t,1,16,trt.DataType.FP4,trt.DataType.FP8)
        if q is None:raise RuntimeError('Dynamic FP4 quantization unavailable')
        q.set_input(1,sf)
        s=net.add_dequantize(q.get_output(1),sf,trt.DataType.FLOAT).get_output(0)
        # Match DQ scale and output types; documented FP32 formulation tested separately.
        if precision=='fp16':s=net.add_cast(s,td).get_output(0)
        return net.add_dequantize(q.get_output(0),s,td).get_output(0)
    qa=dq(inp,sx)
    qb=dq(wt,sw)
    out=net.add_matrix_multiply(qa,trt.MatrixOperation.NONE,qb,trt.MatrixOperation.TRANSPOSE).get_output(0)
    out.name='output'
    net.mark_output(out)
    tick=time.perf_counter()
    blob=builder.build_serialized_network(net,cfg)
    build_s=time.perf_counter()-tick
    if blob is None:raise RuntimeError('FP4 QDQ matmul builder returned None')
    rt=trt.Runtime(logger)
    engine=rt.deserialize_cuda_engine(blob)
    if engine is None:raise RuntimeError('FP4 QDQ engine deserialize failed')
    ctx=engine.create_execution_context()
    y=torch.empty_like(ref,dtype=dt)
    if ctx is None or engine.get_tensor_dtype('input')!=td or engine.get_tensor_dtype('output')!=td or tuple(ctx.get_tensor_shape('output'))!=tuple(y.shape):raise RuntimeError('Unexpected native bindings')
    for name,t in [('input',x_in),('output',y)]:
        if not ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Native pointer binding failed')
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    def run():
        if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('FP4 QDQ engine enqueue failed')
    with torch.cuda.stream(stream):rt_time=timed(torch,run,device)
    stream.synchronize()
    err=compare(torch,ref,y)
    dense_err=compare(torch,dense,y)
    inspector=None
    try:
        ins=engine.create_engine_inspector()
        ins.execution_context=ctx
        inspector=ins.get_engine_information(trt.LayerInformationFormat.JSON)
    except Exception as e:inspector=f'{type(e).__name__}: {str(e)[:400]}'
    return dict(status='ok',scope='synthetic real-shape linear; explicit FP4 QDQ request, native MMA not proven',mkn=[3072,2560,1536],qdq_output_precision=precision,build_s=build_s,engine_bytes=len(bytes(blob)),rtx_timing=rt_time,comfy_native_static_scale=timed(torch,lambda:gemm(pack(x,sx),weights),device),comfy_native_dynamic_scale=timed(torch,lambda:gemm(pack(x),weights),device),dense_bf16=timed(torch,lambda:torch.nn.functional.linear(x,w),device),error_vs_comfy=err,error_vs_dense=dense_err,inspector=str(inspector)[:20000])


def graph_probe(torch,device):
    x,w=data(torch,device)
    pack,gemm=native(torch)
    weights=pack(w)
    fn=lambda:gemm(pack(x),weights)
    ref=fn()
    baseline=timed(torch,fn,device)
    # Only this disposable process performs capture; no main-process graph allocator changes.
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):fn()
    stream.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):out=fn()
    with torch.cuda.stream(stream):
        g.replay()
        stream.synchronize()
        stats=timed(torch,g.replay,device)
    stream.synchronize()
    initial=compare(torch,ref,out)
    # Confirm replay uses fresh input values rather than replaying a cached output.
    x.mul_(-.75)
    torch.cuda.synchronize(device)
    ref2=fn()
    torch.cuda.synchronize(device)
    with torch.cuda.stream(stream):g.replay()
    stream.synchronize()
    fresh=compare(torch,ref2,out)
    return dict(status='ok',scope='one real-shape native pack+GEMM, not entire transformer',baseline=baseline,graph=stats,initial_error=initial,fresh_input_error=fresh)


def concurrency_probe(torch,device):
    # Independent packed GEMM and representative large BF16 elementwise bandwidth workload.
    # Device timing includes only completed work, with both streams waiting on one event.
    # Synthetic resource test, not VAE/transformer overlap.
    import threading
    x,w=data(torch,device)
    pack,gemm=native(torch)
    a=pack(x)
    b=pack(w)
    other=torch.randn((3072,2560),device=device,dtype=torch.bfloat16)
    def one():return gemm(a,b)
    def two():return other.abs().amax()
    one()
    two()
    torch.cuda.synchronize(device)
    s1=torch.cuda.Stream(device=device)
    s2=torch.cuda.Stream(device=device)
    main=torch.cuda.current_stream(device)
    N=30
    def sample(parallel):
        torch.cuda.synchronize(device)
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record(main)
        st=[s1,s2] if parallel else [main,main]
        ends=[]
        errors=[]
        refs=[None,None]
        for stream in st:stream.wait_event(start)
        def submit(i,func):
            try:
                with torch.cuda.device(device),torch.cuda.stream(st[i]),torch.inference_mode():
                    for _ in range(N):refs[i]=func()
                    e=torch.cuda.Event()
                    e.record(st[i])
                    ends.append(e)
            except Exception as e:errors.append(e)
        if parallel:
            ts=[threading.Thread(target=submit,args=(i,f)) for i,f in enumerate((one,two))]
            for t in ts:t.start()
            for t in ts:t.join()
        else:
            submit(0,one)
            submit(1,two)
        if errors:raise errors[0]
        for e in ends:main.wait_event(e)
        end.record(main)
        end.synchronize()
        return start.elapsed_time(end)
    serial=[]
    parallel=[]
    for _ in range(5):
        serial.append(sample(False))
        parallel.append(sample(True))
    return dict(status='ok',scope='synthetic prepacked native GEMM + independent reduction, two host threads and streams; not actual pipeline concurrency',serial_ms=serial,parallel_ms=parallel,median_speedup=statistics.median(serial)/statistics.median(parallel))
