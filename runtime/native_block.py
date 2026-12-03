"""Actual first Kandinsky block, explicit FP4 QDQ TensorRT network experiment.
Disposable child. Same FP16 block graph with and without explicit FP4, real
checkpoint and real encoded latents. Not a full transformer conversion.
"""
import gc, tempfile, time
from pathlib import Path
import torch
from full_graph_probe import load_local
from native_probe import timed,compare

ROLES=('self_attention.to_query','self_attention.to_key','self_attention.to_value','self_attention.out_layer','feed_forward.in_layer','feed_forward.out_layer')

def projection_axis(a_shape,b_shape,transpose,kin,nout):
    a,b=tuple(a_shape),tuple(b_shape)
    if len(a)<2 or len(b)<2 or a[-1]!=kin or any(d!=1 for d in b[:-2]):raise ValueError('Unexpected projection shapes '+str((a,b)))
    axis=len(b)-1 if transpose else len(b)-2
    other=len(b)-2 if transpose else len(b)-1
    if b[axis]!=kin or b[other]!=nout or kin%16:raise ValueError('Unexpected projection orientation '+str((a,b,axis)))
    return axis

def projection_layout(a_shape,b_shape,out_shape,kin,nout):
    """Infer parsed MatMul orientation from non-square real projection dimensions.
    RTX get_layer() returns generic ILayer; do not access typed op0/op1.
    Reject ambiguous or nonstandard signatures rather than guess.
    """
    a,b,o=tuple(a_shape),tuple(b_shape),tuple(out_shape)
    if o!=(*a[:-1],nout) or kin==nout:
        raise ValueError('Ambiguous/nonstandard projection output '+str((a,b,o)))
    matches=[]
    for transpose in (False,True):
        try:matches.append((transpose,projection_axis(a,b,transpose,kin,nout)))
        except ValueError:pass
    if len(matches)!=1:raise ValueError('Ambiguous parsed orientation '+str((a,b,o)))
    return matches[0]


def replace_projection(net,trt,layer,a,b,kin,nout,qdq,ap,wp,fp32=False):
    """Build canonical 2D [M,K] x [N,K]^T, same as successful microprobe.
    Rewire consumers of original output; no typed-layer downcast or op access.
    """
    import math
    original=layer.get_output(0)
    shape=tuple(original.shape)
    transpose,_=projection_layout(a.shape,b.shape,shape,kin,nout)
    def reshape(t,shape):
        sh=net.add_shuffle(t)
        sh.reshape_dims=tuple(shape)
        return sh.get_output(0)
    aa=reshape(a,(math.prod(tuple(a.shape)[:-1]),kin))
    bb=reshape(b,(nout,kin) if transpose else (kin,nout))
    if not transpose:
        sh=net.add_shuffle(bb)
        sh.first_transpose=(1,0)
        bb=sh.get_output(0)
    q=qdq(aa,1,ap)
    w=qdq(bb,1,wp)
    mm=net.add_matrix_multiply(q,trt.MatrixOperation.NONE,w,trt.MatrixOperation.TRANSPOSE)
    mm.name=layer.name+'_native_fp4_2d'
    result=mm.get_output(0)
    if fp32:result=net.add_cast(result,trt.DataType.HALF).get_output(0)
    out=reshape(result,shape)
    # Original is not a marked output; all live consumers must be replaced.
    consumers=0
    for i in range(net.num_layers):
        l=net.get_layer(i)
        for j in range(l.num_inputs):
            t=l.get_input(j)
            if t is not None and t.name==original.name:
                l.set_input(j,out)
                consumers+=1
    if not consumers:raise RuntimeError('No consumers for '+layer.name)
    if any(net.get_output(i).name==original.name for i in range(net.num_outputs)):
        raise RuntimeError('Unexpected projection network output')
    return consumers

class BlockExport(torch.nn.Module):
    def __init__(self,block,cos,sin,ti):
        super().__init__()
        self.block=block
        self.register_buffer('cos',cos)
        self.register_buffer('sin',sin)
        self.register_buffer('ti',ti)
    def forward(self,x):return self.block(x,self.cos,self.sin,self.ti,torch.float16,torch.float32)

def packed_block_reference(block,xs,cos,sin,ti,device):
    # Same six native GEMMs, four static activation packs and compiled pure math
    # as the accepted transformer. Single-block boundary, not whole-video speed.
    import torch.nn.functional as F
    load_local('kandinsky_block_lab',Path(__file__).with_name('__init__.py'),True)
    from kandinsky_block_lab.precision import NVBackend,scale_for,pad_rows
    from kandinsky_block_lab.transformer_accel import compile_pure,norm_mod,residual_bias,residual,rms_rope
    from kandinsky_block_lab.execution import GraphReplay
    backend=NVBackend()
    packed={}
    biases={}
    scales={}
    calibrating=True
    for role in ROLES:
        m=block.get_submodule(role)
        packed[role]=backend.pack(m.weight.detach().bfloat16().contiguous())
        biases[role]=None if m.bias is None else m.bias.detach().bfloat16().contiguous()
    nm,rb,rs,rr=map(compile_pure,(norm_mod,residual_bias,residual,rms_rope))
    d=xs.shape[-1]
    m=block.mod_table[ti][:,None,:]
    bias=block.xattn_bias_table[ti][:,None,:]
    shift,scale,gate,fs,fc,fg=(m[...,i*d:j*d].contiguous() for i,j in ((0,1),(1,2),(2,3),(6,7),(7,8),(8,9)))
    att=block.self_attention
    qn=att.query_norm.weight
    kn=att.key_norm.weight
    def pack(x,key):
        t=pad_rows(x.reshape(-1,x.shape[-1]))
        s=scales.get(key)
        if calibrating:
            current=scale_for(t,2688.)
            scales[key]=current if s is None else torch.maximum(s,current)
            s=current
        a,b=backend.quant(t,s)
        return a,s,b
    def mm(p,x,role):return backend.multiply(p,packed[role],biases[role])[:x.shape[0]*x.shape[1]].reshape(*x.shape[:-1],-1)
    def fn(x):
        h=nm(x,shift,scale)
        p=pack(h,'qkv')
        shape=(*h.shape[:2],att.heads,att.head_dim)
        q=rr(mm(p,h,ROLES[0]).view(shape),qn,cos,sin)
        k=rr(mm(p,h,ROLES[1]).view(shape),kn,cos,sin)
        v=mm(p,h,ROLES[2]).view(shape)
        o=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=att.head_dim**-.5).transpose(1,2).reshape(*h.shape[:2],-1)
        x=rb(x,mm(pack(o,'out'),o,ROLES[3]),gate,bias)
        h=nm(x,fs,fc)
        u=F.gelu(mm(pack(h,'ff_in'),h,ROLES[4]))
        return rs(x,mm(pack(u,'ff_out'),u,ROLES[5]),fg)
    xs=xs.bfloat16()
    g=GraphReplay(device)
    try:
        for x in xs:fn(x[None])
        calibrating=False
        torch.cuda.synchronize(device)
        refs=[fn(x[None]).clone() for x in xs]
        eager=timed(torch,lambda:fn(xs[:1]),device)
        g(fn,xs[:1])
        checks=[]
        for x,ref in zip(xs,refs):
            got=g(fn,x[None])
            torch.cuda.synchronize(device)
            checks.append(compare(torch,ref,got))
        graph=timed(torch,lambda:g(fn,xs[:1]),device)
        return dict(status='ok',eager=eager,graph=graph,replay_checks=checks,calibration_samples=len(xs),scope='BF16 residual, static NVFP4, six GEMMs/four packs, compiled math, single actual block'),refs
    finally:g.close()

def run(device,trt,logger,source,checkpoint,samples,variant="all"):
    import numpy as np
    K=load_local('kandinsky_block_upstream',source)
    data=torch.load(samples,map_location='cpu',weights_only=True)
    with torch.inference_mode():
        core=K.load_transformer(checkpoint,'bfloat16')
        block=core.visual_transformer_blocks[0].to(device)
        z=data['latents'][:2].to(device)
        b,c,h,w=z.shape
        hy,hx=h//2,w//2
        embed=core.visual_embeddings.in_layer.to(device)
        xs=embed(z.permute(0,2,3,1).reshape(b,hy,2,hx,2,c).permute(0,1,3,2,4,5).reshape(b,hy*hx,4*c).bfloat16()).float()
        cos,sin=core._rope(hy,hx,device)
        del core,embed,z
        gc.collect()
        torch.cuda.empty_cache()
        ti=torch.tensor([int(data['ti'])],device=device)
        packed_refs=None
        try:packed_timing,packed_refs=packed_block_reference(block,xs,cos,sin,ti,device)
        except Exception as e:packed_timing={'status':'failed','error':f'{type(e).__name__}: {str(e)[:1000]}'}
        # Preserve FP32 modulation; half dense alternative has FP32 residual.
        for role in ROLES:block.get_submodule(role).half()
        for name in ('query_norm','key_norm'):getattr(block.self_attention,name).half()
        wrapper=BlockExport(block,cos,sin,ti).eval()
        stats={}
        hooks=[]
        def capture(role):
            def pre(m,args):stats[role]=max(stats.get(role,0.),float(args[0].detach().abs().amax().float()))
            return pre
        for role in ROLES:hooks.append(block.get_submodule(role).register_forward_pre_hook(capture(role)))
        try:refs=[wrapper(x[None]).clone() for x in xs]
        finally:
            for handle in hooks:handle.remove()
        if any(not bool(y.isfinite().all()) for y in refs):raise RuntimeError('Real FP16 block reference nonfinite')
        weights={r:float(block.get_submodule(r).weight.abs().amax().float()) for r in ROLES}
        shapes={r:[block.get_submodule(r).in_features,block.get_submodule(r).out_features] for r in ROLES}
        row={'scope':'actual first block and real encoded latent; TRT FP16 residual FP32 vs packed BF16 residual; single-block only','packed_nvfp4_reference':packed_timing,'input_shape':list(xs[:1].shape),'roles':shapes,'torch_fp16':timed(torch,lambda:wrapper(xs[:1]),device),'variants':{}}
        with tempfile.TemporaryDirectory(prefix='kandinsky-real-block-') as td:
            path=Path(td)/'block.onnx'
            torch.onnx.export(wrapper,(xs[:1],),str(path),input_names=['input'],output_names=['output'],opset_version=18,dynamo=False,do_constant_folding=True)
            # Free dense block before engine construction; serialized real weights remain in ONNX.
            del wrapper,block
            gc.collect()
            torch.cuda.empty_cache()
            for key in (("explicit_fp4_2d","explicit_fp4","explicit_fp4_2d_fp32","dense_fp16") if variant=="all" else (variant,)):
                quantized=key!="dense_fp16"
                entry={'status':'running'}
                row['variants'][key]=entry
                try:
                    builder=trt.Builder(logger)
                    net=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
                    parser=trt.OnnxParser(net,logger)
                    if not parser.parse_from_file(str(path)):raise RuntimeError('ONNX parse failed: '+'; '.join(str(parser.get_error(i)) for i in range(min(parser.num_errors,8))))
                    touched=[]
                    if quantized:
                        # Snapshot parsed MatMul layers before appending QDQ layers. Match exact role scope and dimensions; never quantize attention score products.
                        layers=[net.get_layer(i) for i in range(net.num_layers)]
                        for role in ROLES:
                            scope=role.replace('.','/')
                            matches=[l for l in layers if l.type==trt.LayerType.MATRIX_MULTIPLY and scope in l.name]
                            if len(matches)!=1:raise RuntimeError('Could not uniquely map parsed projection '+role+': '+str([l.name for l in matches]))
                            l=matches[0]
                            a,b=l.get_input(0),l.get_input(1)
                            kin,nout=shapes[role]
                            entry.setdefault('parsed_signatures',{})[role]={'a_shape':list(a.shape),'b_shape':list(b.shape),'a_dtype':str(a.dtype),'b_dtype':str(b.dtype),'output_shape':list(l.get_output(0).shape),'layer_class':type(l).__name__}
                            if a.dtype!=trt.DataType.HALF or b.dtype!=trt.DataType.HALF :raise RuntimeError('Unexpected FP4 dtype/op signature '+role+': '+str(entry['parsed_signatures'][role]))
                            transpose,axis=projection_layout(a.shape,b.shape,l.get_output(0).shape,kin,nout)
                            entry['parsed_signatures'][role].update(transpose=transpose,weight_axis=axis)
                            def qdq(t,axis,peak):
                                sf=net.add_constant((1,),np.asarray([max(peak/2688.,1e-12)],dtype=np.float32)).get_output(0)
                                q=net.add_dynamic_quantize(t,axis,16,trt.DataType.FP4,trt.DataType.FP8)
                                if q is None:raise RuntimeError('FP4 QDQ unsupported')
                                q.set_input(1,sf)
                                s=net.add_dequantize(q.get_output(1),sf,trt.DataType.FLOAT).get_output(0)
                                dtype=trt.DataType.FLOAT if key=="explicit_fp4_2d_fp32" else trt.DataType.HALF
                                if dtype==trt.DataType.HALF:s=net.add_cast(s,dtype).get_output(0)
                                return net.add_dequantize(q.get_output(0),s,dtype).get_output(0)
                            if key.startswith('explicit_fp4_2d'):
                                entry['parsed_signatures'][role]['rewired_consumers']=replace_projection(net,trt,l,a,b,kin,nout,qdq,stats[role]*1.25,weights[role],fp32=key.endswith("fp32"))
                            else:
                                l.set_input(0,qdq(a,len(a.shape)-1,stats[role]*1.25))
                                l.set_input(1,qdq(b,axis,weights[role]))
                            touched.append(role)
                            print('FP4 projection ready '+key+' '+role,flush=True)
                    cfg=builder.create_builder_config()
                    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,4*1024**3)
                    cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
                    print('Building real block '+key+' with '+str(len(touched))+' FP4 projections',flush=True)
                    start=time.perf_counter()
                    blob=builder.build_serialized_network(net,cfg)
                    build_s=time.perf_counter()-start
                    if blob is None:raise RuntimeError('Block engine build returned None')
                    rt=trt.Runtime(logger)
                    engine=rt.deserialize_cuda_engine(blob)
                    ctx=engine.create_execution_context()
                    out=torch.empty_like(refs[0])
                    inp=xs[:1].contiguous().clone()
                    for name,t in [('input',inp),('output',out)]:
                        if engine.get_tensor_dtype(name)!=trt.DataType.FLOAT or tuple(ctx.get_tensor_shape(name))!=tuple(t.shape) or not ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Block engine binding mismatch')
                    stream=torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    def execute():
                        if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('Block enqueue failed')
                    checks=[]
                    packed_checks=[]
                    with torch.cuda.stream(stream):
                        for j,(x,ref) in enumerate(zip(xs,refs)):
                            inp.copy_(x[None])
                            execute()
                            stream.synchronize()
                            checks.append(compare(torch,ref,out))
                            if packed_refs is not None:packed_checks.append(compare(torch,packed_refs[j],out))
                        entry['errors_vs_packed_bf16']=packed_checks
                        eager_timing=timed(torch,execute,device)
                        g=torch.cuda.CUDAGraph()
                        try:
                            with torch.cuda.graph(g,stream=stream):execute()
                            replay_checks=[]
                            for x,ref in zip(xs,refs):
                                inp.copy_(x[None])
                                execute()
                                stream.synchronize()
                                expected=out.clone()
                                g.replay()
                                stream.synchronize()
                                replay_checks.append(compare(torch,expected,out))
                            entry['graph_timing']=timed(torch,g.replay,device)
                            entry['graph_replay_checks']=replay_checks
                        except Exception as e:entry['graph_error']=f'{type(e).__name__}: {str(e)[:500]}'
                        finally:
                            stream.synchronize()
                            g.reset()
                            del g
                    try:
                        ins=engine.create_engine_inspector()
                        ins.execution_context=ctx
                        inspection=ins.get_engine_information(trt.LayerInformationFormat.JSON)[:40000]
                    except Exception as e:inspection='Inspector unavailable: '+str(e)[:400]
                    entry.update(status='ok',qdq_roles=touched,build_s=build_s,timing=eager_timing,errors_vs_torch_fp16=checks,inspector=inspection)
                except Exception as e:entry.update(status='failed',error=f'{type(e).__name__}: {str(e)[:1200]}')
                finally:
                    # Separate process contains native failures; release previous engine before next variant.
                    ctx=engine=rt=blob=parser=net=builder=cfg=None
                    gc.collect()
                    torch.cuda.empty_cache()
        row['status']='ok' if any(v.get('status')=='ok' for v in row['variants'].values()) else 'failed'
        return row
