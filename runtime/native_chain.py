"""Bounded, real-checkpoint TensorRT FP4 chain: all 50 blocks, no retraining.
Build in disposable native-allocator process. Fixed shape and timestep; all
inter-group buffers stay on GPU. Never write to SHARP or the checkpoint.
"""
import gc, hashlib, json, tempfile, time, shutil, copy
from types import SimpleNamespace
from pathlib import Path
import torch
import torch.nn.functional as F
from full_graph_probe import load_local
from native_block import ROLES, projection_layout
from native_probe import compare, timed

FUSED_ROLES=('self_attention.qkv',*ROLES[3:])
GROUPS=(5,5,10,10,10,10)

def group_ranges(n=50,sizes=GROUPS):
    if n!=sum(sizes):raise ValueError('Expected verified 50-block checkpoint')
    out=[]
    start=0
    for size in sizes:
        out.append((start,start+size))
        start+=size
    return out

class FusedAttention(torch.nn.Module):
    def __init__(self,att,K):
        super().__init__()
        self.heads=att.heads
        self.head_dim=att.head_dim
        self.K=K
        q,k,v=att.to_query,att.to_key,att.to_value
        if any(m.in_features!=q.in_features or m.out_features!=q.out_features or m.bias is None for m in (q,k,v)):raise ValueError('Incompatible QKV')
        self.qkv=torch.nn.Linear(q.in_features,3*q.out_features,device=q.weight.device,dtype=q.weight.dtype)
        with torch.no_grad():
            self.qkv.weight.copy_(torch.cat([m.weight for m in (q,k,v)]))
            self.qkv.bias.copy_(torch.cat([m.bias for m in (q,k,v)]))
        self.query_norm=att.query_norm
        self.key_norm=att.key_norm
        self.out_layer=att.out_layer
    def forward(self,x,cos,sin):
        b,l,_=x.shape
        shape=(b,l,self.heads,self.head_dim)
        dt=x.dtype
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        q=self.K._rms32(q.reshape(shape),self.query_norm.weight).to(dt)
        k=self.K._rms32(k.reshape(shape),self.key_norm.weight).to(dt)
        q=self.K._rope(q,cos,sin).to(torch.bfloat16).to(dt)
        k=self.K._rope(k,cos,sin).to(torch.bfloat16).to(dt)
        o=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.reshape(shape).transpose(1,2),scale=self.head_dim**-.5)
        return self.out_layer(o.transpose(1,2).reshape(b,l,-1))

class GroupExport(torch.nn.Module):
    def __init__(self,blocks,cos,sin,ti,narrow=False):
        super().__init__()
        self.blocks=torch.nn.ModuleList(blocks)
        self.register_buffer('cos',cos)
        self.register_buffer('sin',sin)
        self.register_buffer('ti',ti)
        self.narrow=narrow
    def forward(self,x):
        for block in self.blocks:x=block(x,self.cos,self.sin,self.ti,torch.float16,torch.float16 if self.narrow else torch.float32)
        return x.float()

def embed(core,z):
    b,c,h,w=z.shape
    hy,hx=h//2,w//2
    return core.visual_embeddings.in_layer(z.permute(0,2,3,1).reshape(b,hy,2,hx,2,c).permute(0,1,3,2,4,5).reshape(b,hy*hx,4*c).bfloat16()).float()

def project_out(core,K,x,z,ti):
    b,c,h,w=z.shape
    d=core.dim
    m=core.out_layer.mod_table[ti][:,None,:]
    y=core.out_layer.out_layer((K._ln32(x)*(m[...,d:]+1.)+m[...,:d]).bfloat16()).float()
    return y.reshape(b,h//2,w//2,c,2,2).permute(0,3,1,4,2,5).reshape(b,c,h,w)

def mapped_projections(net,trt,wrapper,roles):
    # Legacy exporter uses /blocks.0/... or /blocks/0/... depending on version.
    # Match complete block scope and exact role, never attention score products.
    layers=[net.get_layer(i) for i in range(net.num_layers)]
    mapped=[]
    used=set()
    for i,block in enumerate(wrapper.blocks):
        for role in roles:
            suffix=role.replace('.','/')+'/MatMul'
            matches=[l for l in layers if l.type==trt.LayerType.MATRIX_MULTIPLY and (f'/blocks.{i}/' in l.name or f'/blocks/{i}/' in l.name) and suffix in l.name]
            if len(matches)!=1:raise RuntimeError(f'Expected one projection {i}:{role}; got {[l.name for l in matches]}; MatMuls={[l.name for l in layers if l.type==trt.LayerType.MATRIX_MULTIPLY][:30]}')
            l=matches[0]
            m=block.get_submodule(role)
            a,b=l.get_input(0),l.get_input(1)
            if l.name in used or a.dtype!=trt.DataType.HALF or b.dtype!=trt.DataType.HALF:raise RuntimeError('Projection signature mismatch '+l.name)
            _,axis=projection_layout(a.shape,b.shape,l.get_output(0).shape,m.in_features,m.out_features)
            used.add(l.name)
            mapped.append((i,role,l,a,b,axis))
    return mapped

class TokenEngine:
    """Fixed linear FP32 token IO, persistent buffers, current-stream enqueue."""
    def __init__(self,trt,runtime,path,shape,device):
        self.engine=runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self.shape=tuple(shape)
        if self.engine is None:raise RuntimeError('FP4 group deserialization failed')
        self.ctx=self.engine.create_execution_context()
        if self.ctx is None:raise RuntimeError('FP4 group context failed')
        if {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}!={'input','output'}:raise RuntimeError('Unexpected token IO')
        for name in ('input','output'):
            if tuple(self.ctx.get_tensor_shape(name))!=self.shape or self.engine.get_tensor_dtype(name)!=trt.DataType.FLOAT or self.engine.get_tensor_location(name)!=trt.TensorLocation.DEVICE or self.engine.get_tensor_format(name)!=trt.TensorFormat.LINEAR:raise RuntimeError('Token IO mismatch '+name)
            if (self.engine.get_tensor_mode(name)==trt.TensorIOMode.INPUT)!=(name=='input'):raise RuntimeError('Token IO direction mismatch')
        self.inp=torch.empty(self.shape,device=device,dtype=torch.float32)
        self.out=torch.empty_like(self.inp)
        self.calls=0
        self.previous=None
        for name,t in [('input',self.inp),('output',self.out)]:
            if not self.ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Token binding failed')
    def __call__(self,x):
        if tuple(x.shape)!=self.shape or x.dtype!=torch.float32:raise RuntimeError('Token input mismatch')
        if self.previous is None:self.inp.copy_(x)
        elif x.data_ptr()!=self.previous.data_ptr():raise RuntimeError('FP4 group predecessor buffer changed')
        if not self.ctx.execute_async_v3(torch.cuda.current_stream(x.device).cuda_stream):raise RuntimeError('FP4 group enqueue failed')
        self.calls+=1
        return self.out
    def bind_previous(self,t):
        if tuple(t.shape)!=self.shape or t.dtype!=torch.float32 or not self.ctx.set_tensor_address('input',t.data_ptr()):raise RuntimeError('Direct inter-group binding failed')
        self.previous=t
        self.inp=None
    def close(self):
        self.ctx=None
        self.engine=None
        self.inp=None
        self.out=None
        self.previous=None

def _build(trt,logger,wrapper,xs,roles,path,engine_path,packed=False):
    import numpy as np
    stats={}
    hooks=[]
    def hook(key):
        def pre(m,args):stats[key]=max(stats.get(key,0.),float(args[0].detach().abs().amax().float()))
        return pre
    for i,block in enumerate(wrapper.blocks):
        for role in roles:hooks.append(block.get_submodule(role).register_forward_pre_hook(hook((i,role))))
    try:refs=[wrapper(x[None]).clone() for x in xs]
    finally:
        for h in hooks:h.remove()
    if any(not bool(y.isfinite().all()) for y in refs):raise RuntimeError('Nonfinite dense group reference')
    weights={(i,r):float(b.get_submodule(r).weight.abs().amax().float()) for i,b in enumerate(wrapper.blocks) for r in roles}
    # Same direct QDQ formulation as validated v0.4.9; QKV combined before export.
    torch.onnx.export(wrapper,(xs[:1],),str(path),input_names=['input'],output_names=['output'],opset_version=18,dynamo=False,do_constant_folding=True)
    builder=trt.Builder(logger)
    net=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser=trt.OnnxParser(net,logger)
    if not parser.parse_from_file(str(path)):raise RuntimeError('Group parser: '+'; '.join(str(parser.get_error(i)) for i in range(min(parser.num_errors,6))))
    mapped=mapped_projections(net,trt,wrapper,roles)
    shared={}
    keep=[]
    packed_bytes=0
    def qdq(t,axis,peak):
        sf=net.add_constant((1,),np.asarray([max(peak/2688.,1e-12)],dtype=np.float32)).get_output(0)
        q=net.add_dynamic_quantize(t,axis,16,trt.DataType.FP4,trt.DataType.FP8)
        if q is None:raise RuntimeError('FP4 QDQ unsupported')
        q.set_input(1,sf)
        s=net.add_dequantize(q.get_output(1),sf,trt.DataType.FLOAT).get_output(0)
        s=net.add_cast(s,trt.DataType.HALF).get_output(0)
        return net.add_dequantize(q.get_output(0),s,trt.DataType.HALF).get_output(0)
    for i,role,l,a,b,axis in mapped:
        key=(i,a.name)
        if key not in shared:
            peak=max(stats[j,r] for j,r,_,aa,_,_ in mapped if j==i and aa.name==a.name)
            shared[key]=qdq(a,len(a.shape)-1,peak*1.25)
        l.set_input(0,shared[key])
        if packed:
            from frontier051 import pack_fp4
            m=wrapper.blocks[i].get_submodule(role)
            w=m.weight if axis==len(b.shape)-1 else m.weight.T
            w=w.reshape(tuple(b.shape))
            raw,sc,g=pack_fp4(w,axis)
            keep.extend((raw,sc))
            packed_bytes+=raw.nbytes+sc.nbytes
            const=net.add_constant(tuple(b.shape),trt.Weights(trt.DataType.FP4,raw.ctypes.data,w.numel()))
            if const is None:raise RuntimeError('RTX FP4 constant unsupported')
            scales=net.add_constant(sc.shape,sc).get_output(0)
            dq=net.add_dequantize(const.get_output(0),scales,trt.DataType.HALF)
            if dq is None:raise RuntimeError('Packed FP4 DQ unsupported')
            l.set_input(1,dq.get_output(0))
        else:l.set_input(1,qdq(b,axis,weights[i,role]))
    cfg=builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,4*1024**3)
    cfg.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    tick=time.perf_counter()
    blob=builder.build_serialized_network(net,cfg)
    elapsed=time.perf_counter()-tick
    if blob is None:raise RuntimeError('Group engine builder returned None')
    # Temporary candidate only; publish atomically after validation.
    engine_path.write_bytes(bytes(blob))
    return refs,dict(build_s=elapsed,quantized_projections=len(mapped),activation_qdq=len(shared),calibration_samples=len(xs),explicit_packed_bytes=packed_bytes)

@torch.inference_mode()
def build_chain(device,trt,logger,source,checkpoint,samples,cache,deadline_s,progress_file,variant="legacy"):
    from frontier051 import PLANS,FoldedBlock
    plan=PLANS.get(variant,dict(groups=GROUPS,fold=False,narrow=False,packed=False))
    if variant!="legacy" and variant not in PLANS:raise ValueError("Unknown chain plan")
    K=load_local('kandinsky_chain_upstream',source)
    data=torch.load(samples,map_location='cpu',weights_only=True)
    core=K.load_transformer(checkpoint,'bfloat16')
    blocks=core.visual_transformer_blocks
    groups=group_ranges(len(blocks),plan["groups"])
    z=data['latents'][:4].to(device)
    ti=torch.tensor([int(data['ti'])],device=device)
    core.visual_embeddings.to(device)
    xs=embed(core,z)
    core.visual_embeddings.cpu()
    cos,sin=core._rope(z.shape[-2]//2,z.shape[-1]//2,device)
    del z
    # Cache identity includes actual calibration input, checkpoint identity and implementation.
    cp=Path(checkpoint)
    files=[cp] if cp.is_file() else sorted(p for p in cp.rglob('*') if p.is_file())
    identity=dict(schema=2,variant=variant,plan=plan,frontier=hashlib.sha256(Path(__file__).with_name("frontier051.py").read_bytes()).hexdigest(),checkpoint=str(cp.resolve()),files=[(str(p.relative_to(cp.parent)),p.stat().st_size,p.stat().st_mtime_ns) for p in files],source=hashlib.sha256(Path(source).read_bytes()).hexdigest(),implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runtime=str(trt.__version__),gpu=torch.cuda.get_device_name(device),capability=torch.cuda.get_device_capability(device),torch=str(torch.__version__),ti=int(data['ti']),calibration=hashlib.sha256(data['latents'][:4].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    dest=Path(cache)/key
    dest.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    runtime=trt.Runtime(logger)
    paths=[]
    rows=[]
    preferred=True
    def progress(completed,active=None):
        destfile=Path(progress_file)
        tmp=destfile.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(completed_blocks=completed,active_range=active,groups=rows,identity=key,elapsed_s=time.monotonic()-start)),encoding='utf-8')
        tmp.replace(destfile)
    progress(0)
    for lo,hi in groups:
        if time.monotonic()-start>float(deadline_s)-15:return dict(status='partial',groups=rows,reason='Build budget exhausted',completed_blocks=lo)
        if shutil.disk_usage(dest).free<5*1024**3:return dict(status='partial',groups=rows,completed_blocks=lo,reason='Less than 5 GiB free for group export')
        row={'range':[lo,hi],'attempts':[]}
        rows.append(row)
        progress(lo,[lo,hi])
        selected=list(blocks[lo:hi])
        original=[]
        for b in selected:
            b.to(device)
            for role in ROLES:b.get_submodule(role).half()
            for name in ('query_norm','key_norm'):getattr(b.self_attention,name).half()
            original.append(b.self_attention)
        success=False
        for fused in ((True,) if plan["fold"] or plan["packed"] else ((True,False) if preferred else (False,))):
            candidate=dest/f'blocks-{lo:02d}-{hi:02d}-{"fused" if fused else "direct"}.engine'
            entry={'fused_qkv':fused,'cache_hit':candidate.is_file()}
            row['attempts'].append(entry)
            progress(lo,[lo,hi])
            eng=None
            wrapper=None
            refs=None
            try:
                if fused:
                    for b,a in zip(selected,original):b.self_attention=FusedAttention(a,K).eval().requires_grad_(False)
                roles=FUSED_ROLES if fused else ROLES
                # Fold only private copies; dense reference remains unmodified upstream arithmetic.
                dense=GroupExport(selected,cos,sin,ti).eval()
                dense_refs=[dense(x[None]).clone() for x in xs] if plan["fold"] or plan["narrow"] else None
                modified=[FoldedBlock(SimpleNamespace(self_attention=FusedAttention(a,K).eval(),feed_forward=copy.deepcopy(b.feed_forward),mod_table=b.mod_table,xattn_bias_table=b.xattn_bias_table),ti,K) for b,a in zip(selected,original)] if plan['fold'] else selected
                wrapper=GroupExport(modified,cos,sin,ti,plan['narrow']).eval()
                # Cached engines are still validated with real fresh samples.
                with tempfile.TemporaryDirectory(prefix='build-',dir=dest) as td:
                    target=Path(td)/'candidate.engine'
                    path=Path(td)/'group.onnx'
                    if candidate.is_file():
                        refs=[wrapper(x[None]).clone() for x in xs]
                        target=candidate
                    else:
                        refs,meta=_build(trt,logger,wrapper,xs,roles,path,target,plan["packed"])
                        entry.update(meta)
                    eng=TokenEngine(trt,runtime,target,xs[:1].shape,device)
                    ys=[eng(x[None]).clone() for x in xs]
                    checks=[compare(torch,r,y) for r,y in zip(dense_refs if dense_refs is not None else refs,ys)]
                    entry["quality_vs_rewritten_dense"]=[compare(torch,r,y) for r,y in zip(refs,ys)]
                    if any(q['relative_rmse']>10 for q in checks):raise RuntimeError('Catastrophic group output divergence')
                    entry['quality_vs_local_dense']=checks
                    entry['timing']=timed(torch,lambda:eng(xs[:1]),device,n=5)
                    ins=eng.engine.create_engine_inspector()
                    ins.execution_context=eng.ctx
                    info=ins.get_engine_information(trt.LayerInformationFormat.JSON)
                    entry['fp4_operand_mentions']=info.count('FP4E2M1')
                    entry['engine_inspector_prefix']=info[:12000]
                    del ins,info
                    if not entry['fp4_operand_mentions']:raise RuntimeError('Engine inspector does not expose FP4 operands')
                    if target!=candidate:target.replace(candidate)
                    entry.update(status='ok',engine_bytes=candidate.stat().st_size,quantized_projections=(hi-lo)*len(roles))
                    paths.append(str(candidate))
                    xs=torch.cat(ys)
                    success=True
                    preferred=fused
                    break
            except Exception as e:entry.update(status='failed',error=f'{type(e).__name__}: {str(e)[:1800]}')
            finally:
                torch.cuda.synchronize(device)
                if eng is not None:eng.close()
                eng=wrapper=refs=None
                dense_refs=modified=dense=None
                for b,a in zip(selected,original):b.self_attention=a
                gc.collect()
                torch.cuda.empty_cache()
        for b in selected:b.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        progress(hi if success else lo)
        if not success:return dict(status='partial',groups=rows,completed_blocks=lo,reason='Both group build paths failed')
        print(f'FP4 chain validated blocks {lo}-{hi}; fused={preferred}',flush=True)
    return dict(status='ok',variant=variant,groups=rows,completed_blocks=50,engine_paths=paths,identity=key,input_shape=list(xs[:1].shape),group_ranges=[list(x) for x in groups],ti=int(data['ti']))

class Chain:
    def __init__(self,K,trt,runtime,checkpoint,manifest,device,ti,latent_shape):
        if manifest['completed_blocks']!=50 or [i for lo,hi in manifest['group_ranges'] for i in range(lo,hi)]!=list(range(50)) or len(manifest['engine_paths'])!=len(manifest['group_ranges']) or int(ti[0])!=manifest['ti']:raise RuntimeError('Incomplete/mismatched native transformer plan')
        self.K=K
        self.ti=ti
        self.core=K.load_transformer(checkpoint,'bfloat16')
        self.core.visual_transformer_blocks=torch.nn.ModuleList()
        self.core.visual_embeddings.to(device)
        self.core.out_layer.to(device)
        self.engines=[]
        self.calls=0
        b,c,h,w=latent_shape
        shape=(b,h//2*(w//2),self.core.dim)
        if list(shape)!=manifest['input_shape']:raise RuntimeError('FP4 chain shape mismatch')
        for path in manifest['engine_paths']:
            e=TokenEngine(trt,runtime,path,shape,device)
            if self.engines:e.bind_previous(self.engines[-1].out)
            self.engines.append(e)
    def __call__(self,z):
        x=embed(self.core,z)
        for e in self.engines:x=e(x)
        self.calls+=1
        return project_out(self.core,self.K,x,z,self.ti)
    def close(self):
        for e in self.engines:e.close()
        self.engines=[]
        self.core=None
