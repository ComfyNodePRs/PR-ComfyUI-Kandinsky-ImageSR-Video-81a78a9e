"""Experimental native NVFP4 activation and surrounding-math optimization.
Only private benchmark replicas are modified, after immutable weights are packed.
"""
import contextlib
import hashlib
import inspect
import textwrap
import ast
import torch
import torch.nn.functional as F
from . import precision

PACKS=200
LIMIT=448.*6.


def fused_scale(x):
    # Single min/max reduction; no full-sized abs tensor. Same finite-input scale.
    lo,hi=torch.aminmax(x)
    return (torch.maximum(lo.abs(),hi.abs()).float()/LIMIT).clamp_min(1e-12)


def compiled_scale(x):
    # Inductor may fuse abs into its reduction, rather than materialize it.
    return precision.scale_for(x,LIMIT)


def compile_pure(fn):
    # Never capture comfy-kitchen native calls or the full model in this process.
    return torch.compile(fn,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})


class ScalePlan:
    def __init__(self,mode,expected=PACKS,margin=1.0):
        self.mode=mode
        self.expected=expected
        self.margin=margin
        self.scales=[]
        self.shapes=[]
        self.index=0
        self.tiles=0
        self.calibrating=mode=='static'
        self.reductions=0
        self.static_calls=0
        self.scale_fn=compile_pure(compiled_scale) if mode=='compiled' else fused_scale if mode=='aminmax' else compiled_scale
    def start(self,*_):
        if self.index:raise RuntimeError('Incomplete scale plan from previous tile')
    def end(self,*_):
        if self.index!=self.expected:raise RuntimeError(f'Activation scale plan expected {self.expected}, got {self.index}')
        self.index=0
        self.tiles+=1
    def scale(self,x):
        i=self.index
        self.index+=1
        if i>=self.expected:raise RuntimeError('Too many activation packs')
        if self.mode!='static':
            self.reductions+=1
            return self.scale_fn(x)
        shape=tuple(x.shape)
        if self.calibrating:
            self.reductions+=1
            s=compiled_scale(x)
            if self.tiles==0:
                self.shapes.append(shape)
                self.scales.append(s.detach().clone())
            else:
                if self.shapes[i]!=shape:raise RuntimeError('Activation order/shape changed during calibration')
                self.scales[i]=torch.maximum(self.scales[i],s.detach())
            return s
        if self.shapes[i]!=shape:raise RuntimeError('Activation order/shape changed after calibration')
        self.static_calls+=1
        return self.scales[i]
    def freeze(self):
        if self.mode!='static' or not self.calibrating or not self.tiles or self.index or len(self.scales)!=self.expected:raise RuntimeError('Incomplete scale calibration')
        self.scales=[(s*self.margin).clamp_min(1e-12) for s in self.scales]
        if not bool(torch.stack(self.scales).isfinite().all()):raise RuntimeError('Nonfinite scale calibration')
        self.calibrating=False
    def telemetry(self):
        return dict(mode=self.mode,expected_packs_per_tile=self.expected,tiles=self.tiles,dynamic_reductions=self.reductions,static_scale_calls=self.static_calls,margin=self.margin,calibrating=self.calibrating)


@contextlib.contextmanager
def activation_scope(replica,mode,margin=1.0,*,fuse=(),expected=PACKS):
    if mode=='dynamic':
        yield None
        return
    nv=replica.backend.nv
    original=nv.pack
    plan=ScalePlan(mode,expected=expected,margin=margin)
    def pack(x):
        x=x.contiguous()
        s=plan.scale(x)
        q,b=nv.quant(x,s)
        if q.dtype!=torch.uint8 or tuple(q.shape)!=(x.shape[0],x.shape[1]//2) or b.dtype!=torch.float8_e4m3fn:raise RuntimeError('Unexpected native packed format')
        return q,s,b
    if fuse:
        from .fused_fp4 import FusedPack
        plan.fused=FusedPack(nv,plan,tuple(fuse))
        nv._frontier_fused=plan.fused
    h1=replica.core.register_forward_pre_hook(plan.start)
    h2=replica.core.register_forward_hook(plan.end)
    ordinary=pack
    nv.pack=(lambda x:plan.fused.pack(x,ordinary)) if fuse else pack
    try:yield plan
    finally:
        nv.pack=original
        h2.remove()
        h1.remove()
        if fuse:del nv._frontier_fused


def norm_mod(x,shift,scale):
    return (F.layer_norm(x.float(),(x.shape[-1],),eps=1e-5)*(scale+1.)+shift).to(x.dtype)


def residual_bias(x,a,gate,bias):
    # Preserve the two BF16 rounding boundaries in upstream block.forward.
    return ((x.float()+gate*a.float()).to(x.dtype).float()+bias).to(x.dtype)


def residual(x,a,gate):return (x.float()+gate*a.float()).to(x.dtype)


def rms_rope(x,w,cos,sin):
    # Preserve the BF16 rounding between RMS normalization and RoPE.
    y=x.float()
    y=(y*torch.rsqrt(y.pow(2).mean(-1,keepdim=True)+torch.finfo(torch.float32).eps)*w.float()).to(x.dtype)
    b,l,h,d=y.shape
    p=y.float().reshape(b,l,h,d//2,2)
    a,b0=p[...,0],p[...,1]
    return torch.stack((cos*a-sin*b0,sin*a+cos*b0),dim=-1).reshape(b,l,h,d).to(torch.bfloat16).to(x.dtype)


def fingerprint(fn):return hashlib.sha256(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0],include_attributes=False).encode()).hexdigest()

# Exact installed block/attention source from v0.4.3 report. Unknown upstream changes fail closed.
BLOCK_HASH='7f6e5711851e37562424e95521c415fa2035923e5c1f405e2370d02b45266438'
ATTN_HASH='91b94844749a526df0ecf84af1ac6826283e74f78ebe8304c9d18c34f89cdfb8'


@contextlib.contextmanager
def compiled_math_scope(replica,ti,enabled,attention_mode="full",token_hw=None,ff_mode="none",sage=None,qkv_observer=None):
    if not enabled:
        yield None
        return
    core=replica.core
    if core.compute_dtype!=torch.bfloat16 or core.residual_dtype!=torch.bfloat16 or (ti.ndim!=1 or not ti.numel() or not bool((ti==ti[0]).all())):raise RuntimeError('Compiled math requires fixed-timestep BF16 transformer')
    blocks=core.visual_transformer_blocks
    for b in blocks:
        if fingerprint(type(b).forward)!=BLOCK_HASH or fingerprint(type(b.self_attention).forward)!=ATTN_HASH:raise RuntimeError('Unrecognized upstream block/attention source')
    nm,rb,rs,rr=map(compile_pure,(norm_mod,residual_bias,residual,rms_rope))
    # Fixed timestep within this experimental session. Cache immutable modulation tables
    # once per block; don't recompute or transfer them for every tile.
    from .frontier052 import ff_blocks,ff_columns,restore_ff
    selected=ff_blocks(ff_mode,len(blocks))
    fused=getattr(replica.backend.nv,"_frontier_fused",None) if hasattr(replica,"backend") else None
    saved=[]
    counts={'blocks':0,'attention':0}
    try:
        for block_index,block in enumerate(blocks):
            m=block.mod_table[ti][:,None,:]
            bias=block.xattn_bias_table[ti][:,None,:]
            d=core.dim
            shift,scale,gate,fs,fc,fg=(m[...,i*d:j*d].contiguous() for i,j in ((0,1),(1,2),(2,3),(6,7),(7,8),(8,9)))
            att=block.self_attention
            cols=ff_columns(token_hw,block_index%2,ti.device) if block_index in selected else None
            def block_forward(x,cos,sin,timestep,cdt,rdt,*,block=block,shift=shift,scale=scale,gate=gate,fs=fs,fc=fc,fg=fg,bias=bias,cols=cols):
                if timestep is not ti or cdt!=torch.bfloat16 or rdt!=torch.bfloat16:raise RuntimeError('Unexpected compiled block timestep/dtype')
                if fused is None and cols is None:
                    h=nm(x,shift,scale)
                    x=rb(x,block.self_attention(h,cos,sin),gate,bias)
                    h=nm(x,fs,fc)
                    out=rs(x,block.feed_forward(h),fg)
                    counts['blocks']+=1
                    return out
                if fused is not None and 'norm' in fused.mode:
                    a=fused.run_linear(lambda q:block.self_attention(q,cos,sin),x,'norm',shift,scale)
                else:a=block.self_attention(nm(x,shift,scale),cos,sin)
                x=rb(x,a,gate,bias)
                src=x.index_select(1,cols[0]) if cols is not None else x
                ff=block.feed_forward
                if fused is not None and 'norm' in fused.mode:h=fused.run_linear(ff.in_layer,src,'norm',fs,fc)
                else:h=ff.in_layer(nm(src,fs,fc))
                if fused is not None and 'gelu' in fused.mode:h=fused.run_linear(ff.out_layer,h,'gelu')
                else:h=ff.out_layer(F.gelu(h))
                if cols is not None:h=restore_ff(h,cols[1],cols[2])
                out=rs(x,h,fg)
                counts['blocks']+=1
                return out
            def att_forward(x,cos,sin,*,att=att,block_index=block_index):
                b,l,_=x.shape
                shape=(b,l,att.heads,att.head_dim)
                q=rr(att.to_query(x).view(shape),att.query_norm.weight,cos,sin)
                k=rr(att.to_key(x).view(shape),att.key_norm.weight,cos,sin)
                v=att.to_value(x).view(shape)
                if qkv_observer is not None and qkv_observer.active:qkv_observer(q,k,v)
                if sage is not None:
                    out=sage(q,k,v)
                elif attention_mode=='full':
                    out=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=att.head_dim**-.5).transpose(1,2)
                else:
                    from .inference_frontier import attention
                    out=attention(q,k,v,token_hw,attention_mode,global_block=block_index%5==0)
                counts['attention']+=1
                return att.out_layer(out.reshape(b,l,-1))
            for obj,fn in ((block,block_forward),(att,att_forward)):
                saved.append((obj,'forward' in obj.__dict__,obj.__dict__.get('forward')))
                obj.forward=fn
        yield counts
    finally:
        for obj,had,fn in reversed(saved):
            if had:obj.forward=fn
            else:del obj.forward


def profile_blocks(replica,z,ti):
    """Timing spans grouped by real dependencies, outside the benchmark.
    Exclusive differences are estimates, not per-kernel measurements.
    """
    events=[]
    handles=[]
    stack={}
    def attach(module,label):
        def pre(_m,_a):
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            stack[id(module)]=e
        def post(_m,_a,_out):
            e=torch.cuda.Event(enable_timing=True)
            e.record()
            events.append((label,stack.pop(id(module)),e))
        handles.extend((module.register_forward_pre_hook(pre),module.register_forward_hook(post)))
    for i,b in enumerate(replica.core.visual_transformer_blocks):
        attach(b,'block')
        attach(b.self_attention,'attention')
        attach(b.feed_forward,'feedforward')
        for n in ('to_query','to_key','to_value','out_layer'):attach(getattr(b.self_attention,n),'attention_linear')
        for n in ('in_layer','out_layer'):attach(getattr(b.feed_forward,n),'ff_linear')
    try:
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        a.record()
        out=replica(replica.core,z,ti)
        b.record()
        b.synchronize()
        if not bool(out.isfinite().all()):raise RuntimeError('Nonfinite transformer profiling output')
        totals={}
        for label,start,end in events:
            row=totals.setdefault(label,{'calls':0,'ms':0.})
            row['calls']+=1
            row['ms']+=start.elapsed_time(end)
        return {'instrumented_tile_ms':a.elapsed_time(b),'nested_spans':totals,'note':'Nested event spans, instrumentation overhead; not additive kernel occupancy.'}
    finally:
        for h in handles:h.remove()
