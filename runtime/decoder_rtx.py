"""Decoder-only export variants; original frozen control is never edited."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .consolidation import PolyphaseUpsample
from .execution import CoreMethod, Unavailable
from .standalone import PlainAttention


class PackedPolyphase(nn.Module):
    """Pack the four already-rounded 2x2 phases into one 3x3 convolution.
    Equal in real arithmetic; dense 3x3 can cost more MACs than four 2x2s.
    """
    def __init__(self, source):
        super().__init__()
        if not isinstance(source, PolyphaseUpsample):
            raise Unavailable('Packed polyphase requires existing validated phases')
        a=source.phases[0]
        c=a.out_channels
        self.conv=nn.Conv2d(a.in_channels,4*c,3,padding=1,bias=a.bias is not None,device=a.weight.device,dtype=a.weight.dtype)
        with torch.no_grad():
            self.conv.weight.zero_()
            for i,phase in enumerate(source.phases):
                y,x=divmod(i,2)
                self.conv.weight[i::4,:,y:y+2,x:x+2].copy_(phase.weight)
                if a.bias is not None:self.conv.bias[i::4].copy_(phase.bias)
        self.requires_grad_(False)
    def forward(self,x,*args,**kwargs):return F.pixel_shuffle(self.conv(x),2)


class FloatIsland(nn.Module):
    """Explicit FP32 island with FP16 boundary; no implicit autocast."""
    def __init__(self,module):
        super().__init__()
        self.module=module.float()
    def forward(self,x,*args,**kwargs):
        return self.module(x.float(),*args,**kwargs).to(x.dtype)


# Every policy keeps the expensive decoder convolutions in FP16. Only the
# low-resolution attention math (or, in fallback policies, its block/norms)
# changes precision. No clipping of activations or silent NaN replacement.
SELECTIVE_POLICIES={
    'half-scaled-scores':('scaled-scores',torch.float32,False),
    'half-bf16-scores':('scores',torch.bfloat16,False),
    'half-fp32-scores':('scores',torch.float32,False),
    'half-bf16-attention-math':('math',torch.bfloat16,False),
    'half-fp32-attention-math':('math',torch.float32,False),
    'half-bf16-attention-block':('block',torch.bfloat16,False),
    'half-bf16-attention-norms':('block',torch.bfloat16,True),
}

class TypedIsland(nn.Module):
    def __init__(self,module,dtype):
        super().__init__()
        self.module=module.to(dtype=dtype)
        self.dtype=dtype
    def forward(self,x,*args,**kwargs):
        return self.module(x.to(self.dtype),*args,**kwargs).to(x.dtype)

class NarrowAttention(nn.Module):
    """FP16 Q/K/V/output projections; explicitly typed attention products.

    Split scaling is algebraically equivalent to scaled dot-product attention.
    Keeping softmax in score precision avoids FP16 logit overflow. Score-only
    mode casts probabilities back to FP16 before the value product. No
    assumption that the runtime will fuse this graph; profile it on the GPU.
    """
    def __init__(self,old,dtype,scope):
        super().__init__()
        self.dtype=dtype
        self.scope=scope
        for key in ('norm','q','k','v','proj_out'):setattr(self,key,getattr(old,key))
        self.scale=float(self.q.out_channels)**-0.25
    def forward(self,x):
        h=self.norm(x)
        b,c,y,z=h.shape
        q=self.q(h).flatten(2).transpose(1,2)
        k=self.k(h).flatten(2)
        v=self.v(h).flatten(2).transpose(1,2)
        if self.scope=='scaled-scores':
            # Power-of-two prescale leaves both GEMMs FP16. Restore the true
            # softmax temperature in FP32. Fixed scale is a diagnostic, not a
            # guarantee against overflow on arbitrary inputs; no clipping.
            logits=((q*(self.scale/16.0)) @ (k*(self.scale/16.0))).float()*256.0
        else:logits=(q.to(self.dtype)*self.scale) @ (k.to(self.dtype)*self.scale)
        probs=logits.softmax(dim=-1)
        if self.scope in ('scores','scaled-scores'):a=probs.to(v.dtype) @ v
        else:a=probs @ v.to(self.dtype)
        a=a.to(x.dtype).transpose(1,2).reshape(b,c,y,z)
        return x+self.proj_out(a)


def selective_half(part,precision):
    scope,dtype,protect_norms=SELECTIVE_POLICIES[precision]
    # Preserve original BF16/FP32 weights for protected islands before casting.
    attns={name:copy.deepcopy(m) for name,m in part.named_modules() if isinstance(m,PlainAttention)}
    if not attns:raise Unavailable('No recognized PlainAttention in decoder')
    norms={name:copy.deepcopy(m) for name,m in part.named_modules() if name and isinstance(m,nn.GroupNorm) and not any(name.startswith(a+'.') for a in attns)} if protect_norms else {}
    part.half()
    islands=[]
    for name,old in attns.items():
        if scope=='block':replace(part,name,TypedIsland(old,dtype))
        else:replace(part,name,NarrowAttention(part.get_submodule(name),dtype,scope))
        islands.append(name+':'+scope+':'+str(dtype))
    for name,old in norms.items():
        replace(part,name,TypedIsland(old,dtype))
        islands.append(name+':norm:'+str(dtype))
    return islands


def parameter_precision(part):
    counts={}
    for p in part.parameters():counts[str(p.dtype)]=counts.get(str(p.dtype),0)+p.numel()
    return counts


def trace_nonfinite(wrapper,example):
    """Only on a failed eager sample; diagnose the first bad leaf, not timed."""
    rows=[]
    hooks=[]
    def record(name):
        def hook(module,inputs,output):
            if isinstance(output,torch.Tensor) and len(rows)<16 and not bool(torch.isfinite(output).all()):
                rows.append(dict(module=name,kind=type(module).__name__,**tensor_status(output)))
        return hook
    try:
        for name,m in wrapper.core.decoder.named_modules():
            if name and (not list(m.children()) or isinstance(m,(NarrowAttention,TypedIsland,PlainAttention))):hooks.append(m.register_forward_hook(record(name)))
        wrapper(example)
    finally:
        for h in hooks:h.remove()
    return rows

def replace(root,name,value):
    parent,_,attr=name.rpartition('.')
    setattr(root.get_submodule(parent) if parent else root,attr,value)


def export_variant(core,architecture,precision,originals):
    wrapper=copy.deepcopy(CoreMethod(core,'decode')).eval()
    for name,original in originals.items():
        if architecture=='original':replace(wrapper.core,name,copy.deepcopy(original))
        elif architecture=='packed':replace(wrapper.core,name,PackedPolyphase(wrapper.core.get_submodule(name)))
        elif architecture!='polyphase':raise ValueError(architecture)
    islands=[]
    if precision in SELECTIVE_POLICIES:
        # Cast everything outside the decoder too (e.g. post_quant_conv),
        # without disturbing preserved higher-precision islands.
        for name,m in wrapper.core.named_children():
            if name!='decoder':m.half()
        for p in wrapper.core.parameters(recurse=False):
            if p.is_floating_point():p.data=p.data.half()
        for name,b in wrapper.core.named_buffers(recurse=False):
            if b.is_floating_point():setattr(wrapper.core,name,b.half())
        islands=selective_half(wrapper.core.decoder,precision)
    elif precision in ('fp16','mixed','mixed-norm'):
        # Capture FP32 islands before half conversion so BF16 weights aren't
        # inadvertently rounded or overflowed through FP16 on the way to FP32.
        part=wrapper.core.decoder
        saved={}
        if precision in ('mixed','mixed-norm'):
            for name,m in part.named_modules():
                if name and (isinstance(m,nn.GroupNorm) or (precision=='mixed' and type(m).__name__ in ('AttnBlock','AttentionBlock','PlainAttention'))) and not any(name.startswith(p+'.') for p in saved):
                    saved[name]=copy.deepcopy(m).float()
        wrapper.half()
        for name,m in saved.items():
            replace(part,name,FloatIsland(m))
            islands.append(name)
        if precision in ('mixed','mixed-norm') and not islands:raise Unavailable('No recognized normalization/attention precision islands')
    return wrapper,islands


def tensor_status(t):
    finite=torch.isfinite(t)
    return dict(shape=list(t.shape),dtype=str(t.dtype),elements=t.numel(),nan=int(torch.isnan(t).sum()),positive_inf=int(torch.isposinf(t).sum()),negative_inf=int(torch.isneginf(t).sum()),finite=int(finite.sum()))
