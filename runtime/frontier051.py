"""Inference-only experimental transformations, isolated from accepted path."""
import torch
import torch.nn.functional as F

PLANS={
    'wide':dict(groups=(25,25),fold=False,narrow=False,packed=False),
    'fold':dict(groups=(10,)*5,fold=True,narrow=False,packed=False),
    'narrow':dict(groups=(10,)*5,fold=False,narrow=True,packed=False),
    'fold-narrow':dict(groups=(10,)*5,fold=True,narrow=True,packed=False),
    'packed':dict(groups=(10,)*5,fold=False,narrow=False,packed=True),
    'packed-fold-narrow':dict(groups=(10,)*5,fold=True,narrow=True,packed=True),
}

def affine_input(linear,scale,shift):
    """Fold fixed pre-linear affine into a new private FP16 linear."""
    w=linear.weight.float()
    bias=w@shift.float()
    if linear.bias is not None:bias=bias+linear.bias.float()
    out=torch.nn.Linear(linear.in_features,linear.out_features,bias=True,device=w.device,dtype=linear.weight.dtype)
    with torch.no_grad():
        out.weight.copy_(w*scale.float()[None,:])
        out.bias.copy_(bias)
    return out

def affine_output(linear,gate,extra=None):
    w=linear.weight.float()
    bias=None if linear.bias is None else linear.bias.float()*gate.float()
    if extra is not None:bias=extra.float() if bias is None else bias+extra.float()
    out=torch.nn.Linear(linear.in_features,linear.out_features,bias=bias is not None,device=w.device,dtype=linear.weight.dtype)
    with torch.no_grad():
        out.weight.copy_(w*gate.float()[:,None])
        if bias is not None:out.bias.copy_(bias)
    return out

class FoldedBlock(torch.nn.Module):
    """Exact algebra before finite precision; private block only, fixed timestep."""
    def __init__(self,b,ti,K):
        super().__init__()
        self.K=K
        self.self_attention=b.self_attention
        self.feed_forward=b.feed_forward
        d=b.mod_table.shape[-1]//9
        m=b.mod_table[ti].reshape(-1)
        if m.numel()!=9*d:raise ValueError('Fold requires exactly one baked timestep')
        a=self.self_attention
        f=self.feed_forward
        a.qkv=affine_input(a.qkv,m[d:2*d]+1,m[:d])
        a.out_layer=affine_output(a.out_layer,m[2*d:3*d],b.xattn_bias_table[ti].reshape(-1))
        f.in_layer=affine_input(f.in_layer,m[7*d:8*d]+1,m[6*d:7*d])
        f.out_layer=affine_output(f.out_layer,m[8*d:])
    def forward(self,x,cos,sin,ti,cdt,rdt):
        x=(x.float()+self.self_attention(self.K._ln32(x).to(cdt),cos,sin).float()).to(rdt)
        return (x.float()+self.feed_forward(self.K._ln32(x).to(cdt)).float()).to(rdt)

def pack_fp4(w,axis):
    """Explicit NVFP4 E2M1 nibbles, E4M3 block scale and FP32 global scale.
    Scale is quantized before selecting E2M1 code; ties round to even code.
    The packed bytes follow original row-major tensor order, not quant axis order.
    """
    if w.shape[axis]%16 or w.numel()%2:raise ValueError('FP4 block alignment')
    g=max(float(w.float().abs().amax())/2688.,1e-12)
    a=w.float().movedim(axis,-1).contiguous()
    shape=a.shape
    b=a.reshape(*shape[:-1],-1,16)
    s=(b.abs().amax(-1)/6/g).clamp(0,448).to(torch.float8_e4m3fn).float()*g
    s=s.clamp_min(2**-24).half().float()
    v=(b/s.clamp_min(1e-30)[...,None]).abs()
    codes=torch.zeros_like(v,dtype=torch.uint8)
    # E2M1 positive levels 0,.5,1,1.5,2,3,4,6; midpoint ties to even.
    for i,mid in enumerate((.25,.75,1.25,1.75,2.5,3.5,5.)):
        codes+=(v>=mid if i%2 else v>mid).to(torch.uint8)
    codes|=(b<0).to(torch.uint8)*8
    codes=codes.reshape(shape).movedim(-1,axis).contiguous().flatten()
    packed=(codes[::2]|(codes[1::2]<<4)).cpu().numpy()
    scale=s.movedim(-1,axis).contiguous().half().cpu().numpy()
    return packed,scale,g

def rank_screens(rows,baseline,limit=2):
    """Numerical metrics advisory. Only finite, completed, measured screens qualify."""
    if baseline<=0:return []
    good=[r for r in rows if r.get('status')=='complete' and r.get('warm_fps_including_preparation',0)>baseline*1.015]
    return sorted(good,key=lambda r:r['warm_fps_including_preparation'],reverse=True)[:limit]

def reduced_positions(canvas,tile):
    from math import ceil
    def axis(length,side):
        if length<side:raise ValueError('Canvas smaller than engine tile')
        if length==side:return [0]
        n=max(2,ceil((length-side)/(side*.95))+1)
        if length<2*side:n=2
        out=[round(j*(length-side)/(n-1)) for j in range(n)]
        if any(b-a>=side for a,b in zip(out,out[1:])):raise ValueError('Insufficient overlap')
        return out
    ys,xs=axis(canvas[0],tile[0]),axis(canvas[1],tile[1])
    return [(r,c,y,x) for r,y in enumerate(ys) for c,x in enumerate(xs)],ys,xs

def detail_reconstruct(neural,source):
    """Frequency residual from the original input plus conservative neural sharpening.
    Inputs NHWC [0,1]; output exact source canvas. No new learned weights."""
    h,w=source.shape[1:3]
    a=neural.movedim(-1,1)
    b=source.movedim(-1,1)
    up=F.interpolate(a,size=(h,w),mode='bicubic',align_corners=False)
    low=F.interpolate(b,size=a.shape[-2:],mode='bicubic',align_corners=False,antialias=True)
    low=F.interpolate(low,size=(h,w),mode='bicubic',align_corners=False)
    # Bound the residual; preserve low-frequency neural color and avoid extreme halos.
    detail=(b-low).clamp(-.08,.08)
    smooth=F.avg_pool2d(F.pad(up,(1,1,1,1),mode='replicate'),3,stride=1)
    # Restore some edge acutance without pretending to synthesize missing 4K detail.
    sharp=(up-smooth).clamp(-.035,.035)*.25
    return (up+detail*.75+sharp).clamp(0,1).movedim(1,-1)
