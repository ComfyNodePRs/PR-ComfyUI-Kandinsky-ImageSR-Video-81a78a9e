"""Full-neural spatial alternatives. All transformer blocks and tokens execute.
Windowed attention changes context; the latent atlas shares VAE computation only.
No original managed model or checkpoint is modified.
"""
import contextlib
import inspect
import time
from collections import defaultdict, Counter
import torch
import torch.nn.functional as F
from .quantized import verify_shared_attention
from . import video as vutil
from .pareto import memory_snapshot
from .spatial import explicit_tile_plan


def partitions(n, side, shift):
    if n<1 or side<1 or not 0<=shift<side:raise ValueError('Invalid window geometry')
    cuts=[0]+list(range(side-shift,n,side))+[n]
    return [(a,b) for a,b in zip(cuts,cuts[1:]) if b>a]


def window_groups(h,w,side,shift,device):
    """Disjoint rectangular windows, grouped by size. No cyclic wrap or dense mask."""
    by_size=defaultdict(list)
    for y0,y1 in partitions(h,side,shift):
        for x0,x1 in partitions(w,side,shift):
            by_size[(y1-y0)*(x1-x0)].append([y*w+x for y in range(y0,y1) for x in range(x0,x1)])
    return [torch.tensor(rows,device=device,dtype=torch.long) for rows in by_size.values()]


def window_attention(q,k,val,groups,scale,sdpa=F.scaled_dot_product_attention):
    # B,L,heads,D. Each size class uses a real batched SDPA on its smaller sequences.
    b,l,heads,d=q.shape
    out=torch.empty_like(q)
    for idx in groups:
        g,n=idx.shape
        flat=idx.flatten()
        def pack(x):return x.index_select(1,flat).reshape(b*g,n,heads,d).transpose(1,2).contiguous()
        a=sdpa(pack(q),pack(k),pack(val),scale=scale)
        out.index_copy_(1,flat,a.transpose(1,2).reshape(b,g*n,heads,d))
    return out


class LocalAttention:
    def __init__(self,replica,tile,side=32,global_every=2):
        self.replica=replica
        self.h,self.w=[d//16 for d in tile]
        self.side=side
        self.global_every=global_every
        self.counts=Counter()
        self.groups={}
        self.saved=[]
    @contextlib.contextmanager
    def scope(self):
        core=self.replica.core
        verify_shared_attention(core)
        module=inspect.getmodule(type(core))
        blocks=core.visual_transformer_blocks
        if len(blocks)!=50:raise ValueError('Expected calibrated 50 blocks')
        if not all(callable(getattr(module,n,None)) for n in ('_rms32','_rope')):raise ValueError('Unrecognized upstream attention helpers')
        def make(a,shift):
            def forward(x,cos,sin):
                b,l,_=x.shape
                shape=(b,l,a.heads,a.head_dim)
                cdt=x.dtype
                if l!=self.h*self.w:raise RuntimeError('Unexpected token grid')
                q=module._rms32(a.to_query(x).view(shape),a.query_norm.weight).to(cdt)
                k=module._rms32(a.to_key(x).view(shape),a.key_norm.weight).to(cdt)
                val=a.to_value(x).view(shape)
                q=module._rope(q,cos,sin).to(torch.bfloat16).to(cdt)
                k=module._rope(k,cos,sin).to(torch.bfloat16).to(cdt)
                key=(shift,x.device)
                if key not in self.groups:self.groups[key]=window_groups(self.h,self.w,self.side,shift,x.device)
                groups=self.groups[key]
                o=window_attention(q,k,val,groups,a.head_dim**-0.5)
                self.counts['window_block_calls']+=1
                self.counts['local_token_pairs']+=sum(g.numel()*g.shape[1] for g in groups)
                self.counts['dense_equivalent_pairs']+=l*l
                return a.out_layer(o.reshape(b,l,-1))
            return forward
        try:
            sparse=0
            for i,block in enumerate(blocks):
                # Keep first/last blocks global as well as regular global anchors.
                if i in (0,len(blocks)-1) or (i+1)%self.global_every==0:continue
                a=block.self_attention
                self.saved.append(a)
                a.forward=make(a,(sparse%2)*(self.side//2))
                sparse+=1
            self.sparse_blocks=sparse
            yield self
        finally:
            for a in self.saved:del a.forward
            self.saved.clear()
            self.groups.clear()
    def __call__(self,core,z,ti):return self.replica(core,z,ti)
    def telemetry(self):
        return dict(self.counts,window_side_tokens=self.side,global_every=self.global_every,window_blocks=self.sparse_blocks,global_blocks=50-self.sparse_blocks)


def atlas_plan(h,w,tile,halo):
    th,tw=tile
    ch,cw=th-2*halo,tw-2*halo
    if min(ch,cw)<=0 or any(n%8 for n in (h,w,th,tw,halo)):raise ValueError('Atlas needs positive stride-8 aligned geometry')
    return [(y,x,min(ch,h-y),min(cw,w-x)) for y in range(0,h,ch) for x in range(0,w,cw)]


def atlas_apply(x,tile,halo,fn,*,encode,interrupt=lambda:None):
    """x NCHW CPU. Fixed-size context tiles, stitch only central core. No full-frame GPU VAE.
    Encode returns latent atlas; decode returns pixel atlas. Every core pixel computed once.
    """
    unit=1 if encode else 8
    out_unit=8 if encode else 1
    H,W=[s*unit for s in x.shape[-2:]]
    plan=atlas_plan(H,W,tile,halo)
    th,tw=tile
    result=None
    fmt=torch.contiguous_format
    for y,z,h,w in plan:
        interrupt()
        a,b=(y-halo)//unit,(z-halo)//unit
        hh,ww=th//unit,tw//unit
        crop=x[:,:,max(0,a):min(x.shape[-2],a+hh),max(0,b):min(x.shape[-1],b+ww)]
        crop=F.pad(crop,(max(0,-b),max(0,b+ww-x.shape[-1]),max(0,-a),max(0,a+hh-x.shape[-2])),mode='replicate')
        if not encode and x.is_contiguous(memory_format=torch.channels_last):crop=crop.contiguous(memory_format=torch.channels_last)
        out=fn(crop)
        expected=(th//out_unit,tw//out_unit)
        if tuple(out.shape[-2:])!=expected:raise RuntimeError('Atlas transform shape mismatch')
        if result is None:
            fmt=torch.channels_last if out.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
            result=torch.empty((1,out.shape[1],H//out_unit,W//out_unit),dtype=out.dtype,device='cpu',memory_format=fmt)
        k=halo//out_unit
        result[:,:,y//out_unit:(y+h)//out_unit,z//out_unit:(z+w)//out_unit]=out.cpu()[:,:,k:k+h//out_unit,k:k+w//out_unit]
    return result,len(plan)


def atlas_frame(s,x,share_encode,share_decode,halo=32):
    """Fresh full-frame neural transformer tiles; selectively share VAE latents spatially.
    Uses original fixed tile shape, not a full-frame quadratic VAE pass.
    """
    H,W=x.shape[1:3]
    th,tw,_,_,ph,pw,ys,xs=explicit_tile_plan(s.K,H,W,1,s.tile,s.overlap)
    if (H,W)!=(ph,pw) or any(n%8 for n in (*ys,*xs,H,W)):raise ValueError('Atlas transformer positions must align to latent grid')
    t=s.K.resolve_t(4,s.creativity,s.model.baked)
    ti=torch.tensor([s.K.t_index(t,s.model.baked)],device=s.device,dtype=torch.long)
    v=s.proxy
    scale=s.K.VAE_SCALE
    stage=defaultdict(float)
    calls=Counter()
    start=time.perf_counter()
    def measure(name,fn):
        tick=time.perf_counter()
        out=fn()
        stage[name]+=time.perf_counter()-tick
        return out
    def enc(px):
        calls['encode']+=1
        return (v.encode(px.movedim(1,-1).contiguous()).float()*scale).cpu()
    def dec(z):
        calls['decode']+=1
        return v.decode(z/scale).cpu().float().clamp(0,1).movedim(-1,1)
    source=x.cpu().float().movedim(-1,1)
    atlas=None
    if share_encode:atlas,_=measure('vae_encode',lambda:atlas_apply(source,(th,tw),halo,enc,encode=True,interrupt=vutil.interrupt))
    acc=None
    weight=None
    positions=[]
    latents=[]
    # Keep phase ordering and each tile's original context except explicitly shared stages.
    for r,y in enumerate(ys):
        for c,z in enumerate(xs):
            vutil.interrupt()
            positions.append((r,c,y,z))
            if atlas is None:latent=measure('vae_encode',lambda:enc(source[:,:,y:y+th,z:z+tw]))
            else:
                latent=atlas[:,:,y//8:(y+th)//8,z//8:(z+tw)//8].contiguous(memory_format=torch.channels_last if atlas.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format)
            latents.append(latent)
    mem=memory_snapshot(s.device)
    required=inspect.getmodule(type(s.upstream)).STEP_MEMORY
    if mem is not None and mem['device_free_bytes']+max(0,mem['reserved_bytes']-mem['allocated_bytes'])<required:raise RuntimeError('Atlas transformer scratch-memory gate rejected')
    for i,z in enumerate(latents):
        vutil.interrupt()
        vel=measure('transformer',lambda:s.replica(s.replica.core,z.to(s.device,torch.float32),ti).float().cpu())
        latents[i]=z-float(t)*vel
        calls['transformer']+=1
    if share_decode:
        fmt=torch.channels_last if latents[0].is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        acc=torch.zeros((1,16,H//8,W//8)).contiguous(memory_format=fmt)
        weight=torch.zeros(1,1,H//8,W//8)
        for z,(r,c,y,x0) in zip(latents,positions):
            win=s.K.window(th//8,tw//8,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1)[None,None]
            sl=(slice(None),slice(None),slice(y//8,(y+th)//8),slice(x0//8,(x0+tw)//8))
            acc[sl]+=z*win
            weight[sl]+=win
        if weight.min()<=0:raise RuntimeError('Uncovered latent atlas pixel')
        corrected=acc/weight.clamp_min(1e-6)
        out,_=measure('vae_decode',lambda:atlas_apply(corrected,(th,tw),halo,dec,encode=False,interrupt=vutil.interrupt))
        out=out.movedim(1,-1)
    else:
        acc=torch.zeros(1,3,H,W)
        weight=torch.zeros(1,1,H,W)
        for z,(r,c,y,x0) in zip(latents,positions):
            vutil.interrupt()
            out=measure('vae_decode',lambda:dec(z))
            win=s.K.window(th,tw,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1)[None,None]
            sl=(slice(None),slice(None),slice(y,y+th),slice(x0,x0+tw))
            acc[sl]+=out*win
            weight[sl]+=win
        if weight.min()<=0:raise RuntimeError('Uncovered pixel')
        out=(acc/weight.clamp_min(1e-6)).movedim(1,-1)
    return out,dict(calls,stage_host_wall_s=dict(stage),wall_s=time.perf_counter()-start,halo_pixels=halo,tiles=len(positions))
