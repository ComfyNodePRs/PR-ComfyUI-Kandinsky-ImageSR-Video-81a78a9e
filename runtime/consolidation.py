"""Private, experimental geometry, native VAE and packed FFN optimizations."""
import contextlib
import hashlib
import ast
import inspect
import textwrap
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import video as v
from .execution import Unavailable
from .vae_pareto import eligible,timed
from .precision import error_metrics,pad_rows
from .quantized import PackedBackend
from .packed_replica import PackedLinear
from .vae_architecture_benchmark import LowRankConv,NarrowResidual,swapped_conv_scope


def balanced_axis(length,side,count):
    if count==1:
        if length!=side:raise ValueError('Single tile cannot cover axis')
        return [0]
    span=length-side
    # Align interior origins to latent stride when possible; retain exact exterior endpoints.
    pos=[0]+[round(i*span/(count-1)/8)*8 for i in range(1,count-1)]+[span]
    if any(b<=a or b-a>side for a,b in zip(pos,pos[1:])):raise ValueError('Invalid balanced geometry')
    return pos


def balanced_placement(h,w,th,tw,ys,xs):
    return balanced_axis(h,th,len(ys)),balanced_axis(w,tw,len(xs))


def seam_axis(side,positions,i):
    # Raised cosine only in actual shared overlap. Squared taper concentrates weight
    # on the more interior neighbor; normalize the eventual sum across all tiles.
    w=torch.ones(side,dtype=torch.float32)
    if i:
        n=positions[i-1]+side-positions[i]
        if n>0:w[:n]*=torch.sin((torch.arange(n)+.5)*math.pi/(2*n)).square().square()
    if i+1<len(positions):
        n=positions[i]+side-positions[i+1]
        if n>0:w[-n:]*=torch.cos((torch.arange(n)+.5)*math.pi/(2*n)).square().square()
    return w


def seam_window(th,tw,ys,xs,r,c):
    return seam_axis(th,ys,r)[:,None]*seam_axis(tw,xs,c)[None,:]


class PolyphaseUpsample(nn.Module):
    """Equivalent nearest-2x then 3x3 zero-padded convolution in real arithmetic.
    Four native 2x2 low-resolution convolutions, then pixel shuffle. No learned approximation.
    BF16 reduction order can change rounding. Validate actual original module before use.
    """
    def __init__(self,m):
        super().__init__()
        c=getattr(m,'conv',None)
        if type(m).__name__!='Upsample' or not eligible(c) or c.kernel_size!=(3,3):raise Unavailable('Unsupported upsample layout')
        self.phases=nn.ModuleList()
        for py in range(2):
            for px in range(2):
                a=nn.Conv2d(c.in_channels,c.out_channels,2,bias=c.bias is not None,device=c.weight.device,dtype=c.weight.dtype)
                with torch.no_grad():
                    w=torch.zeros_like(a.weight,dtype=torch.float32)
                    for ky in range(3):
                        for kx in range(3):w[:,:,(py+ky-1)//2+1-py,(px+kx-1)//2+1-px]+=c.weight[:,:,ky,kx].float()
                    a.weight.copy_(w.to(c.weight.dtype))
                    if c.bias is not None:a.bias.copy_(c.bias)
                self.phases.append(a.requires_grad_(False))
    def forward(self,x,*args,**kwargs):
        # Comfy decoder forwards auxiliary shape/scale arguments. Only
        # use this replacement after real-activation output equivalence.
        h,w=x.shape[-2:]
        p=F.pad(x,(1,1,1,1))
        out=[]
        for i,a in enumerate(self.phases):
            y,z=divmod(i,2)
            out.append(a(p[:,:,y:y+h+1,z:z+w+1]))
        return F.pixel_shuffle(torch.stack(out,dim=2).flatten(1,2),2)


@contextlib.contextmanager
def module_scope(root,replacements):
    saved=[]
    try:
        for name,new in replacements.items():
            parent,_,attr=name.rpartition('.')
            owner=root.get_submodule(parent) if parent else root
            saved.append((owner,attr,getattr(owner,attr)))
            setattr(owner,attr,new)
        yield
    finally:
        for owner,attr,old in reversed(saved):setattr(owner,attr,old)


def phase_data(s,prepared,phase,holdout=False):
    th,tw=s.tile
    data=[prepared[:1,:th,:tw],prepared[-1:,-th:,-tw:]] if not holdout else [prepared[1:2,:th,-tw:],prepared[2:3,-th:,:tw]]
    if phase=='decode':
        t=s.K.resolve_t(4,s.creativity,s.model.baked)
        ti=torch.tensor([s.K.t_index(t,s.model.baked)],device=s.device,dtype=torch.long)
        scale=s.K.VAE_SCALE
        zs=[s.eager.encode(x).float()*scale for x in data]
        data=[(z-float(t)*s.replica(s.replica.core,z.to(s.device,torch.float32),ti).float().to(z.device))/scale for z in zs]
    return data


class ActivationRank(nn.Module):
    """Output-covariance PCA projection of original convolution; bias kept exact."""
    def __init__(self,m,U):
        super().__init__()
        rank=U.shape[1]
        self.rank=rank
        k=m.kernel_size[0]
        d=m.weight.dtype
        dev=m.weight.device
        self.a=nn.Conv2d(m.in_channels,rank,k,padding=m.padding,bias=False,device=dev,dtype=d)
        self.b=nn.Conv2d(rank,m.out_channels,1,bias=m.bias is not None,device=dev,dtype=d)
        with torch.no_grad():
            self.a.weight.copy_((U.T@m.weight.float().reshape(m.out_channels,-1)).reshape_as(self.a.weight).to(d))
            self.b.weight.copy_(U.reshape_as(self.b.weight).to(d))
            if m.bias is not None:self.b.bias.copy_(m.bias)
        self.requires_grad_(False)
    def forward(self,x):return self.b(self.a(x))


def layer_error(ref,out):
    if ref.shape!=out.shape:raise ValueError('Output shape mismatch')
    # Chunk channels to bound float32 error scratch on expensive spatial stages.
    total=ref.numel()
    ss=ds=ab=dot=bs=0.
    maximum=0.
    for a,b in zip(ref.split(8,1),out.split(8,1)):
        a,b=a.float(),b.float()
        d=b-a
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Nonfinite output')
        ss+=float(a.square().sum())
        bs+=float(b.square().sum())
        ds+=float(d.square().sum())
        ab+=float(d.abs().sum())
        dot+=float((a*b).sum())
        maximum=max(maximum,float(d.abs().max()))
    return dict(relative_rmse=math.sqrt(ds/max(ss,1e-24)),mae=ab/total,max_abs=maximum,reference_rms=math.sqrt(ss/total),cosine=dot/max(math.sqrt(ss*bs),1e-12))


def broad_calibration(s,prepared,phase,known):
    """Prioritize expensive layers incl. high resolution. Fit PCA on two tiles;
    independent held-out tiles drive numerical and measured eager speed selection.
    Return actual modules, not just weight masks. Limit one module replay at a time.
    """
    part=getattr(s.eager.core,'encoder' if phase=='encode' else 'decoder')
    call=getattr(s.eager,phase)
    data=phase_data(s,prepared,phase)
    test=phase_data(s,prepared,phase,True)
    mods={n:m for n,m in part.named_modules() if n and eligible(m) and m.kernel_size==(3,3) and not n.endswith(('conv_in','conv_out')) and m.out_channels>=128}
    stats={}
    hooks=[]
    def observe(n):
        def fn(m,a,y):
            h,w=y.shape[-2:]
            stats[n]={'shape':[h,w],'macs':h*w*m.in_channels*m.out_channels*9,'elements':h*w*max(m.in_channels,m.out_channels)}
        return fn
    try:
        for n,m in mods.items():hooks.append(m.register_forward_hook(observe(n)))
        call(data[0])
    finally:
        for h in hooks:h.remove()
    # Explicit bounded replay: <=64M elements per feature map (128 MiB BF16).
    # Sample high-res and deep stages, with previous accepted layers separately retained.
    ordered=sorted((n for n in stats if stats[n]['elements']<=64_000_000),key=lambda n:-stats[n]['macs'])
    chosen=list(dict.fromkeys(ordered[:10]+[n for n in known if n in ordered]))[:16]
    cov={}
    hooks=[]
    def collect(n):
        def fn(m,a,y):
            h,w=y.shape[-2:]
            step=max(1,math.ceil(math.sqrt(h*w/2048)))
            q=y[0,:,::step,::step].float().reshape(m.out_channels,-1)
            if m.bias is not None:q=q-m.bias.float()[:,None]
            c=q@q.T/max(1,q.shape[1])
            cov[n]=cov.get(n,0)+c
        return fn
    try:
        for n in chosen:hooks.append(mods[n].register_forward_hook(collect(n)))
        for d in data:call(d)
    finally:
        for h in hooks:h.remove()
    result=[]
    selected={}
    gains={}
    for n in chosen:
        m=mods[n]
        v.interrupt()
        _,U=torch.linalg.eigh(cov.pop(n))
        U=U.flip(1).contiguous()
        for method,keep in [('pca',.75),('pca',.5),('weight',known.get(n,.75))]:
            rank=max(16,round(m.out_channels*keep/16)*16)
            if rank>=min(m.in_channels*9,m.out_channels):continue
            r=dict(name=n,method=method,keep=keep,rank=rank,**stats[n],samples=[])
            result.append(r)
            try:
                q=ActivationRank(m,U[:,:rank]) if method=='pca' else LowRankConv(m,keep)
                def probe(mod,args,expected):
                    handle.remove()
                    ref,base=timed(lambda:mod(*args),s.device)
                    out,wall=timed(lambda:q(*args),s.device)
                    r['samples'].append(dict(layer_error(ref,out),reference_ms=base*1000,candidate_ms=wall*1000,speedup=base/max(wall,1e-9)))
                for d in test:
                    handle=m.register_forward_hook(probe)
                    try:call(d)
                    finally:handle.remove()
                threshold=.035 if phase=='encode' else .025
                if len(r['samples'])==2 and all(z['relative_rmse']<=threshold and z['speedup']>1.05 for z in r['samples']):
                    gain=min(z['reference_ms']-z['candidate_ms'] for z in r['samples'])
                    if gain>gains.get(n,0):
                        selected[n]=q
                        gains[n]=gain
                del q
            except Exception as e:
                if v.cancellation(e) or isinstance(e,torch.cuda.OutOfMemoryError):raise
                r['error']=f'{type(e).__name__}: {str(e)[:250]}'
        del U
    return selected,dict(observed_layers=len(stats),selected_layers=list(selected),rows=result,activation_limit=64_000_000,selected_predicted_ms_saved=gains)


def fused_calibration(s,prepared):
    part=s.eager.core.decoder
    data=phase_data(s,prepared,'decode')
    selected={}
    rows=[]
    for name,m in list(part.named_modules()):
        if type(m).__name__!='Upsample':continue
        r={'name':name,'samples':[]}
        rows.append(r)
        try:
            q=PolyphaseUpsample(m)
            def probe(mod,args,expected):
                handle.remove()
                ref,base=timed(lambda:mod(*args),s.device)
                out,wall=timed(lambda:q(*args),s.device)
                r['samples'].append(dict(layer_error(ref,out),reference_ms=base*1000,candidate_ms=wall*1000,speedup=base/max(wall,1e-9)))
            for d in data:
                handle=m.register_forward_hook(probe)
                try:s.eager.decode(d)
                finally:handle.remove()
            if len(r['samples'])==2 and all(z['relative_rmse']<.005 for z in r['samples']):selected[name]=q
        except Exception as e:
            if v.cancellation(e) or isinstance(e,torch.cuda.OutOfMemoryError):raise
            r['error']=f'{type(e).__name__}: {str(e)[:300]}'
    return selected,rows


def hidden_indices(score,keep):
    n=len(score)
    k=max(16,min(n,round(n*keep/128)*128))
    return score.topk(k).indices.sort().values


def raw_packed(backend,x,weights,bias=None):
    shape=x.shape
    flat=x.reshape(-1,shape[-1])
    n=len(flat)
    y=backend.multiply('NVFP4',backend.pack('NVFP4',pad_rows(flat)),weights,bias)
    return y[:n].reshape(*shape[:-1],y.shape[-1])


def packed_tuple(m):return tuple(getattr(m,'packed_'+str(i)) for i in range(3))


def ffn_calibration(s,prepared,deep=False):
    """Actual packed FFN width calibration; no block/token skipping.
    Source weights are read-only CPU tensors; two real held-out tile inputs
    compare native reduced-width FFN to existing NVFP4 FFN. Score on a third tile.
    """
    source=s.model.patcher.model
    core=s.replica.core
    blocks=core.visual_transformer_blocks
    backend=PackedBackend({'NVFP4'},s.device)
    # Verify exact GELU-only FFN contract before reconstructing the narrow pair.
    checked=set()
    scores={}
    hooks=[]
    rows=[]
    for i,b in enumerate(blocks):
        f=b.feed_forward
        fn=type(f).forward
        if fn not in checked:
            tree=ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
            expr=ast.parse('return self.out_layer(F.gelu(self.in_layer(x)))').body[0]
            if len(tree.body)!=1 or ast.dump(tree.body[0],include_attributes=False)!=ast.dump(expr,include_attributes=False):raise Unavailable('Unknown FFN nonlinearity')
            checked.add(fn)
        a=source.visual_transformer_blocks[i].feed_forward
        if any(type(m)!=nn.Linear or m.weight.device.type!='cpu' or m.weight.dtype!=torch.bfloat16 or m.bias is not None for m in (a.in_layer,a.out_layer)):raise Unavailable('Original CPU BF16 FFN weights unavailable')
        if a.in_layer.out_features!=a.out_layer.in_features or a.in_layer.out_features!=f.in_layer.out_features:raise Unavailable('FFN shape mismatch')
        def observe(j,orig):
            def hook(m,args):
                x=args[0].reshape(-1,args[0].shape[-1])
                step=max(1,len(x)//512)
                energy=x[::step].float().square().mean(0).cpu()
                # Bound CPU scratch by processing output rows in chunks.
                norm=torch.zeros_like(energy)
                for chunk in orig.out_layer.weight.detach().split(256,0):norm+=chunk.float().square().sum(0)
                scores[j]=energy*norm
            return hook
        hooks.append((f.out_layer,observe(i,a)))
    def tile(k):
        th,tw=s.tile
        return prepared[k:k+1,:th,:tw] if k==0 else prepared[k:k+1,-th:,-tw:]
    handles=[]
    try:
        for m,fn in hooks:handles.append(m.register_forward_pre_hook(fn))
        s.patch(tile(0))
    finally:
        for h in handles:h.remove()
    if len(scores)!=len(blocks):raise Unavailable('Incomplete FFN sensitivity score capture')
    order=sorted(scores,key=lambda j:float(scores[j].sort().values[:max(1,len(scores[j])//5)].sum()/scores[j].sum().clamp_min(1e-12)))[:16]
    probed_order=list(order)
    # Repack real reduced matrices; keep both native GEMMs and exact GELU.
    selected={}
    gain={}
    report_scores=[]
    def build(i,keep):
        a=source.visual_transformer_blocks[i].feed_forward
        idx=hidden_indices(scores[i],keep)
        n=len(idx)
        d=a.in_layer.in_features
        wi=a.in_layer.weight.detach()[idx].contiguous().to(s.device)
        wo=a.out_layer.weight.detach()[:,idx].contiguous().to(s.device)
        pi=backend.pack('NVFP4',wi)
        po=backend.pack('NVFP4',wo)
        del wi,wo
        return idx,pi,po,d,n
    for i in ([] if deep else order):
        v.interrupt()
        f=blocks[i].feed_forward
        old_i,old_o=packed_tuple(f.in_layer),packed_tuple(f.out_layer)
        for keep in (.90,.80):
            idx,pi,po,d,n=build(i,keep)
            r=dict(block=i,keep=keep,original_width=len(scores[i]),new_width=n,samples=[],proxy_discarded_energy=float((scores[i].sum()-scores[i][idx].sum())/scores[i].sum().clamp_min(1e-12)))
            rows.append(r)
            def replay(x,wi,wo):return raw_packed(backend,F.gelu(raw_packed(backend,x,wi)),wo)
            def probe(m,args,expected):
                x=args[0]
                ref,base=timed(lambda:replay(x,old_i,old_o),s.device)
                out,wall=timed(lambda:replay(x,pi,po),s.device)
                r['samples'].append(dict(error_metrics(expected,out),reference_replay=error_metrics(expected,ref),reference_ms=base*1000,candidate_ms=wall*1000,speedup=base/max(wall,1e-9)))
            handle=f.register_forward_hook(probe)
            try:
                for k in (1,2):s.patch(tile(k))
                if len(r['samples'])==2 and all(z['relative_rmse']<=.08 and z['reference_replay']['relative_rmse']<.005 and z['speedup']>1.05 for z in r['samples']):
                    saving=min(z['reference_ms']-z['candidate_ms'] for z in r['samples'])
                    if saving>gain.get(i,0):
                        selected[i]=keep
                        gain[i]=saving
            except Exception as e:
                if v.cancellation(e) or isinstance(e,torch.cuda.OutOfMemoryError):raise
                r['error']=f'{type(e).__name__}: {str(e)[:300]}'
            finally:handle.remove()
            del pi,po
    # Conservative: top half of qualifying blocks by measured saving. Expanded: all.
    order=sorted(selected,key=lambda i:-gain[i])
    policies=[]
    for count in (max(1,len(order)//2),len(order)):
        pol={i:selected[i] for i in order[:count]}
        if pol and pol not in policies:policies.append(pol)
    if deep:
        policies=[{i:k for i in range(len(blocks))} for k in (.75,.5,.25)]
    def materialize(pol):
        replacements={}
        for i,keep in pol.items():
            _,pi,po,d,n=build(i,keep)
            prefix=f'visual_transformer_blocks.{i}.feed_forward.'
            # Lightweight descriptors are sufficient: no dense weights retained on GPU.
            from types import SimpleNamespace
            replacements[prefix+'in_layer']=PackedLinear(SimpleNamespace(in_features=d,out_features=n,bias=None),pi,s.replica.controller,backend,prefix+'in_layer',s.device)
            replacements[prefix+'out_layer']=PackedLinear(SimpleNamespace(in_features=n,out_features=d,bias=None),po,s.replica.controller,backend,prefix+'out_layer',s.device)
        return replacements
    return policies,materialize,dict(rows=rows,scored_blocks=len(scores),probed_blocks=[] if deep else probed_order,qualifying=selected,predicted_ms_saved=gain,note=('Forced width budgets on all blocks, activation-energy ranking on one real tile; no local error gate or retraining.' if deep else 'Energy proxy ranks 16 blocks; real held-out packed FFN replay on two tiles; all 300 native linear calls remain.'))
