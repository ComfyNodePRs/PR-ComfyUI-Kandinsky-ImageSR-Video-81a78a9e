"""Selective actual CUDA low-bit convolutions via bounded im2col + packed GEMM.
No fake quantization used as acceleration. Only ordinary private VAE Conv2d layers.
"""
import contextlib
import time
from collections import Counter
import torch
import torch.nn.functional as F
from .quantized import PackedBackend
from .precision import pad_rows,packed_bytes,error_metrics
from . import video as v


def eligible(m):
    return type(m) is torch.nn.Conv2d and m.groups==1 and m.stride==(1,1) and m.dilation==(1,1) and m.padding_mode=='zeros' and m.kernel_size in ((1,1),(3,3)) and tuple(m.padding)==tuple(k//2 for k in m.kernel_size) and m.in_channels%16==0 and m.out_channels%16==0


class PackedConv(torch.nn.Module):
    def __init__(self,m,mode,backend,max_rows=8192):
        super().__init__()
        if not eligible(m):raise ValueError('Unsupported convolution layout')
        self.mode=mode
        self.backend=backend
        self.kernel=m.kernel_size[0]
        self.pad=m.padding[0]
        self.c=m.in_channels
        self.n=m.out_channels
        self.max_rows=max_rows
        self.packed=backend.pack(mode,m.weight.detach().reshape(self.n,-1).to(torch.bfloat16).contiguous())
        self.bias=None if m.bias is None else m.bias.detach().to(torch.bfloat16)
        self.calls=0
        self.gemms=0
    def forward(self,x):
        B,C,H,W=x.shape
        if C!=self.c or B!=1:raise ValueError('Packed conv needs singleton matching channel count')
        fmt=torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        dtype=x.dtype
        x=x.to(torch.bfloat16)
        p=F.pad(x,(self.pad,)*4) if self.pad else x
        out=torch.empty((B,self.n,H,W),device=x.device,dtype=torch.bfloat16,memory_format=fmt)
        rows=max(1,self.max_rows//W)
        for y in range(0,H,rows):
            end=min(H,y+rows)
            strip=p[:,:,y:end+2*self.pad,:]
            if self.kernel==1:mat=strip.permute(0,2,3,1).reshape(-1,C).contiguous()
            else:mat=F.unfold(strip,kernel_size=self.kernel).transpose(1,2).reshape(-1,C*self.kernel**2).contiguous()
            m=len(mat)
            a=self.backend.pack(self.mode,pad_rows(mat))
            z=self.backend.multiply(self.mode,a,self.packed,self.bias)
            if z.shape!=(m+(-m)%16,self.n) or z.dtype!=torch.bfloat16:raise RuntimeError('Unexpected packed convolution GEMM')
            out[:,:,y:end,:]=z[:m].reshape(B,end-y,W,self.n).permute(0,3,1,2)
            self.gemms+=1
        self.calls+=1
        return out.to(dtype)


def timed(fn,device,reps=2):
    vals=[]
    out=None
    for _ in range(reps+1):
        v.interrupt()
        v.sync(device)
        t=time.perf_counter()
        out=fn()
        v.sync(device)
        vals.append(time.perf_counter()-t)
    return out,sum(vals[1:])/reps


def calibrate(s,prepared,phase,max_layers=6):
    """Rank eligible convs by real tile MACs, then probe two distinct tile activations.
    Coarse feature maps only to bound explicit lowering scratch. Every format runs native GEMM.
    """
    core=s.eager.core
    part=getattr(core,'encoder' if phase=='encode' else 'decoder')
    mods={n:m for n,m in part.named_modules() if eligible(m)}
    shapes={}
    hooks=[]
    th,tw=s.tile
    data=[prepared[0:1,:th,:tw],prepared[-1:,-th:,-tw:]]
    if phase=='decode':
        t=s.K.resolve_t(4,s.creativity,s.model.baked)
        ti=torch.tensor([s.K.t_index(t,s.model.baked)],device=s.device,dtype=torch.long)
        scale=s.K.VAE_SCALE
        zs=[s.eager.encode(x).float()*scale for x in data]
        data=[(z-float(t)*s.replica(s.replica.core,z.to(s.device,torch.float32),ti).float().to(z.device))/scale for z in zs]
    call=s.eager.encode if phase=='encode' else s.eager.decode
    def observe(n):
        def hook(m,args):
            _,c,h,w=args[0].shape
            shapes[n]=(h,w,h*w*c*m.out_channels*m.kernel_size[0]**2)
        return hook
    try:
        for n,m in mods.items():hooks.append(m.register_forward_pre_hook(observe(n)))
        call(data[0])
    finally:
        for h in hooks:h.remove()
    # Compare substantial low-resolution convolutions, bounded im2col chunks.
    chosen=sorted((n for n,(h,w,mac) in shapes.items() if h*w<=32768),key=lambda n:-shapes[n][2])[:max_layers]
    rows={n:{'name':n,'shape':list(shapes[n][:2]),'macs':shapes[n][2],'samples':[]} for n in chosen}
    backend=None
    errors={}
    for mode in ('FP8','NVFP4'):
        try:
            backend=PackedBackend({mode},s.device)
        except Exception as e:
            errors[mode]=str(e)[:300]
            continue
        # Probe each layer on two independent real activations without storing full feature maps.
        def probe(n):
            def hook(m,args,expected):
                v.interrupt()
                x=args[0]
                r={'format':mode}
                try:
                    q=PackedConv(m,mode,backend)
                    ref,base=timed(lambda:m._conv_forward(x,m.weight,m.bias),s.device)
                    out,wall=timed(lambda:q(x).to(x.dtype),s.device)
                    r.update(error_metrics(ref,out),reference_ms=base*1000,packed_ms=wall*1000,speedup=base/max(wall,1e-9),packed_weight_bytes=packed_bytes(q.packed),gemms=q.gemms,reference_replay_mae=float((ref.float()-expected.float()).abs().mean()))
                except Exception as e:
                    if v.cancellation(e):raise
                    r.update(error=f'{type(e).__name__}: {str(e)[:350]}')
                rows[n]['samples'].append(r)
            return hook
        hooks=[]
        try:
            for n in chosen:hooks.append(mods[n].register_forward_hook(probe(n)))
            for x in data:call(x)
        finally:
            for h in hooks:h.remove()
    return {'phase':phase,'eligible_layers':len(mods),'observed_layers':len(shapes),'rows':list(rows.values()),'backend_errors':errors,'note':'Native explicit FP8/NVFP4 GEMM with full activation lowering/packing/cast overhead; no compiler, coarse feature maps only.'}


def choose_policy(report,aggressive=False):
    selected={}
    for row in report['rows']:
        options=[]
        for mode,threshold in [('FP8',.025 if not aggressive else .045),('NVFP4',.045 if not aggressive else .08)]:
            rs=[r for r in row['samples'] if r['format']==mode]
            if len(rs)==2 and all('error' not in r and r['relative_rmse']<=threshold and r['reference_replay_mae']<=.002 and r['speedup']>1.10 for r in rs):options.append((min(r['speedup'] for r in rs),mode))
        if options:selected[row['name']]=max(options)[1]
    return selected


@contextlib.contextmanager
def packed_scope(core,policies,device):
    saved=[]
    quant={}
    backends={}
    try:
        for phase,policy in policies.items():
            part=getattr(core,'encoder' if phase=='encode' else 'decoder')
            for name,mode in policy.items():
                if mode not in backends:backends[mode]=PackedBackend({mode},device)
                orig=part.get_submodule(name)
                parent,_,attr=name.rpartition('.')
                owner=part.get_submodule(parent) if parent else part
                q=PackedConv(orig,mode,backends[mode])
                saved.append((owner,attr,orig))
                setattr(owner,attr,q)
                quant[phase+'.'+name]=q
        yield quant
    finally:
        for owner,attr,m in reversed(saved):setattr(owner,attr,m)
