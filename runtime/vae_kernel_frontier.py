"""Real 3x3 VAE implicit-GEMM microbench. Does not replace TRT engine layers.
Capture one expensive spatial layer per phase with bounded temporary storage.
"""
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import json

@torch.inference_mode()
def capture(wrapper,sample,phase,path,stride_one=False):
    best=None
    score=0
    handles=[]
    def pre(name):
        def hook(m,args):
            nonlocal best,score
            x=args[0].detach()
            w=m.weight.detach()
            if x.ndim!=4 or x.shape[0]!=1 or x.dtype not in (torch.float16,torch.bfloat16) or w.dtype!=x.dtype or x.numel()*x.element_size()>128*1024**2:return
            cost=x.shape[2]*x.shape[3]*w.shape[0]*w.shape[1]*9/(m.stride[0]*m.stride[1])
            if cost<=score:return
            best=dict(name=name,input=x.cpu().contiguous(),weight=w.cpu().contiguous(),bias=None if m.bias is None else m.bias.detach().cpu().contiguous(),stride=tuple(m.stride),padding=tuple(m.padding),dilation=tuple(m.dilation),groups=m.groups)
            score=cost
        return hook
    try:
        for n,m in wrapper.named_modules():
            if isinstance(m,nn.Conv2d) and (not stride_one or m.stride==(1,1)) and m.kernel_size==(3,3) and m.groups==1 and m.dilation==(1,1) and m.in_channels%16==0 and m.out_channels%16==0 and m.padding_mode=='zeros' and isinstance(m.padding,tuple):handles.append(m.register_forward_pre_hook(pre(n)))
        wrapper(sample)
    finally:
        for h in handles:h.remove()
    if best is None:raise RuntimeError('No eligible actual VAE 3x3 layer')
    p=Path(path)
    tmp=p.with_suffix('.tmp')
    torch.save(best,tmp)
    tmp.replace(p)
    return dict(phase=phase,name=best['name'],input_shape=list(best['input'].shape),weight_shape=list(best['weight'].shape),estimated_macs=score)

@torch.inference_mode()
def probe(device,path,mode):
    from native_probe import timed
    d=torch.load(path,map_location='cpu',weights_only=True)
    x=d['input'].to(device)
    w=d['weight'].to(device)
    b=None if d['bias'] is None else d['bias'].to(device)
    kw={k:d[k] for k in ('stride','padding','dilation','groups')}
    ref=F.conv2d(x,w,b,**kw)
    xl=x.contiguous(memory_format=torch.channels_last)
    wl=w.contiguous(memory_format=torch.channels_last)
    row=dict(name=d['name'],input_shape=list(x.shape),weight_shape=list(w.shape),dtype=str(x.dtype),mode=mode,base_nchw=timed(torch,lambda:F.conv2d(x,w,b,**kw),device,n=5),base_channels_last=timed(torch,lambda:F.conv2d(xl,wl,b,**kw),device,n=5))
    if mode=='cudnn':
        # Same resident layout and precision, let cuDNN benchmark alternative tactics.
        with torch.backends.cudnn.flags(enabled=True,benchmark=True,deterministic=False,allow_tf32=True):
            fn=lambda:F.conv2d(xl,wl,b,**kw)
            y=fn()
            row['candidate']=timed(torch,fn,device,n=5)
    else:
        from native_kernels057 import conv3
        a=x.permute(0,2,3,1).contiguous()
        ww=w.permute(0,2,3,1).contiguous()
        cfg={'triton64':(64,64,32),'triton32':(32,64,64)}[mode]
        fn=lambda:conv3(a,ww,b,d['stride'],d['padding'],cfg).permute(0,3,1,2)
        y=fn()
        row['candidate']=timed(torch,fn,device,n=5)
        row['with_input_output_reformat']=timed(torch,lambda:conv3(x.permute(0,2,3,1).contiguous(),ww,b,d['stride'],d['padding'],cfg).permute(0,3,1,2).contiguous(),device,n=5)
    if y.shape!=ref.shape or not bool(torch.isfinite(y).all()):raise RuntimeError('Invalid convolution output')
    ss=ds=0.
    for a,z in zip(y.split(8,1),ref.split(8,1)):
        a=a.float()
        z=z.float()
        ss+=float(z.square().sum())
        ds+=float((a-z).square().sum())
    row['relative_rmse']=(ds/max(ss,1e-12))**.5
    if row['relative_rmse']>.015:raise RuntimeError('Convolution equivalent arithmetic parity failed '+str(row['relative_rmse']))
    row['status']='ok'
    return row
