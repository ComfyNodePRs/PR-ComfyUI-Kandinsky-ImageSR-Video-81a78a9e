"""Training-free E4M3 VAE rescue. Explicit coverage, independently emulated Q/DQ.
The old all-convolution graph produced catastrophic error (not ordinary rounding).
Never change the frozen FP16/BF16 control or original checkpoint.
"""
import math
import torch

POLICIES=('resample-one','resample','spatial','broad','spatial-early','spatial-late','spatial-tight','spatial-equalized')

def selected(name,shape,policy):
    if policy=='all':return True  # legacy diagnostic only
    if policy not in POLICIES:raise ValueError('Unknown FP8 coverage '+str(policy))
    if policy=='resample-one':return '.up.1.upsample.conv.weight' in name or '.down.0.downsample.conv.weight' in name
    if policy=='resample':return 'sample.conv.weight' in name
    if any(s in name for s in ('.attn_','.conv_in.','.conv_out.','shortcut','nin_shortcut')):return False
    if policy.startswith('spatial'):
        if tuple(shape[-2:])!=(3,3):return False
        if policy=='spatial-early':return any(t in name for t in ('.down.0.','.down.1.'))
        if policy=='spatial-late':return any(t in name for t in ('.down.2.','.down.3.','.mid.'))
        return True
    return True

def scale_for(peak,margin=1.,power2=True):
    if not math.isfinite(float(peak)) or peak<0:raise ValueError('Invalid FP8 peak')
    s=max(float(peak)*margin/448.,2**-24)
    if power2:s=2.**math.ceil(math.log2(s))
    # The actual stored scale must be used in the independent reference.
    return float(torch.tensor(s,dtype=torch.float16))

def fp8_round(x,scale):
    z=(x.float()/scale).clamp(-448.,448.).to(torch.float8_e4m3fn)
    return z,(z.float()*scale).to(x.dtype)

def equalization_factors(peaks,weight):
    # Diagonal input-channel rescaling: x/s and W*s leaves the Conv invariant.
    # Use bounded powers of two to avoid introducing unnecessary rounding.
    p=torch.as_tensor(peaks,dtype=torch.float32,device=weight.device).clamp_min(1e-8)
    w=weight.float().abs().amax((0,2,3)).clamp_min(1e-8)
    f=(p/w).sqrt()
    f=f/f.log().mean().exp()
    return (2.**f.log2().round()).clamp(.25,4.)


def calibration(wrapper,samples,capture=None,*,equalize=False):
    stats={}
    channels={}
    handles=[]
    def hook(name):
        def pre(m,args):
            t=args[0].detach()
            r=t.abs().amax().float()
            stats[name]=torch.maximum(stats[name],r) if name in stats else r
            if equalize and selected(name,m.weight.shape,'spatial-equalized'):
                p=t.abs().amax((0,2,3)).float()
                channels[name]=torch.maximum(channels[name],p) if name in channels else p
            if capture is not None and capture.get('name')==name and 'input' not in capture:
                # Actual intermediate activations, cropped for the isolated numerical probe.
                capture.update(input=t[:1,:,:64,:64].contiguous().cpu(),weight=m.weight.detach().cpu().contiguous(),bias=None if m.bias is None else m.bias.detach().cpu().contiguous(),stride=tuple(m.stride),padding=tuple(m.padding),dilation=tuple(m.dilation),groups=m.groups)
        return pre
    for name,m in wrapper.named_modules():
        if isinstance(m,torch.nn.Conv2d) and m.weight.dtype==torch.float16 and m.groups==1:
            handles.append(m.register_forward_pre_hook(hook(name+'.weight')))
    try:
        with torch.inference_mode():
            for x in samples:wrapper(x.half())
        return {k:dict(peak=float(v),channels=channels[k].cpu().tolist()) if k in channels else float(v) for k,v in stats.items()}
    finally:
        for h in handles:h.remove()

def qdq_convs(path,stats,margin=1.25,policy='all',representation='packed'):
    import onnx,numpy as np
    from onnx import helper,numpy_helper,TensorProto
    if representation not in ('packed','legacy','packed-channel'):raise ValueError(representation)
    model=onnx.load(str(path))
    g=model.graph
    if not any(o.domain=='' and o.version>=19 for o in model.opset_import):raise ValueError('FP8 QDQ requires opset >=19')
    initial={i.name:i for i in g.initializer}
    nodes=[]
    covered=[]
    skipped=[]
    for i,node in enumerate(g.node):
        if node.op_type!='Conv' or len(node.input)<2:
            nodes.append(node)
            continue
        name=node.input[1]
        w=initial.get(name)
        if w is None or name not in stats or w.data_type!=TensorProto.FLOAT16 or not selected(name,w.dims,policy):
            skipped.append(name)
            nodes.append(node)
            continue
        a=stats[name]
        weight=np.array(numpy_helper.to_array(w),copy=True)
        factor=None
        if policy=='spatial-equalized':
            if not isinstance(a,dict):raise ValueError('Missing channel calibration')
            f=equalization_factors(a['channels'],torch.from_numpy(weight))
            factor=f.cpu().numpy()
            a=float((torch.tensor(a['channels'])/f.cpu()).max())
            weight=(weight.astype(np.float32)*factor[None,:,None,None]).astype(np.float16)
            if not np.isfinite(weight).all():raise ValueError('Equalized weights overflow')
            inv=f'k52_eq_{i}_inverse'
            scaled=f'k52_eq_{i}_input'
            g.initializer.append(numpy_helper.from_array((1./factor).astype(np.float16).reshape(1,-1,1,1),name=inv))
            nodes.append(helper.make_node('Mul',[node.input[0],inv],[scaled],name=f'k52_eq_{i}'))
            node.input[0]=scaled
        mx=float(np.abs(weight).max())
        if not np.isfinite(a) or not np.isfinite(mx):raise ValueError('Nonfinite calibration')
        scales=[]
        for j,peak in enumerate((a*margin,mx)):
            prefix=f'k48_fp8_{i}_{j}'
            scale=prefix+'_s'
            zp=prefix+'_z'
            q=prefix+'_q'
            dq=prefix+'_dq'
            inp=node.input[j]
            channel=j==1 and representation=='packed-channel'
            if channel:
                sc=np.asarray([scale_for(v) for v in np.abs(weight).reshape(weight.shape[0],-1).max(1)],dtype=np.float16)
            else:sc=np.array(scale_for(peak,power2=representation!='legacy'),dtype=np.float16)
            g.initializer.append(numpy_helper.from_array(sc,name=scale))
            g.initializer.append(helper.make_tensor(zp,TensorProto.FLOAT8E4M3FN,list(sc.shape),bytes(sc.size),raw=True))
            attrs={'axis':0} if channel else {}
            if j==1 and representation!='legacy':
                # Prepack exactly once, using actual rounded scale; no parser-side weight Quantize node.
                ws=torch.from_numpy(sc.astype(np.float32))
                ws=ws.reshape(-1,1,1,1) if channel else ws
                packed,_=fp8_round(torch.from_numpy(weight),ws)
                g.initializer.append(helper.make_tensor(q,TensorProto.FLOAT8E4M3FN,list(weight.shape),packed.view(torch.uint8).contiguous().numpy().tobytes(),raw=True))
            else:nodes.append(helper.make_node('QuantizeLinear',[inp,scale,zp],[q],name=prefix+'_quant',**attrs))
            nodes.append(helper.make_node('DequantizeLinear',[q,scale,zp],[dq],name=prefix+'_dequant',**attrs))
            node.input[j]=dq
            scales.append([float(sc.min()),float(sc.max())])
        covered.append(dict(weight=name,shape=list(w.dims),activation_peak=a,weight_peak=mx,scale_ranges=scales,equalization_range=[float(factor.min()),float(factor.max())] if factor is not None else None))
        nodes.append(node)
    if not covered:raise RuntimeError('No selected calibrated FP16 Conv weights mapped to ONNX; no FP8 fallback')
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model,str(path))
    return dict(covered=covered,skipped=skipped,margin=margin,policy=policy,representation=representation,format='explicit FP8 E4M3 activation + weight QDQ; native kernel selection not proven')


def emulate_phase(wrapper,sample,stats,policy,representation='packed',margin=1.25):
    """Independent Torch fake quantization, only one phase sample. Restore every tensor.
    Reports whether the numerical damage exists even without TensorRT lowering.
    """
    handles=[]
    saved=[]
    try:
        with torch.inference_mode():
            ref=wrapper(sample.half()).float()
            for name,m in wrapper.named_modules():
                key=name+'.weight'
                if key not in stats or not isinstance(m,torch.nn.Conv2d) or not selected(key,m.weight.shape,policy):continue
                w=m.weight.detach().clone()
                saved.append((m,w))
                peak=stats[key]
                factor=None
                if policy=='spatial-equalized':
                    f=equalization_factors(peak['channels'],w)
                    peak=float((torch.tensor(peak['channels'],device=w.device)/f).max())
                    factor=f.reshape(1,-1,1,1)
                    w=(w.float()*factor).to(w.dtype)
                if representation=='packed-channel':
                    peaks=w.float().abs().flatten(1).amax(1).cpu().tolist()
                    s=torch.tensor([scale_for(v) for v in peaks],device=w.device).reshape(-1,1,1,1)
                else:s=scale_for(float(w.float().abs().amax()),power2=representation!='legacy')
                m.weight.copy_(fp8_round(w,s)[1])
                a=scale_for(peak,margin,power2=representation!='legacy')
                def hook(mod,args,a=a,factor=factor):
                    x=args[0] if factor is None else (args[0].float()/factor).to(args[0].dtype)
                    return (fp8_round(x,a)[1],*args[1:])
                handles.append(m.register_forward_pre_hook(hook))
            out=wrapper(sample.half()).float()
            finite=bool(torch.isfinite(out).all())
            rms=float(ref.square().mean().sqrt())
            return dict(finite=finite,layers=len(saved),reference_rms=rms,output_rms=float(out.square().mean().sqrt()) if finite else None,relative_rmse=float((ref-out).square().mean().sqrt()/max(rms,1e-8)) if finite else None)
    finally:
        for h in handles:h.remove()
        with torch.no_grad():
            for m,w in saved:m.weight.copy_(w)

# Explicit routing shared by the parent and standalone child. No silent fallback.
EXPERIMENTS=tuple((p,s,'packed-channel') for p,policies in (
    ('decode',('spatial','resample-one','resample')),
    ('encode',('resample-one','resample','spatial-early','spatial-late','spatial-tight')),
) for s in policies)

def activation_margin(policy):return 1.0 if policy=='spatial-tight' else 1.25

def engine_key(phase,policy):return 'fp8_'+phase+'_'+policy

def engine_plan(mode):
    if mode in ('native-graph-fp8-decode-spatial-trt-fp4','native-graph-fp8-decode-spatial-repeat','native-eager-fp8-decode-spatial-trt-fp4'):return {'decode':engine_key('decode','spatial')}
    for phase,policy,_ in EXPERIMENTS:
        if mode=='native-graph-fp8-'+phase+'-'+policy:return {phase:engine_key(phase,policy)}
    for policy in ('resample','broad'):
        if mode=='native-graph-fp8-both-'+policy:return {p:engine_key(p,policy) for p in ('encode','decode')}
    for policy in ('resample-one','resample','spatial-early','spatial-late','spatial-tight'):
        if mode=='native-graph-fp8-stack-'+policy:return {'encode':engine_key('encode',policy),'decode':engine_key('decode','spatial')}
    if 'fp8' in mode:raise ValueError('Unknown FP8 plan '+mode)
    return {}

def candidate_modes():
    return ['native-eager-b1','native-graph-b1','native-graph-fp8-decode-spatial']+[
        'native-graph-fp8-'+p+'-'+s for p,s,_ in EXPERIMENTS if (p,s)!=('decode','spatial')]+[
        'native-graph-fp8-stack-'+s for s in ('resample-one','resample','spatial-early','spatial-late','spatial-tight')]+['native-graph-repeat']


def dark_gradient_diagnostics(reference,candidate):
    """Advisory pooled luminance and differential step errors in dark regions.
    No perceptual acceptance threshold. Pooling removes most fine texture.
    """
    import torch.nn.functional as F
    def luma(x):
        x=x.detach().cpu().float()[...,:3]
        y=x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
        return F.avg_pool2d(y[:,None],16,16)
    a,b=luma(reference),luma(candidate)
    err=b-a
    mask=a<.20
    def stats(t,m):
        t=t[m].abs()
        return dict(count=int(t.numel()),mae=float(t.mean()) if t.numel() else None,p95=float(torch.quantile(t,.95)) if t.numel() else None)
    return dict(dark_luma=stats(err,mask),horizontal_step=stats(err[:,:,:,1:]-err[:,:,:,:-1],mask[:,:,:,1:]&mask[:,:,:,:-1]),vertical_step=stats(err[:,:,1:,:]-err[:,:,:-1,:],mask[:,:,1:,:]&mask[:,:,:-1,:]),pool_pixels=16,luma_threshold=.20,note='Diagnostic only; not a specific tile boundary detector or quality gate')

# v0.5.0 deliberately narrows live tests; historical policies remain importable.
FOCUSED_EXPERIMENTS=(('decode','spatial','packed-channel'),)
FOCUSED_MODES=('native-graph-fp8-decode-spatial','native-graph-fp8-decode-spatial-trt-fp4','native-graph-fp8-decode-spatial-repeat')
