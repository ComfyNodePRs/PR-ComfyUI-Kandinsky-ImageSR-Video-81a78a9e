"""VAE-only frontier. No training, no new dependencies, no change to baseline.
All routes are opt-in and use private copies of checkpoint weights.
"""
import math
import statistics
import torch
from torch import nn
from torch.nn import functional as F

# Fixed full-4K grids. Both dimensions and every origin align to 8 pixels;
# transformer patch dimensions align to 16 and native NVFP4 row count to 16.
# 736x  992 -> 46*62=2852 tokens (not 16-aligned). Use 736x1024 instead:
# 46*64=2944. 720x1024 would leave no vertical overlap; disallow it.
GEOMETRIES = {'tight': ((736,1024),(3,4)), 'wide': ((768,1344),(3,3))}


def grid(tile,counts,canvas=(2160,3840)):
    def axis(length,side,n):
        if side%16 or length%8 or side>length or n<2:raise ValueError('Invalid aligned tile dimension')
        span=length-side
        p=[round(i*span/(n-1)/8)*8 for i in range(n)]
        if p[0]!=0 or p[-1]!=span or any(b<=a or b-a>=side for a,b in zip(p,p[1:])):raise ValueError('Tile grid requires positive overlap and complete coverage')
        return p
    h,w=tile
    ys,xs=axis(canvas[0],h,counts[0]),axis(canvas[1],w,counts[1])
    if ((h//16)*(w//16))%16:raise ValueError('Native FP4 token alignment')
    return [(r,c,y,x) for r,y in enumerate(ys) for c,x in enumerate(xs)],ys,xs


def geometry_record(name):
    tile,counts=GEOMETRIES[name]
    ts,ys,xs=grid(tile,counts)
    h,w=tile
    n=len(ts)
    return dict(tile=list(tile),grid=list(counts),tiles=n,origins=[ys,xs],pixels=n*h*w,tokens_per_tile=(h//16)*(w//16),minimum_overlap=[min(h-(b-a) for a,b in zip(ys,ys[1:])),min(w-(b-a) for a,b in zip(xs,xs[1:]))])


def choose_rank_rows(frozen,cal,phase,strength):
    """Target high-MAC layers with smallest measured incremental error.
    Encoder: previously uncompressed full-resolution 3x3s. Decoder: only
    selected existing PCA layers, rather than repeating broad rejected PCA25.
    Use actual calibration, no hard perceptual cutoff.
    """
    if phase not in ('encode','decode') or strength not in ('mild','strong'):raise ValueError('Invalid compression policy')
    old={r['name']:r for r in frozen}
    table={}
    for r in cal['rows']:
        if r.get('family')!='pca' or r.get('error') or len(r.get('samples',[]))!=2:continue
        errors=[s.get('relative_rmse',float('inf')) for s in r['samples']]
        if not all(math.isfinite(e) for e in errors):continue
        table[(r['name'],r['keep'])]=r
    candidates=[]
    if phase=='encode':
        for (name,keep),r in table.items():
            if name in old or not name.startswith('down.0.block.') or keep!=(.5 if strength=='mild' else .25):continue
            candidates.append((max(s['relative_rmse'] for s in r['samples'])/max(r['macs'],1),r))
        limit=4
    else:
        for name,prev in old.items():
            if prev['keep']!=.5 or '.upsample.' in name:continue
            r=table.get((name,.25))
            base=table.get((name,.5))
            if not r or not base:continue
            if r['rank']>=base['rank']:continue
            # Incremental error per removed dense-equivalent MAC; favor the expensive
            # low-sensitivity layers, but keep enough candidates for visual screening.
            extra=max(0.,max(s['relative_rmse'] for s in r['samples'])-max(s['relative_rmse'] for s in base['samples']))
            savings=r['macs']*(base['rank']-r['rank'])/max(base['rank'],1)
            candidates.append((extra/max(savings,1),r))
        limit=3 if strength=='mild' else 6
    chosen=[r for _,r in sorted(candidates,key=lambda p:(p[0],p[1]['name']))[:limit]]
    if not chosen:raise ValueError('No measured PCA candidates for '+phase+' '+strength)
    result=[r for r in frozen if r['name'] not in {q['name'] for q in chosen}]+chosen
    return result, chosen


class PointwiseLinear(nn.Module):
    """Algebraically exact 1x1 convolution -> GEMM without im2col.
    Both layouts are exported as standard ONNX MatMul, not custom plugins.
    TensorRT chooses native tactics; no assertion of a faster kernel.
    """
    def __init__(self,conv,layout):
        super().__init__()
        if layout not in ('nchw','nhwc') or not pointwise_eligible(conv):raise ValueError('Unsupported pointwise convolution')
        self.layout=layout
        self.weight=nn.Parameter(conv.weight.detach()[:,:,0,0].contiguous().clone(),requires_grad=False)
        self.bias=nn.Parameter(conv.bias.detach().clone(),requires_grad=False) if conv.bias is not None else None
    def forward(self,x):
        if self.layout=='nhwc':
            return F.linear(x.permute(0,2,3,1),self.weight,self.bias).permute(0,3,1,2).contiguous()
        b,_,h,w=x.shape
        y=torch.matmul(self.weight,x.flatten(2))
        if self.bias is not None:y=y+self.bias[None,:,None]
        return y.reshape(b,self.weight.shape[0],h,w)


def pointwise_eligible(m):
    return isinstance(m,nn.Conv2d) and m.kernel_size==(1,1) and m.stride==(1,1) and m.padding==(0,0) and m.dilation==(1,1) and m.groups==1 and m.padding_mode=='zeros'


def pointwise_targets(wrapper,phase):
    # Only PCA reconstruction projections, not attention, skip paths, or RGB I/O.
    prefix='core.encoder.' if phase=='encode' else 'core.decoder.'
    return [(n,m) for n,m in wrapper.named_modules() if n.startswith(prefix) and n.endswith('.b') and pointwise_eligible(m)]


def rewrite_pointwise(wrapper,phase,layout):
    targets=pointwise_targets(wrapper,phase)
    if not targets:raise ValueError('No PCA pointwise projections to rewrite')
    for name,m in targets:
        parent,attr=name.rsplit('.',1)
        setattr(wrapper.get_submodule(parent),attr,PointwiseLinear(m,layout))
    return [n for n,_ in targets]


@torch.inference_mode()
def pointwise_probe(wrapper,phase,sample,device):
    """One real, high-resolution PCA activation: cuDNN layouts versus GEMM.
    This is diagnostic, not proof of end-to-end engine speed. Bound memory/time.
    """
    targets=pointwise_targets(wrapper,phase)
    if not targets:return {'status':'unavailable','reason':'No eligible projections'}
    # Prefer full-size output projection; names are private VAE module paths.
    preferred='up.0.block.0.conv1.b' if phase=='decode' else 'down.1.block.0.conv2.b'
    name,m=next(((n,m) for n,m in targets if n.endswith(preferred)),targets[0])
    row={}
    def observe(mod,args):
        if row:return
        x=args[0].detach()
        row.update(name=name,shape=list(x.shape),variants={})
        # Avoid holding multiple high-resolution results at once.
        ref=m._conv_forward(x.contiguous(),m.weight,m.bias)
        for mode in ('conv-nchw','conv-nhwc','matmul-nchw','matmul-nhwc'):
            try:
                if mode.startswith('conv'):
                    fmt=torch.channels_last if mode.endswith('nhwc') else torch.contiguous_format
                    w=m.weight.contiguous(memory_format=fmt)
                    fn=lambda:m._conv_forward(x.contiguous(memory_format=fmt),w,m.bias)
                else:
                    q=PointwiseLinear(m,mode.split('-')[-1])
                    fn=lambda:q(x)
                out=fn()
                torch.cuda.synchronize(device)
                if out.shape!=ref.shape or not bool(torch.isfinite(out).all()):raise ValueError('Invalid layer output')
                d=(out.float()-ref.float())
                rel=float(d.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8))
                del d,out
                times=[]
                for _ in range(3):
                    a=torch.cuda.Event(enable_timing=True)
                    b=torch.cuda.Event(enable_timing=True)
                    a.record()
                    out=fn()
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b))
                    del out
                row['variants'][mode]={'median_gpu_ms':statistics.median(times),'relative_rmse':rel}
            except Exception as e:row['variants'][mode]={'error':f'{type(e).__name__}: {str(e)[:250]}'}
        del ref
    handle=m.register_forward_pre_hook(observe)
    try:wrapper(sample)
    finally:handle.remove()
    return row


def engine_routes(options,default_tile,available):
    """Validate explicit routes before creating any native contexts.
    No silent substitution of an unrelated engine or different shape.
    """
    geom=options.get('vae_geometry')
    routes=dict(options.get('vae_routes',{}))
    if set(routes)-{'encode','decode'}:raise ValueError('Unknown VAE phase route')
    if geom:
        if geom not in GEOMETRIES or set(routes)!={'encode','decode'}:raise ValueError('Geometry requires both matching VAE engines')
        tile,counts=GEOMETRIES[geom]
        grid(tile,counts)
    else:tile,counts=tuple(default_tile),None
    if any(key not in available for key in routes.values()):raise ValueError('VAE route engine missing')
    return tuple(tile),counts,routes


def compress_resampling(wrapper,keep):
    """Weight-only output-channel rank reduction on two expensive original
    decoder resampling convolutions. Prior frozen PCA excluded these modules.
    No activation fitting/training; FP8 quantization applies to spatial factor.
    """
    from .consolidation import ActivationRank
    from .vae_pareto import eligible
    if keep not in (.75,.5):raise ValueError('Invalid resampling rank')
    result=[]
    for name in ('core.decoder.up.1.upsample.conv','core.decoder.up.2.upsample.conv'):
        conv=wrapper.get_submodule(name)
        if not eligible(conv) or conv.kernel_size!=(3,3):raise ValueError('Unrecognized original resampling conv '+name)
        rank=max(16,round(conv.out_channels*keep/16)*16)
        if rank>=conv.out_channels or rank*(9*conv.in_channels+conv.out_channels)>=9*conv.in_channels*conv.out_channels:raise ValueError('Resampling rank does not reduce MACs')
        with torch.no_grad():
            w=conv.weight.float().flatten(1)
            _,u=torch.linalg.eigh(w@w.T)
            u=u[:,-rank:].flip(1).contiguous()
            replacement=ActivationRank(conv,u)
        parent,attr=name.rsplit('.',1)
        setattr(wrapper.get_submodule(parent),attr,replacement)
        result.append(dict(name=name,rank=rank,original_out=conv.out_channels,mac_ratio=rank*(9*conv.in_channels+conv.out_channels)/(9*conv.in_channels*conv.out_channels)))
    return result


@torch.inference_mode()
def capture_layout_samples(wrapper,phase,sample):
    """One actual full-size activation for each major convolution formulation.
    Copy only inputs and weights to CPU; no extra kernels on the main process.
    """
    targets=pointwise_targets(wrapper,phase)
    preferred='up.0.block.0.conv1.b' if phase=='decode' else 'down.1.block.0.conv2.b'
    selected=[next(((n,m) for n,m in targets if n.endswith(preferred)),targets[0])] if targets else []
    spatial='core.decoder.up.1.upsample.conv' if phase=='decode' else 'core.encoder.down.0.block.0.conv1'
    m=wrapper.get_submodule(spatial)
    if not isinstance(m,nn.Conv2d) or m.kernel_size!=(3,3):raise ValueError('Unrecognized real spatial convolution')
    selected.append((spatial,m))
    rows={}
    handles=[]
    def pre(name):
        def hook(m,args):
            if name in rows:return
            x=args[0].detach()
            # Full actual shape; avoid unbounded host scratch on exotic builds.
            if x.numel()*x.element_size()>384*1024**2:raise ValueError('Real convolution sample exceeds 384 MiB bound')
            rows[name]=dict(name=name,input=x.cpu().contiguous(),weight=m.weight.detach().cpu().contiguous(),bias=None if m.bias is None else m.bias.detach().cpu().contiguous(),stride=tuple(m.stride),padding=tuple(m.padding),dilation=tuple(m.dilation),groups=m.groups)
        return hook
    try:
        for name,m in selected:handles.append(m.register_forward_pre_hook(pre(name)))
        wrapper(sample)
    finally:
        for handle in handles:handle.remove()
    return list(rows.values())


@torch.inference_mode()
def layout_probe_worker(device,payload):
    """Full-size real 3x3 and pointwise conv, native CUDA/cuDNN format search.
    Compare same input/output arithmetic; include layout conversion separately.
    """
    from native_probe import timed
    out=[]
    for data in payload:
        x=data['input'].to(device)
        w=data['weight'].to(device)
        b=None if data['bias'] is None else data['bias'].to(device)
        kw=dict(stride=data['stride'],padding=data['padding'],dilation=data['dilation'],groups=data['groups'])
        row=dict(name=data['name'],shape=list(x.shape),weight_shape=list(w.shape),variants={})
        out.append(row)
        ref=F.conv2d(x,w,b,**kw)
        xl=x.contiguous(memory_format=torch.channels_last)
        wl=w.contiguous(memory_format=torch.channels_last)
        functions={'cudnn-nchw':lambda:F.conv2d(x,w,b,**kw),'cudnn-nhwc-resident':lambda:F.conv2d(xl,wl,b,**kw),'cudnn-nhwc-with-reformat':lambda:F.conv2d(x.contiguous(memory_format=torch.channels_last),wl,b,**kw).contiguous()}
        if w.shape[-2:]==(1,1) and kw==dict(stride=(1,1),padding=(0,0),dilation=(1,1),groups=1):
            conv=nn.Conv2d(w.shape[1],w.shape[0],1,bias=b is not None,device=device,dtype=w.dtype)
            conv.weight.copy_(w)
            if b is not None:conv.bias.copy_(b)
            p0,p1=PointwiseLinear(conv,'nchw'),PointwiseLinear(conv,'nhwc')
            functions.update({'gemm-nchw':lambda:p0(x),'gemm-nhwc':lambda:p1(x)})
        for name,fn in functions.items():
            try:
                y=fn()
                torch.cuda.synchronize(device)
                if y.shape!=ref.shape or not bool(torch.isfinite(y).all()):raise ValueError('Invalid native convolution')
                # Accumulate in chunks; avoid full-size FP32 scratch for both outputs.
                ss=ds=0.
                for r,a in zip(ref.split(8,1),y.split(8,1)):
                    r=r.float()
                    a=a.float()
                    ss+=float(r.square().sum())
                    ds+=float((r-a).square().sum())
                del y
                row['variants'][name]=dict(relative_rmse=math.sqrt(ds/max(ss,1e-12)),**timed(torch,fn,device,n=5))
            except Exception as exc:row['variants'][name]={'error':f'{type(exc).__name__}: {str(exc)[:300]}'}
        del functions,ref,x,w,b,xl,wl
        torch.cuda.empty_cache()
    return dict(status='ok',layers=out,note='Real full-shape native cuDNN/GEMM microbenchmark; not full-engine timing. Format conversion included only in the labelled variant.')


def reject_stale_reference(previous,reference,actual):
    if previous is not None and not torch.equal(previous[0],reference) and torch.equal(previous[1],actual):raise RuntimeError('VAE engine output did not change on distinct real inputs')
    return reference.detach().cpu().clone(),actual.detach().cpu().clone()
