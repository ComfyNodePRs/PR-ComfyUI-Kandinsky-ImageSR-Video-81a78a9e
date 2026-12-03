"""Diagnostic-only compute-reduction experiments. Native reference is never replaced."""
import contextlib
import math
import time
import torch
import torch.nn.functional as F


def latent_shape(h,w,scale):
    if scale not in (1.0,.75,.5): raise ValueError('Unsupported correction scale')
    if h%2 or w%2: raise ValueError('Transformer requires even latent sides')
    if scale==1.: return h,w
    return min(h,max(2,2*round(h*scale/2))),min(w,max(2,2*round(w*scale/2)))


class Correction:
    """Keep the source latent at native resolution; resize only velocity prediction."""
    def __init__(self, scale=1., attention='default'):
        self.scale=scale
        self.attention=attention
        self.shapes={}
        self.tokens=0
        self.native_tokens=0
    def __call__(self,core,z,ti):
        h,w=z.shape[-2:]
        rh,rw=latent_shape(h,w,self.scale)
        self.tokens+=rh*rw//4
        self.native_tokens+=h*w//4
        self.shapes[f'{h}x{w} -> {rh}x{rw}']=self.shapes.get(f'{h}x{w} -> {rh}x{rw}',0)+1
        inp=z if (rh,rw)==(h,w) else F.interpolate(z,size=(rh,rw),mode='area')
        if self.attention=='cuDNN':
            from torch.nn.attention import sdpa_kernel,SDPBackend
            ctx=sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
        elif self.attention=='default': ctx=contextlib.nullcontext()
        else: raise ValueError('Unknown attention backend')
        with ctx:
            y=core(inp,ti).float()
        if y.shape!=inp.shape: raise RuntimeError('Unexpected correction tensor shape')
        return y if (rh,rw)==(h,w) else F.interpolate(y,size=(h,w),mode='bilinear',align_corners=False)
    def telemetry(self):
        return {'attention':self.attention,'linear_latent_scale':self.scale,'latent_shapes':self.shapes,'transformer_tokens_total':self.tokens,'native_tokens_total':self.native_tokens}


def quality(reference,candidate,source):
    """Nonperceptual, bounded CPU diagnostics. No subjective quality percentage."""
    if reference.shape!=candidate.shape: return {'same_shape':False}
    a=reference.detach().cpu().float()[...,:3]
    b=candidate.detach().cpu().float()[...,:3]
    if not torch.isfinite(b).all(): return {'nonfinite':True}
    d=(a-b).abs()
    mse=float(d.square().mean())
    # Absolute first differences as an edge/detail proxy, not a semantic quality score.
    ga=(a[:,:,1:]-a[:,:,:-1]).abs().mean()+(a[:,1:]-a[:,:-1]).abs().mean()
    gb=(b[:,:,1:]-b[:,:,:-1]).abs().mean()+(b[:,1:]-b[:,:-1]).abs().mean()
    src=source[:len(a)].detach().cpu().float()[...,:3].movedim(-1,1)
    def back(x): return F.interpolate(x.movedim(-1,1),size=src.shape[-2:],mode='area')
    result={'same_shape':True,'psnr_db':-10*math.log10(mse) if mse else None,'exact':mse==0.,'rgb_mae':float(d.mean()),'rgb_max':float(d.max()),'edge_energy_ratio':float(gb/ga) if ga>0 else None,'source_downsample_mae_ref':float((back(a)-src).abs().mean()),'source_downsample_mae_candidate':float((back(b)-src).abs().mean())}
    if len(a)>1: result['adjacent_delta_mae_vs_reference']=float(((b[1:]-b[:-1])-(a[1:]-a[:-1])).abs().mean())
    return result


def memory_snapshot(device):
    if torch.device(device).type!='cuda': return None
    free,total=torch.cuda.mem_get_info(device)
    return {'allocated_bytes':torch.cuda.memory_allocated(device),'reserved_bytes':torch.cuda.memory_reserved(device),'device_free_bytes':free,'device_total_bytes':total}


def target_geometry(h,w):
    """3x target bounded to ~4K; one-frame diagnostic, no hidden source crop."""
    H,W=h*3,w*3
    if H*W>9_000_000: raise ValueError('3x diagnostic limited to 9 megapixels')
    return H,W
