"""Training-free, explicitly forced architecture budgets on private FLUX VAE.
Fit PCA using real tile outputs, measure candidate layer replay on held-out
inputs; the full-frame tests, not a tight local error threshold, judge quality.
Only retain small CPU bases/specifications between isolated compiler sessions.
"""
import math
import torch
from . import video as v
from .consolidation import ActivationRank, phase_data, layer_error
from .vae_pareto import eligible,timed
from .vae_architecture_benchmark import residual_eligible,NarrowResidual,SkipResidual

MAX_ELEMENTS=64_000_000
CROP_ELEMENTS=16_000_000
RANKS=(.5,.25,.125)
WIDTHS=(.5,.25)


def aligned_rank(m,keep):
    return min(m.out_channels,max(16,round(m.out_channels*keep/16)*16))


def compressed_rank(m,keep):
    r=aligned_rank(m,keep)
    return r if r*(m.in_channels*9+m.out_channels)<m.in_channels*m.out_channels*9 else None


def probe_shape(h,w,channels):
    if h*w*channels<=MAX_ELEMENTS:return h,w
    scale=math.sqrt(CROP_ELEMENTS/(h*w*channels))
    return max(1,min(h,int(h*scale))),max(1,min(w,int(w*scale)))


@torch.inference_mode()
def collect_phase(s,prepared,phase,*,ranks=RANKS,widths=WIDTHS,exclude_upsample=False,probe_residuals=True):
    part=getattr(s.eager.core,'encoder' if phase=='encode' else 'decoder')
    call=getattr(s.eager,phase)
    fit=phase_data(s,prepared,phase)
    test=phase_data(s,prepared,phase,True)
    conv={n:m for n,m in part.named_modules() if n and eligible(m) and m.kernel_size==(3,3) and not n.endswith(('conv_in','conv_out')) and m.out_channels>=128 and not (exclude_upsample and ".upsample." in n)}
    blocks={n:m for n,m in part.named_modules() if n and probe_residuals and residual_eligible(m)}
    stats={}
    cov={}
    handles=[]
    def observe(n,is_block):
        def hook(m,args,y):
            h,w=y.shape[-2:]
            ls=[m.conv1,m.conv2] if is_block else [m]
            channels=max(max(l.in_channels,l.out_channels) for l in ls)
            ph,pw=probe_shape(h,w,channels)
            stats[n]=dict(shape=[h,w],probe_shape=[ph,pw],cropped_probe=(ph,pw)!=(h,w),elements=h*w*channels,macs=h*w*sum(l.in_channels*l.out_channels*9 for l in ls))
            if not is_block:
                step=max(1,math.ceil(math.sqrt(h*w/2048)))
                q=y[0,:,::step,::step].float().reshape(m.out_channels,-1)
                if m.bias is not None:q=q-m.bias.float()[:,None]
                cov[n]=cov.get(n,0)+q@q.T/max(1,q.shape[1])
        return hook
    try:
        for n,m in conv.items():handles.append(m.register_forward_hook(observe(n,False)))
        for n,m in blocks.items():handles.append(m.register_forward_hook(observe(n,True)))
        for d in fit:call(d)
    finally:
        for h in handles:h.remove()
    bases={}
    rows=[]
    handles=[]
    for n,c in cov.items():
        v.interrupt()
        _,u=torch.linalg.eigh(c)
        bases[n]=u.flip(1).contiguous().cpu()
    del cov
    # Replay on two real held-out tiles. Hooks never alter the original output.
    # Build at most one candidate at once.
    table={}
    for n in sorted(stats,key=lambda k:-stats[k]['macs']):
        options=[]
        if n in bases:
            m=conv[n]
            options=[('pca',k,compressed_rank(m,k)) for k in ranks if compressed_rank(m,k)]
        elif n in blocks:
            m=blocks[n]
            options=[('width',k,None) for k in widths]
            if m.conv1.in_channels==m.conv2.out_channels:options.append(('depth',0.,None))
        else:continue
        for family,k,rank in options:
            row=dict(name=n,family=family,keep=k,rank=rank,**stats[n],samples=[])
            rows.append(row)
            table.setdefault(n,[]).append(row)
    def probe(n):
        def hook(m,args,expected):
            v.interrupt()
            h,w=args[0].shape[-2:]
            ph,pw=stats[n]['probe_shape']
            yy=(h-ph)//2
            xx=(w-pw)//2
            sample=args if (ph,pw)==(h,w) else (args[0][...,yy:yy+ph,xx:xx+pw].contiguous(),*args[1:])
            for r in table[n]:
                try:
                    if r['family']=='pca':q=ActivationRank(m,bases[n][:,:r['rank']].to(m.weight.device))
                    elif r['family']=='width':q=NarrowResidual(m,r['keep']).block
                    else:q=SkipResidual(m)
                    # Measure original via direct forward, bypassing this hook.
                    ref,base=timed(lambda:m.forward(*sample),s.device)
                    out,wall=timed(lambda:q(*sample),s.device)
                    r['samples'].append(dict(layer_error(ref,out),reference_ms=1000*base,candidate_ms=1000*wall,speedup=base/max(wall,1e-9)))
                    del q,ref,out
                except Exception as e:
                    if v.cancellation(e) or isinstance(e,torch.cuda.OutOfMemoryError):raise
                    r['error']=f'{type(e).__name__}: {str(e)[:250]}'
        return hook
    for group in (conv,blocks):
        handles=[]
        try:
            for n in table:
                if n in group:handles.append(group[n].register_forward_hook(probe(n)))
            for d in test:call(d)
        finally:
            for h in handles:h.remove()
    return bases,dict(phase=phase,observed_layers=len(stats),rows=rows,full_probe_element_limit=MAX_ELEMENTS,crop_probe_element_limit=CROP_ELEMENTS,cropped_layers=[n for n in stats if stats[n]['cropped_probe']])


def policy_rows(report,family,keep,coverage=1.):
    """Exact retained ratio on a sensitivity-ranked fraction of eligible layers.
    No quality/speed threshold: a slow or low-quality finite result is evidence.
    """
    rows=[r for r in report['rows'] if r['family']==family and r['keep']==keep and 'error' not in r and len(r['samples'])==2 and all(math.isfinite(z['relative_rmse']) for z in r['samples'])]
    rows.sort(key=lambda r:(max(z['relative_rmse'] for z in r['samples'])/max(r['macs']/1e9,.01),r['name']))
    return rows[:math.ceil(len(rows)*coverage)]


def materialize(core,phase,rows,bases):
    prefix='encoder' if phase=='encode' else 'decoder'
    mods={}
    for r in rows:
        name=prefix+'.'+r['name']
        m=core.get_submodule(name)
        if r['family']=='pca':q=ActivationRank(m,bases[r['name']][:,:r['rank']].to(m.weight.device))
        elif r['family']=='width':q=NarrowResidual(m,r['keep']).block
        else:q=StaticBypass()
        mods[name]=q
    return mods


class StaticBypass(torch.nn.Module):
    def forward(self,x,*args,**kwargs):return x


def mixed_pca_rows(report,threshold):
    """Looser measured-savings policy; forced variants remain independent."""
    chosen={}
    gains={}
    for r in report['rows']:
        if r['family']!='pca' or 'error' in r or len(r['samples'])!=2:continue
        if not all(math.isfinite(z['relative_rmse']) and z['relative_rmse']<=threshold and z['speedup']>1.02 for z in r['samples']):continue
        gain=min(z['reference_ms']-z['candidate_ms'] for z in r['samples'])
        # Approximate ranking only: do not treat crop wall as full-frame timing.
        if r.get('cropped_probe'):
            h,w=r['shape']
            ph,pw=r['probe_shape']
            gain*=h*w/(ph*pw)
        if gain>gains.get(r['name'],0):
            chosen[r['name']]=r
            gains[r['name']]=gain
    return list(chosen.values())
