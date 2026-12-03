"""Inference-only execution experiments. No changes to the mandatory control.
All spatial decisions are fixed for the submitted clip, not per-frame reuse.
"""
import torch
import torch.nn.functional as F


def ff_columns(hw,phase,device=None):
    """Retain alternating columns. Reconstruct ONLY FFN residual, not tokens.
    Average adjacent evaluated residuals; preserve exact evaluated positions.
    """
    h,w=hw
    if w%2 or phase not in (0,1):raise ValueError('Invalid FFN sampling grid')
    cols=torch.arange(w,device=device)
    rows=torch.arange(h,device=device)[:,None]
    kept=(rows*w+cols[phase::2]).reshape(-1)
    lo=((cols-phase)//2).clamp(0,w//2-1)
    hi=((cols-phase+1)//2).clamp(0,w//2-1)
    left=(rows*(w//2)+lo).reshape(-1)
    right=(rows*(w//2)+hi).reshape(-1)
    return kept,left,right


def restore_ff(y,left,right):
    return ((y.index_select(1,left).float()+y.index_select(1,right).float())*.5).to(y.dtype)


def ff_blocks(mode,n=50):
    if mode=='none':return set()
    if mode=='middle10':return set(range(20,30))
    if mode=='middle30':return set(range(10,40))
    raise ValueError('Unknown FFN sampling plan')


def smooth_tile_plan(frames,tiles,tile,mode):
    """Conservative clip-fixed full-tile eligibility in source coordinates.
    Measure maximum across EVERY submitted frame. Do not classify based on
    darkness alone: require small total range and low edge magnitudes.
    Return indices, diagnostics. A guard ring is protected by a stricter test
    over an expanded crop; any detailed pixel forces full neural inference.
    """
    if mode not in ('strict','relaxed'):raise ValueError('Unknown smooth tile mode')
    h,w=tile
    H,W=frames.shape[1:3]
    rmax,emax=(.075,.009) if mode=='strict' else (.14,.018)
    # Full 32-frame analysis even for 6-frame performance screens.
    scores=[]
    eligible=[]
    for i,(_,_,y,x) in enumerate(tiles):
        y0=max(0,y*H//2160-8)
        y1=min(H,(y+h)*H//2160+9)
        x0=max(0,x*W//3840-8)
        x1=min(W,(x+w)*W//3840+9)
        p=frames[:,y0:y1,x0:x1,:].float()
        span=float((p.amax((1,2))-p.amin((1,2))).max())
        edge=max(float((p[:,1:]-p[:,:-1]).abs().max()),float((p[:,:,1:]-p[:,:,:-1]).abs().max()))
        ok=span<=rmax and edge<=emax
        scores.append(dict(index=i,range_max=span,edge_max=edge,eligible=ok))
        if ok:eligible.append(i)
    # Never bypass the whole frame; preserve one fully neural tile minimum.
    if len(eligible)==len(tiles):eligible.pop()
    return eligible,scores


def kernel_profile(fn,device):
    """Actual CUDA profiler events, diagnostic only, never timed as throughput."""
    from collections import defaultdict
    try:
        from torch.profiler import profile,ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize(device)
        totals=defaultdict(lambda:dict(calls=0,device_us=0.))
        for e in p.events():
            if 'CUDA' not in str(e.device_type).upper():continue
            r=totals[e.name]
            r['calls']+=1
            r['device_us']+=float(e.device_time_total)
        rows=sorted((dict(name=k[:400],**v) for k,v in totals.items()),key=lambda r:r['device_us'],reverse=True)
        return dict(status='captured' if rows else 'no CUDA events',kernel_count=sum(r['calls'] for r in rows),total_event_us=sum(r['device_us'] for r in rows),top=rows[:40],note='Profiler event durations, not occupancy or exclusive critical path.')
    except Exception as e:return dict(status='unavailable',error=f'{type(e).__name__}: {str(e)[:500]}')


class HybridGroup:
    """Replace one contiguous group in an otherwise unchanged private replica.
    Retain native BF16 boundaries around the engine. All 50 blocks still run.
    No engine reuse outside its verified shape/timestep.
    """
    def __init__(self,replica,trt,runtime,manifest,group,device,ti,shape):
        from native_chain import TokenEngine
        self.replica=replica
        self.engine=None
        self.saved=[]
        self.old=None
        ranges=[tuple(r) for r in manifest['group_ranges']]
        if tuple(group) not in ranges or manifest['completed_blocks']!=50 or int(ti[0])!=manifest['ti'] or list(shape)!=manifest['input_shape']:raise ValueError('Hybrid manifest mismatch')
        self.lo,self.hi=group
        self.engine=TokenEngine(trt,runtime,manifest['engine_paths'][ranges.index(tuple(group))],shape,device)
    def __enter__(self):
        ctl=self.replica.controller
        self.old=ctl.assignments
        ctl.assignments={n:p for n,p in self.old.items() if not self.lo<=int(n.split('.')[1])<self.hi}
        for i in range(self.lo,self.hi):
            b=self.replica.core.visual_transformer_blocks[i]
            self.saved.append((b,'forward' in b.__dict__,b.__dict__.get('forward')))
            if i==self.lo:b.forward=lambda x,*args:self.engine(x.float()).to(x.dtype)
            else:b.forward=lambda x,*args:x
        return self
    def __exit__(self,*_):
        for b,had,fn in reversed(self.saved):
            if had:b.forward=fn
            else:del b.forward
        self.saved.clear()
        self.replica.controller.assignments=self.old
        self.old=None
    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine=None
