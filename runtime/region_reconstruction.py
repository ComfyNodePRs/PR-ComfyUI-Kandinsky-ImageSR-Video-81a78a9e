"""Experimental UHD temporal reconstruction. No reference pixels in candidate policy."""
import time
import numpy as np
import torch
from .temporal import _pair_motion, _transport_detail
from .sharpening import match_detail, _luma, _bands, _energy


def detail_candidate(anchor_src, anchor_y, current):
    import cv2
    motion, stats = _pair_motion(anchor_src, current)
    if motion is None or stats['photometric_mae'] > .045 or stats['trusted_fraction'] < .65:
        return None, None, stats
    H,W=anchor_y.shape[:2]
    base=cv2.resize(current.numpy(),(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
    detail,conf,targets=_transport_detail(anchor_src,anchor_y,motion,True)
    out,sharp=match_detail(np.clip(base+detail*conf[...,None],0,1),base,targets,conf)
    # Motion uncertainty and unresolved detail after bounded sharpening. Only
    # anchor-derived and current-source data, never the full-neural reference.
    tex=np.maximum(*[_energy(b) for b in _bands(_luma(base))])
    textured=np.clip((tex-.0015)/.006,0,1)
    actual=tuple(_energy(b) for b in _bands(_luma(out)))
    deficit=np.maximum(*[np.clip((t*.85-a)/np.maximum(t,.003),0,1) for t,a in zip(targets,actual)])
    risk=np.maximum((1-conf)*(.45+.55*textured),deficit*textured*conf)
    return torch.from_numpy(out),risk.astype(np.float32),dict(stats,**sharp)


def patch_plan(risk,budget=.30,cell=64):
    """Connected uncertain regions -> variable rectangular crops, context included.
    Hard padded neural area limit. Split large connected regions into chunks.
    Coordinates are integer output pixels, all inference dimensions aligned to 16.
    """
    import cv2
    H,W=risk.shape
    if H<128 or W<128:raise ValueError('Need >=128px image')
    gh,gw=(H+cell-1)//cell,(W+cell-1)//cell
    padded=np.pad(risk,((0,gh*cell-H),(0,gw*cell-W)),mode='edge')
    score=padded.reshape(gh,cell,gw,cell).mean((1,3))
    active=(score>.10).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(active,connectivity=8)
    boxes=[]
    for k in range(1,n):
        x,y,w,h,_=stats[k]
        for yy in range(y,y+h,8):
            for xx in range(x,x+w,8):
                yy2,xx2=min(y+h,yy+8),min(x+w,xx+8)
                local=(labels[yy:yy2,xx:xx2]==k)
                if not local.any():continue
                cy,cx=np.where(local)
                y0=(yy+int(cy.min()))*cell
                x0=(xx+int(cx.min()))*cell
                y1=min(H,(yy+int(cy.max())+1)*cell)
                x1=min(W,(xx+int(cx.max())+1)*cell)
                # Context at least 32px for tiny cores, 64px otherwise. A clipped
                # image boundary is legitimate; shift crop inward at edges.
                pad=32 if max(y1-y0,x1-x0)<=64 else 64
                ph=min(H//16*16,((y1-y0+2*pad+15)//16)*16)
                pw=min(W//16*16,((x1-x0+2*pad+15)//16)*16)
                py=max(0,min(y0-pad,H-ph))
                px=max(0,min(x0-pad,W-pw))
                # UHD dimensions divisible by 16 in width, but height 2160 also /16=135.
                weight=float(risk[y0:y1,x0:x1].sum())
                boxes.append(dict(y=py,x=px,h=ph,w=pw,core=[y0,x0,y1,x1],context=pad,score=weight,cost=ph*pw))
    boxes.sort(key=lambda b:(-b['score']/b['cost'],b['y'],b['x']))
    used=0
    selected=[]
    covered=np.zeros_like(risk,dtype=bool)
    for b in boxes:
        if used+b['cost']>budget*H*W or len(selected)>=24:continue
        y,x,Y,X=b['core']
        if covered[y:Y,x:X].all():continue
        selected.append(b)
        used+=b['cost']
        covered[y:Y,x:X]=True
    # Core coverage is measured on actionable risk, not all low background scores.
    mask=np.repeat(np.repeat(active,cell,0),cell,1)[:H,:W].astype(bool)
    total=float(risk[mask].sum())
    captured=float(risk[mask&covered].sum())
    return selected,dict(padded_pixels=used,padded_fraction=used/(H*W),core_fraction=float(covered.mean()),
                         actionable_fraction=float(mask.mean()),risk_coverage=captured/total if total else 1.,patch_count=len(selected))


def blend_patch(out, neural, risk, box):
    """Freeform risk-driven alpha with edge taper; no hard rectangular seams."""
    import cv2
    y,x,h,w=(box[k] for k in ('y','x','h','w'))
    H,W=out.shape[:2]
    y0,x0,y1,x1=box['core']
    m=np.zeros((h,w),np.float32)
    core=risk[y0:y1,x0:x1]
    m[y0-y:y1-y,x0-x:x1-x]=np.clip((core-.035)/.12,0,1)
    m=cv2.dilate(m,np.ones((25,25),np.uint8))
    m=cv2.GaussianBlur(m,(31,31),7)
    yy=np.arange(h,dtype=np.float32)
    xx=np.arange(w,dtype=np.float32)
    fy=np.ones(h,np.float32)
    fx=np.ones(w,np.float32)
    if y>0:fy=np.minimum(fy,yy/16)
    if y+h<H:fy=np.minimum(fy,(h-1-yy)/16)
    if x>0:fx=np.minimum(fx,xx/16)
    if x+w<W:fx=np.minimum(fx,(w-1-xx)/16)
    a=torch.from_numpy(np.clip(m*fy[:,None]*fx[None,:],0,1))[...,None]
    out[y:y+h,x:x+w].lerp_(neural,a)
    return float((a>.05).float().sum())


def temporal_rgb(source,prepared,session,repair,interrupt,interval=4):
    frames=[]
    events=[]
    anchor=None
    start=time.perf_counter()
    groups=[]
    group_start=start
    for i,src in enumerate(source):
        interrupt()
        tick=time.perf_counter()
        stats={}
        out=None
        reason='interval/initial'
        patches=[]
        if anchor is not None and i-anchor<interval:
            out,risk,stats=detail_candidate(source[anchor],frames[anchor],src)
            reason='motion rejection' if out is None else 'reuse'
            if out is not None:
                if repair:
                    patches,plan=patch_plan(risk)
                    stats.update(plan)
                    # Don't silently leave widespread unsupported regions unrepaired.
                    if plan['risk_coverage']<.80:
                        out=None
                        reason='patch budget rejected'
                    else:
                        for box in patches:
                            interrupt()
                            y,x,h,w=(box[k] for k in ('y','x','h','w'))
                            t=time.perf_counter()
                            neural=session.patch(prepared[i,y:y+h,x:x+w][None])[0]
                            box['wall_s']=time.perf_counter()-t
                            box['blended_pixels']=blend_patch(out,neural,risk,box)
                        reason='patch repair' if patches else 'reuse'
                elif stats['trusted_fraction']<.90:
                    out=None
                    reason='confidence refresh'
        if out is None:
            out=session.full(prepared[i:i+1])[0]
            anchor=i
            mode='neural'
        else:mode='repair' if repair and patches else 'reuse'
        frames.append(out)
        events.append(dict(stats,frame=i,anchor=anchor,mode=mode,reason=reason,patches=patches,wall_s=time.perf_counter()-tick))
        if (i+1)%4==0:
            groups.append(time.perf_counter()-group_start)
            group_start=time.perf_counter()
    return torch.stack(frames),dict(events=events,group_wall_s=groups,neural_frames=sum(e['mode']=='neural' for e in events),patch_calls=sum(len(e['patches']) for e in events if e['mode']=='repair'))


class VelocityReuse:
    """Anchor velocity field blended on a common stride-8 grid. Fresh source
    encoding/decoding always occurs. Unreliable tiles execute real NVFP4.
    """
    def __init__(self,replica,positions,window,hw,tile):
        self.replica=replica
        self.positions=positions
        self.windows=window
        self.H,self.W=hw
        self.th,self.tw=tile
        if any(v%8 for p in positions for v in p) or any(v%8 for v in (*hw,*tile)):raise ValueError('Unaligned latent grid')
        self.anchor=None
        self.index=0
        self.actual=0
        self.reused=0
    def start(self,motion=None):
        import cv2
        self.index=0
        self.warp=None
        self.good=None
        self.actual=0
        self.reused=0
        if motion is None:
            self.acc=torch.zeros(1,16,self.H//8,self.W//8)
            self.weights=torch.zeros(1,1,self.H//8,self.W//8)
            self.refresh=True
        else:
            self.refresh=False
            f,conf=motion
            h,w=conf.shape
            H,W=self.H//8,self.W//8
            flow=cv2.resize(f,(W,H),interpolation=cv2.INTER_LINEAR)
            yy,xx=np.mgrid[:H,:W].astype(np.float32)
            mx=xx+flow[...,0]*W/w
            my=yy+flow[...,1]*H/h
            c=cv2.resize(conf,(W,H),interpolation=cv2.INTER_AREA)
            self.good=(c>=.85)&(mx>=0)&(mx<=W-1)&(my>=0)&(my<=H-1)
            # 16 independent channels, exact same coordinate transform.
            self.warp=torch.from_numpy(np.stack([cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for a in self.anchor[0].numpy()]))[None]
    def __call__(self,core,z,ti):
        y,x=self.positions[self.index]
        win=self.windows[self.index]
        self.index+=1
        y//=8
        x//=8
        h,w=self.th//8,self.tw//8
        if tuple(z.shape)!=(1,16,h,w):raise RuntimeError('Unexpected latent shape')
        # Require confidence everywhere except negligible overlap-window edges.
        # Outside support is not allowed in the visible (weighted) interior.
        if not self.refresh and np.all(self.good[y:y+h,x:x+w] | (win[0,0].numpy()<.005)):
            self.reused+=1
            return self.warp[:,:,y:y+h,x:x+w]
        vel=self.replica(core,z,ti)
        self.actual+=1
        if self.refresh:
            self.acc[:,:,y:y+h,x:x+w]+=vel.detach().cpu().float()*win
            self.weights[:,:,y:y+h,x:x+w]+=win
        return vel
    def finish(self):
        if self.index!=len(self.positions):raise RuntimeError('Incomplete tile schedule')
        if self.refresh:
            if (self.weights<=0).any():raise RuntimeError('Incomplete anchor coverage')
            self.anchor=self.acc/self.weights
            self.acc=self.weights=None
        return dict(neural_tiles=self.actual,reused_tiles=self.reused)


def temporal_latent(source,prepared,session,interrupt,interval=4):
    fn=session.velocity_adapter()
    anchor=None
    frames=[]
    events=[]
    groups=[]
    group_start=time.perf_counter()
    for i,src in enumerate(source):
        interrupt()
        tick=time.perf_counter()
        motion=None
        stats={}
        if anchor is not None and i-anchor<interval:
            motion,stats=_pair_motion(source[anchor],src)
            if stats.get('photometric_mae',1)>.045 or stats.get('trusted_fraction',0)<.85:motion=None
        if motion is None:anchor=i
        fn.start(motion)
        frames.append(session.full(prepared[i:i+1],transformer=fn)[0])
        counts=fn.finish()
        events.append(dict(stats,**counts,frame=i,anchor=anchor,mode='neural' if motion is None else 'latent reuse',wall_s=time.perf_counter()-tick))
        if (i+1)%4==0:
            groups.append(time.perf_counter()-group_start)
            group_start=time.perf_counter()
    return torch.stack(frames),dict(events=events,group_wall_s=groups,neural_tiles=sum(e['neural_tiles'] for e in events),reused_tiles=sum(e['reused_tiles'] for e in events))
