"""Moving-footage UHD screen: source-only correspondence, bounded patch repair.
No full-reference output is used for scheduling or candidate reconstruction.
CPU DIS estimates motion at source resolution; HR transport/sharpen run on CUDA.
"""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from .temporal import _pair_motion

CELL=64
CONTEXT=64
SIZES=(256,384,512,768)


def _nchw(x,device):
    return x.to(device=device,dtype=torch.float32).permute(2,0,1)[None].contiguous()


def _blur(x,k,sigma):
    t=torch.arange(k,device=x.device,dtype=x.dtype)-(k-1)/2
    a=torch.exp(-t.square()/(2*sigma*sigma))
    a=a/a.sum()
    c=x.shape[1]
    p=k//2
    # Separable filters, no large unfold workspace.
    x=F.conv2d(F.pad(x,(p,p,0,0),mode='replicate'),a.view(1,1,1,k).expand(c,1,1,k).contiguous(),groups=c)
    return F.conv2d(F.pad(x,(0,0,p,p),mode='replicate'),a.view(1,1,k,1).expand(c,1,k,1).contiguous(),groups=c)


def _luma(x):return x[:,0:1]*.2126+x[:,1:2]*.7152+x[:,2:3]*.0722


def _bands(x):
    a=_blur(x,5,.75)
    b=_blur(x,9,1.5)
    return x-a,a-b


def _energy(x):return _blur(x.square(),15,3).clamp_min(0).sqrt()


def _grid(f,H,W,device):
    h,w=f.shape[:2]
    flow=F.interpolate(_nchw(torch.from_numpy(f),device),size=(H,W),mode='bilinear',align_corners=False)
    x=torch.arange(W,device=device,dtype=torch.float32)[None,None,:]+flow[:,0]*W/w
    y=torch.arange(H,device=device,dtype=torch.float32)[None,:,None]+flow[:,1]*H/h
    valid=(x>=0)&(x<=W-1)&(y>=0)&(y<=H-1)
    grid=torch.stack((2*x/max(W-1,1)-1,2*y/max(H-1,1)-1),dim=-1)
    fx=x-x.floor()
    fy=y-y.floor()
    amount=.65*(1-(1-4*fx*(1-fx))*(1-4*fy*(1-fy)))
    return grid,valid[:,None],amount[:,None]


def _sample(x,grid,mode='bilinear'):
    return F.grid_sample(x,grid,mode=mode,padding_mode='zeros',align_corners=True)


def _erode(x,k):
    return 1-F.max_pool2d(F.max_pool2d(1-x,(1,k),1,(0,k//2)),(k,1),1,(k//2,0))


@torch.inference_mode()
def transport(anchor_base,anchor_neural,motion,device,provenance=None):
    """Warp residual, confidence, and source-independent detail envelopes.
    Provenance, when supplied, identifies ONLY directly reconstructed pixels.
    """
    H,W=anchor_neural.shape[:2]
    f,conf=motion
    grid,valid,amount=_grid(f,H,W,device)
    c=torch.from_numpy(conf)[None,None].to(device=device,dtype=torch.float32)
    alpha=F.interpolate(c,size=(H,W),mode='bilinear',align_corners=False)
    alpha*=F.interpolate((c>0).float(),size=(H,W),mode='nearest')*valid
    y=_nchw(anchor_neural,device)
    base=_nchw(anchor_base,device)
    residual=y-base
    if provenance is not None:
        mask=provenance[None,None].to(device=device,dtype=torch.float32)
        # Erode enough to exclude the Gaussian envelope and bicubic support
        # across unknown pixels. Never reuse a previously warped pixel as neural.
        safe=_erode(mask,31)
        alpha*=(_sample(safe,grid)>.999)
        residual*=mask
    warp=_sample(residual,grid,'bicubic')
    warp+=(warp-_blur(warp,3,.65)).mul(amount).clamp(-2/255,2/255)
    targets=torch.cat([_sample(_energy(b),grid) for b in _bands(_luma(y))],1)
    return warp,alpha,targets


@torch.inference_mode()
def choose_detail(candidates):
    """Choose one source at each pixel, not an average that erases phase.
    Equal-confidence conflicts become repair requests, not invented texture.
    Each candidate is (residual, confidence, target bands, reference index).
    """
    best=conf=targets=owner=conflict=None
    for detail,c,t,idx in candidates:
        if best is None:
            best,conf,targets=detail,c,t
            owner=torch.full_like(c,idx,dtype=torch.int16)
            conflict=torch.zeros_like(c,dtype=torch.bool)
            continue
        disagree=(conf>.2)&(c>.2)&(_blur((best-detail).abs().mean(1,keepdim=True),5,1)>.045)
        ambiguous=disagree&((conf-c).abs()<.20)
        # A third independently reconstructed source can resolve a prior conflict
        # only by exceeding its previous confidence by .20.
        take=(c>conf)&(~conflict | (c>=conf+.20))
        best=torch.where(take,detail,best)
        targets=torch.where(take,t,targets)
        owner=torch.where(take,torch.full_like(owner,idx),owner)
        conflict=(conflict&~take)|ambiguous
        conf=torch.maximum(conf,c)
    return best,conf.masked_fill(conflict,0),targets,owner,conflict


@torch.inference_mode()
def sharpen_and_risk(base,detail,conf,targets):
    out=(base+detail*conf).clamp(0,1)
    y=_luma(out)
    bands=_bands(y)
    src_bands=_bands(_luma(base))
    energies=[_energy(b) for b in src_bands]
    safe=_erode((conf>=.85).float(),19)*((conf-.85)/.15).clamp(0,1)
    correction=torch.zeros_like(y)
    for j,(b,e,cap) in enumerate(zip(bands,energies,(.65,.40))):
        a=_energy(b)
        texture=((e-.002)/.006).clamp(0,1)*((a-.002)/.004).clamp(0,1)
        gain=_blur(((targets[:,j:j+1]*.95-a)/a.clamp_min(.004)).clamp(0,cap)*texture*safe,9,2)*safe
        correction+=gain*b
    correction=correction.clamp(-4/255,4/255)
    hi=F.max_pool2d(y,3,1,1)
    lo=-F.max_pool2d(-y,3,1,1)
    correction=torch.maximum(torch.minimum(correction,hi-y+1/255),lo-y-1/255)
    out=(out+correction).clamp(0,1)
    tex=((torch.maximum(*energies)-.0015)/.006).clamp(0,1)
    actual=[_energy(b) for b in _bands(_luma(out))]
    deficit=torch.maximum(*[((targets[:,j:j+1]*.85-a)/targets[:,j:j+1].clamp_min(.003)).clamp(0,1) for j,a in enumerate(actual)])
    risk=torch.maximum((1-conf)*(.45+.55*tex),deficit*tex*conf)
    return out,risk,(conf<.20)


def _cell_sum(a,cell=CELL):
    h,w=a.shape
    gh,gw=math.ceil(h/cell),math.ceil(w/cell)
    return np.pad(a,((0,gh*cell-h),(0,gw*cell-w))).reshape(gh,cell,gw,cell).sum((1,3))


def _rect_sums(a,rects):
    q=np.pad(a.cumsum(0).cumsum(1),((1,0),(1,0)))
    y,x,Y,X=rects.T
    return q[Y,X]-q[y,X]-q[Y,x]+q[y,x]


def cost_plan(risk,mandatory,costs,budget,cell=CELL,max_patches=32):
    """Greedy marginal risk/time on aligned core rectangles, padded square buckets.
    Costs are measured warm inference seconds for each exact bucket, with margin.
    Coverage is computed again at actual pixel resolution before delivery.
    """
    H,W=risk.shape
    if mandatory.shape!=(H,W) or H%16 or W%16:raise ValueError('Aligned RGB output required')
    sums=_cell_sum(risk,cell)
    hard=_cell_sum(mandatory.astype(np.float32),cell)
    area=_cell_sum(np.ones_like(risk),cell)
    gh,gw=sums.shape
    active=(sums/area>.10)|(hard/area>.02)
    mask=np.repeat(np.repeat(active,cell,0),cell,1)[:H,:W]
    actionable=mask|mandatory
    # Do not hide low-confidence pixels in otherwise flat regions.
    mass=np.where(actionable,risk,0).astype(np.float32)
    objective=_cell_sum(mass+mandatory.astype(np.float32),cell)
    total=float(mass.sum())
    hard_total=int(mandatory.sum())
    covered=np.zeros((H,W),bool)
    boxes=[]
    rects=[]
    prices=[]
    for size in SIZES:
        if size not in costs or size>min(H,W) or not math.isfinite(costs[size]) or costs[size]<=0:continue
        # Fixed size buckets, min 64px context except at image edges.
        n=max(1,(size-2*CONTEXT)//cell)
        for gy in range(gh):
            for gx in range(gw):
                gy1,gx1=min(gh,gy+n),min(gw,gx+n)
                y,x,Y,X=gy*cell,gx*cell,min(H,gy1*cell),min(W,gx1*cell)
                py=max(0,min(y-CONTEXT,H-size))
                px=max(0,min(x-CONTEXT,W-size))
                # Include whole core and context unless clipped by true image edge.
                if Y>py+size or X>px+size:continue
                boxes.append(dict(y=py,x=px,h=size,w=size,core=[y,x,Y,X],context=CONTEXT,predicted_wall_s=float(costs[size])))
                rects.append((gy,gx,gy1,gx1))
                prices.append(float(costs[size]))
    selected=[]
    used=0.
    remaining=objective.copy()
    if boxes:
        rects=np.asarray(rects)
        prices=np.asarray(prices)
        for _ in range(max_patches):
            gains=_rect_sums(remaining,rects)
            scores=np.where(prices<=budget-used+1e-9,gains/prices,-1.)
            i=int(scores.argmax())
            if scores[i]<=1e-6:break
            b=dict(boxes[i])
            b['marginal_score']=float(gains[i])
            selected.append(b)
            used+=prices[i]
            gy,gx,GY,GX=rects[i]
            remaining[gy:GY,gx:GX]=0
            y,x,Y,X=b['core']
            covered[y:Y,x:X]=True
            rc=float(mass[covered].sum()/total) if total else 1.
            hc=float((mandatory&covered).sum()/hard_total) if hard_total else 1.
            if rc>=.90 and hc>=.98:break
    return selected,dict(predicted_patch_wall_s=used,budget_wall_s=float(budget),padded_pixels=sum(b['h']*b['w'] for b in selected),core_fraction=float(covered.mean()),actionable_fraction=float(actionable.mean()),mandatory_fraction=hard_total/(H*W),risk_coverage=float(mass[covered].sum()/total) if total else 1.,mandatory_coverage=float((mandatory&covered).sum()/hard_total) if hard_total else 1.,patch_count=len(selected))


def apply_patch(out,neural,risk,mandatory,box,provenance,neural_canvas):
    import cv2
    y,x,h,w=(box[k] for k in ('y','x','h','w'))
    Y,X=out.shape[:2]
    a,b,A,B=box['core']
    mask=np.zeros((h,w),np.float32)
    local=np.clip((risk[a:A,b:B]-.035)/.12,0,1)
    local=np.maximum(local,mandatory[a:A,b:B])
    mask[a-y:A-y,b-x:B-x]=local
    mask=cv2.dilate(mask,np.ones((25,25),np.uint8))
    mask=cv2.GaussianBlur(mask,(31,31),7)
    # Preserve the hard-invalid core at full replacement opacity. Context
    # margins prevent this override from introducing hard patch-edge seams.
    mask[a-y:A-y,b-x:B-x]=np.maximum(mask[a-y:A-y,b-x:B-x],mandatory[a:A,b:B])
    yy=np.arange(h,dtype=np.float32)
    xx=np.arange(w,dtype=np.float32)
    fy=np.ones(h,np.float32)
    fx=np.ones(w,np.float32)
    if y>0:fy=np.minimum(fy,yy/16)
    if y+h<Y:fy=np.minimum(fy,(h-1-yy)/16)
    if x>0:fx=np.minimum(fx,xx/16)
    if x+w<X:fx=np.minimum(fx,(w-1-xx)/16)
    alpha=torch.from_numpy(np.clip(mask*fy[:,None]*fx[None,:],0,1))
    out[y:y+h,x:x+w].lerp_(neural,alpha[...,None])
    # Store raw neural values only, not the blended result. Core restriction
    # avoids using padding or near-edge pixels as independent refresh anchors.
    valid=torch.zeros_like(alpha,dtype=torch.bool)
    valid[a-y:A-y,b-x:B-x]=True
    valid&=alpha>=.98
    neural_canvas[y:y+h,x:x+w][valid]=neural[valid]
    provenance[y:y+h,x:x+w]|=valid
    return int(valid.sum())


@torch.inference_mode()
def propose(source,prepared,refs,i,device):
    """No global coverage threshold. Gross cuts/nonfinite flow are excluded;
    low local confidence always remains actionable repair risk.
    refs: (index, independently reconstructed RGB, optional neural-only mask).
    """
    tick=time.perf_counter()
    candidates=[]
    stats=[]
    if torch.device(device).type=='cuda':
        free=int(torch.cuda.mem_get_info(device)[0])+max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))
        if free<3*1024**3:raise RuntimeError('GPU detail transport requires >=3 GiB estimated scratch headroom')
    base=_nchw(prepared[i],device)
    for j,y,mask in refs:
        motion,info=_pair_motion(source[j],source[i])
        stats.append(dict(anchor=j,regional=mask is not None,**info))
        if motion is None or (info['photometric_mae']>.12 and info['trusted_fraction']<.15):continue
        d,c,t=transport(prepared[j],y,motion,device,mask)
        candidates.append((d,c,t,j))
    if not candidates:return None,None,None,dict(references=stats,proposal_wall_s=time.perf_counter()-tick)
    d,c,t,owner,conflict=choose_detail(candidates)
    out,risk,mandatory=sharpen_and_risk(base,d,c,t)
    owners={str(j):float(((owner==j)&(c>=.20)).float().mean()) for j,_,_ in refs}
    result=out[0].permute(1,2,0).contiguous().cpu()
    r=risk[0,0].cpu().numpy()
    m=mandatory[0,0].cpu().numpy()
    info=dict(references=stats,proposal_wall_s=time.perf_counter()-tick,confidence_fraction=float((c>=.85).float().mean()),conflict_fraction=float(conflict.float().mean()),anchor_support_fractions=owners)
    return result,r,m,info


@torch.inference_mode()
def adaptive_sequence(source,prepared,session,costs,full_frame_s,interrupt,*,bidirectional=False,interval=8,proposer=propose,sync=lambda _:None):
    """One adaptive engine. Compare causal and bounded lookahead scheduling.
    Future anchors are rendered and charged to this run before use. Region
    refreshes are from the preceding frame's directly reconstructed patches only.
    """
    n=len(source)
    frames=[]
    events=[]
    groups=[]
    past=None
    future={}
    regional=None
    start=time.perf_counter()
    gstart=start
    if not n or interval<2:raise ValueError('Invalid interval')
    if bidirectional:
        # One endpoint per bounded window; do not access a full-reference render.
        for j in range(interval-1,n,interval):
            interrupt()
            t=time.perf_counter()
            future[j]=(session.full(prepared[j:j+1])[0],time.perf_counter()-t)
        if n-1 not in future:
            j=n-1
            interrupt()
            t=time.perf_counter()
            future[j]=(session.full(prepared[j:j+1])[0],time.perf_counter()-t)
    precompute=time.perf_counter()-start if bidirectional else 0.
    for i in range(n):
        interrupt()
        tick=time.perf_counter()
        out=None
        patches=[]
        info={}
        mode='neural'
        reason='initial/interval'
        next_regional=None
        prepaid=0.
        if i in future:
            out,prepaid=future.pop(i)
            past=i
            reason='scheduled lookahead anchor'
        elif past is not None and i-past<interval:
            refs=[(past,frames[past],None)]
            if bidirectional and future:
                j=min(future)
                refs.append((j,future[j][0],None))
            if regional is not None:refs.append(regional)
            out,risk,mandatory,info=proposer(source,prepared,refs,i,session.device)
            sync(session.device)
            if out is not None:
                # Time budget rather than area: maintain 15% predicted savings
                # against full-frame control, including measured reuse overhead.
                budget=max(0.,.85*full_frame_s-(time.perf_counter()-tick))
                patches,plan=cost_plan(risk,mandatory,costs,budget)
                info.update(plan)
                if plan['risk_coverage']<.90 or plan['mandatory_coverage']<.98 or time.perf_counter()-tick+plan['predicted_patch_wall_s']>.85*full_frame_s:
                    out=None
                    reason='local coverage/time gate'
                    patches=[]
                elif not patches:
                    mode='reuse'
                    reason='local confidence accepted'
                else:
                    provenance=torch.zeros(prepared.shape[1:3],dtype=torch.bool)
                    canvas=torch.zeros_like(out)
                    mode='repair'
                    reason='cost-aware local repair'
                    for box in patches:
                        interrupt()
                        y,x,h,w=(box[k] for k in ('y','x','h','w'))
                        t=time.perf_counter()
                        neural=session.patch(prepared[i:i+1,y:y+h,x:x+w])[0]
                        box['wall_s']=time.perf_counter()-t
                        box['direct_neural_pixels']=apply_patch(out,neural,risk,mandatory,box,provenance,canvas)
                    info['regional_refresh_fraction']=float(provenance.float().mean())
                    info['actual_patch_wall_s']=sum(b['wall_s'] for b in patches)
                    # Keep only this generation of raw neural patch pixels.
                    if provenance.any():next_regional=(i,canvas,provenance)
            else:reason='no valid correspondence'
        if out is None:
            out=session.full(prepared[i:i+1])[0]
            past=i
            mode='neural'
        regional=next_regional
        if out.shape!=prepared[i].shape or not torch.isfinite(out).all():raise RuntimeError('Invalid adaptive output')
        frames.append(out)
        events.append(dict(info,frame=i,mode=mode,reason=reason,past_anchor=past,patches=patches,prepaid_anchor_wall_s=prepaid,wall_s=time.perf_counter()-tick+prepaid))
        if (i+1)%4==0:
            groups.append(time.perf_counter()-gstart)
            gstart=time.perf_counter()
    if n%4:groups.append(time.perf_counter()-gstart)
    if future:raise RuntimeError('Undelivered future anchors')
    return torch.stack(frames),dict(events=events,group_wall_s=groups,neural_frames=sum(e['mode']=='neural' for e in events),patch_calls=sum(len(e['patches']) for e in events),lookahead=bidirectional,interval=interval,lookahead_precompute_wall_s=precompute,patch_costs_s={str(k):v for k,v in costs.items()},full_frame_budget_reference_s=full_frame_s,group_timing_note='Lookahead preparation charged to first group; total wall is the primary throughput measure.')
