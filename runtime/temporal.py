"""Diagnostic-only motion-guided RGB residual reuse; no reduced latent grids.
Use keyframe-to-current direct warps (never recursively warp reused output).
CPU OpenCV flow and confidence gating are included in measured candidate wall.
"""
import time
import numpy as np
import torch
from .sharpening import match_detail, target_energy


def residual_reuse(anchor_src, anchor_output, current_src, method="legacy", sharpen=False):
    import cv2
    if method not in ("legacy", "cubic", "phase-detail"):
        raise ValueError("Unknown residual transfer method")
    a=anchor_src.detach().cpu().float().numpy()[...,:3]
    b=current_src.detach().cpu().float().numpy()[...,:3]
    y=anchor_output.detach().cpu().float().numpy()[...,:3]
    h,w=b.shape[:2]
    H,W=y.shape[:2]
    # Native source resolution, current->anchor plus reciprocal flow.
    ga=cv2.cvtColor(np.clip(a*255+.5,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    gb=cv2.cvtColor(np.clip(b*255+.5,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f=dis.calc(gb,ga,None)
    r=dis.calc(ga,gb,None)
    if not np.isfinite(f).all() or not np.isfinite(r).all():
        return None,{'trusted_fraction':0.,'reason':'nonfinite flow'}
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    mx=xx+f[...,0]
    my=yy+f[...,1]
    valid=(mx>=0)&(mx<=w-1)&(my>=0)&(my<=h-1)
    ar=cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    rf=cv2.remap(r,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    fb=np.linalg.norm(f+rf,axis=-1)
    photo=np.abs(b-ar).mean(-1)
    good=valid&(fb<1.5)&(photo<.055)
    coverage=float(good.mean())
    p=float(photo.mean())
    stats={'trusted_fraction':coverage,'photometric_mae':p,'fb_mean_px':float(fb.mean())}
    # Whole-frame refresh if too much motion, disocclusion or photometric change.
    if coverage<.90 or p>.045:
        return None,dict(stats,reason='confidence refresh')
    # Soft confidence taper around uncertain/occluded locations. Do not reuse untrusted residual.
    conf=np.clip((1.5-fb)/.75,0,1)*np.clip((.055-photo)/.025,0,1)*valid
    if method != "legacy":
        # Retain full detail in confidently matched interiors; taper only near
        # the original rejection thresholds. Keep identical hard refresh gate.
        conf=np.clip((1.5-fb)/.45,0,1)*np.clip((.055-photo)/.012,0,1)*valid
    conf=cv2.GaussianBlur(conf.astype(np.float32),(5,5),0)*good
    base_a=cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
    base_b=cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
    residual=y-base_a
    F=cv2.resize(f,(W,H),interpolation=cv2.INTER_LINEAR)
    Y,X=np.mgrid[:H,:W].astype(np.float32)
    map_x=X+F[...,0]*(W/w)
    map_y=Y+F[...,1]*(H/h)
    warp=warp_residual(residual,map_x,map_y,method)
    alpha=cv2.resize(conf,(W,H),interpolation=cv2.INTER_LINEAR)[...,None]
    out=np.clip(base_b+warp*alpha,0,1)
    if sharpen:
        tick=time.perf_counter()
        safe=alpha[...,0]*cv2.resize(good.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
        out,sharp_stats=match_detail(out,base_b,target_energy(y,map_x,map_y),safe)
        sharp_stats['sharpen_wall_s']=time.perf_counter()-tick
        stats.update(sharp_stats)
    return torch.from_numpy(out),dict(stats,reason='reuse',mean_confidence=float(conf.mean()),transfer_method=method)


def warp_residual(residual, map_x, map_y, method):
    """Preserve transported detail, never sharpen the bicubic source itself.

    Phase-detail uses Lanczos interpolation and bounded subpixel-only high-band
    compensation. It is experimental, not a guarantee of correct texture.
    """
    import cv2
    mode={"legacy":cv2.INTER_LINEAR,"cubic":cv2.INTER_CUBIC,"phase-detail":cv2.INTER_LANCZOS4}[method]
    warp=cv2.remap(residual,map_x,map_y,mode,borderMode=cv2.BORDER_CONSTANT)
    if method == "phase-detail":
        # Fractional displacement is where interpolation suppresses detail.
        # Zero correction at integral coordinates, smoothly rising to a maximum
        # of 0.65 at half-pixel phases on both axes. Cap RGB correction to 2/255.
        fx=map_x-np.floor(map_x)
        fy=map_y-np.floor(map_y)
        amount=.65*(1-(1-4*fx*(1-fx))*(1-4*fy*(1-fy)))
        high=warp-cv2.GaussianBlur(warp,(3,3),.65)
        correction=np.clip(high*amount[...,None],-2/255,2/255)
        warp=warp+correction
    return warp


def temporal_candidate(source, render, interval, interrupt, sync, log, reuse=residual_reuse):
    if interval not in (2,4,8): raise ValueError('Invalid refresh interval')
    if len(source)==0 or len(source)>8 or source.shape[-1]!=3: raise ValueError('Temporal screen needs 1-8 RGB frames')
    out=[]
    events=[]
    neural=[]
    anchor=None
    anchor_src=None
    anchor_y=None
    sync()
    start=time.perf_counter()
    for i,frame in enumerate(source):
        interrupt()
        tick=time.perf_counter()
        stats={}
        y=None
        reason='initial' if anchor is None else 'interval refresh'
        if anchor is not None and i-anchor<interval:
            y,stats=reuse(anchor_src,anchor_y,frame)
            reason=stats.get('reason','confidence refresh')
        flow_s=time.perf_counter()-tick
        if y is None:
            yb,row=render(source[i:i+1])
            y=yb[0].detach().cpu().float()
            anchor=i
            anchor_src=frame
            anchor_y=y
            neural.append(row)
            mode='neural'
        else: mode='reuse'
        sync()
        out.append(y)
        events.append(dict(stats,frame=i,anchor=anchor,mode=mode,reason=reason,flow_wall_s=flow_s,wall_s=time.perf_counter()-tick))
        log(f'Temporal interval {interval}: frame {i+1}/{len(source)} {mode} ({reason})')
    result=torch.stack(out)
    sync()
    wall=time.perf_counter()-start
    return result,{'wall_s':wall,'fps':len(source)/wall,'frames':len(source),'neural_frames':len(neural),'reused_frames':len(source)-len(neural),'max_refresh_interval':interval,'events':events,'neural_runs':neural}



# Independent look-ahead candidate. The v0.1.4 one-way implementations above
# remain byte-identical to the previous archive.
def _pair_motion(anchor, current):
    """Source-resolution direct flow; retain local masks even if coverage is low."""
    import cv2
    a=anchor.detach().cpu().float().numpy()[...,:3]
    b=current.detach().cpu().float().numpy()[...,:3]
    h,w=b.shape[:2]
    ga=cv2.cvtColor(np.clip(a*255+.5,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    gb=cv2.cvtColor(np.clip(b*255+.5,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f=dis.calc(gb,ga,None)
    r=dis.calc(ga,gb,None)
    if not np.isfinite(f).all() or not np.isfinite(r).all():
        return None,dict(trusted_fraction=0.,photometric_mae=1.,reason='nonfinite flow')
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    mx=xx+f[...,0]
    my=yy+f[...,1]
    valid=(mx>=0)&(mx<=w-1)&(my>=0)&(my<=h-1)
    ar=cv2.remap(a,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    rf=cv2.remap(r,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    fb=np.linalg.norm(f+rf,axis=-1)
    photo=np.abs(b-ar).mean(-1)
    good=valid&(fb<1.5)&(photo<.055)
    conf=np.clip((1.5-fb)/.45,0,1)*np.clip((.055-photo)/.012,0,1)*valid
    conf=cv2.GaussianBlur(conf.astype(np.float32),(5,5),0)*good
    return (f,conf),dict(trusted_fraction=float(good.mean()),photometric_mae=float(photo.mean()),fb_mean_px=float(fb.mean()),mean_confidence=float(conf.mean()))


def _unsupported_gate(support):
    """Reject concentrated holes as well as widespread missing support.

    Local blocks are on source grid for flow coverage, HR grid for disagreement.
    Normalized 8x8 spatial partition; thresholds are experimental.
    """
    h,w=support.shape
    bad=1.-float(support.mean())
    worst=max(1.-float(block.mean()) for strip in np.array_split(support,min(8,h),axis=0)
              for block in np.array_split(strip,min(8,w),axis=1))
    return bad>.10 or worst>.35, dict(unsupported_fraction=bad,worst_block_unsupported=worst)


def _transport_detail(anchor, neural, motion, sharpen=False):
    import cv2
    f,conf=motion
    h,w=conf.shape
    H,W=neural.shape[:2]
    a=anchor.detach().cpu().float().numpy()[...,:3]
    y=neural.detach().cpu().float().numpy()[...,:3]
    residual=y-cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
    F=cv2.resize(f,(W,H),interpolation=cv2.INTER_LINEAR)
    Y,X=np.mgrid[:H,:W].astype(np.float32)
    mx=X+F[...,0]*(W/w)
    my=Y+F[...,1]*(H/h)
    alpha=cv2.resize(conf,(W,H),interpolation=cv2.INTER_LINEAR)
    # Do not let interpolation leak confidence across a hard-invalid source pixel.
    alpha*=cv2.resize((conf>0).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
    alpha*=((mx>=0)&(mx<=W-1)&(my>=0)&(my<=H-1))
    warp=warp_residual(residual,mx,my,'phase-detail')
    return (warp,alpha,target_energy(y,mx,my)) if sharpen else (warp,alpha)


def _fuse_details(base, previous, following, t, sharpen=False):
    """Frequency-selective fusion, not RGB frame interpolation.

    Distance weights choose a reference, never halve its detail amplitude.
    Reject material disagreement; mask small contradictory regions.
    """
    import cv2
    p,cp=previous[:2]
    n,cn=following[:2]
    cp=cp.copy()
    cn=cn.copy()
    cp[cp<=.2]=0
    cn[cn<=.2]=0
    both=(cp>.2)&(cn>.2)
    # Smooth absolute residual disagreement, rather than signed difference.
    delta=cv2.GaussianBlur(np.abs(p-n).mean(-1),(5,5),0)
    conflict=both&(delta>.045)
    # If one match is clearly stronger, use it; otherwise suppress both.
    cp[conflict&(cp<cn+.20)]=0
    cn[conflict&(cn<previous[1]+.20)]=0
    supported=np.maximum(cp,cn)>.2
    reject,info=_unsupported_gate(supported)
    info.update(conflict_fraction=float(conflict.mean()),overlap_fraction=float(both.mean()),
                mean_confidence_previous=float(cp.mean()),mean_confidence_next=float(cn.mean()))
    if reject:
        return None,dict(info,reason='local support/disagreement refresh')
    wp=cp*(1-t)
    wn=cn*t
    denom=np.maximum(wp+wn,1e-8)
    # Mask-normalized low band avoids filtering invalid samples into valid detail.
    def split(detail,confidence):
        mask=(confidence>0).astype(np.float32)
        low=cv2.GaussianBlur(detail*mask[...,None],(5,5),1.0)/np.maximum(cv2.GaussianBlur(mask,(5,5),1.0),1e-6)[...,None]
        return low,detail-low
    lp,hp=split(p,cp)
    ln,hn=split(n,cn)
    low=(lp*wp[...,None]+ln*wn[...,None])/denom[...,None]
    high=np.where((wp>=wn)[...,None],hp,hn)
    # Preserve amplitude for fully trusted identical references, even at midpoint.
    # High band uses the chosen side's confidence, not the temporal weight.
    high_conf=np.where(wp>=wn,cp,cn)
    residual=low*np.maximum(cp,cn)[...,None]+high*high_conf[...,None]
    residual*=supported[...,None]
    out=np.clip(base+residual,0,1)
    info.update(reason='bidirectional reuse',previous_only_fraction=float(((cp>.2)&(cn<=.2)).mean()),
                next_only_fraction=float(((cn>.2)&(cp<=.2)).mean()))
    if sharpen:
        # Same side as the high-band fusion; don't average unrelated sharpness envelopes.
        targets=tuple(np.where(wp>=wn,a,b) for a,b in zip(previous[2],following[2]))
        safe=np.where(wp>=wn,cp,cn)*(~conflict)
        out,sharp_stats=match_detail(out,base,targets,safe)
        info.update(sharp_stats)
    return out,info


def bidirectional_temporal_candidate(source, render, interval, interrupt, sync, log, method='phase-detail', sharpen=False, adaptive=False):
    """Eight-frame diagnostic with independent anchors and hard segment boundaries."""
    import cv2
    if adaptive and not sharpen: raise ValueError('Adaptive mode requires sharpening')
    if method!='phase-detail' or interval not in (2,4,8): raise ValueError('Invalid bidirectional parameters')
    if not 1<=len(source)<=8 or source.ndim!=4 or source.shape[-1]!=3: raise ValueError('Temporal screen needs 1-8 RGB frames')
    sync()
    start=time.perf_counter()
    src=source.detach().cpu().float()
    count=len(src)
    outputs=[None]*count
    events=[None]*count
    neural=[]
    boundaries=[]
    adjacent=[]
    anchor_reasons={0:'initial'}
    # Explicit adjacent discontinuity scan, independent of keyframe schedule.
    # Conservative: a large motion/lighting change may also split the segment.
    for i in range(1,count):
        interrupt()
        motion,stats=_pair_motion(src[i-1],src[i])
        del motion
        cut=stats['trusted_fraction']<.45 or stats['photometric_mae']>.10
        adjacent.append(dict(stats,before=i-1,after=i,hard_boundary=cut))
        if cut:
            boundaries.append(i)
            anchor_reasons[i-1]='pre-transition anchor'
            anchor_reasons[i]='post-transition anchor'
    anchor_reasons.setdefault(count-1,'end anchor')
    # Source-only adaptive schedule. Never perform a provisional HR warp.
    prev=0
    for i in range(1,count):
        interrupt()
        if i not in anchor_reasons:
            if i-prev>=interval: anchor_reasons[i]='interval refresh'
            else:
                if i-prev==1: stats=adjacent[i-1]
                else:
                    motion,stats=_pair_motion(src[prev],src[i])
                    del motion
                if stats['trusted_fraction']<.90 or stats['photometric_mae']>.045:
                    anchor_reasons[i]='confidence anchor'
        if i in anchor_reasons: prev=i
    planning_s=time.perf_counter()-start
    def refresh(i,reason,extra=None):
        interrupt()
        tick=time.perf_counter()
        y,row=render(source[i:i+1])
        sync()
        outputs[i]=y[0].detach().cpu().float()
        neural.append(row)
        events[i]=dict(extra or {},frame=i,anchor=i,mode='neural',reason=reason,neural_wall_s=time.perf_counter()-tick)
        log(f'Bidirectional frame {i+1}/{count}: neural ({reason})')
    # Render independently, not from the all-neural control.
    anchors=sorted(anchor_reasons)
    for i in anchors: refresh(i,anchor_reasons[i])
    # Every intermediate frame is bracketed by anchors in its own segment.
    # If fusion fails, the new neural frame becomes an anchor for later frames.
    for i in range(count):
        if events[i] is not None: continue
        interrupt()
        tick=time.perf_counter()
        p=max(j for j in anchors if j<i)
        n=min(j for j in anchors if j>i)
        info=dict(anchor_prev=p,anchor_next=n)
        if any(p<j<=n for j in boundaries):
            refresh(i,'hard boundary refresh',info)
            anchors.append(i)
            continue
        pm,ps=_pair_motion(src[p],src[i])
        cached_past=None
        # Hybrid: use the original direct past transport when support is exceptionally
        # strong, else preserve the full two-way local safety path. No next flow on fast path.
        if adaptive and pm is not None and ps['trusted_fraction']>=.95 and ps['photometric_mae']<=.02 and ps['mean_confidence']>=.90:
            reject,_=_unsupported_gate(pm[1]>.2)
            if not reject:
                H,W=outputs[p].shape[:2]
                base=cv2.resize(src[i].numpy(),(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
                past=_transport_detail(src[p],outputs[p],pm,sharpen=True)
                fused=np.clip(base+past[0]*past[1][...,None],0,1)
                fused,sharp_stats=match_detail(fused,base,past[2],past[1])
                if sharp_stats['remaining_detail_deficit_fraction']<=.25:
                    outputs[i]=torch.from_numpy(fused)
                    events[i]=dict(info,**sharp_stats,previous_motion=ps,frame=i,mode='reuse',reuse_mode='adaptive-previous-only',reason='strong past support and adequate detail',flow_fusion_wall_s=time.perf_counter()-tick)
                    log(f'Hybrid frame {i+1}/{count}: strong past support and adequate detail')
                    continue
                cached_past=past
                info['adaptive_past_deficit_fraction']=sharp_stats['remaining_detail_deficit_fraction']
                del fused,past
        nm,ns=_pair_motion(src[n],src[i])
        info.update(previous_motion=ps,next_motion=ns)
        # Gross mismatch on either side cannot contribute residual; complementary
        # locally supported sides may still combine if neither crosses a boundary.
        if pm is not None and (ps['trusted_fraction']<.45 or ps['photometric_mae']>.10): pm=None
        if nm is not None and (ns['trusted_fraction']<.45 or ns['photometric_mae']>.10): nm=None
        H,W=outputs[p].shape[:2]
        base=cv2.resize(src[i].numpy(),(W,H),interpolation=cv2.INTER_CUBIC).clip(0,1)
        if pm is None and nm is None:
            fused=None
            detail=dict(reason='no reliable reference')
        else:
            support=np.maximum(pm[1] if pm is not None else 0,nm[1] if nm is not None else 0)>.2
            reject,detail=_unsupported_gate(support)
            if reject:
                fused=None
                detail['reason']='source support refresh'
            else:
                empty=(np.zeros_like(base),np.zeros(base.shape[:2],np.float32))
                if sharpen: empty=(*empty,(np.zeros_like(empty[1]),np.zeros_like(empty[1])))
                past=(cached_past if cached_past is not None else _transport_detail(src[p],outputs[p],pm,sharpen=sharpen)) if pm is not None else empty
                future=_transport_detail(src[n],outputs[n],nm,sharpen=sharpen) if nm is not None else empty
                fused,detail=_fuse_details(base,past,future,(i-p)/(n-p),sharpen=sharpen)
                if fused is not None and (pm is None or nm is None): detail['reason']='single reliable side reuse'
                del past,future,empty
        info.update(detail,flow_fusion_wall_s=time.perf_counter()-tick)
        if fused is None:
            refresh(i,detail['reason'],info)
            anchors.append(i)
        else:
            outputs[i]=torch.from_numpy(fused)
            events[i]=dict(info,frame=i,mode='reuse',reuse_mode='bidirectional' if pm is not None and nm is not None else ('previous-only' if pm is not None else 'next-only'))
            log(f'Bidirectional frame {i+1}/{count}: reuse ({detail["reason"]})')
    result=torch.stack(outputs)
    sync()
    wall=time.perf_counter()-start
    return result,dict(wall_s=wall,fps=count/wall,frames=count,neural_frames=len(neural),reused_frames=count-len(neural),max_refresh_interval=interval,events=events,neural_runs=neural,transfer_method=method,temporal_direction='adaptive' if adaptive else 'bidirectional',adaptive=adaptive,sharpen=sharpen,planning_wall_s=planning_s,hard_boundaries=boundaries,adjacent_motion=adjacent,planned_anchors=sorted(anchor_reasons),actual_anchors=sorted(anchors))
