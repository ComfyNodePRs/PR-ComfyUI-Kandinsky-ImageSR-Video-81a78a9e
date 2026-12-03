"""Bounded diagnostic detail matching. No reference-output leakage or learned model."""
import time
import numpy as np


def _luma(rgb):
    return rgb[...,0]*.2126+rgb[...,1]*.7152+rgb[...,2]*.0722


def _bands(y):
    import cv2
    fine=cv2.GaussianBlur(y,(5,5),.75)
    coarse=cv2.GaussianBlur(y,(9,9),1.5)
    return y-fine, fine-coarse


def _energy(b):
    import cv2
    return np.sqrt(np.maximum(cv2.GaussianBlur(b*b,(15,15),3),0))


def target_energy(neural,mx,my):
    """Measure before motion warp, transport envelopes rather than phase."""
    import cv2
    return tuple(cv2.remap(_energy(b),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                 for b in _bands(_luma(neural)))


def match_detail(out,base,targets,confidence):
    """Only boost existing structure in well-supported, locally soft areas.
    Correction is achromatic, spatially tapered and capped in RGB units.
    No claim of recovering absent frequencies or guaranteed temporal stability.
    """
    import cv2
    tick=time.perf_counter()
    conf=np.asarray(confidence,dtype=np.float32)
    # Erode support by the radius of the largest filters to avoid occlusion halos.
    safe=cv2.erode((conf>=.85).astype(np.uint8),np.ones((19,19),np.uint8)).astype(np.float32)
    safe*=np.clip((conf-.85)/.15,0,1)
    y=_luma(out)
    src=_luma(base)
    bands=_bands(y)
    src_bands=_bands(src)
    correction=np.zeros_like(y)
    stats=[]
    eligible=[]
    for band,sband,target,cap in zip(bands,src_bands,targets,(.65,.40)):
        actual=_energy(band)
        source_energy=_energy(sband)
        # Skip nearly flat regions, including weak noisy detail, and never sharpen
        # already sufficiently sharp areas. Smooth gain spatially, then re-mask.
        texture=np.clip((source_energy-.002)/.006,0,1)*np.clip((actual-.002)/.004,0,1)
        deficit=np.clip((target*.95-actual)/np.maximum(actual,.004),0,cap)
        gain=cv2.GaussianBlur(deficit*texture*safe,(9,9),2)*safe
        correction+=gain*band
        eligible.append((texture>.5)&(safe>.5))
        stats.append({'mean_target_energy':float(target.mean()),'mean_input_energy':float(actual.mean()),'mean_gain':float(gain.mean())})
    correction=np.clip(correction,-4/255,4/255)
    # Bound overshoot relative to existing local extrema; permit <=1/255 extension.
    kernel=np.ones((3,3),np.uint8)
    correction=np.clip(correction,cv2.erode(y,kernel)-y-1/255,cv2.dilate(y,kernel)-y+1/255)
    result=np.clip(out+correction[...,None],0,1).astype(np.float32,copy=False)
    unresolved=np.zeros_like(y,dtype=bool)
    eligible_any=np.zeros_like(y,dtype=bool)
    for row,band,target,valid in zip(stats,_bands(_luma(result)),targets,eligible):
        energy=_energy(band)
        row['mean_output_energy']=float(energy.mean())
        unresolved|=valid&(energy<.80*target)
        eligible_any|=valid
    remaining=float(unresolved.sum()/max(int(eligible_any.sum()),1))
    return result,{'sharpen_wall_s':time.perf_counter()-tick,'sharpen_safe_fraction':float((safe>0).mean()),'sharpen_active_fraction':float((np.abs(correction)>1e-5).mean()),'sharpen_mean_abs_delta':float(np.abs(result-out).mean()),'sharpen_max_abs_delta':float(np.abs(result-out).max()),'sharpen_bands':stats,'remaining_detail_deficit_fraction':remaining}
