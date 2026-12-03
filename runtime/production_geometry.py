"""Shape planning for fixed-engine production sessions; no new GPU engine shapes."""
import math
import torch.nn.functional as F

MODES=('Direct target','Native scale','Exact - preserve input','Exact - efficient pre-resize')
TILE=(768,1024)
TARGET_POLICIES=('Balanced (recommended)','Maximum quality')

def valid_chunk(x,source_hw=None):
    """Accept any positive RGB frame count; memory capacity is user-controlled."""
    return x.ndim==4 and x.shape[-1]==3 and min(x.shape[:3])>0 and (source_hw is None or tuple(x.shape[1:3])==tuple(source_hw))

def plan(h,w,factor,mode,width,height,creativity,overlap):
    h,w,factor,width,height,creativity=map(int,(h,w,factor,width,height,creativity))
    overlap=float(overlap)
    if min(h,w)<1 or factor not in (1,2,4) or mode not in MODES or not 0<=creativity<=8 or not 0<=overlap<=.5 or min(width,height)<0:raise ValueError('Invalid production parameters')
    if mode=='Native scale' or (width==0 and height==0):oh,ow=h*factor,w*factor
    else:
        oh=height or max(1,round(h*width/w))
        ow=width or max(1,round(w*height/h))
    if mode=='Exact - preserve input':nh,nw=h*factor,w*factor
    elif mode=='Exact - efficient pre-resize':nh,nw=math.ceil(oh/factor)*factor,math.ceil(ow/factor)*factor
    else:nh,nw=oh,ow
    ch,cw=[max(t,math.ceil(n/8)*8) for t,n in zip(TILE,(nh,nw))]
    if max(h,w,oh,ow,ch,cw)>16384:raise ValueError('Production dimensions exceed 16384')
    return dict(source_hw=[h,w],neural_hw=[nh,nw],canvas_hw=[ch,cw],output_hw=[oh,ow],conditioning=factor,creativity=creativity,overlap=overlap,size_mode=mode)

def native_detail_plan(geom):
    """Only same-resolution output receives the qualified 2x strategy.
    Keep requested geometry unchanged for portable and historical routes.
    """
    if geom['output_hw']!=geom['source_hw']:return geom
    h,w=geom['source_hw']
    q=plan(h,w,2,'Native scale',0,0,geom['creativity'],geom['overlap'])
    q.update(output_hw=[h,w],requested_conditioning=geom['conditioning'],requested_size_mode=geom['size_mode'],detail_strategy='2x-area')
    return q

def native_target_plan(geom,policy=TARGET_POLICIES[0]):
    """Native-only target planning. Compare the real padded tile grid, not pixel ratios.
    Never supersample downscale-only requests or targets beyond the supported 4x scale.
    """
    if policy not in TARGET_POLICIES:raise ValueError('Invalid target rendering preference')
    detail=native_detail_plan(geom)
    if detail is not geom or geom['size_mode']!='Direct target':return detail
    h,w=geom['source_hw']
    oh,ow=geom['output_hw']
    if oh<=h or ow<=w or oh>4*h or ow>4*w:return geom
    factor=2 if oh<=2*h and ow<=2*w else 4
    if (oh,ow)==(factor*h,factor*w):return geom
    direct=len(layout(geom['canvas_hw'],TILE,geom['overlap'])[0])
    try:q=plan(h,w,factor,'Native scale',0,0,geom['creativity'],geom['overlap'])
    except ValueError:
        if policy==TARGET_POLICIES[1]:raise ValueError('Native-scale supersampling exceeds supported dimensions; choose Balanced')
        return dict(geom,target_policy=policy,target_decision='Direct target (native scale exceeds dimension limit)',direct_tiles=direct,native_scale_tiles=None)
    candidate=len(layout(q['canvas_hw'],TILE,q['overlap'])[0])
    metadata=dict(target_policy=policy,direct_tiles=direct,native_scale_tiles=candidate)
    if candidate>direct and policy==TARGET_POLICIES[0]:return dict(geom,**metadata,target_decision='Direct target (avoids extra tiles)')
    q.update(metadata,output_hw=[oh,ow],requested_conditioning=geom['conditioning'],requested_size_mode=geom['size_mode'],detail_strategy='native-scale-area',target_decision='Native scale + area downsample')
    return q

def area_detail(x,neural_hw,output_hw,intermediate):
    # Match the 2x diagnostic: round to the existing download precision,
    # convert to FP32, crop padding, then area interpolation.
    h,w=output_hw
    nh,nw=neural_hw
    if min(h,w)<1 or nh<h or nw<w or (nh,nw)==(h,w) or x.shape[1]<nh or x.shape[2]<nw:raise ValueError('Invalid area downsample dimensions')
    return F.interpolate(x[:,:nh,:nw].to(intermediate).float().movedim(-1,1),size=(h,w),mode='area').movedim(1,-1).contiguous()

def axis(length,side,overlap):
    if length<side or length%8 or side%8:raise ValueError('Unaligned canvas')
    span=length-side
    if not span:return [0]
    step=max(8,int(side*(1-overlap))//8*8)
    n=math.ceil(span/step)+1
    pos=[round(i*span/(n-1)/8)*8 for i in range(n)]
    if pos[0]!=0 or pos[-1]!=span or any(b<=a or b-a>side for a,b in zip(pos,pos[1:])):raise ValueError('Invalid tile coverage')
    return pos

def layout(canvas,tile,overlap):
    ys,xs=[axis(n,t,overlap) for n,t in zip(canvas,tile)]
    return [(r,c,y,x) for r,y in enumerate(ys) for c,x in enumerate(xs)],ys,xs

def pad_canvas(x,canvas):
    h,w=x.shape[1:3]
    ch,cw=canvas
    if (h,w)==(ch,cw):return x
    return F.pad(x.movedim(-1,1),(0,cw-w,0,ch-h),mode='replicate').movedim(1,-1)
