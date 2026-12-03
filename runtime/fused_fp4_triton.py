"""Private fused preprocessing/quantizer. Layout is measured from native ABI."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def kernel(X,S,A,C,Q,B,MAP,K:tl.constexpr,R:tl.constexpr,WIDTH:tl.constexpr,MODE:tl.constexpr,HI:tl.constexpr,MAPPED:tl.constexpr,PTX:tl.constexpr,PATH:tl.constexpr=0):
    row=tl.program_id(0)
    i=tl.arange(0,WIDTH)
    x=tl.load(X+row*K+i,i<K,other=0).to(tl.float32)
    if MODE==0:
        mean=tl.sum(x,0)/K
        delta=tl.where(i<K,x-mean,0.)
        var=tl.sum(delta*delta,0)/K
        sh=tl.load(A+i,i<K,other=0).to(tl.float32)
        sc=tl.load(C+i,i<K,other=0).to(tl.float32)
        x=delta*tl.rsqrt(var+1.e-5)*(1.+sc)+sh
    elif MODE==1:
        x=x*.5*(1.+libdevice.erf(x*.7071067811865476))
    x=x.to(tl.bfloat16).to(tl.float32)
    x=tl.where(i<K,x,0.)
    v=tl.reshape(x,(WIDTH//16,16))
    global_s=tl.load(S).to(tl.float32)
    peak=tl.max(tl.abs(v),1)
    local=tl.minimum((peak/6.)/global_s,448.).to(tl.float8e4nv)
    if PATH>=1:
        bits=local.to(tl.uint8,bitcast=True).to(tl.int32)
        exp=(bits>>3)&15
        man=bits&7
        local32=tl.where(exp==0,man.to(tl.float32)*.001953125,(1.+man.to(tl.float32)*.125)*tl.exp2(exp.to(tl.float32)-7.))
    else:local32=local.to(tl.float32)
    total=local32*global_s
    good=total[:,None]>=1.e-10
    den=tl.where(good,total[:,None],1.)
    if PATH==2:ratio=tl.where(good,tl.div_rn(v,den),0.)
    elif PATH==3:ratio=tl.where(good,v*tl.div_rn(1.,den),0.)
    else:ratio=tl.where(good,v/den,0.)
    if PTX:
        even,odd=tl.split(tl.reshape(ratio,(WIDTH//2,2)))
        if HI:high,low=even,odd
        else:high,low=odd,even
        packed=tl.inline_asm_elementwise(
            '{ .reg .b8 p; .reg .b16 r; cvt.rn.satfinite.e2m1x2.f32 p, $1, $2; mov.b16 r, {p, 0}; mov.u16 $0, r; }',
            constraints='=h,f,f',args=[high,low],dtype=tl.uint16,is_pure=True,pack=1).to(tl.uint8)
    else:
        r=tl.abs(ratio)
        code=(r>.25).to(tl.uint8)+(r>=.75).to(tl.uint8)+(r>1.25).to(tl.uint8)+(r>=1.75).to(tl.uint8)+(r>2.5).to(tl.uint8)+(r>=3.5).to(tl.uint8)+(r>5.).to(tl.uint8)
        code=code|((ratio<0).to(tl.uint8)*8)
        ev,od=tl.split(tl.reshape(code,(WIDTH//2,2)))
        if PATH>=1:
            # Independent pair reduction, no split/layout-dependent byte merge.
            flat=tl.reshape(code.to(tl.int32),(WIDTH//2,2))
            lane=tl.arange(0,2)[None,:]
            shift=tl.where(lane==0,4 if HI else 0,0 if HI else 4)
            packed=tl.sum(flat<<shift,1).to(tl.uint8)
        elif HI:packed=(ev<<4)|od
        else:packed=(od<<4)|ev
    j=tl.arange(0,WIDTH//2)
    tl.store(Q+row*(K//2)+j,packed,j<K//2)
    g=tl.arange(0,WIDTH//16)
    if MAPPED:off=tl.load(MAP+row*(K//16)+g,g<K//16,other=0)
    else:off=((row//128)*(K//64)+g//4)*512+(row%32)*16+(row%128//32)*4+g%4
    tl.store(B+off,local,g<K//16)
