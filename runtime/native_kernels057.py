"""Experimental Triton FP4 dot_scaled and FP16/BF16 implicit-GEMM 3x3.
Imported only by disposable native probes; compile and validate before promotion.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _fp4(A,B,AS,BS,GA,GB,BI,O,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,HAS_BIAS:tl.constexpr):
    im=tl.program_id(0)*BM+tl.arange(0,BM)
    jn=tl.program_id(1)*BN+tl.arange(0,BN)
    kk=tl.arange(0,BK//2)
    sg=tl.arange(0,BK//16)
    acc=tl.full((BM,BN),0,tl.float32)
    G:tl.constexpr=K//16
    for p in range(tl.cdiv(K,BK)):
        k=p*(BK//2)+kk
        g=p*(BK//16)+sg
        av=tl.load(A+im[:,None]*(K//2)+k[None,:],(im[:,None]<M)&(k[None,:]<K//2),0)
        bv=tl.load(B+jn[None,:]*(K//2)+k[:,None],(jn[None,:]<N)&(k[:,None]<K//2),0)
        am=((im[:,None]//128)*(G//4)+g[None,:]//4)*512+(im[:,None]%32)*16+((im[:,None]%128)//32)*4+g[None,:]%4
        bm=((jn[:,None]//128)*(G//4)+g[None,:]//4)*512+(jn[:,None]%32)*16+((jn[:,None]%128)//32)*4+g[None,:]%4
        sa=tl.load(AS+am,(im[:,None]<M)&(g[None,:]<G),0)
        sb=tl.load(BS+bm,(jn[:,None]<N)&(g[None,:]<G),0)
        acc=tl.dot_scaled(av,sa,'e2m1',bv,sb,'e2m1',acc)
    acc=acc*tl.load(GA)*tl.load(GB)
    if HAS_BIAS:acc+=tl.load(BI+jn,jn<N,0)[None,:].to(tl.float32)
    tl.store(O+im[:,None]*N+jn[None,:],acc,(im[:,None]<M)&(jn[None,:]<N))

def fp4_mm(a,b,bias,tile):
    qa,sa,ba=a
    qb,sb,bb=b
    m,k=qa.shape
    k*=2
    n=qb.shape[0]
    if m%128 or n%128 or k%64:raise ValueError('FP4 kernel requires standard aligned block scales')
    y=torch.empty((m,n),device=qa.device,dtype=torch.bfloat16)
    _fp4[(triton.cdiv(m,tile),triton.cdiv(n,tile))](qa,qb,ba,bb,sa,sb,bias if bias is not None else sa,y,m,n,k,tile,tile,128,bias is not None,num_warps=4 if tile==64 else 8,num_stages=3)
    return y

@triton.jit
def _conv(X,W,B,O,H:tl.constexpr,WI:tl.constexpr,C:tl.constexpr,N:tl.constexpr,OH:tl.constexpr,OW:tl.constexpr,SY:tl.constexpr,SX:tl.constexpr,PY:tl.constexpr,PX:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,BIAS:tl.constexpr):
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*BN+tl.arange(0,BN)
    rk=tl.arange(0,BK)
    y=m//OW*SY-PY
    x=m%OW*SX-PX
    acc=tl.full((BM,BN),0,tl.float32)
    for i in range(tl.cdiv(C*9,BK)):
        k=i*BK+rk
        dy=k//(3*C)
        dx=k//C%3
        c=k%C
        iy=y[:,None]+dy[None,:]
        ix=x[:,None]+dx[None,:]
        a=tl.load(X+(iy*WI+ix)*C+c[None,:],(m[:,None]<OH*OW)&(iy>=0)&(iy<H)&(ix>=0)&(ix<WI)&(k[None,:]<C*9),0)
        b=tl.load(W+n[None,:]*(C*9)+k[:,None],(k[:,None]<C*9)&(n[None,:]<N),0)
        acc=tl.dot(a,b,acc)
    if BIAS:acc+=tl.load(B+n,n<N,0)[None,:].to(tl.float32)
    tl.store(O+m[:,None]*N+n[None,:],acc,(m[:,None]<OH*OW)&(n[None,:]<N))

def conv3(x,w,b,stride,padding,config):
    # x: [1,H,W,C], w: [N,3,3,C]; returns [1,OH,OW,N].
    batch,h,wi,c=x.shape
    n,kh,kw,wc=w.shape
    if batch!=1 or kh!=3 or kw!=3 or c!=wc or x.dtype!=w.dtype:raise ValueError('Unsupported implicit GEMM conv')
    sy,sx=stride
    py,px=padding
    oh=(h+2*py-3)//sy+1
    ow=(wi+2*px-3)//sx+1
    bm,bn,bk=config
    y=torch.empty((1,oh,ow,n),device=x.device,dtype=x.dtype)
    _conv[(triton.cdiv(oh*ow,bm),triton.cdiv(n,bn))](x,w,b if b is not None else x,y,h,wi,c,n,oh,ow,sy,sx,py,px,bm,bn,bk,b is not None,num_warps=4,num_stages=3)
    return y
