"""Combine the Q block-centering / K global-centering and HND materialization.
Input is native NHD (or arbitrary positive strides). Output matches wheel ABI.
"""
import torch
import triton as tr
import triton.language as tl

@tr.jit
def _q(Q,O,M,N:tl.constexpr,H:tl.constexpr,D:tl.constexpr,SB:tl.constexpr,SN:tl.constexpr,SH:tl.constexpr,SD:tl.constexpr):
    b=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.program_id(2)
    i=g*128+tl.arange(0,128)
    j=tl.arange(0,D)
    x=tl.load(Q+b*SB+i[:,None]*SN+h*SH+j[None,:]*SD).to(tl.float32)
    m=tl.sum(x,axis=0)*(1./128)
    tl.store(O+((b*H+h)*N+i[:,None])*D+j[None,:],x-m[None,:])
    tl.store(M+((b*H+h)*(N//128)+g)*D+j,m)

@tr.jit
def _k(K,M,O,N:tl.constexpr,H:tl.constexpr,D:tl.constexpr,SB:tl.constexpr,SN:tl.constexpr,SH:tl.constexpr,SD:tl.constexpr):
    b=tl.program_id(0)
    h=tl.program_id(1)
    g=tl.program_id(2)
    i=g*32+tl.arange(0,32)
    j=tl.arange(0,D)
    x=tl.load(K+b*SB+i[:,None]*SN+h*SH+j[None,:]*SD).to(tl.float32)
    m=tl.load(M+(b*H+h)*D+j).to(tl.float32)
    tl.store(O+((b*H+h)*N+i[:,None])*D+j[None,:],x-m[None,:])

def center_qk(q,k):
    b,n,h,d=q.shape
    if n%128 or d!=128 or q.shape!=k.shape:raise ValueError('Invalid fused Sage3 geometry')
    qc=torch.empty((b,h,n,d),device=q.device,dtype=q.dtype)
    kc=torch.empty_like(qc)
    qm=torch.empty((b,h,n//128,d),device=q.device,dtype=q.dtype)
    km=k.mean(dim=1).contiguous()
    _q[(b,h,n//128)](q,qc,qm,n,h,d,*q.stride(),num_warps=8)
    _k[(b,h,n//32)](k,km,kc,n,h,d,*k.stride(),num_warps=4)
    return qc,kc,qm
