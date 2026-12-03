"""Private full-attention adapters; reuse installed packages, never install or patch.
The only substitution is attention inside the experimental Kandinsky replica.
"""
import importlib
import importlib.util
import importlib.metadata
import statistics
import torch
import torch.nn.functional as F

MODES=('sage-auto','sage-fp8','sage-fp16','sage3','sage3-basic','sage3-half','sage3-basic-half','sage-fp8-nosmooth','sage-fp8-thread','sage-fp8-fp32','sage-fp8-fp32buffer','sage-fp16-triton','sage3-split','sage3-split-torch','sage3-fused','sage3-fused-strided-v','sage3-native','sage3-native-basic','flash-native')


def inventory():
    out={}
    for name in ('sageattention','sageattn3','sageattention3'):
        try:present=importlib.util.find_spec(name) is not None
        except Exception:present=False
        try:version=importlib.metadata.version(name)
        except Exception:version=None
        out[name]=dict(present=present,version=version)
    return out


def supported_screens(info):
    out=[]
    if info.get('sageattention',{}).get('present'):out.extend(MODES[:3])
    if any(info.get(n,{}).get('present') for n in ('sageattn3','sageattention3')):out.append('sage3')
    return out


def resolve(mode):
    if mode not in MODES:raise ValueError('Invalid SageAttention mode')
    if mode.startswith('sage3'):
        errors=[]
        for name in ('sageattn3','sageattn3.api','sageattention3','sageattention3.api'):
            try:
                mod=importlib.import_module(name)
                fn=getattr(mod,'sageattn3_blackwell')
                if callable(fn):return fn,name
            except (ImportError,AttributeError,OSError) as e:errors.append(f'{name}: {e}')
        raise RuntimeError('Installed SageAttention3 API unavailable: '+'; '.join(errors)[:400])
    if mode=='flash-native':
        mod=importlib.import_module('flash_attn')
        return mod.flash_attn_func,'flash_attn.flash_attn_func'
    mod=importlib.import_module('sageattention')
    name={'sage-auto':'sageattn','sage-fp16':'sageattn_qk_int8_pv_fp16_cuda','sage-fp16-triton':'sageattn_qk_int8_pv_fp16_triton'}.get(mode,'sageattn_qk_int8_pv_fp8_cuda')
    fn=getattr(mod,name)
    if not callable(fn):raise RuntimeError('SageAttention function unavailable: '+name)
    return fn,mod.__name__+'.'+name


class SageBackend:
    def __init__(self,mode):
        self.mode=mode
        self.fn,self.origin=resolve(mode)
        self.validation={}
        self.calls=0
        self.split=None
        if mode.startswith(('sage3-split','sage3-fused','sage3-native')):
            try:from .sage_frontier import SplitSage3
            except ImportError:from sage_frontier import SplitSage3
            self.split=SplitSage3(self.fn,mode)
    def execute(self,q,k,v):
        # Input/output NHD: [B,N,H,D], all tokens, all heads, full noncausal attention.
        if self.split is not None:return self.split(q,k,v)
        if self.mode=='flash-native':return self.fn(q.contiguous(),k.contiguous(),v.contiguous(),dropout_p=0.,causal=False,softmax_scale=q.shape[-1]**-.5)
        if self.mode.startswith('sage3'):
            if q.shape[-1]!=128:raise RuntimeError('Sage3 candidate requires verified head dimension 128; refuse silent SDPA fallback')
            a,b,c=(x.transpose(1,2).contiguous() for x in (q,k,v))
            if self.mode.endswith('-half'):a,b,c=(t.half() for t in (a,b,c))
            return self.fn(a,b,c,is_causal=False,per_block_mean='basic' not in self.mode).transpose(1,2).to(q.dtype)
        a,b,c=(x.contiguous() for x in (q,k,v))
        kwargs=dict(tensor_layout='NHD',is_causal=False,sm_scale=q.shape[-1]**-.5)
        if self.mode.startswith('sage-fp8'):
            kwargs.update(qk_quant_gran='per_thread' if self.mode.endswith('-thread') else 'per_warp',pv_accum_dtype={'sage-fp8-fp32':'fp32','sage-fp8-fp32buffer':'fp32+fp32'}.get(self.mode,'fp32+fp16'),smooth_k=not self.mode.endswith('-nosmooth'))
        if self.mode=='sage-fp16':kwargs.update(qk_quant_gran='per_warp')
        return self.fn(a,b,c,**kwargs)
    def __call__(self,q,k,v):
        if q.shape!=k.shape or q.shape!=v.shape or q.ndim!=4 or q.dtype not in (torch.float16,torch.bfloat16):raise ValueError('Invalid full-attention signature')
        key=str(tuple(q.shape))+' '+str(q.dtype)
        y=self.execute(q,k,v)
        if not isinstance(y,torch.Tensor) or y.shape!=q.shape or y.dtype!=q.dtype:raise RuntimeError('SageAttention returned invalid output shape/dtype')
        if key not in self.validation:
            # Only during real activation calibration, before any CUDA Graph capture.
            ref=lambda:F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),scale=q.shape[-1]**-.5).transpose(1,2)
            r=ref().float()
            a=y.float()
            delta=(a-r)
            if not bool(torch.isfinite(y).all()):raise RuntimeError('SageAttention nonfinite preflight')
            def ms(fn):
                fn()
                ts=[]
                for _ in range(5):
                    start=torch.cuda.Event(enable_timing=True)
                    end=torch.cuda.Event(enable_timing=True)
                    start.record()
                    z=fn()
                    end.record()
                    end.synchronize()
                    ts.append(start.elapsed_time(end))
                    del z
                return statistics.median(ts)
            self.validation[key]=dict(relative_rmse=float(delta.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-8)),max_abs=float(delta.abs().max()),sdpa_ms=ms(ref),sage_ms=ms(lambda:self.execute(q,k,v)),full_tokens=q.shape[1],heads=q.shape[2],head_dim=q.shape[3])
        self.calls+=1
        return y
    def telemetry(self):return dict(mode=self.mode,api=self.origin,host_calls=self.calls,validation=self.validation,precision_note='Requested API; exact GPU kernel/precision require profiler verification. No token/head removal; numerical quality advisory.')
