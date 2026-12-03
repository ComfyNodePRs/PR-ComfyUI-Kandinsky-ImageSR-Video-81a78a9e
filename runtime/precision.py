"""Read-only stage screen. No model replacement, patcher mutation or checkpoint writes."""
import importlib.metadata
import statistics
import time
import torch
import torch.nn.functional as F
from .pareto import Correction

ROLES=('self_attention.to_query','self_attention.out_layer','feed_forward.in_layer','feed_forward.out_layer')

def select_layers(core):
    blocks=getattr(core,'visual_transformer_blocks',None)
    if blocks is None or not len(blocks): raise ValueError('Unrecognized Kandinsky block layout')
    layers=[]
    for i in sorted({0,len(blocks)//2,len(blocks)-1}):
        for role in ROLES:
            mod=blocks[i].get_submodule(role)
            if type(mod) is not torch.nn.Linear: raise TypeError(f'Expected ordinary Linear: {i}.{role}')
            layers.append((f'visual_transformer_blocks.{i}.{role}',mod))
    return layers

def error_metrics(ref,out):
    if ref.shape!=out.shape: raise ValueError('Output shape mismatch')
    a=ref.float()
    b=out.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('Nonfinite output')
    d=b-a
    rms=float(a.square().mean().sqrt())
    return {'mae':float(d.abs().mean()),'max_abs':float(d.abs().max()),'reference_rms':rms,
            'relative_rmse':float(d.square().mean().sqrt())/max(rms,1e-12),
            'cosine':float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0))}

def scale_for(x,limit):
    # Amax in original dtype, then convert scalar; avoid full FP32 temporary.
    return (x.abs().amax().float()/limit).clamp_min(1e-12)

def fp8_pack(x):
    s=scale_for(x,448.)
    return (x.float()/s).clamp(-448,448).to(torch.float8_e4m3fn),s

def timed(fn,device,interrupt,warm=3,reps=5):
    for _ in range(warm):
        interrupt()
        fn()
    torch.cuda.synchronize(device)
    gpu=[]
    host=[]
    for _ in range(reps):
        interrupt()
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        t=time.perf_counter()
        a.record()
        y=fn()
        b.record()
        b.synchronize()
        host.append((time.perf_counter()-t)*1000)
        gpu.append(a.elapsed_time(b))
        del y
    return {'gpu_ms_median':statistics.median(gpu),'host_ms_median':statistics.median(host),'gpu_ms_samples':gpu,'host_ms_samples':host}

def profile_names(fn,device):
    # Optional independent trace, not part of measured timing. Windows CUPTI may be unavailable.
    try:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize(device)
        names=sorted({e.name for e in p.events() if 'CUDA' in str(e.device_type).upper()})
        return {'cuda_kernel_names':[n[:400] for n in names[:40]],'trace_status':'captured' if names else 'no CUDA events'}
    except Exception as e: return {'trace_status':f'{type(e).__name__}: {str(e)[:300]}'}

class NVBackend:
    def __init__(self):
        import comfy_kitchen as ck
        self.ck=ck
        self.status=ck.list_backends()
        # use_backend is a preference, not a hard override. Explicit get_implementation does not auto-dispatch.
        self.quant=ck.registry.get_implementation('quantize_nvfp4',backend='cuda')
        self.mm=ck.registry.get_implementation('scaled_mm_nvfp4',backend='cuda')
        self.dequant=ck.registry.get_implementation('dequantize_nvfp4',backend='cuda')
    def pack(self,x):
        s=scale_for(x,448.*6.)
        q,b=self.quant(x.contiguous(),s)
        if q.dtype!=torch.uint8 or q.shape!=(x.shape[0],x.shape[1]//2) or b.dtype!=torch.float8_e4m3fn:
            raise ValueError('Unexpected NVFP4 packing format')
        return q,s,b
    def multiply(self,a,b,bias):
        qa,sa,ba=a
        qb,sb,bb=b
        return self.mm(qa,qb,sa,sb,ba,bb,bias=bias,out_dtype=torch.bfloat16)
    def unpack(self,p):
        q,s,b=p
        return self.dequant(q,s,b,output_type=torch.bfloat16)

def pad_rows(x):
    return F.pad(x,(0,0,0,(-x.shape[0])%16)).contiguous() if x.shape[0]%16 else x.contiguous()

def packed_bytes(p): return sum(t.numel()*t.element_size() for t in p)

def probe_layer(name,mod,x_cpu,y_cpu,interrupt,trace_modes=(), timing_reps=5, timing_warm=3):
    w=mod.weight.detach()
    device=w.device
    if device.type!='cuda' or w.dtype!=torch.bfloat16 or x_cpu.dtype!=torch.bfloat16:
        raise ValueError(f'Expected resident CUDA BF16 weights/activations, got {device}/{w.dtype}/{x_cpu.dtype}')
    if x_cpu.shape[-1]!=w.shape[1] or y_cpu.shape[-1]!=w.shape[0]: raise ValueError('Linear shape mismatch')
    x=x_cpu.to(device).reshape(-1,w.shape[1]).contiguous()
    w=w.contiguous()
    bias=mod.bias.detach() if mod.bias is not None else None
    if bias is not None and (bias.dtype!=w.dtype or bias.device!=device): raise ValueError('Unexpected bias device/dtype')
    ref=y_cpu.to(device).reshape(-1,w.shape[0])
    m,k=x.shape
    n=w.shape[0]
    row={'layer':name,'mkn':[m,k,n],'input_shape':list(x_cpu.shape),'bias':bias is not None,'weight_bytes':w.numel()*w.element_size(),'modes':{}}
    linear=lambda:F.linear(x,w,bias)
    baseline=error_metrics(ref,linear())
    row['baseline_vs_captured']=baseline
    if baseline['relative_rmse']>.005: raise ValueError('Replayed BF16 does not match captured layer output')
    if timing_reps: row['bf16']=timed(linear,device,interrupt,warm=timing_warm,reps=timing_reps)
    xp=pad_rows(x)
    row['device_free_bytes_before_candidates']=int(torch.cuda.mem_get_info(device)[0])
    if k%16 or n%16:
        row['modes']={p:{'error':'K/N not divisible by 16; skipped'} for p in ('FP8','NVFP4')}
        return row
    for mode in ('FP8','NVFP4'):
        interrupt()
        result={'implementation':'torch._scaled_mm FP8' if mode=='FP8' else 'comfy_kitchen explicit CUDA implementation','native_trace_verified':False}
        try:
            if mode=='FP8':
                pack=fp8_pack
                result['activation_quantizer']='torch eager scale and cast'
                try:
                    import comfy_kitchen as ck
                    quant8=ck.registry.get_implementation('quantize_per_tensor_fp8',backend='cuda')
                except (ImportError,AttributeError,RuntimeError,ValueError) as e:
                    result['cuda_quantizer_unavailable']=f'{type(e).__name__}: {str(e)[:300]}'
                except Exception as e:
                    result['cuda_quantizer_unavailable']=f'{type(e).__name__}: {str(e)[:300]}'
                else:
                    def pack(t):
                        scale=scale_for(t,448.)
                        q=quant8(t.contiguous(),scale,output_type=torch.float8_e4m3fn)
                        if q.dtype!=torch.float8_e4m3fn or q.shape!=t.shape: raise ValueError('Unexpected FP8 packing format')
                        return q,scale
                    result['activation_quantizer']='comfy_kitchen explicit CUDA FP8'
                def mm(a,b):
                    qa,sa=a
                    qb,sb=b
                    out=torch._scaled_mm(qa,qb.t(),scale_a=sa,scale_b=sb,bias=bias,out_dtype=torch.bfloat16)
                    if not isinstance(out,torch.Tensor): raise TypeError('Unexpected torch._scaled_mm result')
                    return out[:m]
                def unpack(p): return (p[0].float()*p[1]).to(torch.bfloat16)
            else:
                if torch.cuda.get_device_capability(device)[0]<10: raise RuntimeError('NVFP4 requires Blackwell or later')
                nv=NVBackend()
                result['backend_status']=nv.status
                pack=nv.pack
                def mm(a,b): return nv.multiply(a,b,bias)[:m]
                unpack=nv.unpack
            torch.cuda.synchronize(device)
            start=time.perf_counter()
            pw=pack(w)
            torch.cuda.synchronize(device)
            result['weight_pack_wall_ms']=(time.perf_counter()-start)*1000
            result['packed_weight_bytes']=packed_bytes(pw)
            pa=pack(xp)
            result['activation_padded_rows']=xp.shape[0]-m
            y=mm(pa,pw)
            if y.dtype!=torch.bfloat16: raise ValueError('Expected BF16 output')
            result['error_vs_captured']=error_metrics(ref,y)
            # Compare packed math to QDQ reference, not just original BF16.
            fake=F.linear(unpack(pa)[:m],unpack(pw),bias)
            qdq=error_metrics(fake,y)
            result['kernel_vs_qdq']=qdq
            del fake,y
            if qdq['relative_rmse']>.035: raise ValueError('Packed GEMM disagrees with quantize/dequantize reference')
            if timing_reps:
                result['matmul_only']=timed(lambda:mm(pa,pw),device,interrupt,warm=timing_warm,reps=timing_reps)
                result['dynamic_activation_plus_matmul']=timed(lambda:mm(pack(pad_rows(x)),pw),device,interrupt,warm=timing_warm,reps=timing_reps)
                result['speedup_dynamic_host']=row['bf16']['host_ms_median']/result['dynamic_activation_plus_matmul']['host_ms_median']
                result['speedup_dynamic_gpu']=row['bf16']['gpu_ms_median']/result['dynamic_activation_plus_matmul']['gpu_ms_median']
            if mode in trace_modes: result['trace']=profile_names(lambda:mm(pa,pw),device)
            result['status']='passed API and QDQ sanity; native kernel names require inspection'
        except Exception as e:
            if 'InterruptProcessing' in type(e).__name__: raise
            result['error']=f'{type(e).__name__}: {str(e)[:600]}'
        finally:
            # No packed tensors escape the probe. Never substitute a BF16 candidate on failure.
            row['modes'][mode]=result
            pa=pw=y=fake=None
    return row

class PrecisionProbe:
    """First real rectangular tile: capture selected layer inputs/outputs once, then replay independently."""
    def __init__(self,interrupt,log):
        self.interrupt=interrupt
        self.log=log
        self.correction=Correction(1.,'cuDNN')
        self.done=False
        self.report={'scope':'one real tile, independent layer replays; not end-to-end quantized inference','layers':[]}
        try: self.report['comfy_kitchen_version']=importlib.metadata.version('comfy-kitchen')
        except importlib.metadata.PackageNotFoundError: self.report['comfy_kitchen_version']='not installed'
    def __call__(self,core,z,ti):
        if self.done: return self.correction(core,z,ti)
        self.done=True
        handles=[]
        captured={}
        capture_errors=[]
        selected=[]
        self.report['latent_shape']=list(z.shape)
        self.report['timestep']=ti.detach().cpu().tolist()
        captured_bytes=0
        cap=768*1024**2
        def hook(name):
            def f(mod,args,out):
                nonlocal captured_bytes
                try:
                    if name in captured: return
                    if not isinstance(out,torch.Tensor) or len(args)!=1: raise ValueError('Unrecognized layer call')
                    size=sum(t.numel()*t.element_size() for t in (args[0],out))
                    if captured_bytes+size>cap: raise ValueError('768 MiB capture cap reached')
                    captured[name]=(args[0].detach().to('cpu',copy=True),out.detach().to('cpu',copy=True))
                    captured_bytes+=size
                except Exception as e: capture_errors.append(f'{name}: {type(e).__name__}: {str(e)[:200]}')
            return f
        try:
            selected=select_layers(core)
            for name,mod in selected: handles.append(mod.register_forward_hook(hook(name)))
        except Exception as e: capture_errors.append(f'{type(e).__name__}: {str(e)[:300]}')
        try: out=self.correction(core,z,ti)
        finally:
            for h in handles: h.remove()
        self.report['capture_errors']=capture_errors
        self.report['captured_host_bytes']=captured_bytes
        start=time.perf_counter()
        traced=set()
        for name,mod in selected:
            self.interrupt()
            self.log('Low precision layer: '+name)
            if name not in captured:
                self.report['layers'].append({'layer':name,'error':'not captured'})
                continue
            x,y=captured.pop(name)
            try:
                with torch.cuda.device(mod.weight.device):
                    row=probe_layer(name,mod,x,y,self.interrupt,trace_modes={'FP8','NVFP4'}-traced)
                traced.update(k for k,v in row['modes'].items() if 'trace' in v)
            except Exception as e:
                if 'InterruptProcessing' in type(e).__name__: raise
                row={'layer':name,'error':f'{type(e).__name__}: {str(e)[:600]}'}
            self.report['layers'].append(row)
            self.log(f'Low precision {name}: '+str({k:v.get('speedup_dynamic_gpu',v.get('error')) for k,v in row.get('modes',{}).items()}))
        self.report['probe_wall_s']=time.perf_counter()-start
        return out
