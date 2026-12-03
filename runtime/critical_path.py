"""Experimental critical-path accounting and actual QKV GEMM consolidation.
All changes are confined to private replicas. No temporal reuse or dense fallback.
"""
import torch
from . import precision

WINNER='decoder-fp16-bf16-math'
CANDIDATES=('critical-static-compiled-math','critical-compiled-dynamic','critical-qkv-compiled','critical-batch2-compiled','critical-batch4-compiled','critical-qkv-batch2-compiled','critical-lookahead-compiled')
OPTIMIZED='critical-static-compiled-math'
FUSED_MODES=('critical-qkv-compiled','critical-qkv-batch2-compiled')
BATCH_MODES={'critical-batch2-compiled':2,'critical-batch4-compiled':4,'critical-qkv-batch2-compiled':2}
TILE8=(1120,1008)


def group_role(name):
    group,role=name.rsplit('.',1)
    return (group,role) if group.endswith('.self_attention') and role in ('to_query','to_key','to_value') else (None,None)


class FusedQKV:
    """One physical NVFP4 GEMM, one activation pack, three logical projections.
    A common weight tensor scale changes quantization relative to separate packs.
    The verified upstream Q->K->V order and identical input identity are required.
    Outputs are contiguous so upstream view semantics remain unchanged.
    """
    def __init__(self,packed,bias,widths,backend):
        self.packed=packed
        self.bias=bias
        self.widths=tuple(widths)
        self.backend=backend
        self.pending=None
        self.physical=0
        self.packs=0
    def clear(self):self.pending=None
    def project(self,role,x):
        if role=='to_query':
            if self.pending is not None:raise RuntimeError('Unconsumed fused QKV outputs')
            m=x.numel()//x.shape[-1]
            a=self.backend.pack('NVFP4',precision.pad_rows(x.reshape(-1,x.shape[-1]).contiguous()))
            self.packs+=1
            y=self.backend.multiply('NVFP4',a,self.packed,self.bias)
            self.physical+=1
            if y.dtype!=torch.bfloat16 or tuple(y.shape)!=(m+(-m)%16,sum(self.widths)):raise RuntimeError('Invalid fused NVFP4 output')
            q,k,v=(a.contiguous().reshape(*x.shape[:-1],n) for a,n in zip(y[:m].split(self.widths,dim=-1),self.widths))
            self.pending=(x,k,v,'to_key')
            return q
        if self.pending is None or self.pending[0] is not x or self.pending[3]!=role:raise RuntimeError('Fused QKV input/order differs from verified source')
        _,k,v,_=self.pending
        if role=='to_key':
            self.pending=(x,k,v,'to_value')
            return k
        self.pending=None
        return v


def budget(tile_count,tile_hw,stage_ms):
    e,t,d=(float(stage_ms.get(k,0)) for k in ('encode','transformer','decode_blend'))
    return dict(tiles=tile_count,processed_pixels=tile_count*tile_hw[0]*tile_hw[1],unique_pixels=2160*3840,
                overlap_pixel_multiplier=tile_count*tile_hw[0]*tile_hw[1]/(2160*3840),
                logical_gemms=tile_count*300,serial_stage_ms=e+t+d,
                ideal_independent_stage_interval_ms=max(e,t,d),
                ideal_independent_stage_fps=1000/max(e,t,d) if max(e,t,d)>0 else None,
                target_frame_ms=1000/3,
                note='Stage-resource lower bound assumes independent capacity; not achievable prediction on one shared GPU.')


def profile_native_ops(replica,z,ti):
    """Diagnostic only: event spans per pack/GEMM and subcalls, no profiler install.
    Events introduce launch overhead; do not treat sums as uninstrumented latency.
    """
    from collections import defaultdict
    backend=replica.backend
    nv=backend.nv
    events=[]
    saved=[]
    def wrap(obj,name,label,shape):
        original=getattr(obj,name)
        def fn(*args,**kw):
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            out=original(*args,**kw)
            b.record()
            events.append((label,shape(args),a,b))
            return out
        saved.append((obj,name,original))
        setattr(obj,name,fn)
    def dims(t):return 'x'.join(map(str,t.shape))
    try:
        wrap(backend,'pack','pack_including_scale',lambda a:dims(a[1]))
        wrap(backend,'multiply','gemm_including_boundary',lambda a:dims(a[1][0])+' -> '+dims(a[2][0]))
        wrap(nv,'quant','native_quantizer',lambda a:dims(a[0]))
        wrap(nv,'mm','native_gemm',lambda a:dims(a[0])+' -> '+dims(a[1]))
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        out=replica(replica.core,z,ti)
        end.record()
        end.synchronize()
        if not torch.isfinite(out).all():raise RuntimeError('Nonfinite profiling output')
        totals=defaultdict(lambda:dict(calls=0,ms=0.))
        for label,shape,a,b in events:
            row=totals[(label,shape)]
            row['calls']+=1
            row['ms']+=a.elapsed_time(b)
        return {'instrumented_tile_ms':start.elapsed_time(end),'rows':[dict(op=k[0],shape=k[1],**v) for k,v in sorted(totals.items())],
                'note':'Nested event spans overlap by construction. Pack includes scale and native quantizer; multiply includes native GEMM. Separate from throughput; not kernel occupancy or pure CUDA kernel time.'}
    finally:
        for obj,name,original in reversed(saved):setattr(obj,name,original)
        torch.cuda.synchronize(z.device)
