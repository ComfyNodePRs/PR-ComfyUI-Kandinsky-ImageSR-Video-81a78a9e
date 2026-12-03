"""Real-checkpoint full transformer CUDA Graph probe. Disposable process only.
No Comfy model manager, VAE, TRT engine capture, or host allocator modifications.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import time
import statistics
import torch


def load_local(name,path,package=False):
    path=Path(path).resolve()
    spec=importlib.util.spec_from_file_location(name,path,submodule_search_locations=[str(path.parent)] if package else None)
    if spec is None or spec.loader is None:raise RuntimeError('Cannot load local module: '+name)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m


def probe(device,source,checkpoint,samples,cache):
    here=Path(__file__).resolve().parent
    load_local('kandinsky_graph_lab',here/'__init__.py',True)
    from kandinsky_graph_lab.packed_replica import PackedReplica
    from kandinsky_graph_lab.quantized import load_policy
    from kandinsky_graph_lab.transformer_accel import activation_scope,compiled_math_scope
    from kandinsky_graph_lab.execution import GraphReplay
    from kandinsky_graph_lab.compile_cache import scoped_cache
    from kandinsky_graph_lab.pareto import memory_snapshot
    K=load_local('kandinsky_graph_upstream',source)
    # PackedReplica requires the actual installed checkpoint loader, model metadata,
    # and identity check against a managed model. No managed model exists in child.
    owner=sys.modules[__name__]
    owner.K=K
    owner._resolve=lambda _name:str(checkpoint)
    class Upstream:pass
    data=torch.load(samples,map_location='cpu',weights_only=True)
    x=data['latents']
    ti=torch.tensor([int(data['ti'])],device=device,dtype=torch.long)
    if x.ndim!=4 or len(x)!=4 or x.shape[1]!=16 or not bool(x.isfinite().all()):raise RuntimeError('Invalid real latent sample')
    if not 0<=int(data['ti'])<len(data['baked']):raise RuntimeError('Invalid timestep')
    model=SimpleNamespace(precision='bfloat16',name=str(checkpoint),baked=tuple(data['baked']),patcher=SimpleNamespace(model=None))
    sync=lambda d:torch.cuda.synchronize(d)
    replica=None
    graph=None
    row={'scope':'full 50-block private NVFP4 transformer, real encoded latents; no VAE capture or video FPS claim','allocator':torch.cuda.get_allocator_backend(),'latent_shape':list(x.shape),'memory_before':memory_snapshot(device),'cache':{}}
    def snapshot():
        c=replica.controller
        return dict(calls=c.tile_calls,gemms=c.physical_gemms,packs=c.activation_packs['NVFP4'])
    def fn(z):return replica(replica.core,z,ti)
    def checked(a,b):
        if a.shape!=b.shape or a.dtype!=b.dtype or not bool(b.isfinite().all()):raise RuntimeError('Invalid graph result')
        d=(a.float()-b.float()).abs()
        # This is a correctness gate for replay of IDENTICAL arithmetic, not a perceptual gate.
        if not torch.allclose(a.float(),b.float(),rtol=.005,atol=.003):raise RuntimeError('Graph replay differs from matched eager')
        return dict(exact=torch.equal(a,b),mae=float(d.mean()),max_abs=float(d.max()))
    def time_one(func,z):
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        tick=time.perf_counter()
        a.record()
        out=func(z)
        b.record()
        b.synchronize()
        return out,dict(gpu_ms=a.elapsed_time(b),wall_ms=(time.perf_counter()-tick)*1000)
    try:
        with torch.inference_mode(),scoped_cache(cache,row['cache']):
            replica=PackedReplica(model,Upstream(),load_policy(),device,sync,lambda:None,lambda s:print(s,flush=True))
            inputs=[z[None].to(device).contiguous() for z in x]
            with activation_scope(replica,'static') as plan,compiled_math_scope(replica,ti,True) as counts:
                for z in inputs:fn(z)
                plan.freeze()
                sync(device)
                refs=[fn(z).clone() for z in inputs]
                sync(device)
                if any(not bool(y.isfinite().all()) for y in refs):raise RuntimeError('Nonfinite eager graph reference')
                from torch._dynamo.utils import counters
                compiled_before=counters['stats']['unique_graphs']
                graph=GraphReplay(device)
                row['before_capture']=snapshot()
                print('Capturing complete transformer only; allocator '+row['allocator'],flush=True)
                graph(fn,inputs[0])
                sync(device)
                row['after_capture']=snapshot()
                row['graph_validation']=graph.telemetry()
                captures=row['after_capture']['calls']-row['before_capture']['calls']
                if captures<1 or row['after_capture']['gemms']-row['before_capture']['gemms']!=captures*300 or row['after_capture']['packs']-row['before_capture']['packs']!=captures*200:raise RuntimeError('Capture did not execute all native block projections')
                start=snapshot()
                replay_start=graph.replays
                baseline=[]
                replay=[]
                valid=[]
                # Alternating order avoids one-sided thermal drift, uses four distinct real latents.
                for i in range(12):
                    j=i%len(inputs)
                    z=inputs[j]
                    if i%2==0:
                        y,a=time_one(fn,z)
                        g,b=time_one(lambda q:graph(fn,q),z)
                    else:
                        g,b=time_one(lambda q:graph(fn,q),z)
                        y,a=time_one(fn,z)
                    baseline.append(a)
                    replay.append(b)
                    valid.append(checked(y,g))
                    checked(refs[j],g)
                end=snapshot()
                del y,g
                if end['calls']-start['calls']!=12 or end['gemms']-start['gemms']!=3600 or end['packs']-start['packs']!=2400 or graph.replays-replay_start!=12:raise RuntimeError('Unexpected host calls/replays; no hidden eager fallback')
                if counters['stats']['unique_graphs']!=compiled_before:raise RuntimeError('New compilation during capture/measurement')
                row.update(status='ok',capture_host_calls=captures,logical_projections_per_replay=300,physical_gemms_per_replay=300,activation_packs_per_replay=200,measured_replays=12,measured_eager_calls=12,validation=valid,eager=baseline,replay=replay,graph=graph.telemetry(),peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                for key in ('gpu_ms','wall_ms'):
                    a=statistics.median(r[key] for r in baseline)
                    b=statistics.median(r[key] for r in replay)
                    row[key+'_speedup']=a/b
                graph.close()
                row['cleanup']=graph.telemetry()['cleanup']
                graph=None
        return row
    finally:
        if graph is not None:graph.close()
        if replica is not None:replica.close()
