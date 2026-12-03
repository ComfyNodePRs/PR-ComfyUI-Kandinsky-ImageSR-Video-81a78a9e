"""Scoped execution-engine probes. Never enabled by production nodes."""
import contextlib
import importlib.metadata
import importlib.util
import time
import warnings
import torch
from .quantized import QuantizedCorrection
from .engine import PhaseVAE

class Unavailable(RuntimeError): pass
class RestoreFailure(RuntimeError): pass

def capabilities():
    out={'cuda_graph_api':hasattr(torch.cuda,'CUDAGraph'),'torch_compile_api':hasattr(torch,'compile'),'swap_tensors_api':hasattr(torch.utils,'swap_tensors')}
    for name in ('torch_tensorrt','tensorrt','onnx','triton','comfy_kitchen'):
        try: present=importlib.util.find_spec(name) is not None
        except Exception: present=False
        try: version=importlib.metadata.version(name.replace('_','-'))
        except Exception: version=None
        out[name]={'present':present,'version':version}
    return out

class GraphReplay:
    """One graph for one immutable model phase and fixed tensor signature.
    Warm on side stream, validate two distinct inputs against eager, then replay.
    No graph survives a model-manager boundary. Output consumed before next replay.
    """
    def __init__(self,device):
        self.device=torch.device(device)
        self.graph=None
        self.inputs=None
        self.out=None
        self.signature=None
        self.setup_s=0.
        self.replays=0
        self.validation=[]
        self.stream=None
        self.cleanup=None
        self.capture_warnings=[]
    def close(self):
        # Reset the graph while its static tensors and stream are still alive.
        # Never carry graph-owned pointers past a Comfy model-manager boundary.
        if self.graph is None and self.inputs is None:return
        tick=time.perf_counter()
        row={}
        self.cleanup=row
        try:
            if self.device.type=='cuda':
                torch.cuda.synchronize(self.device)
                row['allocated_before_reset']=torch.cuda.memory_allocated(self.device)
                row['free_before_reset']=int(torch.cuda.mem_get_info(self.device)[0])
            if self.graph is not None:self.graph.reset()
            self.graph=None
            self.out=None
            self.inputs=None
            self.signature=None
            self.stream=None
            if self.device.type=='cuda':
                torch.cuda.synchronize(self.device)
                row['allocated_after_reset']=torch.cuda.memory_allocated(self.device)
                row['free_after_reset']=int(torch.cuda.mem_get_info(self.device)[0])
            row['reset_complete']=True
        except BaseException as e:
            row['reset_complete']=False
            row['error']=str(e)[:400]
            raise RestoreFailure('CUDA Graph cleanup failed; restart ComfyUI before reuse: '+str(e)) from e
        finally:row['wall_s']=time.perf_counter()-tick
    def __call__(self,fn,*args):
        sig=tuple((tuple(a.shape),a.dtype,a.device,tuple(a.stride())) for a in args)
        if self.graph is None:
            t=time.perf_counter()
            try:
                self.inputs=tuple(a.clone() for a in args)
                self.signature=sig
                stream=torch.cuda.Stream(device=self.device)
                self.stream=stream
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    expected=fn(*self.inputs).clone()
                    fn(*self.inputs)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                # Register the graph before capture so an interrupted/failed capture
                # also reaches explicit reset. Capture context exits before cleanup.
                self.graph=torch.cuda.CUDAGraph()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    try:
                        with torch.cuda.device(self.device),torch.cuda.graph(self.graph,stream=stream):
                            self.out=fn(*self.inputs)
                    finally:self.capture_warnings.extend(str(w.message)[:400] for w in caught)
                if any('CUDA Graph is empty' in w for w in self.capture_warnings):raise RuntimeError('Empty CUDA Graph capture; no replay')
                self.graph.replay()
                torch.cuda.synchronize(self.device)
                self._check(expected,self.out)
                # Change only the image/latent, not the conditioning timestep.
                self.inputs[0].copy_(args[0]*.91+.017)
                expected=fn(*self.inputs).clone()
                self.graph.replay()
                torch.cuda.synchronize(self.device)
                self._check(expected,self.out)
            except BaseException:
                self.close()
                raise
            finally:self.setup_s+=time.perf_counter()-t
        if sig!=self.signature:raise RuntimeError('Graph input signature changed; no eager fallback')
        for a,b in zip(self.inputs,args):a.copy_(b)
        self.graph.replay()
        self.replays+=1
        return self.out
    def _check(self,a,b):
        if a.shape!=b.shape or not torch.isfinite(b).all():raise RuntimeError('Graph output invalid')
        d=(a.float()-b.float()).abs()
        mae=float(d.mean())
        maximum=float(d.max())
        self.validation.append({'mae':mae,'max':maximum,'exact':torch.equal(a,b)})
        if not torch.allclose(a.float(),b.float(),rtol=.005,atol=.003):raise RuntimeError('Graph replay differs from eager on validation input')
    def telemetry(self):return {'setup_wall_s':self.setup_s,'delivered_replays':self.replays,'validation':self.validation,'capture_warnings':self.capture_warnings,'cleanup':self.cleanup}

class ExecutionCorrection(QuantizedCorrection):
    def __init__(self,*args,graph=False,packed_only=False,**kw):
        super().__init__(*args,**kw)
        self.graph_enabled=graph
        self.packed_only=packed_only
        self.runner=None
        self.graph_rows=[]
        self.residency=[]
    @contextlib.contextmanager
    def phase(self,core,device):
        with super().phase(core,device):
            # Packed-only test is performed only on ordinary, independently allocated
            # parameters. No swap across manager boundaries, no model file changes.
            with self._offload_scope(core,device) if self.packed_only else contextlib.nullcontext():
                if self.graph_enabled:self.runner=GraphReplay(device)
                try:yield
                finally:
                    if self.runner is not None:
                        runner=self.runner
                        try:runner.close()
                        finally:
                            self.graph_rows.append(runner.telemetry())
                            self.runner=None
    @contextlib.contextmanager
    def _offload_scope(self,core,device):
        from .quantized import validate_layout
        if not hasattr(torch.utils,'swap_tensors'):raise Unavailable('torch.utils.swap_tensors unavailable')
        layers=validate_layout(core,self.policy)
        selected=[m for n,m in layers.items() if self.assignments[n]!='BF16']
        params=[m.weight for m in selected]
        if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in selected):raise Unavailable('Packed-only refuses hooked linears')
        if any(type(p) is not torch.nn.Parameter or p.__dict__ or p.grad is not None or not p.is_contiguous() or p.storage_offset()!=0 or p.untyped_storage().nbytes()!=p.numel()*p.element_size() for p in params):raise Unavailable('Packed-only requires standalone ordinary parameter storage')
        if len({p.untyped_storage().data_ptr() for p in params})!=len(params):raise Unavailable('Shared weight storage; packed-only rejected')
        # Swap maintains Parameter object identity; PyTorch rejects unsafe aliases/use counts.
        # CPU originals are restored even if graph capture or inference fails.
        saved=[]
        device=torch.device(device)
        tick=time.perf_counter()
        row={'before':torch.cuda.memory_allocated(device),'original_bytes':sum(p.numel()*p.element_size() for p in params)}
        self.residency.append(row)
        try:
            for p in params:
                self.interrupt()
                with torch.inference_mode(False): cpu=torch.nn.Parameter(p.detach().to('cpu',copy=True),requires_grad=p.requires_grad)
                try:torch.utils.swap_tensors(p,cpu)
                except Exception as e:raise Unavailable('Parameter swap rejected: '+str(e)[:300]) from e
                saved.append(p)
                del cpu
            self.sync(device)
            row['after_offload']=torch.cuda.memory_allocated(device)
            row['offload_wall_s']=time.perf_counter()-tick
            if any(p.device.type!='cpu' for p in params) or row['before']-row['after_offload']<.8*row['original_bytes']:raise Unavailable('Packed-only allocation reduction not verified')
            yield
        finally:
            t=time.perf_counter()
            try:
                for p in reversed(saved):
                    with torch.inference_mode(False): gpu=torch.nn.Parameter(p.detach().to(device,copy=True),requires_grad=p.requires_grad)
                    torch.utils.swap_tensors(p,gpu)
                    del gpu
                self.sync(device)
                row['restored']=all(p.device.type=='cuda' for p in saved)
                row['restored_count']=len(saved)
                row['restore_wall_s']=time.perf_counter()-t
                if not row['restored']:raise RuntimeError('Restoration device mismatch')
            except BaseException as e:raise RestoreFailure('Packed-only restoration failed; restart ComfyUI before reuse: '+str(e)) from e
    def __call__(self,core,z,ti):
        if self.runner is None:return super().__call__(core,z,ti)
        eager=super().__call__
        return self.runner(lambda a,b:eager(core,a,b),z,ti)
    def telemetry(self):
        d=super().telemetry()
        d.update(graph_enabled=self.graph_enabled,graphs=self.graph_rows,packed_only=self.packed_only,residency=self.residency)
        # Python counters describe warmup/capture/validation, not replay execution.
        d['delivered_graph_tiles']=sum(r['delivered_replays'] for r in self.graph_rows)
        return d

class CoreMethod(torch.nn.Module):
    def __init__(self,core,phase):
        super().__init__()
        self.core=core
        self.phase=phase
    def forward(self,x):return getattr(self.core,self.phase)(x)

class ExecutionVAE(PhaseVAE):
    def __init__(self,*args,backend='graph',**kw):
        super().__init__(*args,**kw)
        self.backend=backend
        self.runner=None
        self.compiled=None
        self.signature=None
        self.accel_rows=[]
        self.current=None
    def close_acceleration(self):
        if self.runner is not None:
            runner=self.runner
            try:runner.close()
            finally:
                self.current.update(runner.telemetry())
                self.runner=None
        if self.compiled is not None:self.sync(self.device)
        self.compiled=None
        self.signature=None
        self.current=None
    def begin(self,phase,shape):
        if self.current is not None and self.current['phase']!=phase:self.close_acceleration()
        super().begin(phase,shape)
    def core_call(self,phase,x):
        if self.current is None:
            self.current={'phase':phase,'backend':self.backend,'setup_wall_s':0.,'delivered_calls':0}
            self.accel_rows.append(self.current)
        if self.backend=='graph':
            if self.runner is None:self.runner=GraphReplay(self.device)
            y=self.runner(lambda z:getattr(self.core,phase)(z),x)
        elif self.backend in ('tensorrt','inductor'):
            sig=(tuple(x.shape),x.dtype,x.device)
            if self.compiled is None:
                t=time.perf_counter()
                try:
                    wrapper=CoreMethod(self.core,phase)
                    if self.backend=='inductor':
                        import torch._inductor as inductor
                        from torch._dynamo import config as dynamo_config
                        if dynamo_config.suppress_errors:raise Unavailable('Dynamo suppress_errors enabled; strict compilation cannot be verified')
                        calls={'compiled_graphs':0,'executed_graphs':0}
                        self.current['inductor_calls']=calls
                        def backend(gm,inputs):
                            compiled=inductor.compile(gm,inputs,options={'triton.cudagraphs':False})
                            calls['compiled_graphs']+=1
                            def execute(*args):
                                calls['executed_graphs']+=1
                                return compiled(*args)
                            return execute
                        self.compiled=torch.compile(wrapper,backend=backend,fullgraph=True,dynamic=False)
                    else:
                        import torch_tensorrt
                        # Strict full compilation: no Torch fallback partitions.
                        ep=torch.export.export(wrapper,(x,))
                        self.compiled=torch_tensorrt.dynamo.compile(ep,arg_inputs=[x],device=str(x.device),require_full_compilation=True,pass_through_build_failures=True,disable_tf32=True,workspace_size=512*1024**2,optimization_level=1,cache_built_engines=False,reuse_cached_engines=False)
                        engines=[type(m).__name__ for m in self.compiled.modules() if 'TensorRTModule' in type(m).__name__]
                        graph_text=str(getattr(self.compiled,'graph',''))
                        if not engines and 'tensorrt.execute_engine' not in graph_text:raise RuntimeError('TensorRT engine execution not identifiable; refusing unverified compilation')
                        self.current['engine_module_types']=engines
                        self.current['execute_engine_graph_op']='tensorrt.execute_engine' in graph_text
                    expected=wrapper(x)
                    actual=self.compiled(x)
                    self.sync(self.device)
                    if not isinstance(actual,torch.Tensor) or actual.shape!=expected.shape or not torch.isfinite(actual).all():raise RuntimeError('Compiled VAE validation output invalid')
                    if self.backend=='inductor' and not self.current['inductor_calls']['executed_graphs']:raise RuntimeError('Inductor execution not observed; no eager fallback accepted')
                    self.current['first_tile_mae']=float((expected.float()-actual.float()).abs().mean())
                    self.signature=sig
                finally:self.current['setup_wall_s']=time.perf_counter()-t
            if sig!=self.signature:raise RuntimeError('Compiled VAE input signature changed; no fallback')
            y=self.compiled(x)
        else:raise ValueError('Unknown VAE execution backend')
        if not isinstance(y,torch.Tensor) or y.shape[0]!=len(x):raise RuntimeError('Invalid accelerated VAE tensor')
        self.current['delivered_calls']+=1
        self.core_batches[phase].append(len(x))
        return y
    def telemetry(self):return dict(super().telemetry(),execution_backend=self.backend,accelerated_phases=self.accel_rows)
