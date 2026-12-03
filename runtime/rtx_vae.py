"""Strict native RTX VAE adapter. Build out-of-process, execute on Torch stream."""
import copy
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
import torch
from .execution import CoreMethod,Unavailable
from .rtx_runtime import VERSION, child, load_runtime
from . import video as v
from .pareto import memory_snapshot
from .decoder_rtx import export_variant,tensor_status,SELECTIVE_POLICIES,parameter_precision,trace_nonfinite

GIB=1024**3
# Hold our logger for the lifetime of imported native runtime objects. SHARP may
# already own the process logger; TensorRT may still log one mismatch.
_LOGGER=None
def shared_logger(trt):
    global _LOGGER
    if _LOGGER is None:_LOGGER=trt.Logger(trt.Logger.WARNING)
    return _LOGGER
PHASE_RMSE_SCREEN=.05  # Advisory diagnostic threshold, not an admission gate.

def workspace_options(phase):
    return (2*GIB,4*GIB) if phase=="decode" else (GIB,2*GIB)

def memory_related(result):
    text="\n".join(line for line in result.get("log_tail", "").lower().splitlines() if not line.startswith("rtx build workspace bytes") and not line.lstrip().startswith("blob=make_engine"))
    return result.get("returncode")==1 and any(k in text for k in ("outofmemory", "out of memory", "insufficient workspace", "workspace limit", "insufficient memory", "workspace size"))

def precision_wrapper(core,phase,dtype):
    # Copy only for a different precision; never mutate the private BF16 control.
    wrapper=CoreMethod(core,phase).eval()
    if next(core.parameters()).dtype!=dtype:
        wrapper=copy.deepcopy(wrapper).to(dtype=dtype)
    return wrapper



def cache_key(directory, identity):
    # Include external ONNX tensor data, not just graph topology. Refit PCA
    # weights change the key. Never reuse SHARP's engine or cache.
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode())
    for path in sorted(Path(directory).rglob('*')):
        if path.is_file():
            digest.update(str(path.relative_to(directory)).encode())
            digest.update(b'\0')
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024**2),b''):digest.update(block)
    return digest.hexdigest()


def select_engine(phase,graph_key,identity,cache,target,row,device,build,mark):
    """Bounded cache/build selection. A failed native build never publishes an engine."""
    def key_for(workspace):return hashlib.sha256((graph_key+':'+str(workspace)).encode()).hexdigest()
    options=workspace_options(phase)
    ordered=sorted(options,key=lambda w:not (cache/(key_for(w)+'.engine')).is_file())
    for workspace in ordered:
        key=key_for(workspace)
        cached=cache/(key+'.engine')
        row.update(cache_key=key,cache_hit=cached.is_file(),cache_identity=dict(identity,workspace=workspace))
        if row['cache_hit']:return cached,cached
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        mem=memory_snapshot(device)
        attempt=dict(workspace=workspace,memory_before=mem)
        row['build_attempts'].append(attempt)
        if mem['device_free_bytes']<workspace+3*GIB:raise Unavailable('RTX workspace headroom insufficient: '+str(mem))
        mark('child-engine-build-'+phase+'-'+str(workspace//GIB)+'GiB')
        result=build(workspace)
        attempt['child']=result
        row['build_child']=result
        mark('child-engine-build-result-'+phase)
        if result['ok'] and target.is_file():return cached,target
        target.unlink(missing_ok=True)
        if not memory_related(result) or workspace==ordered[-1]:
            raise Unavailable('RTX '+phase+' child build failed: '+str(result)[-2200:])
    raise Unavailable('No RTX engine candidate')


class RTXPhase:
    def __init__(self,core,phase,device,site,cache,checkpoint=None,precision="native",architecture="polyphase",originals=None,fp8=False):
        self.core=core
        self.phase=phase
        self.device=device
        self.site=site
        self.cache=Path(cache)
        self.checkpoint=checkpoint
        self.engine=self.context=self.runtime=self.logger=None
        self.signature=None
        if precision not in ("native","fp16","mixed","mixed-norm",*SELECTIVE_POLICIES):raise ValueError("Unknown RTX precision")
        self.fp8=fp8
        self.precision=precision
        self.io_dtype=None
        self.stream=None
        self.architecture=architecture
        self.originals=originals or {}
        self.output_buffer=None
        self.output_bound=False
        self.accel_rows=[dict(phase=phase,backend='tensorrt-rtx',precision=precision,architecture=architecture,delivered_calls=0,engine_executions=0)]
    def mark(self,stage):
        if self.checkpoint:self.checkpoint(stage)
    def build(self,x,samples=None):
        start=time.perf_counter()
        row=self.accel_rows[0]
        wrapper=CoreMethod(self.core,self.phase).eval()
        self.io_dtype=x.dtype if self.precision=='native' else torch.float16
        self.external_dtype=x.dtype
        self.cache.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='imagesr-rtx-',dir=self.cache) as tmp:
            path=Path(tmp)/'phase.onnx'
            t=time.perf_counter()
            self.mark('onnx-export-'+self.phase)
            if self.phase=='decode' and (self.architecture!='polyphase' or self.precision in ('mixed','mixed-norm',*SELECTIVE_POLICIES)):
                export_wrapper,islands=export_variant(self.core,self.architecture,self.precision,self.originals)
                row['precision_islands']=islands
            else:export_wrapper=precision_wrapper(self.core,self.phase,self.io_dtype)
            example=x.to(dtype=self.io_dtype)
            pointwise=getattr(self,'experimental_pointwise',None)
            resample_rank=getattr(self,'experimental_resample_rank',None)
            if pointwise or resample_rank:
                if export_wrapper.core is self.core:export_wrapper=copy.deepcopy(export_wrapper)
                from .frontier055 import rewrite_pointwise,compress_resampling,capture_layout_samples
                if getattr(self,'experimental_layout_probe',False):
                    probe_path=Path(tmp)/'layout_probe.pt'
                    try:
                        torch.save(capture_layout_samples(export_wrapper,self.phase,example),probe_path)
                        torch.cuda.empty_cache()
                        row['native_conv_layout_probe']=child(self.site,self.device,'vae-conv-layout',probe_path,allocator='native',timeout=40,interrupt=v.interrupt)
                    except Exception as exc:
                        if v.cancellation(exc):raise
                        row['native_conv_layout_probe']={'error':str(exc)[:400]}
                    finally:probe_path.unlink(missing_ok=True)
                if resample_rank:row['resample_rank_rewrite']=compress_resampling(export_wrapper,resample_rank)
                if pointwise:row['pointwise_rewrite']={'layout':pointwise,'layers':rewrite_pointwise(export_wrapper,self.phase,pointwise)}
            if self.phase=='decode':
                row['decoder_parameter_elements_by_dtype']=parameter_precision(export_wrapper.core.decoder)
            if self.fp8:
                from .fp8_vae import calibration,qdq_convs,emulate_phase,activation_margin
                policy,representation=self.fp8 if isinstance(self.fp8,tuple) else ('all','packed')
                capture={'name':'core.decoder.up.1.upsample.conv.weight' if self.phase=='decode' else 'core.encoder.down.0.downsample.conv.weight'} if policy=='resample-one' else None
                calibration_samples=getattr(self,'experimental_calibration_samples',None)
                stats=getattr(self,'frozen_activation_stats',None)
                if stats is None:stats=calibration(export_wrapper,calibration_samples if calibration_samples is not None else (samples if samples is not None else [x]),capture,equalize=policy=='spatial-equalized')
                else:row['calibration_source']='bundled universal decoder'
                if getattr(self,'experimental_capture_calibration',False):self.calibration_stats=stats
                try:row['fp8_emulation']=emulate_phase(export_wrapper,example,stats,policy,representation,margin=activation_margin(policy))
                except Exception as e:
                    if v.cancellation(e):raise
                    row['fp8_emulation']={'status':'failed','error':f'{type(e).__name__}: {str(e)[:500]}'}
                if capture and 'input' in capture:
                    capture['peak']=stats[capture['name']]
                    probe_path=Path(tmp)/'conv_probe.pt'
                    torch.save(capture,probe_path)
                    try:row['fp8_real_conv_probe']=child(self.site,self.device,'fp8-conv',probe_path,allocator='native',timeout=300,interrupt=v.interrupt)
                    except Exception as e:
                        if v.cancellation(e):raise
                        row['fp8_real_conv_probe']={'status':'failed','error':str(e)[:500]}
                    finally:probe_path.unlink(missing_ok=True)
            torch.onnx.export(export_wrapper,(example,),str(path),input_names=['input'],output_names=['output'],opset_version=19 if self.fp8 else 18,dynamo=False,do_constant_folding=False)
            winograd=getattr(self,'experimental_winograd',None)
            if winograd:
                from .winograd059 import rewrite
                if not self.fp8 or self.phase!='decode':raise ValueError('Winograd experiment needs accepted FP8 decoder')
                name=winograd['name']+'.weight'
                row['winograd_rewrite']=rewrite(path,name,winograd['input_shape'],stats[name],winograd['mode'])
            if self.fp8:row['fp8_qdq']=qdq_convs(path,stats,policy=policy,representation=representation,margin=activation_margin(policy))
            if self.phase=='decode':
                # Separate exported Torch graph errors from TensorRT errors.
                row['export_eager_output']=tensor_status(export_wrapper(example))
                if row['export_eager_output']['finite']!=row['export_eager_output']['elements']:
                    row['eager_nonfinite_modules']=trace_nonfinite(export_wrapper,example)
                # A failing eager graph is diagnostic: native kernels may differ. Native finite/shape checks remain mandatory.
                import onnx
                from collections import Counter
                graph=onnx.load(str(path),load_external_data=False).graph
                row['onnx_ops']=dict(Counter(n.op_type for n in graph.node))
                row['onnx_cast_targets']=dict(Counter(str(a.i) for n in graph.node if n.op_type=='Cast' for a in n.attribute if a.name=='to'))
                del graph
            del export_wrapper,example
            row['export_wall_s']=time.perf_counter()-t
            row['engine_input_dtype']=str(self.io_dtype)
            identity=dict(schema=2,phase=self.phase,precision=self.precision,version=VERSION,site=str(self.site),gpu=torch.cuda.get_device_name(self.device),capability=torch.cuda.get_device_capability(self.device),torch=str(torch.__version__),cuda=str(torch.version.cuda))
            if self.phase=='decode' and (self.architecture!='polyphase' or self.precision not in ('native','fp16')):identity.update(schema=3,architecture=self.architecture)
            # Hash the graph once; workspace is a distinct key suffix. No build output in hash.
            if self.fp8:identity.update(fp8="calibrated-e4m3-conv-v2",coverage=policy,representation=representation)
            tuning=getattr(self,'experimental_tuning',None)
            if tuning:identity['experimental_tuning']=tuning
            if pointwise:identity['experimental_pointwise']=pointwise
            if resample_rank:identity['experimental_resample_rank']=resample_rank
            if winograd:identity['experimental_winograd']=winograd
            graph_key=cache_key(tmp,identity)
            row['build_attempts']=[]
            target=Path(tmp)/'new.engine'
            build_native=lambda workspace:child(self.site,self.device,'build',path,target,workspace,*([tuning] if tuning else []),timeout=getattr(self,'experimental_build_timeout',180 if self.fp8 and policy=='spatial-equalized' else 900),interrupt=v.interrupt)
            cached,source=select_engine(self.phase,graph_key,identity,self.cache,target,row,self.device,build_native,self.mark)
            if getattr(self,'isolated_validation',False):
                # No experimental native engine is deserialized in the ComfyUI
                # process. Verify it on real changing inputs before publishing.
                self.mark('isolated-vae-validation-'+self.phase)
                refs=[]
                inputs=[]
                for sample in (samples if samples is not None else (x,x*.91+.017)):
                    ref=wrapper(sample)
                    if not bool(torch.isfinite(ref).all()):raise Unavailable('Nonfinite eager phase reference')
                    inputs.append(sample.detach().cpu().contiguous())
                    refs.append(ref.detach().cpu().contiguous())
                    del ref
                validate_path=Path(tmp)/'validation.pt'
                torch.save({'samples':inputs,'references':refs,'phase':self.phase,'fp8':bool(self.fp8),'control_engine':str(getattr(self,'comparison_engine',''))},validate_path)
                del refs,inputs
                torch.cuda.empty_cache()
                validation=child(self.site,self.device,'validate-vae',source,validate_path,allocator='native',timeout=45,interrupt=v.interrupt)
                row['isolated_validation']=validation
                self.mark('isolated-vae-validation-result-'+self.phase)
                if not validation.get('ok') and row.get('cache_hit') and self.cache.name=='frontier055':
                    # Private optional cache only. Rebuild once rather than repeatedly
                    # trusting a corrupt/stale engine. No accepted cache deletion.
                    from .rtx_runtime import remaining_seconds
                    if remaining_seconds()>55:
                        row['rejected_cached_validation']=validation
                        cached.unlink(missing_ok=True)
                        cached,source=select_engine(self.phase,graph_key,identity,self.cache,target,row,self.device,build_native,self.mark)
                        validation=child(self.site,self.device,'validate-vae',source,validate_path,allocator='native',timeout=45,interrupt=v.interrupt)
                        row['isolated_validation']=validation
                        self.mark('isolated-vae-cache-retry-result-'+self.phase)
                if not validation.get('ok'):raise Unavailable('Isolated VAE engine validation failed: '+str(validation)[-1800:])
                if not row['cache_hit']:os.replace(target,cached)
                self.cached_engine=cached
                self.signature=(tuple(x.shape),x.dtype,x.device)
                row.update(setup_wall_s=time.perf_counter()-start,input_dtype=str(x.dtype),engine_input_dtype=str(self.io_dtype),serialized_bytes=cached.stat().st_size,validation=validation.get('validation'),native_phase_median_ms=validation.get('candidate_median_ms'))
                return
            self.mark('parent-engine-load-'+self.phase)
            trt=load_runtime(self.site)
            self.logger=shared_logger(trt)
            self.runtime=trt.Runtime(self.logger)
            self.engine=self.runtime.deserialize_cuda_engine(source.read_bytes())
            row['serialized_bytes']=source.stat().st_size
            if self.engine is None:raise Unavailable('RTX engine deserialization failed; if cached, remove only this Kandinsky engine: '+cached.name)
            self.context=self.engine.create_execution_context()
            if self.context is None:raise Unavailable('RTX context creation failed')
            if {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}!={'input','output'}:raise Unavailable('Unexpected RTX engine IO')
            row['io_formats']={}
            for name in ('input','output'):
                if self.phase=='decode' and hasattr(self.engine,'get_tensor_format') and hasattr(trt,'TensorFormat'):
                    fmt=self.engine.get_tensor_format(name)
                    row['io_formats'][name]=str(fmt)
                    if fmt!=trt.TensorFormat.LINEAR:raise Unavailable('Nonlinear RTX IO not supported by contiguous Torch bindings: '+str(fmt))
                if self.engine.get_tensor_location(name)!=trt.TensorLocation.DEVICE:raise Unavailable('RTX engine requires non-device binding')
                if (self.engine.get_tensor_mode(name)==trt.TensorIOMode.INPUT)!=(name=='input'):raise Unavailable('RTX binding direction mismatch')
            def dtype(name):
                value=self.engine.get_tensor_dtype(name)
                for n,t in [('FLOAT',torch.float32),('HALF',torch.float16),('BF16',torch.bfloat16)]:
                    if hasattr(trt.DataType,n) and value==getattr(trt.DataType,n):return t
                raise Unavailable('Unsupported RTX engine dtype: '+str(value))
            self.output_shape=tuple(self.context.get_tensor_shape('output'))
            self.output_dtype=dtype('output')
            if self.output_dtype!=self.io_dtype:raise Unavailable('RTX engine changed requested output dtype')
            if tuple(self.context.get_tensor_shape('input'))!=tuple(x.shape) or dtype('input')!=self.io_dtype or any(n<=0 for n in self.output_shape):raise Unavailable('RTX engine changed static shape or input dtype')
            if self.fp8:
                try:
                    ins=self.engine.create_engine_inspector()
                    ins.execution_context=self.context
                    row['fp8_engine_inspector']=str(ins.get_engine_information(trt.LayerInformationFormat.JSON))[:60000]
                except Exception as e:row['fp8_inspector_error']=str(e)[:400]
            self.stream=torch.cuda.Stream(device=self.device)
            self.mark('parent-phase-validation-'+self.phase)
            checks=[]
            for sample in (samples if samples is not None else (x,x*.91+.017)):
                ref=wrapper(sample)
                out=self.infer(sample)
                torch.cuda.synchronize(self.device)
                if out.dtype!=ref.dtype or out.shape!=ref.shape or not torch.isfinite(out).all() or not torch.isfinite(ref).all():
                    row['invalid_output']={'reference':tensor_status(ref),'native':tensor_status(out)}
                    self.mark('phase-invalid-output-'+self.phase)
                    raise Unavailable('RTX output dtype/shape/finite validation failed: '+str(row['invalid_output']))
                diff=(out.float()-ref.float()).abs()
                mae=float(diff.mean())
                rel=float(diff.square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8))
                checks.append(dict(mae=mae,relative_rmse=rel,reference_rms=float(ref.float().square().mean().sqrt()),output_rms=float(out.float().square().mean().sqrt()),output_min=float(out.float().min()),output_max=float(out.float().max())))
                row['validation']=checks
                if self.fp8 and rel>20 and mae>10:
                    raise Unavailable('Catastrophic raw FP8 output corruption; not a perceptual threshold: '+str(checks[-1]))
                row['phase_rmse_advisory_exceeded']=any(c['relative_rmse']>PHASE_RMSE_SCREEN for c in checks)
                # Numerical proximity is advisory for this experiment. Shape, dtype
                # and finite values above are hard gates, independent of RMSE.
            if not row['cache_hit']:os.replace(target,cached)
            self.cached_engine=cached
            self.signature=(tuple(x.shape),x.dtype,x.device)
            row.update(setup_wall_s=time.perf_counter()-start,runtime_version=str(trt.__version__),input_dtype=str(x.dtype),output_dtype=str(self.external_dtype),engine_output_dtype=str(self.output_dtype))
    def infer(self,x):
        caller=torch.cuda.current_stream(x.device)
        # RTX warns that default-stream enqueue can force device synchronization.
        # A dedicated stream serializes this phase and hands completion back to caller.
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            x.record_stream(self.stream)
            a=x.to(dtype=self.io_dtype).contiguous()
            # Reuse only when conversion creates an independent delivered tensor.
            # Native BF16 output is owned by the caller and must not alias scratch.
            reuse=self.phase=='decode' and self.output_dtype!=self.external_dtype
            if reuse and self.output_buffer is None:self.output_buffer=torch.empty(self.output_shape,dtype=self.output_dtype,device=x.device)
            out=self.output_buffer if reuse else torch.empty(self.output_shape,dtype=self.output_dtype,device=x.device)
            if not self.context.set_tensor_address('input',a.data_ptr()):raise RuntimeError('RTX input bind failed')
            if not reuse or not self.output_bound:
                if not self.context.set_tensor_address('output',out.data_ptr()):raise RuntimeError('RTX output bind failed')
                self.output_bound=reuse
            if not self.context.execute_async_v3(self.stream.cuda_stream):raise RuntimeError('RTX execute_async_v3 failed')
            result=out.to(dtype=self.external_dtype)
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        self.accel_rows[0]['engine_executions']+=1
        return result
    def screen(self,samples,reference_call,repeats=7):
        row=self.accel_rows[0]
        self.build(samples[0],samples)
        # Warm JIT/Inductor separately; time synchronized wall including boundary casts.
        def median(fn):
            import statistics
            for x in samples:
                fn(x)
                torch.cuda.synchronize(self.device)
            times=[]
            for i in range(repeats):
                v.interrupt()
                x=samples[i%len(samples)]
                torch.cuda.synchronize(self.device)
                t=time.perf_counter()
                y=fn(x)
                torch.cuda.synchronize(self.device)
                times.append((time.perf_counter()-t)*1000)
                del y
            return statistics.median(times),times
        if self.phase=='decode':
            import statistics
            for fn in (reference_call,self.infer):
                for x in samples:
                    fn(x)
                    torch.cuda.synchronize(self.device)
            rt=[]
            nt=[]
            ref_events=[]
            native_events=[]
            for i in range(repeats):
                v.interrupt()
                x=samples[i%len(samples)]
                order=[(reference_call,rt,ref_events),(self.infer,nt,native_events)]
                if i%2:order.reverse()
                for fn,wall,events in order:
                    torch.cuda.synchronize(self.device)
                    a=torch.cuda.Event(enable_timing=True)
                    b=torch.cuda.Event(enable_timing=True)
                    t=time.perf_counter()
                    a.record()
                    y=fn(x)
                    b.record()
                    b.synchronize()
                    wall.append((time.perf_counter()-t)*1000)
                    events.append(a.elapsed_time(b))
                    del y
            ref=statistics.median(rt)
            native=statistics.median(nt)
            row['native_gpu_event_ms']=native_events
            row['inductor_gpu_event_ms']=ref_events
            row['timing_order']='paired alternating AB/BA; wall includes casts, event record and synchronization'
        else:
            ref,rt=median(reference_call)
            native,nt=median(self.infer)
        row['inductor_validation']=[]
        for x in samples:
            a=reference_call(x)
            b=self.infer(x)
            torch.cuda.synchronize(self.device)
            if a.shape!=b.shape or a.dtype!=b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise Unavailable('Invalid matched Inductor validation output')
            d=(a.float()-b.float()).abs()
            row['inductor_validation'].append(dict(mae=float(d.mean()),relative_rmse=float(d.square().mean().sqrt()/a.float().square().mean().sqrt().clamp_min(1e-8))))
            del a,b,d
        row['microbench']=dict(inductor_median_ms=ref,rtx_median_ms=native,inductor_ms=rt,rtx_ms=nt,speedup=ref/max(native,1e-9),samples=len(samples))
        self.mark('phase-screen-result-'+self.phase)
        if self.phase=='decode':
            # Separate child/context so profiler never changes measured execution.
            self.mark('child-layer-profile-decode')
            try:
                if memory_snapshot(self.device)['device_free_bytes']<3*GIB:raise OSError('Less than 3 GiB free for optional child profiling')
                with tempfile.TemporaryDirectory(prefix='imagesr-rtx-profile-',dir=self.cache) as tmp:
                    sample=Path(tmp)/'sample.pt'
                    torch.save(samples[0].to(dtype=self.io_dtype).detach().cpu(),sample)
                    row['layer_profile']=child(self.site,self.device,'profile',self.cached_engine,sample,timeout=120,interrupt=v.interrupt)
            except (OSError,TimeoutError) as exc:row['layer_profile']={'ok':False,'error':str(exc)}
            self.mark('child-layer-profile-result-decode')
        return row['microbench']
    def core_call(self,phase,x):
        if phase!=self.phase:raise RuntimeError('Unexpected RTX phase')
        if self.signature is None:self.build(x)
        if (tuple(x.shape),x.dtype,x.device)!=self.signature:raise RuntimeError('RTX signature mismatch')
        y=self.infer(x)
        self.accel_rows[0]['delivered_calls']+=1
        return y
    def close_acceleration(self):
        torch.cuda.synchronize(self.device)
        self.context=self.engine=self.runtime=self.logger=self.stream=None
        self.output_buffer=None
        self.output_bound=False
        self.core=None
        self.originals={}
