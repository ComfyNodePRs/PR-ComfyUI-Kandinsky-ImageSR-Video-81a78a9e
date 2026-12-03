"""Phase-managed inference prototype. No monkeypatch or duplicate model weights.
The existing grouped scheduler owns tile arithmetic and ordering. A local adapter
invokes the FLUX VAE core directly after a single Comfy-managed load per phase.
Benchmark only: never silently uses a different VAE execution path for delivery.
"""
import contextlib
import time
import torch

class PhaseVAE:
    def __init__(self, vae, device, mm, sync, optimization="existing"):
        self.vae, self.device, self.mm, self.sync = vae, torch.device(device), mm, sync
        self.core = vae.first_stage_model
        if (type(self.core).__name__ != 'AutoencodingEngine' or vae.latent_channels != 16
            or vae.latent_dim != 2 or vae.downscale_ratio != 8 or vae.upscale_ratio != 8
            or getattr(self.core, 'comfy_has_chunked_io', False) or getattr(vae, 'handles_tiling', False)):
            raise RuntimeError('Direct engine supports conventional FLUX AutoencodingEngine only')
        if torch.device(vae.device) != self.device or torch.device(vae.patcher.load_device) != self.device:
            raise RuntimeError('VAE and transformer must share one device')
        if optimization not in ('existing','channels-last','channels-last-b2','channels-last-encode-b2','channels-last-fp16'):
            raise ValueError('Unknown VAE optimization')
        if optimization=='channels-last-fp16' and vae.vae_dtype==torch.float16:
            raise RuntimeError('VAE already uses FP16; duplicate autocast trial skipped')
        self.optimization=optimization
        self.batch_size=2 if optimization in ('channels-last-b2','channels-last-encode-b2') else 1
        self.decode_batch_size=2 if optimization=='channels-last-b2' else 1
        self.input_samples={}
        self.phase_batch=0
        self.core_batches={'encode':[],'decode':[]}
        self.conv_samples={}
        self.phase = None
        self.events = []
        self.calls = {'encode':0,'decode':0}
        self.core_wall = {'encode':0.,'decode':0.}
        self.load_wall = 0.
        self.out_dtype = vae.vae_output_dtype() if hasattr(vae,'vae_output_dtype') else torch.float32
    def __getattr__(self, name):
        return getattr(self.vae, name)
    def begin(self, phase, shape):
        if phase == self.phase and shape[0]<=self.phase_batch:
            return
        v=self.vae
        estimate_fn=getattr(v,'memory_used_'+phase)
        # Reject if either the actual batch estimate or a linear singleton bound exceeds headroom.
        estimate=max(int(estimate_fn(shape,v.vae_dtype)),int(estimate_fn((1,*shape[1:]),v.vae_dtype))*shape[0])
        if estimate <= 0: raise RuntimeError('Unrecognized VAE memory estimate')
        self.sync(self.device)
        t=time.perf_counter()
        self.mm.load_models_gpu([v.patcher],memory_required=estimate,force_full_load=True)
        self.sync(self.device)
        dt=time.perf_counter()-t
        self.load_wall+=dt
        free=None
        if self.device.type=='cuda':
            # Include only allocator-reserved but unallocated memory, with safety margin.
            free=int(torch.cuda.mem_get_info(self.device)[0])+max(0,torch.cuda.memory_reserved(self.device)-torch.cuda.memory_allocated(self.device))
        event={'phase':phase,'shape':list(shape),'estimated_activation_bytes':estimate,'available_bytes':free,'load_wall_s':dt,'loaded_size':int(v.patcher.loaded_size()) if hasattr(v.patcher,'loaded_size') else None}
        self.events.append(event)
        if free is not None and free < estimate+512*1024**2:
            raise RuntimeError(f'Direct VAE {phase}: conservative memory gate rejected phase (free={free}, estimate={estimate})')
        self.phase=phase
        self.phase_batch=shape[0]
    def context(self):
        ctx=getattr(self.mm,'cuda_device_context',None)
        return ctx(self.device) if ctx else contextlib.nullcontext()
    def core_call(self,phase,x):
        if self.optimization!='existing':x=x.contiguous(memory_format=torch.channels_last)
        if phase not in self.input_samples:self.input_samples[phase]={'dtype':str(x.dtype),'stride':list(x.stride()),'channels_last':x.is_contiguous(memory_format=torch.channels_last)}
        amp=self.optimization=='channels-last-fp16'
        if amp and self.device.type!='cuda':raise RuntimeError('FP16 autocast screen requires CUDA')
        # Sample one Conv2d output per phase to verify actual convolution dtype/layout.
        handle=None
        if self.optimization!='existing' and phase not in self.conv_samples:
            module=getattr(self.core,'encoder' if phase=='encode' else 'decoder',None)
            conv=next((m for m in module.modules() if isinstance(m,torch.nn.Conv2d)),None) if module is not None else None
            if conv is not None:
                def observe(m,a,y):
                    if isinstance(y,torch.Tensor):self.conv_samples[phase]={'dtype':str(y.dtype),'channels_last':y.is_contiguous(memory_format=torch.channels_last)}
                handle=conv.register_forward_hook(observe)
        try:
            with (torch.autocast('cuda',dtype=torch.float16,cache_enabled=False) if amp else contextlib.nullcontext()):
                y=getattr(self.core,phase)(x)
        finally:
            if handle is not None:handle.remove()
        if y.shape[0]!=x.shape[0]:raise RuntimeError('VAE batch output count mismatch')
        if amp and self.conv_samples.get(phase,{}).get('dtype')!='torch.float16':raise RuntimeError('FP16 convolution not verified for '+phase)
        if amp and not torch.isfinite(y).all():raise RuntimeError('Nonfinite FP16 VAE output before clamping: '+phase)
        self.core_batches[phase].append(int(x.shape[0]))
        return y
    def encode(self, pixels):
        v=self.vae
        if pixels.ndim!=4 or not 1<=pixels.shape[0]<=self.batch_size or pixels.shape[-1]!=3: raise ValueError('Expected bounded RGB tile batch')
        x=v.vae_encode_crop_pixels(pixels).movedim(-1,1)
        self.begin('encode',x.shape)
        with self.context():
            x=v.process_input(x).to(dtype=v.vae_dtype).to(self.device)
            self.sync(self.device)
            t=time.perf_counter()
            z=self.core_call('encode',x)
            self.sync(self.device)
            self.core_wall['encode']+=time.perf_counter()-t
            self.calls['encode']+=1
            return z.to(v.output_device).to(dtype=self.out_dtype)
    def decode(self, z):
        v=self.vae
        if z.ndim!=4 or not 1<=z.shape[0]<=self.decode_batch_size or z.shape[1]!=16: raise ValueError('Expected bounded 16-channel latent batch')
        self.begin('decode',z.shape)
        with self.context():
            z=z.to(device=self.device,dtype=v.vae_dtype)
            self.sync(self.device)
            t=time.perf_counter()
            p=self.core_call('decode',z)
            self.sync(self.device)
            self.core_wall['decode']+=time.perf_counter()-t
            self.calls['decode']+=1
            p=p.to(device=v.output_device,dtype=self.out_dtype,copy=True)
            v.process_output(p)
            return p.movedim(1,-1)
    def telemetry(self):
        return {'phase_loads':self.events,'phase_load_wall_s':self.load_wall,'direct_calls':self.calls,'core_synchronized_wall_s':self.core_wall,'vae_core':type(self.core).__name__,'vae_optimization':self.optimization,'core_batch_sizes':self.core_batches,'sampled_conv_outputs':self.conv_samples,'configured_vae_batch':self.batch_size,'configured_decode_batch':self.decode_batch_size,'sampled_core_inputs':self.input_samples}

def phase_engine(grouped, upstream, model, vae, image, factor, creativity, overlap, sync, interrupt, log, rectangular=False, capture=None, conditioning_factor=None, transformer_fn=None,vae_optimization="existing"):
    import comfy.model_management as mm
    device=torch.device(model.patcher.load_device)
    if device.type!='cuda': raise RuntimeError('Direct engine requires CUDA')
    proxy=PhaseVAE(vae,device,mm,sync,optimization=vae_optimization)
    kwargs={"vae_batch":proxy.batch_size,"vae_decode_batch":proxy.decode_batch_size} if proxy.batch_size>1 else {}
    try:
        out,row=grouped(upstream,model,proxy,image,factor,creativity,overlap,sync,interrupt,log,group_size=2,rectangular=rectangular,capture=capture,conditioning_factor=conditioning_factor,transformer_fn=transformer_fn,**kwargs)
    except Exception as e:
        # Attach bounded, non-tensor diagnostics to errors for the benchmark report.
        e.engine_telemetry=proxy.telemetry()
        raise
    row.update(backend='Phase-managed rectangular' if rectangular else 'Phase-managed VAE engine',engine=proxy.telemetry(),note='CPU tile math; VAE core directly called, no tiled fallback; synchronized per-core-call telemetry adds overhead. Comfy manager retained at phase boundaries.')
    return out,row
