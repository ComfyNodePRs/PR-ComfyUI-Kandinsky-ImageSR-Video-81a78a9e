"""Private packed-only replica. Original Comfy patcher and parameters never mutated.
CPU reload, one linear at a time packed on CUDA, then only packed buffers + small
unquantized tensors moved to GPU. Scoped to benchmark, not a production loader.
"""
import inspect
import time
import gc
import torch
from .quantized import QuantizedCorrection, PackedBackend, validate_layout, verify_shared_attention
from .precision import packed_bytes
from .execution import Unavailable
from .pareto import memory_snapshot
from .critical_path import FusedQKV,group_role

class PackedLinear(torch.nn.Module):
    def __init__(self, original, packed, controller, backend, name, device):
        super().__init__()
        self.in_features=original.in_features
        self.out_features=original.out_features
        for i,t in enumerate(packed):self.register_buffer(f'packed_{i}',t)
        self.register_buffer('bias',None if original.bias is None else original.bias.detach().to(device,copy=True))
        # Same verified QKV cache and exact backend as eager path.
        self.forward=controller._replacement(name,self,'NVFP4',tuple(packed),backend)

class PackedReplica:
    def __init__(self,model,upstream,policy,device,sync,interrupt,log,*,fuse_qkv=False):
        self.core=None
        self.device=torch.device(device)
        self.sync=sync
        self.info={}
        self.controller=None
        self.backend=None
        module=inspect.getmodule(type(upstream))
        K=module.K
        if getattr(model,'precision',None)!='bfloat16' or not callable(getattr(module,'_resolve',None)) or not callable(getattr(K,'load_transformer',None)):
            raise Unavailable('Unrecognized upstream BF16 checkpoint loader')
        self.info['before']=memory_snapshot(device)
        tick=time.perf_counter()
        # Conservative estimate leaves room for the transformer scratch and VAE.
        free=self.info['before']['device_free_bytes']+max(0,self.info['before']['reserved_bytes']-self.info['before']['allocated_bytes'])
        if free<5*1024**3:raise Unavailable('Private packed replica requires at least 5 GiB free/unused reserved CUDA memory before build')
        try:
            import psutil
            if psutil.virtual_memory().available<7*1024**3:raise Unavailable('CPU checkpoint reload requires at least 7 GiB available RAM')
        except ImportError:pass
        try:
            core=K.load_transformer(module._resolve(model.name),'bfloat16')
            self.core=core
            if core is model.patcher.model or any(t.device.type!='cpu' for t in list(core.parameters())+list(core.buffers())):raise Unavailable('Expected independent CPU checkpoint replica')
            if tuple(core.baked)!=tuple(model.baked):raise Unavailable('Replica timestep table differs')
            verify_shared_attention(core)
            layers=validate_layout(core,policy)
            q=QuantizedCorrection('NVFP4',policy,interrupt,sync,share_qkv=True)
            self.controller=q
            backend=PackedBackend({'NVFP4'},self.device)
            self.backend=backend
            total=0
            original_bytes=0
            fused={}
            q.fused_qkv=fused
            for name in list(layers):
                interrupt()
                old=layers.pop(name)
                w=old.weight
                if w.dtype!=torch.bfloat16 or w.device.type!='cpu' or w.shape[0]%16 or w.shape[1]%16:raise Unavailable('Unexpected replica linear layout: '+name)
                original_bytes+=w.numel()*w.element_size()
                group,role=group_role(name)
                if fuse_qkv and group is not None:
                    if group not in fused:
                        # Still on CPU: pack one combined weight, not three independent GEMMs.
                        if role!='to_query':raise Unavailable('Unexpected QKV traversal order')
                        originals=[old]+[layers[group+'.'+r] for r in ('to_key','to_value')]
                        if any(a.bias is None or a.weight.dtype!=torch.bfloat16 or a.in_features!=old.in_features for a in originals):raise Unavailable('Unsupported fused QKV layout')
                        gpu=torch.cat([a.weight.detach() for a in originals],dim=0).to(self.device)
                        packed=backend.pack('NVFP4',gpu.contiguous())
                        sync(self.device)
                        bias=torch.cat([a.bias.detach() for a in originals]).to(self.device)
                        fused[group]=FusedQKV(packed,bias,[a.out_features for a in originals],backend)
                        total+=packed_bytes(packed)
                        del gpu,originals
                    packed=fused[group].packed
                else:
                    gpu=w.detach().to(self.device,copy=True)
                    packed=backend.pack('NVFP4',gpu.contiguous())
                    sync(self.device)
                    total+=packed_bytes(packed)
                    del gpu
                parent,attr=name.rsplit('.',1)
                setattr(core.get_submodule(parent),attr,PackedLinear(old,packed,q,backend,name,self.device))
                del old,w,packed
            core.to(self.device)
            sync(self.device)
            if any(isinstance(core.get_submodule(n),torch.nn.Linear) or hasattr(core.get_submodule(n),'weight') for n in policy['expected_layers']):raise RuntimeError('Dense block weight retained')
            q.active=True
            q.packed_layers=len(policy['expected_layers'])
            q.packed_bytes_max=total
            self.info.update(fused_qkv_groups=len(fused),original_linear_bytes=original_bytes,packed_linear_bytes=total,remaining_parameter_bytes=sum(t.numel()*t.element_size() for t in core.parameters()),registered_buffer_bytes=sum(t.numel()*t.element_size() for t in core.buffers()),after=memory_snapshot(device),setup_wall_s=time.perf_counter()-tick)
            log(f'Private NVFP4 replica: {total/1024**3:.2f} GiB packed linear buffers; original checkpoint unchanged')
        except BaseException:
            self.close()
            raise
    def __call__(self,core,z,ti):
        if core is not self.core:raise RuntimeError('Unexpected private transformer core')
        return self.controller(core,z,ti)
    def close(self):
        if self.controller is not None:
            self.controller.active=False
            self.controller.activation_cache.clear()
            for f in getattr(self.controller,"fused_qkv",{}).values():f.clear()
            getattr(self.controller,"fused_qkv",{}).clear()
        # Break closure references before releasing private CUDA tensors.
        if self.core is not None:
            for m in self.core.modules():
                if isinstance(m,PackedLinear):m.__dict__.pop('forward',None)
        self.core=None
        self.controller=None
        self.backend=None
        gc.collect()
        self.sync(self.device)
    def telemetry(self):return dict(self.info,quantization=self.controller.telemetry() if self.controller is not None else None)
