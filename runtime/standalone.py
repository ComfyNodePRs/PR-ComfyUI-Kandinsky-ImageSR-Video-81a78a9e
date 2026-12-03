"""Benchmark-only FLUX.1 VAE replica with ordinary PyTorch parameter operations.
No global monkeypatching, no original parameter relocation, no checkpoint writes.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from .engine import PhaseVAE
from .execution import ExecutionVAE, Unavailable
from .pareto import memory_snapshot


class PlainAttention(nn.Module):
    def __init__(self, old):
        super().__init__()
        for key in ('norm','q','k','v','proj_out'):
            setattr(self,key,getattr(old,key))
    def forward(self,x):
        h=self.norm(x)
        b,c,y,z=h.shape
        q=self.q(h).flatten(2).transpose(1,2).unsqueeze(1)
        k=self.k(h).flatten(2).transpose(1,2).unsqueeze(1)
        v=self.v(h).flatten(2).transpose(1,2).unsqueeze(1)
        a=F.scaled_dot_product_attention(q,k,v).squeeze(1).transpose(1,2).reshape(b,c,y,z)
        return x+self.proj_out(a)


def plainify(core):
    """Replace known Comfy leaf operations, rejecting unfamiliar parameter owners."""
    replaced={}
    for name,old in list(core.named_modules()):
        if not name:continue
        typ=type(old).__name__
        if isinstance(old,nn.Conv2d):
            new=nn.Conv2d(old.in_channels,old.out_channels,old.kernel_size,old.stride,old.padding,old.dilation,old.groups,old.bias is not None,old.padding_mode,device='meta')
        elif isinstance(old,nn.GroupNorm):
            new=nn.GroupNorm(old.num_groups,old.num_channels,old.eps,old.affine,device='meta')
        elif isinstance(old,nn.Linear):
            new=nn.Linear(old.in_features,old.out_features,old.bias is not None,device='meta')
        elif isinstance(old,nn.LayerNorm):
            new=nn.LayerNorm(old.normalized_shape,old.eps,old.elementwise_affine,old.bias is not None,device='meta')
        else:
            if list(old.parameters(recurse=False)):
                raise Unavailable('Unrecognized VAE parameter-owning module: '+name+' '+typ)
            continue
        if any(getattr(old,k,None) for k in ('weight_function','bias_function')):
            raise Unavailable('Unexpected patched VAE leaf: '+name)
        parent,_,attr=name.rpartition('.')
        setattr(core.get_submodule(parent) if parent else core,attr,new)
        replaced[typ]=replaced.get(typ,0)+1
    for name,old in list(core.named_modules()):
        if type(old).__name__=='AttnBlock':
            if not all(hasattr(old,k) for k in ('norm','q','k','v','proj_out')):
                raise Unavailable('Unexpected VAE attention layout')
            parent,_,attr=name.rpartition('.')
            setattr(core.get_submodule(parent) if parent else core,attr,PlainAttention(old))
            replaced['AttnBlock']=replaced.get('AttnBlock',0)+1
    if not replaced.get('AttnBlock'):raise Unavailable('Expected FLUX VAE attention blocks not found')
    return replaced


def build_core(path, dtype, device):
    from safetensors.torch import load_file
    from comfy.ldm.models.autoencoder import AutoencodingEngine
    # Exact conventional FLUX.1 architecture from installed VAE loader.
    config=dict(double_z=True,z_channels=16,resolution=256,in_channels=3,out_ch=3,ch=128,ch_mult=[1,2,4,4],num_res_blocks=2,attn_resolutions=[],dropout=0.)
    with torch.device('meta'):
        core=AutoencodingEngine(regularizer_config={'target':'comfy.ldm.models.autoencoder.DiagonalGaussianRegularizer'},encoder_config={'target':'comfy.ldm.modules.diffusionmodules.model.Encoder','params':config},decoder_config={'target':'comfy.ldm.modules.diffusionmodules.model.Decoder','params':config})
    replaced=plainify(core)
    sd=load_file(str(path),device='cpu')
    # Strict load is essential: do not accept other VAE architectures or incomplete checkpoints.
    expected=core.state_dict()
    if set(expected)!=set(sd) or any(expected[k].shape!=sd[k].shape for k in expected):
        raise Unavailable('Standalone VAE requires exact conventional FLUX.1 ae.safetensors key/shape layout')
    core.load_state_dict({k:t.to(dtype=dtype) if t.is_floating_point() else t for k,t in sd.items()},strict=True,assign=True)
    del sd,expected
    core.requires_grad_(False).eval().to(device)
    return core,replaced


def unload_managed(mm, model, vae, device, sync, require_clear=True):
    """Explicit benchmark boundary using public manager API; no patcher mutation."""
    if not callable(getattr(mm,'unload_all_models',None)):
        raise Unavailable('Public unload_all_models API unavailable')
    patchers=(model.patcher,vae.patcher)
    if any(not callable(getattr(p,'loaded_size',None)) for p in patchers):
        raise Unavailable('Cannot verify managed GPU weight release')
    sync(device)
    before=memory_snapshot(device)
    mm.unload_all_models()
    sync(device)
    torch.cuda.empty_cache()
    sync(device)
    sizes=[int(p.loaded_size()) for p in patchers]
    after=memory_snapshot(device)
    # Additionally reject plainly resident original parameters (including virtual device tensors).
    resident=[]
    for p in patchers:
        resident.append(sum(t.numel()*t.element_size() for t in p.model.parameters() if t.device.type=='cuda'))
    result={'before':before,'after':after,'loaded_sizes':sizes,'original_cuda_parameter_bytes':resident,'verified_clear':not any(sizes+resident)}
    if require_clear and not result['verified_clear']:
        e=Unavailable('Managed GPU weights not verified clear: loaded sizes='+str(sizes)+' CUDA parameter bytes='+str(resident))
        e.execution_telemetry={'managed_unload':result}
        raise e
    return result


class StandaloneVAE(PhaseVAE):
    def __init__(self,vae,device,mm,sync,core,backend='existing'):
        super().__init__(vae,device,mm,sync)
        self.core=core
        self.backend=backend
        self.adapters={}
    def begin(self,phase,shape):
        if self.phase==phase:return
        estimate=int(getattr(self.vae,'memory_used_'+phase)(shape,self.vae.vae_dtype))
        m=memory_snapshot(self.device)
        free=m['device_free_bytes']+max(0,m['reserved_bytes']-m['allocated_bytes'])
        self.events.append({'phase':phase,'shape':list(shape),'estimated_activation_bytes':estimate,'available_bytes':free,'manager_load':False})
        if estimate<=0 or free<estimate+512*1024**2:raise Unavailable('Standalone VAE scratch-memory gate rejected '+phase)
        self.phase=phase
    def core_call(self,phase,x):
        if self.backend=='existing':return super().core_call(phase,x)
        if phase not in self.adapters:
            a=ExecutionVAE(self.vae,self.device,self.mm,self.sync,backend=self.backend)
            a.core=self.core
            self.adapters[phase]=a
        y=self.adapters[phase].core_call(phase,x)
        self.core_batches[phase].append(len(x))
        return y
    # Intentionally no close_acceleration method: retain one compiled callable per phase
    # through all groups of this trial; only release at trial end.
    def close(self):
        for a in self.adapters.values():a.close_acceleration()
        self.adapters.clear()
        self.core=None
    def telemetry(self):
        return dict(super().telemetry(),standalone=True,execution_backend=self.backend,accelerated_phases=[r for a in self.adapters.values() for r in a.accel_rows])
