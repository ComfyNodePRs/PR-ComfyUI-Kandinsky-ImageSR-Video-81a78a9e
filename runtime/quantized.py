"""Scoped inference adapter for the calibrated ordinary Kandinsky block linears.
Original BF16 parameters remain resident and unchanged. No persistent conversion.
"""
import contextlib
import ast
import hashlib
import inspect
import textwrap
import json
import time
from pathlib import Path
from collections import Counter
import torch
from . import precision
from .calibration import select_all
from .pareto import Correction

MODES=('FP8','NVFP4','conservative','balanced','aggressive')

def load_policy():
    return json.loads((Path(__file__).parent/'runtime_data/precision_policy.json').read_text(encoding='utf-8'))

def assignments_for(mode, policy):
    names=policy['expected_layers']
    if mode in ('BF16','FP8','NVFP4'): return dict.fromkeys(names,mode)
    if mode not in policy['policies']: raise ValueError('Unknown precision policy')
    result=policy['policies'][mode]
    if set(result)!=set(names) or not set(result.values())<={'BF16','FP8','NVFP4'}:raise ValueError('Invalid calibration assignments')
    return dict(result)

def validate_layout(core,policy):
    layers=dict(select_all(core))
    if set(layers)!=set(policy['expected_layers']):raise ValueError('Transformer layout differs from calibrated model')
    for name,mod in layers.items():
        if list(mod.weight.shape)!=policy['weight_shapes'][name]:raise ValueError('Calibrated shape mismatch: '+name)
    return layers

# AST fingerprint of the actual installed Attention.forward captured in v0.1.9.
# Sharing assumes Q/K/V consume the same immutable tensor, not merely the same shape.
def verify_shared_attention(core):
    expected='91b94844749a526df0ecf84af1ac6826283e74f78ebe8304c9d18c34f89cdfb8'
    checked=set()
    for block in core.visual_transformer_blocks:
        fn=type(block.self_attention).forward
        if 'forward' in block.self_attention.__dict__:raise RuntimeError('Unexpected instance attention forward override')
        if fn in checked:continue
        tree=ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        if hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()!=expected:
            raise RuntimeError('Installed attention forward differs from verified QKV sharing layout')
        checked.add(fn)
    return True

class PackedBackend:
    def __init__(self,modes,device):
        if torch.device(device).type!='cuda':raise ValueError('Quantized inference requires CUDA')
        self.nv=None
        self.quant8=None
        if 'NVFP4' in modes:
            if torch.cuda.get_device_capability(device)[0]<10:raise RuntimeError('NVFP4 requires Blackwell or later')
            self.nv=precision.NVBackend()
        if 'FP8' in modes:
            import comfy_kitchen as ck
            self.quant8=ck.registry.get_implementation('quantize_per_tensor_fp8',backend='cuda')
    def pack(self,mode,x):
        if mode=='NVFP4':return self.nv.pack(x)
        scale=precision.scale_for(x,448.)
        q=self.quant8(x.contiguous(),scale,output_type=torch.float8_e4m3fn)
        if q.dtype!=torch.float8_e4m3fn or q.shape!=x.shape:raise ValueError('Unexpected FP8 packed format')
        return q,scale
    def multiply(self,mode,a,b,bias):
        if mode=='NVFP4':return self.nv.multiply(a,b,bias)
        qa,sa=a
        qb,sb=b
        return torch._scaled_mm(qa,qb.t(),scale_a=sa,scale_b=sb,bias=bias,out_dtype=torch.bfloat16)

class QuantizedCorrection:
    def __init__(self,mode,policy,interrupt,sync,backend_factory=PackedBackend,share_qkv=False):
        self.mode=mode
        self.policy=policy
        self.assignments=assignments_for(mode,policy)
        self.interrupt=interrupt
        self.sync=sync
        self.backend_factory=backend_factory
        self.share_qkv=share_qkv
        self.activation_cache={}
        self.cache_block=None
        self.activation_packs=Counter()
        self.activation_hits=Counter()
        self.correction=Correction(1.,'cuDNN')
        self.calls=Counter()
        self.tile_calls=0
        self.phase_calls=0
        self.pack_wall_s=0.
        self.phase_memory=[]
        self.packed_bytes_max=0
        self.packed_layers=0
        self.active=False
        self.seen=set()
        self.physical_gemms=0
        self.fused_qkv={}
    def _replacement(self,name,mod,mode,packed,backend):
        def forward(x):
            if name in self.seen:raise RuntimeError('Unexpected repeated quantized linear: '+name)
            if x.dtype!=torch.bfloat16 or x.device!=packed[0].device or x.shape[-1]!=mod.in_features:raise ValueError('Unexpected activation dtype/device/shape: '+name)
            shape=x.shape
            m=x.numel()//shape[-1]
            # Actual upstream Attention.forward passes the same, unmodified x to Q/K/V.
            # Cache only that exact tensor object, same format, same block, same tile.
            # Hold a strong reference; no data-pointer aliasing or cross-tile reuse.
            group,role=name.rsplit('.',1)
            if group in self.fused_qkv and role in ('to_query','to_key','to_value'):
                if mode!='NVFP4':raise RuntimeError('Fused QKV requires NVFP4')
                y=self.fused_qkv[group].project(role,x)
                if role=='to_query':
                    self.physical_gemms+=1
                    self.activation_packs[mode]+=1
                else:self.activation_hits[mode]+=1
                self.seen.add(name)
                self.calls[mode]+=1
                return y
            eligible=self.share_qkv and group.endswith('.self_attention') and role in ('to_query','to_key','to_value')
            if eligible and self.cache_block!=group:
                self.activation_cache.clear()
                self.cache_block=group
            cached=self.activation_cache.get(mode) if eligible else None
            if cached is not None and cached[0] is x:
                a=cached[1]
                self.activation_hits[mode]+=1
            else:
                a=backend.pack(mode,precision.pad_rows(x.reshape(-1,shape[-1]).contiguous()))
                self.activation_packs[mode]+=1
                if eligible:self.activation_cache[mode]=(x,a)
            if not eligible or role=='to_value':
                self.activation_cache.clear()
                self.cache_block=None
            y=backend.multiply(mode,a,packed,mod.bias)
            self.physical_gemms+=1
            if not isinstance(y,torch.Tensor) or y.dtype!=torch.bfloat16 or y.shape!=(m+(-m)%16,mod.out_features):raise RuntimeError('Unexpected quantized output: '+name)
            self.seen.add(name)
            self.calls[mode]+=1
            return y[:m].reshape(*shape[:-1],mod.out_features)
        return forward
    @contextlib.contextmanager
    def phase(self,core,device):
        if self.active:raise RuntimeError('Nested quantized phase')
        device=torch.device(device)
        if device.type=='cuda' and device.index is None:device=torch.device('cuda',torch.cuda.current_device())
        if self.share_qkv and device.type=='cuda':verify_shared_attention(core)
        layers=validate_layout(core,self.policy)
        selected={n:m for n,m in layers.items() if self.assignments[n]!='BF16'}
        saved=[]
        packed={}
        backend=None
        self.phase_calls+=1
        def memory():
            if device.type!='cuda':return None
            return {'allocated_bytes':torch.cuda.memory_allocated(device),'reserved_bytes':torch.cuda.memory_reserved(device),'device_free_bytes':int(torch.cuda.mem_get_info(device)[0])}
        mem={'before_pack':memory()}
        self.phase_memory.append(mem)
        try:
            self.sync(device)
            tick=time.perf_counter()
            backend=self.backend_factory(set(self.assignments.values())-{'BF16'},device)
            for name,mod in selected.items():
                self.interrupt()
                w=mod.weight.detach()
                if w.dtype!=torch.bfloat16 or w.device!=torch.device(device) or mod.in_features%16 or mod.out_features%16:raise ValueError('Expected aligned resident BF16 weights: '+name)
                if mod.bias is not None and (mod.bias.dtype!=w.dtype or mod.bias.device!=w.device):raise ValueError('Unexpected bias: '+name)
                packed[name]=backend.pack(self.assignments[name],w.contiguous())
            self.sync(device)
            self.pack_wall_s+=time.perf_counter()-tick
            mem['after_pack']=memory()
            self.packed_layers=len(packed)
            self.packed_bytes_max=max(self.packed_bytes_max,sum(precision.packed_bytes(p) for p in packed.values()))
            for name,mod in selected.items():
                saved.append((mod,'forward' in mod.__dict__,mod.__dict__.get('forward')))
                mod.forward=self._replacement(name,mod,self.assignments[name],packed[name],backend)
            self.active=True
            yield
        finally:
            self.active=False
            self.activation_cache.clear()
            self.cache_block=None
            for mod,had,original in reversed(saved):
                if had:mod.forward=original
                else:del mod.forward
            saved.clear()
            packed.clear()
            backend=None
            mem['after_release']=memory()
    def __call__(self,core,z,ti):
        if not self.active:raise RuntimeError('Quantized correction outside prepared phase')
        self.seen=set()
        self.activation_cache.clear()
        self.cache_block=None
        try:y=self.correction(core,z,ti)
        finally:
            self.activation_cache.clear()
            self.cache_block=None
            incomplete=any(f.pending is not None for f in self.fused_qkv.values())
            for f in self.fused_qkv.values():f.clear()
        if incomplete:raise RuntimeError('Incomplete fused QKV consumption')
        expected={n for n,p in self.assignments.items() if p!='BF16'}
        if self.seen!=expected:raise RuntimeError('Incomplete quantized layer execution')
        self.tile_calls+=1
        return y
    def telemetry(self):
        return {'physical_gemms':self.physical_gemms,'fused_qkv_groups':len(self.fused_qkv),'fused_qkv_physical_gemms':sum(f.physical for f in self.fused_qkv.values()),'mode':self.mode,'share_qkv':self.share_qkv,'activation_pack_calls':dict(self.activation_packs),'activation_cache_hits':dict(self.activation_hits),'calibration_run_id':self.policy['calibration_run_id'],'assigned_layers':dict(Counter(self.assignments.values())),'quantized_calls':dict(self.calls),'transformer_tiles':self.tile_calls,'phase_count':self.phase_calls,'packed_layers':self.packed_layers,'packed_weight_bytes_peak':self.packed_bytes_max,'phase_memory_snapshots':self.phase_memory,'weight_pack_wall_s':self.pack_wall_s,'implementation':{'FP8':'explicit comfy-kitchen CUDA quantizer + torch._scaled_mm','NVFP4':'explicit comfy-kitchen CUDA quantizer + GEMM'},'scope':'300 calibrated block linears only; embeddings/head/attention SDPA/VAE unchanged; no BF16 substitution on error','correction':self.correction.telemetry()}
