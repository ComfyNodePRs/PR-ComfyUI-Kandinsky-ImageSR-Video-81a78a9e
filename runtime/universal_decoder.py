"""Frozen corpus-derived decoder PCA bases and FP8 peaks; no source footage."""
import hashlib,json,math
from pathlib import Path
import torch
FP8='FP8 (Fast, default)'
FP16='FP16 (High precision)'
PRECISIONS=(FP8,FP16)
PROFILE_SHA256='dd0595be340c5f216ea0c8901e698a8b8233251606cfa5e0dc684dc62f52ebf9'
FILE=Path(__file__).parent/'runtime_data/universal_decoder_v1.bin'

def mode_key(precision):
    if precision not in PRECISIONS:raise ValueError('Unknown decoder precision')
    return 'fp8' if precision==FP8 else 'fp16'

def native_mode(precision):return 'native-graph-fp8-decode-spatial' if mode_key(precision)=='fp8' else 'native-graph-b1'

def matches(config,precision):return config.get('decoder_profile')==PROFILE_SHA256 and config.get('decoder_precision')==precision

def load(ident):
    if hashlib.sha256(FILE.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Bundled decoder calibration checksum mismatch')
    d=torch.load(FILE,map_location='cpu',weights_only=True)
    expected=json.loads((FILE.parent/'strong_vae_assignments.json').read_text())['decode']
    if d.get('schema')!=1 or d['assignments']!=expected:raise RuntimeError('Bundled decoder architecture mismatch')
    c=d['compatibility']
    if (ident['checkpoint']['size']!=c['checkpoint_bytes'] or ident['vae']['size']!=c['vae_bytes'] or ident['precision']!=c['precision'] or ident['vae_dtype']!=c['vae_dtype'] or ident['baked']!=c['baked']):raise RuntimeError('Bundled decoder requires the qualified Kandinsky and FLUX VAE checkpoints/dtypes')
    if set(d['bases'])!={a['name'] for a in expected} or any(t.ndim!=2 or t.shape[1]!=a['rank'] or not bool(torch.isfinite(t).all()) for a in expected for t in [d['bases'][a['name']]]):raise RuntimeError('Invalid frozen PCA bases')
    if len(d['activation_stats'])!=67 or any(not math.isfinite(x) or x<0 for x in d['activation_stats'].values()):raise RuntimeError('Invalid frozen FP8 peaks')
    return d

def build_decoder(s,samples,device,site,user,ident,precision,mark):
    from .deep_vae import materialize
    from .consolidation import module_scope
    from .rtx_vae import RTXPhase
    from .parallel_benchmark import phase_policy,OPTIMIZED
    d=load(ident)
    fp8=mode_key(precision)=='fp8'
    mods=materialize(s.eager.core,'decode',d['assignments'],d['bases'])
    adapter=RTXPhase(s.eager.core,'decode',device,site,Path(user)/'kandinsky_rtx_cache'/('universal-'+PROFILE_SHA256[:16]+'-'+mode_key(precision)),checkpoint=mark,precision=phase_policy(OPTIMIZED)['decode'],architecture='original',fp8=('spatial','packed-channel') if fp8 else False)
    adapter.isolated_validation=True
    adapter.experimental_build_timeout=300
    if fp8:adapter.frozen_activation_stats=d['activation_stats']
    try:
        with module_scope(s.eager.core,mods),s.normal.context():adapter.build(samples[0],samples)
        if adapter.cached_engine is None or not adapter.cached_engine.is_file():raise RuntimeError('Universal decoder engine not validated')
        return str(adapter.cached_engine),adapter.accel_rows
    finally:adapter.close_acceleration()
