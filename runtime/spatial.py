"""Experimental tile execution, using the installed ImageSR helpers and model.
No changes to upstream files or Comfy's memory manager. Reference output only in benchmark.
"""
import copy
import contextlib
import inspect
import time
from collections import defaultdict
import torch
import torch.nn.functional as F

# Spatial CPU/GPU variants keep identical tile geometry, conditioning, arithmetic order.
@torch.inference_mode()
def candidate(upstream, model, vae, image, factor, creativity, overlap, mode, sync, interrupt, log):
    import comfy.model_management as mm
    import comfy.utils
    mod = inspect.getmodule(type(upstream))
    K = getattr(mod, 'K', None)
    if K is None or not all(hasattr(K, n) for n in ('plan_tiles','window','resolve_t','t_index','VAE_SCALE')):
        raise RuntimeError('Installed ImageSR helper API not recognized')
    if int(getattr(vae,'latent_channels',16)) != 16: raise ValueError('FLUX.1 VAE required')
    device = torch.device(model.patcher.load_device)
    if device.type != 'cuda' and mode != 'CPU cached': raise RuntimeError('GPU spatial benchmark requires CUDA')
    work = device if mode != 'CPU cached' else torch.device('cpu')
    local_vae = vae
    if mode == 'GPU spatial + VAE output':
        if not hasattr(vae,'output_device'): raise RuntimeError('VAE has no output_device attribute')
        # Shallow wrapper copy only: existing VAE weights/patcher are shared. Do not mutate original.
        local_vae = copy.copy(vae)
        if local_vae is vae: raise RuntimeError('VAE copy returned original instance')
        local_vae.output_device = device
    if mode not in ('CPU cached','GPU spatial','GPU spatial + VAE output'): raise ValueError(mode)
    sync(device)
    start=time.perf_counter()
    stages=defaultdict(float)
    observed={}
    calls=0
    def measure(name, fn):
        tick=time.perf_counter()
        value=fn()
        stages[name]+=time.perf_counter()-tick
        return value
    patcher=model.patcher
    tile=int(model.tile)
    t=K.resolve_t(factor,creativity,model.baked)
    ti=torch.tensor([K.t_index(t,model.baked)],dtype=torch.long,device=device)
    h,w=map(int,image.shape[1:3])
    lq,(ph,pw),tops,lefts=K.plan_tiles(h,w,factor,tile,overlap)
    def make_plan():
        entries=[]
        weights=torch.zeros((ph*factor,pw*factor,1),device=work,dtype=torch.float32)
        for r,top in enumerate(tops):
            for c,left in enumerate(lefts):
                win=K.window(tile,tile,top=r==0,bottom=r==len(tops)-1,left=c==0,right=c==len(lefts)-1)[...,None].to(work)
                y,x=top*factor,left*factor
                entries.append((top,left,y,x,win))
                weights[y:y+tile,x:x+tile]+=win
        return entries,weights.clamp_min_(1e-6)
    entries,weights=measure('plan',make_plan)
    def load(): mm.load_models_gpu([patcher],memory_required=mod.STEP_MEMORY,force_full_load=True)
    measure('model_manager',load)
    outputs=[]
    bar=comfy.utils.ProgressBar(len(image)*len(entries))
    def record(name,tensor):
        observed.setdefault(name,str(tensor.device))
        return tensor
    for frame in image:
        interrupt()
        def prepare():
            x=frame[...,:3].detach().to(work,torch.float32).permute(2,0,1)[None]
            return F.pad(x,(0,pw-w,0,ph-h),mode='replicate') if (ph,pw)!=(h,w) else x
        x=measure('frame_prepare',prepare)
        acc=torch.zeros((ph*factor,pw*factor,3),device=work,dtype=torch.float32)
        for top,left,y0,x0,win in entries:
            interrupt()
            px=measure('bicubic',lambda:F.interpolate(x[:,:,top:top+lq,left:left+lq],size=(tile,tile),mode='bicubic',align_corners=False).clamp(0,1).permute(0,2,3,1).contiguous())
            z=measure('vae_encode',lambda:record('encode_return',local_vae.encode(px)).float()*K.VAE_SCALE)
            z=measure('latent_transfer',lambda:z.to(work,torch.float32))
            measure('model_manager',load)
            vel=measure('transformer_host',lambda:patcher.model(z.to(device,torch.float32),ti).float())
            vel=measure('velocity_transfer',lambda:vel.to(work,torch.float32))
            corrected=measure('latent_update',lambda:(z-float(t)*vel)/K.VAE_SCALE)
            out=measure('vae_decode',lambda:record('decode_return',local_vae.decode(corrected)))
            out=measure('pixel_transfer',lambda:out.to(work,torch.float32)[0].clamp(0,1))
            def blend(): acc[y0:y0+tile,x0:x0+tile].add_(out*win)
            measure('blend',blend)
            calls+=1
            bar.update(1)
        result=measure('finalize_frame',lambda:(acc/weights)[:h*factor,:w*factor].to(mm.intermediate_device(),mm.intermediate_dtype()))
        outputs.append(result)
    out=torch.stack(outputs)
    if image.shape[-1]==4:
        a=comfy.utils.common_upscale(image[...,3:4].movedim(-1,1).float(),out.shape[2],out.shape[1],'bilinear','disabled')
        out=torch.cat((out,a.movedim(1,-1).to(out)),dim=-1)
    sync(device)
    wall=time.perf_counter()-start
    return out,{'backend':mode,'wall_s':wall,'fps':len(image)/wall,'frames':len(image),'tiles_per_frame':len(entries),'stage_host_wall_s':dict(stages),'tiles':calls,'observed_vae_devices':observed,'work_device':str(work),'allocated_bytes':torch.cuda.memory_allocated(device) if device.type=='cuda' else None,'reserved_bytes':torch.cuda.memory_reserved(device) if device.type=='cuda' else None,'note':'Host stage enqueue/wait timing, not isolated GPU kernel times. Wall synchronized at endpoints. CPU cached keeps original CPU arithmetic; GPU variants may change rounding.'}

def grouped_tile_plan(K,h,w,factor,tile,overlap,rectangular):
    lq,(ph,pw),tops,lefts=K.plan_tiles(h,w,factor,tile,overlap)
    th=tw=tile
    lh=lw=lq
    if rectangular:
        # Choose the smallest aligned side >=75% native that does not increase tile count.
        # Preserve nominal overlap and output coverage, not identical model context.
        def axis(length, count):
            for side in range((tile*3//4+15)//16*16,tile+1,16):
                if side%factor: continue
                low=side//factor
                padded=max(length,low)
                pos=K.tile_positions(padded,low,max(1,int(low*(1-overlap))))
                if len(pos)<=count: return side,low,padded,pos
            raise RuntimeError('No rectangular tile plan')
        th,lh,ph,tops=axis(h,len(tops))
        tw,lw,pw,lefts=axis(w,len(lefts))
        if th==tw==tile: raise ValueError('No smaller aligned tile shape with same tile count')
    return th,tw,lh,lw,ph,pw,tops,lefts


def explicit_tile_plan(K,h,w,factor,tile_hw,overlap):
    th,tw=map(int,tile_hw)
    if min(th,tw)<16 or any(side%16 or side%factor for side in (th,tw)):
        raise ValueError('Explicit tiles must align to 16 and native factor')
    lh,lw=th//factor,tw//factor
    ph,pw=max(h,lh),max(w,lw)
    tops=K.tile_positions(ph,lh,max(1,int(lh*(1-overlap))))
    lefts=K.tile_positions(pw,lw,max(1,int(lw*(1-overlap))))
    return th,tw,lh,lw,ph,pw,tops,lefts


@torch.inference_mode()
def grouped(upstream, model, vae, image, factor, creativity, overlap, sync, interrupt, log, group_size=1, rectangular=False, capture=None, conditioning_factor=None, transformer_fn=None, vae_batch=1, vae_decode_batch=None, private_transformer=None, record_group_wall=False, tile_hw=None, placement=None, blend_window=None, progress=None):
    """Group encode -> transformer -> decode per frame, retaining reference CPU arithmetic.
    No bypass of model manager: transformer loaded once immediately before its phase,
    with no VAE calls interleaved. Individual VAE calls retain Comfy's normal policy.
    """
    import comfy.model_management as mm
    import comfy.utils
    mod=inspect.getmodule(type(upstream))
    K=getattr(mod,'K',None)
    if K is None or not all(hasattr(K,n) for n in ('plan_tiles','window','resolve_t','t_index','VAE_SCALE')): raise RuntimeError('Installed ImageSR helper API not recognized')
    if int(getattr(vae,'latent_channels',16))!=16: raise ValueError('FLUX.1 VAE required')
    patcher=model.patcher
    device=torch.device(patcher.load_device)
    tile=int(model.tile)
    t=K.resolve_t(factor if conditioning_factor is None else conditioning_factor,creativity,model.baked)
    ti=torch.tensor([K.t_index(t,model.baked)],dtype=torch.long,device=device)
    h,w=map(int,image.shape[1:3])
    th,tw,lh,lw,ph,pw,tops,lefts=(grouped_tile_plan(K,h,w,factor,tile,overlap,rectangular) if tile_hw is None else explicit_tile_plan(K,h,w,factor,tile_hw,overlap))
    if placement is not None:
        if factor != 1 or tile_hw is None: raise ValueError('Experimental placement requires explicit factor-1 tiles')
        tops,lefts=placement(ph,pw,lh,lw,tops,lefts)
        for axis,length,side in ((tops,ph,lh),(lefts,pw,lw)):
            if not axis or axis[0]!=0 or axis[-1]!=length-side or any(b<=a or b-a>side for a,b in zip(axis,axis[1:])):raise ValueError('Invalid experimental tile coverage')
    # Bound intermediate storage even for unusually large inputs. No decoded pixel tiles retained.
    n=len(tops)*len(lefts)
    if n>64: raise RuntimeError('Grouped diagnostic limited to 64 tiles per frame')
    sync(device)
    start=time.perf_counter()
    stages=defaultdict(float)
    outputs=[]
    loads=0
    def measure(name,fn):
        tick=time.perf_counter()
        value=fn()
        stages[name]+=time.perf_counter()-tick
        return value
    def barrier(name): measure(name,lambda:sync(device))
    bar=comfy.utils.ProgressBar(len(image)*n) if progress is None else None
    if not 1 <= group_size <= 4: raise ValueError('Group size must be 1..4')
    if vae_decode_batch is None:vae_decode_batch=vae_batch
    if vae_batch not in (1,2) or vae_decode_batch not in (1,2):raise ValueError('VAE batch must be 1 or 2')
    # Limit retained host latents, preserve original tile and frame ordering.
    group_wall=[]
    for offset in range(0,len(image),group_size):
        group_start=time.perf_counter() if record_group_wall else None
        entries=[]
        pending=[]
        def flush_encode():
            px=pending[0][-1] if len(pending)==1 else torch.cat([p[-1] for p in pending],0)
            zs=measure('vae_encode',lambda:(vae.encode(px).float()*K.VAE_SCALE).to('cpu',torch.float32))
            if len(zs)!=len(pending):raise RuntimeError('VAE encode count mismatch')
            for i,p in enumerate(pending):entries.append((*p[:-1],zs[i:i+1]))
            pending.clear()
        group=image[offset:offset+group_size]
        for j,frame in enumerate(group):
            interrupt()
            x=frame[...,:3].detach().to('cpu',torch.float32).permute(2,0,1)[None]
            if (ph,pw)!=(h,w): x=F.pad(x,(0,pw-w,0,ph-h),mode='replicate')
            for r,top in enumerate(tops):
                for c,left in enumerate(lefts):
                    interrupt()
                    px=measure('bicubic',lambda:F.interpolate(x[:,:,top:top+lh,left:left+lw],size=(th,tw),mode='bicubic',align_corners=False).clamp(0,1).permute(0,2,3,1).contiguous())
                    pending.append((j,r,c,top,left,px))
                    if len(pending)==vae_batch:flush_encode()
        if pending:flush_encode()
        barrier('encode_barrier')
        if hasattr(vae,'close_acceleration'):vae.close_acceleration()
        if private_transformer is None:
            measure('model_manager',lambda:mm.load_models_gpu([patcher],memory_required=mod.STEP_MEMORY,force_full_load=True))
            loads+=1
        else:
            free=int(torch.cuda.mem_get_info(device)[0])+max(0,torch.cuda.memory_reserved(device)-torch.cuda.memory_allocated(device))
            required=int(mod.STEP_MEMORY)
            if tile_hw is not None:required=max(required,round(required*(th*tw)/(tile*tile)))
            if free<required:raise RuntimeError(f'Private transformer scratch-memory gate rejected phase (free={free}, required={required})')
        core=patcher.model if private_transformer is None else private_transformer
        # Optional benchmark-only scope: prepare packed weights after Comfy loads the
        # transformer, and release them before VAE decode/model offload.
        scope=transformer_fn.phase(core,device) if hasattr(transformer_fn,'phase') else contextlib.nullcontext()
        with scope:
            for i,(j,r,c,top,left,z) in enumerate(entries):
                interrupt()
                if capture is not None and len(capture)<2:
                    capture.append((z.detach().cpu().clone(),ti.detach().cpu().clone()))
                vel=measure('transformer',lambda:(transformer_fn(core,z.to(device,torch.float32),ti) if transformer_fn is not None else core(z.to(device,torch.float32),ti)).float().to('cpu',torch.float32))
                entries[i]=(j,r,c,top,left,z-float(t)*vel)
            barrier('transformer_barrier')
        for j in range(len(group)):
            acc=torch.zeros(ph*factor,pw*factor,3)
            weights=torch.zeros(ph*factor,pw*factor,1)
            frame_entries=entries[j*n:(j+1)*n]
            for offset2 in range(0,n,vae_decode_batch):
                interrupt()
                batch=frame_entries[offset2:offset2+vae_decode_batch]
                z=batch[0][-1] if len(batch)==1 else torch.cat([p[-1] for p in batch],0)
                decoded=measure('vae_decode',lambda:vae.decode(z/K.VAE_SCALE).to('cpu',torch.float32).clamp(0,1))
                if len(decoded)!=len(batch):raise RuntimeError('VAE decode count mismatch')
                for out,(_,r,c,top,left,_) in zip(decoded,batch):
                    win=(K.window(th,tw,top=r==0,bottom=r==len(tops)-1,left=c==0,right=c==len(lefts)-1) if blend_window is None else blend_window(th,tw,tops,lefts,r,c))[...,None]
                    y0,x0=top*factor,left*factor
                    acc[y0:y0+th,x0:x0+tw]+=out*win
                    weights[y0:y0+th,x0:x0+tw]+=win
                    if bar is not None:bar.update(1)
            outputs.append((acc/weights.clamp_min(1e-6))[:h*factor,:w*factor])
            if progress is not None:progress(len(outputs),len(image))
        barrier('decode_barrier')
        if hasattr(vae,'close_acceleration'):vae.close_acceleration()
        if record_group_wall:group_wall.append({'frames':len(group),'wall_s':time.perf_counter()-group_start})
    out=torch.stack(outputs).to(mm.intermediate_device(),mm.intermediate_dtype())
    if image.shape[-1]==4:
        a=comfy.utils.common_upscale(image[...,3:4].movedim(-1,1).float(),out.shape[2],out.shape[1],'bilinear','disabled')
        out=torch.cat((out,a.movedim(1,-1).to(out)),dim=-1)
    sync(device)
    wall=time.perf_counter()-start
    return out,{'backend':('Rectangular tiles' if rectangular else f'Grouped CPU x{group_size}'),'tile_hw':[th,tw],'group_size':group_size,'wall_s':wall,'fps':len(image)/wall,'frames':len(image),'tiles_per_frame':n,'positions':[list(tops),list(lefts)],'stage_host_wall_s':dict(stages),'explicit_transformer_load_calls':loads,**({'group_wall':group_wall} if record_group_wall else {}),'note':'Reference CPU arithmetic; all VAE calls still use normal Comfy wrappers; phases synchronize at boundaries.'}

@torch.inference_mode()
def full_frame_latent(upstream, model, vae, image, factor, creativity, overlap, sync, interrupt, log):
    """Exploratory full-frame VAE, native square transformer tiles in latent space.
    Altered VAE context, interpolation at tile borders and latent blend are NOT equivalent.
    Only accepts aligned native tile grid, one frame, <=4 MP padded output.
    """
    import comfy.model_management as mm
    import comfy.utils
    mod=inspect.getmodule(type(upstream))
    K=mod.K
    if len(image)!=1 or image.shape[-1]!=3 or getattr(vae,'latent_channels',16)!=16:
        raise ValueError('Full-frame latent probe requires one RGB frame and FLUX VAE')
    h,w=map(int,image.shape[1:3])
    tile=int(model.tile)
    _,(ph,pw),tops,lefts=K.plan_tiles(h,w,factor,tile,overlap)
    H,W=ph*factor,pw*factor
    stride=8
    if H*W>4_000_000 or tile%16 or H%8 or W%8 or any((v*factor)%8 for v in list(tops)+list(lefts)):
        raise ValueError('Full-frame probe requires aligned latent grid and <=4 MP output')
    patcher=model.patcher
    device=torch.device(patcher.load_device)
    t=K.resolve_t(factor,creativity,model.baked)
    ti=torch.tensor([K.t_index(t,model.baked)],dtype=torch.long,device=device)
    n=len(tops)*len(lefts)
    L=tile//stride
    stages=defaultdict(float)
    sync(device)
    started=time.perf_counter()
    def measure(name,fn):
        interrupt()
        tick=time.perf_counter()
        val=fn()
        sync(device)
        stages[name]+=time.perf_counter()-tick
        return val
    def encode():
        x=image[...,:3].detach().to('cpu',torch.float32).movedim(-1,1)
        if (ph,pw)!=(h,w): x=F.pad(x,(0,pw-w,0,ph-h),mode='replicate')
        px=F.interpolate(x,size=(H,W),mode='bicubic',align_corners=False).clamp(0,1).movedim(1,-1).contiguous()
        return (vae.encode(px).float()*K.VAE_SCALE).to('cpu',torch.float32)
    z=measure('full_encode',encode)
    if tuple(z.shape)!=(1,16,H//stride,W//stride): raise RuntimeError(f'Unexpected VAE latent geometry {z.shape}')
    measure('model_manager',lambda:mm.load_models_gpu([patcher],memory_required=mod.STEP_MEMORY,force_full_load=True))
    acc=torch.zeros_like(z)
    weights=torch.zeros((1,1,H//stride,W//stride),dtype=torch.float32)
    bar=comfy.utils.ProgressBar(n)
    for r,top in enumerate(tops):
        for c,left in enumerate(lefts):
            y,x=top*factor//stride,left*factor//stride
            crop=z[:,:,y:y+L,x:x+L].contiguous()
            vel=measure('transformer',lambda:patcher.model(crop.to(device,torch.float32),ti).float().to('cpu',torch.float32))
            win=K.window(L,L,top=r==0,bottom=r==len(tops)-1,left=c==0,right=c==len(lefts)-1)[None,None]
            acc[:,:,y:y+L,x:x+L].add_((crop-float(t)*vel)*win)
            weights[:,:,y:y+L,x:x+L].add_(win)
            bar.update(1)
    decoded=measure('full_decode',lambda:vae.decode((acc/weights.clamp_min(1e-6))/K.VAE_SCALE).to('cpu',torch.float32).clamp(0,1))
    if tuple(decoded.shape)!=(1,H,W,3): raise RuntimeError(f'Unexpected VAE decoded geometry {decoded.shape}')
    out=decoded[:,:h*factor,:w*factor].to(mm.intermediate_device(),mm.intermediate_dtype())
    sync(device)
    wall=time.perf_counter()-started
    return out,{'backend':'Full-frame latent VAE','wall_s':wall,'fps':1/wall,'frames':1,'tiles_per_frame':n,'stage_host_wall_s':dict(stages),'vae_encode_calls':1,'vae_decode_calls':1,'note':'Diagnostic only; altered spatial context and blend domain; wrapper may internally tile VAE on memory pressure.'}
