"""Disposable native-allocator full-video renderer using verified cached VAE engines.
No Comfy model manager or interprocess tile traffic. Output transfer after timing.
"""
import time, sys, statistics
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import torch
from full_graph_probe import load_local


def execution_counts(frames,encoder_tiles,decoder_tiles,batch,graph):
    if frames<1 or batch not in (1,2) or encoder_tiles not in (8,12) or decoder_tiles not in (8,12):raise ValueError("Invalid native video plan")
    n=frames*12//batch
    return (frames*encoder_tiles,frames*decoder_tiles,0 if graph else n,0 if graph else n*300,0 if graph else n*200,n if graph else 0)


def latent_blend(acc,weights,z,win,y,x):
    h,w=z.shape[-2:]
    acc[:,:,y:y+h,x:x+w]+=z*win
    weights[:,:,y:y+h,x:x+w]+=win


class Engine:
    def __init__(self,trt,runtime,path,device,shape,outshape,external,current_stream=False):
        self.engine=runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self.device=device
        self.external=external
        self.current_stream=current_stream
        if self.engine is None:raise RuntimeError('Cannot deserialize cached VAE engine')
        self.ctx=self.engine.create_execution_context()
        self.shape=tuple(shape)
        self.outshape=tuple(outshape)
        if self.ctx is None:raise RuntimeError('Cannot create VAE context')
        if {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}!={'input','output'}:raise RuntimeError('Unexpected engine IO')
        for name,sh in [('input',self.shape),('output',self.outshape)]:
            if tuple(self.ctx.get_tensor_shape(name))!=sh or self.engine.get_tensor_dtype(name)!=trt.DataType.HALF or self.engine.get_tensor_location(name)!=trt.TensorLocation.DEVICE or self.engine.get_tensor_format(name)!=trt.TensorFormat.LINEAR:raise RuntimeError('Cached engine signature mismatch '+name)
            if (self.engine.get_tensor_mode(name)==trt.TensorIOMode.INPUT)!=(name=='input'):raise RuntimeError('Engine binding direction mismatch')
        self.stream=torch.cuda.Stream(device=device)
        self.out=torch.empty(self.outshape,device=device,dtype=torch.float16)
        self.calls=0
        if not self.ctx.set_tensor_address('output',self.out.data_ptr()):raise RuntimeError('Engine output bind failed')
        self.inp=None
        if current_stream:
            self.inp=torch.empty(self.shape,device=device,dtype=torch.float16)
            if not self.ctx.set_tensor_address('input',self.inp.data_ptr()):raise RuntimeError('Persistent VAE input binding failed')
    def __call__(self,x):
        if tuple(x.shape)!=self.shape:raise RuntimeError('VAE input shape mismatch')
        caller=torch.cuda.current_stream(self.device)
        if self.current_stream:
            self.inp.copy_(x.to(self.external))
            if not self.ctx.execute_async_v3(caller.cuda_stream):raise RuntimeError('Engine enqueue failed')
            self.calls+=1
            return self.out.to(self.external,copy=True)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            x.record_stream(self.stream)
            a=x.to(self.external).half().contiguous()
            if not self.ctx.set_tensor_address('input',a.data_ptr()):raise RuntimeError('Engine input bind failed')
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):raise RuntimeError('Engine enqueue failed')
            y=self.out.to(self.external,copy=True)
        caller.wait_stream(self.stream)
        y.record_stream(caller)
        self.calls+=1
        return y
    def close(self):
        self.stream.synchronize()
        self.ctx=None
        self.engine=None
        self.out=None
        self.inp=None


def session(device,site,source,checkpoint,config_file,cache,output_file,mode,persistent=False,progress=None,output_sink=None,startup=None):
    stage=startup or (lambda _:None)
    stage('Loading standalone Kandinsky modules')
    here=Path(__file__).resolve().parent
    load_local('kandinsky_graph_lab',here/'__init__.py',True)
    from kandinsky_graph_lab.packed_replica import PackedReplica
    from kandinsky_graph_lab.quantized import load_policy
    from kandinsky_graph_lab.transformer_accel import activation_scope,compiled_math_scope
    from kandinsky_graph_lab.execution import GraphReplay
    from kandinsky_graph_lab.compile_cache import scoped_cache
    from kandinsky_graph_lab.pipeline_engine import positions,sequence,prep_frame
    from kandinsky_graph_lab.consolidation import seam_window
    from kandinsky_graph_lab import video as v
    from rtx_runtime import load_runtime
    if torch.cuda.get_allocator_backend()!='native':raise RuntimeError('Native allocator required')
    # Parent owns interrupt and terminates the process. No Comfy imports in child.
    v.interrupt=lambda:None
    stage('Loading upstream model implementation')
    K=load_local('kandinsky_graph_upstream',source)
    owner=sys.modules[__name__]
    owner.K=K
    owner._resolve=lambda _:str(checkpoint)
    class Upstream:pass
    data=torch.load(config_file,map_location='cpu',weights_only=True)
    x=data['frames']
    batch=2 if 'b2' in mode else 1
    graph_mode='graph' in mode
    chain_mode=mode.endswith('-trt-fp4')
    options=data.get('frontier_options',{})
    batch=int(options.get('transformer_batch',batch))
    graph_mode=graph_mode and not options.get('eager',False)
    vae_pair=bool(options.get('vae_pair'))
    enc_pair=vae_pair or bool(options.get('enc_pair'))
    dec_pair=vae_pair or bool(options.get('dec_pair'))
    pipeline=bool(options.get('pipeline'))
    qkv=bool(options.get('qkv'))
    hybrid_group=options.get("hybrid_group")
    fuse=tuple(options.get("fuse",()))
    ff_mode=options.get("ff_mode","none")
    smooth_mode=options.get("smooth_mode")
    whole_tile=bool(options.get('whole_tile'))
    direct_vae=whole_tile or pipeline or bool(options.get('direct_vae'))
    neural_height=int(options.get('neural_height',0))
    reduced=bool(neural_height)
    screen_frames=int(options.get('screen_frames',32))
    if screen_frames not in (6,32) or (whole_tile and (not graph_mode or batch!=1)):raise ValueError('Invalid frontier options')
    if batch not in (1,2) or ((enc_pair or dec_pair) and batch!=2) or (dec_pair and options.get('tuned_decoder')) or (pipeline and (batch!=1 or whole_tile or not graph_mode or enc_pair or dec_pair)):raise ValueError('Unsupported v054 execution combination')
    if neural_height not in (0,1440,1620):raise ValueError('Invalid neural canvas')
    production=data.get('production_geometry') if persistent else None
    if persistent and production is None:raise ValueError('Production geometry required')
    canvas=tuple(production['canvas_hw']) if production else ((neural_height,neural_height*16//9) if reduced else (2160,3840))
    source_hw=tuple(production['source_hw']) if production else (720,1280)
    output_hw=tuple(production['output_hw']) if production else (2160,3840)
    neural_hw=tuple(production['neural_hw']) if production else canvas
    def prepare(x,pin=False):
        if not production:return prep_frame(x,pin)
        from kandinsky_graph_lab.production_geometry import pad_canvas
        with torch.inference_mode():
            start=time.perf_counter()
            if production['size_mode']=='Exact - efficient pre-resize':
                f=production['conditioning']
                x=v.resize(x,neural_hw[0]//f,neural_hw[1]//f)
            px=pad_canvas(v.resize(x,*neural_hw),canvas).contiguous()
            if px.device.type!='cpu':raise ValueError('CPU source required')
            return (px.pin_memory() if pin else px),time.perf_counter()-start
    from fp8_vae import engine_plan
    from contextlib import nullcontext
    attention_mode='full'
    fp8_plan=engine_plan(mode)
    sage=None
    if options.get('sage'):
        if chain_mode:raise ValueError('SageAttention requires native replica')
        from sage_setup import activate
        stage('Loading SageAttention')
        activate(options.get('sage_site',''))
        from kandinsky_graph_lab.sage_backend import SageBackend
        sage=SageBackend(options['sage'])
    from kandinsky_graph_lab.sage_frontier import QKVCollector
    qkv_observer=QKVCollector(options.get('sage_sample_path')) if options.get('sage_sample_path') else None
    if options.get('encoder_equalized'):fp8_plan['encode']='fp8_encode_spatial-equalized'
    if options.get('tuned_decoder'):fp8_plan['decode']='fp8_decode_spatial-tuned'
    if enc_pair:fp8_plan['encode']='encode-b2'
    if dec_pair:fp8_plan['decode']='fp8_decode_spatial-b2'
    fp8_enc='encode' in fp8_plan
    fp8_dec='decode' in fp8_plan
    sdpa_name='FLASH_ATTENTION' if mode.endswith('attention-flash') else 'CUDNN_ATTENTION' if mode.endswith('attention-cudnn') else None
    sdpa_context=nullcontext() if sdpa_name is None else torch.nn.attention.sdpa_kernel(getattr(torch.nn.attention.SDPBackend,sdpa_name))
    atlas_enc=mode in ('native-atlas-encode','native-atlas-both')
    atlas_dec=mode in ('native-atlas-decode','native-atlas-both')
    model=SimpleNamespace(precision='bfloat16',name=str(checkpoint),baked=tuple(data['baked']),patcher=SimpleNamespace(model=None))
    from kandinsky_graph_lab.production_geometry import valid_chunk
    if (not valid_chunk(x,source_hw) if persistent else tuple(x.shape)!=((6 if data.get('production_setup_screen') else 32),720,1280,3)) or not data.get('wrapper_verified'):raise RuntimeError('Invalid full-video worker input or unverified wrapper')
    all_frames=x
    x=x if persistent else x[:screen_frames]
    dtype={'torch.float32':torch.float32,'torch.bfloat16':torch.bfloat16,'torch.float16':torch.float16}
    external=dtype[data['vae_dtype']]
    outdtype=dtype[data['out_dtype']]
    intermediate=dtype[data['intermediate_dtype']]
    from kandinsky_graph_lab.frontier055 import engine_routes,grid
    tile,grid_counts,extra_routes=engine_routes(options,data['tile'],data)
    fp8_plan.update(extra_routes)
    big=tuple(data['big_tile'])
    scale=K.VAE_SCALE
    t=float(K.resolve_t(production['conditioning'] if production else 4,data['creativity'],model.baked))
    ti=torch.full((batch,),K.t_index(t,model.baked),device=device,dtype=torch.long)
    row={'mode':mode,'allocator':'native','cache':{},'batch':batch,'atlas_encode':atlas_enc,'atlas_decode':atlas_dec,'tile_hw':list(tile),'frontier_options':options,'neural_canvas':list(canvas),'direct_vae_persistent_binding':direct_vae}
    sync=lambda _:torch.cuda.synchronize(device)
    replica=graph=enc=dec=chain=None
    stage('Loading TensorRT runtime')
    trt=load_runtime(site)
    logger=trt.Logger(trt.Logger.WARNING)
    runtime=trt.Runtime(logger)
    def layout(hw,count):
        h,w=hw
        if production and (canvas!=(2160,3840) or production['overlap']!=.0625):
            from kandinsky_graph_lab.production_geometry import layout as production_layout
            tiles,ys,xs=production_layout(canvas,hw,production['overlap'])
            wins=[seam_window(h,w,ys,xs,r,c).to(device)[...,None] for r,c,y,z in tiles]
            return tiles,wins,[]
        if reduced:
            from frontier051 import reduced_positions
            tiles,ys,xs=reduced_positions(canvas,hw)
            wins=[seam_window(h,w,ys,xs,r,c).to(device)[...,None] for r,c,y,z in tiles]
            return tiles,wins,[]
        tiles,ys,xs=grid(hw,grid_counts) if grid_counts is not None else positions(K,hw,expected=count)
        if any(a%8 for a in [h,w,*ys,*xs]):raise RuntimeError('Nonaligned latent geometry')
        wins=[K.window(h,w,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1).to(device)[...,None] for r,c,y,z in tiles]
        lw=[seam_window(h//8,w//8,[a//8 for a in ys],[a//8 for a in xs],r,c).to(device)[None,None] for r,c,y,z in tiles]
        return tiles,wins,lw
    tiles,wins,lwins=layout(tile,12)
    et,ew,el=layout(big,8) if atlas_enc else (tiles,wins,lwins)
    dt,dw,dl=layout(big,8) if atlas_dec else (tiles,wins,lwins)
    nt=len(tiles)
    if production:row['production_geometry']=production
    row['tile_grid']={'rows':max(t[0] for t in tiles)+1,'columns':max(t[1] for t in tiles)+1,'origins':[[t[2],t[3]] for t in tiles],'processed_pixels':nt*tile[0]*tile[1]}
    if (enc_pair or dec_pair or pipeline or qkv) and (atlas_enc or atlas_dec or reduced or hybrid_group or smooth_mode):raise ValueError('v054 optimized routes require original geometry')
    from kandinsky_graph_lab.frontier052 import smooth_tile_plan,ff_blocks,HybridGroup,kernel_profile
    smooth_ids,smooth_scores=smooth_tile_plan(all_frames,tiles,tile,smooth_mode) if smooth_mode else ([],[])
    if smooth_mode and not smooth_ids:raise RuntimeError('No clip-wide smooth tiles qualify; no neural work can be eliminated')
    if smooth_ids and (batch!=1 or whole_tile or atlas_enc or atlas_dec or reduced):raise ValueError('Unsupported smooth-tile combination')
    active=nt-len(smooth_ids)
    row['smooth_tiles']=smooth_ids
    row['smooth_scores']=smooth_scores
    row['active_neural_tiles']=active
    if persistent:
        del all_frames
        data.pop('frames',None)
    selected_ff=ff_blocks(ff_mode)
    row['sampled_ffn_blocks']=sorted(selected_ff)
    row['ffn_token_fraction']=1.-len(selected_ff)/100.
    hybrid_n=(hybrid_group[1]-hybrid_group[0]) if hybrid_group else 0
    gemms=(50-hybrid_n)*(4 if qkv else 6)
    packs=(50-hybrid_n)*4
    hybrid=None
    gemm_collector=None
    gemm_router=None
    if hybrid_group and (chain_mode or selected_ff or fuse):raise ValueError('Hybrid independently screened before stacking')
    if reduced and (atlas_enc or atlas_dec or nt>=12):raise RuntimeError("Reduced path must reduce matched neural invocations")
    eh,ewidth=big if atlas_enc else tile
    dh,dwidth=big if atlas_dec else tile
    th,tw=tile
    def encode(px):return enc((px.movedim(-1,1)*2.-1.)).to(outdtype).float()*scale
    def decode(z,checks):
        y=dec(z/scale)
        checks.append(torch.isfinite(y).all())
        y=y.to(outdtype,copy=True).add_(1.).div_(2.).clamp_(0.,1.)
        return y.movedim(1,-1).float().clamp_(0.,1.)
    def forward(z):return chain(z) if chain_mode else replica(replica.core,z,ti)
    def encode_atlas(gpu):
        a=torch.zeros((1,16,270,480),device=device)
        w=torch.zeros((1,1,270,480),device=device)
        for i,(_,_,y,z) in enumerate(et):latent_blend(a,w,encode(gpu[:,y:y+eh,z:z+ewidth].contiguous().clamp(0,1)),el[i],y//8,z//8)
        return a/w.clamp_min(1e-6)
    def get_z(gpu,atlas,idx):
        _,_,y,z=tiles[idx]
        return atlas[:,:,y//8:(y+th)//8,z//8:(z+tw)//8].contiguous() if atlas is not None else encode(gpu[:,y:y+th,z:z+tw].contiguous().clamp(0,1))
    def get_pair(gpu,atlas,idx):
        if not enc_pair:return torch.cat([get_z(gpu,atlas,j) for j in range(idx,idx+batch)],dim=0)
        patches=[]
        for j in range(idx,idx+batch):
            _,_,y,z=tiles[j]
            patches.append(gpu[:,y:y+th,z:z+tw].contiguous().clamp(0,1))
        return encode(torch.cat(patches,dim=0))
    encode_stream=torch.cuda.Stream(device=device) if pipeline else None
    decode_stream=torch.cuda.Stream(device=device) if pipeline else None
    def snap():
        if chain_mode:return (enc.calls,dec.calls,chain.calls,sum(e.calls for e in chain.engines),0,graph.replays if graph else 0)
        c=replica.controller
        return (enc.calls,dec.calls,c.tile_calls,c.physical_gemms,c.activation_packs['NVFP4'],graph.replays if graph else 0)
    detail_area=bool(production and production.get('detail_strategy') in ('2x-area','native-scale-area'))
    if detail_area:
        from kandinsky_graph_lab.production_geometry import area_detail
    host_buffer=torch.empty((1,*(output_hw if detail_area else canvas if production else (2160,3840)),3),dtype=torch.float32 if detail_area else intermediate,device='cpu',pin_memory=True)
    def render(px):
        checks=[]
        events=[]
        tick=time.perf_counter()
        base=torch.cuda.Event(enable_timing=True)
        base.record()
        def stage(name,fn):
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            q=fn()
            b.record()
            events.append((name,a,b))
            return q
        gpu=stage('upload',lambda:px.to(device=device,dtype=torch.float32,non_blocking=px.is_pinned()))
        original_gpu=gpu
        if reduced:gpu=stage('resize_neural',lambda:v.resize(gpu,*canvas))
        acc=torch.zeros((*canvas,3),device=device)
        weight=torch.zeros((*canvas,1),device=device)
        atlas=stage('encode',lambda:encode_atlas(gpu)) if atlas_enc else None
        if atlas_dec:
            za=torch.zeros((1,16,270,480),device=device)
            zw=torch.zeros((1,1,270,480),device=device)
        def blend(z,idx):
            _,_,y,u=tiles[idx]
            if atlas_dec:latent_blend(za,zw,z,lwins[idx],y//8,u//8)
            else:
                a=decode(z,checks)[0]
                acc[y:y+th,u:u+tw]+=a*wins[idx]
                weight[y:y+th,u:u+tw]+=wins[idx]
        def whole(px):
            z=encode(px)
            q=z-t*forward(z).float()
            raw=dec(q/scale)
            return torch.where(torch.isfinite(q).all(),raw,torch.full_like(raw,float('nan')))
        # At the first warmup use the serial path so CUDA Graph capture cannot
        # race an outstanding VAE launch. Then submit independent tiles on
        # separate streams with only the actual data dependency events.
        concurrent=bool(pipeline and graph is not None and graph.graph is not None)
        if concurrent:
            caller=torch.cuda.current_stream(device)
            encode_stream.wait_stream(caller)
            decode_stream.wait_stream(caller)
            gpu.record_stream(encode_stream)
            acc.record_stream(decode_stream)
            weight.record_stream(decode_stream)
            def enqueue_encode(i):
                with torch.cuda.stream(encode_stream):
                    z=stage('encode',lambda:get_z(gpu,None,i))
                    done=torch.cuda.Event()
                    done.record()
                return z,done
            z,ready=enqueue_encode(0)
            for i in range(nt):
                if i+1<nt:next_z,next_ready=enqueue_encode(i+1)
                caller.wait_event(ready)
                z.record_stream(caller)
                def correct_pipe():
                    vel=graph(forward,z).float()
                    q=z-t*vel
                    checks.append(torch.isfinite(q).all())
                    return q
                q=stage('transformer',correct_pipe)
                q_ready=torch.cuda.Event()
                q_ready.record()
                with torch.cuda.stream(decode_stream):
                    decode_stream.wait_event(q_ready)
                    q.record_stream(decode_stream)
                    stage('decode_blend',lambda:blend(q,i))
                if i+1<nt:z,ready=next_z,next_ready
            caller.wait_stream(decode_stream)
            caller.wait_stream(encode_stream)
        for i in (() if concurrent else range(0,nt,batch)):
            if i in smooth_ids:
                _,_,iy,ix=tiles[i]
                patch=gpu[0,iy:iy+th,ix:ix+tw].clamp(0,1)
                acc[iy:iy+th,ix:ix+tw]+=patch*wins[i]
                weight[iy:iy+th,ix:ix+tw]+=wins[i]
                continue
            if whole_tile:
                _,_,iy,ix=tiles[i]
                patch=gpu[:,iy:iy+th,ix:ix+tw].contiguous().clamp(0,1)
                raw=stage('whole_tile',lambda:graph(whole,patch))
                checks.append(torch.isfinite(raw).all())
                a=raw.to(outdtype,copy=True).add_(1.).div_(2.).clamp_(0.,1.).movedim(1,-1).float()[0]
                acc[iy:iy+th,ix:ix+tw]+=a*wins[i]
                weight[iy:iy+th,ix:ix+tw]+=wins[i]
                continue
            z=stage('encode',lambda:get_pair(gpu,atlas,i))
            def correct():
                vel=(graph(forward,z) if graph else forward(z)).float()
                if vel.shape!=z.shape:raise RuntimeError('Transformer changed batch shape')
                q=z-t*vel
                checks.append(torch.isfinite(q).all())
                return q
            q=stage('transformer',correct)
            def consume():
                if dec_pair:
                    a=decode(q,checks)
                    # One finite-value test covers the pair. Preserve historical
                    # accounting per logical decoded tile, not per enqueue.
                    checks.append(checks[-1])
                    for j in range(batch):
                        _,_,yy,xx=tiles[i+j]
                        acc[yy:yy+th,xx:xx+tw]+=a[j]*wins[i+j]
                        weight[yy:yy+th,xx:xx+tw]+=wins[i+j]
                else:
                    for j in range(batch):blend(q[j:j+1],i+j)
            stage('decode_blend',consume)
        if atlas_dec:
            def decode_atlas():
                z=za/zw.clamp_min(1e-6)
                for i,(_,_,y,u) in enumerate(dt):
                    a=decode(z[:,:,y//8:(y+dh)//8,u//8:(u+dwidth)//8].contiguous(),checks)[0]
                    acc[y:y+dh,u:u+dwidth]+=a*dw[i]
                    weight[y:y+dh,u:u+dwidth]+=dw[i]
            stage('decode_blend',decode_atlas)
        y=stage('normalize',lambda:(acc/weight.clamp_min(1e-6))[None])
        if reduced:
            from frontier051 import detail_reconstruct
            y=stage('detail_reconstruct',lambda:detail_reconstruct(y,original_gpu))
        if detail_area:y=stage('detail_area',lambda:area_detail(y,neural_hw,output_hw,intermediate))
        else:y=y.to(intermediate)
        stage('download',lambda:host_buffer.copy_(y,non_blocking=True))
        sync(device)
        host=torch.empty(host_buffer.shape,dtype=torch.float32,device='cpu')
        host.copy_(host_buffer)
        if len(checks)!=(nt if whole_tile else active//batch+len(dt)-len(smooth_ids)) or not bool(torch.stack(checks).all()):raise RuntimeError('Nonfinite raw neural output')
        sums=defaultdict(float)
        for k,a,b in events:sums[k]+=a.elapsed_time(b)
        detail=dict(wall_s=time.perf_counter()-tick,stage_event_ms=dict(sums),tile_count=nt,encoder_tiles=len(et)-len(smooth_ids),decoder_tiles=len(dt)-len(smooth_ids))
        if concurrent:
            spans=[(base.elapsed_time(a),base.elapsed_time(b)) for name,a,b in events if name in ('encode','transformer','decode_blend')]
            from kandinsky_graph_lab.frontier054 import interval_overlap
            detail['actual_stage_overlap_ms']=interval_overlap(spans)
        if production:
            if not detail_area:host=v.resize(host[:,:neural_hw[0],:neural_hw[1]],*output_hw).contiguous()
            detail['wall_s']=time.perf_counter()-tick
        return host,detail
    try:
        stage('Opening compiled kernel cache')
        with torch.inference_mode(),scoped_cache(cache,row['cache']),sdpa_context:
            stage('Loading cached VAE engines')
            enc=Engine(trt,runtime,data[fp8_plan.get('encode','big_encode' if atlas_enc else 'encode')],device,(2 if enc_pair else 1,3,eh,ewidth),(2 if enc_pair else 1,16,eh//8,ewidth//8),external,current_stream=direct_vae)
            dec=Engine(trt,runtime,data[fp8_plan.get('decode','big_decode' if atlas_dec else 'decode')],device,(2 if dec_pair else 1,16,dh//8,dwidth//8),(2 if dec_pair else 1,3,dh,dwidth),external,current_stream=direct_vae)
            if chain_mode:
                from native_chain import Chain
                chain=Chain(K,trt,runtime,checkpoint,data['fp4_chain'],device,ti,(1,16,th//8,tw//8))
                row['fp4_chain_groups']=data['fp4_chain']['group_ranges']
                row['fp4_chain_identity']=data['fp4_chain']['identity']
                activation_ctx=math_ctx=nullcontext()
            else:
                stage('Loading and packing model weights')
                replica=PackedReplica(model,Upstream(),load_policy(),device,sync,lambda:None,lambda s:print(s,flush=True),fuse_qkv=qkv)
                from kandinsky_graph_lab.inference_frontier import arithmetic_budget
                from kandinsky_graph_lab.gemm_frontier import GemmCollector,Routes
                gemm_collector=GemmCollector(replica,options.get('gemm_sample_path'))
                if options.get('gemm_routes'):
                    gemm_router=Routes(replica.backend.nv,options['gemm_routes'])
                    gemm_router.attach()
                row['arithmetic_budget']=arithmetic_budget(replica.core,(th//16,tw//16),tiles=nt,mode=attention_mode)
                row['arithmetic_budget']['packed_weight_bytes']=replica.info['packed_linear_bytes']
                row['arithmetic_budget']['one_weight_read_per_tile_bytes_frame']=nt*replica.info['packed_linear_bytes']
                row['arithmetic_budget']['weight_read_GB_s_at_3fps_if_no_cross_tile_reuse']=3*nt*replica.info['packed_linear_bytes']/1e9
                activation_ctx=activation_scope(replica,'static',fuse=fuse,expected=packs)
                math_ctx=compiled_math_scope(replica,ti,True,attention_mode,(th//16,tw//16),ff_mode=ff_mode,sage=sage,qkv_observer=qkv_observer)
                if hybrid_group:hybrid=HybridGroup(replica,trt,runtime,data['fp4_chain'],hybrid_group,device,ti,(batch,(th//16)*(tw//16),replica.core.dim))
            row['attention_mode']=attention_mode
            row['vae_engine_routes']=fp8_plan
            row['fp8_convolution_request']={k:v for k,v in fp8_plan.items() if v.startswith('fp8_')}
            row['sdpa_backend_request']=sdpa_name or 'automatic'
            with activation_ctx as plan,math_ctx,hybrid if hybrid is not None else nullcontext():
                stage('Warming transformer kernels')
                for j in range(4):
                    j=j%len(x) if persistent else j
                    px,_=prepare(x[j:j+1])
                    gpu=px.to(device)
                    if reduced:gpu=v.resize(gpu,*canvas)
                    atlas=encode_atlas(gpu) if atlas_enc else None
                    z=get_pair(gpu,atlas,(j*2 if enc_pair else j*3)%nt)
                    y=forward(z)
                    if not bool(torch.isfinite(y).all()):raise RuntimeError('Invalid calibration')
                if gemm_collector is not None:
                    row['gemm_collection']=gemm_collector.telemetry()
                    gemm_collector.close()
                if plan is not None:plan.freeze()
                if fuse:
                    # Validate actual fused pack shapes/bytes before entering graph capture.
                    y=forward(z)
                    if not bool(torch.isfinite(y).all()):raise RuntimeError('Fused preflight produced nonfinite output')
                    if set(plan.fused.choices)!=plan.fused.verified_more or not plan.fused.choices:raise RuntimeError('Fused preflight did not validate multiple real activations before capture')
                    row['fused_pack_preflight']=plan.fused.telemetry()
                sync(device)
                if graph_mode:
                    if options.get('segmented_sage'):
                        from kandinsky_graph_lab.segmented_sage import SegmentedGraphReplay
                        graph=SegmentedGraphReplay(device,sage)
                    else:graph=GraphReplay(device)
                stage('Capturing CUDA graphs and warming first frame')
                capture_before=snap()
                hybrid_capture_before=hybrid.engine.calls if hybrid else 0
                px,_=prepare(x[:1],True)
                warm,_=render(px)
                del warm,px,z,y,gpu,atlas
                if graph:
                    capture_after=snap()
                    calls=capture_after[2]-capture_before[2]
                    expected_groups=len(chain.engines) if chain_mode else gemms
                    expected_packs=0 if chain_mode else packs
                    if whole_tile and (capture_after[0]-capture_before[0]!=calls or capture_after[1]-capture_before[1]!=calls):raise RuntimeError('Whole-tile capture did not enqueue both VAEs for every transformer call')
                    if calls<1 or capture_after[3]-capture_before[3]!=calls*expected_groups or capture_after[4]-capture_before[4]!=calls*expected_packs or graph.replays!=active//batch:raise RuntimeError('Capture did not execute all native block projections')
                    if hybrid and hybrid.engine.calls-hybrid_capture_before!=calls:raise RuntimeError('Hybrid group missing from capture')
                    row['capture_host_calls']=calls
                    row['capture_validation']=graph.telemetry()
                stage('Rendering frames')
                from torch._dynamo.utils import counters
                while True:
                    cg=counters['stats']['unique_graphs']
                    before=snap()
                    torch.cuda.reset_peak_memory_stats(device)
                    hybrid_before=hybrid.engine.calls if hybrid else 0
                    ys,r=sequence(x,render,prefetch=True,pin=True,prepare=prepare,output_hw=output_hw if production else None,progress=progress,output_sink=output_sink)
                    after=snap()
                    delta=tuple(b-a for a,b in zip(before,after))
                    n=len(x)*active//batch
                    from kandinsky_graph_lab.frontier054 import expected_counts
                    want=expected_counts(len(x),active,len(et)-len(smooth_ids),len(dt)-len(smooth_ids),batch,graph,gemms,packs,enc_pair,dec_pair)
                    if whole_tile:want=(0,0,0,0,0,n)
                    if chain_mode and graph is None:want=(len(x)*nt,len(x)*nt,n,n*len(chain.engines),0,0)
                    if hybrid and hybrid.engine.calls-hybrid_before!=(0 if graph else n):raise RuntimeError('Unexpected hybrid host enqueues')
                    if delta!=want or counters['stats']['unique_graphs']!=cg:raise RuntimeError('Incomplete fresh execution or unexpected compilation: '+str((delta,want)))
                    r.update(actual_calls=dict(zip(('encode','decode','transformer','native_engine_enqueues' if chain_mode else 'native_gemms','activation_packs','graph_replays'),delta)),expected_calls=list(want),logical_projection_calls=len(x)*active*300,physical_native_gemms=None if chain_mode else n*gemms,compiled_graph_count_stable=True,child_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),child_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),transformer_backend=('TensorRT explicit FP4 grouped chain '+('graph' if graph else 'eager')) if chain_mode else 'private native NVFP4 compiled math'+(' graph replay' if graph else ' eager dispatch'),encoder_tiles=len(et)-len(smooth_ids),decoder_tiles=len(dt)-len(smooth_ids),**row)
                    r['vae_batch']={'encode':2 if enc_pair else 1,'decode':2 if dec_pair else 1}
                    r['qkv_fused']=qkv
                    r['pipeline_concurrent']=pipeline
                    r['logical_neural_tiles']=len(x)*active
                    r['bypassed_tiles']=len(x)*len(smooth_ids)
                    if selected_ff:
                        r['ffn_tokens_evaluated_fraction']=1.-len(selected_ff)/100.
                        r['ffn_token_rows_eliminated_per_frame']=active*(th//16)*(tw//16)*len(selected_ff)//2
                        r['arithmetic_budget']['note']+=' Original dense reference FLOPs; FFN sampling and smooth-tile bypass are reported separately.'
                    if fuse:r['fused_pack']=plan.fused.telemetry()
                    if sage:r['sage_attention']=sage.telemetry()
                    if gemm_router:r['gemm_routes']=gemm_router.telemetry()
                    if qkv_observer:r['qkv_collection']={'calls':qkv_observer.calls,'saved':not qkv_observer.active and qkv_observer.error is None and qkv_observer.calls==50,'error':qkv_observer.error}
                    if hybrid:
                        r['hybrid_group']=list(hybrid_group)
                        r['logical_engine_executions']=n
                        r['transformer_backend']='Hybrid native NVFP4 + TensorRT FP4 group' 
                    if options.get('kernel_profile') and not (enc_pair or dec_pair):
                        # Outside warm timings, in an expendable child.
                        px,_=prep_frame(x[:1])
                        gpu=px.to(device)
                        zz=get_z(gpu,None,0)
                        r['kernel_profile']=kernel_profile(lambda:graph(forward,zz) if graph else forward(zz),device)
                        # Profile real accepted VAE tile stages independently, outside timed sequence.
                        _,_,iy,ix=tiles[0]
                        patch=gpu[:,iy:iy+th,ix:ix+tw].contiguous().clamp(0,1)
                        r['vae_kernel_profile']={'encode':kernel_profile(lambda:encode(patch),device),'decode':kernel_profile(lambda:dec(zz/scale),device)}
                        r['extra_profile_replays']=graph.replays-n-nt//batch if graph else 0
                    if chain_mode:r['logical_engine_executions']=n*len(chain.engines)
                    if whole_tile:r['logical_vae_calls']={'encode':len(x)*nt,'decode':len(x)*nt}
                    if graph is not None:
                        if not persistent:graph.close()
                        r['graph']=graph.telemetry()
                        if not persistent:graph=None
                    # Never include disk serialization or subprocess startup in warm FPS.
                    if output_sink is None:torch.save(ys,output_file)
                    del ys
                    request=yield dict(status='ok',result=r)
                    if not persistent or request is None:break
                    x,output_file=request
                    if not valid_chunk(x,source_hw):raise ValueError('Invalid production chunk')
        return dict(status='ok',result=r)
    finally:
        if pipeline:torch.cuda.synchronize(device)
        if graph is not None:graph.close()
        if chain is not None:chain.close()
        if hybrid is not None:hybrid.close()
        if gemm_collector is not None:gemm_collector.close()
        if gemm_router is not None:gemm_router.close()
        if replica is not None:replica.close()
        if enc is not None:enc.close()
        if dec is not None:dec.close()


def run(device,site,source,checkpoint,config_file,cache,output_file,mode):
    worker=session(device,site,source,checkpoint,config_file,cache,output_file,mode)
    try:return next(worker)
    finally:worker.close()
