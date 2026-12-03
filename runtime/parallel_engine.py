"""Bounded actual tile batching, stage-major submission and full-tile graph replay.
All execution is private; one Python submission thread, no hidden fallback.
"""
import time
from collections import defaultdict
import torch
from . import video as v
from .execution import GraphReplay, Unavailable
from .pipeline_engine import ResidentPipeline, positions, overlap_summary, GIB

# (encoder batch, transformer batch, decoder batch, wave size, streams, graph)
PLANS={
    'transformer-b2':(1,2,1,2,False,False),
    'transformer-b4':(1,4,1,4,False,False),
    'vae-b2':(2,1,2,2,False,False),
    'all-b2':(2,2,2,2,False,False),
    'all-b4':(4,4,4,4,False,False),
    'stage-major-4':(1,1,1,4,True,False),
    'stage-major-b2':(2,2,2,4,True,False),
    'tile-cuda-graph':(1,1,1,1,False,True),
    'tensorrt-rtx-resident':(1,1,1,1,False,False),
}

def expected_counts(plan,frames,tiles=12):
    e,t,d,w,streams,graph=plan
    if tiles%w or any(w%b for b in (e,t,d)):raise ValueError('Unaligned tile wave')
    n=frames*tiles
    return {'encode':n//e,'decode':n//d,'transformer':n//t,'native_gemms':300*(n//t)}

class ParallelPipeline(ResidentPipeline):
    def __init__(self,s,plan):
        self.s=s
        self.p=s.normal
        self.device=s.device
        self.plan=plan
        self.validate_raw_decode=True
        self.raw_decode_checks=[]
        self.eb,self.tb,self.db,self.wave,self.parallel,self.use_graph=plan
        self.tiles,ys,xs=positions(s.K,s.tile)
        expected_counts(plan,1,len(self.tiles))
        th,tw=s.tile
        self.windows=[s.K.window(th,tw,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1).to(self.device)[...,None] for r,c,y,x in self.tiles]
        self.t=float(s.K.resolve_t(4,s.creativity,s.model.baked))
        self.ti=torch.full((self.tb,),s.K.t_index(self.t,s.model.baked),device=self.device,dtype=torch.long)
        self.main=torch.cuda.current_stream(self.device)
        self.enc=torch.cuda.Stream(device=self.device) if self.parallel else self.main
        self.trs=[torch.cuda.Stream(device=self.device) for _ in range(2)] if self.parallel else [self.main]
        self.dec=torch.cuda.Stream(device=self.device) if self.parallel else self.main
        w=self.p.vae
        def estimate(phase,b,shape):
            fn=getattr(w,'memory_used_'+phase)
            return max(int(fn((b,*shape),w.vae_dtype)),b*int(fn((1,*shape),w.vae_dtype)))
        enc=estimate('encode',self.eb,(3,th,tw))
        dec=estimate('decode',self.db,(16,th//8,tw//8))
        tr=self.tb*2*GIB
        # Conservative batch scratch bound; actual peaks measured separately.
        # v0.3.8 measured peak 3.035 GB with ~1.368 GB packed replica alone.
        # 2.1 GiB per in-flight tile + 1 GiB reserve is a conservative empirical
        # screen, not a guarantee (workspace and compiler scratch may differ).
        empirical=round((self.wave if self.parallel else max(self.eb,self.tb,self.db))*2.1*GIB)+GIB
        wrapper=(enc+dec+2*tr if self.parallel else max(enc,dec,tr))+GIB
        required=min(wrapper,empirical)
        free=int(torch.cuda.mem_get_info(self.device)[0])+max(0,torch.cuda.memory_reserved(self.device)-torch.cuda.memory_allocated(self.device))
        self.memory_gate=dict(estimated_encode_bytes=enc,estimated_decode_bytes=dec,transformer_bound_bytes=tr,required_bytes=required,available_bytes=free,wrapper_bound_bytes=wrapper,empirical_bound_bytes=empirical,note='v0.3.8 measured peak-based admission screen, not guaranteed; OOM is a failed trial')
        if min(enc,dec)<=0 or free<required:raise Unavailable('Batch/stream memory gate: '+str(self.memory_gate))
        self.host=torch.empty((1,2160,3840,3),dtype=self.p.mm.intermediate_dtype(),device='cpu',pin_memory=True)
        self.graph=GraphReplay(self.device) if self.use_graph else None
        self.graph_capture_counts=None
        v.sync(self.device)

    def correction(self,z):
        if len(z)!=self.tb:raise RuntimeError('Transformer input batch mismatch')
        vel=self.s.replica(self.s.replica.core,z,self.ti).float()
        if vel.shape!=z.shape:raise RuntimeError('Transformer changed batch shape')
        corrected=z-self.t*vel
        self.raw_decode_checks.append(torch.isfinite(corrected).all())
        return corrected

    def tile(self,px):
        # Graph captures all three stages, not the frame accumulation.
        return self.decode(self.correction(self.encode(px)))

    def close(self):
        if self.graph is not None:self.graph.close()

    def __call__(self,pixels):
        self.raw_decode_checks=[]
        s=self.s
        th,tw=s.tile
        device=self.device
        tick=time.perf_counter()
        events=[]
        host_submit=defaultdict(float)
        wave_wait=0.
        base=torch.cuda.Event(enable_timing=True)
        base.record(self.main)
        def begin(st,phase,i):
            a=torch.cuda.Event(enable_timing=True)
            a.record(st)
            b=torch.cuda.Event(enable_timing=True)
            events.append((phase,i,a,b))
            return b
        try:
            with torch.cuda.stream(self.main):
                b=begin(self.main,'upload',-1)
                gpu=pixels.to(device=device,dtype=torch.float32,non_blocking=pixels.is_pinned())
                b.record(self.main)
                acc=torch.zeros((2160,3840,3),device=device,dtype=torch.float32)
                weights=torch.zeros((2160,3840,1),device=device,dtype=torch.float32)
                ready=torch.cuda.Event()
                ready.record(self.main)
            for st in [self.enc,self.dec,*self.trs]:st.wait_event(ready)
            for start in range(0,len(self.tiles),self.wave):
                v.interrupt()
                coords=self.tiles[start:start+self.wave]
                refs=[]
                encoded=[]
                corrected=[]
                if self.graph is not None:
                    with torch.cuda.stream(self.main):
                        _,_,y,x=coords[0]
                        px=gpu[:,y:y+th,x:x+tw,:].contiguous().clamp(0,1)
                        e=begin(self.main,'graph_tile',start)
                        before=s.replica.controller.calls['NVFP4']
                        calls=s.replica.controller.tile_calls
                        fresh=self.graph.graph is None
                        out=self.graph(self.tile,px)
                        if fresh:
                            n=s.replica.controller.tile_calls-calls
                            g=s.replica.controller.calls['NVFP4']-before
                            if n<1 or g!=n*300:raise RuntimeError('Graph capture did not execute all 300 linears')
                            self.graph_capture_counts={'host_transformer_calls':n,'host_native_gemms':g}
                        win=self.windows[start]
                        acc[y:y+th,x:x+tw]+=out[0]*win
                        weights[y:y+th,x:x+tw]+=win
                        e.record(self.main)
                    continue
                # Submit all encodes in a wave first, then transformer batches, then decodes.
                # This avoids the original per-tile host submission dependency chain.
                for j in range(0,self.wave,self.eb):
                    with torch.cuda.stream(self.enc):
                        e=begin(self.enc,'encode',start+j)
                        px=torch.cat([gpu[:,y:y+th,x:x+tw,:] for _,_,y,x in coords[j:j+self.eb]],dim=0).contiguous().clamp(0,1)
                        t0=time.perf_counter()
                        z=self.encode(px)
                        host_submit['encode']+=time.perf_counter()-t0
                        if len(z)!=self.eb:raise RuntimeError('Encoder batch mismatch')
                        e.record(self.enc)
                        refs.extend([px,z])
                        encoded.extend((z[k:k+1],e) for k in range(self.eb))
                for j in range(0,self.wave,self.tb):
                    st=self.trs[(j//self.tb)%len(self.trs)]
                    with torch.cuda.stream(st):
                        for a,e in encoded[j:j+self.tb]:
                            st.wait_event(e)
                            a.record_stream(st)
                        e=begin(st,'transformer',start+j)
                        z=torch.cat([a for a,_ in encoded[j:j+self.tb]],dim=0)
                        t0=time.perf_counter()
                        q=self.correction(z)
                        host_submit['transformer']+=time.perf_counter()-t0
                        e.record(st)
                        refs.extend([z,q])
                        corrected.extend((q[k:k+1],e) for k in range(self.tb))
                for j in range(0,self.wave,self.db):
                    with torch.cuda.stream(self.dec):
                        for a,e in corrected[j:j+self.db]:
                            self.dec.wait_event(e)
                            a.record_stream(self.dec)
                        e=begin(self.dec,'decode_blend',start+j)
                        z=torch.cat([a for a,_ in corrected[j:j+self.db]],dim=0)
                        t0=time.perf_counter()
                        out=self.decode(z)
                        host_submit['decode']+=time.perf_counter()-t0
                        if len(out)!=self.db:raise RuntimeError('Decoder batch mismatch')
                        refs.extend([z,out])
                        for k,(_,_,y,x) in enumerate(coords[j:j+self.db]):
                            win=self.windows[start+j+k]
                            acc[y:y+th,x:x+tw]+=out[k]*win
                            weights[y:y+th,x:x+tw]+=win
                        e.record(self.dec)
                # Drain only at wave boundaries in parallel mode; protects custom-op lifetimes.
                if self.parallel:
                    t0=time.perf_counter()
                    e.synchronize()
                    wave_wait+=time.perf_counter()-t0
                del refs,encoded,corrected
            stream=self.main if self.graph else self.dec
            with torch.cuda.stream(stream):
                b=begin(stream,'normalize',-1)
                out=(acc/weights.clamp_min(1e-6))[None].to(dtype=self.p.mm.intermediate_dtype())
                b.record(stream)
            with torch.cuda.stream(self.main):
                self.main.wait_event(b)
                out.record_stream(self.main)
                end=begin(self.main,'download',-1)
                self.host.copy_(out,non_blocking=True)
                end.record(self.main)
            end.synchronize()
            by=defaultdict(float)
            spans=[]
            timeline=[]
            for phase,i,a,b in events:
                lo,hi=base.elapsed_time(a),base.elapsed_time(b)
                by[phase]+=hi-lo
                if phase in ('encode','transformer','decode_blend','graph_tile'):spans.append((lo,hi))
                timeline.append(dict(phase=phase,tile=i,start_ms=lo,end_ms=hi))
            if self.raw_decode_checks and not bool(torch.stack(self.raw_decode_checks).all()):raise RuntimeError('Nonfinite batch transformer/decoder output')
            host=torch.empty(self.host.shape,dtype=torch.float32,device='cpu')
            host.copy_(self.host)
            return host,dict(wall_s=time.perf_counter()-tick,stage_event_ms=dict(by),gpu_frame_span_ms=base.elapsed_time(end),**overlap_summary(spans),timeline=timeline,host_stage_submission_s=dict(host_submit),wave_wait_s=wave_wait,allocated_bytes=torch.cuda.memory_allocated(device),reserved_bytes=torch.cuda.memory_reserved(device),tile_count=len(self.tiles),stage_batches=[self.eb,self.tb,self.db],wave_size=self.wave,transformer_streams=len(self.trs),graph_replays=self.graph.replays if self.graph else None)
        finally:v.sync(device)
