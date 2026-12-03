"""Benchmark-only resident pipeline. All model calls stay on one host thread.
Bounded tile waves, explicit CUDA dependencies and matched arithmetic.
"""
import contextlib
import csv
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import torch

from . import video as v
from .consolidation import balanced_placement
from .execution import Unavailable
from .spatial import explicit_tile_plan

GIB=1024**3
MODES={
    'resident-serial':(1,False,False),
    'resident-prefetch':(1,False,True),
    'stage-streams-2':(2,False,True),
    'dual-transformer-2':(2,True,True),
}


def positions(K,tile,*,expected=12):
    th,tw,_,_,h,w,ys,xs=explicit_tile_plan(K,2160,3840,1,tile,.0625)
    ys,xs=balanced_placement(h,w,th,tw,ys,xs)
    if (h,w)!=(2160,3840) or len(ys)*len(xs)!=expected:raise ValueError('Unexpected balanced UHD geometry')
    return [(r,c,y,x) for r,y in enumerate(ys) for c,x in enumerate(xs)],ys,xs


def prep_frame(x,pin=False):
    # Worker thread never calls Comfy, CUDA inference or compiler APIs.
    with torch.inference_mode():
        start=time.perf_counter()
        y=v.resize(x,2160,3840).contiguous()
        if y.device.type!='cpu':raise ValueError('CPU source frames required')
        if pin:y=y.pin_memory()
        return y,time.perf_counter()-start


def sequence(x,render,*,prefetch=False,pin=False,prepare=None,output_hw=None,progress=None,output_sink=None):
    """One bounded future, no image comparison/export in timed interval.
    Frame zero is included in output but excluded from steady-state FPS.
    """
    prepare=prep_frame if prepare is None else prepare
    output=[]
    details=[]
    times=[]
    prep=[]
    waits=[]
    start=time.perf_counter()
    first_done=None
    with (ThreadPoolExecutor(max_workers=1,thread_name_prefix='imagesr-prep') if prefetch else contextlib.nullcontext()) as executor:
        future=executor.submit(prepare,x[:1],pin) if executor else None
        for i in range(len(x)):
            v.interrupt()
            tick=time.perf_counter()
            q=time.perf_counter()
            pixels,pt=future.result() if executor else prepare(x[i:i+1],pin)
            waits.append(time.perf_counter()-q)
            prep.append(pt)
            if executor:future=executor.submit(prepare,x[i+1:i+2],pin) if i+1<len(x) else None
            y,row=render(pixels)
            if tuple(y.shape)!=((1,*output_hw,3) if output_hw is not None else tuple(pixels.shape)) or y.device.type!='cpu' or not torch.isfinite(y).all():raise RuntimeError('Invalid pipeline frame')
            if output_sink is None:output.append(y)
            else:output_sink(i,y)
            details.append(row)
            times.append(time.perf_counter()-tick)
            if i==0:first_done=time.perf_counter()
            if progress is not None:progress(i+1,len(x))
    end=time.perf_counter()
    return output,dict(frame_wall_s=times,preparation_wall_s=prep,preparation_wait_s=waits,wall_s=end-start,warm_wall_s=end-first_done,warm_fps_including_preparation=(len(x)-1)/max(end-first_done,1e-9),fps=len(x)/(end-start),per_frame_stages=details,warm_segment_fps_including_preparation=[len(times[i:i+4])/sum(times[i:i+4]) for i in range(0,len(times),4)],prefetch=prefetch,pinned_input=pin)


def overlap_summary(intervals):
    """Stage event span overlap, not concurrent-kernel occupancy.
    Union of intervals is robust to overlapping work on different streams.
    """
    merged=[]
    for a,b in sorted(intervals):
        if b<a:raise ValueError('Reversed CUDA event interval')
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    summed=sum(b-a for a,b in intervals)
    union=sum(b-a for a,b in merged)
    return {'summed_stage_ms':summed,'union_stage_ms':union,'overlapping_stage_span_ms':max(0.,summed-union)}


class ResidentPipeline:
    def __init__(self,s,depth=1,dual=False,*,validate_raw_decode=False,lookahead=False,expected_tiles=12):
        if depth not in (1,2) or (dual and depth!=2):raise ValueError('Unsupported concurrency')
        self.s=s
        self.depth=depth
        self.dual=dual
        self.device=s.device
        self.p=s.normal
        self.validate_raw_decode=validate_raw_decode
        self.raw_decode_checks=[]
        self.lookahead=lookahead
        if lookahead and (depth!=2 or dual):raise ValueError('Lookahead requires two slots, one transformer')
        if self.p.backend not in ('inductor','tensorrt'):raise ValueError('Strict compiled VAE required')
        if not all(phase in self.p.adapters for phase in ('encode','decode')):raise ValueError('Warm both compiled phases before changing streams')
        self.tiles,ys,xs=positions(s.K,s.tile,expected=expected_tiles)
        th,tw=s.tile
        self.windows=[s.K.window(th,tw,top=r==0,bottom=r==len(ys)-1,left=c==0,right=c==len(xs)-1).to(self.device)[...,None] for r,c,y,x in self.tiles]
        self.t=float(s.K.resolve_t(4,s.creativity,s.model.baked))
        self.ti=torch.tensor([s.K.t_index(self.t,s.model.baked)],dtype=torch.long,device=self.device)
        self.main=torch.cuda.current_stream(self.device)
        self.enc=torch.cuda.Stream(device=self.device) if depth>1 else self.main
        self.trs=[torch.cuda.Stream(device=self.device) for _ in range(2 if dual else 1)] if depth>1 else [self.main]
        self.dec=torch.cuda.Stream(device=self.device) if depth>1 else self.main
        # Warmed shape-specific RoPE cache and all immutable weights are ready.
        v.sync(self.device)
        self.check_memory()
        self.host=torch.empty((1,2160,3840,3),dtype=self.p.mm.intermediate_dtype(),device='cpu',pin_memory=True)

    def check_memory(self):
        th,tw=self.s.tile
        w=self.p.vae
        enc=int(w.memory_used_encode((1,3,th,tw),w.vae_dtype))
        dec=int(w.memory_used_decode((1,16,th//8,tw//8),w.vae_dtype))
        step=3*GIB
        # At most two tiles: conservative sum of the two largest concurrent scratch estimates.
        bounds=sorted([enc,dec,step,step if self.dual else 0],reverse=True)
        required=sum(bounds[:self.depth])+GIB
        free=int(torch.cuda.mem_get_info(self.device)[0])+max(0,torch.cuda.memory_reserved(self.device)-torch.cuda.memory_allocated(self.device))
        self.memory_gate={'estimated_encode_bytes':enc,'estimated_decode_bytes':dec,'transformer_bound_bytes':step,'required_bytes':required,'available_bytes':free}
        if min(enc,dec)<=0 or free<required:raise Unavailable('Resident pipeline memory gate: '+str(self.memory_gate))

    def encode(self,px):
        p=self.p
        w=p.vae
        z=w.vae_encode_crop_pixels(px).movedim(-1,1)
        with p.context():
            z=w.process_input(z).to(dtype=w.vae_dtype,device=self.device)
            z=p.core_call('encode',z)
            p.calls['encode']+=1
        return z.to(dtype=p.out_dtype).float()*self.s.K.VAE_SCALE

    def decode(self,z):
        p=self.p
        w=p.vae
        with p.context():
            y=p.core_call('decode',(z/self.s.K.VAE_SCALE).to(device=self.device,dtype=w.vae_dtype))
            p.calls['decode']+=1
            if self.validate_raw_decode:self.raw_decode_checks.append(torch.isfinite(y).all())
            y=y.to(dtype=p.out_dtype,copy=True)
            w.process_output(y)
        return y.movedim(1,-1).float().clamp(0,1)

    def __call__(self,pixels):
        th,tw=self.s.tile
        device=self.device
        s=self.s
        if tuple(pixels.shape)!=(1,2160,3840,3) or pixels.device.type!='cpu':raise ValueError('Expected one prepared CPU UHD RGB frame')
        self.raw_decode_checks=[]
        raw_transformer_checks=[]
        tick=time.perf_counter()
        pending=deque()
        events=[]
        base=torch.cuda.Event(enable_timing=True)
        base.record(self.main)
        def begin(stream,phase,idx):
            a=torch.cuda.Event(enable_timing=True)
            a.record(stream)
            b=torch.cuda.Event(enable_timing=True)
            events.append((phase,idx,a,b))
            return b
        def wait(stream,event):
            if stream!=self.main or event is not base:stream.wait_event(event)
        try:
            with torch.cuda.stream(self.main):
                b=begin(self.main,'upload',-1)
                gpu=pixels.to(device=device,dtype=torch.float32,non_blocking=pixels.is_pinned())
                b.record(self.main)
                acc=torch.zeros((2160,3840,3),device=device,dtype=torch.float32)
                weights=torch.zeros((2160,3840,1),device=device,dtype=torch.float32)
                ready=torch.cuda.Event()
                ready.record(self.main)
            self.enc.wait_event(ready)
            self.dec.wait_event(ready)
            for st in self.trs:st.wait_event(ready)
            # Bounded in-flight tiles. The host submits each model forward serially;
            # controller/QKV bookkeeping is never called concurrently from Python.
            def submit_encode(i):
                _,_,y,x=self.tiles[i]
                with torch.cuda.stream(self.enc):
                    e=begin(self.enc,'encode',i)
                    px=gpu[:,y:y+th,x:x+tw,:].contiguous().clamp(0,1)
                    z=self.encode(px)
                    e.record(self.enc)
                return px,z,e
            ahead=None
            for i,(_,_,y,x) in enumerate(self.tiles):
                v.interrupt()
                # At most two live tiles. Retire oldest consumer before encoding a third.
                limit=1 if self.lookahead else self.depth
                if len(pending)>=limit:
                    done,refs=pending.popleft()
                    done.synchronize()
                    del refs
                px,z,e=ahead if ahead is not None else submit_encode(i)
                ahead=submit_encode(i+1) if self.lookahead and i+1<len(self.tiles) else None
                tr=self.trs[i%len(self.trs)]
                with torch.cuda.stream(tr):
                    wait(tr,e)
                    z.record_stream(tr)
                    m=begin(tr,'transformer',i)
                    vel=s.replica(s.replica.core,z, self.ti).float()
                    corrected=z-self.t*vel
                    if self.validate_raw_decode:raw_transformer_checks.append(torch.isfinite(corrected).all())
                    m.record(tr)
                with torch.cuda.stream(self.dec):
                    wait(self.dec,m)
                    corrected.record_stream(self.dec)
                    d=begin(self.dec,'decode_blend',i)
                    out=self.decode(corrected)[0]
                    win=self.windows[i]
                    acc[y:y+th,x:x+tw]+=out*win
                    weights[y:y+th,x:x+tw]+=win
                    d.record(self.dec)
                pending.append((d,(px,z,vel,corrected,out)))
            with torch.cuda.stream(self.dec):
                b=begin(self.dec,'normalize',-1)
                out=(acc/weights.clamp_min(1e-6))[None].to(dtype=self.p.mm.intermediate_dtype())
                b.record(self.dec)
            # One frame-level D2H, pinned buffer, wait before exposing to CPU.
            with torch.cuda.stream(self.main):
                self.main.wait_event(b)
                out.record_stream(self.main)
                end=begin(self.main,'download',-1)
                self.host.copy_(out,non_blocking=True)
                end.record(self.main)
            end.synchronize()
            pending.clear()
            if self.validate_raw_decode:
                if len(self.raw_decode_checks)!=len(self.tiles) or not bool(torch.stack(self.raw_decode_checks).all()):raise RuntimeError("Nonfinite raw decoder output or missing tile check before clamp")
                self.raw_decode_checks.clear()
                if len(raw_transformer_checks)!=len(self.tiles) or not bool(torch.stack(raw_transformer_checks).all()):raise RuntimeError("Nonfinite corrected latent or missing transformer tile check")
            spans=[]
            by=defaultdict(float)
            timeline=[]
            for phase,idx,a,b in events:
                lo,hi=base.elapsed_time(a),base.elapsed_time(b)
                by[phase]+=hi-lo
                if phase in ('encode','transformer','decode_blend'):spans.append((lo,hi))
                timeline.append({'phase':phase,'tile':idx,'start_ms':lo,'end_ms':hi})
            # Retain ordinary CPU memory, not 32 frame-sized pinned buffers.
            host=torch.empty(self.host.shape,dtype=torch.float32,device='cpu')
            host.copy_(self.host)
            return host,dict(wall_s=time.perf_counter()-tick,stage_event_ms=dict(by),gpu_frame_span_ms=base.elapsed_time(end),**overlap_summary(spans),timeline=timeline,tile_count=len(self.tiles),transformer_streams=len(self.trs),max_inflight_tiles=self.depth,encode_lookahead=self.lookahead,frame_uploads=1,frame_downloads=1,intermediate_host_roundtrips=0)
        finally:
            # Drain outstanding work even when a custom op, cancellation or OOM fails.
            v.sync(device)


class HardwareSampler:
    """Optional coarse driver-level telemetry; no dependencies or profiler requirement."""
    def __init__(self,device_name,interval=1.0):
        self.name=device_name
        self.interval=interval
        self.stop=threading.Event()
        self.rows=[]
        self.error=None
        self.thread=None
        self.executable=shutil.which('nvidia-smi')
        self.start=0.
    def __enter__(self):
        self.start=time.perf_counter()
        self.thread=threading.Thread(target=self.run,daemon=True,name='imagesr-telemetry')
        self.thread.start()
        return self
    def run(self):
        keys=['index','name','utilization.gpu','utilization.memory','power.draw','power.limit','memory.used','clocks.sm','clocks.mem','temperature.gpu']
        try:
            import psutil
            psutil.cpu_percent(None)
            proc=psutil.Process()
            proc.cpu_percent(None)
        except Exception:psutil=proc=None
        while not self.stop.is_set():
            row={'elapsed_s':time.perf_counter()-self.start}
            try:
                if psutil:row.update(cpu_percent=psutil.cpu_percent(None),process_cpu_percent=proc.cpu_percent(None),ram_available_bytes=psutil.virtual_memory().available)
                if self.executable:
                    raw=subprocess.run([self.executable,'--query-gpu='+','.join(keys),'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    matches=[a for a in csv.reader(raw.stdout.splitlines(),skipinitialspace=True) if len(a)==len(keys) and a[1].strip()==self.name]
                    if len(matches)==1:
                        vals=matches[0]
                        row['gpu_index']=vals[0]
                        for k,value in zip(keys[2:],vals[2:]):
                            try:row[k]=float(value.strip())
                            except ValueError:row[k]=None
                    else:self.error='GPU name missing or ambiguous in nvidia-smi; no GPU samples attributed'
                else:self.error='nvidia-smi not on PATH'
            except Exception as e:self.error=f'{type(e).__name__}: {str(e)[:200]}'
            self.rows.append(row)
            self.stop.wait(self.interval)
    def __exit__(self,*_):
        self.stop.set()
        self.thread.join(timeout=5)
    def result(self):
        cols={}
        for key in ('utilization.gpu','utilization.memory','power.draw','power.limit','memory.used','clocks.sm','clocks.mem','temperature.gpu','cpu_percent','process_cpu_percent'):
            vals=[r[key] for r in self.rows if isinstance(r.get(key),(int,float))]
            if vals:cols[key]={'mean':sum(vals)/len(vals),'min':min(vals),'max':max(vals),'samples':len(vals)}
        return {'samples':self.rows,'summary':cols,'error':self.error,'note':'Driver sampling, not SM occupancy or Tensor Core counters; subprocess startup adds small overhead equally to trials.'}
