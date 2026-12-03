"""Final Sage3 rescue without replacing its Windows DLL. Capture all safe
transformer operations in ordered segments; run only raw Sage3 core eagerly.
A private worker is the failure boundary. Shared graph pool is replayed strictly
in capture order. All intersegment tensors remain strongly referenced.
"""
import time
import torch
from .execution import GraphReplay

class SegmentedGraphReplay(GraphReplay):
    def __init__(self,device,sage,expected_cuts=50):
        super().__init__(device)
        if sage.split is None:raise ValueError('Segmented capture requires split Sage3')
        self.expected_cuts=int(expected_cuts)
        self.captured_segments=0
        self.sage=sage
        self.raw=sage.split.core
        self.segments=[]
        self.cuts=[]
        self.active=False
        self.current=None
        self.pool=None
        self.sage.split.core=self.boundary
    def begin(self):
        g=torch.cuda.CUDAGraph()
        self.current=g
        g.capture_begin(pool=self.pool)
    def finish(self):
        g=self.current
        g.capture_end()
        self.current=None
        self.segments.append(g)
        # Capturing does not execute the prefix: deliver real packed operands
        # to the eager native core before beginning the next segment.
        g.replay()
    def boundary(self,*args):
        if not self.active:return self.raw(*args)
        self.finish()
        out=self.raw(*args)
        static=out.clone()
        self.cuts.append((args,static))
        self.begin()
        return static
    def replay_segments(self):
        if len(self.segments)!=len(self.cuts)+1:raise RuntimeError('Incomplete segmented graph')
        for g,(args,static) in zip(self.segments,self.cuts):
            g.replay()
            static.copy_(self.raw(*args))
        self.segments[-1].replay()
    def __call__(self,fn,*args):
        sig=tuple((tuple(a.shape),a.dtype,a.device,tuple(a.stride())) for a in args)
        if self.graph is None:
            t=time.perf_counter()
            self.inputs=tuple(a.clone() for a in args)
            self.signature=sig
            stream=torch.cuda.Stream(device=self.device)
            self.stream=stream
            stream.wait_stream(torch.cuda.current_stream(self.device))
            try:
                with torch.cuda.stream(stream):
                    expected=fn(*self.inputs).clone()
                    fn(*self.inputs)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                self.pool=torch.cuda.graph_pool_handle()
                with torch.cuda.device(self.device),torch.cuda.stream(stream):
                    self.active=True
                    try:
                        self.begin()
                        self.out=fn(*self.inputs)
                        self.finish()
                    finally:
                        self.active=False
                        if self.current is not None:
                            self.current.capture_end()
                            self.segments.append(self.current)
                            self.current=None
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                if len(self.cuts)!=self.expected_cuts:raise RuntimeError(f'Expected {self.expected_cuts} native Sage3 boundaries, got {len(self.cuts)}')
                self.captured_segments=len(self.segments)
                self.graph=self.segments[0]
                self._check(expected,self.out)
                self.inputs[0].copy_(args[0]*.91+.017)
                expected=fn(*self.inputs).clone()
                self.replay_segments()
                torch.cuda.synchronize(self.device)
                self._check(expected,self.out)
            except BaseException:
                self.close()
                raise
            finally:self.setup_s+=time.perf_counter()-t
        if sig!=self.signature:raise RuntimeError('Segmented graph input signature changed')
        for a,b in zip(self.inputs,args):a.copy_(b)
        self.replay_segments()
        self.replays+=1
        return self.out
    def close(self):
        self.active=False
        self.sage.split.core=self.raw
        if self.segments:
            torch.cuda.synchronize(self.device)
            for g in reversed(self.segments):g.reset()
        self.segments.clear()
        self.cuts.clear()
        self.graph=None
        self.inputs=None
        self.out=None
        self.stream=None
        self.pool=None
    def telemetry(self):
        return dict(super().telemetry(),mode='ordered segmented graph; raw Sage3 core eager',segments=self.captured_segments,eager_core_calls_per_tile=self.expected_cuts)


def smoke(device,path,site,mode):
    """Two ordered raw-core boundaries on actual QKV, then fresh all-QKV replay.
    Keep this in an isolated child before attempting 50-segment capture."""
    from sage_setup import activate
    from .sage_backend import SageBackend
    from native_probe import timed
    activate(site)
    sage=SageBackend(mode)
    samples=[tuple(x.to(device) for x in t) for t in torch.load(path,map_location='cpu',weights_only=True)]
    if len(samples)<3:raise ValueError('Three real QKV inputs required')
    def f(q,k,v):return sage.execute(sage.execute(q,k,v),k,v)
    with torch.inference_mode():
        runner=SegmentedGraphReplay(device,sage,expected_cuts=2)
        try:
            for sample in samples:
                ref=f(*sample).clone()
                actual=runner(f,*sample)
                torch.cuda.synchronize(device)
                runner._check(ref,actual)
            return dict(status='ok',graph_validated=True,validation=runner.validation,segments=runner.captured_segments,eager=timed(torch,lambda:f(*samples[0]),device,n=7),segmented=timed(torch,lambda:runner(f,*samples[0]),device,n=7))
        finally:runner.close()
