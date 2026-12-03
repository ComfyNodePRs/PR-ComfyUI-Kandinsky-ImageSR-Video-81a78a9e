"""Private Sage3 split API and fused layout/centering. No global monkey patch.
The installed wheel is the authority on its quantization layout. Strided V is
an explicitly guarded experiment, not a presumed supported ABI.
"""
import importlib
import statistics
import torch


def split_api(fn):
    names=('preprocess_qkv','scale_and_quant_fp4','scale_and_quant_fp4_permute',
           'scale_and_quant_fp4_transpose','blockscaled_fp4_attn')
    for name in dict.fromkeys((fn.__module__,fn.__module__.split('.')[0]+'.api')):
        try:m=importlib.import_module(name)
        except (ImportError,OSError):continue
        if all(callable(getattr(m,n,None)) for n in names):return m
    raise RuntimeError('Installed Sage3 does not expose the verified split API')


def prepared_torch(q,k,v,block=True):
    """Center in native NHD layout; materialize HND only after centering.
    K mean uses input dtype as in upstream. Q block mean uses FP32 reduction.
    """
    b,n,h,d=q.shape
    if n%128:raise ValueError('Sage3 split requires full 128-token groups')
    kh=(k-k.mean(dim=1,keepdim=True)).transpose(1,2).contiguous()
    qh=q.transpose(1,2)
    if block:
        qg=qh.reshape(b,h,n//128,128,d)
        qm=qg.float().mean(dim=3,keepdim=True)
        qc=(qg.float()-qm).to(q.dtype).reshape(b,h,n,d).contiguous()
        qm=qm.squeeze(3).to(q.dtype).contiguous()
    else:
        qm=qh.mean(dim=2,keepdim=True)
        qc=(qh-qm).contiguous()
    return qc,kh,v.transpose(1,2).contiguous(),torch.matmul(qm,kh.transpose(-2,-1)).float().contiguous()


def prepare_fused(q,k,v,strided_v=False):
    try:from .sage_layout_triton import center_qk
    except ImportError:from sage_layout_triton import center_qk
    qc,kh,qm=center_qk(q,k)
    vh=v.transpose(1,2)
    if not strided_v:vh=vh.contiguous()
    delta=torch.matmul(qm,kh.transpose(-2,-1)).float().contiguous()
    return qc,kh,vh,delta


def native_prepared(api,q,k,v,block=True):
    """No standalone QKV layout conversions. Center Q with the installed
    stride-aware group kernel and K in native NHD. Native FP4 quantizers read
    the HND views with their original strides and emit packed HND buffers."""
    qh=q.contiguous().transpose(1,2)
    kh=(k-k.mean(dim=1,keepdim=True)).transpose(1,2)
    if block:
        if not callable(getattr(api,'triton_group_mean',None)):raise RuntimeError('Installed Sage3 group-mean API missing')
        qc,qm=api.triton_group_mean(qh)
        if qc.shape!=qh.shape:raise RuntimeError('Sage3 group centering shape changed')
    else:
        qm=qh.mean(dim=2,keepdim=True)
        qc=qh-qm
    return qc,kh,v.transpose(1,2),torch.matmul(qm,kh.transpose(-2,-1)).float().contiguous()


def fresh_hnd_key(k):
    h=k.transpose(1,2)
    out=h.contiguous()
    # The public API subtracts the key mean in-place. A shape with singleton
    # heads/tokens can be contiguous already; never modify caller storage.
    return out.clone() if out.data_ptr()==h.data_ptr() else out


class SplitSage3:
    def __init__(self,fn,mode):
        self.api=split_api(fn)
        self.mode=mode
        self.block='basic' not in mode
        self.strided_all=mode.startswith('sage3-native')
        self.strided_v=self.strided_all or mode=='sage3-fused-strided-v'
        self.checked=False
    def prep(self,q,k,v):
        if q.shape[1]%128 or q.shape[-1]!=128:raise ValueError('Split Sage3 requires aligned 128-token groups and head dimension 128')
        if self.strided_all:return native_prepared(self.api,q,k,v,self.block)
        if self.mode.startswith('sage3-fused'):return prepare_fused(q,k,v,self.strided_v)
        if self.mode=='sage3-split-torch':return prepared_torch(q,k,v,self.block)
        # Upstream preprocess mutates K. Always copy K even for HND-strided input.
        return self.api.preprocess_qkv(q.transpose(1,2).contiguous(),fresh_hnd_key(k),v.transpose(1,2).contiguous(),self.block)
    def quant(self,p):
        q,k,v,_=p
        return (self.api.scale_and_quant_fp4(q),self.api.scale_and_quant_fp4_permute(k),self.api.scale_and_quant_fp4_transpose(v))
    def core(self,quant,delta,n,dtype):
        return self.api.blockscaled_fp4_attn(*quant,delta,n,False,self.block,dtype==torch.bfloat16)[0][:,:,:n,:].contiguous()
    def check_strided(self,p):
        if not self.strided_v:return
        # Native extension may ignore strides. Only permit this route if raw
        # packed values AND scales agree on actual changing activation data.
        ops=((p[0],self.api.scale_and_quant_fp4,'Q'),(p[1],self.api.scale_and_quant_fp4_permute,'K'),(p[2],self.api.scale_and_quant_fp4_transpose,'V'))
        for x,fn,name in (ops if self.strided_all else ops[2:]):
            if x.stride(-1)!=1:raise RuntimeError('Sage3 quantizer needs contiguous head dimension')
            a,b=fn(x.contiguous()),fn(x)
            if not all(torch.equal(i.view(torch.uint8),j.view(torch.uint8)) for i,j in zip(a,b)):
                raise RuntimeError('Native '+name+' quantization does not support this strided HND input')
    def __call__(self,q,k,v):
        p=self.prep(q,k,v)
        if self.strided_v and not self.checked:
            self.check_strided(p)
            self.checked=True
        return self.core(self.quant(p),p[3],q.shape[1],q.dtype).transpose(1,2)
    def profile(self,q,k,v):
        def ms(fn):
            fn()
            ts=[]
            for _ in range(7):
                a=torch.cuda.Event(enable_timing=True)
                b=torch.cuda.Event(enable_timing=True)
                a.record()
                z=fn()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b))
                del z
            return statistics.median(ts)
        p=self.prep(q,k,v)
        self.check_strided(p)
        z=self.quant(p)
        return dict(preprocessing_ms=ms(lambda:self.prep(q,k,v)),q_quant_ms=ms(lambda:self.api.scale_and_quant_fp4(p[0])),k_quant_ms=ms(lambda:self.api.scale_and_quant_fp4_permute(p[1])),v_quant_ms=ms(lambda:self.api.scale_and_quant_fp4_transpose(p[2])),raw_fp4_attention_ms=ms(lambda:self.core(z,p[3],q.shape[1],q.dtype)),total_ms=ms(lambda:self(q,k,v)),v_strided=self.strided_v)


def _time(fn,device,repeats=8):
    fn()
    torch.cuda.synchronize(device)
    values=[]
    for _ in range(repeats):
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        a.record()
        out=fn()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b))
        del out
    return statistics.median(values)


def _diag(label,**fields):
    import json
    print('SAGE_FRONTIER_DIAGNOSTIC '+json.dumps(dict(stage=label,**fields)),flush=True)


def _graph_probe(fn,samples,device):
    from sage_setup import replay_metrics
    static=tuple(t.clone() for t in samples[0])
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(2):fn(*static)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    graph=torch.cuda.CUDAGraph()
    rows=[]
    previous=None
    try:
        with torch.cuda.graph(graph,stream=stream):out=fn(*static)
        for sample in samples:
            for a,b in zip(static,sample):a.copy_(b)
            # Reference eager uses original input, not graph static outputs.
            ref=fn(*sample).clone()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
            actual=out.clone()
            row=replay_metrics(actual,ref,previous)
            row['transformer_gate']=bool(torch.allclose(actual.float(),ref.float(),rtol=.005,atol=.003))
            row['match']=row['match'] and row['transformer_gate']
            rows.append(row)
            previous=ref
        if all(r['match'] for r in rows):latency=_time(graph.replay,device)
        else:latency=None
        return dict(graph_validated=all(r['match'] for r in rows),graph_checks=rows,graph_ms=latency)
    finally:
        graph.reset()
        torch.cuda.synchronize(device)


@torch.inference_mode()
def probe(mode,site,device,sample_path,stage='full'):
    from sage_setup import activate
    activate(site)
    from sage_backend import SageBackend
    from sage_setup import replay_metrics
    s=SageBackend(mode)
    host=torch.load(sample_path,map_location='cpu',weights_only=True)
    if len(host)<3 or any(len(t)!=3 for t in host):raise ValueError('Three actual transformer QKV samples required')
    samples=[tuple(x.to(device) for x in t) for t in host]
    rows=[]
    previous=None
    for q,k,v in samples:
        z=s.execute(q,k,v)
        torch.cuda.synchronize(device)
        if z.shape!=q.shape or z.dtype!=q.dtype or not bool(torch.isfinite(z).all()):raise RuntimeError('Invalid attention output')
        ref=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
        err=float((z.float()-ref.float()).square().mean().sqrt()/ref.float().square().mean().sqrt().clamp_min(1e-8))
        # Approximation quality remains advisory. Stale output / completely
        # corrupted backend is not a useful candidate for visual review.
        if previous is not None and torch.equal(z,previous):raise RuntimeError('Stale actual activation output')
        if err>2:raise RuntimeError('Catastrophic attention deviation from SDPA')
        previous=z.clone()
        row=dict(relative_rmse=err,ms=_time(lambda:s.execute(q,k,v),device))
        if s.split:
            if s.split.strided_v:s.split.check_strided(s.split.prep(q,k,v))
            # Independent public API parity: detects incorrect layout/scale
            # wiring rather than penalizing Sage3's intended FP4 approximation.
            r=s.fn(q.transpose(1,2).contiguous(),fresh_hnd_key(k),v.transpose(1,2).contiguous(),is_causal=False,per_block_mean=s.split.block).transpose(1,2)
            row['split_vs_public']=replay_metrics(z,r)
            if not row['split_vs_public']['finite'] or row['split_vs_public']['relative_rmse']>.08:raise RuntimeError('Split Sage3 does not reproduce public API')
        rows.append(row)
    result=dict(status='ok',mode=mode,site=site,eager_validated=True,graph_validated=False,eager_ms=statistics.median(r['ms'] for r in rows),real_samples=rows,api=s.origin)
    _diag('eager-valid',**result)
    if s.split:
        result['breakdown']=s.split.profile(*samples[0])
        _diag('split-breakdown',mode=mode,breakdown=result['breakdown'])
    if stage=='core':
        if not s.split:raise ValueError('Core probe requires split Sage3')
        # Hold the actual packed allocations static and change every input
        # byte + scale + correction on each replay. Isolate the native core.
        packed=[]
        for t in samples:
            p=s.split.prep(*t)
            z=s.split.quant(p)
            packed.append(tuple(x for pair in z for x in pair)+(p[3],))
        def core(*x):return s.split.core((x[0:2],x[2:4],x[4:6]),x[6],samples[0][0].shape[1],samples[0][0].dtype)
        result['core_graph']=_graph_probe(core,packed,device)
        _diag('core-graph',mode=mode,checks=result['core_graph'])
        return result
    if stage=='eager':return result
    result.update(_graph_probe(s.execute,samples,device))
    _diag('full-graph',mode=mode,graph_validated=result['graph_validated'],graph_checks=result['graph_checks'])
    return result


def probe_result(res):
    """A crashed graph can still leave a complete independently measured eager result."""
    if res.get('ok') and res.get('eager_validated'):return res
    import json
    out=None
    for line in res.get('sage_diagnostics',[]):
        try:
            row=json.loads(line.split(' ',1)[1])
            if row.get('stage')=='eager-valid' and row.get('eager_validated'):
                out=dict(row,graph_validated=False,graph_failure=res.get('log_tail','')[-1200:])
            elif out and row.get('stage')=='split-breakdown':out['breakdown']=row['breakdown']
        except (ValueError,IndexError):pass
    return out


def choose_video_candidates(rows,control_ms,limit=4):
    """Select actual graph-qualified contenders, plus the fastest distinct
    Sage3 eager route even if it loses capture. Never promote a crashed graph.
    At least one completed Sage3 route gets a video sample if possible."""
    valid=[r for r in rows if r and r.get('eager_validated') and r.get('eager_ms',0)>0]
    graph=[r for r in valid if r.get('graph_validated')]
    order=lambda r:r.get('graph_ms') or r['eager_ms']
    selected=[]
    def take(r,eager):
        if r is not None and len(selected)<limit and not any(a['mode']==r['mode'] for a in selected):selected.append(dict(r,eager=eager))
    g3=min((r for r in graph if r['mode'].startswith('sage3')),key=order,default=None)
    e3=min((r for r in valid if r['mode'].startswith('sage3') and not r.get('graph_validated')),key=lambda r:r['eager_ms'],default=None)
    g2=min((r for r in graph if r['mode'].startswith('sage-fp')),key=order,default=None)
    take(g3,False)
    if g3 is None:take(e3,True)
    take(g2,False)
    for r in sorted(graph,key=order):
        if r['eager_ms']<=control_ms*1.06:take(r,False)
    if e3 and e3['eager_ms']<=control_ms*1.20:take(e3,True)
    return selected[:limit]


def restore_rank_rows(frozen,cal,approved):
    """Use the exact previously approved ordered layer/rank assignments, not a
    new data-dependent selection whose quality has not yet been reviewed."""
    def key(r):return (r['name'],r['family'],r['keep'],r['rank'])
    table={key(r):r for r in cal['rows'] if not r.get('error') and all(k in r for k in ('name','family','keep','rank'))}
    old={key(r):r for r in frozen}
    table.update(old)
    selected=[]
    changed=[]
    for r in approved:
        k=key(r)
        if k not in table:raise ValueError('Missing approved VAE calibration row '+str(k))
        x=table[k]
        if x.get('shape')!=r.get('shape') or x.get('macs')!=r.get('macs'):raise ValueError('Approved VAE signature changed '+str(k))
        selected.append(x)
        if k not in old:changed.append(x)
    if len({r['name'] for r in selected})!=len(selected):raise ValueError('Duplicate approved VAE layer')
    return selected,changed


class QKVCollector:
    """Collect first/middle/last block from the first actual tile, before capture.
    Does not depend on a specific attention backend or change the control output.
    An IO error is reported but cannot invalidate the control.
    """
    def __init__(self,path):
        self.path=path
        self.active=bool(path)
        self.calls=0
        self.samples=[]
        self.error=None
    def __call__(self,q,k,v):
        if not self.active:return
        try:
            if self.calls in (0,24,49):self.samples.append(tuple(a.detach().to(device="cpu",copy=True).contiguous() for a in (q,k,v)))
            if self.calls==49:
                from pathlib import Path
                path=Path(self.path)
                tmp=path.with_suffix('.tmp')
                torch.save(self.samples,tmp)
                tmp.replace(path)
                self.active=False
                self.samples.clear()
            self.calls+=1
        except (RuntimeError,OSError) as e:
            self.error=f'{type(e).__name__}: {str(e)[:300]}'
            self.active=False
            self.samples.clear()
            _diag('sample-save-error',error=self.error)
