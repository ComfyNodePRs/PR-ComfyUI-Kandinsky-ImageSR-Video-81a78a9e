"""v0.5.7: exact-shape real packed operands; private per-shape dispatch.
No global registry edits, no implicit precision fallback. Probe modes are isolated
by the parent so a native compiler/driver failure does not discard other results.
"""
import json, math, statistics
from pathlib import Path
import torch
from torch.nn import functional as F

MODES=('torch-v2-low','torch-v2-high','torch-v2-postbias-low','triton-64','triton-128','ck-eager')

def key(a,b):return f'{a.shape[0]}x{a.shape[1]*2}x{b.shape[0]}'
def swap_nibbles(x):return ((x << 4) | (x >> 4)).contiguous()

def rel(a,b):
    if a.shape!=b.shape or a.dtype!=b.dtype or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):raise ValueError('Nonfinite or invalid GEMM output')
    return float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt().clamp_min(1e-8))

def torch_v2(a,b,bias):
    qa,sa,ba=a
    qb,sb,bb=b
    recipe=[F.ScalingType.BlockWise1x16,F.ScalingType.TensorWise]
    swizzle=[F.SwizzleType.SWIZZLE_32_4_4,F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(qa.view(torch.float4_e2m1fn_x2),qb.view(torch.float4_e2m1fn_x2).t(),[ba,sa.reshape(1)],recipe,[bb,sb.reshape(1)],recipe,swizzle,swizzle,bias=bias,output_dtype=torch.bfloat16)

class Routes:
    """Install only on a private NVBackend instance. Converted weights cached
    once per immutable packed buffer; no caching transient activation pointers."""
    def __init__(self,nv,choices):
        if any(v not in MODES for v in choices.values()):raise ValueError('Unknown GEMM route')
        self.nv=nv
        self.choices=dict(choices)
        self.original=nv.multiply
        self.weights={}
        self.validated={}
        self.calls={}
        self.ck_eager=None
        if 'ck-eager' in choices.values():self.ck_eager=nv.ck.registry.get_implementation('scaled_mm_nvfp4',backend='eager')
    def weight(self,b,mode):
        if mode not in ('torch-v2-low','torch-v2-postbias-low','triton-64','triton-128'):return b
        i=(id(b[0]),mode)
        if i not in self.weights:self.weights[i]=(b,(swap_nibbles(b[0]),b[1],b[2]))
        return self.weights[i][1]
    def execute(self,mode,a,b,bias,*,low_input=None):
        w=self.weight(b,mode)
        if mode.startswith('torch-v2'):
            pa=(swap_nibbles(a[0]),a[1],a[2]) if mode in ('torch-v2-low','torch-v2-postbias-low') else a
            if mode=='torch-v2-postbias-low':
                y=torch_v2(pa,w,None)
                return y if bias is None else (y.float()+bias.float()).to(torch.bfloat16)
            return torch_v2(pa,w,bias)
        if mode.startswith('triton-'):
            try:from .native_kernels057 import fp4_mm
            except ImportError:from native_kernels057 import fp4_mm
            return fp4_mm((swap_nibbles(a[0]),a[1],a[2]),w,bias,int(mode.split('-')[1]))
        if mode=='ck-eager':return self.ck_eager(a[0],b[0],a[1],b[1],a[2],b[2],bias=bias,out_dtype=torch.bfloat16)
        raise ValueError('Unknown GEMM mode')
    def multiply(self,a,b,bias):
        shape=key(a[0],b[0])
        mode=self.choices.get(shape)
        if not mode:return self.original(a,b,bias)
        y=self.execute(mode,a,b,bias)
        if self.validated.get(shape,0)<2:
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('GEMM route not validated before graph')
            ref=self.original(a,b,bias)
            err=rel(y,ref)
            if err>.02:raise RuntimeError(f'Native GEMM parity failure {shape} {mode}: {err:.5f}')
            self.validated[shape]=self.validated.get(shape,0)+1
        self.calls[shape]=self.calls.get(shape,0)+1
        return y
    def attach(self):self.nv.multiply=self.multiply
    def close(self):
        self.nv.multiply=self.original
        self.weights.clear()
    def telemetry(self):return dict(choices=self.choices,validated=self.validated,calls=self.calls,converted_weight_count=len(self.weights),converted_weight_bytes=sum(p[1][0].numel() for p in self.weights.values()))

class GemmCollector:
    """Actual BF16 inputs and immutable native packed weights from first two
    distinct calibration tiles. One real projection per unique matrix shape."""
    def __init__(self,replica,path):
        self.path=Path(path) if path else None
        self.rows={}
        self.handles=[]
        self.error=None
        self.saved=False
        if self.path is None:return
        try:
            from .packed_replica import PackedLinear
            chosen=set()
            for name,m in replica.core.named_modules():
                if not isinstance(m,PackedLinear):continue
                shape=(m.in_features,m.out_features)
                if shape in chosen:continue
                chosen.add(shape)
                def hook(mod,args,name=name):
                    if self.error or self.saved:return
                    try:
                        x=args[0].detach().reshape(-1,mod.in_features)
                        k=key(x[:,:x.shape[1]//2],mod.packed_0)
                        r=self.rows.get(k)
                        if r is None:
                            r=dict(name=name,inputs=[],packed=[getattr(mod,f'packed_{i}').detach().cpu().contiguous() for i in range(3)],bias=None if mod.bias is None else mod.bias.detach().cpu().contiguous())
                            self.rows[k]=r
                        if len(r['inputs'])<2:r['inputs'].append(x.to(device='cpu',copy=True).contiguous())
                        if len(self.rows)==len(chosen) and all(len(v['inputs'])==2 for v in self.rows.values()):
                            tmp=self.path.with_suffix('.tmp')
                            torch.save(self.rows,tmp)
                            tmp.replace(self.path)
                            self.saved=True
                            self.rows.clear()
                    except Exception as e:
                        self.error=str(e)[:400]
                        self.rows.clear()
                self.handles.append(m.register_forward_pre_hook(hook))
            if len(chosen)!=4:raise ValueError(f'Expected four distinct projection shapes, found {len(chosen)}')
        except Exception as e:
            self.error=str(e)[:400]
            self.close()
    def close(self):
        for h in self.handles:h.remove()
        self.handles.clear()
        self.rows.clear()
    def telemetry(self):return dict(saved=self.saved,error=self.error)

def prune_24(w):
    if w.ndim!=2 or w.shape[1]%4:raise ValueError('2:4 groups require aligned K')
    g=w.reshape(w.shape[0],-1,4)
    idx=g.abs().topk(2,dim=-1).indices
    return torch.zeros_like(g).scatter(-1,idx,g.gather(-1,idx)).reshape_as(w).contiguous()

def graph_timing(fn,inputs,device):
    """Capture candidate with changing packed inputs; compare independently to eager."""
    from native_probe import timed
    static=tuple(t.clone() for t in inputs[0])
    stream=torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        fn(static)
        fn(static)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    try:
        with torch.cuda.graph(graph,stream=stream):out=fn(static)
        errors=[]
        previous=None
        for x in inputs:
            for a,b in zip(static,x):a.copy_(b)
            ref=fn(x).clone()
            graph.replay()
            torch.cuda.synchronize(device)
            errors.append(rel(out,ref))
            if previous is not None and not torch.equal(previous,ref) and torch.equal(previous,out):raise RuntimeError('Stale GEMM graph output')
            previous=ref
        if max(errors)>.005:raise RuntimeError('Changing-input GEMM graph parity failure')
        return dict(graph_validated=True,graph_relative_rmse=errors,graph_ms=timed(torch,graph.replay,device,n=9)['gpu_ms_median'])
    finally:
        graph.reset()
        torch.cuda.synchronize(device)

@torch.inference_mode()
def probe(device,path,mode):
    from full_graph_probe import load_local
    import sys
    pkg=Path(__file__).resolve().parent
    if 'kandinsky_graph_lab' not in sys.modules:load_local('kandinsky_graph_lab',pkg/'__init__.py',True)
    from kandinsky_graph_lab.precision import NVBackend
    from native_probe import timed
    nv=NVBackend()
    payload=torch.load(path,map_location='cpu',weights_only=True)
    rows=[]
    for shape,data in payload.items():
        b=tuple(t.to(device) for t in data['packed'])
        bias=None if data['bias'] is None else data['bias'].to(device)
        xs=[x.to(device) for x in data['inputs']]
        scale=torch.stack([(x.abs().amax().float()/2688.).clamp_min(1e-12) for x in xs]).max()
        def pack(x):
            q,s=nv.quant(x,scale)
            return q,scale,s
        packed=[pack(x) for x in xs]
        refs=[nv.multiply(a,b,bias) for a in packed]
        row=dict(shape=shape,layer=data['name'],mode=mode,base_matmul_ms=timed(torch,lambda:nv.multiply(packed[0],b,bias),device,n=9)['gpu_ms_median'],base_pack_mm_ms=timed(torch,lambda:nv.multiply(pack(xs[0]),b,bias),device,n=9)['gpu_ms_median'])
        try:
            if mode in ('sparse-bf16','sparse-bf16-cutlass','sparse-fp16'):
                # Real 2:4 compressed tensor, not dense zeroed GEMM masquerading as sparsity.
                w=nv.unpack(b)
                p=prune_24(w)
                dt=torch.float16 if mode=='sparse-fp16' else torch.bfloat16
                p=p.to(dt)
                sbias=None if bias is None else bias.to(dt)
                if mode=='sparse-bf16-cutlass':torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS=True
                sp=torch.sparse.to_sparse_semi_structured(p)
                fn=lambda x:F.linear(x[0].to(dt),sp,sbias).to(torch.bfloat16)
                values=[fn((x,)) for x in xs]
                dense=[F.linear(x.to(dt),p,sbias).to(torch.bfloat16) for x in xs]
                row['sparse_backend']=type(sp).__name__
                row['sparse_dtype']=str(dt)
                row['sparse_vs_pruned_dense']=[rel(y,z) for y,z in zip(values,dense)]
                if max(row['sparse_vs_pruned_dense'])>.015:raise RuntimeError('Sparse kernel failed pruned-dense parity')
                row['pruning_error_vs_nvfp4']=[rel(y,z) for y,z in zip(values,refs)]
                try:row['sparse_storage_bytes']=sp.values().numel()*sp.values().element_size()+sp.indices().numel()*sp.indices().element_size()
                except Exception as e:row['sparse_storage_note']=str(e)[:300]
                row['candidate_ms']=timed(torch,lambda:fn((xs[0],)),device,n=9)['gpu_ms_median']
                row.update(graph_timing(fn,[(x,) for x in xs],device))
                row['scope']='BF16/FP16 2:4 feasibility only; not native sparse NVFP4'
            else:
                router=Routes(nv,{shape:mode})
                fn=lambda p:router.execute(mode,p,b,bias)
                errors=[rel(fn(p),ref) for p,ref in zip(packed,refs)]
                row['relative_rmse']=errors
                if max(errors)>.02:raise RuntimeError('Packed GEMM equivalent-computation parity failed')
                row['candidate_ms']=timed(torch,lambda:fn(packed[0]),device,n=9)['gpu_ms_median']
                row['candidate_pack_mm_ms']=timed(torch,lambda:fn(pack(xs[0])),device,n=9)['gpu_ms_median']
                row['base_graph']=graph_timing(lambda p:nv.multiply(p,b,bias),packed,device)
                row.update(graph_timing(fn,packed,device))
                row['speedup_graph']=row['base_graph']['graph_ms']/max(row['graph_ms'],1e-9)
                from kandinsky_graph_lab.frontier052 import kernel_profile
                row['candidate_kernel_profile']=kernel_profile(lambda:fn(packed[0]),device)
                router.close()
            row['status']='ok'
        except Exception as e:row.update(status='failed',error=f'{type(e).__name__}: {str(e)[:800]}')
        print('GEMM_FRONTIER_DIAGNOSTIC '+json.dumps(row),flush=True)
        rows.append(row)
        del xs,packed,refs,b,bias
    return dict(status='ok',mode=mode,rows=rows)

def completed_rows(res):
    if res.get('ok'):return [r for r in res.get('rows',[]) if r.get('status')=='ok']
    rows=[]
    for line in res.get('gemm_diagnostics',[]):
        try:
            row=json.loads(line.split(' ',1)[1])
            if row.get('status')=='ok':rows.append(row)
        except (ValueError,IndexError):pass
    return rows

def select_routes(results,min_speed=1.03):
    """Only promote equivalent, graph-validated, faster complete operations.
    Rank actual graph and pack+GEMM jointly; unknown/missing shapes stay native."""
    wins={}
    for res in results:
        for r in completed_rows(res):
            if r.get('status')!='ok' or r.get('mode') not in MODES or r.get('mode')=='ck-eager' or not r.get('graph_validated'):continue
            if r.get('speedup_graph',0)<min_speed or r.get('candidate_pack_mm_ms',math.inf)>r.get('base_pack_mm_ms',0)*1.01:continue
            if r['shape'] not in wins or r['speedup_graph']>wins[r['shape']]['speedup_graph']:wins[r['shape']]=r
    return {k:r['mode'] for k,r in wins.items()}
