"""Validate native FP4 ABI independently before fusing real preprocessing.
No package installation. Native GEMM remains the accepted implementation.
"""
import json
import torch
import torch.nn.functional as F


def blocked_offset(row,group,groups):
    return ((row//128)*(groups//4)+group//4)*512+(row%32)*16+((row%128)//32)*4+group%4


def preprocess(x,kind,shift=None,scale=None):
    if kind=='identity':return x
    if kind=='gelu':return F.gelu(x)
    if kind=='norm':return (F.layer_norm(x.float(),(x.shape[-1],),eps=1e-5)*(scale+1.)+shift).to(x.dtype)
    raise ValueError('Unknown fused pack kind')


def build_kernel():
    from .fused_fp4_triton import kernel
    return kernel


def marker_map(digits,count,base=111,first=16):
    """Decode logical block IDs from the native quantizer's physical scale bytes."""
    if not digits or any(d.numel()!=count for d in digits):raise ValueError('Unexpected native scale size')
    idx=torch.zeros(count,dtype=torch.int64,device=digits[0].device)
    for j,d in enumerate(digits):
        d=d.reshape(-1).long()-first
        if not bool(((d>=0)&(d<base)).all()):raise ValueError('Native scale marker encoding differs')
        idx+=d*base**j
    if not torch.equal(idx.sort().values,torch.arange(count,device=idx.device)):raise ValueError('Native scale mapping is not bijective')
    return torch.argsort(idx).to(torch.int32).contiguous()


def detect_layout(nv,m,k,device):
    """Three base-111 marker digits identify every actual scale location.
    The marker peaks are exactly representable BF16 multiples of FP8 scales.
    One known asymmetric pair identifies nibble order separately.
    """
    g=k//16
    count=m*g
    ids=torch.arange(count,device=device,dtype=torch.int32)
    s=torch.ones((),device=device,dtype=torch.float32)
    n=max(1, next(j for j in range(1,8) if 111**j>=count))
    digits=[]
    hi=None
    shape=None
    for j in range(n):
        raw=((ids//111**j)%111+16).to(torch.uint8).contiguous()
        peak=raw.view(torch.float8_e4m3fn).float()*6
        sample=peak[:,None].expand(-1,16).clone()
        sample[:,1::2]*=-.5
        q,b=nv.quant(sample.reshape(m,k).bfloat16().contiguous(),s)
        if q.shape!=(m,k//2) or b.numel()!=count:raise ValueError('Unexpected aligned native pack shape')
        if j==0:
            vals=q[:,::8]
            high=float((vals==0x7d).float().mean())
            low=float((vals==0xd7).float().mean())
            if max(high,low)<.99:raise ValueError(f'Native E2M1 marker mismatch hi={high:.4f} lo={low:.4f}')
            hi=high>low
            shape=tuple(b.shape)
        digits.append(b.view(torch.uint8).reshape(-1).clone())
        del sample,q,b
    mapping=marker_map(digits,count)
    row=torch.arange(m,device=device)[:,None]
    col=torch.arange(g,device=device)[None,:]
    standard=bool(torch.equal(mapping.reshape(m,g),blocked_offset(row,col,g).int()))
    return dict(mapping=mapping,hi=hi,standard=standard,shape=shape,marker_digits=n)


def reference_codes(x,s,b,layout):
    """Independent tensor reference using the *actual* native scale bytes."""
    m,k=x.shape
    if layout['standard']:
        r=torch.arange(m,device=x.device)[:,None]
        g=torch.arange(k//16,device=x.device)[None,:]
        mapping=blocked_offset(r,g,k//16).reshape(-1)
    else:mapping=layout['mapping'].long()
    scales=b.float().reshape(-1)[mapping].reshape(m,k//16,1)*s
    ratio=(x.float().reshape(m,k//16,16)/torch.where(scales>0,scales,1.)).flatten(1)
    ratio=torch.where(scales.expand(m,k//16,16).reshape(m,k)>0,ratio,0.)
    a=ratio.abs()
    code=sum((t.to(torch.int32) for t in (a>.25,a>=.75,a>1.25,a>=1.75,a>2.5,a>=3.5,a>5.)))
    code=(code|((ratio<0).int()*8)).byte()
    ev,od=code[:,0::2],code[:,1::2]
    return ((ev<<4)|od) if layout['hi'] else ((od<<4)|ev)

def torch_codec(x,s,kind,shift,scale,hi,mapping=None):
    """Alternative pure-tensor implementation; compile only in child worker."""
    y=preprocess(x,kind,shift,scale).float()
    m,k=y.shape
    g=k//16
    a=y.reshape(m,g,16)
    sc=((a.abs().amax(-1)/6.)/s).clamp(0.,448.).to(torch.float8_e4m3fn)
    den=sc.float().unsqueeze(-1)*s
    v=(a/torch.where(den>0,den,1.)).reshape(m,k)
    v=torch.where((den>0).expand(m,g,16).reshape(m,k),v,0.)
    r=v.abs()
    c=sum(t.int() for t in (r>.25,r>=.75,r>1.25,r>=1.75,r>2.5,r>=3.5,r>5.))
    c=(c|((v<0).int()*8)).byte()
    even,odd=c[:,::2],c[:,1::2]
    q=((even<<4)|odd) if hi else ((odd<<4)|even)
    raw=sc.view(torch.uint8)
    if mapping is None:
        b=raw.reshape(m//128,4,32,g//4,4).permute(0,3,2,1,4).contiguous().reshape(m,g)
    else:b=torch.zeros(m*g,dtype=torch.uint8,device=x.device).scatter(0,mapping.long(),raw.flatten()).reshape(m,g)
    return q.contiguous(),b.view(torch.float8_e4m3fn)

def element_markers(nv,m,k,device,layout):
    # Different values in every lane, block, and row. Constant alternating
    # markers from v0.5.3 could not expose within-block permutations.
    levels=torch.tensor([.5,1.,1.5,2.,3.,4.,-0.5,-1.,-1.5,-2.,-3.,-4.,0.,6.,-6.,2.],device=device)
    row=torch.arange(m,device=device)[:,None,None]
    group=torch.arange(k//16,device=device)[None,:,None]
    lane=torch.arange(16,device=device)[None,None,:]
    x=levels[(lane+row+group)%16].reshape(m,k).bfloat16().contiguous()
    s=torch.ones((),device=device)
    q,b=nv.quant(x,s)
    ref=reference_codes(x,s,b,layout)
    return dict(native_reference_equal=float((q==ref).float().mean()),native_prefix=q[:2,:16].cpu().tolist(),reference_prefix=ref[:2,:16].cpu().tolist())

def relative(a,b):
    a=a.float()
    b=b.float()
    return float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8))


class FusedPack:
    def __init__(self,nv,plan,mode):
        self.nv=nv
        self.plan=plan
        self.mode=mode
        self.kernel=build_kernel()
        self.pending=None
        self.validated={}
        self.calls=0
        self.layouts={}
        self.choices={}
        self.verified_more=set()
        self.torch_kernels={}
    def run_linear(self,fn,x,kind,shift=None,scale=None):
        if kind not in self.mode:return fn(preprocess(x,kind,shift,scale))
        if self.pending is not None:raise RuntimeError('Nested fused FP4 preprocessing')
        self.pending=(kind,shift,scale)
        try:
            out=fn(x)
            if self.pending is not None:raise RuntimeError('Fused pack not consumed')
            return out
        finally:self.pending=None
    def launch(self,x,s,kind,shift,scale,layout,hi,ptx,warps,path=0):
        if path==4:
            key=(kind,hi,layout['standard'])
            if key not in self.torch_kernels:
                def fn(a,b,c,d,mp):return torch_codec(a,b,kind,c,d,hi,None if layout['standard'] else mp)
                self.torch_kernels[key]=torch.compile(fn,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
            return self.torch_kernels[key](x,s,shift,scale,layout['mapping'])
        import triton
        m,k=x.shape
        q=torch.empty((m,k//2),device=x.device,dtype=torch.uint8)
        b=torch.empty(layout['shape'],device=x.device,dtype=torch.float8_e4m3fn)
        self.kernel[(m,)](x,s,shift if shift is not None else s,scale if scale is not None else s,q,b,layout['mapping'],k,m,triton.next_power_of_2(k),{'norm':0,'gelu':1,'identity':2}[kind],hi,not layout['standard'],ptx,path,num_warps=warps)
        return q,b
    def compare(self,q,b,rq,rb,s):
        expected=self.nv.unpack((rq,s,rb))
        actual=self.nv.unpack((q,s,b))
        return dict(relative_rmse=relative(actual,expected),finite=bool(torch.isfinite(actual).all()),packed_equal_fraction=float((q==rq).float().mean()),scale_equal_fraction=float((b.view(torch.uint8)==rb.view(torch.uint8)).float().mean()),codes_only_rmse=relative(self.nv.unpack((q,s,rb)),expected),scales_only_rmse=relative(self.nv.unpack((rq,s,b)),expected))
    def choose(self,x,s,kind,shift,scale,key):
        import statistics
        m,k=x.shape
        shape=(m,k)
        if shape not in self.layouts:
            try:layout=detect_layout(self.nv,m,k,x.device)
            except Exception as e:
                # Documented standard layout fallback is only a hypothesis;
                # independent identity and fused parity still must pass.
                print('FP4_LAYOUT_PROBE '+str(e)[:400],flush=True)
                layout=dict(mapping=s,hi=True,standard=True,shape=(m,k//16),marker_digits=0,marker_error=str(e)[:200])
            self.layouts[shape]=layout
        layout=self.layouts[shape]
        y=preprocess(x,kind,shift,scale).contiguous()
        rq,rb=self.nv.quant(y,s)
        diag=dict(layout={a:b for a,b in layout.items() if a!='mapping'},attempts=[])
        valid=[]
        try:
            independent=reference_codes(y,s,rb,layout)
            diag['independent_reference']=self.compare(independent,rb,rq,rb,s)
            diag['markers']=element_markers(self.nv,m,k,x.device,layout)
            diag['native_prefix']=rq[:2,:16].cpu().tolist()
            diag['reference_prefix']=independent[:2,:16].cpu().tolist()
            diag['native_input_relative_rmse']=relative(self.nv.unpack((rq,s,rb)),y)
            diag['input_prefix']=y[:1,:16].float().cpu().tolist()
            diag['tensor_scale']=float(s)
        except Exception as e:diag['reference_error']=str(e)[:200]
        print('FP4_CODEC_DIAGNOSTIC '+json.dumps(dict(key=key,reference=diag)),flush=True)
        if tuple(rb.shape)!=tuple(layout['shape']):raise RuntimeError('Native FP4 scale shape mismatch')
        for hi in (layout['hi'],not layout['hi']):
            for path,ptx in ((2,False),(1,False),(3,False),(2,True),(4,False),(0,True),(0,False)):
                warps=8 if k>4096 else 4
                attempt=dict(hi_first=hi,ptx=ptx,warps=warps,path=path)
                try:
                    iq,ib=self.launch(y,s,'identity',None,None,layout,hi,ptx,warps,path)
                    a=self.compare(iq,ib,rq,rb,s)
                    attempt['identity']=a
                    attempt['code_prefix']=iq[:2,:16].cpu().tolist()
                    del iq,ib
                    if not a['finite'] or a['relative_rmse']>.04:raise ValueError('Codec mismatch, independent of normalization/GELU')
                    q,b=self.launch(x,s,kind,shift,scale,layout,hi,ptx,warps,path)
                    a=self.compare(q,b,rq,rb,s)
                    attempt['fused']=a
                    del q,b
                    if not a['finite'] or a['relative_rmse']>.04:raise ValueError('Preprocessing mismatch after codec passed')
                    times=[]
                    for _ in range(3):
                        start=torch.cuda.Event(enable_timing=True)
                        end=torch.cuda.Event(enable_timing=True)
                        start.record()
                        q,b=self.launch(x,s,kind,shift,scale,layout,hi,ptx,warps,path)
                        end.record()
                        end.synchronize()
                        times.append(start.elapsed_time(end))
                        del q,b
                    attempt['median_ms']=statistics.median(times)
                    valid.append((attempt['median_ms'],hi,ptx,warps,path))
                except Exception as e:attempt['error']=f'{type(e).__name__}: {str(e)[:220]}'
                diag['attempts'].append(attempt)
                print('FP4_CODEC_DIAGNOSTIC '+json.dumps(dict(key=key,attempt=attempt)),flush=True)
                if len(valid)>=2:break
            if valid:break
        if not valid:
            print('FP4_CODEC_DIAGNOSTIC '+json.dumps(diag),flush=True)
            raise RuntimeError(f'FP4 codec/preprocess validation failed {key}; see FP4_CODEC_DIAGNOSTIC')
        _,hi,ptx,warps,path=min(valid)
        self.choices[key]=(hi,ptx,warps,path)
        diag['selected']=dict(hi_first=hi,ptx=ptx,warps=warps,path=path)
        self.validated[key]=diag
        print('FP4_CODEC_SELECTED '+key+' '+json.dumps(diag['selected']),flush=True)
    def pack(self,x,ordinary):
        if self.pending is None:return ordinary(x)
        kind,shift,scale=self.pending
        self.pending=None
        if shift is not None:
            shift=shift.reshape(-1)
            scale=scale.reshape(-1)
        if self.plan.calibrating:return ordinary(preprocess(x,kind,shift,scale))
        m,k=x.shape
        if m%128 or k%64 or not x.is_contiguous():raise RuntimeError('Unsupported fused packing alignment')
        s=self.plan.scale(x)
        key=f'{kind}:{m}x{k}'
        first=key not in self.choices
        if first:self.choose(x,s,kind,shift,scale,key)
        q,b=self.launch(x,s,kind,shift,scale,self.layouts[(m,k)],*self.choices[key])
        self.calls+=1
        if not first and key not in self.verified_more:
            # Second real invocation has a different block's activations/scales.
            # This is still in the eager preflight, not CUDA Graph capture.
            rq,rb=self.nv.quant(preprocess(x,kind,shift,scale).contiguous(),s)
            stats=self.compare(q,b,rq,rb,s)
            self.validated[key]['second_real_invocation']=stats
            if not stats['finite'] or stats['relative_rmse']>.04:
                print('FP4_CODEC_DIAGNOSTIC '+json.dumps(dict(key=key,second_real_invocation=stats)),flush=True)
                raise RuntimeError('Fused FP4 second invocation mismatch '+key)
            self.verified_more.add(key)
        return q,s,b
    def telemetry(self):return dict(mode=list(self.mode),validation=self.validated,host_fused_pack_calls=self.calls,note='Native FP4 GEMM unchanged. Codec and preprocessing parity are separate hard implementation gates; visual metrics remain advisory.')
