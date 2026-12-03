"""Inference-only attention variants and exact pruned linear arithmetic ledger."""
import torch
import torch.nn.functional as F

ATTENTION_MODES = ('full','kv2','local8')

def attention(q,k,v,hw,mode,global_block=False):
    # q/k/v [B,L,H,D], spatial order verified by upstream patch reshape.
    b,l,h,d=q.shape
    y,x=hw
    if l!=y*x or k.shape!=q.shape or v.shape!=q.shape:raise ValueError('Unexpected attention geometry')
    def sd(a,b,c):return F.scaled_dot_product_attention(a.transpose(1,2),b.transpose(1,2),c.transpose(1,2),scale=d**-.5).transpose(1,2)
    if mode=='full' or global_block:return sd(q,k,v)
    if mode=='kv2':
        # Retain actual RoPE-positioned K/V samples, not interpolated keys. All queries remain.
        def thin(t):return t.reshape(b,y,x,h,d)[:,::2,::2].reshape(b,-1,h,d).contiguous()
        return sd(q,thin(k),thin(v))
    if mode=='local8':
        if y%8 or x%8:raise ValueError('Local attention requires 8-aligned token grid')
        def pack(t):return t.reshape(b,y//8,8,x//8,8,h,d).permute(0,1,3,2,4,5,6).reshape(-1,64,h,d).contiguous()
        o=sd(pack(q),pack(k),pack(v))
        return o.reshape(b,y//8,x//8,8,8,h,d).permute(0,1,3,2,4,5,6).reshape(b,l,h,d)
    raise ValueError(mode)

def arithmetic_budget(core,hw,tiles=12,mode='full'):
    y,x=hw
    l=y*x
    linear=0
    att=0
    rows=[]
    for i,b in enumerate(core.visual_transformer_blocks):
        a=b.self_attention
        ff=b.feed_forward
        w=sum(m.in_features*m.out_features for m in (a.to_query,a.to_key,a.to_value,a.out_layer,ff.in_layer,ff.out_layer))
        linear+=w
        keys=l if mode=='full' or i%5==0 else ((y+1)//2)*((x+1)//2) if mode=='kv2' else 64
        # QK and AV, two FLOPs/FMA. Softmax, norm, activations and VAE excluded.
        ops=4*l*keys*a.heads*a.head_dim
        att+=ops
        rows.append(dict(block=i,linear_weight_elements=w,queries=l,keys_per_query=keys,attention_flops=ops))
    lin=2*l*linear*tiles
    return dict(token_hw=list(hw),tokens_per_tile=l,tiles=tiles,mode=mode,block_linear_weight_elements=linear,linear_flops_frame=lin,attention_matmul_flops_frame=att*tiles,linear_tops_at_3fps=lin*3/1e12,attention_tops_at_3fps=att*tiles*3/1e12,rows=rows,note='Exact logical block matmul FLOPs, FMA=2; excludes padding, embedding/output, quantization, VAE, nonlinear math and memory traffic. Precision-specific peak cannot be summed across shared resources.')
