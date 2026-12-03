"""Disposable native correctness check on an actual VAE Conv and activation crop."""
import tempfile
from pathlib import Path
import torch
from fp8_vae import qdq_convs,scale_for,fp8_round
from native_probe import timed,compare

def run(device,trt,logger,sample_path):
    from rtx_worker import make_engine
    data=torch.load(sample_path,map_location='cpu',weights_only=True)
    x=data['input'].to(device)
    w=data['weight'].to(device)
    bias=None if data['bias'] is None else data['bias'].to(device)
    m=torch.nn.Conv2d(w.shape[1],w.shape[0],w.shape[-2:],stride=data['stride'],padding=data['padding'],dilation=data['dilation'],groups=data['groups'],bias=bias is not None,device=device,dtype=torch.float16).eval()
    with torch.inference_mode():
        m.weight.copy_(w)
        if bias is not None:m.bias.copy_(bias)
        ref=m(x)
        peak=float(data['peak'])
        row=dict(status='ok',layer=data['name'],shape=list(x.shape),weight_shape=list(w.shape),variants={})
        with tempfile.TemporaryDirectory(prefix='kandinsky-fp8-conv-') as td:
            for rep in ('dense','legacy','packed','packed-channel'):
                result={}
                row['variants'][rep]=result
                try:
                    path=Path(td)/(rep+'.onnx')
                    torch.onnx.export(m,(x,),str(path),input_names=['input'],output_names=['output'],opset_version=19,dynamo=False)
                    expected=ref
                    if rep!='dense':
                        # Single module exporter uses "weight" initializer.
                        result['qdq']=qdq_convs(path,{'weight':peak},policy='all',representation=rep)
                        a=scale_for(peak,1.25,power2=rep!='legacy')
                        s=scale_for(float(w.abs().amax()),power2=rep!='legacy')
                        if rep=='packed-channel':s=torch.tensor([scale_for(v) for v in w.float().abs().flatten(1).amax(1).cpu().tolist()],device=device).reshape(-1,1,1,1)
                        expected=torch.nn.functional.conv2d(fp8_round(x,a)[1].float(),fp8_round(w,s)[1].float(),None if bias is None else bias.float(),m.stride,m.padding,m.dilation,m.groups).half()
                    blob=make_engine(trt,logger,path,1024**3)
                    rt=trt.Runtime(logger)
                    engine=rt.deserialize_cuda_engine(blob)
                    ctx=engine.create_execution_context()
                    out=torch.empty_like(ref)
                    for name,t in [('input',x),('output',out)]:
                        if engine.get_tensor_dtype(name)!=trt.DataType.HALF or tuple(ctx.get_tensor_shape(name))!=tuple(t.shape) or not ctx.set_tensor_address(name,t.data_ptr()):raise RuntimeError('Conv binding mismatch')
                    stream=torch.cuda.current_stream(device)
                    def execute():
                        if not ctx.execute_async_v3(stream.cuda_stream):raise RuntimeError('Conv enqueue failed')
                    execute()
                    stream.synchronize()
                    result.update(status='ok',vs_independent_qdq=compare(torch,expected,out),vs_dense=compare(torch,ref,out),emulated_vs_dense=compare(torch,ref,expected),timing=timed(torch,execute,device))
                    ins=engine.create_engine_inspector()
                    ins.execution_context=ctx
                    result['inspector']=ins.get_engine_information(trt.LayerInformationFormat.JSON)[:10000]
                except Exception as e:result.update(status='failed',error=f'{type(e).__name__}: {str(e)[:1000]}')
                finally:ctx=engine=rt=blob=None
        return row
