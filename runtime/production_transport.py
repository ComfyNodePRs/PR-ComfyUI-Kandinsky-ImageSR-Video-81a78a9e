"""Exact float32 shared output; Windows named pagefile mapping, POSIX unlinked mmap.
The tensor retains the mmap buffer owner, so downstream views survive worker exit.
No explicit close while a returned tensor (or view) owns the mapping.
"""
import mmap, os, math, uuid, time
from pathlib import Path
import torch
import numpy as np


def create(root, shape):
    shape=tuple(map(int,shape))
    size=math.prod(shape)*4
    if len(shape)!=4 or min(shape)<=0 or shape[-1]!=3:raise ValueError('Invalid output mapping shape')
    name='kandinsky-'+uuid.uuid4().hex
    if os.name=='nt':
        mapping=mmap.mmap(-1,size,tagname=name,access=mmap.ACCESS_WRITE)
        desc=dict(kind='named',name=name,shape=list(shape),size=size)
    else:
        path=Path(root)/(name+'.map')
        with path.open('xb+') as f:
            f.truncate(size)
            mapping=mmap.mmap(f.fileno(),size,access=mmap.ACCESS_WRITE)
        desc=dict(kind='file',name=path.name,shape=list(shape),size=size)
    try:
        from .production_diagnostics import track_mapping
    except ImportError:
        from production_diagnostics import track_mapping
    track_mapping(mapping,desc['name'],size)
    return torch.frombuffer(mapping,dtype=torch.float32).reshape(shape),desc


def attach(root,desc,shape):
    shape=tuple(shape)
    size=math.prod(shape)*4
    if tuple(desc['shape'])!=shape or desc['size']!=size or size<=0:raise ValueError('Mapping size mismatch')
    name=desc['name']
    if not isinstance(name,str) or not name.startswith('kandinsky-') or Path(name).name!=name:raise ValueError('Invalid mapping name')
    if os.name=='nt' and desc['kind']=='named':
        mapping=mmap.mmap(-1,size,tagname=name,access=mmap.ACCESS_WRITE)
    elif os.name!='nt' and desc['kind']=='file':
        with (Path(root)/name).open('r+b') as f:
            if os.fstat(f.fileno()).st_size!=size:raise ValueError('Mapping file size mismatch')
            mapping=mmap.mmap(f.fileno(),size,access=mmap.ACCESS_WRITE)
    else:raise ValueError('Unsupported mapping transport')
    return torch.frombuffer(mapping,dtype=torch.float32).reshape(shape)


def release_name(root,desc):
    if desc and desc['kind']=='file':(Path(root)/desc['name']).unlink(missing_ok=True)


class FrameSink:
    def __init__(self,tensor):
        self.tensor=tensor
        self.array=tensor.numpy()
        self.count=0
        self.copy_s=0.
    def __call__(self,i,y):
        if i!=self.count or i>=len(self.tensor) or y.dtype!=torch.float32 or y.device.type!='cpu' or tuple(y.shape)!=tuple(self.tensor[i:i+1].shape):raise RuntimeError('Invalid shared output frame')
        start=time.perf_counter()
        np.copyto(self.array[i:i+1],y.detach().numpy(),casting="no")
        self.copy_s+=time.perf_counter()-start
        self.count+=1
