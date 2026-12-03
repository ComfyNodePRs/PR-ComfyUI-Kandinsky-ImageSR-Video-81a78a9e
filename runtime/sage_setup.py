"""Opt-in benchmark-only wheel provisioning. Never change global site-packages.
Pinned release assets and SHA256; wheel extraction restricted to importable files.
"""
import hashlib, json, os, platform, shutil, stat, sys, tempfile, urllib.request, zipfile
from pathlib import Path, PurePosixPath

WHEELS = {
    'sage2': ('https://github.com/woct0rdho/SageAttention/releases/download/v2.2.0-windows.post6/sageattention-2.2.0%2Bcu130torch2.10.0andhigher.post6-cp310-abi3-win_amd64.whl', '1635283f5c01ec3cda58a784d0d7eabbcaffaf9511d1b263db4750e1ed7958bb'),
    'sage3': ('https://github.com/Comfy-Org/wheels/releases/download/sageattn3-latest/sageattn3-1.0.0%2Bcu130torch2.10-cp313-cp313-win_amd64.whl', 'a4e5d6051490bd1bc5af81701c2beb6e0eedfc2b85ddd57c7e201513982e5272'),
}
FAMILIES={'sage3':('sage3','sage3-basic'), 'sage2':('sage-fp8','sage-auto','sage-fp16')}

def matches(torch_version,cuda,py,system,machine,cc):
    return (system=='Windows' and machine.lower() in ('amd64','x86_64') and tuple(py[:2])==(3,13)
            and torch_version.split('+')[0]=='2.10.0' and cuda=='13.0' and tuple(cc)==(12,0))

def extract_wheel(archive,target):
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist())>250*1024**2:raise ValueError('Wheel expansion limit')
        for i in z.infolist():
            p=PurePosixPath(i.filename)
            if p.is_absolute() or '..' in p.parts or any(':' in a or '\\' in a for a in p.parts) or stat.S_ISLNK(i.external_attr>>16):raise ValueError('Unsafe wheel member')
            if i.is_dir():continue
            parts=p.parts
            if parts[0].endswith('.data'):
                if len(parts)<3 or parts[1] not in ('purelib','platlib'):continue
                parts=parts[2:]
            if parts[-1].endswith('.pth'):raise ValueError('Unexpected executable .pth')
            dest=target.joinpath(*parts)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as f,dest.open('wb') as g:shutil.copyfileobj(f,g)

def install(family,root,device):
    import torch
    if not matches(torch.__version__,torch.version.cuda,sys.version_info,platform.system(),platform.machine(),torch.cuda.get_device_capability(device)):
        raise RuntimeError('No pinned wheel matches live environment; refusing shared dependency changes')
    url,sha=WHEELS[family]
    root=Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    target=root/(family+'-'+sha[:16])
    marker=target/'_kandinsky_wheel_sha256.txt'
    if marker.is_file() and marker.read_text().strip()==sha:return dict(status='ok',site=str(target),cached=True,sha256=sha,url=url)
    with tempfile.TemporaryDirectory(prefix='sage-wheel-',dir=root) as tmp:
        tmp=Path(tmp)
        wheel=tmp/'wheel.whl'
        h=hashlib.sha256()
        size=0
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Kandinsky-ImageSR-Video/0.5.4'}),timeout=15) as f,wheel.open('wb') as g:
            while True:
                b=f.read(1024*1024)
                if not b:break
                size+=len(b)
                if size>64*1024**2:raise ValueError('Wheel download size limit')
                h.update(b)
                g.write(b)
        if h.hexdigest()!=sha:raise ValueError('Wheel SHA256 mismatch; refusing installation')
        staged=tmp/'site'
        staged.mkdir()
        extract_wheel(wheel,staged)
        (staged/marker.name).write_text(sha)
        if target.exists():raise RuntimeError('Unvalidated cache directory exists; refusing overwrite')
        staged.rename(target)
    return dict(status='ok',site=str(target),cached=False,sha256=sha,url=url)

def activate(site):
    if site:
        p=Path(site).resolve()
        if not (p/'_kandinsky_wheel_sha256.txt').is_file():raise RuntimeError('Unvalidated private SageAttention site')
        # Do not silently reuse a different already-imported Sage3 in the worker.
        # Sage2 has a separate namespace and is left alone.
        if p.name.startswith('sage3-'):
            for name,mod in tuple(sys.modules.items()):
                if name.split('.')[0] not in ('sageattn3','sageattention3'):continue
                origin=getattr(mod,'__file__',None)
                try:Path(origin).resolve().relative_to(p)
                except (TypeError,ValueError,OSError):raise RuntimeError('Competing Sage3 module in private worker: '+name)
        sys.path.insert(0,str(p))

def replay_metrics(out,ref,previous=None):
    import torch
    a,b=out.float(),ref.float()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:return dict(finite=False,match=False)
    err=float((a-b).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8))
    change=None if previous is None else float((b-previous.float()).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8))
    stale=None if previous is None else float((a-previous.float()).square().mean().sqrt()/b.square().mean().sqrt().clamp_min(1e-8))
    # Implementation/capture parity, not a visual quality threshold. Require fresh
    # data and error far smaller than the actual input-dependent output change.
    match=err<=.015 and (change is None or (change>.05 and stale>change*.5))
    return dict(finite=True,match=match,relative_rmse=err,max_abs=float((a-b).abs().max()),reference_change=change,distance_from_previous=stale)

def probe(mode,site,device,tokens,heads,capture='graph'):
    import torch,statistics
    activate(site)
    from sage_backend import SageBackend
    s=SageBackend(mode)
    with torch.inference_mode():
        q,k,v=(torch.randn((1,int(tokens),int(heads),128),device=device,dtype=torch.bfloat16) for _ in range(3))
        y=s(q,k,v)
        torch.cuda.synchronize(device)
        if not bool(torch.isfinite(y).all()):raise RuntimeError('Sage eager nonfinite')
        base=y.clone()
        fresh=[]
        for step in range(2):
            for a in (q,k,v):a.copy_(torch.randn_like(a)*(1.+step*.5))
            z=s.execute(q,k,v)
            torch.cuda.synchronize(device)
            if not bool(torch.isfinite(z).all()) or torch.equal(z,base):raise RuntimeError('Sage eager stale/nonfinite output')
            fresh.append(float((z.float()-base.float()).square().mean().sqrt()))
            base=z.clone()
        module=sys.modules.get(s.fn.__module__)
        result=dict(status='ok',mode=mode,site=site,api=s.origin,module_path=str(getattr(module,'__file__','')),telemetry=s.telemetry(),eager_validated=True,eager_changes=fresh,graph_validated=False)
        if capture=='eager':return result
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):s.execute(q,k,v)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        graph=torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph,stream=stream):out=s.execute(q,k,v)
            rows=[]
            previous=None
            for step in range(4):
                if step:
                    for a in (q,k,v):a.copy_(torch.randn_like(a)*(1.+step*.25))
                graph.replay()
                torch.cuda.synchronize(device)
                actual=out.clone()
                ref=s.execute(q,k,v).clone()
                torch.cuda.synchronize(device)
                rows.append(replay_metrics(actual,ref,previous))
                previous=ref
            result.update(graph_checks=rows,graph_validated=all(r['match'] for r in rows))
        finally:
            graph.reset()
            torch.cuda.synchronize(device)
        return result

def prepare(child,root,device,tokens,heads,budget,interrupt=None,*,families=('sage2','sage3')):
    """Each mode/provisioning attempt in an independently bounded worker."""
    import time
    end=time.monotonic()+max(0,budget)
    results={'attempts':[],'ready':{},'policy':'private pinned wheels, no shared writes'}
    def attempt(action,*args,limit):
        if interrupt:interrupt()
        remaining=end-time.monotonic()
        if remaining<3:return {'ok':False,'reason':'setup budget exhausted'}
        try:r=child(action,*args,timeout=min(limit,remaining))
        except (OSError,TimeoutError) as e:r={'ok':False,'error':str(e)}
        results['attempts'].append(dict(action=action,args=list(map(str,args)),result=r))
        return r
    results['ready_eager']={}
    for family in families:
        modes=FAMILIES[family]
        first=modes[0]
        site=''
        r=attempt('sage-probe',first,'',tokens,heads,limit=25)
        if not r.get('ok'):
            ins=attempt('sage-install',family,root,limit=40)
            if ins.get('ok'):
                site=ins['site']
                r=attempt('sage-probe',first,site,tokens,heads,limit=40)
        def record(mode,r):
            if r.get('ok') and r.get('graph_validated',True):
                results['ready'][mode]=site
                if family=='sage3' and r.get('eager_validated'):results['ready_eager'][mode]=site
            elif r.get('eager_validated'):results['ready_eager'][mode]=site
            elif family=='sage3':
                e=attempt('sage-probe',mode,site,tokens,heads,'eager',limit=15)
                if e.get('ok') and e.get('eager_validated'):results['ready_eager'][mode]=site
        record(first,r)
        for mode in modes[1:]:record(mode,attempt('sage-probe',mode,site,tokens,heads,limit=20))
        # Test FP16 boundary only if real Sage3 graph did not pass; do not rerun
        # successful Sage2 modes or consume setup budget on incompatible imports.
        if family=='sage3' and results['ready_eager'] and not any(m.startswith('sage3') for m in results['ready']):
            for mode in ('sage3-half','sage3-basic-half'):
                record(mode,attempt('sage-probe',mode,site,tokens,heads,limit=20))
    return results
