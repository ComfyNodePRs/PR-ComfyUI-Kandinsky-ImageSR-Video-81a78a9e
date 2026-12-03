"""Pinned, wheel-only private overlays. Never invoke pip or modify shared packages."""
import hashlib,json,os,shutil,stat,sys,tempfile,urllib.request,urllib.parse,zipfile
from pathlib import Path,PurePosixPath

BUNDLES={
 'rtx-cu130': [
 ('tensorrt-rtx-cu13-bindings','1.7.1.116','tensorrt_rtx_cu13_bindings-1.7.1.116-cp313-none-win_amd64.whl','b6f7574b8f6063980d6d03f29d032f717dd1cfb4aa17b35e9dfa9874e46281c8'),
 ('tensorrt-rtx-cu13-libs','1.7.1.116','tensorrt_rtx_cu13_libs-1.7.1.116-py3-none-win_amd64.whl','3f0bc38ffe0b755e9de672da7b9ed3c05ddfd2538160c36af2a1e0994508c940')],
 'onnx-cp313': [
 ('onnx','1.20.1','onnx-1.20.1-cp312-abi3-win_amd64.whl','9fe7f9a633979d50984b94bda8ceb7807403f59a341d09d19342dc544d0ca1d5'),
 ('protobuf','6.33.5','protobuf-6.33.5-cp310-abi3-win_amd64.whl','3093804752167bcab3998bec9f1048baae6e29505adaf1afd14a37bddede533c'),
 ('ml-dtypes','0.5.4','ml_dtypes-0.5.4-cp313-cp313-win_amd64.whl','f21c9219ef48ca5ee78402d5cc831bd58ea27ce89beda894428bc67a52da5328')]
}
MARKER='_kandinsky_private_manifest.json'

def manifest(kind):return {'schema':1,'wheels':[list(x) for x in BUNDLES[kind]]}
def target(user,kind):
    key=hashlib.sha256(json.dumps(manifest(kind),sort_keys=True).encode()).hexdigest()[:16]
    return Path(user)/'kandinsky_private_runtime'/(kind+'-'+key)
def ready(user,kind):
    p=target(user,kind)
    try:
        if json.loads((p/MARKER).read_text())==manifest(kind):return p.resolve()
    except (OSError,ValueError):pass
    return None

def extract(archive,site):
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist())>1024**3:raise ValueError('Wheel expansion exceeds 1 GiB')
        for i in z.infolist():
            p=PurePosixPath(i.filename)
            if p.is_absolute() or '..' in p.parts or any(':' in a or '\\' in a for a in p.parts) or stat.S_ISLNK(i.external_attr>>16):raise ValueError('Unsafe wheel member')
            if i.is_dir():continue
            parts=p.parts
            if parts[0].endswith('.data'):
                if len(parts)<3 or parts[1] not in ('purelib','platlib'):continue
                parts=parts[2:]
            if parts[-1].lower().endswith('.pth') or parts[-1].lower() in ('sitecustomize.py','usercustomize.py'):raise ValueError('Executable path hook refused')
            dest=site.joinpath(*parts)
            dest.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as f,dest.open('xb') as g:shutil.copyfileobj(f,g)

def download(spec,path,interrupt):
    name,version,filename,sha=spec
    with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=20) as f:
        data=json.loads(f.read(4*1024**2))
    items=[x for x in data['urls'] if x['filename']==filename and not x.get('yanked') and x['digests']['sha256']==sha]
    if len(items)!=1:raise RuntimeError('Pinned PyPI wheel unavailable: '+filename)
    url=items[0]['url']
    size=items[0]['size']
    u=urllib.parse.urlparse(url)
    if u.scheme!='https' or u.hostname!='files.pythonhosted.org' or not 0<size<=256*1024**2:raise RuntimeError('Untrusted wheel URL/size')
    h=hashlib.sha256()
    n=0
    with urllib.request.urlopen(url,timeout=20) as f,path.open('xb') as g:
        if urllib.parse.urlparse(f.geturl()).hostname!='files.pythonhosted.org':raise RuntimeError('Untrusted redirect')
        while True:
            interrupt()
            b=f.read(1024**2)
            if not b:break
            n+=len(b)
            if n>size:raise ValueError('Wheel exceeds declared size')
            h.update(b)
            g.write(b)
    if n!=size or h.hexdigest()!=sha:raise ValueError('Wheel hash/size mismatch')

def install(user,kind,allowed,interrupt=lambda:None,log=print):
    cached=ready(user,kind)
    if cached:return cached
    if not allowed:raise RuntimeError('Private download not authorized: '+kind)
    dest=target(user,kind)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise RuntimeError('Incomplete private cache; remove only '+str(dest))
    with tempfile.TemporaryDirectory(prefix='stage-',dir=dest.parent) as temp:
        temp=Path(temp)
        site=temp/'site'
        site.mkdir()
        for spec in BUNDLES[kind]:
            log('Private download: '+spec[2])
            wheel=temp/spec[2]
            download(spec,wheel,interrupt)
            extract(wheel,site)
            wheel.unlink()
        (site/MARKER).write_text(json.dumps(manifest(kind),sort_keys=True))
        try:site.rename(dest)
        except OSError:
            if not ready(user,kind):raise
    return dest.resolve()

def run_process(cmd,env,interrupt,log,timeout):
    """Log live output without pipe deadlock; kill descendants on cancellation."""
    import subprocess,time,threading,queue,signal
    kwargs={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
    proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',**kwargs)
    messages=queue.Queue()
    tail=[]
    def read():
        for line in proc.stdout:messages.put(line.rstrip())
    reader=threading.Thread(target=read,daemon=True)
    reader.start()
    tick=time.monotonic()
    heartbeat=tick
    def drain():
        while True:
            try:line=messages.get_nowait()
            except queue.Empty:break
            tail.append(line)
            del tail[:-30]
            log(line)
    try:
        while proc.poll() is None:
            interrupt()
            drain()
            now=time.monotonic()
            if now-heartbeat>=20:
                log(f'Isolated setup still running ({now-tick:.0f}s elapsed)')
                heartbeat=now
            if now-tick>timeout:raise TimeoutError('Isolated qualification timed out')
            time.sleep(.2)
        reader.join(timeout=2)
        drain()
        if proc.returncode:raise RuntimeError('Isolated child failed: '+ '\n'.join(tail)[-4000:])
    except BaseException:
        if proc.poll() is None:
            try:
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=15,check=False)
                else:os.killpg(proc.pid,signal.SIGKILL)
            except (OSError,subprocess.TimeoutExpired):pass
            if proc.poll() is None:proc.kill()
            proc.wait()
        raise
    finally:proc.stdout.close()

def probe_onnx(site,interrupt):
    # Run both ONNX import and the actual legacy torch export API in a disposable process.
    script='''import sys,io
if sys.argv[1]:sys.path.insert(0,sys.argv[1])
import torch,onnx
from pathlib import Path
if sys.argv[1]:Path(onnx.__file__).resolve().relative_to(Path(sys.argv[1]).resolve())
b=io.BytesIO();torch.onnx.export(torch.nn.Identity(),(torch.ones(1,2),),b,opset_version=19,dynamo=False);onnx.checker.check_model(onnx.load_model_from_string(b.getvalue()))
'''
    try:
        run_process([sys.executable,'-B','-c',script,str(site or '')],os.environ.copy(),interrupt,lambda _:None,90)
        return True
    except (RuntimeError,OSError,TimeoutError):return False
