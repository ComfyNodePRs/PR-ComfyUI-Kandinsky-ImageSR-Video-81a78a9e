"""Private stdin-driven native worker. EOF/idle expiry releases GPU residency."""
import json, queue, sys, threading, os, time, faulthandler
from pathlib import Path
# Embedded Python ._pth / isolated mode does not guarantee script-directory imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
def stage(message):
    print('KANDINSKY_WORKER_STAGE '+message,flush=True)

if __name__=='__main__':
    faulthandler.enable()
    faulthandler.dump_traceback_later(60,repeat=True)
    stage('Importing PyTorch')
import torch
if __name__=='__main__':stage('Importing native renderer')
from native_video import session
from rtx_runtime import runtime_scope

def main():
    stage('Reading worker profile')
    device,root,idle=sys.argv[1:]
    root=Path(root)
    p=json.loads((root/'profile.json').read_text())
    cfg=p['config']
    commands=queue.Queue()
    worker=None
    def receive():
        for line in sys.stdin:commands.put(line.strip())
        commands.put(None)
    threading.Thread(target=receive,daemon=True).start()
    stage('Opening isolated runtime and CUDA device')
    with runtime_scope(p['site']),torch.cuda.device(device):
        stage('Waiting for first frame batch')
        try:
            n=0
            sink=None
            def write_frame(i,y):sink(i,y)
            def progress(done,total):
                # Append complete frame counts; parent polls without sharing stdout or CUDA state.
                if n==0 and done==1:
                    faulthandler.cancel_dump_traceback_later()
                    stage('First frame completed')
                with (root/f'{n}.progress').open('a',encoding='ascii') as f:f.write(f'{done} {time.perf_counter():.9f}\n' if sink is not None else f'{done}\n')
            while True:
                try:cmd=commands.get(timeout=float(idle))
                except queue.Empty:break
                if cmd is None:break
                if cmd!=str(n):raise RuntimeError('Out-of-order production command')
                if worker is None:stage('Loading first input batch')
                tick=time.perf_counter()
                frames=torch.load(root/f'{n}.pt',map_location='cpu',weights_only=True)
                input_load=time.perf_counter()-tick
                out=root/f'{n}.out.pt'
                mapping=root/f'{n}.mapping.json'
                sink=None
                if mapping.is_file():
                    from production_transport import attach,FrameSink
                    sink=FrameSink(attach(root,json.loads(mapping.read_text()),(len(frames),*cfg['production_geometry']['output_hw'],3)))
                tick=time.perf_counter()
                if worker is None:
                    stage('Preparing native session')
                    conf=root/'config.pt'
                    torch.save(dict(cfg,frames=frames),conf)
                    mode='native-graph-b1' if cfg.get('decoder_precision')=='FP16 (High precision)' else 'native-graph-fp8-decode-spatial'
                    worker=session(device,p['site'],p['identity']['source']['path'],p['identity']['checkpoint']['path'],conf,p['cache'],out,mode,persistent=True,progress=progress,startup=stage,**({'output_sink':write_frame} if sink is not None else {}))
                    result=next(worker)
                    conf.unlink(missing_ok=True)
                else:result=worker.send((frames,out))
                result['result']['child_input_load_s']=input_load
                result['result']['child_session_call_s']=time.perf_counter()-tick
                if sink is not None:
                    if sink.count!=len(frames):raise RuntimeError('Incomplete mapped output')
                    result['result']['transport']={'kind':'shared-mmap-float32','frames':sink.count,'bytes':sink.tensor.numel()*4,'child_copy_s':sink.copy_s}
                    sink=None
                tmp=root/f'{n}.tmp'
                tmp.write_text(json.dumps(result['result']),encoding='utf-8')
                os.replace(tmp,root/f'{n}.json')
                n+=1
        finally:
            if worker is not None:worker.close()
if __name__=='__main__':
    try:main()
    finally:faulthandler.cancel_dump_traceback_later()
