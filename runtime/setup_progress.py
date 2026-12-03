"""Compact stage UI; preserve full child logs in the job diagnostic report."""
import shutil,time
STAGES=('Hardware checks','TensorRT runtime','ONNX and Sage3','VAE calibration','Encoder engine','Decoder engine','Final validation')
class SetupProgress:
    def __init__(self,log,record=None):
        self.log=log
        self.record=record or (lambda _:None)
        self.done=0
        self.bar=None
        self.started=time.monotonic()
        self.current=0
        try:
            from tqdm import tqdm
            self.bar=tqdm(total=len(STAGES),desc='Setup',unit='stage',dynamic_ncols=True,bar_format='{desc} {n_fmt}/{total_fmt} |{bar:24}| {postfix}')
        except ImportError:pass
    def start(self,n):
        if n<=self.done or n==self.current:return
        self.current=n
        msg=f'{n}/{len(STAGES)} {STAGES[n-1]}'
        self.record('Setup: '+msg)
        if self.bar is not None:self.bar.set_postfix_str(STAGES[n-1],refresh=True)
        else:self.log('Setup: '+msg)
    def complete(self,n):
        if n<=self.done:return
        if self.bar is not None:self.bar.update(n-self.done)
        self.done=n
    def message(self,line):
        self.record(line)
        if line.startswith('KANDINSKY_SETUP_STAGE '):
            n=int(line.split()[-1])
            self.complete(n-1)
            self.start(n)
        elif line.startswith('Isolated setup still running'):
            if self.bar is not None and self.current:self.bar.set_postfix_str(f'{STAGES[self.current-1]} ({time.monotonic()-self.started:.0f}s)',refresh=True)
            else:self.log(line)
        # Other child diagnostics are captured, not printed over the bar.
    def close(self):
        if self.bar is not None:self.bar.close()
        self.log(f'Setup {self.done}/{len(STAGES)} stages completed in {time.monotonic()-self.started:.0f}s'+('' if self.done==len(STAGES) else '; see console error for details'))
