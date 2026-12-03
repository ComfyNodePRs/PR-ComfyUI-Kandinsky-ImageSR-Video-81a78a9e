"""Completed-frame progress using worker timestamps, separate from overall delivery."""
import math,time,shutil

def known_total(before,count,meta,final):
    if final or meta is None:return before+count
    try:
        n=float(meta.total_frames)
        if math.isfinite(n) and n.is_integer() and n>=before+count:return int(n)
    except (AttributeError,TypeError,ValueError,OverflowError):pass
    return None

class FrameProgress:
    def __init__(self,before,count,meta,final,started,hw,backend,chunk,history=None):
        self.before,self.count,self.started=before,count,started
        self.done=0
        self.total=known_total(before,count,meta,final)
        self.bar=None
        self.frontend=None
        self.history=history
        self.last_time=None
        self.label=f'ImageSR B{chunk}'
        try:
            from tqdm import tqdm
            width=shutil.get_terminal_size((100,24)).columns
            self.compact=width<95
            # Fixed graphical width prevents verbose stats from shrinking it to a sliver.
            self.bar=tqdm(total=self.total,initial=before,desc=self.label,unit='frame',dynamic_ncols=False,mininterval=.2,bar_format='{desc} {percentage:3.0f}% |{bar:24}| {n_fmt}/{total_fmt} {postfix}' if self.total is not None else '{desc} {n_fmt} frames {postfix}')
        except ImportError:pass
        try:
            from comfy.utils import ProgressBar
            self.frontend=ProgressBar(count)
        except (ImportError,AttributeError):pass
    def __call__(self,done,total):self.record(done,total,time.perf_counter())
    def record(self,done,total,when):
        if total!=self.count or not self.done<=done<=self.count:raise ValueError('Invalid frame progress')
        if done==self.done:return
        delta=done-self.done
        self.done=done
        n=self.before+done
        elapsed=max(time.monotonic()-self.started,1e-9)
        overall=n/elapsed
        if self.history is None: # legacy direct callers
            fps=overall
            msg=f'{fps:.2f} FPS | {1/fps:.2f} s/frame | {elapsed:.0f}s elapsed (video render)'
        else:
            # Exclude first completion of each chunk, including initial startup and VHS gaps.
            if self.last_time is not None and when>self.last_time:
                self.history.append((delta,when-self.last_time))
                del self.history[:-10]
            self.last_time=when
            fps=sum(x[0] for x in self.history)/sum(x[1] for x in self.history) if self.history else None
            msg=f'Current {fps:.2f} FPS' if fps else 'Warming up'
            if fps and not getattr(self,'compact',False):msg+=f' | {1/fps:.2f} s/f'
        if fps and self.total is not None:msg+=f' | ETA {max(0,self.total-n)/fps:.0f}s'
        if getattr(self,'compact',False) and self.history is not None:msg=msg.replace('Current ','')
        if self.bar is not None:
            self.bar.set_postfix_str(msg,refresh=False)
            self.bar.update(delta)
        else:print(f'[ImageSR Video] {self.label}: {n}/{self.total if self.total is not None else "?"} frames | {msg}',flush=True)
        if self.frontend is not None:self.frontend.update_absolute(done,self.count)
    def startup_status(self,stage,elapsed):
        msg=f'{stage} ({elapsed:.0f}s)'
        if self.bar is not None:self.bar.set_postfix_str(msg,refresh=True)
        else:print('[ImageSR Video] '+msg,flush=True)
    def close(self):
        if self.bar is not None:self.bar.close()
