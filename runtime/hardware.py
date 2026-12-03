"""Conservative hardware routing. CUDA device type also represents ROCm."""
import platform, sys
from pathlib import Path
import torch

AUTO='Auto (local only)'
DOWNLOAD='Auto (recommended - allow private downloads)'
STANDARD='Standard compatibility'
LEGACY_DOWNLOAD='Auto (allow private downloads)'
MODES=(DOWNLOAD,AUTO,STANDARD,LEGACY_DOWNLOAD)

def detect(device):
    d=torch.device(device)
    row={'device':str(d),'family':d.type,'native_candidate':False}
    if d.type!='cuda':return row
    if not torch.cuda.is_available():return dict(row,family='unavailable')
    if getattr(torch.version,'hip',None):
        return dict(row,family='AMD ROCm',name=torch.cuda.get_device_name(d))
    if not getattr(torch.version,'cuda',None):return row
    cc=tuple(torch.cuda.get_device_capability(d))
    p=torch.cuda.get_device_properties(d)
    return dict(row,family='NVIDIA',name=torch.cuda.get_device_name(d),compute_capability=list(cc),vram_bytes=int(p.total_memory),native_candidate=cc==(12,0) and p.total_memory>=12*1024**3)

def wheel_site(user):
    from .sage_setup import WHEELS
    sha=WHEELS['sage3'][1]
    marker=Path(user)/'kandinsky_sage_wheels'/('sage3-'+sha[:16])/'_kandinsky_wheel_sha256.txt'
    return marker.parent if marker.is_file() and marker.read_text().strip()==sha else None

def wheel_ready(user):
    return wheel_site(user) is not None

def setup_eligible(device,user,mode):
    from .sage_setup import matches
    if not matches(str(torch.__version__),torch.version.cuda,sys.version_info,platform.system(),platform.machine(),torch.cuda.get_device_capability(device)):
        return False,'No qualified private Sage3 wheel for this exact runtime'
    if mode not in (DOWNLOAD,LEGACY_DOWNLOAD) and not wheel_ready(user):return False,'Private Sage3 wheel missing; select Auto (recommended - allow private downloads) to authorize pinned wheel download'
    return True,''
