"""Data-only crash recovery checkpoint, independent of CUDA and model teardown."""
import io
import json
import os
import time
import zipfile
from pathlib import Path


class CheckpointError(RuntimeError):
    pass


def _atomic_write(path, payload):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    try:
        with temp.open('wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class ReportCheckpoint:
    """Replace only a complete, flushed archive; keep previous on failed writes.

    On a native process abort, the last successful checkpoint survives. A normal
    final report remains the authoritative full archive. No media in checkpoint.
    """
    def __init__(self, path, max_bytes=5*1024**2):
        self.path = Path(path)
        self.overflow = self.path.with_suffix('.json')
        self.max_bytes = max_bytes
        self.serial = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, report, stage, *, active_trial=None):
        self.serial += 1
        snapshot = dict(report)
        snapshot['status'] = 'partial' if report.get('status') == 'running' else report.get('status', 'partial')
        snapshot['checkpoint'] = dict(serial=self.serial, stage=stage, active_trial=active_trial,
                                      unix_time=time.time(), original_status=report.get('status'),
                                      note='Latest durable snapshot; running trial or cleanup may not have finished. No media or installed source in checkpoint.')
        raw = json.dumps(snapshot, indent=2, default=str).encode('utf-8')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
            z.writestr('report.json', raw)
        payload = buf.getvalue()
        try:
            if len(payload) > self.max_bytes:
                # Preserve all telemetry locally without violating shareable ZIP cap.
                _atomic_write(self.overflow, raw)
                return self.overflow
            _atomic_write(self.path, payload)
            self.overflow.unlink(missing_ok=True)
            return self.path
        except OSError as e:
            raise CheckpointError(f'Cannot write crash checkpoint: {e}') from e

    def remove_after_final(self):
        for p in (self.path, self.overflow):
            try:p.unlink(missing_ok=True)
            except OSError:pass
