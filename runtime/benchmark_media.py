"""Full-resolution diagnostic video export, independent of inference timing."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from .video_audio import _ffmpeg

FPS = 8
CRF = 8
PIX_FMT = 'yuv444p'


def encode_video(frames, path, right=None, check_interrupt=lambda: None):
    """Encode silent RGB frames, optionally with a second stream on the right.

    No resizing, cropping, chroma subsampling or fallback to a low-quality codec.
    Source floats are rounded to 8-bit RGB; HEVC CRF 8 is not mathematically lossless.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
        raise ValueError('Expected nonempty RGB NHWC frames')
    if right is not None and right.shape != frames.shape:
        raise ValueError('SBS streams must have matching shapes')
    h, w = frames.shape[1:3]
    width = w * (2 if right is not None else 1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg()
    if not ffmpeg:
        raise RuntimeError('FFmpeg not found; libx265 is required for benchmark video')
    args = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{h}',
            '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx265',
            '-preset', 'medium', '-crf', str(CRF), '-pix_fmt', PIX_FMT,
            '-x265-params', 'pools=4:frame-threads=2', '-tag:v', 'hvc1',
            '-movflags', '+faststart', str(path)]
    def rgb(frame):
        return (frame.detach().cpu().float().numpy().clip(0, 1)*255+.5).astype(np.uint8)
    try:
        with tempfile.TemporaryFile() as stderr:
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr) as proc:
                try:
                    for i, frame in enumerate(frames):
                        check_interrupt()
                        pixels = rgb(frame)
                        if right is not None:
                            pixels = np.concatenate((pixels, rgb(right[i])), axis=1)
                        proc.stdin.write(pixels.tobytes())
                    proc.stdin.close()
                    rc = proc.wait()
                except BrokenPipeError:
                    rc = proc.wait()
                except BaseException:
                    proc.kill()
                    raise
                if rc:
                    stderr.seek(0)
                    raise RuntimeError('FFmpeg libx265 failed: '+stderr.read().decode('utf-8', 'replace')[-1200:])
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError('FFmpeg did not create a video')
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {'path': str(path), 'codec': 'hevc/libx265', 'crf': CRF, 'preset': 'medium',
            'pixel_format': PIX_FMT, 'fps': FPS, 'width': width, 'height': h,
            'frames': len(frames), 'bytes': path.stat().st_size}
