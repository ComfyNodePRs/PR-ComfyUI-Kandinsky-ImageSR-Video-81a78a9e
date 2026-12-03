"""Kandinsky ImageSR Video — independent LVNodes companion."""
# Keep runtime modules together without changing their package names or source hashes.
from pathlib import Path as _Path
__path__.append(str(_Path(__file__).resolve().parent / 'runtime'))
VERSION = '0.1.0'
from .production_controls import KandinskyImageSRUniversal
NODE_CLASS_MAPPINGS = {'KandinskyImageSRUniversal': KandinskyImageSRUniversal}
NODE_DISPLAY_NAME_MAPPINGS = {'KandinskyImageSRUniversal': 'Kandinsky ImageSR Video'}
WEB_DIRECTORY = './web'

# Only the already-running ComfyUI server may install queue hooks. Never import
# server here: this package is also executed by standalone native GPU workers.
import os as _os
if __name__ not in ('kandinsky_graph_lab', '_kandinsky_setup_lab') and _os.environ.get('KANDINSKY_ISOLATED_RTX') != '1':
    from .queue_guard import register_live_server as _register_live_server
    _register_live_server()
