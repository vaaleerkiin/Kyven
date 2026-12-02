"""Register self-contained Nuke plugins before loading the Kyven menu."""

import sys
from pathlib import Path

import nuke

_src = Path(__file__).resolve().parents[2] / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from kyven_nuke.color_management import install_project_color_callbacks

install_project_color_callbacks(nuke)

_waft = Path(__file__).resolve().parents[2] / "plugins" / "Cattery" / "WAFT"
if (_waft / "WAFT.gizmo").is_file():
    nuke.pluginAddPath(_waft.as_posix())

from kyven_nuke.viewer_captions import plugin_directory

_captions = plugin_directory(nuke)
if _captions:
    nuke.pluginAddPath(_captions.as_posix())
