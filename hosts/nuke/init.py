"""Register self-contained Nuke plugins before loading the Kyven menu."""

from pathlib import Path
import sys

import nuke

_src = Path(__file__).resolve().parents[2] / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from kyven_nuke.color_management import install_project_color_callbacks

install_project_color_callbacks(nuke)

_waft = Path(__file__).resolve().parents[2] / "plugins" / "Cattery" / "WAFT"
if (_waft / "WAFT.gizmo").is_file():
    nuke.pluginAddPath(_waft.as_posix())
