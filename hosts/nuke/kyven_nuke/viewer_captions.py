"""Locate the native plug-ins matching the running Nuke ABI."""
import sys
from pathlib import Path


def plugin_directory(nuke, plugin="KyvenPointCaptions"):
    if sys.platform != "win32":
        return None
    version = f"{nuke.NUKE_VERSION_MAJOR}.{nuke.NUKE_VERSION_MINOR}"
    folder = Path(__file__).resolve().parents[1] / "native" / version / "win64"
    return folder if (folder / f"{plugin}.dll").is_file() else None
