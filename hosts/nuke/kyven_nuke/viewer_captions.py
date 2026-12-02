"""Locate the caption drawer matching the running Nuke ABI."""
from pathlib import Path
import sys


def plugin_directory(nuke):
    if sys.platform != "win32":
        return None
    version = f"{nuke.NUKE_VERSION_MAJOR}.{nuke.NUKE_VERSION_MINOR}"
    folder = Path(__file__).resolve().parents[1] / "native" / version / "win64"
    return folder if (folder / "KyvenPointCaptions.dll").is_file() else None
