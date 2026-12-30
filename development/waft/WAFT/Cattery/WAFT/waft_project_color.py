"""Resolve the active Nuke OCIO working space without depending on viewer LUTs."""

from functools import lru_cache
from pathlib import Path
from typing import Any

_LINEAR_709 = (
    "Linear Rec.709 (sRGB)", "Utility - Linear - sRGB", "Linear Rec.709",
    "Linear sRGB", "lin_rec709", "lin_srgb", "linear_rec709",
)
PROJECT_KNOBS = {"colorManagement", "OCIO_config", "customOCIOConfigPath",
                 "OCIOConfigPath", "workingSpaceLUT"}
ProjectRGB = tuple[str, str, str, int]


def project_io_available(nuke: Any) -> bool:
    """Whether Nuke itself can create even raw Read/Write nodes in this project."""
    get_spaces = getattr(nuke, "getOcioColorSpaces", None)
    if get_spaces is None or nuke.root()["colorManagement"].value() != "OCIO":
        return True
    return bool(get_spaces())


@lru_cache(maxsize=8)
def _config(path, modified):
    import PyOpenColorIO as ocio

    return ocio.Config.CreateFromFile(path)


def project_rgb(nuke: Any) -> ProjectRGB | None:
    """Return a validated working/linear Rec.709 pair, or the native fallback."""
    try:
        root = nuke.root()
        if root["colorManagement"].value() != "OCIO" or not project_io_available(nuke):
            return None
        import PyOpenColorIO as ocio
    except (ImportError, AttributeError, NameError, KeyError, ValueError):
        # A nested gizmo can be created before Root is attached during script load.
        # The registered onScriptLoad callback refreshes its working-space bridge.
        return None
    try:
        path = Path(root["OCIOConfigPath"].evaluate())
        modified = path.stat().st_mtime_ns
        config = _config(str(path), modified)
        working = root["workingSpaceLUT"].value()
        source = config.getColorSpace(working)
        if source is None or source.isData():
            return None
        candidates = _LINEAR_709 + (("linear",) if root["OCIO_config"].value() == "nuke-default" else ())
        for name in candidates:
            target = config.getColorSpace(name)
            if target is None or target.isData():
                continue
            config.getProcessor(working, name).getDefaultCPUProcessor()
            config.getProcessor(name, working).getDefaultCPUProcessor()
            return working, name, str(path), modified
    except (ocio.Exception, ocio.ExceptionMissingFile, OSError, RuntimeError,
            ValueError, NameError, KeyError, AttributeError, TypeError):
        # A config or its FileTransform may be missing. The native transform is
        # always available and uses the same fallback in both directions.
        return None
    return None


def configure_ocio(node: Any, pair: ProjectRGB | None, *, inverse: bool = False) -> bool:
    if pair is not None:
        names = pair[1::-1] if inverse else pair[:2]
        knobs = (node["in_colorspace"], node["out_colorspace"])
        if all(name in {entry.partition("\t")[0] for entry in knob.values()}
               for knob, name in zip(knobs, names)):
            for knob, name in zip(knobs, names):
                if knob.value() != name:
                    knob.setValue(name)
            node["disable"].setValue(False)
            return True
    node["disable"].setValue(True)
    return False


def colorspace_has_error(value: object) -> bool:
    return str(value).strip().lower().startswith("error:")


def native_input_space(nuke: Any, transform: Any) -> str:
    """Map old Nuke enum labels to an available native transform."""
    knob = transform["colorspace_in"]
    current = str(knob.value())
    # Unknown saved values are appended without a display label.
    if any(entry.startswith(current + "\t") for entry in knob.values()):
        return current
    probe = nuke.nodes.Colorspace()
    try:
        native = probe["colorspace_in"]
        names = [entry.partition("\t")[0] for entry in native.values()]
    finally:
        nuke.delete(probe)
    if current in names:
        return current
    name = current.strip()
    if colorspace_has_error(name):
        name = name[6:].strip()
        if name.startswith("(") and ")" in name:
            name = name[1:name.index(")")]
    alias = "".join(c for c in name.lower() if c.isalnum())
    selected = {"rec709": "rec709", "bt709": "rec709", "srgb": "sRGB"}.get(alias, "RGB")
    knob.setValue(selected)
    return selected
