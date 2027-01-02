"""A portable, versioned shot list in the batch output folder."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import threading
from pathlib import Path

from kyven.atomic_io import cleanup, native_path, retry_share_io, sibling, write_atomic

_NAME = "kyven.project.json"
_FORMAT = "kyven-alpha-web"
_LIMIT = 1024**2
_LOCK = threading.Lock()

_STRINGS = {"source_pattern", "name", "color_space", "version", "ocio_config", "mask_pattern",
            "override", "crop_mode", "web_id"}
_INTEGERS = {"first_frame", "last_frame", "long_edge", "frame_hold", "overlap_percent",
             "context_padding", "window", "count", "missing", "split_frames", "split_overlap"}
_SPEC = _STRINGS | _INTEGERS | {"fps", "seed", "overwrite", "roi", "split_enabled"}


class ProjectConflict(ValueError):
    """A different revision exists, or an expected file disappeared."""


def _path(root: str) -> Path:
    if not isinstance(root, str) or "\0" in root:
        raise ValueError("Choose an output folder for the project.")
    folder = Path(root.strip().strip('"'))
    if not folder.is_absolute() or ".." in folder.parts:
        raise ValueError("Enter an absolute project folder without parent references (..).")
    return native_path(folder / _NAME)


def _valid_item(item: dict) -> bool:
    # Allow unfinished edits and offline media. Validate render settings only on submission.
    if (not isinstance(item, dict)
            or item.keys() - {"spec", "frame", "single", "renderFrame", "id", "done"}
            or type(item.get("frame")) is not int or type(item.get("renderFrame", 0)) is not int
            or not isinstance(item.get("id", ""), str)
            or not all(type(item.get(k, False)) is bool for k in ("single", "done"))):
        return False
    spec = item.get("spec")
    if (not isinstance(spec, dict) or spec.keys() - _SPEC
            or not {"source_pattern", "name", "color_space", "first_frame", "last_frame"} <= spec.keys()
            or not all(isinstance(spec[k], str) for k in _STRINGS & spec.keys())
            or not all(type(spec[k]) is int for k in _INTEGERS & spec.keys())
            or type(spec.get("overwrite", False)) is not bool
            or type(spec.get("split_enabled", False)) is not bool
            or type(spec.get("seed", 42)) not in (int, str)):
        return False
    fps, roi = spec.get("fps", 24), spec.get("roi")
    return (type(fps) in (float, int) and math.isfinite(fps)
            and (roi is None or (isinstance(roi, list) and len(roi) == 4
                                 and all(type(n) is int for n in roi))))


def _validate(project: dict) -> None:
    if (not isinstance(project, dict)
            or project.keys() != {"items", "current", "master", "overnight", "stall_minutes"}
            or not isinstance(project["items"], list) or type(project["overnight"]) is not bool
            or type(project["stall_minutes"]) not in (int, type(None))):
        raise ValueError("Invalid Kyven project settings.")
    items = project["items"]
    for key, limit in (("current", max(1, len(items))), ("master", len(items))):
        if type(project[key]) is not int or not -1 <= project[key] < limit:
            raise ValueError(f"Invalid {key} shot index in Kyven project.")
    for index, item in enumerate(items, start=1):
        if not _valid_item(item):
            raise ValueError(f"Invalid settings for shot {index} in Kyven project.")


def _unique_fields(pairs: list[tuple]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate project fields.")
    return data


def _read(path: Path) -> tuple[dict | None, str | None]:
    try:
        info = retry_share_io(path.lstat)
    except FileNotFoundError:
        # Windows also reports a missing file when the requested parent is itself a file.
        try:
            parent = retry_share_io(path.parent.stat)
        except FileNotFoundError:
            return None, None
        if not stat.S_ISDIR(parent.st_mode):
            raise ValueError("Choose a folder for the Kyven project.")
        return None, None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{_NAME} must be a regular file. Links and directories are unsupported.")
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ProjectConflict(f"{_NAME} changed during loading. Reload the project.")
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError(f"{_NAME} exceeds the 1 MiB project size limit.")
    try:
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Cannot read {_NAME}. The project JSON is damaged.") from exc
    if (not isinstance(record, dict) or record.keys() != {"format", "version", "project"}
            or record["format"] != _FORMAT or type(record["version"]) is not int
            or record["version"] != 1):
        raise ValueError(f"Unrecognized or unsupported project format in {_NAME}.")
    _validate(record["project"])
    return record["project"], hashlib.sha256(raw).hexdigest()


def load_project(root: str) -> dict:
    """Loading an empty or missing folder never creates files."""
    with _LOCK:
        project, revision = retry_share_io(_read, _path(root))
    return {"project": project, "revision": revision}


def _create(path: Path, raw: bytes) -> None:
    # A different process may create the project during staging. Publish without replacing it.
    temporary = sibling(path)
    try:
        write_atomic(temporary, raw)
        if os.name == "nt":
            temporary.rename(path)  # On Windows rename fails when the destination exists.
        else:
            os.link(temporary, path)
    except FileExistsError as exc:
        raise ProjectConflict(f"{_NAME} already exists. Reload the project.") from exc
    finally:
        cleanup(temporary)


def save_project(root: str, project: dict, revision: str | None) -> dict:
    """Serialize revision checks and atomic publication across browser tabs."""
    path = _path(root)
    if revision is not None and not isinstance(revision, str):
        raise ValueError("Invalid project revision.")
    _validate(project)
    record = {"format": _FORMAT, "version": 1, "project": project}
    raw = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > _LIMIT:
        raise ValueError(f"{_NAME} exceeds the 1 MiB project size limit.")
    with _LOCK:
        _, current = retry_share_io(_read, path)
        if revision != current:
            raise ProjectConflict(f"{_NAME} changed. Reload the project before saving.")
        if current is None:
            _create(path, raw)
        else:
            write_atomic(path, raw)
    return {"revision": hashlib.sha256(raw).hexdigest()}
