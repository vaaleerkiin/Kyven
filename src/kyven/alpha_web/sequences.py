"""Discover local frame sequences without opening the images or scanning subfolders."""
from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

from kyven.atomic_io import native_path

_FORMATS = {".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_FIELD = re.compile(r"#{1,99}|%(?:0[1-9][0-9]?)?d")
# A hyphen in plate-0001 is a separator. In plate.-001 it is a minus sign.
_NUMBER = re.compile(r"(?<![^._ ])-[0-9]+$|[0-9]+$")


def _absolute(value: str) -> Path:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Supply a folder, sequence pattern or image path.")
    value = value.strip()
    if len(value) >= 2 and value[0] in "'\"" and value[-1] == value[0]:
        value = value[1:-1]
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("Use an absolute path on the Kyven server.")
    return path


def _pattern(path: Path) -> Path:
    if path.suffix.lower() not in _FORMATS:
        raise ValueError("Choose an EXR, PNG, JPEG or TIFF image sequence.")
    match = _FIELD.search(path.name)
    rest = path.name if match is None else path.name[:match.start()] + path.name[match.end():]
    if "%" in rest or "#" in rest:
        raise ValueError("Use a single frame field such as ####, %04d or %d in the filename.")
    if match and match[0].startswith("#"):
        return path.with_name(path.name.replace(match[0], f"%0{len(match[0])}d"))
    return path


def frame_path(pattern: str, frame: int) -> Path:
    """Resolve a frame field or reuse a single image, e.g. a static crop mask."""
    if type(frame) is not int:
        raise ValueError("The frame number must be an integer.")
    path = _pattern(_absolute(pattern))
    return path.with_name(path.name % frame) if "%" in path.name else path


def _describe(pattern: Path, numbers: set[int]) -> dict:
    first, last = min(numbers), max(numbers)
    name = _FIELD.sub("", pattern.stem).strip(" ._-") or pattern.parent.name.strip(" .") or "shot"
    return {"source_pattern": str(pattern), "first_frame": first, "last_frame": last,
            "name": name, "missing": last - first + 1 - len(numbers), "count": len(numbers)}


def _files(folder: Path) -> Iterator[Path]:
    with os.scandir(native_path(folder)) as entries:
        for entry in entries:
            if entry.is_file():
                yield folder / entry.name


def _explicit(pattern: Path) -> dict:
    field = _FIELD.search(pattern.name)
    prefix, suffix = pattern.name[:field.start()], pattern.name[field.end():]
    regex = re.compile(re.escape(prefix) + r"(-?[0-9]+)" + re.escape(suffix),
                       re.IGNORECASE if os.name == "nt" else 0)
    numbers = set()
    for candidate in _files(pattern.parent):
        match = regex.fullmatch(candidate.name)
        if match:
            number = int(match[1])
            if pattern.with_name(pattern.name % number) == candidate:
                numbers.add(number)
    if not numbers:
        raise ValueError(f"No frames match {pattern}. Check the path and frame padding.")
    return _describe(pattern, numbers)


def _sequences(entries: list[tuple[Path, str]], selected: Path | None) -> Iterator[dict]:
    # Width is a minimum. Keep 9 and 10 together, and distinguish 1 from 0001.
    widths = {len(text) for _, text in entries if text != str(int(text))}
    widths.add(min(len(text) for _, text in entries))
    sequences: dict[Path, set[int]] = {}
    chosen = None
    for item, text in entries:
        width = max(w for w in widths if w <= len(text))
        marker = "%d" if width == 1 else f"%0{width}d"
        pattern = item.with_name(item.stem[:-len(text)] + marker + item.suffix)
        sequences.setdefault(pattern, set()).add(int(text))
        if item == selected:
            chosen = pattern
    for pattern, numbers in sequences.items():
        if selected is None or pattern == chosen:
            yield _describe(pattern, numbers)


def discover(path: str) -> list[dict]:
    """Resolve a folder, explicit frame field, numbered frame or individual still."""
    target = _absolute(path)
    folder = target
    selected = None
    if not native_path(target).is_dir():
        target = _pattern(target)
        if "%" in target.name:
            return [_explicit(target)]
        if not native_path(target).is_file():
            raise FileNotFoundError(f"Image not found: {target}")
        if not _NUMBER.search(target.stem):
            return [_describe(target, {1})]
        selected = target
        folder = target.parent

    groups: dict[tuple[str, str], list[tuple[Path, str]]] = {}
    for item in _files(folder):
        if item.suffix.lower() not in _FORMATS or "%" in item.name or "#" in item.name:
            continue
        match = _NUMBER.search(item.stem)
        if match and len(match[0]) <= 99 and not re.fullmatch("-0+", match[0]):
            key = (os.path.normcase(item.stem[:match.start()]), os.path.normcase(item.suffix))
            groups.setdefault(key, []).append((item, match[0]))

    results = []
    for entries in groups.values():
        if selected and all(item != selected for item, _ in entries):
            continue
        results.extend(_sequences(entries, selected))
    if not results:
        raise ValueError(f"No numbered EXR, PNG, JPEG or TIFF sequences found in {folder}.")
    return sorted(results, key=lambda row: row["source_pattern"].casefold())
