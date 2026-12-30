"""Translate a disk sequence to an ordinary, validated Alpha Gen API request."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from kyven.atomic_io import write_atomic
from kyven.cancellation import CancellationToken
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha.request import AlphaRequest
from kyven.ltx_alpha.service import PATTERN, processing_region
from kyven.media import validate_output_paths

from .colors import make_transform, read_mask, read_source
from .sequences import frame_path

_SETTINGS = ("first_frame", "last_frame", "fps", "long_edge", "window", "seed", "crop_mode",
             "context_padding", "overlap_percent", "frame_hold")
# Increment when the built-in RGB transform or guide encoding changes.
_INPUT_VERSION = 1


def _component(value: str) -> str:
    if (not value or value != value.strip() or value.endswith(".")
            or re.search(r'[<>:"/\\|?*%\x00-\x1f]', value) or Path(value).is_reserved()):
        raise ValueError(f"Invalid folder name or version '{value}'.")
    return value


def _png(path: Path, image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=1)
    data = buf.getvalue()
    write_atomic(path, data)
    return hashlib.sha256(data).hexdigest()


def _cached(index: Path, identity: list, files: list[Path]) -> dict | None:
    try:
        record = json.loads(index.read_bytes())
        if (isinstance(record, dict) and record.get("key") == identity
                and record.get("files") == [cached_file_sha256(path) for path in files]):
            return record
    except (OSError, ValueError):
        pass
    return None


@dataclass(frozen=True)
class Shot:
    spec: dict[str, Any]
    payload: dict[str, Any]
    request: AlphaRequest

    @classmethod
    def parse(cls, spec: dict[str, Any]) -> Shot:
        """Map only approved options. Keep arbitrary host paths out of the model payload."""
        if not isinstance(spec, dict):
            raise TypeError("Expected shot settings.")
        root = Path(spec.get("output_root", "").strip().strip('"'))
        if not root.is_absolute():
            raise ValueError("Enter an absolute path to the output folder.")
        output = root / _component(spec.get("name", "")) / _component(spec.get("version", "v001"))
        if "%" in str(output) or ".." in output.parts:
            raise ValueError("Use a path without % or parent directory references (..).")
        cache = output / "_kyven_work" / "alpha_web"
        args = {k: spec[k] for k in _SETTINGS if k in spec}
        args.update(output_dir=str(output), artist_sequence=True,
                    source_pattern=str(cache / "rgb.%04d.png"))
        if args.get("crop_mode") == "auto":
            args["mask_pattern"] = str(cache / "support.%04d.png")
        if args.get("crop_mode") == "manual":
            args["roi"] = spec.get("roi")
        if isinstance(args.get("seed"), str) and args["seed"].isascii() and args["seed"].isdigit():
            args["seed"] = int(args["seed"])
        request = AlphaRequest.from_payload(args)
        if not spec.get("color_space"):
            raise ValueError("Select an input color space.")
        if request.last_frame - request.first_frame >= 100_000:
            raise ValueError("Choose a range of up to 100,000 frames.")
        shot = cls(spec, args, request)
        shot.paths(request.first_frame)
        return shot

    def paths(self, frame: int) -> list[Path]:
        sources = [frame_path(self.spec.get("source_pattern", ""), frame)]
        if self.request.mask_pattern and self.spec.get("mask_pattern"):
            sources.append(frame_path(self.spec["mask_pattern"], frame))
        return sources

    @property
    def frames(self) -> range:
        return range(self.request.first_frame, self.request.last_frame + 1)

    def validate_paths(self, token: CancellationToken, *, render: bool) -> None:
        """Check original plates and guides before writing even a prepared PNG."""
        originals, targets = [], []
        for number in self.frames:
            token.raise_if_cancelled()
            for source in self.paths(number):
                if not source.is_file():
                    raise ValueError(f"Missing frame {number} — {source}")
                originals.append(source)
            target = self.request.output_dir / (PATTERN % number)
            if render and self.spec.get("overwrite") is not True and target.exists():
                raise ValueError(f"{target.name} already exists. Choose a new version "
                                 "or allow overwriting EXR files.")
            targets.append(target)
        validate_output_paths(originals, [*targets, *self.request.inputs()])

    def prepare(self, token: CancellationToken, *, refresh: bool = False) -> dict:
        """Build a bounded-memory input cache. Only publish each index after both PNGs."""
        space, config = self.spec["color_space"], self.spec.get("ocio_config", "")
        transform = make_transform(space, config)
        size = bounds = None
        hits = 0
        for offset, frame in enumerate(self.frames):
            token.raise_if_cancelled()
            token.report_progress(.01 + .14 * offset / len(self.frames),
                                  f"Preparing frame {frame} · {offset + 1} / {len(self.frames)}")
            paths = self.paths(frame)
            files = [Path(str(p) % frame) for p in (self.request.source_pattern,
                                                    self.request.mask_pattern) if p]
            index = files[0].with_suffix(".json")
            key = [_INPUT_VERSION, space, config, *[cached_file_sha256(p) for p in paths]]
            # A custom config can depend on external LUTs with independent timestamps.
            record = None if refresh or config else _cached(index, key, files)
            if record is None:
                rgb, support = read_source(paths[0], transform)
                box = None
                if len(files) == 2:
                    if len(paths) == 2:
                        support = read_mask(paths[1])
                    if support is None:
                        support = Image.new("L", rgb.size)
                    if support.size != rgb.size:
                        raise ValueError(f"Frame {frame} — mask dimensions do not match the source.")
                    box = support.getbbox()
                if key[3:] != [cached_file_sha256(p) for p in paths]:
                    raise ValueError(f"Frame {frame} changed while it was being read.")
                hashes = [_png(files[0], rgb)]
                if len(files) == 2:
                    hashes.append(_png(files[1], support))
                record = {"key": key, "files": hashes, "size": rgb.size, "box": box}
                write_atomic(index, json.dumps(record).encode())
            else:
                hits += 1
            shape = tuple(record["size"])
            if size and size != shape:
                raise ValueError(f"Frame {frame} — image size changed from {size} to {shape}.")
            size = shape
            if box := record["box"]:
                bounds = box if not bounds else [min(bounds[0], box[0]), min(bounds[1], box[1]),
                                                 max(bounds[2], box[2]), max(bounds[3], box[3])]
        region = processing_region(self.request, size, bounds)
        content, canvas = self.request.working_sizes((region.width, region.height))
        return {"source_size": size, "processing_roi": [region.x0, region.y0, region.x1, region.y1],
                "content_size": content, "canvas": canvas, "reused": hits,
                "empty_guide": self.request.crop_mode == "auto" and bounds is None}
