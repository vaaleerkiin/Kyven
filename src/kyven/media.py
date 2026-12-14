"""Shared lightweight media validation for host-provided image files."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from kyven.atomic_io import file_exists, retry_share_io
from kyven.cache_layout import local_input
from kyven.errors import ErrorCode, KyvenError


@contextmanager
def open_image(path: Path) -> Iterator[Image.Image]:
    """Keep the backing file available through PIL's deferred decoding."""
    with local_input(path) as source, Image.open(source) as image:
        yield image


def validate_output_paths(
    inputs: Iterable[Path | None], outputs: Iterable[Path | None],
) -> None:
    """Reject input aliases and duplicate destinations before writing media."""
    seen: dict[Path, Path] = {}
    input_paths = [path for path in inputs if path is not None]
    output_paths = [path for path in outputs if path is not None]
    identities: dict[tuple[int, int], Path] = {}

    def identity(path: Path) -> tuple[int, int] | None:
        try:
            stat = retry_share_io(path.stat)
        except FileNotFoundError:
            return None
        return (stat.st_dev, stat.st_ino) if stat.st_ino else None

    for path in input_paths:
        seen[retry_share_io(path.resolve)] = path
        file_id = identity(path)
        if file_id is not None:
            identities[file_id] = path
    for path in output_paths:
        resolved = retry_share_io(path.resolve)
        file_id = identity(path)
        conflict = seen.get(resolved) or identities.get(file_id)
        if conflict is not None:
            raise KyvenError(
                ErrorCode.INVALID_REQUEST,
                f"Output path conflicts with an input or another output: {path}",
                technical_detail=str(conflict),
                suggested_action="Choose separate output paths and retry.",
            )
        seen[resolved] = path
        if file_id is not None:
            identities[file_id] = path


def validate_image_file(path: Path, label: str) -> None:
    if not file_exists(path):
        raise KyvenError(ErrorCode.INVALID_REQUEST, f"{label} image does not exist: {path}")
    def validate() -> None:
        with Image.open(path) as image:
            image.verify()
            if image.width <= 0 or image.height <= 0:
                raise ValueError("image dimensions must be positive")
    try:
        retry_share_io(validate, action="validate image", path=path)
    except (OSError, ValueError) as exc:
        raise KyvenError(
            ErrorCode.INVALID_REQUEST,
            f"{label} image is unreadable or corrupt: {path}",
            technical_detail=str(exc),
            suggested_action="Re-export the frame and retry the operation.",
        ) from exc
