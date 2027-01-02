"""Plan independent Alpha Gen ranges in source frames, before Frame Hold."""

from __future__ import annotations

from itertools import pairwise
from math import gcd

from kyven.ltx_alpha.request import temporal_workload


def split_limit(spec: dict, count: int) -> int:
    """Zero means one ordinary render, including a current-frame request."""
    enabled = spec.get("split_enabled", False)
    if type(enabled) is not bool:
        raise ValueError("Check Split Long Shots.")
    if not enabled:
        return 0
    limit, overlap = spec.get("split_frames"), spec.get("split_overlap")
    if type(limit) is not int or not 32 <= limit <= 100_000:
        raise ValueError("Choose a section length from 32 to 100,000 source frames.")
    if type(overlap) is not int or not 8 <= overlap <= limit // 3:
        raise ValueError(f"Choose a section overlap of 8 to {limit // 3} source frames.")
    return limit if count > limit else 0


def split_sections(first: int, last: int, hold: int, limit: int, overlap: int) -> list[tuple[int, int]]:
    """Fewest sections under the cap, balanced so the tail has real context."""
    length = last - first + 1
    if length <= limit:
        return [(first, last)]
    span = length - overlap
    count = 1 + (span - 1) // (limit - overlap)
    # Keep section starts on the same 8-frame latent grid where possible.
    # Exact overlap, no triple coverage and the user's length cap take priority.
    grid = 8 // gcd(8, hold)
    cuts = [grid * round(span * i / (count * grid)) for i in range(count)] + [span]
    if any(not overlap <= b - a <= limit - overlap for a, b in pairwise(cuts)):
        cuts = [span * i // count for i in range(count + 1)]
    return [(first + a, first + b + overlap - 1) for a, b in pairwise(cuts)]


def blend_range(start: int, overlap: int) -> tuple[int, int]:
    """Leave the outer handles to the better-conditioned section."""
    trim = overlap // 6
    return start + trim, start + overlap - trim - 1


def workload(data: dict) -> dict:
    """Use exactly the ranges that the web queue will submit."""
    count, first = data["count"], data.get("first_frame", 0)
    if not 1 <= count <= 100_000 or type(first) is not int:
        raise ValueError("Choose a range of 1 to 100,000 frames.")
    hold = data["hold"]
    limit = split_limit(data, count)
    last = first + count - 1
    parts = (split_sections(first, last, hold, limit, data["split_overlap"])
             if limit else [(first, last)])
    plans = [temporal_workload(b - a + 1, hold, data["window"], data["overlap"]) for a, b in parts]
    result = {"held": sum(p.held_frames for p in plans), "padded": sum(p.padded_frames for p in plans),
              "windows": sum(p.windows for p in plans), "frames_per_step": sum(p.frames_per_step for p in plans)}
    if limit:
        result.update(sections=parts, blends=[blend_range(a, data["split_overlap"]) for a, _ in parts[1:]])
    return result
