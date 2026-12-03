"""Binary mask post-processing for full-resolution mattes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class HoleFillResult:
    mask: np.ndarray
    filled_pixels: int
    filled_holes: int


def fill_enclosed_holes(mask: np.ndarray, max_area: int = 2_048) -> HoleFillResult:
    """Fill enclosed background components without changing the exterior mask edge.

    A max_area of zero fills every enclosed four-connected component. The shared
    Windows runtime uses the native SAM 2 extension. Lightweight installations
    can also process a cached matte using the run-length implementation.
    """

    pixels = np.asarray(mask)
    foreground = pixels >= 0.5 if np.issubdtype(pixels.dtype, np.floating) else pixels > 0
    if foreground.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, received {foreground.shape}.")
    if max_area < 0:
        raise ValueError("max_area must be greater than or equal to zero.")
    height, width = foreground.shape
    if height == 0 or width == 0:
        return HoleFillResult(foreground.copy(), 0, 0)

    try:
        from sam2._C import connected_components_cpu
    except ImportError:
        return _fill_runs(foreground, max_area)
    labels, areas = connected_components_cpu((~foreground).view(np.uint8), connectivity=4)
    fillable = (areas > 0) if max_area == 0 else (areas > 0) & (areas <= max_area)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        fillable[edge] = False
    return HoleFillResult(foreground | fillable[labels], int(areas[fillable].sum()),
                          int(np.count_nonzero(fillable)))


def _fill_runs(foreground: np.ndarray, max_area: int) -> HoleFillResult:
    height, width = foreground.shape
    parents: list[int] = []
    areas: list[int] = []
    touches_border: list[bool] = []
    runs: list[tuple[int, int, int, int]] = []

    def find(component: int) -> int:
        root = component
        while parents[root] != root:
            root = parents[root]
        while parents[component] != component:
            parent = parents[component]
            parents[component] = root
            component = parent
        return root

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if areas[left_root] < areas[right_root]:
            left_root, right_root = right_root, left_root
        parents[right_root] = left_root
        areas[left_root] += areas[right_root]
        touches_border[left_root] = touches_border[left_root] or touches_border[right_root]

    previous: list[tuple[int, int, int]] = []
    for y in range(height):
        background = ~foreground[y]
        padded = np.empty(width + 2, dtype=np.bool_)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = background
        transitions = np.flatnonzero(padded[1:] != padded[:-1])
        current: list[tuple[int, int, int]] = []
        for start, end in zip(transitions[0::2], transitions[1::2], strict=True):
            component = len(parents)
            parents.append(component)
            areas.append(int(end - start))
            touches_border.append(y in {0, height - 1} or start == 0 or end == width)
            current.append((int(start), int(end), component))
            runs.append((y, int(start), int(end), component))

        previous_index = 0
        for start, end, component in current:
            while previous_index < len(previous) and previous[previous_index][1] <= start:
                previous_index += 1
            candidate = previous_index
            while candidate < len(previous) and previous[candidate][0] < end:
                union(component, previous[candidate][2])
                candidate += 1
        previous = current

    output = foreground.copy()
    fillable: set[int] = set()
    for component in range(len(parents)):
        root = find(component)
        if not touches_border[root] and (max_area == 0 or areas[root] <= max_area):
            fillable.add(root)

    filled_pixels = 0
    for y, start, end, component in runs:
        root = find(component)
        if root in fillable:
            output[y, start:end] = True
            filled_pixels += end - start
    return HoleFillResult(output, filled_pixels, len(fillable))
