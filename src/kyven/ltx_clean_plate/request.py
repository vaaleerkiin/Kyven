from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest

DEFAULT_PROMPT = "An unoccupied view of the same location, with the original background, lighting and camera motion."


@dataclass(frozen=True)
class CleanPlateRequest(AlphaRequest):
    frame_hold: ClassVar[int] = 1
    source_suffixes: ClassVar = {".exr"}
    mask_suffixes: ClassVar = {".exr", ".png"}
    task_name: ClassVar = "Clean Plate"
    edge_color_match: ClassVar[float] = 0.0
    uses_mask: ClassVar[bool] = False
    long_edge: int | str = 1920
    temporal_windows: ClassVar = (0, *AlphaRequest.temporal_windows)
    window_error: ClassVar = "Use 0 for the full range or choose 9 to 993 in steps of 8."
    window: int = 0
    prompt: str = DEFAULT_PROMPT
    plate_match: float = 0.0
    color_match: bool = True
    # Older clients include this field. Clean Plate always uses its own LTX adapter.
    fill_method: str = "ltx"

    @classmethod
    def from_payload(cls, payload):
        native = False
        crop = None
        if not cls.uses_mask:
            payload = {**payload}
            crop = payload.get("crop_mode")
            native = payload.get("long_edge") == "native"
            if native:
                payload["long_edge"] = 1920
            # Legacy Clean Plate clients sent "auto" even for full-frame renders.
            modes = {"alpha": "auto", "manual": "manual"}
            payload.update(crop_mode=modes.get(crop, "full"), plate_match=0.0)
            if crop != "alpha":
                payload["mask_pattern"] = None
        request = super().from_payload(payload)
        if not isinstance(request.prompt, str) or len(request.prompt) > 4000:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "The prompt must be text of up to 4000 characters.")
        if type(request.plate_match) not in (int, float) or not 0 <= request.plate_match <= 1:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Match Source Plate must be a number from 0 to 1.")
        if request.fill_method not in ("ltx", "auto", "described"):
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Use ltx as the Clean Plate fill method.")
        if type(request.color_match) is not bool:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Color Match must be true or false.")
        prompt = request.prompt if request.prompt.strip() else cls.prompt
        return replace(request, fill_method="ltx", prompt=prompt, long_edge="native" if native else request.long_edge)

    def temporal_plan(self, percent):
        if self.window == 0:
            return 0.0, 1
        return super().temporal_plan(percent)

    def working_sizes(self, size):
        if self.long_edge == "native":
            return size, tuple(max(64, (axis + 31) // 32 * 32) for axis in size)
        return super().working_sizes(size)

    def inputs(self):
        yield from self.sources()
        if self.mask_pattern and (self.uses_mask or self.crop_mode == "auto"):
            yield from self.sources(self.mask_pattern)

    def guide_options(self) -> dict[str, int]:
        return {}
