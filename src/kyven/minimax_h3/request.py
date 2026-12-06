"""MiniMax H3's masked clip and memory controls."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest

DEFAULT_PROMPT = "Restore the natural background in the masked area, matching the original lighting and motion."
WINDOWS = (5, 22, 39, 56, 73, 90, 107, 124)
EDIT_METHODS = {"Latent Mask": "latent_mask", "Fun ControlNet": "fun_controlnet"}


@dataclass(frozen=True)
class MiniMaxRequest(AlphaRequest):
    frame_hold: ClassVar[int] = 1
    task_name: ClassVar[str] = "MiniMax H3 Inpaint"
    source_suffixes: ClassVar = {".exr"}
    mask_suffixes: ClassVar = {".exr", ".png"}
    uses_mask: ClassVar[bool] = True
    crop_modes: ClassVar = ("full", "auto")
    temporal_windows: ClassVar = WINDOWS
    window_error: ClassVar[str] = f"Choose an H3 window from {WINDOWS}"
    crop_mode: str = "auto"
    long_edge: int = 384
    window: int = 22
    prompt: str = DEFAULT_PROMPT
    steps: int = 16
    guide_padding: int = 8
    edit_method: str = "fun_controlnet"

    @classmethod
    def from_payload(cls, payload):
        request = super().from_payload(payload)
        if not isinstance(request.prompt, str) or len(request.prompt) > 4000:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Prompt must contain at most 4000 characters.")
        if type(request.steps) is not int or not 1 <= request.steps <= 50:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Choose 1–50 sampling steps.")
        if type(request.guide_padding) is not int or not 0 <= request.guide_padding <= 128:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Guide Expansion must be 0–128 source pixels.")
        if request.edit_method not in EDIT_METHODS.values():
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Choose Latent Mask or Fun ControlNet.")
        return replace(request, prompt=request.prompt.strip() or DEFAULT_PROMPT)

    def inputs(self):
        yield from self.sources()
        if self.mask_pattern:
            yield from self.sources(self.mask_pattern)

    def windows(self):
        """Actual frame ranges. Pad only at the model boundary."""
        stride = max(1, self.window * (100 - self.overlap_percent) // 100)
        start = self.first_frame
        while True:
            end = min(start + self.window - 1, self.last_frame)
            yield start, end
            if end == self.last_frame:
                return
            start += stride
