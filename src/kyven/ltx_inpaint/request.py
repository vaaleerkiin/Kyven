from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_clean_plate.request import CleanPlateRequest


@dataclass(frozen=True)
class LtxInpaintRequest(CleanPlateRequest):
    task_name: ClassVar = "LTX Inpaint (Beta)"
    uses_mask: ClassVar[bool] = True
    long_edge: int = 1920
    prompt: str = ""
    crop_mode: str = "auto"
    window: int = 57
    guide_padding: int = 16
    edge_color_match: float = 1.0
    plate_match: float = 0.0

    @classmethod
    def from_payload(cls, payload: dict) -> LtxInpaintRequest:
        if payload.get("fill_method", "ltx") != "ltx":
            raise KyvenError(ErrorCode.INVALID_REQUEST, "LTX Inpaint (Beta) accepts only the ltx fill method.")
        request = super().from_payload(payload)
        if type(request.guide_padding) is not int or not 0 <= request.guide_padding <= 128:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Guide Expansion must be between 0 and 128 source pixels.")
        if type(request.edge_color_match) not in (int, float) or not 0 <= request.edge_color_match <= 1:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Edge Color Match must be between 0 and 1.")
        return request

    def guide_options(self) -> dict[str, int]:
        return {"guide_padding": self.guide_padding}
