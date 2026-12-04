from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest

DEFAULT_PROMPT = "An unoccupied view of the same location, with the original background, lighting and camera motion."


@dataclass(frozen=True)
class CleanPlateRequest(AlphaRequest):
    source_suffixes: ClassVar = {".exr"}
    mask_suffixes: ClassVar = {".exr", ".png"}
    task_name: ClassVar = "Clean Plate"
    edge_color_match: ClassVar[float] = 0.0
    window: int = 49
    prompt: str = DEFAULT_PROMPT
    plate_match: float = 1.0
    # Older clients include this field. Clean Plate always uses its own LTX adapter.
    fill_method: str = "ltx"

    @classmethod
    def from_payload(cls, payload):
        request = super().from_payload(payload)
        if not isinstance(request.prompt, str) or len(request.prompt) > 4000:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "The prompt must be text of up to 4000 characters.")
        if type(request.plate_match) not in (int, float) or not 0 <= request.plate_match <= 1:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Match Source Plate must be a number from 0 to 1.")
        if request.fill_method not in ("ltx", "auto", "described"):
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Use ltx as the Clean Plate fill method.")
        prompt = request.prompt if request.prompt.strip() else cls.prompt
        return replace(request, fill_method="ltx", prompt=prompt)

    def inputs(self):
        yield from self.sources()
        if self.mask_pattern:
            yield from self.sources(self.mask_pattern)

    def guide_options(self) -> dict[str, int]:
        return {}
