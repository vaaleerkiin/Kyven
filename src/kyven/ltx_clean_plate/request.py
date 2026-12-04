from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest

DEFAULT_PROMPT = "An unoccupied view of the same location, with the original background, lighting and camera motion."
FILL_METHODS = {"auto": "Auto Remove", "described": "Describe Background", "ltx": "LTX Clean Plate"}
FILL_MODELS = {"auto": "big-lama-native", "described": "ltx-2.5-inpaint", "ltx": "ltx-2.5-clean-plate"}


@dataclass(frozen=True)
class CleanPlateRequest(AlphaRequest):
    source_suffixes: ClassVar = {".exr"}
    mask_suffixes: ClassVar = {".exr", ".png"}
    task_name: ClassVar = "Clean Plate"
    edge_color_match: ClassVar[float] = 0.0
    window: int = 49
    prompt: str = DEFAULT_PROMPT
    plate_match: float = 1.0
    # Existing API clients and saved graphs retain the adapter they originally requested.
    fill_method: str = "ltx"

    @classmethod
    def from_payload(cls, payload):
        request = super().from_payload(payload)
        if not isinstance(request.prompt, str) or len(request.prompt) > 4000:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "The prompt must be text of up to 4000 characters.")
        if type(request.plate_match) not in (int, float) or not 0 <= request.plate_match <= 1:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Match Source Plate must be a number from 0 to 1.")
        if not isinstance(request.fill_method, str) or request.fill_method not in FILL_METHODS:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Choose auto, described or ltx as the clean plate fill method.")
        return replace(request, prompt=cls.prompt) if not request.prompt.strip() else request

    def inputs(self):
        yield from self.sources()
        if self.mask_pattern:
            yield from self.sources(self.mask_pattern)

    def working_sizes(self, size: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        content, canvas = super().working_sizes(size)
        if self.fill_method == "auto":
            from kyven.inpaint.providers.big_lama import symmetric_modulo_padding

            width, height = content
            left, right, top, bottom = symmetric_modulo_padding(width, height)
            canvas = width + left + right, height + top + bottom
        return content, canvas

    def guide_options(self) -> dict[str, int]:
        return {}
