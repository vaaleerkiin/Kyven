from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest

DEFAULT_PROMPT = "An unoccupied view of the same location, with the original background, lighting and camera motion."


@dataclass(frozen=True)
class CleanPlateRequest(AlphaRequest):
    source_suffixes: ClassVar = {".exr"}
    mask_suffixes: ClassVar = {".exr", ".png"}
    task_name: ClassVar = "Clean Plate"
    window: int = 49
    prompt: str = DEFAULT_PROMPT

    @classmethod
    def from_payload(cls, payload):
        request = super().from_payload(payload)
        if not isinstance(request.prompt, str) or not 1 <= len(request.prompt.strip()) <= 4000:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Describe the empty scene in 1 to 4000 characters.")
        return request

    def inputs(self):
        yield from self.sources()
        if self.mask_pattern:
            yield from self.sources(self.mask_pattern)
