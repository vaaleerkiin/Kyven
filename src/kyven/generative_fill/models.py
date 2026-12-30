"""Validated settings shared by the CLI, scheduler and Nuke adapter."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kyven.errors import ErrorCode, KyvenError
from kyven.generative_fill.prompts import (
    DEFAULT_SYSTEM_PROMPT,
    is_standalone_addition,
    removal_with_addition,
)
from kyven.inpaint.models import InpaintRequest
from kyven.media import validate_output_paths

PROVIDER_ID = "flux2-klein-4b-q4-lanpaint"
MOSS_PROVIDER_ID = "moss-sft-int8-edit-lanpaint"
BASE_PROVIDER_ID = "flux2-klein-base-4b-q4-lanpaint"
MAGE_PROVIDER_ID = "mage-flow-edit-turbo-q6"
QWEN_PROVIDER_ID = "qwen-image-2512-q4"
ANYPAINT_PROVIDER_ID = "moss-anypaint-int8"
NATIVE_FILL_PROVIDERS = (MAGE_PROVIDER_ID, ANYPAINT_PROVIDER_ID)
FILL_PROVIDERS = (PROVIDER_ID, MOSS_PROVIDER_ID, BASE_PROVIDER_ID, *NATIVE_FILL_PROVIDERS)


def _invalid(message: str) -> None:
    raise KyvenError(ErrorCode.INVALID_REQUEST, message)


@dataclass(frozen=True, slots=True)
class FillSettings:
    prompt: str = ""
    seed: int = 42
    steps: int = 4
    working_size: int = 768
    thinking_steps: int = 2
    step_size: float = 0.2
    friction: float = 15.0
    strength: float = 8.0
    beta: float = 1.0
    early_stop: int = 1
    vae_tile_size: int = 256
    timeout_seconds: int = 1800
    oom_retry: bool = True
    color_match: float = 1.0
    color_match_mode: str = "auto"
    color_match_radius: int = 64
    blend_margin: int = 0
    mask_overlap: int = 32
    seamless_blend: str = "auto"
    seam_repair: str = "off"
    seam_width: int = 24
    moss_guidance: float = 4.0
    native_postprocess: bool = False
    mage_detail_pass: bool = True
    mage_detail_strength: float = .35
    flux_detail_pass: bool = False
    flux_detail_strength: float = .35
    flux_background_guide: bool = False
    mage_focus_small_additions: bool = False
    focus_small_additions: bool = True
    mask_mode: str = "binary"
    operation: str = "auto"

    def validate(self) -> None:
        if self.operation not in ("auto", "remove", "replace", "add", "modify"):
            _invalid("Choose Auto, Remove, Replace, Add or Modify for the edit.")
        if (not isinstance(self.prompt, str) or len(self.prompt) > 16000
                or (not self.prompt.strip() and self.operation != "remove")):
            _invalid("Enter a prompt of 1 to 16000 characters.")
        for name, low, high in (
            ("mask_overlap", 0, 128),
            ("seam_width", 4, 64),
            ("color_match_radius", 0, 256),
            ("blend_margin", 0, 128),
            ("seed", 0, 2**32 - 1), ("steps", 2, 50), ("working_size", 256, 2048),
            ("thinking_steps", 1, 8), ("early_stop", 0, 30),
            ("vae_tile_size", 128, 512), ("timeout_seconds", 30, 7200),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                _invalid(f"{name} must be an integer between {low} and {high}.")
        for name, low, high in (
            ("mage_detail_strength", .10, .65),
            ("flux_detail_strength", .10, .65),
            ("moss_guidance", 1.0, 10.0),
            ("color_match", 0.0, 1.0),
            ("step_size", 0.001, 1.0), ("friction", 0.1, 50.0),
            ("strength", 0.1, 32.0), ("beta", 0.01, 4.0),
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                _invalid(f"{name} must be between {low} and {high}.")
        if self.early_stop >= self.steps:
            _invalid("LanPaint early stop must be smaller than the diffusion step count.")
        if type(self.oom_retry) is not bool:
            _invalid("OOM retry must be a boolean.")
        if type(self.native_postprocess) is not bool:
            _invalid("Native postprocessing must be a boolean.")
        if type(self.mage_detail_pass) is not bool:
            _invalid("Mage detail pass must be a boolean.")
        if type(self.mage_focus_small_additions) is not bool:
            _invalid("Mage small addition crop must be a boolean.")
        if type(self.focus_small_additions) is not bool:
            _invalid("Auto Crop Small Additions must be a boolean.")
        if self.mask_mode not in ("binary", "alpha", "full_frame"):
            _invalid("Sampling mask must be binary, alpha or full_frame.")
        if type(self.flux_detail_pass) is not bool:
            _invalid("FLUX detail pass must be a boolean.")
        if type(self.flux_background_guide) is not bool:
            _invalid("FLUX background guide must be a boolean.")
        if self.color_match_mode not in {"auto", "context", "background", "off"}:
            _invalid("Color matching must be auto, context, background or off.")
        if self.seamless_blend not in {"auto", "on", "off"}:
            _invalid("Seamless blending must be auto, on or off.")
        if self.seam_repair not in {"auto", "neural", "blend", "off"}:
            _invalid("Boundary repair must be auto, neural, blend or off.")

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, provider_id: str = "") -> FillSettings:
        if provider_id == ANYPAINT_PROVIDER_ID:
            payload = {"steps": 8, "mask_mode": "alpha", "mask_overlap": 0,
                       "working_size": 512, "seamless_blend": "off", **payload}
        elif provider_id in (MOSS_PROVIDER_ID, BASE_PROVIDER_ID, QWEN_PROVIDER_ID):
            payload = {"steps": 20, **payload}
        allowed = cls.__dataclass_fields__
        unknown = set(payload) - set(allowed)
        if unknown:
            _invalid(f"Unknown generative fill settings: {', '.join(sorted(unknown))}")
        result = cls(**payload)
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class GenerativeFillRequest(InpaintRequest):
    provider_id: str = PROVIDER_ID
    context_padding: int = 256
    fill: FillSettings = field(default_factory=FillSettings)
    preserve_input_mask: bool = True

    def validate(self) -> None:
        InpaintRequest.validate(self)
        self.fill.validate()
        if self.provider_id == ANYPAINT_PROVIDER_ID:
            if self.fill.mask_mode != "alpha":
                _invalid("MOSS AnyPaint requires a connected Mask and alpha mode.")
            if self.model_mask is not None or self.fill.blend_margin:
                _invalid("MOSS AnyPaint uses one artist mask. Omit model_mask and blend_margin.")
        elif self.fill.operation != "auto":
            _invalid("Explicit edit operations require MOSS AnyPaint.")
        if self.fill.mask_mode == "alpha" and self.provider_id not in NATIVE_FILL_PROVIDERS:
            _invalid("Mask alpha requires MOSS AnyPaint or Mage-Flow Edit Turbo.")
        if self.provider_id != MAGE_PROVIDER_ID and self.fill.working_size > 1024:
            _invalid("Processing resolutions above 1024 are currently supported only for Mage.")
        if self.provider_id not in (*FILL_PROVIDERS, QWEN_PROVIDER_ID) or not self.preserve_input_mask:
            _invalid("Generative Fill requires a supported fill model and strict mask preservation.")
        if self.quality_mode != "standard":
            _invalid("LaMa refinement is not available for Generative Fill.")
        if self.mask_grow < 0:
            _invalid("Generative Fill model mask grow cannot be negative.")
        if not self.preprocess_mask:
            _invalid("Generative Fill requires mask preprocessing; grow remains independent of compositing.")
        if self.fill.native_postprocess and self.patch_output is None:
            _invalid("Native postprocessing requires a patch output path.")
        if self.lab_output is not None:
            validate_output_paths(
                (self.source, self.mask, self.model_mask, self.output, self.mask_output, self.patch_output),
                (self.lab_output,),
            )

    @property
    def lab_output(self) -> Path | None:
        if self.fill.native_postprocess and self.patch_output is not None:
            return self.patch_output.with_name(self.patch_output.stem + ".lab.png")
        return None

    @property
    def can_focus_addition(self) -> bool:
        if self.crop_mode != "auto" or self.fill.mask_mode == "full_frame":
            return False
        if self.provider_id == ANYPAINT_PROVIDER_ID:
            return self.fill.focus_small_additions and (
                self.fill.operation == "add"
                or (self.fill.operation == "auto" and is_standalone_addition(self.fill.prompt))
            )
        return (self.fill.mage_focus_small_additions and self.provider_id == MAGE_PROVIDER_ID
                and is_standalone_addition(self.fill.prompt))

    def canonical(self) -> dict[str, Any]:
        common = InpaintRequest.canonical(self)
        settings = asdict(self.fill)
        if self.provider_id != ANYPAINT_PROVIDER_ID:
            settings.pop("operation")
        else:
            for name in ("thinking_steps", "early_stop", "step_size", "friction", "strength",
                         "beta", "vae_tile_size", "moss_guidance"):
                settings.pop(name)
        if self.fill.mask_mode == "binary":
            settings.pop("mask_mode")
        elif self.fill.mask_mode == "alpha":
            common.update(mask_grow=0, mask_threshold=0)
            settings["mask_overlap"] = 0
        if self.provider_id != ANYPAINT_PROVIDER_ID or not self.can_focus_addition:
            settings.pop("focus_small_additions")
        if self.provider_id != MAGE_PROVIDER_ID or not self.can_focus_addition:
            settings.pop("mage_focus_small_additions")
        if removal_with_addition(self.fill.prompt):
            common["fill_compound_edit_version"] = 1
        if self.provider_id in NATIVE_FILL_PROVIDERS or not self.fill.flux_background_guide:
            settings.pop("flux_background_guide")
        if not self.fill.native_postprocess:
            settings.pop("native_postprocess")
        else:
            common.update(edge_softness=0, edge_color_match=0)
            settings.update(blend_margin=0, color_match=1.0, color_match_mode="off",
                            color_match_radius=64, seamless_blend="off", seam_repair="off", seam_width=24)
            if self.provider_id in NATIVE_FILL_PROVIDERS:
                common.update(mask_grow=0, mask_threshold=0)
                settings["mask_overlap"] = 0
            else:
                common["fill_native_stitch_version"] = 3
        if self.provider_id != MAGE_PROVIDER_ID:
            settings.pop("mage_detail_pass")
            settings.pop("mage_detail_strength")
        if self.provider_id in NATIVE_FILL_PROVIDERS or not self.fill.flux_detail_pass:
            settings.pop("flux_detail_pass")
            settings.pop("flux_detail_strength")
        if self.provider_id == PROVIDER_ID:
            settings.pop("moss_guidance")
        return {**common, "fill": settings,
                "preserve_input_mask": True, "fill_mask_sampling_version": 2}


@dataclass(frozen=True, slots=True)
class EnhancePromptRequest:
    prompt: str
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_new_tokens: int = 192
    temperature: float = 0.6
    top_p: float = 0.9
    seed: int = 42
    timeout_seconds: int = 600
    provider_id: str = PROVIDER_ID
    context: GenerativeFillRequest | None = None
    work_dir: str | None = None

    def validate(self) -> None:
        if self.provider_id not in FILL_PROVIDERS:
            _invalid("Choose a supported prompt enhancement model.")
        if self.work_dir is not None and (not isinstance(self.work_dir, str) or not Path(self.work_dir).is_absolute()):
            _invalid("Use an absolute prompt cache directory.")
        if self.context is not None and self.context.provider_id != self.provider_id:
            _invalid("Prompt context must use the selected Generative Fill model.")
        if not isinstance(self.prompt, str) or not self.prompt.strip() or len(self.prompt) > 16000:
            _invalid("Enter a prompt of 1 to 16000 characters.")
        if not isinstance(self.system_prompt, str) or len(self.system_prompt) > 16000:
            _invalid("The Qwen system prompt must contain at most 16000 characters.")
        for name in ("max_new_tokens", "seed", "timeout_seconds"):
            if type(getattr(self, name)) is not int:
                _invalid(f"Qwen {name} must be an integer.")
        if not 16 <= self.max_new_tokens <= 512:
            _invalid("Qwen output length must be between 16 and 512 tokens.")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            _invalid("Qwen temperature must be between 0 and 2.")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            _invalid("Qwen top-p must be greater than 0 and at most 1.")
        if not 0 <= self.seed < 2**32 or not 30 <= self.timeout_seconds <= 1800:
            _invalid("Qwen seed or timeout is out of range.")

    def canonical(self) -> dict[str, Any]:
        settings = asdict(self)
        settings.pop("work_dir")
        settings.pop("context")
        if self.context is not None:
            settings["context"] = self.context.canonical()
        return settings


def working_dimensions(width: int, height: int, maximum: int) -> tuple[int, int]:
    """Fit a crop to a bounded canvas, aligned to Klein's 16-pixel grid."""
    scale = min(1.0, maximum / max(width, height))
    return tuple(max(16, math.ceil(value * scale / 16) * 16) for value in (width, height))
