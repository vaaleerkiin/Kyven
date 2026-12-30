"""Local foreground colour prior for Smart Edge Extend. No Torch import at startup."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.refine.models import RefinementCapabilities

MODEL_ID = "background-matting-v2"


class BackgroundMattingProvider:
    def __init__(self, checkpoint: Path, checksum: str, device: str = "auto") -> None:
        self.checkpoint = checkpoint
        self.requested_device = device
        self.device = "cpu"
        self._model = None
        self.capabilities = RefinementCapabilities(
            MODEL_ID, "BackgroundMattingV2 MobileNetV2", "1", checksum, "MIT",
            "https://github.com/PeterL1n/BackgroundMattingV2/blob/master/LICENSE",
            supports_cpu=True, supports_tiling=False, minimum_vram_mb=2048,
        )

    def unload(self) -> None:
        self._model = None
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()

    def _load(self, torch: object, device: str) -> None:
        if self._model is not None and self.device == device:
            return
        if (not self.checkpoint.is_file()
                or cached_file_sha256(self.checkpoint) != self.capabilities.model_checksum):
            raise KyvenError(
                ErrorCode.MODEL_NOT_FOUND, "Missing or invalid BackgroundMattingV2 weights.",
                str(self.checkpoint), True,
                "Install BackgroundMattingV2 in Model Manager or turn off AI assistance.",
            )
        self.device = device
        self._model = torch.jit.load(str(self.checkpoint), map_location=device).eval()

    def predict(
        self, source: np.ndarray, background: np.ndarray, token: CancellationToken,
    ) -> tuple[np.ndarray, np.ndarray]:
        token.raise_if_cancelled()
        try:
            import torch
        except (ImportError, OSError) as exc:
            raise KyvenError(
                ErrorCode.DEPENDENCY_MISSING, "BackgroundMattingV2 needs PyTorch.",
                str(exc), True, "Install the Kyven core runtime or turn off AI assistance.",
            ) from exc
        device = "cuda" if self.requested_device != "cpu" and torch.cuda.is_available() else "cpu"
        while True:
            try:
                self._load(torch, device)
                with torch.inference_mode():
                    return self._forward(source, background, token)
            except RuntimeError as exc:
                if device != "cuda" or "out of memory" not in str(exc).lower():
                    raise KyvenError(
                        ErrorCode.INFERENCE_FAILED, "BackgroundMattingV2 failed.", str(exc),
                        True, "Verify the model and inputs or turn off AI assistance.",
                    ) from exc
            self.unload()
            token.raise_if_cancelled()
            token.report_progress(.35, "Insufficient GPU memory. Retrying on CPU")
            device = "cpu"

    def _forward(self, source, background, token):
        import torch
        from torch.nn import functional as F

        h, w = source.shape[:2]
        # Bound the neural pass. The linear solve and the user's matte stay full resolution.
        scale = min(1.0, 2048 / max(h, w))
        height, width = max(1, round(h * scale)), max(1, round(w * scale))
        padded_h = max(64, (height + 3) // 4 * 4)
        padded_w = max(64, (width + 3) // 4 * 4)

        def encode(rgb):
            values = torch.from_numpy(rgb).permute(2, 0, 1)[None]
            if scale < 1:
                values = F.interpolate(values, (height, width), mode="area")
            x = values.to(self.device).clamp(0, 1)
            x = torch.where(x <= .0031308, 12.92*x, 1.055*x.pow(1/2.4) - .055)
            return F.pad(x, (0, padded_w-width, 0, padded_h-height), mode="replicate")

        token.raise_if_cancelled()
        self._model.refine_sample_pixels = min(80_000, padded_h * padded_w)
        alpha, rgb = self._model(encode(source), encode(background))[:2]
        token.raise_if_cancelled()
        rgb = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))
        prediction = torch.cat((rgb, alpha), dim=1)[:, :, :height, :width].cpu()
        if scale < 1:
            prediction = F.interpolate(prediction, (h, w), mode="bilinear", align_corners=False)
        result = prediction[0].permute(1, 2, 0).numpy()
        if result.shape != (h, w, 4) or not np.isfinite(result).all():
            raise KyvenError(ErrorCode.INFERENCE_FAILED, "Invalid BackgroundMattingV2 prediction.")
        return result[..., :3], result[..., 3]
