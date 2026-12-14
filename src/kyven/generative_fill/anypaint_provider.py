"""Transport for the local MOSS AnyPaint worker."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from kyven.cancellation import CancellationToken
from kyven.generative_fill.assets import bundle_ready, manifest_checksum
from kyven.generative_fill.models import ANYPAINT_PROVIDER_ID
from kyven.generative_fill.provider import KleinLanPaintProvider
from kyven.inpaint.models import InpaintCapabilities


def removal_guide_available(models_dir: Path) -> bool:
    """Only use an already installed, verified Big-LaMa checkpoint."""
    from kyven.models.catalog import ModelCatalog

    spec = ModelCatalog.builtin().get("big-lama-native")
    try:
        return spec.snapshot(models_dir)["installed"]
    except OSError:
        return False


class MossAnyPaintProvider(KleinLanPaintProvider):
    """Reuse the cancellable IPC transport. This process never imports Torch."""

    def __init__(self, models_dir: Path, device: str = "auto") -> None:
        super().__init__(models_dir, device)
        self.models = models_dir.resolve() / ANYPAINT_PROVIDER_ID
        self.runtime = self.runtime.with_name("moss-fill")
        self.python = self.runtime / (
            "venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python"
        )
        self.worker = self.worker.with_name("anypaint_worker.py")

    @property
    def capabilities(self) -> InpaintCapabilities:
        # A change in the available background estimator invalidates old renders.
        version = "1.1.1+lama" if removal_guide_available(self.models.parent) else "1.1.1"
        return InpaintCapabilities(
            ANYPAINT_PROVIDER_ID, "MOSS AnyPaint INT8", version,
            manifest_checksum(ANYPAINT_PROVIDER_ID), "Apache-2.0 weights, GPL-3.0 standalone worker",
            "https://huggingface.co/yijunwang2/moss-anypaint/blob/main/THIRD_PARTY_NOTICES.md", True, 8192,
        )

    def _bundle_ready(self) -> bool:
        return bundle_ready(self.models, verify=True, model_id=ANYPAINT_PROVIDER_ID)

    def is_installed(self) -> bool:
        return self.python.is_file() and self._bundle_ready()

    def stitch(self, generated: np.ndarray, source: np.ndarray, mask: np.ndarray,
               cancellation: CancellationToken) -> tuple[np.ndarray, dict]:
        from kyven.generative_fill.boundary import stitch_removal_edge

        cancellation.raise_if_cancelled()
        return stitch_removal_edge(generated, source, mask)
