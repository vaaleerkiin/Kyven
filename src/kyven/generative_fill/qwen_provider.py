"""Transport for the local Qwen-Image-2512 Generative Fill worker."""

import hashlib

from kyven.generative_fill.boundary import stitch_removal_edge
from kyven.generative_fill.models import QWEN_PROVIDER_ID
from kyven.generative_fill.provider import KleinLanPaintProvider
from kyven.inpaint.models import InpaintCapabilities

WEIGHTS_SHA256 = "134aa66a4cb27b46e7528486a37d87736a03e48cea6ba88e5de2068543ec6bcc"


class QwenImageProvider(KleinLanPaintProvider):
    def __init__(self, models_dir, device="auto"):
        super().__init__(models_dir, device)
        self.models = models_dir.resolve() / QWEN_PROVIDER_ID
        self.worker = self.worker.with_name("qwen_worker.py")

    @property
    def capabilities(self):
        return InpaintCapabilities(
            QWEN_PROVIDER_ID, "Qwen-Image-2512 Q4_K_M", "0.1.0", WEIGHTS_SHA256,
            "Apache-2.0 weights",
            "https://huggingface.co/unsloth/Qwen-Image-2512-GGUF", True, 8192,
        )

    def is_installed(self):
        return self.python.is_file() and all((self.models / asset).is_file() for asset in (
            "qwen-image-2512-Q4_K_M.gguf",
            "pipeline/model_index.json",
            "pipeline/transformer/config.json",
        ))

    def _bundle_ready(self):
        if not self.is_installed():
            return False
        with (self.models / "qwen-image-2512-Q4_K_M.gguf").open("rb") as weights:
            digest = hashlib.sha256()
            for block in iter(lambda: weights.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == WEIGHTS_SHA256

    def stitch(self, generated, source, mask, cancellation):
        cancellation.raise_if_cancelled()
        return stitch_removal_edge(generated, source, mask)
