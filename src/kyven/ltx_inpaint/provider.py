from dataclasses import replace
from pathlib import Path

from kyven.ltx_alpha.assets import ADAPTERS
from kyven.ltx_alpha.provider import AlphaProvider
from kyven.ltx_alpha.runtime import INPAINT_ID


class LtxInpaintProvider(AlphaProvider):
    worker = Path(__file__).with_name("worker.py")
    task_name = "Inpaint (Beta)"
    capabilities = replace(AlphaProvider.capabilities, provider_id=INPAINT_ID,
                           display_name="LTX 2.5 Inpaint (Beta)", model_variant="22B distilled + In/Outpainting 0.9",
                           model_checksum=ADAPTERS[INPAINT_ID].sha256,
                           license_url=f"https://huggingface.co/{ADAPTERS[INPAINT_ID].repo}")
