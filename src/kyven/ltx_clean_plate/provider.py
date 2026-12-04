from dataclasses import replace
from pathlib import Path

from kyven.ltx_alpha.assets import ADAPTERS
from kyven.ltx_alpha.provider import AlphaProvider
from kyven.ltx_alpha.runtime import CLEAN_ID


class CleanPlateProvider(AlphaProvider):
    worker = Path(__file__).with_name("worker.py")
    task_name = "Clean Plate"
    capabilities = replace(AlphaProvider.capabilities, provider_id=CLEAN_ID,
                           display_name="LTX 2.5 Clean Plate", license_url=f"https://huggingface.co/{ADAPTERS[CLEAN_ID].repo}",
                           model_variant="22B distilled + Clean Plate 1.0")
