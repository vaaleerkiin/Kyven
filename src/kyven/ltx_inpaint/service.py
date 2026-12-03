from pathlib import Path

from kyven.ltx_alpha.runtime import INPAINT_ID
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.ltx_inpaint.color_match import match_edge_color
from kyven.ltx_inpaint.provider import LtxInpaintProvider


class LtxInpaintService(CleanPlateService):
    """Run the inpainting adapter and composite onto the native, linear source."""

    model_id = INPAINT_ID
    result_pattern = "inpaint.%04d.exr"
    recipe_files = (*CleanPlateService.recipe_files, LtxInpaintProvider.worker,
                    Path(__file__).with_name("guide.py"), Path(__file__).with_name("color_match.py"))
    color_match = staticmethod(match_edge_color)
