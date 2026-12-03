"""Prepare the render worker's imports and its empty prompt with the linked interpreter."""
from __future__ import annotations

import importlib
import runpy
import sys
from pathlib import Path


def main(core: Path, encoder: str, prompt: Path) -> None:
    if not sys.pycache_prefix or sys.dont_write_bytecode:
        raise RuntimeError("Alpha Gen setup requires a writable private bytecode cache.")
    worker = runpy.run_path(str(Path(__file__).with_name("worker.py")))
    worker["initialize"](core)
    for name in ("comfy.samplers", "comfy.utils", "comfy_extras.nodes_lt", "OpenEXR", "PIL.Image",
                 "kyven_ltx_library.iclora", "kyven_ltx_library.tiled_fusion_sampler"):
        importlib.import_module(name)
    import comfy.sd
    import torch

    cache = Path(comfy.sd.__cached__)
    if not cache.is_relative_to(sys.pycache_prefix) or not cache.is_file():
        raise RuntimeError(f"Could not write Python bytecode to {sys.pycache_prefix}")
    with torch.inference_mode():
        worker["empty_conditioning"](encoder, prompt)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
