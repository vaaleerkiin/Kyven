"""Functional checks run in Kyven's external interpreter during runtime setup."""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path


def verify_torch_install(probe: list[str], repair: list[str], *, repair_required: bool) -> None:
    """Run a fresh verification process and repair the model package if necessary."""
    env = None
    if os.name == "nt":
        from kyven.server.bootstrap import reset_inherited_dll_directory

        # A Windows child inherits SetDllDirectory even when given a clean PATH.
        reset_inherited_dll_directory()
        windows = Path(os.environ["SystemRoot"])
        path = os.pathsep.join(map(str, (Path(probe[0]).parent, windows / "System32", windows)))
        env = {**os.environ, "PATH": path}
    if not repair_required:
        if subprocess.run(probe, env=env, capture_output=True, check=False).returncode == 0:
            return
        if os.name == "nt":
            # Reinstalling SAM or TAPNet cannot repair a failure in PyTorch itself.
            subprocess.run([probe[0], "-I", "-c", "import torch"], env=env, check=True)
    subprocess.run(repair, check=True)
    subprocess.run(probe, env=env, check=True)


def _prepare_windows_torch() -> None:
    if os.name == "nt":
        from kyven.server.bootstrap import reset_inherited_dll_directory

        reset_inherited_dll_directory()
        import torch  # noqa: F401 - load before OpenEXR, torchvision or SAM initializes native DLLs


def check_opencv() -> None:
    import cv2

    version("opencv-python")
    try:
        version("opencv-python-headless")
    except PackageNotFoundError:
        pass
    else:
        raise RuntimeError("Two OpenCV distributions own cv2 in the shared runtime.")
    if not callable(getattr(cv2, "connectedComponentsWithStats", None)):
        raise TypeError("OpenCV connected components is unavailable.")


def check_dependencies(package: str) -> None:
    from packaging.requirements import Requirement

    for spec in requires(package) or ():
        requirement = Requirement(spec)
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        actual = version(requirement.name)
        if not requirement.specifier.contains(actual, prereleases=True):
            raise RuntimeError(f"{package} requires {requirement}, found {actual}")


def check_tracking() -> None:
    _prepare_windows_torch()
    import OpenEXR  # noqa: F401
    import torchvision  # noqa: F401
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP  # noqa: F401
    from tapnet.torch.tapir_model import TAPIR  # noqa: F401

    check_opencv()
    check_dependencies("tapnet")


def check_sam2() -> None:
    _prepare_windows_torch()
    from sam2.build_sam import build_sam2, build_sam2_hq_video_predictor  # noqa: F401
    from sam2.modeling.sam2_hq_base import SAM2HQBase  # noqa: F401

    check_opencv()
    check_dependencies("HQ-SAM-2")
    if sys.platform == "win32":
        import numpy as np
        import torch
        from sam2 import _C

        if not _C.__file__.endswith(tuple(EXTENSION_SUFFIXES)):
            raise RuntimeError(f"Expected a compiled SAM 2 extension, found {_C.__file__}")
        diagonal = np.eye(2, dtype=np.uint8)
        _, areas = _C.connected_components_cpu(diagonal, connectivity=4)
        if sorted(areas.tolist()) != [0, 1, 1]:
            raise RuntimeError("SAM 2 returned incorrect full-resolution matte components.")
        check_sam2_hole_fill("cpu")
        if torch.cuda.is_available():
            check_sam2_hole_fill("cuda")
            _check_sam2_cuda_memory_attention()


def _check_sam2_cuda_memory_attention() -> None:
    import torch
    from sam2.modeling.sam.transformer import RoPEAttention

    # The tracking memory layers have a 256-wide head, including when keys
    # contain multiple frames and unrotated object-pointer tokens.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"(?s).*Flash Attention kernel failed.*",
                                category=UserWarning)
        layer = RoPEAttention(embedding_dim=256, num_heads=1, rope_k_repeat=True,
                              feat_sizes=(2, 2)).to(device="cuda", dtype=dtype).eval()
        query = torch.ones((1, 4, 256), device="cuda", dtype=dtype)
        memory = torch.ones((1, 9, 256), device="cuda", dtype=dtype)
        result = layer(query, memory, memory, num_k_exclude_rope=1)
        if result.shape != query.shape or not torch.isfinite(result).all():
            raise RuntimeError("SAM 2 CUDA memory attention produced invalid output.")


def check_sam2_hole_fill(device: str) -> None:
    import torch
    from sam2.utils.misc import fill_holes_in_mask_scores

    mask = torch.ones((1, 1, 7, 9), device=device)
    mask[:, :, :2, :3] = -1
    mask[:, :, 3, 5] = mask[:, :, 4, 6] = -1
    expected = mask.clone()
    expected[:, :, 3, 5] = expected[:, :, 4, 6] = 0.1
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"(?s).*Skipping the post-processing step.*",
                                category=UserWarning)
        filled = fill_holes_in_mask_scores(mask, max_area=2)
    if not torch.equal(filled, expected):
        raise RuntimeError(f"SAM 2 hole filling returned incorrect scores on {device}.")
