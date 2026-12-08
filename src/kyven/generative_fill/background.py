"""Reconstruct background at removal edges before sampling the FLUX interior."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from kyven.generative_fill.canvas import resize_mask_coverage


def background_guide(
    source: Image.Image, selected: np.ndarray, models_dir: Path, work_dir: Path | None = None,
) -> tuple[Image.Image, np.ndarray, np.ndarray] | None:
    """Return a conditioning plate, the remaining sampling mask and FLUX mix."""
    import cv2

    from kyven.cancellation import CancellationToken
    from kyven.errors import ErrorCode, KyvenError
    from kyven.inpaint.models import InpaintRequest
    from kyven.inpaint.providers.big_lama import BigLamaProvider
    from kyven.models.catalog import ModelCatalog

    if not selected.any() or selected.all():
        return None
    distance = cv2.distanceTransform(selected.astype(np.uint8), cv2.DIST_L2, 5)
    depth = float(distance.max())
    if depth < 3:
        return None
    spec = ModelCatalog.builtin().get("big-lama-native")
    provider = BigLamaProvider(str(spec.path(models_dir)), spec.sha256, device="cpu")
    work = source.copy()
    work.thumbnail((768, 768), Image.Resampling.LANCZOS)
    mask = Image.fromarray(selected.astype(np.uint8) * 255)
    with TemporaryDirectory(prefix="kyven-flux-background-", dir=work_dir) as directory:
        folder = Path(directory)
        request = InpaintRequest(folder / "source.png", folder / "mask.png", folder / "result.png")
        reduced_mask = resize_mask_coverage(mask, work.size)
        # An edit can reach the frame edge. Give the network matching image
        # and mask padding so the removed subject cannot reappear as context.
        touches_border = (reduced_mask[0].any() or reduced_mask[-1].any()
                          or reduced_mask[:, 0].any() or reduced_mask[:, -1].any())
        pad = 32 if touches_border else 0
        if pad:
            padding = ((pad, pad), (pad, pad))
            padded = np.pad(np.asarray(work), (*padding, (0, 0)), mode="reflect")
            Image.fromarray(padded).save(request.source)
            reduced_mask = np.pad(reduced_mask, padding, mode="reflect")
        else:
            work.save(request.source)
        Image.fromarray(reduced_mask.astype(np.uint8) * 255).save(request.mask)
        try:
            clean = provider.predict(request, CancellationToken()).rgb
        except KyvenError as exc:
            if exc.code == ErrorCode.MODEL_NOT_FOUND:
                raise RuntimeError("Reconstruct Background First requires Big-LaMa Native. "
                                   "Install or repair it in Model Manager, or turn the option off.") from exc
            raise
        finally:
            provider.unload()

    if pad:
        clean = clean[pad:-pad, pad:-pad]
    reconstructed = Image.fromarray(clean).resize(source.size, Image.Resampling.LANCZOS)
    plate = Image.composite(reconstructed, source, mask)
    width = min(24.0, depth * 0.4)
    # The latent grid can change several pixels either side of the sample mask.
    # Return continuously to the conditioning plate across that transition.
    weight = np.clip((distance - width * 0.5) / width, 0, 1)
    weight = weight * weight * (3 - 2 * weight)
    return plate, distance > width, weight
