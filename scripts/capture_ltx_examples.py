"""Run the PF0061 examples and the pavement-fracture trial through the local Kyven Server."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

import numpy as np
from ltx_example_plate import (
    FIRST,
    FPS,
    FRAMES,
    LAST,
    ROOT,
    SIZE,
    WORK,
    digest,
    display_rgb,
    frame_path,
    prepare,
)
from PIL import Image

sys.path.insert(0, str(ROOT / "src"))

from kyven.client import KyvenClient
from kyven.ltx_alpha import runtime
from kyven.ltx_alpha.service import AlphaService
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.ltx_inpaint.service import LtxInpaintService
from kyven.models.catalog import ModelCatalog
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager

EMPTY = ("Empty suburban parking lot in daylight. Unbroken fine-grained gray asphalt, painted white parking lines, "
         "the raised curb, grass, leafless trees and brick buildings behind it. The handheld camera pans right.")
HOODIE = ("A runner in a bright high-visibility lemon-yellow hooded sports jacket and dark blue jeans runs through "
          "the parking lot. The yellow windbreaker has textured nylon fabric, a black zip and long yellow sleeves. "
          "The jacket wraps his moving body, with soft folds opening and closing at his elbows.")
CRACK = ("A deep open black earthquake fissure runs diagonally across this patch of asphalt. Broken angular slabs "
         "have chipped, light gray rims with a dark cavity between them. The main fracture forks into two smaller "
         "cracks. A runner briefly steps across the damaged pavement in daylight.")
CONE = ("A single upright bright orange traffic cone with two white reflective bands and a wide black square rubber "
        "base stands on the parking lot asphalt. The whole traffic cone is clearly visible, with warm daylight on its "
        "orange plastic and a soft contact shadow at the base. The runner passes in front of the stationary cone.")
CASES = {
    "alpha": ("ltx_alpha", "locator", None),
    "clean-plate": ("ltx_clean_plate", "removal-shadow", EMPTY),
    "remove": ("ltx_inpaint", "removal-shadow", EMPTY),
    "change": ("ltx_inpaint", "wardrobe", HOODIE),
    "add": ("ltx_inpaint", "cone", CONE),
    "fracture-test": ("ltx_inpaint", "crack", CRACK),
}


def verify_frame(case: str, mask_name: str, frame: int, result: dict) -> dict:
    output = Path(result["output_pattern"] % frame)
    _, channels = images.read_exr(output)
    with Image.open(frame_path(mask_name, frame)) as matte:
        mask = np.asarray(matte) > 0
    assert mask.shape == SIZE[::-1] and mask.any()
    if case == "alpha":
        alpha = channels["A"].astype(np.float32)
        assert alpha.shape == mask.shape and np.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1
        foreground = alpha >= .5
        partial = (alpha > .01) & (alpha < .99)
        assert foreground.any() and partial.any()
        pixels = np.rint(alpha * 255).astype(np.uint8)
        stats = {"foreground_at_half": int(foreground.sum()), "fractional_01_99": int(partial.sum()),
                 "foreground_inside_locator": round(float(mask[foreground].mean()), 6)}
    else:
        _, source = images.read_exr(frame_path("linear", frame, "exr"))
        _, support = images.read_exr(result["support_pattern"] % frame)
        assert set(channels) == set(source) and np.array_equal(support["A"], mask)
        assert channels["A"].tobytes() == source["A"].tobytes()
        changed = np.zeros_like(mask)
        for c in "RGB":
            assert channels[c].shape == source[c].shape and channels[c].dtype == source[c].dtype
            assert np.isfinite(channels[c]).all() and channels[c][~mask].tobytes() == source[c][~mask].tobytes()
            changed |= channels[c] != source[c]
        assert changed[mask].any()
        pixels = display_rgb(np.stack(images.color(channels), axis=-1).astype(np.float32))
        stats = {"selected": int(mask.sum()), "changed_inside": int(changed[mask].sum()),
                 "changed_outside": int(changed[~mask].sum()), "source_alpha_bit_exact": True}
    preview = frame_path(case, frame)
    Image.fromarray(pixels).save(preview, compress_level=1)
    return {"frame": frame, **stats, "exr_sha256": digest(output), "mask_sha256": digest(frame_path(mask_name, frame)),
            "preview_sha256": digest(preview)}


def capture(case: str, client: KyvenClient) -> None:
    task, mask_name, prompt = CASES[case]
    source = "plate/plate.%04d.png" if case == "alpha" else "linear/linear.%04d.exr"
    payload = {"source_pattern": str(WORK / source), "first_frame": FIRST, "last_frame": LAST, "fps": FPS,
               "output_dir": str(WORK / "jobs" / case), "crop_mode": "auto",
               "context_padding": {"alpha": 48, "change": 224}.get(case, 96),
               "mask_pattern": str(WORK / mask_name / (mask_name + ".%04d.png")), "window": 49, "overlap_percent": 50,
               "long_edge": {"alpha": 1152, "add": 1024, "fracture-test": 1024}.get(case, 1280),
               "seed": 17 if case == "change" else 42}
    if prompt is not None:
        payload["prompt"] = prompt
    if case in ("clean-plate", "remove"):
        payload["plate_match"] = 1.
    if task == "ltx_inpaint":
        payload["guide_padding"] = {"remove": 16, "change": 0, "add": 2, "fracture-test": 4}[case]
        payload["edge_color_match"] = {"remove": 1., "change": 0., "add": .15, "fracture-test": .25}[case]
    origins = None
    if case in ("add", "fracture-test"):
        from ltx_example_track import prepare_tracks, tile_mask_layer, tile_source_layer

        origins = prepare_tracks(mask_name)
        layer = tile_mask_layer(mask_name)
        source_layer = tile_source_layer(mask_name)
        payload.update(source_pattern=str(WORK / source_layer / (source_layer + ".%04d.exr")),
                       mask_pattern=str(WORK / layer / (layer + ".%04d.png")), crop_mode="full")
        if case == "add":
            payload["window"] = 17
    print(f"{case}: submitting frames {FIRST}-{LAST}", flush=True)
    start = time.monotonic()
    submit = getattr(client, "submit_" + task)
    job = client.wait(submit(payload), timeout_seconds=3600, poll_seconds=.5)
    if job["status"] != "succeeded":
        raise RuntimeError(f"{case}: {job['error']}")
    result = job["result"]
    (WORK / case).mkdir(exist_ok=True)
    full = result
    if origins is not None:
        from ltx_example_track import restore_outputs

        full = restore_outputs(result, origins, mask_name)
    frames = [verify_frame(case, mask_name, frame, full) for frame in FRAMES]
    repeat = client.wait(submit(payload), timeout_seconds=180, poll_seconds=.25)
    assert repeat["status"] == "succeeded" and repeat["result"]["cached"]
    assert repeat["result"]["output_pattern"] == result["output_pattern"]
    record = {"case": case, "request": payload, "result": result, "frames": frames, "repeat_cached": True,
              "full_frame_pattern": full["output_pattern"], "tracked_origins": origins}
    (WORK / f"{case}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{case}: verified {len(frames)} full frames and cache in {time.monotonic() - start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, help="Prepare sources from the original MP4 before running")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    if args.clip:
        prepare(args.clip)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ids = {"ltx_alpha": runtime.PROVIDER_ID, "ltx_clean_plate": runtime.CLEAN_ID, "ltx_inpaint": runtime.INPAINT_ID}
    models = ROOT / "models"
    for case in args.cases:
        runtime.configuration(models, model_id=ids[CASES[case][0]])
    catalog = ModelCatalog.builtin()
    registry = catalog.registry(models, "auto")
    manager = JobManager(SegmentService(registry), alpha_service=AlphaService(registry, models),
                         clean_plate_service=CleanPlateService(registry, models),
                         ltx_inpaint_service=LtxInpaintService(registry, models))
    token = secrets.token_hex(24)
    server = KyvenServer(ServerConfig(token=token, models_dir=models, port=0), manager, registry, catalog)
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", token)
        for case in args.cases:
            if case in ("clean-plate", "remove", "change"):
                from ltx_example_masks import prepare_removal_mattes

                prepare_removal_mattes()
                if case in ("clean-plate", "remove"):
                    from ltx_example_shadow import prepare_shadow_mattes

                    prepare_shadow_mattes()
            elif case != "alpha":
                from ltx_example_masks import prepare_ground_masks

                prepare_ground_masks()
            capture(case, client)
    finally:
        server.shutdown()
        registry.unload_all()


if __name__ == "__main__":
    main()
