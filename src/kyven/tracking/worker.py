"""File-based Nuke tracking worker. The host can cancel by stopping the process."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def bake(request):
    import cv2
    import numpy as np

    from .maps import mesh_triangles, mesh_warp, write_uv

    height, width = request["shape"]
    reference = np.asarray(request["reference_points"], np.float32)
    if request.get("mesh"):
        triangles = mesh_triangles(reference)
    else:
        y, x = np.indices((height, width), dtype=np.float32)
        pixels = np.stack((x, y), axis=-1)
    output = Path(request["output"])
    output.mkdir(parents=True, exist_ok=True)
    for index, (frame, points) in enumerate(zip(request["frames"], request["points"])):
        current = np.asarray(points, np.float32)
        if request.get("mesh"):
            enabled = np.asarray(request["enabled"][index], dtype=bool)
            xys, valid = mesh_warp((height, width), reference, current, triangles,
                                   enabled, request["stabilize"])
        else:
            if not cv2.isContourConvex(current) or cv2.contourArea(current) < 1:
                raise ValueError(f"Invalid surface corners at frame {frame}.")
            src, dst = (reference, current) if request["stabilize"] else (current, reference)
            matrix = cv2.getPerspectiveTransform(src, dst)
            # Homogeneous denominator can vanish on the horizon of a perspective plane.
            denominator = pixels[..., 0] * matrix[2, 0] + pixels[..., 1] * matrix[2, 1] + matrix[2, 2]
            xys = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(height, width, 2)
            valid = np.abs(denominator) > 1e-8
        # Nuke's STMap samples normalized pixel centers across the image extent.
        u = (xys[..., 0] + .5) / width
        v = 1 - (xys[..., 1] + .5) / height
        valid &= np.isfinite(u) & np.isfinite(v)
        coverage = valid & (u >= -1e-6) & (u <= 1 + 1e-6) & (v >= -1e-6) & (v <= 1 + 1e-6)
        write_uv(output / f"uv.{frame:04d}.exr", np.stack((u, v), axis=-1), coverage,
                 request.get("pixel_aspect", 1.0), domain=valid)
        print(f"Frame {frame}", flush=True)
    return {}


def main():
    if os.name == "nt":
        import ctypes

        # A Windows child can inherit the host's SetDllDirectory setting even
        # with a clean PATH. Keep Nuke's DLLs out of the Python image codecs.
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        if request.get("fit_mask"):
            from .solve import mask_surface_corners, read_frame

            result = {"corners": mask_surface_corners(read_frame(request["fit_mask"]))}
        elif request.get("seed"):
            from .solve import feature_points, read_frame, reference_mask

            source = read_frame(request["source"][0])
            matte = read_frame(request["region"]) if request.get("region") else None
            region = reference_mask(source.shape, request.get("roi"), matte)
            holdout = read_frame(request["holdout"][0]) if request["holdout"] else None
            seeds, _ = feature_points(source, region, request["limit"], 12, holdout)
            if not len(seeds):
                raise ValueError("Track Area contains no trackable features on the reference.")
            result = {"points": seeds.tolist(), "height": source.shape[0]}
        elif request.get("bake"):
            result = bake(request)
        elif request.get("track_uv"):
            from .maps import track_uv

            result = track_uv(request)
        elif request.get("vector_map"):
            from .maps import compose_vectors

            result = compose_vectors(request)
        elif request.get("invert_uv"):
            from .maps import bake_inverse

            result = bake_inverse(request)
        else:
            from .solve import track

            ai = None
            if checkpoint := request.get("checkpoint"):
                from .tapir import BootsTapir, TapNextPlusPlus

                model = request.get("tracking_model", "BootsTAPIR")
                print(f"Stage Loading {model}", flush=True)
                ai = {"BootsTAPIR": BootsTapir, "TAPNext++": TapNextPlusPlus}[model](
                    checkpoint, request.get("process_resolution"))
            if request.get("refine"):
                from .refine import refine
                result = refine(request, ai)
            else:
                result = track(request, ai)
    except ImportError as exc:
        raise RuntimeError("Install the tracking dependencies in Kyven Python: "
                           "opencv-python-headless and OpenEXR.") from exc
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
