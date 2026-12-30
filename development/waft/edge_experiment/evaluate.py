"""Apply the experiment to cached vectors. Original matte always comes from Original Premult."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import OpenEXR
from channels import motion
from shot import FRAMES, OUT, crop, read, reference, shot, srgb

from kyven.cancellation import CancellationToken
from kyven.refine.temporal_edge import Settings, prepare, recover, repair, sample, step


def save(path: Path, rgba: np.ndarray) -> None:
    OpenEXR.File({}, {"RGBA": np.ascontiguousarray(rgba)}).write(str(path))
    if not np.array_equal(read(path), rgba):
        raise ValueError(f"Float EXR readback failed on {path}")


def metric(frames: dict, images: dict, flows: dict) -> dict:
    # Same correspondences for all methods. Foreground sampled before compositing.
    values = {key: [] for key in images}
    for i in list(FRAMES)[:-1]:
        a = frames[i].alpha
        y, x = np.where((a > 0.2) & (a < 0.9))
        if not len(y):
            continue
        xy = np.stack((x, y), axis=-1).astype(np.float32)
        q, w = step(xy, flows[i, i + 1], flows[i + 1, i])
        b = sample(frames[i + 1].alpha, q)
        valid = (w > 0.5) & (b > 0.2) & (b < 0.9) & (np.abs(b - a[y, x]) < 0.15)
        if not valid.any():
            continue
        for key, seq in images.items():
            src = seq[i][y[valid], x[valid]] / a[y[valid], x[valid], None]
            dst = sample(seq[i + 1], q[valid]) / b[valid, None]
            values[key].append(np.abs(srgb(src) - srgb(dst)).mean(axis=-1) * 255)
    return {
        key: {"count": len(v), "mean": float(v.mean()), "p95": float(np.percentile(v, 95))}
        for key, arr in values.items()
        if arr and (v := np.concatenate(arr)).size
    }


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--motion-exr", type=Path, help="Directory containing motion.####.exr, full HD"
    )
    parser.add_argument("--extend-size", type=int, default=16)
    parser.add_argument("--temporal-radius", type=int, default=2)
    parser.add_argument("--temporal-strength", type=float, default=0.85)
    parser.add_argument("--preserve-core", type=float, default=0.98)
    parser.add_argument("--inner-band", type=int, default=0)
    args = parser.parse_args()
    out = args.out
    cfg = Settings(
        args.extend_size,
        args.temporal_radius,
        args.temporal_strength,
        args.preserve_core,
        args.inner_band,
    )
    meta = json.loads((out / "waft.json").read_text())
    box = meta["box"]
    roi = crop(box)
    token = CancellationToken()
    cv2.setNumThreads(4)
    start = perf_counter()
    inputs = {n: shot(n) for n in FRAMES}
    raw = {
        (i, j): (
            motion(args.motion_exr / f"motion.{i:04}.exr", roi, j - i)
            if args.motion_exr
            else np.load(out / f"uv.{i}.{j}.npy")
        )
        for i in FRAMES
        for j in (i - 1, i + 1)
        if j in FRAMES
    }
    io = perf_counter() - start
    start = perf_counter()
    frames = {
        n: prepare(rgb[roi].copy(), a[roi].copy(), cfg, token) for n, (rgb, a) in inputs.items()
    }
    prior = perf_counter() - start
    start = perf_counter()
    flows = {(i, j): repair(frames[i], frames[j], v, raw[j, i]) for (i, j), v in raw.items()}
    repair_time = perf_counter() - start
    times, writes, baseline = [], [], []
    images = {k: {} for k in ("original", "fba", "spatial", "waft")}
    usage = []
    for n, (rgb, a) in inputs.items():
        start = perf_counter()
        fg, maps = recover(n, frames, flows, cfg, token)
        full = np.where(a[..., None] > 0, rgb, 0)
        full[roi] = fg
        pm = full * a[..., None]
        times.append(perf_counter() - start)
        start = perf_counter()
        original = rgb * a[..., None]
        baseline.append(perf_counter() - start)
        core = frames[n].core
        if not np.array_equal(full[roi][core], rgb[roi][core]):
            raise ValueError(f"Core changed on frame {n}")
        start = perf_counter()
        for name, result in (("straight", full), ("premult", pm)):
            save(out / f"{name}.{n:04}.exr", np.dstack((result, a)))
        np.save(out / f"weights.{n}.npy", maps)
        writes.append(perf_counter() - start)
        # Benchmarks and FBA references are read only after the estimate is complete.
        images["original"][n] = original[roi].copy()
        images["fba"][n] = reference(n, a)[roi].copy()
        images["waft"][n] = pm[roi].copy()
        images["spatial"][n] = frames[n].spatial * a[roi][..., None]
        mask = (a[roi] > 0.02) & (a[roi] < cfg.preserve_core)
        usage.append(maps[mask])
        np.save(out / f"spatial.{n}.npy", frames[n].spatial)
        print(n, round(times[-1], 3), "s, mean contributions", usage[-1].mean(axis=0), flush=True)

    def stats(w: np.ndarray) -> dict:
        if not len(w):
            return {"count": 0}
        return {
            "count": len(w),
            "mean_direct": float(w[:, 0].mean()),
            "mean_inward": float(w[:, 1].mean()),
            "direct_over_5pct": float((w[:, 0] > 0.05).mean()),
            "temporal_over_5pct": float((w.sum(axis=1) > 0.05).mean()),
        }

    hand = (
        crop((900 - box[0], 487 - box[1], 1006 - box[0], 512 - box[1]))
        if (box[0] <= 900 and box[1] <= 487 and box[2] >= 1006 and box[3] >= 512)
        else None
    )
    post = (prior + repair_time + sum(times)) / len(FRAMES)
    report = {
        "settings": vars(cfg),
        "box": box,
        "n": len(FRAMES),
        "post_s_per_frame": post,
        "total_warm_s_per_frame": post + meta["seconds_per_output"],
        "premult_s_per_frame": np.mean(baseline),
        "read_and_validate_s": io,
        "write_and_verify_s": sum(writes),
        "preparation_s": prior,
        "repair_s": repair_time,
        "solve_s": times,
        "usage": stats(np.concatenate(usage)),
        "edge_interframe_delta_8bit": metric(frames, images, flows),
    }
    if hand:
        a = frames[45].alpha[hand]
        w = np.load(out / "weights.45.npy")[hand]
        report["hand45"] = stats(w[(a > 0.02) & (a < cfg.preserve_core)])
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
