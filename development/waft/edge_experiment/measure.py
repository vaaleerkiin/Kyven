"""One model per process. FBA timing is optional, local non-commercial test only."""

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from shot import BOX, FRAMES, OUT, ROOT, crop, linear, shot, srgb


def waft(device: str) -> tuple[torch.jit.ScriptModule, str]:
    # Same .cat repacking as development/waft/tools/repair_devices.py, in RAM only.
    folder = ROOT / "plugins/Cattery/WAFT"
    name = "WAFT.cat" if device == "cuda" else "WAFT_FP32.cat"
    digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    manifest = json.loads((folder / "model-manifest.json").read_text())
    if digest != manifest["models"][name]["sha256"]:
        raise ValueError(f"{name} does not match model-manifest.json")
    archive = io.BytesIO()
    with zipfile.ZipFile(folder / name) as original, zipfile.ZipFile(archive, "w") as output:
        for key in original.namelist():
            output.writestr(key, original.read(key))
    archive.seek(0)
    return torch.jit.load(archive, map_location=device).eval(), digest


@torch.inference_mode()
def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fba-noncommercial", action="store_true")
    parser.add_argument("--box", nargs=4, type=int, default=BOX, metavar=("X", "Y", "R", "B"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--nuke-roi", type=Path, help="Use exported context box from review.nk")
    args = parser.parse_args()
    if args.nuke_roi:
        x, y, r, t = json.loads(args.nuke_roi.read_text())
        args.box = [int(x), 1080 - int(t), int(r), 1080 - int(y)]
        if args.out == OUT:
            parser.error("Provide a new --out folder for the review ROI")
    roi = crop(args.box)
    fba = args.fba_noncommercial
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    gpu = device == "cuda"
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    start = time.perf_counter()
    if fba:
        path = ROOT / ".runtime/fba/FBA-NON-COMMERCIAL-TEST.pt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model = torch.jit.load(str(path), map_location=device).eval()
    else:
        model, digest = waft(device)
    load = time.perf_counter() - start
    frames = {}
    for n in FRAMES:
        rgb, a = shot(n)
        frames[n] = rgb[roi].copy(), a[roi].copy()

    def predict(i: int, j: int) -> np.ndarray:
        src, a = frames[i]
        target = a[..., None] if fba else srgb(frames[j][0])
        x = np.concatenate((srgb(src), target), axis=-1)
        tensor = torch.from_numpy(x).permute(2, 0, 1).contiguous()[None].to(device)
        y = model(tensor)[0].permute(1, 2, 0).contiguous().cpu().numpy()
        if fba:
            return np.where(y[..., 3:] > 0.5, src, linear(y[..., :3])) * a[..., None]
        return y

    pairs = (
        [(n, n) for n in FRAMES]
        if fba
        else [(n + d, n + 1 - d) for n in list(FRAMES)[:-1] for d in (0, 1)]
    )
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(2):
        predict(*pairs[0])
    warmup = time.perf_counter() - start
    print(device, "loaded", load, "warmup", warmup, flush=True)
    times = []
    for i, j in pairs:
        start = time.perf_counter()
        y = predict(i, j)
        times.append(time.perf_counter() - start)
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite result {i} -> {j}")
        print(i, j, y.shape, y.min(), y.max(), round(times[-1], 4), flush=True)
        if not fba:
            np.save(args.out / f"uv.{i}.{j}.npy", y)
    report = {
        "sha256": digest,
        "box": args.box,
        "device": device,
        "torch": torch.__version__,
        "load_s": load,
        "warmup_two_s": warmup,
        "seconds": times,
        "mean_s": sum(times) / len(times),
        "seconds_per_output": sum(times) / len(FRAMES),
    }
    if gpu:
        report.update(
            gpu=torch.cuda.get_device_name(),
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        )
    name = "fba-NON-COMMERCIAL-TEST" if fba else "waft"
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    run()
