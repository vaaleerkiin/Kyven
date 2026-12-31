"""Opt-in CUDA comparison of a full LTX decode and a recovered streamed decode."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def interrupt_worker(job: dict) -> None:
    """Use seeded latents in place of the transformer, then interrupt the real decoder."""
    from kyven.ltx_alpha import worker

    worker.initialize(Path(job["core"]))
    import numpy as np
    import torch

    width, height = job["canvas"]
    count = job["last_frame"] - job["first_frame"] + 1
    steps = max(2, 1 + (count - 1 + 7) // 8)
    with torch.inference_mode():
        samples = torch.randn(1, 128, steps, height // 32, width // 32, generator=torch.Generator().manual_seed(7))
        vae = worker._load_vae(job["models"]["vae"])
        rgb = vae.decode(samples).reshape(-1, height, width, 3)
        np.save(Path(job["scratch"]) / "reference.npy", rgb[:count, :, :, 0].float().cpu().numpy())
        del rgb
        worker._load_vae = lambda path: vae
        worker._sample = lambda *args: samples

        def interrupt(fraction, message):
            if message.startswith(f"Decoding alpha {count // 2}/"):
                os._exit(22)

        worker.progress = interrupt
        worker._render(job)
        raise AssertionError("The decoder should have been interrupted")


def qualify(width: int, height: int, count: int) -> None:
    import numpy as np
    import OpenEXR

    from kyven.cancellation import CancellationToken
    from kyven.errors import KyvenError
    from kyven.ltx_alpha import runtime
    from kyven.ltx_alpha.provider import AlphaProvider
    from kyven.ltx_alpha.worker import source_matte

    if width % 32 or height % 32 or min(width, height) < 64 or count < 2:
        raise ValueError("Use dimensions divisible by 32, at least 64 × 64 and two or more frames.")
    models = ROOT / "models"
    config = runtime.configuration(models)
    folder = runtime.directory(models)
    with TemporaryDirectory(prefix="alpha-qa-") as directory:
        root = Path(directory)
        stage = root / "matte"
        stage.mkdir()
        job = {"scratch": str(root), "stage": str(stage), "core": config["core"],
               "bytecode": str(runtime.bytecode_directory(folder, config)),
               "models": {"vae": str(runtime.weight_paths(config)["vae"])},
               "first_frame": 1001, "last_frame": 1000 + count, "canvas": [width, height],
               "processing_roi": [0, 0, width, height], "content_size": [width, height],
               "source_size": [width, height], "decode_key": "qualification",
               "decode_checkpoint": str(root / "samples.safetensors")}
        engine = AlphaProvider("cuda")
        engine.worker = Path(__file__).resolve()
        try:
            engine.generate(config["python"], job, CancellationToken())
        except KyvenError as exc:
            if len(list(stage.glob("*.exr"))) != count // 2 or "saved" not in exc.message:
                raise RuntimeError(exc.technical_detail) from exc
        else:
            raise AssertionError("Expected a worker crash")
        # A fresh worker has only the VAE and the checkpoint. No sampling inputs.
        engine.worker = None
        job["stage"] = str(root / "retry")
        Path(job["stage"]).mkdir()
        try:
            result = engine.generate(config["python"], job, CancellationToken())
        except KyvenError as exc:
            raise RuntimeError(exc.technical_detail) from exc
        assert result["resumed_decode"]
        reference = np.load(root / "reference.npy")
        assert reference.shape == (count, height, width)
        for index, red in enumerate(reference):
            path = Path(job["stage"]) / f"alpha.{1001 + index:04d}.exr"
            actual = OpenEXR.File(str(path)).channels()["A"].pixels
            expected = source_matte(red, tuple(job["processing_roi"]), (width, height), (width, height))
            np.testing.assert_array_equal(actual, expected, err_msg=path.name)
        print(f"{count} identical {width}x{height} alpha EXRs after interruption at {count // 2}. {result}")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        interrupt_worker(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--width", type=int, default=192)
        parser.add_argument("--height", type=int, default=128)
        parser.add_argument("--frames", type=int, default=700)
        args = parser.parse_args()
        qualify(args.width, args.height, args.frames)
