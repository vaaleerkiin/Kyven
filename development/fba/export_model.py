"""Export the official FBA weights for local NON-COMMERCIAL TEST use in Nuke."""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def squared_distances(seeds: Tensor) -> Tensor:
    """Approximate nearest trimap seed via jump flooding, for both classes."""
    h, w = seeds.shape[-2:]
    y = torch.arange(h, device=seeds.device).view(1, 1, h, 1).expand_as(seeds)
    x = torch.arange(w, device=seeds.device).view(1, 1, 1, w).expand_as(seeds)
    ny = torch.where(seeds, y, -10000)
    nx = torch.where(seeds, x, -10000)
    best = ((ny - y).square() + (nx - x).square())
    # 255 pixels covers almost five standard deviations of the widest Gaussian.
    for step in [128, 64, 32, 16, 8, 4, 2, 1, 1]:
        if step >= max(h, w):
            continue
        py = F.pad(ny, [step, step, step, step], value=-10000.0)
        px = F.pad(nx, [step, step, step, step], value=-10000.0)
        for dy in [0, step, 2 * step]:
            for dx in [0, step, 2 * step]:
                if dx == step and dy == step:
                    continue
                cy = py[:, :, dy:dy+h, dx:dx+w]
                cx = px[:, :, dy:dy+h, dx:dx+w]
                d = (cy - y).square() + (cx - x).square()
                closer = d < best
                ny = torch.where(closer, cy, ny)
                nx = torch.where(closer, cx, nx)
                best = torch.minimum(best, d)
    return best.float()


class EdgeExtend(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer("scales", 2 * torch.tensor([6.4, 25.6, 51.2]).square().view(1, 1, 3, 1, 1))

    def forward(self, rgba: Tensor) -> Tensor:
        rgb = rgba[:, :3]
        a = rgba[:, 3:4]
        # Return a foreground and a core mask. The Nuke group restores original
        # scene-linear pixels in the opaque core and copies the user's alpha.
        if bool(torch.all(a <= 0)):
            return torch.zeros_like(rgba)
        if bool(torch.all(a >= 1)):
            return torch.cat([rgb, torch.ones_like(a)], 1)
        h, w = a.shape[-2:]
        padded = F.pad(rgba, [0, (-w) % 8, 0, (-h) % 8], mode="replicate")
        src = padded[:, :3].clamp(0, 1)
        matte = padded[:, 3:4]
        outer = F.max_pool2d(matte, [1, 23], 1, [0, 11])
        outer = F.max_pool2d(outer, [23, 1], 1, [11, 0])
        inner = -F.max_pool2d(-matte, [1, 23], 1, [0, 11])
        inner = -F.max_pool2d(-inner, [23, 1], 1, [11, 0])
        bg = (outer <= .025) & (matte <= 0)
        core = inner > .975
        seeds = torch.cat([bg, core], 1)
        dist = squared_distances(seeds)
        guides = torch.exp(-dist.unsqueeze(2) / self.scales).flatten(1, 2)
        prediction = self.model(src, seeds.float(), (src - self.mean) / self.std, guides)
        fg = torch.where(bg, torch.zeros_like(src), prediction[:, 1:4])
        return torch.cat([fg, core.float()], 1)[:, :, :h, :w]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "weights", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if digest != "f3f8a2b6cefd7200368b6008a712468ed1debc6658693db31b0f719f658a2967":
        raise ValueError("Unexpected FBA checkpoint SHA-256.")
    sys.path.insert(0, str(args.checkout.resolve()))
    from networks.models import build_model

    torch.set_num_threads(2)
    model = build_model("default")
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    inputs = tuple(torch.zeros(1, c, 64, 64) for c in (3, 2, 3, 6))
    with torch.inference_mode():
        traced = torch.jit.trace(model, inputs)
        export = torch.jit.script(EdgeExtend(traced).eval())
        args.output.parent.mkdir(exist_ok=True, parents=True)
        export.save(str(args.output))
        shutil.copyfile(args.checkout / "LICENSE", args.output.with_suffix(".source-license.txt"))


if __name__ == "__main__":
    main()
