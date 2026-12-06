"""Private ComfyUI nodes for lossless, local-only frame exchange."""
import os
from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy.nested_tensor import NestedTensor
from torch.nn.functional import max_pool2d


class LoadFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": "frames.npz"})}}

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "load"
    CATEGORY = "kyven/internal"

    def load(self, filename):
        if filename != Path(filename).name or not filename.endswith(".npz"):
            raise ValueError("Expected a sequence filename in the job input directory.")
        with np.load(Path(folder_paths.get_input_directory()) / filename, allow_pickle=False) as data:
            frames = data["rgb"]
            masks = data["mask"]
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[:3] != masks.shape:
            raise ValueError("Source and mask must have the same frame and canvas dimensions.")
        return torch.from_numpy(frames).float() / 255, torch.from_numpy(masks).float() / 255


class SaveFrames:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "filename": ("STRING", {"default": "frames.npy"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "kyven/internal"
    OUTPUT_NODE = True

    def save(self, images, filename):
        if filename != Path(filename).name or not filename.endswith(".npy"):
            raise ValueError("Expected a sequence filename in the job output directory.")
        path = Path(folder_paths.get_output_directory()) / filename
        partial = path.with_suffix(".tmp")
        with partial.open("wb") as stream:
            np.save(stream, images.detach().cpu().numpy(), allow_pickle=False)
        os.replace(partial, path)
        return ()


class SeedPlate:
    """Anchor MiniMax's video target to the original plate outside the edit."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"target": ("LATENT",), "source": ("LATENT",), "mask": ("MASK",)}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "seed"
    CATEGORY = "kyven/internal"

    def seed(self, target, source, mask):
        template, audio = target["samples"].unbind()
        video = source["samples"]
        counts = [FRAME_PER_TOKEN[slot % len(FRAME_PER_TOKEN)] for slot in range(video.shape[2])]
        spatial_factor = 16
        canvas = tuple(axis * spatial_factor for axis in video.shape[-2:])
        if video.shape != template.shape or tuple(mask.shape) != (sum(counts), *canvas):
            raise ValueError(f"H3 plate or mask grid mismatch: {video.shape}, {template.shape}, {mask.shape}")
        # A latent slot represents one or four source frames. Mark it editable
        # if any source pixel in the causal frame group is covered by the guide.
        groups = [part.amax(dim=0) for part in mask.split(counts, dim=0)]
        reduced = max_pool2d(torch.stack(groups).unsqueeze(1).float(), spatial_factor)
        video_noise_mask = reduced.movedim(1, 0).unsqueeze(0)
        noise = NestedTensor((video_noise_mask, torch.zeros_like(audio)))
        return ({**target, "samples": NestedTensor((video, audio)), "noise_mask": noise},)


NODE_CLASS_MAPPINGS = {
    "KyvenH3LoadFrames": LoadFrames,
    "KyvenH3SaveFrames": SaveFrames,
    "KyvenH3SeedPlate": SeedPlate,
}
