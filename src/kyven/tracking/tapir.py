"""Optional, streaming BootsTAPIR proposals for the reference tracker."""
from __future__ import annotations

import cv2
import numpy as np

from .solve import read_frame


def _image(source):
    return source if isinstance(source, np.ndarray) else read_frame(source, color=True)


class TapNextPlusPlus:
    """Run the official 256-pixel streaming model once per source frame."""

    def __init__(self, checkpoint, resolution=None):
        import torch
        from tapnet.tapnext.tapnext_torch import TAPNext
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP

        if not torch.cuda.is_available():
            raise RuntimeError("TAPNext++ needs CUDA. Choose Classical for CPU tracking.")
        # Map the training checkpoint so unused optimizer tensors do not occupy host RAM.
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        weights = bundle.get("state_dict", bundle)
        with torch.device("meta"):
            network = TAPNext(image_size=(256, 256))
        network.load_state_dict({k.removeprefix("tapnext."): v for k, v in weights.items()},
                                assign=True)
        device = torch.device("cuda")
        self.model = TAPNextPP(network.eval().to(device), device, input_resolution=resolution or 256)

    def initialize(self, path, seeds, shape):
        self.reference = _image(path)
        self.seeds = seeds

    def reset(self):
        _, _, self.state = self.model.track_frame(self.reference, query_points_xy=self.seeds)

    def predict(self, path):
        points, visible, self.state = self.model.track_frame(_image(path),
                                                             state=self.state)
        return points, visible


class BootsTapir:
    def __init__(self, checkpoint, resolution=None):
        try:
            import torch
            import torchvision  # noqa: F401 - Initialize before importing TAPNet.
            from tapnet.torch import tapir_model
        except ImportError as exc:
            raise RuntimeError("AI Hybrid needs PyTorch, torchvision and Google TAPNet "
                               "installed in the Kyven Python environment.") from exc
        self.resolution = resolution or 384
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("AI Hybrid requires a CUDA-capable PyTorch runtime. "
                               "Select Classical to track on CPU.")
        self.device = torch.device("cuda")
        self.model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval().to(self.device)

    def image(self, path):
        rgb = _image(path)
        height, width = self.size
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        return self.torch.from_numpy(rgb).to(self.device)[None, None].float() / 127.5 - 1

    def initialize(self, path, seeds, shape):
        height, width = shape
        self.size = tuple(max(32, round(self.resolution * edge / max(shape) / 8) * 8) for edge in shape)
        self.scale = np.array([self.size[1] / width, self.size[0] / height])
        yx = ((seeds + .5) * self.scale)[:, ::-1]
        queries = np.column_stack((np.zeros(len(seeds)), yx))
        with self.torch.inference_mode():
            self.reference = self.image(path)
            grids = self.model.get_feature_grids(self.reference, is_training=False)
            query_tensor = self.torch.as_tensor(
                queries[None], device=self.device, dtype=self.torch.float32)
            self.features = self.model.get_query_features(
                self.reference, is_training=False, query_points=query_tensor,
                feature_grids=grids)
        self.count = len(seeds)

    def reset(self):
        import tree

        state = self.model.construct_initial_causal_state(
            self.count, len(self.features.resolutions) - 1)
        self.context = tree.map_structure(lambda value: value.to(self.device), state)
        self._predict(self.reference)

    def _predict(self, image):
        with self.torch.inference_mode():
            grids = self.model.get_feature_grids(image, is_training=False)
            result = self.model.estimate_trajectories(
                self.size, is_training=False, feature_grids=grids, query_features=self.features,
                query_points_in_video=None, query_chunk_size=32, causal_context=self.context,
                get_causal_context=True)
            self.context = result["causal_context"]
            tracks = result["tracks"][-1][0, :, 0].cpu().numpy()
            visibility = ((1 - result["occlusion"][-1].sigmoid())
                          * (1 - result["expected_dist"][-1].sigmoid()))[0, :, 0].cpu().numpy()
        return tracks / self.scale - .5, visibility

    def predict(self, path):
        return self._predict(self.image(path))
