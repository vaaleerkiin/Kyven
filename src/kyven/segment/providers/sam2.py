"""Lazy SAM 2.1 image-segmentation provider."""

from __future__ import annotations

from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import RLock
from types import MethodType
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.segment.models import (
    ExecutionProfile,
    PointLabel,
    ProviderCapabilities,
    SegmentPrediction,
    SegmentRequest,
)
from kyven.segment.providers.base import SegmentationProvider
from kyven.segment_resolution import DEFAULT_RESOLUTION

if TYPE_CHECKING:
    from kyven.segment.video import VideoSegmentRequest, VideoSegmentResult


_HYDRA_CONFIG_LOCK = RLock()


def _key_frame_polish_neighbour(request: Any, produced_indices: set[int]) -> int | None:
    """Choose the nearest produced frame in the active propagation direction."""

    candidates = []
    if request.direction.value in {"forward", "both"}:
        candidates.append(request.key_index + 1)
    if request.direction.value in {"backward", "both"}:
        candidates.append(request.key_index - 1)
    return next((index for index in candidates if index in produced_indices), None)


def _make_standard_decoder_hq_predictor_compatible(model: Any) -> None:
    """Ignore the HQ-only predictor kwarg when the selected model has a standard decoder."""
    decoder = model.sam_mask_decoder
    original_forward = decoder.forward

    def compatible_forward(
        _decoder: Any,
        *args: Any,
        hq_token_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        del hq_token_only
        return original_forward(*args, **kwargs)

    decoder.forward = MethodType(compatible_forward, decoder)


class Sam2Provider(SegmentationProvider):
    """SAM 2.1 adapter with no import or VRAM use until prediction begins."""

    def __init__(
        self,
        checkpoint: str,
        model_config: str,
        device: str = "auto",
        expected_checksum: str | None = None,
        provider_id: str = "sam2",
        display_name: str = "SAM 2.1",
        hq: bool = False,
        minimum_vram_mb: int | None = None,
        license_url: str = "https://github.com/facebookresearch/sam2/blob/main/LICENSE",
    ) -> None:
        self._checkpoint = Path(checkpoint)
        self._model_config = model_config
        self._requested_device = device
        self._expected_checksum = expected_checksum
        self._provider_id = provider_id
        self._display_name = display_name
        self._hq = hq
        self._minimum_vram_mb = minimum_vram_mb
        self._license_url = license_url
        self._resolved_device = "unresolved"
        self._process_resolution = DEFAULT_RESOLUTION
        self._predictor: Any | None = None
        self._video_predictor: Any | None = None
        self._checkpoint_checksum: str | None = None

    @property
    def capabilities(self) -> ProviderCapabilities:
        checksum = self._checkpoint_checksum or self._calculate_checksum_if_present()
        try:
            runtime = version("HQ-SAM-2")
        except PackageNotFoundError:
            runtime = "unavailable"
        return ProviderCapabilities(
            provider_id=self._provider_id,
            display_name=self._display_name,
            provider_version=f"1/hq-sam-2-{runtime}",
            model_family="hq-sam2" if self._hq else "sam2",
            model_variant=self._model_config,
            model_checksum=checksum,
            license_name="Apache-2.0",
            license_url=self._license_url,
            supports_cpu=True,
            supports_points=True,
            supports_boxes=True,
            minimum_vram_mb=self._minimum_vram_mb,
            supported_profiles=(
                ExecutionProfile.LOW_MEMORY,
                ExecutionProfile.BALANCED,
                ExecutionProfile.QUALITY,
            ),
        )

    def _calculate_checksum_if_present(self) -> str:
        if self._checkpoint_checksum is not None:
            return self._checkpoint_checksum
        if not self._checkpoint.is_file():
            return "missing"
        digest = cached_file_sha256(self._checkpoint)
        if not self._expected_checksum or digest.lower() == self._expected_checksum.lower():
            self._checkpoint_checksum = digest
        return digest

    def _select_resolution(self, size: int) -> None:
        if size == self._process_resolution:
            return
        # The encoder, prompt grid and video memory share one image size.
        if self._predictor is not None or self._video_predictor is not None:
            self._release_models()
        self._process_resolution = size

    def _build_model(self, builder: Any) -> Any:
        """Build against Kyven's pinned configs; upstream HQ wheels omit their YAML files."""
        from hydra import initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        config_root = Path(__file__).parents[2] / "resources" / "models" / "sam2_configs"
        config_name = self._model_config.removeprefix("configs/")
        with _HYDRA_CONFIG_LOCK:
            GlobalHydra.instance().clear()
            try:
                with initialize_config_dir(
                    version_base="1.2",
                    config_dir=str(config_root),
                    job_name="kyven-sam2",
                ):
                    overrides = []
                    if self._process_resolution != DEFAULT_RESOLUTION:
                        overrides.append(f"model.image_size={self._process_resolution}")
                    model = builder(
                        config_name,
                        str(self._checkpoint),
                        device=self._resolved_device,
                        hydra_overrides_extra=overrides,
                    )
                    if model.image_size != self._process_resolution:
                        raise ValueError(f"SAM 2 did not apply Process Resolution {self._process_resolution}")
                    return model
            finally:
                GlobalHydra.instance().clear()

    def _load(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if self._video_predictor is not None:
            self._release_models()
        if not self._checkpoint.is_file():
            raise KyvenError(
                code=ErrorCode.MODEL_NOT_FOUND,
                message=f"SAM 2 checkpoint was not found: {self._checkpoint}",
                recoverable=True,
                suggested_action="Download a licensed SAM 2.1 checkpoint and pass its path.",
            )
        actual_checksum = self._calculate_checksum_if_present()
        if self._expected_checksum and actual_checksum.lower() != self._expected_checksum.lower():
            raise KyvenError(
                code=ErrorCode.MODEL_NOT_FOUND,
                message="The SAM 2 checkpoint checksum does not match the trusted manifest.",
                technical_detail=(
                    f"Expected {self._expected_checksum.lower()}, received {actual_checksum.lower()}."
                ),
                suggested_action="Delete the checkpoint and download it again from the official source.",
            )
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise KyvenError(
                code=ErrorCode.DEPENDENCY_MISSING,
                message="The optional SAM 2 runtime is not installed.",
                technical_detail=str(exc),
                recoverable=True,
                suggested_action="Install PyTorch and the official SAM 2 package.",
            ) from exc

        if self._requested_device == "auto":
            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._resolved_device = self._requested_device

        try:
            model = self._build_model(build_sam2)
            if not self._hq:
                _make_standard_decoder_hq_predictor_compatible(model)
            self._predictor = SAM2ImagePredictor(model)
            if self._process_resolution != DEFAULT_RESOLUTION:
                # The pinned image predictor hardcodes grids for a 1024px input.
                # Its transforms already use model.image_size, as does video.
                self._predictor._bb_feat_sizes = [
                    (model.image_size // stride,) * 2 for stride in (4, 8, 16)
                ]
            self._calculate_checksum_if_present()
            return self._predictor
        except Exception as exc:
            raise KyvenError(
                code=ErrorCode.INFERENCE_FAILED,
                message="SAM 2 could not be loaded.",
                technical_detail=str(exc),
                recoverable=True,
                suggested_action="Check the checkpoint, model config, device, and runtime versions.",
            ) from exc

    def _load_video(self) -> Any:
        if self._video_predictor is not None:
            return self._video_predictor
        if not self._checkpoint.is_file():
            raise KyvenError(
                code=ErrorCode.MODEL_NOT_FOUND,
                message=f"SAM 2 checkpoint was not found: {self._checkpoint}",
                suggested_action="Download the selected model from the trusted catalog.",
            )
        actual_checksum = self._calculate_checksum_if_present()
        if self._expected_checksum and actual_checksum.lower() != self._expected_checksum.lower():
            raise KyvenError(
                code=ErrorCode.MODEL_NOT_FOUND,
                message="The SAM 2 checkpoint checksum does not match the trusted manifest.",
            )
        try:
            import torch
            if self._hq:
                from sam2.build_sam import build_sam2_hq_video_predictor as builder
            else:
                from sam2.build_sam import build_sam2_video_predictor as builder
        except ImportError as exc:
            raise KyvenError(
                code=ErrorCode.DEPENDENCY_MISSING,
                message="The optional SAM 2 video runtime is not installed.",
                technical_detail=str(exc),
            ) from exc
        self._resolved_device = (
            "cuda" if self._requested_device == "auto" and torch.cuda.is_available() else self._requested_device
        )
        if self._resolved_device == "auto":
            self._resolved_device = "cpu"
        self._release_models()
        try:
            self._video_predictor = self._build_model(builder)
            return self._video_predictor
        except Exception as exc:
            raise KyvenError(
                code=ErrorCode.INFERENCE_FAILED,
                message="SAM 2 video predictor could not be loaded.",
                technical_detail=str(exc),
                recoverable=True,
                suggested_action="Try SAM 2.1 Tiny/Small or the Low Memory profile.",
            ) from exc

    def predict(
        self,
        request: SegmentRequest,
        cancellation: CancellationToken,
    ) -> SegmentPrediction:
        request.validate()
        cancellation.raise_if_cancelled()
        self._select_resolution(request.process_resolution)
        cancellation.report_progress(0.15, f"Loading SAM 2 at {request.process_resolution} px")
        predictor = self._load()

        image = np.array(Image.open(request.source).convert("RGB"), copy=True)
        point_coords = None
        point_labels = None
        if request.points:
            point_coords = np.asarray([(point.x, point.y) for point in request.points])
            point_labels = np.asarray(
                [1 if point.label is PointLabel.POSITIVE else 0 for point in request.points]
            )
        box = None
        if request.box is not None:
            box = np.asarray(
                [request.box.x0, request.box.y0, request.box.x1, request.box.y1]
            )
        try:
            import torch

            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self._resolved_device == "cuda"
                else nullcontext()
            )
            with torch.inference_mode(), autocast:
                cancellation.report_progress(0.30, "Encoding image with SAM 2")
                predictor.set_image(image)
                cancellation.raise_if_cancelled()
                cancellation.report_progress(0.75, "Predicting mask")
                masks, scores, logits = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=request.multimask_output,
                )
            cancellation.report_progress(0.88, "SAM 2 inference complete")
        except KyvenError:
            raise
        except Exception as exc:
            raise KyvenError(
                code=ErrorCode.INFERENCE_FAILED,
                message="SAM 2 segmentation failed.",
                technical_detail=str(exc),
                recoverable=True,
                suggested_action="Try the Low Memory profile or CPU device.",
            ) from exc

        best = int(np.argmax(scores))
        return SegmentPrediction(
            mask=np.asarray(masks[best], dtype=np.bool_),
            score=float(scores[best]),
            logits=np.asarray(logits[best], dtype=np.float32),
            metadata={
                "provider": self._provider_id,
                "model_config": self._model_config,
                "device": self._resolved_device,
                "profile": request.profile.value,
                "process_resolution": request.process_resolution,
            },
        )

    def propagate_video(
        self,
        request: VideoSegmentRequest,
        cancellation: CancellationToken,
    ) -> VideoSegmentResult:
        from kyven.segment.output import write_logits_npz_atomic, write_mask_png_atomic
        from kyven.segment.video import VideoDirection, VideoSegmentResult

        request.validate()
        cancellation.raise_if_cancelled()
        self._select_resolution(request.process_resolution)
        cancellation.report_progress(0.10, f"Loading SAM 2 video at {request.process_resolution} px")
        predictor = self._load_video()
        try:
            import torch

            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self._resolved_device == "cuda"
                else nullcontext()
            )
            outputs: dict[int, Path] = {}
            expected_outputs = len(request.output_frames())
            produced_indices: set[int] = set()
            polished_from_frame: int | None = None
            with torch.inference_mode(), autocast:
                cancellation.report_progress(0.18, "Initializing SAM 2 tracking state")
                state = predictor.init_state(
                    video_path=str(request.frames_dir),
                    offload_video_to_cpu=request.offload_video_to_cpu,
                    offload_state_to_cpu=request.offload_state_to_cpu,
                    async_loading_frames=True,
                )
                for correction in sorted(request.effective_corrections, key=lambda item: item.frame):
                    point_coords = (
                        np.asarray([(point.x, point.y) for point in correction.points])
                        if correction.points
                        else None
                    )
                    point_labels = (
                        np.asarray([
                            1 if point.label is PointLabel.POSITIVE else 0
                            for point in correction.points
                        ])
                        if correction.points
                        else None
                    )
                    box = (
                        np.asarray([
                            correction.box.x0,
                            correction.box.y0,
                            correction.box.x1,
                            correction.box.y1,
                        ])
                        if correction.box is not None
                        else None
                    )
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=correction.frame - request.first_frame,
                        obj_id=1,
                        points=point_coords,
                        labels=point_labels,
                        box=box,
                    )
                cancellation.report_progress(0.25, "Propagating masks")
                passes = []
                if request.key_index and request.direction in {VideoDirection.BACKWARD, VideoDirection.BOTH}:
                    passes.append((True, request.key_index))
                if request.direction in {VideoDirection.FORWARD, VideoDirection.BOTH}:
                    passes.append((False, request.last_frame - request.key_frame))
                # SAM 2 skips a reverse pass starting at index zero. Predict its key frame forward.
                for reverse, tracking_length in passes or [(False, 0)]:
                    for frame_index, _object_ids, mask_logits in predictor.propagate_in_video(
                        state,
                        start_frame_idx=request.key_index,
                        max_frame_num_to_track=tracking_length,
                        reverse=reverse,
                    ):
                        cancellation.raise_if_cancelled()
                        frame_logits = mask_logits[0].detach().cpu().float().numpy().squeeze()
                        mask = frame_logits > 0.0
                        output = request.output_for_index(frame_index)
                        write_mask_png_atomic(output, np.asarray(mask, dtype=np.bool_))
                        logits_output = request.logits_output_for_frame(
                            request.frame_number(frame_index)
                        )
                        if logits_output is not None:
                            write_logits_npz_atomic(logits_output, frame_logits)
                        outputs[frame_index] = output
                        produced_indices.add(frame_index)
                        cancellation.report_progress(
                            0.25 + 0.60 * len(produced_indices) / expected_outputs,
                            f"Propagated {len(produced_indices)}/{expected_outputs} frames",
                        )
                if request.polish_key_frame:
                    neighbour_index = _key_frame_polish_neighbour(
                        request,
                        produced_indices,
                    )
                    if neighbour_index is not None:
                        neighbour_frame = request.frame_number(neighbour_index)
                        cancellation.report_progress(
                            0.86,
                            f"Polishing key frame from frame {neighbour_frame}",
                        )
                        with Image.open(outputs[neighbour_index]) as image:
                            neighbour_mask = np.asarray(image.convert("L")) > 127
                        predictor.reset_state(state)
                        predictor.add_new_mask(
                            inference_state=state,
                            frame_idx=neighbour_index,
                            obj_id=1,
                            mask=neighbour_mask,
                        )
                        reverse = neighbour_index > request.key_index
                        for frame_index, _object_ids, mask_logits in predictor.propagate_in_video(
                            state,
                            start_frame_idx=neighbour_index,
                            max_frame_num_to_track=1,
                            reverse=reverse,
                        ):
                            cancellation.raise_if_cancelled()
                            if frame_index != request.key_index:
                                continue
                            frame_logits = mask_logits[0].detach().cpu().float().numpy().squeeze()
                            output = request.output_for_index(frame_index)
                            write_mask_png_atomic(output, frame_logits > 0.0)
                            logits_output = request.logits_output_for_frame(request.key_frame)
                            if logits_output is not None:
                                write_logits_npz_atomic(logits_output, frame_logits)
                            outputs[frame_index] = output
                            polished_from_frame = neighbour_frame
                            cancellation.report_progress(0.90, "Key frame polish complete")
                predictor.reset_state(state)
        except KyvenError:
            raise
        except Exception as exc:
            raise KyvenError(
                code=ErrorCode.INFERENCE_FAILED,
                message="SAM 2 video propagation failed.",
                technical_detail=str(exc),
                recoverable=True,
                suggested_action="Try a shorter range or the Low Memory profile.",
            ) from exc

        if not outputs:
            raise KyvenError(ErrorCode.INFERENCE_FAILED, "SAM 2 did not produce any tracking frames.")
        ordered = tuple(outputs[index] for index in sorted(outputs))
        produced_frames = [request.frame_number(index) for index in sorted(outputs)]
        return VideoSegmentResult(
            outputs=ordered,
            first_frame=min(produced_frames),
            last_frame=max(produced_frames),
            key_frame=request.key_frame,
            direction=request.direction,
            metadata={
                "provider": self._provider_id,
                "model_config": self._model_config,
                "device": self._resolved_device,
                "offload_video_to_cpu": request.offload_video_to_cpu,
                "process_resolution": request.process_resolution,
                "offload_state_to_cpu": request.offload_state_to_cpu,
                "correction_frames": [
                    correction.frame for correction in request.effective_corrections
                ],
                "key_frame_polished": polished_from_frame is not None,
                "key_frame_polish_source": polished_from_frame,
            },
        )

    def _release_models(self) -> None:
        self._predictor = None
        self._video_predictor = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            return

    def unload(self) -> None:
        """Drop model references and release cached CUDA allocations when possible."""

        self._checkpoint_checksum = None
        # A failed checkpoint check has no model or CUDA allocations to release.
        if self._predictor is not None or self._video_predictor is not None or self._resolved_device != "unresolved":
            self._release_models()
