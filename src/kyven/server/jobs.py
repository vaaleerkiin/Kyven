"""Single-GPU asynchronous job scheduling."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from kyven.atomic_io import error_detail, retry_share_io
from kyven.cancellation import CancellationToken
from kyven.dlss.models import DlssRequest
from kyven.dlss.service import DlssService
from kyven.errors import ErrorCode, KyvenError
from kyven.generative_fill.models import (
    PROVIDER_ID,
    EnhancePromptRequest,
    FillSettings,
    GenerativeFillRequest,
)
from kyven.hashing import file_sha256, file_version
from kyven.inpaint.models import DEFAULT_MASK_GROW, DEFAULT_MASK_THRESHOLD, InpaintRequest
from kyven.inpaint.service import InpaintService
from kyven.ltx_alpha.request import AlphaRequest
from kyven.ltx_alpha.service import AlphaService
from kyven.ltx_clean_plate.request import CleanPlateRequest
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.refine.edge_service import EdgeRequest, EdgeService
from kyven.refine.models import RefineRequest
from kyven.refine.service import RefineService
from kyven.segment.models import (
    BoxPrompt,
    ExecutionProfile,
    PointLabel,
    PointPrompt,
    SegmentRequest,
)
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.segment.video import (
    VideoCorrection,
    VideoDirection,
    VideoSegmentRequest,
    VideoSegmentService,
)
from kyven.segment_resolution import DEFAULT_RESOLUTION


def _input_version(path: Path) -> tuple[int, ...] | str:
    return file_version(path) or file_sha256(path)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class JobRecord:
    job_id: str
    request: SegmentRequest | VideoSegmentRequest | RefineRequest | InpaintRequest | DlssRequest | EnhancePromptRequest | AlphaRequest | EdgeRequest
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    status: JobStatus = JobStatus.QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    fingerprint: str = ""

    def snapshot(self) -> dict[str, Any]:
        progress, progress_message = self.cancellation.progress_snapshot()
        now = self.finished_at or time.time()
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result,
            "error": self.error,
            "progress": progress,
            "progress_message": progress_message,
            "queue_seconds": (
                max(0.0, (self.started_at or now) - self.created_at)
                if self.started_at is not None or self.finished_at is not None
                else max(0.0, now - self.created_at)
            ),
            "run_seconds": (
                max(0.0, now - self.started_at) if self.started_at is not None else 0.0
            ),
        }


class JobManager:
    """Serialize GPU work while keeping HTTP and host UIs responsive."""

    def __init__(
        self,
        service: SegmentService,
        video_service: VideoSegmentService | None = None,
        refine_service: RefineService | None = None,
        inpaint_service: InpaintService | None = None,
        dlss_service: DlssService | None = None,
        alpha_service: AlphaService | None = None,
        clean_plate_service: CleanPlateService | None = None,
        edge_service: EdgeService | None = None,
    ) -> None:
        self._service = service
        self._video_service = video_service
        self._refine_service = refine_service
        self._inpaint_service = inpaint_service
        self._dlss_service = dlss_service
        self._alpha_service = alpha_service
        self._clean_plate_service = clean_plate_service
        self._edge_service = edge_service
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kyven-gpu")
        self._jobs: dict[str, JobRecord] = {}
        self._active_fingerprints: dict[str, str] = {}
        self._max_job_history = 500
        self._lock = threading.RLock()
        self._shutdown = False

    def _prune_finished_jobs(self) -> None:
        overflow = len(self._jobs) - self._max_job_history + 1
        if overflow <= 0:
            return
        finished = sorted(
            (
                record
                for record in self._jobs.values()
                if record.status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
            ),
            key=lambda record: record.finished_at or record.created_at,
        )
        for record in finished[:overflow]:
            self._jobs.pop(record.job_id, None)

    @staticmethod
    def _payload_fingerprint(kind: str, payload: dict[str, Any]) -> str:
        input_state: dict[str, Any] = {}
        inputs = [("", payload)]
        if kind == "prompt_enhance" and isinstance(payload.get("context"), dict):
            inputs.append(("context.", payload["context"]))
        for prefix, fields in inputs:
            for name in ("source", "mask", "background", "model_mask", "motion", "depth", "worker"):
                if value := fields.get(name):
                    try:
                        input_state[prefix + name] = _input_version(Path(str(value)))
                    except OSError:
                        input_state[prefix + name] = None
        frames_value = payload.get("frames_dir")
        if frames_value:
            frames_dir = Path(str(frames_value))
            try:
                input_state["frames"] = [
                    [path.name, _input_version(path)]
                    for path in retry_share_io(lambda: sorted(frames_dir.iterdir()), path=frames_dir, action="list frames")
                    if path.suffix.lower() in {".jpg", ".jpeg"}
                ]
            except OSError:
                input_state["frames"] = None
        encoded = json.dumps(
            {"kind": kind, "payload": payload, "input_state": input_state},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _enqueue(self, kind: str, payload: dict[str, Any], request: Any, runner: Any) -> str:
        """Submit one active copy of a deterministic request."""

        fingerprint = self._payload_fingerprint(kind, payload)
        with self._lock:
            self._prune_finished_jobs()
            existing_id = self._active_fingerprints.get(fingerprint)
            if existing_id is not None:
                existing = self._jobs.get(existing_id)
                if existing is not None and existing.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                    return existing_id
                self._active_fingerprints.pop(fingerprint, None)
            record = JobRecord(
                job_id=uuid.uuid4().hex,
                request=request,
                fingerprint=fingerprint,
            )
            self._jobs[record.job_id] = record
            self._active_fingerprints[fingerprint] = record.job_id
        try:
            self._executor.submit(self._run_with_io, runner, record)
        except Exception:
            with self._lock:
                self._jobs.pop(record.job_id, None)
                self._release_fingerprint(record)
            raise
        return record.job_id

    @staticmethod
    def _run_with_io(runner: Any, record: JobRecord) -> None:
        with record.cancellation.cache_io():
            runner(record)

    def _release_fingerprint(self, record: JobRecord) -> None:
        if self._active_fingerprints.get(record.fingerprint) == record.job_id:
            self._active_fingerprints.pop(record.fingerprint, None)

    @staticmethod
    def _box_from_payload(payload: dict[str, Any], field: str) -> BoxPrompt | None:
        value = payload.get(field)
        if value is None:
            return None
        return BoxPrompt(
            float(value["x0"]),
            float(value["y0"]),
            float(value["x1"]),
            float(value["y1"]),
        )

    @staticmethod
    def request_from_payload(payload: dict[str, Any]) -> SegmentRequest:
        source = Path(str(payload["source"]))
        output = Path(str(payload["output"]))
        raw_output_value = payload.get("raw_output")
        raw_output = Path(str(raw_output_value)) if raw_output_value else None
        logits_output_value = payload.get("logits_output")
        logits_output = Path(str(logits_output_value)) if logits_output_value else None
        trimap_output_value = payload.get("trimap_output")
        trimap_output = Path(str(trimap_output_value)) if trimap_output_value else None
        if (
            not source.is_absolute()
            or not output.is_absolute()
            or (raw_output is not None and not raw_output.is_absolute())
            or (logits_output is not None and not logits_output.is_absolute())
            or (trimap_output is not None and not trimap_output.is_absolute())
        ):
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="Server job paths must be absolute.",
                suggested_action="Resolve source and output paths in the host adapter.",
            )
        points = tuple(
            PointPrompt(
                x=float(item["x"]),
                y=float(item["y"]),
                label=PointLabel(str(item.get("label", "positive"))),
            )
            for item in payload.get("points", [])
        )
        box = JobManager._box_from_payload(payload, "box")
        roi = JobManager._box_from_payload(payload, "roi")
        return SegmentRequest(
            source=source,
            output=output,
            raw_output=raw_output,
            logits_output=logits_output,
            trimap_output=trimap_output,
            confidence_width=float(payload.get("confidence_width", 1.0)),
            points=points,
            box=box,
            roi=roi,
            provider_id=str(payload.get("model_id", "sam2.1-small")),
            profile=ExecutionProfile(str(payload.get("profile", "balanced"))),
            process_resolution=payload.get("process_resolution", DEFAULT_RESOLUTION),
            multimask_output=bool(payload.get("multimask_output", True)),
            fill_holes=bool(payload.get("fill_holes", False)),
            max_hole_area=int(payload.get("max_hole_area", 2_048)),
        )

    def submit_segment(self, payload: dict[str, Any]) -> str:
        try:
            request = self.request_from_payload(payload)
            request.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="The segment job payload is invalid.",
                technical_detail=str(exc),
                suggested_action="Check source, output, points, box, ROI, model, and profile fields.",
            ) from exc
        return self._enqueue("segment", payload, request, self._run)

    @staticmethod
    def video_request_from_payload(payload: dict[str, Any]) -> VideoSegmentRequest:
        frames_dir = Path(str(payload["frames_dir"]))
        output_pattern = Path(str(payload["output_pattern"]))
        raw_output_pattern_value = payload.get("raw_output_pattern")
        raw_output_pattern = (
            Path(str(raw_output_pattern_value)) if raw_output_pattern_value else None
        )
        logits_pattern_value = payload.get("logits_output_pattern")
        logits_output_pattern = Path(str(logits_pattern_value)) if logits_pattern_value else None
        trimap_pattern_value = payload.get("trimap_output_pattern")
        trimap_output_pattern = Path(str(trimap_pattern_value)) if trimap_pattern_value else None
        if (
            not frames_dir.is_absolute()
            or not output_pattern.is_absolute()
            or (raw_output_pattern is not None and not raw_output_pattern.is_absolute())
            or (logits_output_pattern is not None and not logits_output_pattern.is_absolute())
            or (trimap_output_pattern is not None and not trimap_output_pattern.is_absolute())
        ):
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="Video job paths must be absolute.",
            )
        points = tuple(
            PointPrompt(
                x=float(item["x"]),
                y=float(item["y"]),
                label=PointLabel(str(item.get("label", "positive"))),
            )
            for item in payload.get("points", [])
        )
        box = JobManager._box_from_payload(payload, "box")
        roi = JobManager._box_from_payload(payload, "roi")
        rois = tuple(
            (
                int(item["frame"]),
                BoxPrompt(
                    float(item["x0"]),
                    float(item["y0"]),
                    float(item["x1"]),
                    float(item["y1"]),
                ),
            )
            for item in payload.get("rois", [])
        )
        corrections = tuple(
            VideoCorrection(
                frame=int(item["frame"]),
                points=tuple(
                    PointPrompt(
                        x=float(point["x"]),
                        y=float(point["y"]),
                        label=PointLabel(str(point.get("label", "positive"))),
                    )
                    for point in item.get("points", [])
                ),
                box=JobManager._box_from_payload(item, "box"),
            )
            for item in payload.get("corrections", [])
        )
        return VideoSegmentRequest(
            frames_dir=frames_dir,
            output_pattern=output_pattern,
            first_frame=int(payload["first_frame"]),
            last_frame=int(payload["last_frame"]),
            key_frame=int(payload["key_frame"]),
            direction=VideoDirection(str(payload.get("direction", "both"))),
            polish_key_frame=bool(payload.get("polish_key_frame", False)),
            corrections=corrections,
            points=points,
            box=box,
            roi=roi,
            rois=rois,
            provider_id=str(payload.get("model_id", "sam2.1-small")),
            profile=ExecutionProfile(str(payload.get("profile", "balanced"))),
            process_resolution=payload.get("process_resolution", DEFAULT_RESOLUTION),
            offload_video_to_cpu=bool(payload.get("offload_video_to_cpu", True)),
            offload_state_to_cpu=bool(payload.get("offload_state_to_cpu", True)),
            fill_holes=bool(payload.get("fill_holes", False)),
            max_hole_area=int(payload.get("max_hole_area", 2_048)),
            raw_output_pattern=raw_output_pattern,
            logits_output_pattern=logits_output_pattern,
            trimap_output_pattern=trimap_output_pattern,
            confidence_width=float(payload.get("confidence_width", 1.0)),
        )

    def submit_video(self, payload: dict[str, Any]) -> str:
        if self._video_service is None:
            raise KyvenError(
                code=ErrorCode.PROVIDER_UNAVAILABLE,
                message="Video segmentation service is unavailable.",
            )
        try:
            request = self.video_request_from_payload(payload)
            request.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="The video segmentation payload is invalid.",
                technical_detail=str(exc),
            ) from exc
        return self._enqueue("segment-video", payload, request, self._run_video)

    @staticmethod
    def refine_request_from_payload(payload: dict[str, Any]) -> RefineRequest:
        source = Path(str(payload["source"]))
        mask = Path(str(payload["mask"]))
        output = Path(str(payload["output"]))
        trimap_output_value = payload.get("trimap_output")
        trimap_output = Path(str(trimap_output_value)) if trimap_output_value else None
        if (
            not source.is_absolute()
            or not mask.is_absolute()
            or not output.is_absolute()
            or (trimap_output is not None and not trimap_output.is_absolute())
        ):
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="Refinement job paths must be absolute.",
        )
        roi = JobManager._box_from_payload(payload, "roi")
        crop_mode_value = payload.get("crop_mode")
        crop_mode = str(crop_mode_value) if crop_mode_value is not None else (
            "manual" if roi is not None else "full"
        )
        profile = ExecutionProfile(str(payload.get("profile", "balanced")))
        default_tile = {
            ExecutionProfile.LOW_MEMORY: 512,
            ExecutionProfile.BALANCED: 1024,
            ExecutionProfile.QUALITY: 0,
        }[profile]
        return RefineRequest(
            source=source,
            mask=mask,
            output=output,
            trimap_output=trimap_output,
            provider_id=str(payload.get("model_id", "vitmatte-small-composition-1k")),
            profile=profile,
            crop_mode=crop_mode,
            roi=roi,
            context_padding=int(payload.get("context_padding", 128)),
            generate_trimap=bool(payload.get("generate_trimap", True)),
            foreground_radius=int(payload.get("foreground_radius", 10)),
            background_radius=int(payload.get("background_radius", 15)),
            tile_size=int(payload.get("tile_size", default_tile)),
            tile_overlap=int(payload.get("tile_overlap", 64)),
            skip_known_tiles=bool(payload.get("skip_known_tiles", True)),
        )

    def submit_refine(self, payload: dict[str, Any]) -> str:
        if self._refine_service is None:
            raise KyvenError(
                code=ErrorCode.PROVIDER_UNAVAILABLE,
                message="Refinement service is unavailable.",
            )
        try:
            request = self.refine_request_from_payload(payload)
            request.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(
                code=ErrorCode.INVALID_REQUEST,
                message="The refinement job payload is invalid.",
                technical_detail=str(exc),
            ) from exc
        return self._enqueue("refine", payload, request, self._run_refine)

    @staticmethod
    def inpaint_request_from_payload(
        payload: dict[str, Any],
        default_model_id: str = "big-lama-native",
    ) -> InpaintRequest:
        source = Path(str(payload["source"]))
        mask = Path(str(payload["mask"]))
        output = Path(str(payload["output"]))
        mask_output_value = payload.get("mask_output")
        mask_output = Path(str(mask_output_value)) if mask_output_value else None
        patch_output_value = payload.get("patch_output")
        patch_output = Path(str(patch_output_value)) if patch_output_value else None
        model_mask_value = payload.get("model_mask")
        model_mask = Path(str(model_mask_value)) if model_mask_value else None
        if not source.is_absolute() or not mask.is_absolute() or not output.is_absolute() or (model_mask is not None and not model_mask.is_absolute()) or (mask_output is not None and not mask_output.is_absolute()) or (patch_output is not None and not patch_output.is_absolute()):
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Inpaint job paths must be absolute.")
        return InpaintRequest(
            source=source,
            mask=mask,
            output=output,
            model_mask=model_mask,
            mask_output=mask_output,
            patch_output=patch_output,
            provider_id=str(payload.get("model_id", default_model_id)),
            profile=ExecutionProfile(str(payload.get("profile", "balanced"))),
            crop_mode=str(payload.get("crop_mode", "auto")),
            roi=JobManager._box_from_payload(payload, "roi"),
            context_padding=int(payload.get("context_padding", 128)),
            mask_grow=int(payload.get("mask_grow", DEFAULT_MASK_GROW)),
            edge_color_match=float(payload.get("edge_color_match", 0.0)),
            edge_softness=float(payload.get("edge_softness", 0.0)),
            mask_threshold=float(payload.get("mask_threshold", DEFAULT_MASK_THRESHOLD)),
            invert_mask=bool(payload.get("invert_mask", False)),
            mask_channel=str(payload.get("mask_channel", "luminance")),
            processing_size=int(payload.get("processing_size", 0)),
            preprocess_mask=bool(payload.get("preprocess_mask", True)),
            quality_mode=str(payload.get("quality_mode", "standard")),
            refinement_steps=int(payload.get("refinement_steps", 15)),
            refinement_strength=float(payload.get("refinement_strength", 1.0)),
            refinement_scales=int(payload.get("refinement_scales", 3)),
        )

    def submit_inpaint(self, payload: dict[str, Any]) -> str:
        if self._inpaint_service is None:
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Inpaint service is unavailable.")
        try:
            request = self.inpaint_request_from_payload(payload)
            request.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "The inpaint job payload is invalid.", technical_detail=str(exc)) from exc
        return self._enqueue("inpaint", payload, request, self._run_inpaint)

    @staticmethod
    def generative_fill_request_from_payload(payload: dict[str, Any]) -> GenerativeFillRequest:
        try:
            from dataclasses import fields
            payload = {"context_padding": 256, **payload}
            if payload.get("model_id") == "z-image-turbo-q4-lanpaint":
                # Saved early-preview nodes keep working after the backend upgrade.
                payload = dict(payload, model_id=PROVIDER_ID)
                settings = dict(payload.get("fill", {}))
                if settings.get("steps") == 9:
                    settings["steps"] = 4
                payload["fill"] = settings
            if isinstance(payload.get("fill"), dict) and payload["fill"].get("mask_mode") == "full_frame":
                payload.update(mask=payload["source"], model_mask=None, crop_mode="full", roi=None,
                               invert_mask=False, mask_grow=0, mask_threshold=0, context_padding=0)
            from kyven.generative_fill.models import ANYPAINT_PROVIDER_ID
            if payload.get("model_id") == ANYPAINT_PROVIDER_ID:
                payload.setdefault("mask_channel", "alpha")
            base = JobManager.inpaint_request_from_payload(payload, PROVIDER_ID)
            fill_payload = payload.get("fill", {})
            request = GenerativeFillRequest(
                **{item.name: getattr(base, item.name) for item in fields(InpaintRequest)},
                fill=FillSettings.from_payload(fill_payload, provider_id=base.provider_id),
            )
            request.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Invalid Generative Fill request.",
                             technical_detail=str(exc)) from exc
        return request

    def submit_generative_fill(self, payload: dict[str, Any]) -> str:
        request = self.generative_fill_request_from_payload(payload)
        return self._enqueue("generative_fill", payload, request, self._run_inpaint)

    def submit_prompt_enhance(self, payload: dict[str, Any]) -> str:
        try:
            settings = dict(payload)
            context = settings.pop("context", None)
            if context is not None and not isinstance(context, dict):
                raise TypeError("Image context must be a Generative Fill payload.")
            image_context = self.generative_fill_request_from_payload(context) if context is not None else None
            request = EnhancePromptRequest(**settings, context=image_context)
            request.validate()
        except (TypeError, ValueError) as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Invalid prompt enhancement request.",
                             technical_detail=str(exc)) from exc
        return self._enqueue("prompt_enhance", payload, request, self._run_prompt_enhance)

    def _run_prompt_enhance(self, record: JobRecord) -> None:
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                self._release_fingerprint(record)
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            if self._inpaint_service is None:
                raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Generative Fill service is unavailable.")
            record.result = self._inpaint_service.enhance_prompt(record.request, record.cancellation)
            record.cancellation.raise_if_cancelled()
            record.status = JobStatus.SUCCEEDED
        except KyvenError as exc:
            record.status = JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED else JobStatus.FAILED
            record.error = exc.to_dict()
        except Exception as exc:  # noqa: BLE001 - prompt worker boundary
            record.status = JobStatus.FAILED
            record.error = KyvenError(ErrorCode.INFERENCE_FAILED, "Prompt improvement failed.",
                                      technical_detail=str(exc), recoverable=True).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def submit_edge_extend(self, payload: dict[str, Any]) -> str:
        if self._edge_service is None:
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Smart Edge Extend is unavailable.")
        return self._enqueue("edge_extend", payload, EdgeRequest.from_payload(payload), self._run_external)

    def submit_dlss(self, payload: dict[str, Any]) -> str:
        if self._dlss_service is None:
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "DLSS service is unavailable.")
        request = DlssRequest.from_payload(payload)
        return self._enqueue("dlss", payload, request, self._run_external)

    def submit_ltx_alpha(self, payload: dict[str, Any]) -> str:
        if self._alpha_service is None:
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Alpha Gen service is unavailable.")
        return self._enqueue_ltx("ltx_alpha", payload, AlphaRequest.from_payload(payload))

    def submit_ltx_clean_plate(self, payload: dict[str, Any]) -> str:
        if self._clean_plate_service is None:
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Clean Plate service is unavailable.")
        return self._enqueue_ltx("ltx_clean_plate", payload, CleanPlateRequest.from_payload(payload))

    def _enqueue_ltx(self, kind, payload, request):
        try:
            revision = [_input_version(path) for path in request.inputs()]
        except OSError as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Could not inspect a {request.task_name} input frame.",
                             error_detail(exc), True, "Prepare the full Source and Mask range and retry.") from exc
        return self._enqueue(kind, {**payload, "source_revision": revision}, request, self._run_external)

    def _run_external(self, record: JobRecord) -> None:
        if isinstance(record.request, EdgeRequest):
            service, label = self._edge_service, "Smart Edge Extend"
        elif isinstance(record.request, CleanPlateRequest):
            service, label = self._clean_plate_service, "Clean Plate"
        elif isinstance(record.request, AlphaRequest):
            service, label = self._alpha_service, "Alpha Gen"
        else:
            service, label = self._dlss_service, "DLSS"
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                self._release_fingerprint(record)
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            result = service.run(record.request, record.cancellation)
            with self._lock:
                record.result = result
                record.status = JobStatus.SUCCEEDED
        except KyvenError as exc:
            with self._lock:
                record.status = (JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED
                                 else JobStatus.FAILED)
                record.error = exc.to_dict()
        except OSError as exc:
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    ErrorCode.OUTPUT_FAILED, f"{label} cache I/O failed.", error_detail(exc),
                    True, "Check the cache connection and permissions and retry the same job.",
                ).to_dict()
        except Exception as exc:  # noqa: BLE001 - job boundary
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    ErrorCode.SERVER_ERROR, f"{label} job failed.", technical_detail=str(exc),
                    recoverable=True, suggested_action=f"Check the server log and local {label} runtime.",
                ).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def _run(self, record: JobRecord) -> None:
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            if not isinstance(record.request, SegmentRequest):
                raise KyvenError(
                    code=ErrorCode.INVALID_REQUEST,
                    message="Image worker received a non-image request.",
                )
            result = self._service.run(record.request, record.cancellation)
            with self._lock:
                record.status = JobStatus.SUCCEEDED
                record.result = {
                    "output": str(result.output),
                    "raw_output": (
                        str(record.request.raw_output)
                        if record.request.raw_output is not None
                        else None
                    ),
                    "score": result.score,
                    "cache_key": result.cache_key,
                    "metadata": result.metadata,
                }
        except KyvenError as exc:
            with self._lock:
                record.status = (
                    JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED else JobStatus.FAILED
                )
                record.error = exc.to_dict()
        except Exception as exc:  # noqa: BLE001 - worker boundary converts failures to job state
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    code=ErrorCode.SERVER_ERROR,
                    message="The Kyven worker failed unexpectedly.",
                    technical_detail=str(exc),
                    recoverable=True,
                    suggested_action="Inspect the server log and retry the job.",
                ).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def _run_video(self, record: JobRecord) -> None:
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            if self._video_service is None or not isinstance(record.request, VideoSegmentRequest):
                raise KyvenError(
                    code=ErrorCode.PROVIDER_UNAVAILABLE,
                    message="Video segmentation service is unavailable.",
                )
            result = self._video_service.run(record.request, record.cancellation)
            with self._lock:
                record.status = JobStatus.SUCCEEDED
                record.result = {
                    "output_pattern": str(record.request.output_pattern),
                    "output_count": len(result.outputs),
                    "first_frame": result.first_frame,
                    "last_frame": result.last_frame,
                    "key_frame": result.key_frame,
                    "direction": result.direction.value,
                    "metadata": result.metadata,
                }
        except KyvenError as exc:
            with self._lock:
                record.status = (
                    JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED else JobStatus.FAILED
                )
                record.error = exc.to_dict()
        except Exception as exc:  # noqa: BLE001 - worker boundary converts failures to job state
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    code=ErrorCode.SERVER_ERROR,
                    message="The Kyven video worker failed unexpectedly.",
                    technical_detail=str(exc),
                    recoverable=True,
                    suggested_action="Inspect the server log and retry with a shorter range.",
                ).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def _run_refine(self, record: JobRecord) -> None:
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            if self._refine_service is None or not isinstance(record.request, RefineRequest):
                raise KyvenError(
                    code=ErrorCode.PROVIDER_UNAVAILABLE,
                    message="Refinement service is unavailable.",
                )
            result = self._refine_service.run(record.request, record.cancellation)
            with self._lock:
                record.status = JobStatus.SUCCEEDED
                record.result = {
                    "output": str(result.output),
                    "trimap_output": (
                        str(result.trimap_output) if result.trimap_output is not None else None
                    ),
                    "cache_key": result.cache_key,
                    "metadata": result.metadata,
                }
        except KyvenError as exc:
            with self._lock:
                record.status = (
                    JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED else JobStatus.FAILED
                )
                record.error = exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    code=ErrorCode.SERVER_ERROR,
                    message="The Kyven refinement worker failed unexpectedly.",
                    technical_detail=str(exc),
                    recoverable=True,
                    suggested_action="Inspect the server log and retry with Low Memory.",
                ).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def _run_inpaint(self, record: JobRecord) -> None:
        with self._lock:
            if record.cancellation.is_cancelled:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
                return
            record.status = JobStatus.RUNNING
            record.started_at = time.time()
        try:
            if self._inpaint_service is None or not isinstance(record.request, InpaintRequest):
                raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "Inpaint service is unavailable.")
            result = self._inpaint_service.run(record.request, record.cancellation)
            with self._lock:
                record.status = JobStatus.SUCCEEDED
                record.result = {
                    "output": str(result.output),
                    "mask_output": (
                        str(result.mask_output) if result.mask_output is not None else None
                    ),
                    "patch_output": (
                        str(result.patch_output) if result.patch_output is not None else None
                    ),
                    "cache_key": result.cache_key,
                    "metadata": result.metadata,
                }
        except KyvenError as exc:
            with self._lock:
                record.status = (
                    JobStatus.CANCELLED if exc.code is ErrorCode.CANCELLED else JobStatus.FAILED
                )
                record.error = exc.to_dict()
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            with self._lock:
                record.status = JobStatus.FAILED
                record.error = KyvenError(
                    ErrorCode.SERVER_ERROR,
                    "The Kyven inpaint worker failed unexpectedly.",
                    technical_detail=str(exc),
                    recoverable=True,
                ).to_dict()
        finally:
            with self._lock:
                record.finished_at = time.time()
                self._release_fingerprint(record)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KyvenError(
                    code=ErrorCode.JOB_NOT_FOUND,
                    message=f"Kyven job was not found: {job_id}",
                )
            return record.snapshot()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            counts = {status.value: 0 for status in JobStatus}
            active_job_id = None
            for record in self._jobs.values():
                counts[record.status.value] += 1
                if record.status is JobStatus.RUNNING:
                    active_job_id = record.job_id
            return {
                "counts": counts,
                "active_job_id": active_job_id,
                "history_limit": self._max_job_history,
            }

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KyvenError(
                    code=ErrorCode.JOB_NOT_FOUND,
                    message=f"Kyven job was not found: {job_id}",
                )
            record.cancellation.cancel()
            self._release_fingerprint(record)
            if record.status is JobStatus.QUEUED:
                record.status = JobStatus.CANCELLED
                record.finished_at = time.time()
            return record.snapshot()

    def shutdown(self) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            for record in self._jobs.values():
                if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                    record.cancellation.cancel()
                    if record.status is JobStatus.QUEUED:
                        record.status = JobStatus.CANCELLED
                        record.finished_at = time.time()
                        self._release_fingerprint(record)
        if self._dlss_service is not None:
            # Unload behind active work after cooperative cancellation has finished.
            self._executor.submit(self._unload_dlss)
            self._executor.shutdown(wait=False, cancel_futures=False)
        else:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def unload_all(self, registry: ProviderRegistry) -> None:
        """Queue unloading behind active inference to avoid model races."""

        def unload() -> None:
            if self._dlss_service is not None:
                self._dlss_service.clear_history()
            registry.unload_all()

        self._executor.submit(unload).result(timeout=120)

    def unload_provider(self, registry: ProviderRegistry, provider_id: str) -> None:
        """Queue one provider unload behind active inference to avoid model races."""

        def unload() -> None:
            if provider_id == "dlss-external" and self._dlss_service is not None:
                self._dlss_service.clear_history()
            registry.unload(provider_id)

        self._executor.submit(unload).result(timeout=120)

    def _unload_dlss(self) -> None:
        if self._dlss_service is not None:
            self._dlss_service.clear_history()
            self._dlss_service.registry.unload_all()
