"""Command-line adapter for the host-independent Kyven engine."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

from kyven.errors import ErrorCode, KyvenError
from kyven.inpaint.models import InpaintRequest
from kyven.inpaint.service import InpaintService
from kyven.ltx_alpha.service import AlphaService
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.models.catalog import ModelCatalog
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
from kyven.segment.service import SegmentService
from kyven.segment_resolution import DEFAULT_RESOLUTION, RESOLUTIONS


def _point(value: str) -> PointPrompt:
    try:
        x, y, label = value.split(",")
        return PointPrompt(float(x), float(y), PointLabel(label.lower()))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "Point must be X,Y,positive or X,Y,negative."
        ) from exc


def _box(value: str) -> BoxPrompt:
    try:
        x0, y0, x1, y1 = (float(item) for item in value.split(","))
        return BoxPrompt(x0, y0, x1, y1)
    except (ValueError, TypeError, KyvenError) as exc:
        raise argparse.ArgumentTypeError("Box must be X0,Y0,X1,Y1.") from exc


def _model_ids(task: str | None = None) -> tuple[str, ...]:
    return tuple(spec.model_id for spec in ModelCatalog.builtin().list(task))


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models-dir", default=Path("models"), type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))


def build_parser() -> argparse.ArgumentParser:
    """Build the public CLI parser."""

    parser = argparse.ArgumentParser(prog="kyven", description="Local AI tools for compositing")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command, label in (("ltx-alpha", "Alpha Gen"), ("ltx-clean-plate", "Clean Plate")):
        ltx = subparsers.add_parser(command, help=f"Link local LTX assets or process a {label} shot")
        action = ltx.add_mutually_exclusive_group(required=True)
        action.add_argument("--link-models", type=Path, help=f"Local model library with the {label} weights")
        action.add_argument("--install", action="store_true", help="Install the Kyven worker and missing weights using HF_TOKEN")
        action.add_argument("--request", type=Path, help="Process a JSON shot request")
        action.add_argument("--status", action="store_true", help="Verify and show the local configuration")
        ltx.add_argument("--core", type=Path, help="Compute library root when linking a non-portable installation")
        ltx.add_argument("--python", type=Path, help="Inference Python when linking a non-portable installation")
        ltx.add_argument("--precision", choices=("int8", "nvfp4", "bf16"), help="Transformer to install or link")
        _add_runtime_options(ltx)

    segment = subparsers.add_parser("segment", help="Create a matte from point or box prompts")
    segment.add_argument("--input", required=True, type=Path)
    segment.add_argument("--output", required=True, type=Path)
    segment.add_argument("--model", default="sam2.1-small", choices=_model_ids("segment"))
    _add_runtime_options(segment)
    segment.add_argument(
        "--profile",
        default=ExecutionProfile.BALANCED.value,
        choices=tuple(profile.value for profile in ExecutionProfile),
    )
    segment.add_argument("--point", action="append", default=[], type=_point)
    segment.add_argument("--process-resolution", type=int, choices=RESOLUTIONS, default=DEFAULT_RESOLUTION,
                         help="SAM 2 input size in pixels. The output keeps the source dimensions.")
    segment.add_argument("--box", type=_box)
    segment.add_argument("--single-mask", action="store_true")

    edge = subparsers.add_parser("edge-extend", help="Recover straight foreground colour using an existing matte")
    edge.add_argument("--input", required=True, type=Path, help="Original linear Rec.709 RGB(A) EXR")
    edge.add_argument("--mask", type=Path, help="Optional separate alpha EXR or grayscale PNG")
    edge.add_argument("--background", type=Path, help="Aligned linear Rec.709 clean plate EXR")
    edge.add_argument("--radius", type=int, default=12)
    edge.add_argument("--ai-assist", action=argparse.BooleanOptionalAction, default=True)
    edge.add_argument("--output", required=True, type=Path, help="Straight RGBA EXR")
    _add_runtime_options(edge)

    refine = subparsers.add_parser("refine", help="Refine a coarse mask or artist trimap")
    refine.add_argument("--input", required=True, type=Path)
    refine.add_argument("--mask", required=True, type=Path)
    refine.add_argument("--output", required=True, type=Path)
    refine.add_argument(
        "--model",
        default="vitmatte-small-composition-1k",
        choices=_model_ids("refine"),
    )
    _add_runtime_options(refine)
    refine.add_argument(
        "--profile",
        default=ExecutionProfile.BALANCED.value,
        choices=tuple(profile.value for profile in ExecutionProfile),
    )
    refine.add_argument("--manual-trimap", action="store_true")
    refine.add_argument("--foreground-radius", default=10, type=int)
    refine.add_argument("--background-radius", default=15, type=int)
    refine.add_argument("--roi", type=_box)
    refine.add_argument("--tile-size", default=0, type=int)
    refine.add_argument("--tile-overlap", default=64, type=int)
    refine.add_argument("--skip-known-tiles", action=argparse.BooleanOptionalAction, default=True)

    inpaint = subparsers.add_parser("inpaint", help="Remove masked content from an image")
    inpaint.add_argument("--input", required=True, type=Path)
    inpaint.add_argument("--mask", required=True, type=Path)
    inpaint.add_argument("--output", required=True, type=Path)
    inpaint.add_argument("--model", default="big-lama-native", choices=_model_ids("inpaint"))
    _add_runtime_options(inpaint)
    inpaint.add_argument("--profile", default="balanced", choices=tuple(p.value for p in ExecutionProfile))
    inpaint.add_argument("--crop-mode", default="auto", choices=("auto", "manual", "full"))
    inpaint.add_argument("--roi", type=_box)
    inpaint.add_argument("--context-padding", default=128, type=int)
    inpaint.add_argument("--mask-grow", default=0, type=int)
    inpaint.add_argument("--edge-color-match", default=0.0, type=float)
    inpaint.add_argument("--mask-threshold", default=0.0, type=float)
    inpaint.add_argument("--invert-mask", action="store_true")
    inpaint.add_argument("--no-mask-preprocess", action="store_true")
    inpaint.add_argument("--processed-mask-output", type=Path)
    inpaint.add_argument("--processing-size", default=0, type=int)

    fill = subparsers.add_parser("generative-fill", help="Masked generation with MOSS AnyPaint, Mage or FLUX Klein")
    fill.add_argument("--request", required=True, type=Path)
    _add_runtime_options(fill)
    enhance = subparsers.add_parser("prompt-enhance", help="Improve text with the selected fill model's Qwen weights")
    enhance.add_argument("--model", default="moss-anypaint-int8", choices=_model_ids("generative_fill"))
    enhance.add_argument("--prompt", required=True)
    enhance.add_argument("--system-prompt", type=Path)
    _add_runtime_options(enhance)

    dlss = subparsers.add_parser("dlss", help="Run optional local DLSS using a JSON request")
    dlss.add_argument("--request", required=True, type=Path)
    dlss.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))

    serve = subparsers.add_parser("serve", help="Run the authenticated local inference server")
    _add_runtime_options(serve)
    serve.add_argument("--port", default=8765, type=int)
    serve.add_argument("--token-file", required=True, type=Path)

    models = subparsers.add_parser("models", help="Inspect or download trusted models")
    model_commands = models.add_subparsers(dest="model_command", required=True)
    list_models = model_commands.add_parser("list", help="List catalog models")
    list_models.add_argument("--models-dir", default=Path("models"), type=Path)
    download = model_commands.add_parser("download", help="Download and verify one model")
    download.add_argument("model_id", choices=_model_ids())
    download.add_argument("--models-dir", default=Path("models"), type=Path)
    return parser


def _load_or_create_token(path: Path) -> str:
    if path.is_file():
        token = path.read_text(encoding="utf-8").strip()
        if len(token) < 32:
            raise KyvenError(
                code=ErrorCode.AUTHENTICATION_FAILED,
                message="Existing Kyven token file contains an invalid token.",
                suggested_action="Delete the token file and restart the server.",
            )
        return token
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(token)
        os.replace(temporary_name, path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return token


def _cuda_driver_vram_mb() -> int | None:
    """Total memory of CUDA's first visible device, without creating a compute context."""
    import ctypes

    try:
        if os.name == "nt":
            driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        elif sys.platform.startswith("linux"):
            driver = ctypes.CDLL("libcuda.so.1")
        else:
            return None
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuInit.restype = ctypes.c_int
        driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver.cuDeviceGet.restype = ctypes.c_int
        total_mem = driver.cuDeviceTotalMem_v2
        total_mem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        total_mem.restype = ctypes.c_int
        device = ctypes.c_int()
        size = ctypes.c_size_t()
        if (driver.cuInit(0) == 0 and driver.cuDeviceGet(ctypes.byref(device), 0) == 0
                and total_mem(ctypes.byref(size), device) == 0 and size.value):
            return size.value // (1024**2)
    except (AttributeError, OSError):
        pass
    return None


def _available_vram_mb() -> int | None:
    vram = _cuda_driver_vram_mb()
    if vram is not None:
        return vram
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(0).total_memory / (1024**2))
    except (ImportError, OSError, RuntimeError):
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""

    args = build_parser().parse_args(argv)
    catalog = ModelCatalog.builtin()
    try:
        if args.command in ("ltx-alpha", "ltx-clean-plate"):
            from kyven.cancellation import CancellationToken
            from kyven.ltx_alpha import assets
            from kyven.ltx_alpha.request import AlphaRequest
            from kyven.ltx_alpha.runtime import (
                CLEAN_ID,
                PROVIDER_ID,
                configuration,
                link,
            )
            from kyven.ltx_clean_plate.request import CleanPlateRequest

            model_id, request_type, service = {
                "ltx-alpha": (PROVIDER_ID, AlphaRequest, AlphaService),
                "ltx-clean-plate": (CLEAN_ID, CleanPlateRequest, CleanPlateService),
            }[args.command]
            if args.precision and not (args.install or args.link_models):
                raise KyvenError(ErrorCode.INVALID_REQUEST, "--precision applies to --install and --link-models.")
            if args.install:
                result = assets.install_bundle(args.models_dir, model_id, download_missing=True, precision=args.precision)
            elif args.link_models:
                if not (args.core or args.python):
                    result = assets.install_bundle(args.models_dir, model_id, args.link_models.resolve(), precision=args.precision)
                else:
                    result = link(args.models_dir, args.link_models, args.core, args.python, model_id=model_id,
                                  precision=args.precision or assets.selected_precision(args.models_dir, model_id))
            elif args.status:
                result = configuration(args.models_dir, model_id=model_id)
            else:
                try:
                    request = request_type.from_payload(json.loads(args.request.read_text(encoding="utf-8")))
                except (OSError, ValueError) as exc:
                    raise KyvenError(ErrorCode.INVALID_REQUEST, f"Cannot read {request_type.task_name} request.", str(exc)) from exc
                registry = catalog.registry(args.models_dir.resolve(), args.device)
                try:
                    result = service(registry, args.models_dir).run(request, CancellationToken())
                finally:
                    registry.unload_all()
            print(json.dumps(result, indent=2))
            return 0
        if args.command == "dlss":
            from kyven.dlss.models import DlssRequest
            from kyven.dlss.service import DlssService

            try:
                payload = json.loads(args.request.read_text(encoding="utf-8"))
                if not isinstance(payload, dict):
                    raise TypeError("Request JSON must be an object")
            except (OSError, ValueError, TypeError) as exc:
                raise KyvenError(ErrorCode.INVALID_REQUEST, "Cannot read DLSS request JSON.",
                                 technical_detail=str(exc)) from exc
            registry = catalog.registry(Path("models").resolve(), args.device)
            try:
                result = DlssService(registry).run(DlssRequest.from_payload(payload))
                print(json.dumps(result, indent=2))
            finally:
                registry.unload_all()
            return 0
        if args.command == "segment":
            registry = catalog.registry(args.models_dir, args.device)
            request = SegmentRequest(
                source=args.input,
                output=args.output,
                points=tuple(args.point),
                box=args.box,
                provider_id=args.model,
                profile=ExecutionProfile(args.profile),
                process_resolution=args.process_resolution,
                multimask_output=not args.single_mask,
            )
            result = SegmentService(registry).run(request)
            print(
                json.dumps(
                    {
                        "output": str(result.output),
                        "score": result.score,
                        "cache_key": result.cache_key,
                        "metadata": result.metadata,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "edge-extend":
            registry = catalog.registry(args.models_dir, args.device)
            request = EdgeRequest(args.input, args.output, args.mask, args.background,
                                  args.radius, args.ai_assist)
            print(json.dumps(EdgeService(registry).run(request), indent=2))
            return 0
        if args.command == "refine":
            registry = catalog.registry(args.models_dir, args.device)
            request = RefineRequest(
                source=args.input,
                mask=args.mask,
                output=args.output,
                provider_id=args.model,
                profile=ExecutionProfile(args.profile),
                roi=args.roi,
                generate_trimap=not args.manual_trimap,
                foreground_radius=args.foreground_radius,
                background_radius=args.background_radius,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
                skip_known_tiles=args.skip_known_tiles,
            )
            result = RefineService(registry).run(request)
            print(
                json.dumps(
                    {
                        "output": str(result.output),
                        "cache_key": result.cache_key,
                        "metadata": result.metadata,
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "serve":
            print("[Kyven] Checking local device and preparing HTTP server", file=sys.stderr, flush=True)
            from kyven.dlss.service import DlssService
            from kyven.segment.video import VideoSegmentService
            from kyven.server.app import KyvenServer, ServerConfig
            from kyven.server.jobs import JobManager

            models_dir = args.models_dir.resolve()
            token = _load_or_create_token(args.token_file.resolve())
            registry = catalog.registry(models_dir, args.device)
            config = ServerConfig(
                token=token,
                models_dir=models_dir,
                port=args.port,
                available_vram_mb=_available_vram_mb(),
            )
            server = KyvenServer(
                config,
                JobManager(
                    SegmentService(registry),
                    VideoSegmentService(registry),
                    RefineService(registry),
                    InpaintService(registry),
                    DlssService(registry),
                    AlphaService(registry, models_dir),
                    CleanPlateService(registry, models_dir),
                    edge_service=EdgeService(registry),
                ),
                registry,
                catalog,
            )
            print(json.dumps({"status": "ready", "host": "127.0.0.1", "port": server.port}))
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.close()
            return 0
        if args.command == "inpaint":
            registry = catalog.registry(args.models_dir, args.device)
            result = InpaintService(registry).run(InpaintRequest(
                source=args.input, mask=args.mask, output=args.output,
                mask_output=args.processed_mask_output,
                provider_id=args.model, profile=ExecutionProfile(args.profile),
                crop_mode=args.crop_mode, roi=args.roi, context_padding=args.context_padding,
                mask_grow=args.mask_grow,
                edge_color_match=args.edge_color_match,
                mask_threshold=args.mask_threshold, invert_mask=args.invert_mask,
                preprocess_mask=not args.no_mask_preprocess,
                processing_size=args.processing_size,
            ))
            print(json.dumps({"output": str(result.output), "mask_output": str(result.mask_output) if result.mask_output else None, "cache_key": result.cache_key, "metadata": result.metadata}, indent=2))
            return 0
        if args.command == "generative-fill":
            from kyven.server.jobs import JobManager
            registry = catalog.registry(args.models_dir, args.device)
            request = JobManager.generative_fill_request_from_payload(
                json.loads(args.request.read_text(encoding="utf-8")))
            try:
                result = InpaintService(registry).run(request)
                print(json.dumps({"output": str(result.output), "cache_key": result.cache_key,
                                  "metadata": result.metadata}, indent=2))
            finally:
                registry.unload_all()
            return 0
        if args.command == "prompt-enhance":
            from kyven.cancellation import CancellationToken
            from kyven.generative_fill.models import DEFAULT_SYSTEM_PROMPT, EnhancePromptRequest
            registry = catalog.registry(args.models_dir, args.device)
            request = EnhancePromptRequest(prompt=args.prompt, provider_id=args.model, system_prompt=(
                args.system_prompt.read_text(encoding="utf-8") if args.system_prompt else DEFAULT_SYSTEM_PROMPT))
            try:
                print(json.dumps(InpaintService(registry).enhance_prompt(
                    request, CancellationToken()), indent=2))
            finally:
                registry.unload_all()
            return 0
        if args.command == "models" and args.model_command == "list":
            available_vram_mb = _available_vram_mb()
            print(
                json.dumps(
                    {
                        "models": [
                            spec.snapshot(args.models_dir, available_vram_mb)
                            for spec in catalog.list()
                        ]
                    },
                    indent=2,
                )
            )
            return 0
        if args.command == "models" and args.model_command == "download":
            started = time.monotonic()
            last_report = 0.0
            highest_downloaded = 0

            def report(downloaded: int, total: int) -> None:
                nonlocal highest_downloaded, last_report
                now = time.monotonic()
                highest_downloaded = max(highest_downloaded, int(downloaded))
                if now - last_report < 1.0 and highest_downloaded < total:
                    return
                last_report = now
                elapsed = int(now - started)
                if highest_downloaded > 1:
                    percent = min(99.9, highest_downloaded / max(1, total) * 100.0)
                    message = (
                        f"Downloading {args.model_id}: {percent:5.1f}% "
                        f"({highest_downloaded / 1_000_000_000:.2f}/"
                        f"{total / 1_000_000_000:.2f} GB, {elapsed}s)"
                    )
                else:
                    message = (
                        f"Downloading {args.model_id}: staging Hugging Face/Xet chunks "
                        f"({elapsed}s elapsed)"
                    )
                sys.stderr.write(f"\r{message:<110}")
                sys.stderr.flush()

            path = catalog.download(
                args.model_id,
                args.models_dir,
                progress=report,
            )
            sys.stderr.write("\n")
            print(json.dumps({"model_id": args.model_id, "path": str(path)}, indent=2))
            return 0
    except KyvenError as exc:
        print(json.dumps(exc.to_dict(), indent=2), file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
