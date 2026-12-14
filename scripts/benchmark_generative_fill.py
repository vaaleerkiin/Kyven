"""Qualify one source/mask pair or a suite through the real Kyven provider."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kyven.cancellation import CancellationToken
from kyven.errors import KyvenError
from kyven.generative_fill.models import (
    ANYPAINT_PROVIDER_ID,
    FILL_PROVIDERS,
    MAGE_PROVIDER_ID,
    PROVIDER_ID,
    EnhancePromptRequest,
    FillSettings,
    GenerativeFillRequest,
)
from kyven.inpaint.service import InpaintService, preview_fill_context
from kyven.models.catalog import ModelCatalog


def selection(mask, request):
    channel = mask.getchannel("A") if request.mask_channel == "alpha" and "A" in mask.getbands() else mask.convert("L")
    return np.asarray(channel) > 0


class Progress(CancellationToken):
    def report_progress(self, progress: float, message: str) -> None:
        super().report_progress(progress, message)
        print(f"{progress:.0%}: {message}", flush=True)


def run_suite(suite: Path, output_dir: Path, service: InpaintService) -> bool:
    """Run each case independently and leave a report even when an edit fails."""
    import cv2

    cases = json.loads(suite.read_text(encoding="utf-8-sig"))
    names = [case["name"] for case in cases]
    if not names or len(set(names)) != len(names) or any(
        name in {"", ".", ".."} or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for char in name)
        for name in names
    ):
        raise ValueError("Suite case names must be unique and use lowercase letters, digits, hyphens or underscores.")
    reports = []
    for case in cases:
        name = case["name"]
        folder = output_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        report = {"name": name, "case": case}
        try:
            path = suite.resolve().parent
            model = case.get("model", MAGE_PROVIDER_ID)
            settings = FillSettings.from_payload(case["fill"], provider_id=model)
            request = GenerativeFillRequest(
                path / case["source"], path / case["mask"], folder / "result.png",
                provider_id=model, mask_channel="alpha" if model == ANYPAINT_PROVIDER_ID else "luminance",
                context_padding=case.get("context_padding", 256), crop_mode=case.get("crop_mode", "auto"),
                mask_output=folder / "permission.png", patch_output=folder / "patch.png", fill=settings,
            )
            if case.get("enhance"):
                mode = case["enhance"]
                if mode not in {"text", "image"}:
                    raise ValueError("Enhancement mode must be text or image.")
                started = time.monotonic()
                report["enhancement"] = service.enhance_prompt(EnhancePromptRequest(
                    prompt=settings.prompt, provider_id=request.provider_id,
                    context=request if mode == "image" else None,
                ), Progress())
                report["enhancement_seconds"] = time.monotonic() - started
                request = replace(request, fill=replace(settings, prompt=report["enhancement"]["prompt"]))
            report["preview"] = preview_fill_context(request)
            print(f"{name} {report['preview']}", flush=True)
            started = time.monotonic()
            result = service.run(request, Progress())
            report["seconds"] = time.monotonic() - started
            report["metadata"] = result.metadata
            if request.provider_id == MAGE_PROVIDER_ID and not result.metadata.get("oom_retried"):
                for key in ("processing_roi", "working_size", "focused_addition", "draft_size", "detail_roi"):
                    if report["preview"].get(key) != result.metadata.get(key):
                        raise ValueError(f"{key} differs between context preview and inference.")
            with (Image.open(request.source) as source, Image.open(request.mask) as mask,
                  Image.open(result.output) as output):
                source_pixels = np.asarray(source.convert("RGB"))
                selected = selection(mask, request)
                candidate = np.asarray(output.convert("RGB"))
            report["outside_mask_exact"] = bool(np.array_equal(source_pixels[~selected], candidate[~selected]))
            report["changed_pixels"] = int(np.count_nonzero(np.any(source_pixels != candidate, axis=-1) & selected))
            if not report["outside_mask_exact"] or not report["changed_pixels"]:
                raise ValueError("Output must modify the selection and preserve all pixels outside it.")
            if reference := case.get("reference"):
                with Image.open(path / reference) as clean:
                    expected = np.asarray(clean.convert("RGB"), dtype=np.float32)
                generated = candidate.astype(np.float32)
                report["pixel_mae"] = float(np.abs(generated - expected)[selected].mean())
                generated_detail = generated - cv2.GaussianBlur(generated, (0, 0), 2)
                expected_detail = expected - cv2.GaussianBlur(expected, (0, 0), 2)
                report["texture_mae"] = float(np.abs(generated_detail - expected_detail)[selected].mean())
        except (KyvenError, OSError, RuntimeError, ValueError) as exc:
            report["error"] = str(exc)
        (folder / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        reports.append(report)
    (output_dir / "suite-results.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return all("error" not in report for report in reports)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, help="JSON array of named source, mask and fill settings")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--model", default=PROVIDER_ID, choices=FILL_PROVIDERS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--models-dir", default=Path("models"), type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--enhance", action="store_true")
    parser.add_argument("--working-size", type=int)
    parser.add_argument("--operation", choices=("auto", "remove", "add", "replace", "modify"), default="auto")
    parser.add_argument("--context-padding", default=256, type=int)
    args = parser.parse_args()
    can_omit_prompt = args.model == ANYPAINT_PROVIDER_ID and args.operation == "remove" and not args.enhance
    if args.suite is None and (args.source is None or args.mask is None or (not args.prompt and not can_omit_prompt)):
        parser.error("Provide --suite or all of --source, --mask and --prompt.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    registry = ModelCatalog.builtin().registry(args.models_dir, args.device)
    service = InpaintService(registry)
    report = {"prompt": args.prompt}
    try:
        if args.suite is not None:
            if not run_suite(args.suite, args.output_dir.resolve(), service):
                raise SystemExit(1)
            return
        prompt = args.prompt or ""
        if args.enhance:
            started = time.monotonic()
            enhanced = service.enhance_prompt(EnhancePromptRequest(prompt=prompt, provider_id=args.model,
                max_new_tokens=128), Progress())
            prompt = enhanced["prompt"]
            report["enhancement"] = enhanced
            report["enhance_seconds"] = time.monotonic() - started
            (args.output_dir / "prompt-enhancement.json").write_text(
                json.dumps(enhanced, indent=2, ensure_ascii=False), encoding="utf-8")
            print("Improved prompt:", json.dumps(prompt, ensure_ascii=True), flush=True)
        settings = {"prompt": prompt, "operation": args.operation}
        if args.working_size is not None:
            settings["working_size"] = args.working_size
        request = GenerativeFillRequest(
            args.source.resolve(), args.mask.resolve(), (args.output_dir / "result.png").resolve(),
            mask_output=(args.output_dir / "merge-mask.png").resolve(),
            patch_output=(args.output_dir / "patch.png").resolve(),
            context_padding=args.context_padding, mask_grow=8, edge_softness=4,
            provider_id=args.model,
            mask_channel="alpha" if args.model == ANYPAINT_PROVIDER_ID else "luminance",
            fill=FillSettings.from_payload(settings, provider_id=args.model),
        )
        started = time.monotonic()
        result = service.run(request, Progress())
        report["generation_seconds"] = time.monotonic() - started
        report["metadata"] = result.metadata
        report["settings"] = asdict(request.fill)
        source = np.asarray(Image.open(request.source).convert("RGB"))
        with Image.open(request.mask) as matte:
            mask = selection(matte, request)
        output = np.asarray(Image.open(result.output).convert("RGB"))
        report["outside_mask_exact"] = bool(np.array_equal(source[mask == 0], output[mask == 0]))
        report["selected_pixels_changed"] = int(np.count_nonzero(np.any(source != output, axis=-1) & (mask > 0)))
        assert report["outside_mask_exact"]
        assert report["selected_pixels_changed"] > 0
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        registry.unload_all()


if __name__ == "__main__":
    main()
