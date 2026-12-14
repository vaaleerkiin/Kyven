from __future__ import annotations

import hashlib
import importlib.util
import json
import runpy
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient
from kyven.errors import ErrorCode, KyvenError
from kyven.generative_fill.assets import manifest, manifest_checksum
from kyven.generative_fill.canvas import fill_canvases, resize_mask_coverage
from kyven.generative_fill.models import (
    ANYPAINT_PROVIDER_ID,
    MAGE_PROVIDER_ID,
    PROVIDER_ID,
    EnhancePromptRequest,
    FillSettings,
    GenerativeFillRequest,
    working_dimensions,
)
from kyven.generative_fill.provider import KleinLanPaintProvider
from kyven.inpaint.models import InpaintCapabilities, InpaintPrediction
from kyven.inpaint.service import InpaintService, preview_fill_context
from kyven.models.catalog import ModelCatalog
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager


class SyntheticFill:
    capabilities = InpaintCapabilities(PROVIDER_ID, "Synthetic", "1", "hash", "Apache-2.0", "", True, 8192)

    def __init__(self):
        self.calls = []
        self.unloaded = False

    def predict(self, request, cancellation):
        self.calls.append((request, np.asarray(Image.open(request.mask)).copy()))
        cancellation.raise_if_cancelled()
        source = np.asarray(Image.open(request.source).convert("RGB"))
        return InpaintPrediction(np.full_like(source, 240))

    def enhance(self, request, cancellation):
        cancellation.raise_if_cancelled()
        return {"prompt": "a small red ceramic vase", "original_prompt": request.prompt}

    def unload(self):
        self.unloaded = True


@pytest.fixture
def case(tmp_path):
    source = np.random.default_rng(42).integers(0, 128, (80, 100, 3), dtype=np.uint8)
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[30:45, 42:57] = 255
    mask[29, 43:56] = 32
    source_path, mask_path = tmp_path / "source.png", tmp_path / "mask.png"
    Image.fromarray(source).save(source_path)
    Image.fromarray(mask).save(mask_path)
    request = GenerativeFillRequest(source_path, mask_path, tmp_path / "result.png",
        patch_output=tmp_path / "patch.png", mask_output=tmp_path / "merge.png",
        fill=FillSettings(prompt="a vase", mask_overlap=4), mask_grow=8, context_padding=12, edge_softness=2)
    provider = SyntheticFill()
    registry = ProviderRegistry()
    registry.register(PROVIDER_ID, lambda: provider)
    return source, mask, request, provider, registry


def test_autocrop_grow_and_feather_never_change_outside_original_mask(case):
    source, mask, request, provider, registry = case
    result = InpaintService(registry).run(request)
    outside = mask == 0
    np.testing.assert_array_equal(np.asarray(Image.open(result.output))[outside], source[outside])
    np.testing.assert_array_equal(np.asarray(Image.open(request.patch_output))[outside], source[outside])
    assert np.asarray(Image.open(request.mask_output))[outside].max() == 0
    assert result.metadata["processing_roi"]["width"] < source.shape[1]
    assert provider.calls[0][1].sum() > mask.sum()
    assert np.asarray(Image.open(result.output))[37, 48, 0] > source[37, 48, 0]


@pytest.mark.parametrize("model_id", [MAGE_PROVIDER_ID, ANYPAINT_PROVIDER_ID])
def test_continuous_alpha_reaches_provider_before_compositing(case, model_id):
    source, mask, request, provider, registry = case
    registry.register(model_id, lambda: provider)
    request = replace(request, provider_id=model_id, mask_channel="alpha", crop_mode="full",
                      fill=replace(request.fill, mask_mode="alpha", native_postprocess=True))
    # Black RGB in the matte must not erase the artist's soft alpha.
    matte = Image.new("RGBA", (mask.shape[1], mask.shape[0]))
    matte.putalpha(Image.fromarray(mask))
    matte.save(request.mask)
    service = InpaintService(registry)
    first = service.run(request)
    np.testing.assert_array_equal(provider.calls[-1][1], mask)
    with Image.open(request.output) as result:
        np.testing.assert_array_equal(np.asarray(result)[mask == 0], source[mask == 0])
    assert service.run(request).metadata["cache_hit"] and len(provider.calls) == 1
    assert request.cache_key("test", "sum") != replace(
        request, fill=replace(request.fill, mask_mode="binary")).cache_key("test", "sum")
    assert first.metadata["permission"] == "artist_alpha"
    # Nuke exports a pre-inverted model matte and raw permission separately.
    exported = request.mask.with_name("sampling.png")
    Image.fromarray(255 - mask).save(exported)
    if model_id == ANYPAINT_PROVIDER_ID:
        service.run(replace(request, invert_mask=True))
        with pytest.raises(KyvenError, match="one artist mask"):
            replace(request, model_mask=exported).validate()
    else:
        service.run(replace(request, model_mask=exported, invert_mask=True))
    np.testing.assert_array_equal(provider.calls[-1][1], 255 - mask)


def test_full_frame_job_uses_source_without_a_matte_or_roi(case):
    source, _, request, provider, registry = case
    registry.register(MAGE_PROVIDER_ID, lambda: provider)
    payload = {"source": str(request.source), "output": str(request.output), "model_id": MAGE_PROVIDER_ID,
               "crop_mode": "manual", "invert_mask": True, "fill": {"prompt": "Make it winter", "mask_mode": "full_frame"}}
    full = JobManager.generative_fill_request_from_payload(payload)
    full = replace(full, patch_output=request.patch_output, fill=replace(full.fill, native_postprocess=True))
    assert full.fill.steps == 4
    assert preview_fill_context(full)["processing_roi"]["width"] == source.shape[1]
    result = InpaintService(registry).run(full)
    assert provider.calls[-1][1].shape == source.shape[:2] and np.all(provider.calls[-1][1] == 255)
    assert result.metadata["permission"] == "full_frame" and np.all(np.asarray(Image.open(full.output)) == 240)
    with pytest.raises(KyvenError):
        JobManager.generative_fill_request_from_payload({**payload, "fill": {"prompt": "Edit"}})


def test_anypaint_installs_a_verified_native_bundle_without_loading_inference(tmp_path):
    catalog = ModelCatalog.builtin()
    spec = catalog.get(ANYPAINT_PROVIDER_ID)
    factory = catalog.registry(tmp_path, "cpu")
    assert not factory.is_available(ANYPAINT_PROVIDER_ID)
    capabilities = factory.capabilities(ANYPAINT_PROVIDER_ID)
    files = manifest(ANYPAINT_PROVIDER_ID)["files"]
    assert not factory.loaded_ids and capabilities.supports_cpu and spec.commercial_use
    assert spec.size_bytes == sum(item["size_bytes"] for item in files)
    assert spec.sha256 == manifest_checksum(ANYPAINT_PROVIDER_ID) == capabilities.model_checksum
    assert all(len(item["sha256"]) == 64 for item in files)
    assert "Apache-2.0" in capabilities.license_name


def test_flux_background_conditioning_keeps_the_exterior_and_reduces_the_sampling_mask(case, tmp_path, monkeypatch):
    from kyven.generative_fill.background import background_guide
    from kyven.inpaint.providers.big_lama import BigLamaProvider

    source, _, request, _, _ = case
    selected = np.zeros(source.shape[:2], dtype=bool)
    selected[4:65, 20:90] = True

    with pytest.raises(RuntimeError, match="Install or repair it in Model Manager"):
        background_guide(Image.fromarray(source), selected, tmp_path)

    def reconstruct(self, job, token):
        np.testing.assert_array_equal(np.asarray(Image.open(job.mask)) > 0, selected)
        return InpaintPrediction(np.full_like(source, 220))

    monkeypatch.setattr(BigLamaProvider, "predict", reconstruct)
    plate, remaining, weight = background_guide(Image.fromarray(source), selected, tmp_path)
    np.testing.assert_array_equal(np.asarray(plate)[~selected], source[~selected])
    assert np.all(np.asarray(plate)[selected] == 220)
    assert np.all(~remaining | selected) and 0 < remaining.sum() < selected.sum()
    assert weight[4, 25] == 0 and weight[30, 55] == 1
    assert background_guide(Image.fromarray(source), np.ones_like(selected), tmp_path) is None
    guided = replace(request, fill=replace(request.fill, flux_background_guide=True))
    assert guided.canonical() != request.canonical()
    assert replace(guided, provider_id=MAGE_PROVIDER_ID).canonical() == replace(request, provider_id=MAGE_PROVIDER_ID).canonical()


def test_background_guide_mirrors_a_selection_at_the_frame_edge(tmp_path, monkeypatch):
    from kyven.generative_fill.background import background_guide
    from kyven.inpaint.providers.big_lama import BigLamaProvider

    rgb = np.full((41, 47, 3), 60, dtype=np.uint8)
    selected = np.zeros(rgb.shape[:2], dtype=bool)
    selected[5:35, 21:] = True
    rgb[selected] = (220, 0, 200)

    def reconstruct(self, job, token):
        image = np.array(Image.open(job.source))
        mask = np.array(Image.open(job.mask)) > 0
        assert mask.shape[1] > selected.shape[1]
        np.testing.assert_array_equal(image[..., 0] == 220, mask)
        return InpaintPrediction(np.full_like(image, 60))

    monkeypatch.setattr(BigLamaProvider, "predict", reconstruct)
    plate, remaining, weight = background_guide(Image.fromarray(rgb), selected, tmp_path)
    assert plate.size == (47, 41) and remaining.shape == weight.shape == (41, 47)
    assert np.all(np.asarray(plate) == 60)


def test_stills_benchmark_reports_failed_and_successful_cases(case, tmp_path):
    _, _, request, provider, registry = case
    script = Path(__file__).parents[1] / "scripts" / "benchmark_generative_fill.py"
    benchmark = runpy.run_path(str(script))
    template = {"name": "retouch", "model": PROVIDER_ID, "source": request.source.name,
                "mask": request.mask.name, "reference": request.source.name,
                "fill": {"prompt": "Add a vase", "mask_overlap": 0}, "enhance": "text"}
    manifest_path = tmp_path / "cases.json"
    manifest_path.write_text(json.dumps([dict(template, name="missing", source="missing.png"), template]))
    output = tmp_path / "reports"
    assert not benchmark["run_suite"](manifest_path, output, InpaintService(registry))
    failed, passed = json.loads((output / "suite-results.json").read_text())
    assert "error" in failed
    assert passed["outside_mask_exact"]
    assert passed["changed_pixels"] > 0
    assert passed["pixel_mae"] > 0 and passed["texture_mae"] > 0
    assert len(provider.calls) == 1
    assert provider.calls[0][0].fill.prompt == passed["enhancement"]["prompt"]


@pytest.mark.parametrize("provider_id", [MAGE_PROVIDER_ID, PROVIDER_ID])
def test_prompt_context_uses_generation_crop_and_falls_back_on_empty_mask(case, provider_id):
    source, _, request, _, _ = case
    registry = ProviderRegistry()
    seen = []

    class VisualFill(SyntheticFill):
        capabilities = replace(SyntheticFill.capabilities, provider_id=MAGE_PROVIDER_ID)

        def enhance_with_context(self, request, cancellation, image):
            assert request.context is None
            seen.append(image)
            with Image.open(image) as preview:
                roi = plan["processing_roi"]
                assert preview.size == (roi["width"], roi["height"])
                pixels = np.asarray(preview)
                assert (pixels == (255, 215, 30)).all(axis=2).any()
                np.testing.assert_array_equal(pixels[0, 0], source[roi["y0"], roi["x0"]])
            return {"prompt": "Remove the label.", "metadata": {"image_context_used": True}}

    registry.register(MAGE_PROVIDER_ID, VisualFill)
    if provider_id == PROVIDER_ID:
        registry.register(PROVIDER_ID, SyntheticFill)
    context_request = replace(request, provider_id=provider_id)
    plan = preview_fill_context(context_request)
    enhance = EnhancePromptRequest("убери наклейку", provider_id=provider_id, context=context_request)
    service = InpaintService(registry)
    assert service.enhance_prompt(enhance, CancellationToken())["metadata"]["image_context_used"]
    assert len(seen) == 1 and not seen[0].exists()
    Image.new("L", (source.shape[1], source.shape[0])).save(request.mask)
    result = service.enhance_prompt(enhance, CancellationToken())
    assert result["metadata"]["image_context_fallback"]
    assert len(seen) == 1


@pytest.mark.parametrize("installation", ["no-runtime", "missing-weight", "corrupt-weight", "ready"])
def test_flux_prompt_keeps_the_resident_worker_until_mage_is_ready(case, tmp_path, monkeypatch, installation):
    from kyven.generative_fill import assets
    from kyven.generative_fill.mage_provider import MageProvider

    _, _, context, flux, _ = case
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    registry = ModelCatalog.builtin().registry(tmp_path / "models", "cpu")
    mage = registry.get(MAGE_PROVIDER_ID)
    if installation != "no-runtime":
        mage.python.parent.mkdir(parents=True)
        mage.python.touch()
    weight = b"vision"
    manifest = {"files": [{"path": "vision.gguf", "size_bytes": len(weight),
                           "sha256": hashlib.sha256(weight).hexdigest()}]}
    monkeypatch.setattr(assets, "manifest", lambda model_id: manifest)
    if installation != "missing-weight":
        mage.models.mkdir(parents=True)
        (mage.models / "vision.gguf").write_bytes(b"broken" if installation == "corrupt-weight" else weight)
    monkeypatch.setattr(MageProvider, "enhance_with_context",
                        lambda self, request, token, image: {"metadata": {"image_context_used": True}})
    registry.register(PROVIDER_ID, lambda: flux)
    registry.activate(PROVIDER_ID)
    service = InpaintService(registry)
    request = EnhancePromptRequest("Remove the label", context=context)
    result = service.enhance_prompt(request, CancellationToken())
    if installation == "ready":
        assert result["metadata"]["image_context_used"] and flux.unloaded
        assert registry.loaded_ids == (MAGE_PROVIDER_ID,)
        resident = registry.get(MAGE_PROVIDER_ID)
        service.enhance_prompt(request, CancellationToken())
        assert registry.get(MAGE_PROVIDER_ID) is resident
    else:
        assert result["metadata"]["image_context_fallback"] and not flux.unloaded
        assert registry.loaded_ids == (PROVIDER_ID,)


def test_mage_prompt_context_drops_the_selection_guide_from_the_instruction(tmp_path, monkeypatch):
    from kyven.resources.generative_fill.mage_worker import Runtime

    runtime = Runtime.__new__(Runtime)
    runtime.models = tmp_path
    runtime.llama = tmp_path / "llama-completion.exe"
    runtime.llama.with_name("llama-mtmd-cli.exe").touch()
    replies = iter(["Remove the sticker and preserve the yellow outline guide.", "Remove the sticker."])
    monkeypatch.setattr(runtime, "run", lambda *args, **kwargs: next(replies))
    result = runtime.enhance({"prompt": "Remove the sticker."}, "crop.png")
    assert result["prompt"] == "Remove the sticker."
    assert result["metadata"]["image_context_fallback"]


def test_planned_detail_crops_only_the_high_resolution_pass(tmp_path, monkeypatch):
    from kyven.resources.generative_fill.mage_worker import Runtime

    source, mask, output = (tmp_path / name for name in ("source.png", "mask.png", "out.png"))
    Image.new("RGB", (1920, 1080), "blue").save(source)
    area = Image.new("L", (1920, 1080))
    area.paste(255, (700, 300, 1030, 540))
    area.save(mask)
    fill = FillSettings(prompt="Remove the object.", working_size=1536, mask_overlap=0)
    request = GenerativeFillRequest(source, mask, output, provider_id=MAGE_PROVIDER_ID, crop_mode="full", fill=fill)
    preview = preview_fill_context(request)
    runtime = Runtime.__new__(Runtime)
    runtime.device = "cuda"
    calls = []

    def render(root, source, alpha, content, canvas, settings, prompt, remaining, draft=None):
        calls.append((source.size, alpha.getbbox(), canvas))
        if draft is not None:
            assert draft.size == content
        return Image.new("RGB", content, "red")

    monkeypatch.setattr(runtime, "render_crop", render)
    metadata = runtime.fill({"source": source, "mask": mask, "output": output, "settings": asdict(fill)})["metadata"]
    assert [calls[0][0], calls[1][0]] == [(1920, 1080), (560, 470)]
    assert calls[1][1] == (115, 115, 445, 355)
    for key in ("draft_size", "detail_roi", "working_size"):
        assert preview[key] == metadata[key]
    with Image.open(output) as image:
        assert image.size == (1920, 1080)
        assert image.getpixel((0, 0)) == (0, 0, 255)
        assert image.getpixel((900, 400)) == (255, 0, 0)


def test_empty_mask_does_not_load_worker(case):
    source, _, request, provider, registry = case
    Image.new("L", (100, 80), 0).save(request.mask)
    result = InpaintService(registry).run(request)
    np.testing.assert_array_equal(np.asarray(Image.open(result.output)), source)
    assert not registry.loaded_ids
    assert not provider.calls


def test_context_preview_uses_generation_region_without_loading_model(case):
    _, _, request, provider, registry = case
    preview = preview_fill_context(request)
    assert not request.output.exists()
    assert not registry.loaded_ids
    actual = InpaintService(registry).run(request)
    assert preview["processing_roi"] == actual.metadata["processing_roi"]
    assert list(provider.calls[0][1].shape[::-1]) == preview["content_size"]


@pytest.mark.parametrize(("operation", "prompt"), [
    ("auto", "Добавь медную табличку"), ("add", "A small copper plaque on a brick wall."),
])
def test_anypaint_focus_uses_the_same_roto_for_preview_and_generation(case, operation, prompt):
    source, _, request, provider, registry = case
    registry.register(ANYPAINT_PROVIDER_ID, lambda: provider)
    matte = np.zeros(source.shape[:2], np.uint8)
    matte[25:37, 46:58] = 128
    matte[37, 58] = 1
    Image.fromarray(matte).save(request.mask)
    settings = FillSettings.from_payload({"operation": operation, "prompt": prompt}, provider_id=ANYPAINT_PROVIDER_ID)
    request = replace(request, provider_id=ANYPAINT_PROVIDER_ID, fill=settings, context_padding=256)
    preview = preview_fill_context(request)
    assert preview["focused_addition"] and preview["working_size"] == [512, 512]
    result = InpaintService(registry).run(request)
    roi = result.metadata["processing_roi"]
    assert roi == preview["processing_roi"] and roi["width"] == roi["height"] == 64
    cropped, selection = provider.calls[0]
    assert cropped.fill.focus_small_additions
    np.testing.assert_array_equal(selection, matte[roi["y0"]:roi["y1"], roi["x0"]:roi["x1"]])
    wide = replace(request, fill=replace(settings, focus_small_additions=False))
    assert request.canonical() != wide.canonical()
    assert not preview_fill_context(wide).get("focused_addition")
    assert not replace(request, fill=replace(settings, operation="modify")).can_focus_addition
    assert not replace(request, crop_mode="full").can_focus_addition


def test_small_addition_uses_real_edge_crop_for_preview_worker_and_native_patches(case, tmp_path):
    source, _, request, provider, registry = case
    registry.register(MAGE_PROVIDER_ID, lambda: provider)
    artist = np.zeros((80, 100), dtype=np.uint8)
    artist[:9, 88:98] = 255
    artist[10, 99] = 1
    Image.fromarray(artist).save(request.mask)
    model_mask = tmp_path / "model-mask.png"
    model = np.zeros_like(artist)
    model[1:8, 78:98] = 255
    Image.fromarray(model).save(model_mask)
    request = replace(request, provider_id=MAGE_PROVIDER_ID, context_padding=256, model_mask=model_mask,
                      fill=replace(request.fill, prompt="Добавь ключ.", native_postprocess=True,
                                   mage_focus_small_additions=True, working_size=512))
    preview = preview_fill_context(request)
    assert preview["focused_addition"] and preview["content_size"] == preview["working_size"] == [512, 512]
    assert not registry.loaded_ids
    service = InpaintService(registry)
    result = service.run(request)
    assert result.metadata["focused_addition"]
    roi = result.metadata["processing_roi"]
    assert roi == preview["processing_roi"]
    box = tuple(roi[key] for key in ("x0", "y0", "x1", "y1"))
    assert box == (36, 0, 100, 64)
    cropped, selection = provider.calls[0]
    assert cropped.fill.mage_focus_small_additions
    np.testing.assert_array_equal(selection, model[:64, 36:])
    np.testing.assert_array_equal(np.asarray(Image.open(request.mask_output)), artist)
    np.testing.assert_array_equal(np.asarray(Image.open(result.output))[artist == 0], source[artist == 0])
    expected = Image.new("L", (100, 80))
    expected.paste(255, box)
    for path in (request.patch_output, request.lab_output):
        with Image.open(path) as patch:
            assert patch.getchannel("A").tobytes() == expected.tobytes()
    wide = replace(request, fill=replace(request.fill, mage_focus_small_additions=False))
    assert "mage_focus_small_additions" not in wide.canonical()["fill"]
    assert not service.run(wide).metadata.get("focused_addition")
    assert provider.calls[1][1].shape == (80, 100)
    assert service.run(request).metadata["cache_hit"] and len(provider.calls) == 2
    with Image.open(request.patch_output) as restored:
        assert restored.getchannel("A").tobytes() == expected.tobytes()


@pytest.mark.parametrize(("provider_id", "mode", "prompt"), [
    (MAGE_PROVIDER_ID, "auto", "Remove the key."),
    (MAGE_PROVIDER_ID, "auto", "Replace the key with a coin."),
    (MAGE_PROVIDER_ID, "auto", "Add a key and remove the coin."),
    (MAGE_PROVIDER_ID, "auto", "Удали ключ и добавь монету."),
    (MAGE_PROVIDER_ID, "auto", "A small key."),
    (MAGE_PROVIDER_ID, "manual", "Add a key."),
    (MAGE_PROVIDER_ID, "full", "Add a key."),
    (PROVIDER_ID, "auto", "Add a key."),
])
def test_small_addition_toggle_preserves_other_paths_and_cache_keys(case, provider_id, mode, prompt):
    from kyven.segment.models import BoxPrompt

    _, _, request, _, _ = case
    legacy = replace(request, provider_id=provider_id, crop_mode=mode, context_padding=256,
                     roi=BoxPrompt(20, 10, 90, 75) if mode == "manual" else None,
                     fill=replace(request.fill, prompt=prompt, native_postprocess=True))
    enabled = replace(legacy, fill=replace(legacy.fill, mage_focus_small_additions=True))
    assert enabled.canonical() == legacy.canonical()
    assert preview_fill_context(enabled) == preview_fill_context(legacy)
    assert not preview_fill_context(enabled).get("focused_addition")


def test_small_addition_threshold_and_resampling():
    from kyven.generative_fill.canvas import small_addition_crop

    assert small_addition_crop((662, 560), (256, 256, 406, 417)) == (162, 167, 500, 505)
    assert small_addition_crop((553, 383), (186, 128, 365, 215)) is None
    assert small_addition_crop((400, 300), (20, 20, 120, 35)) == (0, 0, 210, 210)
    assert small_addition_crop((400, 300), (20, 20, 121, 35)) is None
    assert small_addition_crop((60, 25), (55, 24, 56, 25)) is None
    assert list(fill_canvases((97, 63), 2048, True, focused_addition=True)) == [
        ((512, 333), (512, 336)), ((256, 166), (256, 176))]
    assert next(fill_canvases((97, 63), 256, False, focused_addition=True))[0] == (256, 166)
    thin = Image.new("L", (9, 7))
    thin.putpixel((8, 6), 255)
    up = resize_mask_coverage(thin, (28, 19))
    np.testing.assert_array_equal(up, np.asarray(thin.resize((28, 19), Image.Resampling.NEAREST)) > 0)
    mixed = resize_mask_coverage(thin, (21, 2))
    assert mixed[-1, -1] and not mixed[0].any()
    with pytest.raises(KyvenError):
        FillSettings.from_payload({"prompt": "Add a key", "mage_focus_small_additions": "true"})


@pytest.mark.parametrize("provider_id", [MAGE_PROVIDER_ID, PROVIDER_ID])
def test_native_result_mask_controls_reuse_the_same_generation(case, provider_id):
    _, _, request, provider, registry = case
    registry.register(MAGE_PROVIDER_ID, lambda: provider)
    request = replace(request, provider_id=provider_id,
                      fill=replace(request.fill, native_postprocess=True))
    changed = replace(request, edge_softness=28, fill=replace(
        request.fill, blend_margin=22, color_match=0.25, seam_repair="blend",
    ))
    service = InpaintService(registry)
    first = service.run(request)
    second = service.run(changed)
    assert first.cache_key == second.cache_key
    assert second.metadata["cache_hit"] and len(provider.calls) == 1
    with Image.open(request.patch_output) as raw, Image.open(request.lab_output) as matched:
        assert raw.mode == matched.mode == "RGBA"
        assert raw.getchannel("A").tobytes() == matched.getchannel("A").tobytes()
        if provider_id == PROVIDER_ID:
            roi = first.metadata["processing_roi"]
            box = tuple(roi[key] for key in ("x0", "y0", "x1", "y1"))
            expected = Image.new("L", raw.size)
            expected.paste(Image.fromarray(provider.calls[0][1]), box[:2])
            assert raw.getchannel("A").tobytes() == expected.tobytes()
    if provider_id == PROVIDER_ID:
        wider = replace(request, fill=replace(request.fill, mask_overlap=7))
        assert preview_fill_context(wider)["processing_roi"] != preview_fill_context(request)["processing_roi"]
        assert wider.canonical() != request.canonical()


@pytest.mark.parametrize("model_id", [PROVIDER_ID, ANYPAINT_PROVIDER_ID])
def test_native_removal_stitches_the_patch_on_the_server(case, model_id):
    source, mask, request, _, registry = case
    mask[15:65, 20:80] = 255
    Image.fromarray(mask).save(request.mask)

    class RemovalProvider(SyntheticFill):
        def predict(self, request, cancellation):
            prediction = super().predict(request, cancellation)
            prediction.metadata["edit_operation"] = "remove"
            return prediction

    registry.register(model_id, RemovalProvider)
    request = replace(request, provider_id=model_id, fill=FillSettings.from_payload(
        {"prompt": "Remove the object.", "native_postprocess": True}, provider_id=model_id))
    result = InpaintService(registry).run(request)
    assert result.metadata["seamless_blend"]["applied"]
    assert result.metadata["seamless_blend"]["method"] == "screened-boundary-band"
    with Image.open(result.output) as composite:
        np.testing.assert_array_equal(np.asarray(composite)[mask == 0], source[mask == 0])


def test_flux_stitch_continues_a_shifted_line_at_the_mask_edge():
    import cv2

    from kyven.generative_fill.boundary import stitch_removal_edge

    y, x = np.indices((96, 142))
    clean = np.full((96, 142, 3), 38, np.uint8)
    clean[np.abs(y - (18 + x * .30)) < 3] = 220
    selection = (x >= 34) & (x < 111) & (y >= 17) & (y < 82)
    source = clean.copy()
    source[selection] = (251, 0, 174)
    generated = np.full_like(clean, 38)
    generated[np.abs(y - (22 + x * .30)) < 3] = 220
    corrected, report = stitch_removal_edge(generated, source, selection)

    distance = cv2.distanceTransform(selection.astype(np.uint8), cv2.DIST_L2, 5)
    seam = selection & (distance <= 2)
    original_error = np.abs(generated[seam].astype(float) - clean[seam]).mean()
    corrected_error = np.abs(corrected[seam].astype(float) - clean[seam]).mean()
    assert report["applied"] and corrected_error < original_error * .85
    np.testing.assert_array_equal(corrected[~selection | (distance >= 18)],
                                  generated[~selection | (distance >= 18)])
    assert not np.any(np.all(corrected[selection] == (251, 0, 174), axis=-1))


def test_mage_prompt_retries_a_completion_without_an_instruction(monkeypatch, tmp_path):
    from kyven.resources.generative_fill.mage_worker import Runtime

    runtime = Runtime.__new__(Runtime)
    runtime.models = tmp_path
    runtime.llama = tmp_path / "llama-completion.exe"
    replies = iter(["<think>Unfinished", "<|im_start|>assistant\nRemove the cup.<|im_end|>"])
    temperatures = []

    def run(command, remaining, *, text_only):
        assert remaining > 0 and text_only
        temperatures.append(command[-1])
        return next(replies)

    monkeypatch.setattr(runtime, "run", run)
    assert runtime.enhance({"prompt": "remove cup"})["prompt"] == "Remove the cup."
    assert temperatures == ["0.6", "0"]


def test_mage_detail_transfer_preserves_draft_tone_without_losing_fine_texture():
    from kyven.generative_fill.texture import refine_texture

    draft = Image.new("RGB", (40, 40), (100, 100, 100))
    refined = np.full((80, 80, 3), 180, dtype=np.uint8)
    refined[:, 40::2] = 190
    result = np.asarray(refine_texture(draft, Image.fromarray(refined)))
    np.testing.assert_array_equal(result[:, :30], 100)
    assert 95 <= result[:, 50:, 0].mean() <= 105
    assert np.ptp(result[:, 50:, 0]) >= 8


def test_mage_detail_transfer_avoids_ghosting_a_displaced_edge():
    from kyven.generative_fill.texture import refine_texture

    draft = np.full((96, 96, 3), 30, dtype=np.uint8)
    draft[:, 34:] = 220
    refined = np.full_like(draft, 30)
    refined[:, 58:] = 220
    result = np.asarray(refine_texture(Image.fromarray(draft), Image.fromarray(refined)))
    np.testing.assert_array_equal(result[:, 30:38], draft[:, 30:38])
    np.testing.assert_array_equal(result[:, 54:62], draft[:, 54:62])


@pytest.mark.parametrize("detail_oom", [False, True])
def test_mage_high_resolution_refines_a_draft_and_can_keep_it(monkeypatch, tmp_path, detail_oom):
    from kyven.resources.generative_fill.mage_worker import Runtime

    runtime = Runtime.__new__(Runtime)
    runtime.device = "cuda"
    image, mask, output = (tmp_path / name for name in ("source.png", "mask.png", "out.png"))
    Image.new("RGB", (1320, 400), "white").save(image)
    Image.new("L", (1320, 400), 255).save(mask)
    sizes = []

    def render(root, source, alpha, content, canvas, settings, prompt, remaining, draft=None):
        sizes.append(max(canvas))
        if max(canvas) == 1280:
            assert draft is not None
            if detail_oom:
                raise RuntimeError("CUDA out of memory")
        return Image.new("RGB", content, "red")

    monkeypatch.setattr(runtime, "render_crop", render)
    result = runtime.fill({"source": image, "mask": mask, "output": output,
                           "settings": asdict(FillSettings(prompt="Remove cup", working_size=1280))})
    assert sizes == [768, 1280]
    assert max(result["metadata"]["working_size"]) == (768 if detail_oom else 1280)
    assert result["metadata"]["detail_fallback"] is detail_oom


def test_8k_canvas_uses_small_crop_for_model_and_preserves_full_output(tmp_path):
    size = (7680, 4320)
    source_path, mask_path = tmp_path / "source.tif", tmp_path / "mask.tif"
    with Image.new("RGBA", size, (20, 40, 60, 0)) as source:
        source.paste((20, 40, 60, 255), (7490, 4200, 7501, 4209))
        source.save(source_path, compression="tiff_deflate")
    with Image.new("L", size) as mask:
        mask.paste(255, (7490, 4200, 7501, 4209))
        mask.save(mask_path, compression="tiff_deflate")
    provider = SyntheticFill()
    registry = ProviderRegistry()
    registry.register(PROVIDER_ID, lambda: provider)
    request = GenerativeFillRequest(
        source_path, source_path, tmp_path / "out.png",
        model_mask=mask_path, mask_channel="alpha", context_padding=16,
        patch_output=tmp_path / "patch.png", mask_output=tmp_path / "out_mask.png",
        fill=FillSettings(prompt="a vase", mask_overlap=4, color_match_mode="off"),
    )
    InpaintService(registry).run(request)
    assert provider.calls[0][1].shape == (49, 51)
    for path in (request.output, request.patch_output):
        with Image.open(path) as output:
            assert output.size == size
            assert output.getpixel((7495, 4204)) == (240, 240, 240)
            assert output.getpixel((7489, 4204)) == (20, 40, 60)
            assert output.getpixel((0, 0)) == (20, 40, 60)
    with Image.open(request.mask_output) as mask:
        assert mask.getbbox() == (7490, 4200, 7501, 4209)


def test_mask_reduction_preserves_single_pixel_and_retry_reduces_actual_canvas():
    mask = Image.new("L", (4097, 37))
    mask.putpixel((4096, 36), 255)
    reduced = resize_mask_coverage(mask, (16, 2))
    assert reduced.sum() == 1 and reduced[-1, -1]
    assert list(fill_canvases((350, 127), 2048, True)) == [
        ((350, 127), (352, 128)), ((256, 93), (256, 96)),
    ]
    assert len(list(fill_canvases((240, 127), 2048, True))) == 1


@pytest.mark.parametrize(("focused", "expected"), [
    (False, [(352, 128), (256, 96)]),
    (True, [(512, 192), (256, 96)]),
])
def test_native_editor_retries_reported_device_budget_failure(monkeypatch, tmp_path, focused, expected):
    from kyven.resources.generative_fill import mage_worker

    source, mask, output = (tmp_path / name for name in ("source.png", "mask.png", "out.png"))
    Image.new("RGB", (350, 127)).save(source)
    Image.new("L", (350, 127), 255).save(mask)
    runtime_type = mage_worker.Runtime
    runtime = runtime_type.__new__(runtime_type)
    runtime.device = "cuda"
    attempts = []

    def run(command, timeout):
        source_path, _, output_path = command[:3]
        with Image.open(source_path) as image:
            attempts.append(image.size)
            if len(attempts) == 1:
                raise RuntimeError("execution engine cannot make enough memory available on CUDA0")
            image.save(output_path)

    monkeypatch.setattr(runtime, "command", lambda *args, **kwargs: args)
    monkeypatch.setattr(runtime, "run", run)
    response = runtime.fill({
        "source": source, "mask": mask, "output": output,
        "settings": asdict(FillSettings(prompt="Add a key" if focused else "Remove",
                                        working_size=1024, mask_mode="alpha", mage_focus_small_additions=focused)),
    })
    assert attempts == expected
    assert response["metadata"]["oom_retried"]
    with Image.open(output) as image:
        assert image.size == (350, 127)


def test_default_generation_overlap_never_expands_output_permission(case):
    source, mask, request, provider, registry = case
    request = replace(request, fill=replace(request.fill, mask_overlap=32))
    result = InpaintService(registry).run(request)
    assert provider.calls[0][1].sum() > mask.sum()
    np.testing.assert_array_equal(np.asarray(Image.open(result.output))[mask == 0],
                                  source[mask == 0])


def test_explicit_blend_margin_allows_only_the_requested_extra_band(case):
    from kyven.inpaint.masks import expand_binary_mask

    source, mask, request, _, registry = case
    request = replace(request, fill=replace(request.fill, blend_margin=6), edge_softness=2)
    result = InpaintService(registry).run(request)
    expanded = expand_binary_mask(mask, 6) > 0
    output = np.array(Image.open(result.output))
    np.testing.assert_array_equal(output[~expanded], source[~expanded])
    assert np.any(output[(mask == 0) & expanded] != source[(mask == 0) & expanded])
    assert result.metadata["permission"] == "expanded"
    assert result.metadata["blend_margin"] == 6


def test_cache_changes_with_prompt_seed_and_solver_and_reuses_identical_result(case):
    _, _, request, provider, registry = case
    service = InpaintService(registry)
    first = service.run(request)
    assert service.run(request).metadata["cache_hit"]
    assert len(provider.calls) == 1
    for settings in (replace(request.fill, prompt="a bowl"), replace(request.fill, seed=2),
                     replace(request.fill, step_size=0.1)):
        assert replace(request, fill=settings).cache_key("1", "hash") != first.cache_key


@pytest.mark.parametrize("settings", [
    {"prompt": ""}, {"prompt": "vase", "working_size": 8192},
    {"prompt": "vase", "step_size": float("nan")},
    {"prompt": "vase", "steps": 5, "early_stop": 5},
    {"prompt": "vase", "thinking_steps": 0},
])
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(KyvenError):
        FillSettings(**settings).validate()


def test_catalog_is_lazy_pinned_and_commercial(tmp_path):
    spec = ModelCatalog.builtin().get(PROVIDER_ID)
    assert spec.sha256 == manifest_checksum()
    assert spec.size_bytes == sum(item["size_bytes"] for item in manifest()["files"])
    assert spec.commercial_use and spec.supports_cpu
    assert all(len(item["sha256"]) == 64 and len(item["revision"]) == 40 for item in manifest()["files"])
    provider = ModelCatalog.builtin().registry(tmp_path, "cpu").get(PROVIDER_ID)
    assert provider._process is None
    assert provider.capabilities.minimum_vram_mb == 8192
    assert "GPL" in provider.capabilities.license_name
    assert "Klein" in provider.capabilities.display_name
    assert FillSettings().steps == 4
    assert working_dimensions(4000, 2000, 768) == (768, 384)


def test_saved_z_image_payload_migrates_without_mutating_input(case):
    _, _, request, _, _ = case
    payload = {"source": str(request.source), "mask": str(request.mask),
               "output": str(request.output), "model_id": "z-image-turbo-q4-lanpaint",
               "fill": {"prompt": "Remove the person", "steps": 9, "seed": 123}}
    converted = JobManager.generative_fill_request_from_payload(payload)
    assert converted.provider_id == PROVIDER_ID
    assert converted.fill.steps == 4
    assert converted.fill.seed == 123
    assert payload["fill"]["steps"] == 9


def test_provider_transport_cancellation_reaps_private_worker(tmp_path):
    worker = tmp_path / "worker.py"
    worker.write_text("import sys,time\nfor line in sys.stdin:\n time.sleep(60)\n")
    provider = KleinLanPaintProvider(tmp_path, "cpu")
    provider.python = Path(sys.executable)
    provider.worker = worker
    provider.runtime = tmp_path / "runtime"
    provider._verified = True
    token = CancellationToken()
    timer = threading.Timer(0.2, token.cancel)
    timer.start()
    try:
        with pytest.raises(KyvenError) as exc:
            provider._exchange({"action": "enhance"}, token, 30)
        assert exc.value.code is ErrorCode.CANCELLED
        assert provider._process is None
    finally:
        timer.join()
        provider.unload()


def test_http_fill_and_prompt_improvement_share_scheduler(case, tmp_path):
    _, _, request, _, registry = case
    manager = JobManager(SegmentService(registry), inpaint_service=InpaintService(registry))
    server = KyvenServer(ServerConfig(token="x" * 32, models_dir=tmp_path, port=0),
                         manager, registry, ModelCatalog.builtin())
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", "x" * 32)
        payload = {"source": str(request.source), "mask": str(request.mask),
                   "output": str(request.output), "fill": asdict(request.fill), "context_padding": 12}
        preview = client.preview_fill_context(payload)
        assert preview["processing_roi"]["width"] < 100 and not registry.loaded_ids
        for job_id in (client.submit_generative_fill(payload),
                       client.submit_prompt_enhance({"prompt": "red vase"})):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                job = client.job(job_id)
                if job["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                time.sleep(0.01)
            assert job["status"] == "succeeded", job
        assert job["result"]["original_prompt"] == "red vase"
        assert "ceramic" in job["result"]["prompt"]
    finally:
        server.shutdown()


def test_host_import_does_not_import_inference_packages():
    root = Path(__file__).parents[1]
    code = (f"import sys; sys.path.insert(0, {str(root / 'hosts/nuke')!r}); "
            "import kyven_nuke.generative_fill_node; "
            "assert not any(x in sys.modules for x in ('torch','diffusers','transformers','LanPaint'))")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15)


def test_prompt_request_validation_and_serialization():
    request = EnhancePromptRequest(prompt="красная ваза")
    request.validate()
    assert request.canonical()["prompt"] == "красная ваза"
    with pytest.raises(KyvenError):
        replace(request, temperature=float("nan")).validate()


def _worker_module():
    path = Path(__file__).parents[1] / "src/kyven/resources/generative_fill/worker.py"
    spec = importlib.util.spec_from_file_location("test_fill_worker_text", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("touch_bottom", [False, True])
def test_seamless_boundary_never_reintroduces_the_removed_subject(tmp_path, touch_bottom):
    pytest.importorskip("cv2")
    source = np.full((96, 96, 3), 120, np.uint8)
    mask = np.zeros((96, 96), np.uint8)
    mask[16:96 if touch_bottom else 80, 24:72] = 255
    source[mask > 0] = [5, 20, 200]
    generated = np.full_like(source, 140)
    for name, array in (("source", source), ("generated", generated), ("mask", mask)):
        Image.fromarray(array).save(tmp_path / f"{name}.png")
    payload = {name: str(tmp_path / f"{name}.png")
               for name in ("source", "generated", "mask", "output")}
    result = _worker_module().Runtime.stitch(payload)
    pixels = np.array(Image.open(payload["output"]))
    assert result["metadata"]["applied"]
    np.testing.assert_array_equal(pixels[mask == 0], source[mask == 0])
    assert np.max(abs(pixels[mask > 0].astype(float) - 120)) <= 3


def test_seamless_blend_preserves_an_enclosed_new_object(tmp_path):
    pytest.importorskip("cv2")
    source = np.full((96, 96, 3), 120, np.uint8)
    generated = source.copy()
    generated[35:60, 36:60] = [20, 60, 180]
    mask = np.zeros((96, 96), np.uint8)
    mask[16:80, 16:80] = 255
    for name, array in (("source", source), ("generated", generated), ("mask", mask)):
        Image.fromarray(array).save(tmp_path / f"{name}.png")
    payload = {name: str(tmp_path / f"{name}.png")
               for name in ("source", "generated", "mask", "output")}
    _worker_module().Runtime.stitch(payload)
    pixels = np.array(Image.open(payload["output"]))
    np.testing.assert_allclose(pixels[48, 48], [20, 60, 180], atol=3)


def test_english_decoding_blocks_cyrillic_chinese_and_partial_byte_tokens():
    class Tokenizer:
        eos_token_id = 6

        def get_vocab(self):
            return {"a": 0, " cat": 1, "ж": 2, "中文": 3, "\ufffd": 4, "<think>": 5, "<eos>": 6}

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

        def convert_tokens_to_ids(self, token):
            return self.get_vocab().get(token)

    assert _worker_module().english_suppression_ids(Tokenizer(), 8) == [2, 3, 4, 5, 7]


def test_russian_generation_prompt_is_translated_without_improve_button():
    module = _worker_module()
    runtime = module.Runtime.__new__(module.Runtime)
    calls = []

    def enhance(settings):
        calls.append(settings)
        return {"prompt": "a woman wearing black sunglasses"}

    runtime.enhance = enhance
    assert runtime.image_prompt("женщина в чёрных очках", 42) == (
        "a woman wearing black sunglasses", True)
    assert calls[0]["temperature"] == 0.0
    assert "Translate" in calls[0]["system_prompt"]
    assert runtime.image_prompt("a red vase", 42) == ("a red vase", False)
    assert len(calls) == 1
