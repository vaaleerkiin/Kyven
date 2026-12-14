"""MOSS AnyPaint contract tests. No downloads or private inference packages."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kyven.errors import KyvenError
from kyven.generative_fill.assets import manifest
from kyven.generative_fill.models import (
    ANYPAINT_PROVIDER_ID,
    MAGE_PROVIDER_ID,
    PROVIDER_ID,
    FillSettings,
)
from kyven.models.catalog import ModelCatalog
from kyven.resources.generative_fill import anypaint_worker as worker
from kyven.server.jobs import JobManager


def test_catalog_is_base_anypaint_and_unmerged_dmd2():
    catalog = ModelCatalog.builtin()
    assert {spec.model_id for spec in catalog.list("generative_fill")} == {
        ANYPAINT_PROVIDER_ID, MAGE_PROVIDER_ID, PROVIDER_ID,
    }
    spec = catalog.get(ANYPAINT_PROVIDER_ID)
    assert spec.runtime == "moss-fill" and spec.commercial_use
    files = {f["path"]: f for f in manifest(ANYPAINT_PROVIDER_ID)["files"]}
    assert "moss_image_base_int8" in files["transformer/moss_base_int8.safetensors"]["url"]
    assert files["moss_anypaint_rank32.safetensors"]["sha256"] == (
        "151701bc1a4f572bb62af22e4bc2c6db5b3a755b95c1ae93ad1a388d1ec17078"
    )
    assert files["lora_dmd2.safetensors"]["sha256"] == (
        "7683fe1fb51f73f5d690f24dd6b7f46f31ab9a9873729a854ac5c9a420ffe6f2"
    )
    for path, entry in files.items():
        assert not Path(path).is_absolute() and ".." not in Path(path).parts
        assert f"/resolve/{entry['revision']}/" in entry["url"]
        assert "chinoll" not in entry["url"] and not path.endswith(".py")


def test_job_accepts_promptless_remove_and_rejects_full_frame_or_second_mask(tmp_path):
    Image.new("RGB", (48, 32)).save(tmp_path / "source.png")
    Image.new("L", (48, 32), 255).save(tmp_path / "mask.png")
    Image.new("L", (48, 32)).save(tmp_path / "other.png")
    payload = {"source": str(tmp_path / "source.png"), "mask": str(tmp_path / "mask.png"),
               "output": str(tmp_path / "result.png"), "model_id": ANYPAINT_PROVIDER_ID,
               "fill": {"operation": "remove"}}
    request = JobManager.generative_fill_request_from_payload(payload)
    assert request.mask_channel == "alpha" and request.fill.mask_mode == "alpha"
    assert (request.fill.working_size, request.fill.steps, request.fill.mask_overlap) == (512, 8, 0)
    assert "thinking_steps" not in request.canonical()["fill"]
    for change in ({"mask_mode": "full_frame"}, {"mask_mode": "binary"}, {"operation": "add"},
                   {"operation": "modify"}, {"operation": "replace"}, {"blend_margin": 1}):
        with pytest.raises(KyvenError):
            replace(request, fill=replace(request.fill, **change)).validate()
    with pytest.raises(KyvenError):
        replace(request, model_mask=tmp_path / "other.png").validate()
    with pytest.raises(KyvenError):
        JobManager.generative_fill_request_from_payload({k: v for k, v in payload.items() if k != "mask"})
    changed = replace(request, fill=replace(request.fill, prompt="a blue vase", operation="add"))
    assert changed.cache_key("v", "sha") != replace(
        changed, fill=replace(changed.fill, operation="modify")).cache_key("v", "sha")
    assert changed.cache_key("v", "sha") == replace(
        changed, fill=replace(changed.fill, thinking_steps=3)).cache_key("v", "sha")


def test_brush_hides_subject_before_encoding_and_keeps_thin_edges():
    rgb = np.full((32, 48, 3), [20, 30, 40], dtype=np.uint8)
    rgb[3:9, 5:8] = 220
    matte = np.zeros(rgb.shape[:2], dtype=np.uint8)
    matte[3:9, 5:8] = 1
    original, clean, selected = worker.canvas_inputs(
        Image.fromarray(rgb), Image.fromarray(matte), (48, 32), (48, 32))
    np.testing.assert_array_equal(original, rgb)
    np.testing.assert_array_equal(selected, matte > 0)
    np.testing.assert_array_equal(clean, np.broadcast_to([20, 30, 40], rgb.shape))
    thin = Image.new("L", (801, 1024))
    thin.putpixel((800, 1023), 1)
    _, reference, selected = worker.canvas_inputs(Image.new("RGB", thin.size), thin, (401, 512), (416, 512))
    assert selected[-1, 400:].all() and not selected[:, :400].any()
    assert max(reference.shape) == 384
    with pytest.raises(ValueError, match="empty"):
        worker.canvas_inputs(Image.fromarray(rgb), Image.new("L", (48, 32)), (48, 32), (48, 32))


@pytest.mark.parametrize(("prompt", "expected"), [
    ("убери машину", "remove"), ("Добавь вазу", "add"), ("замени чашку на книгу", "replace"),
    ("Change the wall to red", "modify"), ("remove the sign and add a lamp", "replace"),
])
def test_action_selection(prompt, expected):
    assert worker.edit_operation({"prompt": prompt}) == expected
    assert worker.edit_operation({"prompt": prompt, "operation": "modify"}) == "modify"


@pytest.mark.parametrize("operation", ["remove", "replace"])
def test_destructive_edits_hide_the_old_silhouette_without_growing_roto(operation):
    pytest.importorskip("cv2")
    rgb = np.full((48, 48, 3), 64, dtype=np.uint8)
    selected = np.zeros((48, 48), dtype=bool)
    selected[4:38, 6:20] = True
    selected[24:38, 6:38] = True
    rgb[selected] = 220
    rgb[8:12, 28:32] = 123
    source = Image.fromarray(rgb)
    matte = Image.fromarray(selected.astype(np.uint8))
    known, reference, sampling = worker.canvas_inputs(source, matte, source.size, source.size, operation)
    np.testing.assert_array_equal(sampling, selected)
    np.testing.assert_array_equal(known[~selected], rgb[~selected])
    assert known[selected].max() < 150
    assert (reference[4:38, 6:38] == 64).all()


def test_removal_guide_only_replaces_selected_context_and_changes_cache(tmp_path, monkeypatch):
    from kyven.generative_fill import anypaint_provider

    source = Image.new("RGB", (48, 32), "red")
    mask = Image.new("L", source.size, 0)
    mask.paste(1, (4, 3, 10, 9))
    guide = Image.new("RGB", source.size, "blue")
    known, reference, selected = worker.canvas_inputs(
        source, mask, source.size, source.size, "remove", guide=guide)
    np.testing.assert_array_equal(selected, np.asarray(mask) > 0)
    np.testing.assert_array_equal(known[selected], np.asarray(guide)[selected])
    np.testing.assert_array_equal(known[~selected], np.asarray(source)[~selected])
    np.testing.assert_array_equal(reference, known)
    provider = anypaint_provider.MossAnyPaintProvider(tmp_path)
    standalone = provider.capabilities.provider_version
    monkeypatch.setattr(anypaint_provider, "removal_guide_available", lambda _: True)
    assert provider.capabilities.provider_version != standalone


def test_border_removal_reflects_the_matte_and_crops_the_draft_back(tmp_path, monkeypatch):
    from kyven.generative_fill import anypaint_provider, background

    source = Image.new("RGB", (192, 210), "red")
    matte = Image.new("L", source.size)
    matte.paste(1, (80, 175, 120, 210))

    def estimate(plate, selected, *args):
        assert plate.size == (192, 274)
        assert selected[210, 80] and not selected[210, 79]
        assert not selected[-1].any()
        return plate, None, None

    monkeypatch.setattr(anypaint_provider, "removal_guide_available", lambda _: True)
    monkeypatch.setattr(background, "background_guide", estimate)
    guide = worker.removal_guide(source, matte, tmp_path, tmp_path)
    assert guide.size == source.size
    assert worker.removal_guide(source, Image.new("L", source.size, 255), tmp_path, tmp_path) is None


def test_caption_handles_empty_removal_and_does_not_discard_background_directions():
    runtime = worker.Runtime.__new__(worker.Runtime)
    assert runtime.caption("", "remove", 42) == worker.EMPTY_BACKGROUND
    assert runtime.caption("a ceramic bowl of lemons", "add", 42) == "a ceramic bowl of lemons"
    received = []

    def enhance(request, *, output_contract):
        received.append(request)
        return {"prompt": "an empty brick wall"}

    runtime.enhance = enhance
    assert runtime.caption("Удали вывеску, продолжи кирпичную стену", "remove", 42) == "an empty brick wall"
    assert "кирпичную" in received[0]["prompt"]


def test_known_latents_are_restored_at_each_step_and_strokes_survive():
    torch = pytest.importorskip("torch")
    from kyven.resources.generative_fill.anypaint_model import sample, schedule

    known = torch.full((1, 2, 1, 2), 5.0)
    mask = torch.zeros(1, 1, 16, 32)
    mask[0, 0, 15, 31] = 1
    observed = []

    class Predictor:
        def reference_cache(self, reference, size, length):
            assert reference is known and length == 4 and tuple(size) == (1, 2)
            return "cached"

        def __call__(self, x, timestep, text, cache):
            assert cache == "cached"
            observed.append(x)
            return torch.ones_like(x)

    result = sample(Predictor(), known, known, torch.zeros(1, 4, 2), mask, 8, 42, lambda *_: None)
    noise = torch.randn(known.shape, generator=torch.Generator().manual_seed(42))
    sigmas = schedule(8)
    assert len(observed) == 8
    torch.testing.assert_close(sigmas, torch.tensor([1, .968, .926, .871, .791, .671, .463, .024, 0]))
    for current, sigma in zip(observed, sigmas[:-1], strict=True):
        expected = ((1 - sigma) * known + sigma * noise).bfloat16()
        torch.testing.assert_close(current[..., 0], expected[..., 0])
    torch.testing.assert_close(result[..., 0], known[..., 0])
    torch.testing.assert_close(result[..., 1], noise[..., 1] - 1)
    observed.clear()
    guided = sample(Predictor(), known, known, torch.zeros(1, 4, 2), mask, 8, 42,
                    lambda *_: None, guide_background=True)
    torch.testing.assert_close(guided[..., 0], known[..., 0])
    # The guide shapes the initial scene but never replaces the final model output.
    assert (guided[..., 1] > result[..., 1]).all() and (guided[..., 1] < known[..., 1]).all()


def test_reference_cache_and_unmerged_adapter_cpu():
    torch = pytest.importorskip("torch")
    from kyven.resources.generative_fill.anypaint_model import AdaptedLinear, AnyPaintDiT

    with torch.inference_mode():
        model = AnyPaintDiT(dim=32, ffn_dim=64, num_heads=2, num_layers=2,
                            text_dim=16, freq_dim=16, latent_channels=8)
        layer = model.layers[0].proj["q"]
        task = (torch.randn(2, 32).bfloat16(), torch.randn(32, 2).bfloat16())
        distill = (torch.randn(4, 32), torch.randn(32, 4))
        adapted = AdaptedLinear(layer, task, distill)
        model.layers[0].proj["q"] = adapted
        assert adapted.dmd_A.dtype == torch.float32 and adapted.lora_A.dtype == torch.bfloat16
        latent, text = torch.randn(1, 8, 2, 3), torch.randn(1, 5, 16)
        ref = torch.randn(1, 8, 1, 2)
        cache = model.reference_cache(ref, (2, 3), 5)
        assert len(cache) == 2 and cache[0][0].shape == (1, 2, 2, 16)
        prediction = model(latent, torch.tensor(800), text, cache)
        assert prediction.shape == latent.shape and torch.isfinite(prediction).all()
        alternate = model.reference_cache(-ref, (2, 3), 5)
        assert not torch.equal(prediction, model(latent, torch.tensor(800), text, alternate))


def test_worker_retries_smaller_after_oom_and_returns_raw_patch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    runtime = worker.Runtime(tmp_path, "cpu")
    monkeypatch.setattr(runtime, "encode_text", lambda *args: ("empty room", None))
    attempts = []

    def render(rgb, reference, selected, text, settings, low_memory):
        attempts.append((rgb.shape[:2], low_memory))
        if not low_memory:
            raise torch.cuda.OutOfMemoryError()
        return Image.new("RGB", (rgb.shape[1], rgb.shape[0]), "red"), {}

    monkeypatch.setattr(runtime, "render", render)
    source, mask, result = (tmp_path / f"{key}.png" for key in ("source", "mask", "patch"))
    Image.new("RGB", (480, 128)).save(source)
    matte = Image.new("L", (480, 128))
    matte.putpixel((100, 25), 1)
    matte.save(mask)
    response = runtime.fill({"source": source, "mask": mask, "output": result,
                             "settings": asdict(FillSettings(operation="remove", steps=8))})
    assert attempts == [((128, 480), False), ((80, 256), True)]
    assert response["metadata"]["oom_retried"] and response["metadata"]["mask_during_sampling"]
    json.dumps(response)
    with Image.open(result) as image:
        assert image.size == (480, 128) and image.getpixel((0, 0)) == (255, 0, 0)
