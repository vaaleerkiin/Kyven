"""Safety checks for writing frames and validating provider responses."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from kyven import cache_layout
from kyven.cache_layout import manifest_path, revision_path
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.inpaint.models import InpaintPrediction, InpaintRequest
from kyven.inpaint.providers.lama import LamaOnnxProvider
from kyven.inpaint.service import InpaintService
from kyven.preview import (
    confidence_trimap_preview,
    postprocess_mask_preview,
    prepare_inpaint_mask_preview,
    prepare_refine_tiles_preview,
    prepare_trimap_preview,
)
from kyven.segment.models import PointPrompt, SegmentPrediction, SegmentRequest
from kyven.segment.output import write_logits_npz_atomic
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.server.jobs import JobManager


def _registry(predict, model_id="test"):
    registry = ProviderRegistry()
    capabilities = SimpleNamespace(provider_id=model_id, provider_version="1", model_checksum="test")
    provider = SimpleNamespace(capabilities=capabilities, predict=predict, unload=lambda: None)
    registry.register(model_id, lambda: provider)
    return registry


def _plate(folder):
    source, mask = folder / "source.bmp", folder / "mask.png"
    Image.new("RGB", (32, 32), (30, 30, 30)).save(source)
    Image.new("L", (32, 32), 255).save(mask)
    return source, mask


@pytest.mark.parametrize(("preview", "field"), [
    (prepare_trimap_preview, "mask"),
    (prepare_refine_tiles_preview, "mask"),
    (postprocess_mask_preview, "source"),
    (prepare_inpaint_mask_preview, "mask"),
    (confidence_trimap_preview, "logits"),
])
def test_previews_reject_output_equal_to_input(tmp_path, preview, field):
    if field == "logits":
        path = tmp_path / "values.npz"
        write_logits_npz_atomic(path, np.ones((32, 32), dtype=np.float32))
    else:
        path = tmp_path / "input.png"
        Image.new("RGBA", (32, 32), (7, 37, 17, 100)).save(path)
    original = path.read_bytes()
    with pytest.raises(KyvenError) as error:
        preview({field: str(path), "output": str(path)})
    assert error.value.code == ErrorCode.INVALID_REQUEST
    assert original == path.read_bytes(), "preview replaced the original input"


def _inpaint_case(folder):
    source, mask = _plate(folder)

    def predict(_req, _token):
        return InpaintPrediction(np.full((32, 32, 3), 135, dtype=np.uint8))

    request = InpaintRequest(
        source, mask, folder / "out.png", mask_output=folder / "blend.png",
        patch_output=folder / "patch.png", crop_mode="full", provider_id="test",
    )
    return InpaintService(_registry(predict)), request


def test_cancel_before_publication_preserves_whole_previous_result(tmp_path):
    class CancelAtWrite(CancellationToken):
        def report_progress(self, progress, message):
            super().report_progress(progress, message)
            if progress >= 0.95:
                self.cancel()

    service, request = _inpaint_case(tmp_path)
    service.run(request)
    outputs = [request.output, request.mask_output, request.patch_output, manifest_path(request.output)]
    previous = {p: p.read_bytes() for p in outputs}
    new_mask = Image.new("L", (32, 32), 0)
    new_mask.paste(255, (2, 2, 15, 15))
    new_mask.save(request.mask)
    with pytest.raises(KyvenError) as error:
        service.run(request, CancelAtWrite())
    assert error.value.code == ErrorCode.CANCELLED
    changed = [p.name for p, contents in previous.items() if p.read_bytes() != contents]
    assert not changed, f"cancel left partially updated outputs: {changed}"


@pytest.mark.parametrize("failure", ["cancel", "io"])
def test_failed_inpaint_publication_rolls_back_replacements(tmp_path, monkeypatch, failure):
    service, request = _inpaint_case(tmp_path)
    service.run(request)
    index = manifest_path(request.output)
    before = {p: p.read_bytes() for p in (request.output, request.mask_output, request.patch_output, index)}
    mask = Image.new("L", (32, 32), 0)
    mask.paste(255, (2, 2, 15, 15))
    mask.save(request.mask)
    next_revision = revision_path(request.output, request.cache_key("1", "test"))
    token = CancellationToken()
    replace = cache_layout.replace_with_retry
    writes = []

    def interrupt(source, target, **kwargs):
        if target == index and failure == "io":
            raise PermissionError("locked manifest")
        replace(source, target, **kwargs)
        if target == request.output:
            writes.append(target.read_bytes())
            if failure == "cancel":
                token.cancel()

    monkeypatch.setattr(cache_layout, "replace_with_retry", interrupt)
    with pytest.raises(KyvenError) as error:
        service.run(request, token)
    assert error.value.code == (ErrorCode.CANCELLED if failure == "cancel" else ErrorCode.OUTPUT_FAILED)
    assert writes and writes[0] != before[request.output]
    assert not next_revision.exists()
    assert {p: p.read_bytes() for p in before} == before


def test_empty_mask_updates_manifest_without_losing_previous_revision(tmp_path):
    service, request = _inpaint_case(tmp_path)
    service.run(request)
    Image.new("L", (32, 32), 0).save(request.mask)
    result = service.run(request)
    assert result.metadata["empty_mask"]
    index = manifest_path(request.output)
    manifest = json.loads(index.read_text(encoding="utf-8"))
    assert manifest["cache_key"] == result.cache_key
    assert manifest["metadata"].get("empty_mask")
    Image.new("L", (32, 32), 255).save(request.mask)
    assert service.run(request).metadata["cache_hit"]


def test_same_size_and_mtime_do_not_reuse_an_old_matte(tmp_path):
    def predict(req, _token):
        with Image.open(req.source) as image:
            return SegmentPrediction(np.asarray(image)[:, :, 0] > 128, 0.9)

    source, _ = _plate(tmp_path)
    service = SegmentService(_registry(predict))
    request = SegmentRequest(source, tmp_path / "out.png", (PointPrompt(2, 2),), provider_id="test")
    first = service.run(request)
    stat = source.stat()
    Image.new("RGB", (32, 32), "white").save(source)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.stat().st_size == stat.st_size
    second = service.run(request)
    with Image.open(request.output) as matte:
        assert matte.getpixel((0, 0)) == 255, "stale black matte returned for a white plate"
    assert first.cache_key != second.cache_key
    assert service.run(request).metadata["cache_hit"]


@pytest.mark.parametrize("alpha", [64, 255])
def test_inpaint_preview_and_job_use_identical_defaults(tmp_path, alpha):
    source, mask = _plate(tmp_path)
    selection = Image.new("L", (32, 32))
    selection.putpixel((16, 16), alpha)
    selection.save(mask)
    payload = {"source": str(source), "mask": str(mask), "output": str(tmp_path / "result.png")}
    preview = prepare_inpaint_mask_preview({**payload, "output": str(tmp_path / "preview.png")})
    observed = []

    def predict(request, _token):
        with Image.open(request.mask) as actual:
            observed.append(np.array(actual))
            return InpaintPrediction(np.zeros((actual.height, actual.width, 3), dtype=np.uint8))

    job = JobManager.inpaint_request_from_payload(payload)
    InpaintService(_registry(predict, job.provider_id)).run(job)
    assert len(observed) == 1
    with Image.open(preview["output"]) as preview_file:
        np.testing.assert_array_equal(np.asarray(preview_file), observed[0])


@pytest.mark.parametrize("error_kind", ["wrong_size", "nonfinite_with_hole_filling", "nonfinite_score"])
def test_segment_rejects_invalid_prediction_before_postprocessing(tmp_path, error_kind):
    source, _ = _plate(tmp_path)
    pixels = (np.ones((2, 3), dtype=bool) if error_kind == "wrong_size"
              else np.full((32, 32), np.nan, dtype=np.float32))
    score = 0.9
    if error_kind == "nonfinite_score":
        pixels, score = np.ones((32, 32), bool), np.nan
    service = SegmentService(_registry(lambda *_: SegmentPrediction(pixels, score)))
    request = SegmentRequest(
        source, tmp_path / "out.png", (PointPrompt(3, 3),), provider_id="test",
        fill_holes=error_kind == "nonfinite_with_hole_filling",
    )
    with pytest.raises(KyvenError) as error:
        service.run(request)
    assert error.value.code == ErrorCode.INFERENCE_FAILED
    assert not request.output.exists()


def test_lama_rejects_nonfinite_tensor_before_conversion_to_uint8(tmp_path):
    source, mask = _plate(tmp_path)
    provider = LamaOnnxProvider(str(tmp_path / "unused.onnx"), "synthetic", "cpu")
    provider._session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="image", shape=[1, 3, 32, 32]),
                            SimpleNamespace(name="mask", shape=[1, 1, 32, 32])],
        run=lambda *_: [np.full((1, 3, 32, 32), np.nan, dtype=np.float32)],
        get_providers=lambda: ["CPUExecutionProvider"],
    )
    with np.errstate(invalid="ignore"), pytest.raises(KyvenError) as error:
        provider.predict(InpaintRequest(source, mask, tmp_path / "out.png"), CancellationToken())
    assert error.value.code == ErrorCode.INFERENCE_FAILED
