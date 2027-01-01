import hashlib
import json
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kyven import atomic_io
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import network_cache, provider, runtime, sequence_cache
from kyven.ltx_alpha.request import AlphaRequest, temporal_workload
from kyven.ltx_alpha.service import AlphaService, _geometry
from kyven.ltx_alpha.worker import fill_guide, guide_pixels, retained_indices, source_matte
from kyven.segment.providers.registry import ProviderRegistry


@pytest.fixture
def payload(tmp_path):
    for frame in (1001, 1002, 1003):
        Image.new("RGB", (77, 41), (frame % 256, 80, 120)).save(tmp_path / f"rgb.{frame:04d}.png")
    return {"source_pattern": str(tmp_path / "rgb.%04d.png"), "output_dir": str(tmp_path / "out"),
            "first_frame": 1001, "last_frame": 1003}


@pytest.mark.parametrize("changes", [
    {"last_frame": 0}, {"first_frame": 1001.1}, {"seed": -2}, {"window": 56},
    {"window": 1}, {"window": 100}, {"window": 1001},
    {"fps": float("nan")}, {"fps": True}, {"long_edge": 2048}, {"output_dir": "relative"},
    {"source_pattern": "frame.%04d.png"}, {"python": "untrusted"},
    {"crop_mode": "untracked"}, {"mask_pattern": "relative.%04d.png"}, {"context_padding": -1},
    {"context_padding": 1.5}, {"overlap_percent": 0}, {"overlap_percent": 33},
    {"overlap_percent": 25.0}, {"overlap_percent": True},
    {"frame_hold": 0}, {"frame_hold": 5}, {"frame_hold": True}, {"frame_hold": 2.0},
])
def test_invalid_requests(payload, changes):
    with pytest.raises(KyvenError) as error:
        AlphaRequest.from_payload({**payload, **changes})
    assert error.value.code == ErrorCode.INVALID_REQUEST


def test_reference_and_low_memory_canvas(payload):
    request = AlphaRequest.from_payload(payload)
    assert request.window == 57 and request.seed == 42 and request.overlap_percent == 50
    assert request.canvas((1920, 1080)) == (1920, 1088)
    assert request.canvas((1080, 1920)) == (1088, 1920)
    draft = AlphaRequest.from_payload({**payload, "long_edge": 384, "window": 9})
    assert draft.canvas((1920, 1080)) == (384, 224)
    assert next(iter(draft.sources())).name == "rgb.1001.png"


@pytest.mark.parametrize("hold", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("count", [1, 3])
def test_frame_hold_rgb_and_decode_positions(payload, hold, count):
    first = payload["first_frame"]
    kept = retained_indices(first, first + count - 1, hold)
    assert list(kept) == [i * hold for i in range(count)]
    source_indices = [0] + [i for i in range(1, count) for _ in range(hold)]
    padded = max(9, 1 + 8 * ((len(source_indices) + 6) // 8))
    expected = source_indices + [count - 1] * (padded - len(source_indices))
    pixels = np.full((padded, 41, 77, 3), np.nan, dtype=np.float32)
    hashes = [hashlib.sha256(Path(payload["source_pattern"] % (first + i)).read_bytes()).hexdigest()
              for i in range(count)]
    fill_guide(pixels, payload["source_pattern"], first, kept, (0, 0, 77, 41), (77, 41), (77, 41), hashes)
    for frame, index in zip(pixels, expected, strict=True):
        rgb = np.array([(first + index) % 256, 80, 120], dtype=np.float32) / 255
        assert (frame == rgb).all()


def test_changed_local_frame_cannot_enter_checkpoint_for_previous_source(payload):
    source = Path(payload["source_pattern"] % 1001)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    Image.new("RGB", (77, 41), "green").save(source)
    pixels = np.full((9, 41, 77, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="1001"):
        fill_guide(pixels, payload["source_pattern"], 1001, range(1), (0, 0, 77, 41),
                   (77, 41), (77, 41), [original])
    assert np.isnan(pixels).all()


def test_manual_region_clips_pads_and_ignores_mask_files(payload):
    request = AlphaRequest.from_payload({**payload, "crop_mode": "manual", "roi": [-10, 4, 25, 30],
                                         "context_padding": 2, "mask_pattern": payload["source_pattern"].replace("rgb.", "missing.")})
    assert _geometry(request, CancellationToken())["processing_roi"] == [0, 2, 27, 32]
    assert list(request.inputs()) == list(request.sources())
    with pytest.raises(KyvenError, match="intersect"):
        _geometry(AlphaRequest.from_payload({**payload, "crop_mode": "manual", "roi": [80, 2, 90, 8]}), CancellationToken())


@pytest.mark.parametrize(("window", "frames", "reference", "reduced"), [
    (57, 57, 1, 1), (57, 58, 2, 2), (57, 89, 2, 2), (57, 90, 3, 2),
    (57, 105, 3, 2), (33, 65, 3, 2), (17, 41, 3, 3), (9, 25, 3, 3),
    (105, 105, 1, 1), (105, 106, 2, 2), (193, 401, 3, 3), (993, 993, 1, 1),
])
def test_temporal_windows_on_the_compressed_grid(payload, window, frames, reference, reduced):
    request = AlphaRequest.from_payload({**payload, "window": window, "last_frame": 1000 + frames})
    assert request.temporal_plan(50) == (0.5, reference)
    fraction, count = request.temporal_plan(25)
    assert count == reduced
    assert int(((window - 1) // 8 + 1) * fraction) >= 1


@pytest.mark.parametrize(("frames", "hold", "window", "overlap", "expected"), [
    (700, 3, 145, 50, (2098, 2105, 26, 3770)),
    (49, 4, 57, 50, (193, 193, 6, 342)),
    (49, 4, 57, 25, (193, 193, 4, 228)),
    (49, 1, 57, 50, (49, 49, 1, 49)),
    (1, 8, 57, 25, (1, 9, 1, 9)),
    (48, 1, 49, 25, (48, 49, 1, 49)),
])
def test_frame_workload(frames, hold, window, overlap, expected):
    plan = temporal_workload(frames, hold, window, overlap)
    assert (plan.held_frames, plan.padded_frames, plan.windows, plan.frames_per_step) == expected


@pytest.mark.parametrize(("size", "canvas"), [
    ((1280, 720), (1280, 736)), ((853, 479), (864, 480)), ((384, 203), (384, 224)),
    ((512, 512), (512, 512)), ((27, 11), (64, 64)),
])
def test_sub_hd_pixels_remain_native(payload, size, canvas):
    assert AlphaRequest.from_payload(payload).working_sizes(size) == (size, canvas)


def test_grid_padding_and_reconstruction_keep_pixel_coordinates():
    image = np.random.default_rng(42).integers(0, 256, (93, 147, 3), dtype=np.uint8)
    roi, content, canvas = (16, 8, 113, 81), (97, 73), (128, 96)
    pixels = guide_pixels(Image.fromarray(image), roi, content, canvas)
    assert np.array_equal(pixels[:73, :97], image[8:81, 16:113])
    assert (pixels[73:, 97:] == image[80, 112]).all()
    decoded = pixels[:, :, 0].astype(np.float32) / 255
    expected = np.zeros((93, 147), dtype=np.float16)
    expected[8:81, 16:113] = image[8:81, 16:113, 0].astype(np.float32) / 255
    assert np.array_equal(source_matte(decoded, roi, content, (147, 93)), expected)


def test_reduced_grid_restores_continuous_coverage_without_padding_bleed():
    decoded = np.ones((64, 64), dtype=np.float32)
    decoded[:7, :9] = 0
    decoded[:7, 5:9] = 1
    matte = source_matte(decoded, (3, 5, 39, 33), (9, 7), (42, 42))
    line = matte[16, 3:39]
    assert np.unique(line[(line > 0) & (line < 1)]).size >= 3
    assert not matte[:5].any() and not matte[:, :3].any()
    assert matte[5:33, 3:10].max() == 0 and matte[5:33, 32:39].min() == 1


def test_missing_local_link_fails_before_launch(payload, tmp_path, monkeypatch):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "empty-runtime"))
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, lambda: pytest.fail("Started an unconfigured provider"))
    with pytest.raises(KyvenError) as error:
        AlphaService(registry, tmp_path / "models").run(AlphaRequest.from_payload(payload), CancellationToken())
    assert error.value.code == ErrorCode.DEPENDENCY_MISSING
    assert not Path(payload["output_dir"]).exists()


@pytest.fixture
def linked(tmp_path, monkeypatch):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    core = tmp_path / "local"
    source = core / "models"
    for role, name in runtime.FILES.items():
        file = source / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(role.encode())
    monkeypatch.setattr(runtime, "library_fingerprint", lambda *_: "test-compute-library")
    monkeypatch.setattr(runtime, "text_library_fingerprint", lambda *_: "test-text-library")
    setup = tmp_path / "prepare.py"
    setup.write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "assert sys.flags.isolated and not sys.dont_write_bytecode\n"
        "assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'\n"
        "core, encoder, prompt = map(Path, sys.argv[1:])\n"
        "sys.path.insert(0, str(core))\nimport example_compute\n"
        "assert Path(example_compute.__cached__).is_file()\n"
        "assert Path(example_compute.__cached__).is_relative_to(sys.pycache_prefix)\n"
        "if not prompt.exists(): prompt.write_bytes(encoder.read_bytes())\n", encoding="utf-8")
    (core / "example_compute.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "PREPARE_WORKER", setup)
    models_dir = tmp_path / "kyven-models"
    runtime.link(models_dir, source, core=core, python=Path(sys.executable))
    return models_dir, source


def test_local_link_validates_assets_without_copying(linked):
    models, source = linked
    config = runtime.configuration(models)
    assert Path(config["source"]) == source
    assert [p.name for p in runtime.directory(models).rglob("*.safetensors")] == [
        f"empty-{config['conditioning_key']}.safetensors"]
    assert not (source.parent / "__pycache__").exists()
    assert len(config["assets"]["adapter"]["sha256"]) == 64
    (source / runtime.FILES["adapter"]).write_bytes(b"replacement adapter")
    with pytest.raises(KyvenError, match="Install or repair LTX"):
        runtime.configuration(models)


def test_install_repairs_missing_bytecode_and_reuses_prompt(linked, tmp_path, monkeypatch):
    models, _ = linked
    config = runtime.configuration(models)
    folder = runtime.directory(models)
    prefix = runtime.bytecode_directory(folder, config)
    prompt = folder / f"empty-{config['conditioning_key']}.safetensors"
    stamp = prompt.stat().st_mtime_ns
    bytecode, = prefix.rglob("example_compute.*.pyc")
    bytecode.unlink()
    assert runtime.prepare_if_installed(models) and bytecode.is_file()
    assert prompt.stat().st_mtime_ns == stamp and runtime.configuration(models) == config
    prompt.write_bytes(b"damaged embedding")
    assert runtime.prepare_if_installed(models)
    assert prompt.read_bytes() == b"encoder" and runtime.configuration(models) == config
    # A missing interpreter or failed prep must leave the published installation usable.
    before = (folder / "local.json").read_bytes()
    monkeypatch.setattr(runtime, "PREPARE_WORKER", tmp_path / "missing.py")
    with pytest.raises(KyvenError, match="prepare the local Alpha Gen caches"):
        runtime.prepare_if_installed(models)
    assert (folder / "local.json").read_bytes() == before


def test_base_install_skips_an_unlinked_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    assert not runtime.prepare_if_installed(tmp_path / "models")
    assert not (tmp_path / "ltx-alpha").exists()


@pytest.mark.parametrize(("python_path", "site_path"), [
    ("portable/python.exe", "portable/Lib/site-packages"),
    ("venv/Scripts/python.exe", "venv/Lib/site-packages"),
    ("venv/bin/python", "venv/lib/python3.12/site-packages"),
])
def test_prompt_tracks_linked_tokenizers_version(tmp_path, monkeypatch, python_path, site_path):
    metadata = tmp_path / site_path / "tokenizers-1.0.dist-info/METADATA"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"version 1")
    digest = runtime.cached_file_sha256
    monkeypatch.setattr(runtime, "cached_file_sha256", lambda p: digest(p) if p == metadata else "fixed")
    first = runtime.text_library_fingerprint(tmp_path / "compute", tmp_path / python_path)
    metadata.write_bytes(b"version 2 changed")
    assert runtime.text_library_fingerprint(tmp_path / "compute", tmp_path / python_path) != first


def test_render_reads_installed_bytecode_without_writing(linked, tmp_path, monkeypatch):
    models, source = linked
    config = runtime.configuration(models)
    prefix = runtime.bytecode_directory(runtime.directory(models), config)
    pyc, = prefix.rglob("example_compute.*.pyc")
    stamp = pyc.stat().st_mtime_ns
    (source.parent / "render_only.py").write_text("value = 2\n", encoding="utf-8")
    script = tmp_path / "read_cache.py"
    script.write_text(
        "import sys, json\nfrom pathlib import Path\n"
        "job = json.loads(Path(sys.argv[1]).read_text())\n"
        "assert sys.dont_write_bytecode and sys.pycache_prefix == job['bytecode']\n"
        "sys.path.insert(0, job['core'])\nimport example_compute, render_only\n"
        "assert Path(example_compute.__cached__).is_file() and not Path(render_only.__cached__).exists()\n",
        encoding="utf-8")
    monkeypatch.setattr(provider, "WORKER", script)
    job = {"scratch": str(tmp_path), "core": config["core"], "bytecode": str(prefix),
           "conditioning_cache": str(runtime.directory(models) / f"empty-{config['conditioning_key']}.safetensors")}
    provider.AlphaProvider("auto").generate(sys.executable, job, CancellationToken())
    assert pyc.stat().st_mtime_ns == stamp


def test_prompt_key_tracks_text_implementation_and_encoder_only(linked, monkeypatch):
    models, source = linked
    first = runtime.configuration(models)
    monkeypatch.setattr(runtime, "library_fingerprint", lambda *_: "different-sampler")
    second = runtime.link(models, source, Path(first["core"]), Path(first["python"]))
    assert second["conditioning_key"] == first["conditioning_key"]
    monkeypatch.setattr(runtime, "text_library_fingerprint", lambda *_: "changed-tokenizer")
    with pytest.raises(KyvenError, match="Install or repair LTX"):
        runtime.configuration(models)
    assert runtime.prepare_if_installed(models)
    third = runtime.configuration(models)
    assert third["conditioning_key"] != second["conditioning_key"]
    (source / runtime.FILES["encoder"]).write_bytes(b"changed encoder")
    fourth = runtime.link(models, source, Path(first["core"]), Path(first["python"]))
    assert fourth["conditioning_key"] != third["conditioning_key"]


def test_capabilities_and_cpu():
    cpu = provider.AlphaProvider("cpu")
    assert not cpu.capabilities.supports_cpu and cpu.capabilities.license_url.startswith("https://")
    with pytest.raises(KyvenError, match="requires CUDA"):
        cpu.generate(sys.executable, {}, CancellationToken())


class FixtureProvider:
    def __init__(self):
        self.fail = False
        self.calls = 0

    def generate(self, python, job, token):
        self.calls += 1
        for frame in range(job["first_frame"], job["last_frame"] + 1):
            (Path(job["stage"]) / f"alpha.{frame:04d}.exr").write_bytes(f"fixture {frame}".encode())
            if self.fail:
                token.cancel()
                token.raise_if_cancelled()
        return {}


def test_legacy_link_and_matte_upgrade_reuse_only_identical_conditioning(linked, payload):
    models, _ = linked
    folder = runtime.directory(models)
    config = runtime.configuration(models)
    manifest_path = folder / "local.json"
    manifest_path.write_text(json.dumps({k: v for k, v in config.items() if not k.startswith("conditioning_")}))
    old_jobs = []

    class Capture(FixtureProvider):
        def generate(self, python, job, token):
            old_jobs.append(job)
            return super().generate(python, job, token)

    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, lambda: Capture())
    service = AlphaService(registry, models)

    def run():
        return service.run(AlphaRequest.from_payload(payload), CancellationToken())

    original = run()
    assert old_jobs[0]["bytecode"] is None and run()["cached"]
    old_prompt = Path(old_jobs[0]["conditioning_cache"])
    new_prompt = folder / f"empty-{config['conditioning_key']}.safetensors"
    assert old_prompt != new_prompt
    old_prompt.write_bytes(new_prompt.read_bytes())
    # This is the on-disk manifest written by previous versions.
    current = Path(payload["output_dir"]) / original["cache_key"] / "current.json"
    old_result = json.loads(current.read_text())
    old_result.pop("conditioning_sha256")
    current.write_text(json.dumps(old_result))
    assert runtime.prepare_if_installed(models)
    assert run() == {**original, "cached": True} and len(old_jobs) == 1
    old_prompt.write_bytes(b"other conditioning")
    result = run()
    assert not result["cached"] and result["output_pattern"] != original["output_pattern"]
    assert Path(old_jobs[1]["conditioning_cache"]) == new_prompt
    assert Path(old_jobs[1]["bytecode"]) == runtime.bytecode_directory(folder, config)
    assert run()["cached"] and len(old_jobs) == 2


def test_frame_hold_cache_and_window_count(payload, linked):
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, FixtureProvider)
    service = AlphaService(registry, linked[0])

    def run(**settings):
        request = AlphaRequest.from_payload({**payload, "window": 9, **settings})
        return service.run(request, CancellationToken())

    normal = run()
    assert run(frame_hold=1) == {**normal, "cached": True}
    keys = {normal["cache_key"]}
    for hold, windows in ((2, 1), (3, 1), (4, 1), (8, 2)):
        result = run(frame_hold=hold)
        assert result["temporal_windows"] == windows and result["output_count"] == 3
        assert result["cache_key"] not in keys and run(frame_hold=hold)["cached"]
        keys.add(result["cache_key"])
    still = run(last_frame=1001)
    assert run(last_frame=1001, frame_hold=8) == {**still, "cached": True}


def test_overlap_cache_follows_the_window_origins(payload, linked):
    frame_bytes = Path(payload["source_pattern"] % 1001).read_bytes()
    for frame in range(1004, 1066):
        Path(payload["source_pattern"] % frame).write_bytes(frame_bytes)
    fractions = []

    class CaptureOverlap(FixtureProvider):
        def generate(self, python, job, token):
            fractions.append(job["temporal_overlap"])
            return super().generate(python, job, token)

    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, CaptureOverlap)
    service = AlphaService(registry, linked[0])

    def run(last, **settings):
        request = AlphaRequest.from_payload({**payload, "last_frame": last, "window": 33, **settings})
        return service.run(request, CancellationToken())

    for last, count in ((1003, 1), (1041, 2)):
        default = run(last)
        selected = run(last, overlap_percent=25)
        assert default["temporal_windows"] == count and selected == {**default, "cached": True}
    default = run(1065)
    reduced = run(1065, overlap_percent=25)
    assert default["temporal_windows"] == 3 and reduced["temporal_windows"] == 2
    assert default["output_pattern"] != reduced["output_pattern"]
    assert run(1065, overlap_percent=50) == {**default, "cached": True}
    assert run(1065, overlap_percent=25) == {**reduced, "cached": True}
    assert fractions == [0.5, 0.5, 0.5, 0.25]


def test_moving_crop_cache_and_full_frame_fallback(payload, linked, tmp_path):
    masks = str(tmp_path / "guide.%04d.png")
    for frame, box in ((1001, (5, 9, 13, 17)), (1002, None), (1003, (49, 18, 60, 29))):
        guide = Image.new("RGBA", (77, 41), (255, 255, 255, 0))
        if box:
            guide.paste((0, 0, 0, 1), box)
        guide.save(masks % frame)
    registry = ProviderRegistry()
    fake = FixtureProvider()
    registry.register(runtime.PROVIDER_ID, lambda: fake)
    service = AlphaService(registry, linked[0])
    settings = {**payload, "crop_mode": "auto", "context_padding": 3, "mask_pattern": masks}

    def run(**changes):
        return service.run(AlphaRequest.from_payload({**settings, **changes}), CancellationToken())

    crop = run()
    assert crop["processing_roi"] == [2, 6, 63, 32] and not crop["empty_guide"]
    assert crop["content_size"] == [61, 26] and crop["canvas"] == [64, 64]
    assert crop["source_size"] == [77, 41] and crop["output_count"] == 3
    assert run() == {**crop, "cached": True} and fake.calls == 1
    assert run(context_padding=0)["processing_roi"] == [5, 9, 60, 29]
    Image.new("L", (77, 41)).save(masks % 1003)
    edit = run()
    assert edit["cache_key"] != crop["cache_key"] and edit["processing_roi"] == [2, 6, 16, 20]
    Image.new("L", (77, 41)).save(masks % 1001)
    empty = run()
    assert empty["empty_guide"] and empty["processing_roi"] == [0, 0, 77, 41]
    Image.new("L", (3, 4)).save(masks % 1002)
    with pytest.raises(KyvenError, match="guide.1002"):
        run()
    assert run(crop_mode="full")["processing_roi"] == [0, 0, 77, 41]
    manual = {"crop_mode": "manual", "roi": [4, 6, 25, 30]}
    fixed = run(**manual)
    assert fixed["processing_roi"] == [1, 3, 28, 33] and run(**manual)["cached"]
    assert run(**manual, context_padding=0)["cache_key"] != fixed["cache_key"]
    assert run(crop_mode="manual", roi=[6, 6, 27, 30])["cache_key"] != fixed["cache_key"]


def test_embedded_alpha_defines_the_crop_and_clips_context_at_source_border(payload):
    for frame in (1001, 1002, 1003):
        plate = Image.new("RGBA", (77, 41), (200, 200, 200, 0))
        plate.paste((0, 0, 0, 255), (0, 35, 18, 41))
        plate.save(payload["source_pattern"] % frame)
    request = AlphaRequest.from_payload({**payload, "crop_mode": "auto", "context_padding": 5})
    layout = _geometry(request, CancellationToken())
    assert layout["processing_roi"] == [0, 30, 23, 41] and not layout["empty_guide"]


def test_guide_edit_during_inference_cannot_publish_the_old_crop(payload, linked, tmp_path):
    masks = str(tmp_path / "guide.%04d.png")
    for frame in (1001, 1002, 1003):
        Image.new("L", (77, 41), 255).save(masks % frame)

    class EditingProvider(FixtureProvider):
        def generate(self, python, job, token):
            Image.new("L", (77, 41), 0).save(masks % 1002)
            return super().generate(python, job, token)

    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, EditingProvider)
    request = AlphaRequest.from_payload({**payload, "crop_mode": "auto", "mask_pattern": masks})
    with pytest.raises(KyvenError, match="Input frames changed"):
        AlphaService(registry, linked[0]).run(request, CancellationToken())
    assert not list(request.output_dir.rglob("current.json"))


def test_cache_is_for_the_entire_shot_and_retries_are_atomic(payload, linked):
    fake = FixtureProvider()
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, lambda: fake)
    svc = AlphaService(registry, linked[0])

    def run(**settings):
        return svc.run(AlphaRequest.from_payload({**payload, **settings}), CancellationToken())

    result = run()
    assert not result["cached"] and result["output_count"] == 3
    assert run()["cached"] and fake.calls == 1
    assert result["source_size"] == [77, 41]
    middle = Path(result["output_pattern"] % 1002)
    middle.write_bytes(b"corrupt")
    fake.fail = True
    with pytest.raises(KyvenError) as error:
        run()
    assert error.value.code == ErrorCode.CANCELLED
    root = Path(payload["output_dir"]) / result["cache_key"]
    assert json.loads((root / "current.json").read_text())["version"] == middle.parent.name
    assert not list(root.glob(".job-*"))
    fake.fail = False
    repaired = run()
    assert repaired["cache_key"] == result["cache_key"]
    assert repaired["output_pattern"] != result["output_pattern"] and not repaired["cached"]
    assert run(window=25)["cache_key"] != result["cache_key"]
    Image.new("RGB", (77, 41), "blue").save(Path(payload["source_pattern"] % 1002))
    assert run()["cache_key"] != result["cache_key"]
    Image.new("RGB", (80, 41)).save(Path(payload["source_pattern"] % 1003))
    with pytest.raises(KyvenError, match="1003"):
        run()


def test_artist_frames_and_ranges_share_one_visible_sequence(payload, linked, monkeypatch):
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, FixtureProvider)
    service = AlphaService(registry, linked[0])
    root = Path(payload["output_dir"]) / "shot" / "v001"
    pattern = root / "alpha.%04d.exr"
    monkeypatch.setattr(tempfile, "tempdir", str(root / "forbidden-system-temp"))

    def render(first, last):
        request = AlphaRequest.from_payload({**payload, "output_dir": str(root), "artist_sequence": True,
                                             "first_frame": first, "last_frame": last})
        result = service.run(request, CancellationToken())
        assert Path(result["output_pattern"]) == pattern
        return result["cached"]

    assert not render(1003, 1003) and not render(1001, 1001)
    assert render(1003, 1003)
    assert not render(1001, 1002)
    assert {p.name for p in root.iterdir()} == {"_kyven_work", "alpha.1001.exr", "alpha.1002.exr", "alpha.1003.exr"}
    assert render(1001, 1002)
    (root / "alpha.1002.exr").write_bytes(b"corrupt")
    assert not render(1001, 1002)
    assert (root / "alpha.1003.exr").read_bytes() == b"fixture 1003"


def test_network_cache_publishes_verified_frames_and_reuses_them(payload, linked, monkeypatch):
    share = Path(payload["output_dir"])
    stages = []

    class Capture(FixtureProvider):
        def generate(self, python, job, token):
            stages.append(Path(job["stage"]))
            assert not Path(job["scratch"]).is_relative_to(share)
            return super().generate(python, job, token)

    monkeypatch.setattr(sequence_cache, "is_windows_share", lambda _: True)
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, Capture)
    service = AlphaService(registry, linked[0])
    request = AlphaRequest.from_payload(payload)

    # Simulate both a partial transfer and a lost acknowledgement of a successful rename.
    copyfile = atomic_io.shutil.copyfile
    replace = atomic_io.os.replace
    copied = []

    def disconnect():
        error = OSError("SMB disconnected")
        error.winerror = 59
        raise error

    def copy(source, target):
        assert target.parent.parent.parent == share and target.suffix == ".tmp"
        copied.append(source.name)
        if len(copied) == 1:
            target.write_bytes(b"partial")
            disconnect()
        return copyfile(source, target)

    def commit(source, target):
        replace(source, target)
        if target.name == "current.json":
            disconnect()

    monkeypatch.setattr(atomic_io, "_wait", lambda _: None)
    monkeypatch.setattr(atomic_io.shutil, "copyfile", copy)
    monkeypatch.setattr(atomic_io.os, "replace", commit)
    result = service.run(request, CancellationToken())
    assert copied == ["alpha.1001.exr", "alpha.1001.exr", "alpha.1002.exr", "alpha.1003.exr"]
    assert Path(result["output_pattern"] % 1002).is_relative_to(share)
    assert service.run(request, CancellationToken()) == {**result, "cached": True}
    assert len(stages) == 1 and not stages[0].exists()


@pytest.mark.parametrize("failure", ["corrupt", "disconnect", "cancel"])
def test_failed_network_copy_preserves_previous_manifest(tmp_path, monkeypatch, failure):
    current = tmp_path / "current.json"
    current.write_text("previous")
    stage = tmp_path / "stage"
    stage.mkdir()
    token = CancellationToken()
    copies = []

    def copy(source, target):
        copies.append(target.name)
        target.write_bytes(b"incomplete")
        if failure == "disconnect":
            error = OSError("SMB disconnected")
            error.winerror = 59
            raise error
        if failure == "cancel":
            token.cancel()

    monkeypatch.setattr(atomic_io, "_wait", lambda _: None)
    monkeypatch.setattr(atomic_io.shutil, "copyfile", copy)
    digest = hashlib.sha256(b"incomplete").hexdigest()
    with pytest.raises(KyvenError) as error:
        network_cache.publish_frames(stage, tmp_path / "new", ["alpha.%04d.exr"], 1,
                                     ["bad" if failure == "corrupt" else digest], "new", token)
    assert error.value.code == (ErrorCode.CANCELLED if failure == "cancel" else ErrorCode.OUTPUT_FAILED)
    assert len(copies) == (1 if failure == "cancel" else atomic_io._ATTEMPTS)
    assert current.read_text() == "previous"
    assert not (tmp_path / "new").exists() and not list(tmp_path.glob(".current-*.tmp"))


def test_cancel_terminates_the_actual_child(tmp_path, monkeypatch):
    script = tmp_path / "slow_worker.py"
    script.write_text("import time\nprint('KYVEN {\"progress\":0.4,\"message\":\"sampling\"}',flush=True)\n"
                      "time.sleep(60)\n")
    monkeypatch.setattr(provider, "WORKER", script)
    token = CancellationToken()
    started = threading.Event()

    def cancel_after_progress(fraction, message):
        started.set()
        token.cancel()

    monkeypatch.setattr(token, "report_progress", cancel_after_progress)
    with pytest.raises(KyvenError) as error:
        job = {"scratch": str(tmp_path), "conditioning_cache": str(tmp_path / "empty.safetensors")}
        provider.AlphaProvider("auto").generate(sys.executable, job, token)
    assert started.is_set() and error.value.code == ErrorCode.CANCELLED


def test_worker_uses_the_selected_temporal_overlap(tmp_path, monkeypatch):
    script = tmp_path / "read_overlap.py"
    script.write_text("import os\nfrom pathlib import Path\n"
                      "Path('overlap.txt').write_text(os.environ['LTXV_TILED_FUSION_T_OVERLAP'])\n")
    monkeypatch.setattr(provider, "WORKER", script)
    monkeypatch.setenv("LTXV_TILED_FUSION_T_OVERLAP", "0.75")
    job = {"scratch": str(tmp_path), "conditioning_cache": str(tmp_path / "empty.safetensors")}
    worker = provider.AlphaProvider("auto")
    worker.generate(sys.executable, job, CancellationToken())
    assert (tmp_path / "overlap.txt").read_text() == "0.5"
    worker.generate(sys.executable, {**job, "temporal_overlap": 0.25}, CancellationToken())
    assert (tmp_path / "overlap.txt").read_text() == "0.25"
