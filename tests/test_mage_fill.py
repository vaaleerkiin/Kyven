from dataclasses import replace
from pathlib import Path

import numpy as np

from kyven.generative_fill.assets import manifest, manifest_checksum
from kyven.generative_fill.boundary import repair_boundary
from kyven.generative_fill.models import MAGE_PROVIDER_ID, FillSettings
from kyven.models.catalog import ModelCatalog
from kyven.server.jobs import JobManager


def test_mage_catalog_pins_complete_bundle_and_is_lazy(tmp_path):
    catalog = ModelCatalog.builtin()
    spec = catalog.get(MAGE_PROVIDER_ID)
    data = manifest(MAGE_PROVIDER_ID)
    assert spec.sha256 == manifest_checksum(MAGE_PROVIDER_ID)
    assert spec.size_bytes == sum(item["size_bytes"] for item in data["files"])
    assert spec.commercial_use and spec.redistribution
    assert spec.runtime == "mage-fill"
    assert all(len(item["sha256"]) == 64 and item["size_bytes"] > 0 for item in data["files"])
    provider = catalog.registry(tmp_path, "cpu").get(MAGE_PROVIDER_ID)
    assert provider._process is None
    assert provider.capabilities.provider_id == MAGE_PROVIDER_ID


def test_boundary_correction_removes_step_without_changing_subject_core():
    source = np.full((96, 96, 3), 100, np.uint8)
    generated = source.copy()
    generated[12:84, 12:84] = 140
    generated[40:56, 40:56] = [200, 15, 30]
    mask = np.zeros((96, 96), np.uint8)
    mask[12:84, 12:84] = 255
    result, metadata = repair_boundary(generated, source, mask, width=12)
    np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
    np.testing.assert_array_equal(result[30:66, 30:66], generated[30:66, 30:66])
    assert np.mean(abs(result[12, 12:84].astype(float) - source[12, 12:84])) < 2
    assert metadata["applied"]


def test_boundary_empty_and_full_masks_do_not_create_false_edges():
    source = np.full((16, 16, 3), 10, np.uint8)
    generated = np.full_like(source, 200)
    empty, _ = repair_boundary(generated, source, np.zeros((16, 16), np.uint8))
    full, _ = repair_boundary(generated, source, np.full((16, 16), 255, np.uint8))
    np.testing.assert_array_equal(empty, source)
    np.testing.assert_array_equal(full, generated)


def test_local_boundary_matches_clean_context_without_touching_generated_core():
    from kyven.generative_fill.boundary import match_local_boundary

    source = np.full((96, 96, 3), 100, np.uint8)
    generated = np.full_like(source, 128)
    generated[40:56, 40:56] = [210, 150, 70]
    permission = np.zeros(source.shape[:2], np.uint8)
    permission[20:76, 20:76] = 255
    result, metadata = match_local_boundary(generated, source, permission, permission)
    assert metadata["applied"]
    assert abs(int(result[20, 48, 0]) - 100) < 5
    np.testing.assert_array_equal(result[36:60, 36:60], generated[36:60, 36:60])
    assert abs(int(result[19, 48, 0]) - 100) < 5
    np.testing.assert_array_equal(result[0, 0], generated[0, 0])
    unmatched, metadata = match_local_boundary(
        generated, source, permission, np.full_like(permission, 255),
    )
    assert not metadata["applied"]
    np.testing.assert_array_equal(unmatched, generated)


def test_color_match_does_not_create_a_dark_rim_on_a_correct_removal():
    from kyven.generative_fill.boundary import match_local_boundary

    y, x = np.indices((128, 160))
    selected = (x - 80) ** 2 + (y - 64) ** 2 < 33 ** 2
    mask = selected.astype(np.uint8) * 255
    source = np.full((128, 160, 3), [121, 138, 126], np.uint8)
    raw = source.copy()
    raw[~selected] += 18
    matched = raw.copy()
    matched[selected] -= 6
    result, metadata = match_local_boundary(matched, source, mask, mask)
    assert metadata["applied"]
    assert metadata["method"] == "paired_color_boundary"
    rim = selected & ((x - 80) ** 2 + (y - 64) ** 2 > 30 ** 2)
    assert np.abs(result[rim].astype(float) - source[rim]).max() <= 2
    np.testing.assert_array_equal(result[64, 80], matched[64, 80])
    assert np.abs(result[64, 113].astype(float) - source[64, 113]).max() <= 2
    np.testing.assert_array_equal(result[64, 113:129], source[64, 113:129])
    assert np.all(result[64, 136] > source[64, 136])
    assert np.all(result[64, 136] < matched[64, 136])
    np.testing.assert_array_equal(result[0, 0], matched[0, 0])


def test_color_boundary_keeps_the_gentle_fit_on_thin_repairs():
    from kyven.generative_fill.boundary import match_local_boundary

    source = np.full((96, 96, 3), 100, np.uint8)
    generated = np.full_like(source, 114)
    selection = np.zeros(source.shape[:2], np.uint8)
    selection[12:84, 40:48] = 255
    _, metadata = match_local_boundary(generated, source, selection, selection)
    assert metadata["method"] == "exterior_color_boundary"


def test_mage_drafts_only_for_broad_explicit_removals():
    from PIL import Image, ImageDraw

    from kyven.generative_fill.canvas import mage_uses_draft
    from kyven.generative_fill.prompts import mage_edit_operation

    mask = Image.new("L", (1536, 1024))
    draw = ImageDraw.Draw(mask)
    draw.rectangle((409, 341, 800, 700), fill=255)
    canvas = (1280, 864)
    remove = mage_edit_operation("Пожалуйста, убери наклейку")
    assert mage_uses_draft(mask, canvas, remove, True)
    assert not mage_uses_draft(mask, canvas, remove, False)
    assert not mage_uses_draft(mask, canvas, mage_edit_operation("Add a cable"), True)
    draw.rectangle((409, 341, 800, 700), fill=0)
    draw.line((128, 128, 1024, 896), fill=255, width=24)
    assert not mage_uses_draft(mask, canvas, remove, True)
    assert mage_edit_operation("Recolor the cup and add a plate") == "edit"


def test_furnishing_briefs_keep_requested_objects():
    from kyven.generative_fill.prompts import mage_edit_operation

    for prompt in (
        "Remove the person and add a sofa and a painting.",
        "Remove the person. Hang a framed landscape above the sofa.",
        "Убери человека, поставь диван и повесь картину.",
        "Пожалуйста, удали человека и затем добавь диван.",
    ):
        assert mage_edit_operation(prompt) == "replace"
    assert mage_edit_operation("Повесь картину над диваном") == "add"
    assert mage_edit_operation("Remove the person and the sofa") == "remove"
    assert mage_edit_operation("Remove the person. Do not add furniture.") == "remove"


def test_mage_copy_repeating_texture_requires_a_verified_surround():
    from PIL import Image

    from kyven.generative_fill.texture import restore_repeating_texture

    rng = np.random.default_rng(42)
    tile = rng.integers(30, 220, (56, 64, 3), dtype=np.uint8)
    clean = np.tile(tile, (6, 8, 1))
    mask = np.zeros(clean.shape[:2], np.uint8)
    mask[113:203, 162:252] = 255
    occluded = clean.copy()
    occluded[mask > 0] = [231, 82, 30]
    restored, confidence = restore_repeating_texture(Image.fromarray(occluded), Image.fromarray(mask))
    assert confidence > 0.99
    np.testing.assert_array_equal(np.asarray(restored), clean)
    unrelated = rng.integers(30, 220, clean.shape, dtype=np.uint8)
    unrelated[mask > 0] = occluded[mask > 0]
    assert restore_repeating_texture(Image.fromarray(unrelated), Image.fromarray(mask)) is None


def test_mage_recolor_preserves_markings_and_source_texture():
    from PIL import Image

    from kyven.generative_fill.texture import preserve_recolor_texture

    source = np.full((96, 96, 3), [32, 90, 163], np.uint8)
    source[:, 1::2] += 18
    source[40:56, 46:50] = 244
    edited = np.full_like(source, [48, 129, 70])
    mask = np.zeros((96, 96), np.uint8)
    mask[8:88, 8:88] = 255
    images = [Image.fromarray(image) for image in (source, edited, mask)]
    restored = np.asarray(preserve_recolor_texture(*images, protect_markings=True))
    np.testing.assert_array_equal(restored[mask == 0], source[mask == 0])
    np.testing.assert_allclose(restored[40:56, 46:50], 244, atol=1)
    assert int(restored[25, 30, 1]) > 115
    assert int(restored[25, 31, 1]) - int(restored[25, 30, 1]) > 10
    unprotected = np.asarray(preserve_recolor_texture(*images))
    assert np.abs(unprotected[45, 47].astype(float) - 244).mean() > 5


def test_boundary_repair_settings_validate_and_change_request_identity(tmp_path):
    from PIL import Image

    image = tmp_path / "source.png"
    Image.new("RGB", (32, 32)).save(image)
    request = JobManager.generative_fill_request_from_payload({
        "source": str(image), "mask": str(image), "output": str(tmp_path / "out.png"),
        "model_id": MAGE_PROVIDER_ID,
        "fill": {"prompt": "Add a vase", "seam_repair": "neural", "seam_width": 32},
    })
    assert request.provider_id == MAGE_PROVIDER_ID
    assert request.fill.steps == 4
    assert request.canonical() != replace(request, fill=replace(request.fill, seam_width=8)).canonical()
    assert request.canonical() != replace(request, fill=replace(request.fill, seam_repair="off")).canonical()
    import pytest

    from kyven.errors import KyvenError
    with pytest.raises(KyvenError):
        replace(FillSettings(prompt="edit"), seam_width=0).validate()


def test_mage_runtime_setup_is_separate_from_klein(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "hosts/nuke"))
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    from kyven_nuke.runtime import _runtime_install_command, _runtime_probe

    from kyven.generative_fill.mage_provider import MageProvider

    assert "setup_mage_fill.py" in str(_runtime_install_command("mage-fill", Path("python")))
    worker = MageProvider(tmp_path / "models")
    assert worker.python.is_relative_to(tmp_path / "mage-fill")
    assert repr(str(worker.python)) in _runtime_probe("mage-fill")


def test_detail_pass_samples_draft_with_the_unedited_plate_as_reference(tmp_path, monkeypatch):
    from PIL import Image

    module = _mage_worker()
    runtime = module.Runtime.__new__(module.Runtime)
    runtime.cli, runtime.models, runtime.device = Path("sd-cli.exe"), tmp_path, "cpu"
    source = Image.new("RGB", (32, 24), "red")
    draft = Image.new("RGB", (16, 12), "blue")
    mask = Image.new("L", source.size)
    mask.paste(255, (8, 8, 24, 16))

    def run(command, remaining):
        assert command[command.index("--strength") + 1] == "0.24"
        with Image.open(command[command.index("-r") + 1]) as reference:
            assert reference.size == (32, 24)
            assert reference.getpixel((16, 12)) == (255, 0, 0)
        with Image.open(command[command.index("-i") + 1]) as initial:
            assert initial.size == (32, 32)
            assert initial.getpixel((16, 12)) == (0, 0, 255)
            assert initial.getpixel((0, 0)) == (255, 0, 0)
            initial.save(command[command.index("-o") + 1])

    monkeypatch.setattr(runtime, "run", run)
    settings = {"seed": 42, "steps": 4, "mage_detail_strength": .24}
    out = runtime.render_crop(tmp_path, source, mask, source.size, (32, 32), settings, "Remove", 10, draft)
    assert out.size == source.size


def test_mage_2048_keeps_full_source_and_limits_reference(tmp_path):
    import importlib.util

    from PIL import Image

    path = Path(__file__).parents[1] / "src/kyven/resources/generative_fill/mage_worker.py"
    spec = importlib.util.spec_from_file_location("mage_worker_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.Runtime.__new__(module.Runtime)
    runtime.cli = Path("sd-cli.exe")
    runtime.models = tmp_path
    runtime.device = "cuda"
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (2048, 1088)).save(source)
    Image.new("L", (2048, 1088), 255).save(mask)
    command = runtime.command(source, mask, tmp_path / "raw.png", "Remove a person", 42, 4)
    assert "--offload-to-cpu" in command
    assert "--mmap" not in command
    assert command[command.index("-i") + 1] == str(source)
    assert command[command.index("--mask") + 1] == str(mask)
    assert command[command.index("-W") + 1] == "2048"
    with Image.open(command[command.index("-r") + 1]) as reference:
        assert reference.size == (768, 408)
    assert Image.open(source).size == (2048, 1088)
    runtime.device = "cpu"
    cpu_command = runtime.command(source, mask, tmp_path / "cpu.png", "Remove a person", 42, 4)
    assert "--mmap" in cpu_command
    assert "--offload-to-cpu" not in cpu_command
    FillSettings(prompt="Remove a person", working_size=2048).validate()


def test_2048_request_is_allowed_for_mage_only(tmp_path):
    import pytest
    from PIL import Image

    from kyven.errors import KyvenError
    from kyven.generative_fill.models import PROVIDER_ID, GenerativeFillRequest

    source = tmp_path / "source.png"
    Image.new("RGB", (16, 16)).save(source)
    request = GenerativeFillRequest(
        source=source, mask=source, output=tmp_path / "out.png",
        provider_id=MAGE_PROVIDER_ID, fill=FillSettings(prompt="Remove", working_size=2048),
    )
    request.validate()
    with pytest.raises(KyvenError, match="only for Mage"):
        replace(request, provider_id=PROVIDER_ID).validate()


def _mage_worker():
    import importlib.util
    path = Path(__file__).parents[1] / "src/kyven/resources/generative_fill/mage_worker.py"
    spec = importlib.util.spec_from_file_location("mage_memory_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mage_retries_exact_ram_graph_failure_without_changing_inputs(tmp_path, monkeypatch):
    from dataclasses import asdict

    from PIL import Image

    module = _mage_worker()
    runtime = module.Runtime.__new__(module.Runtime)
    runtime.cli, runtime.models, runtime.device = Path("sd-cli.exe"), tmp_path, "cuda"
    source, mask = tmp_path / "source.png", tmp_path / "mask.png"
    Image.new("RGB", (1024, 768), (75, 100, 125)).save(source)
    Image.new("L", (1024, 768), 255).save(mask)
    attempts, events = [], []
    failure = ("RAM graph capacity exceeded. Requested 56027248 bytes, 0 bytes available, "
               "3319795200 bytes resident, pending device commit is 2085214208 bytes")

    def run(command, timeout):
        attempts.append(command)
        assert "--disable-prefetch" in command
        if len(attempts) == 1:
            raise RuntimeError(failure)
        Image.open(command[command.index("-i") + 1]).save(command[command.index("-o") + 1])

    runtime.run = run
    monkeypatch.setattr(module, "emit", lambda event, **values: events.append(values))
    payload = {"source": str(source), "mask": str(mask), "output": str(tmp_path / "output.png"),
                   "settings": asdict(FillSettings(prompt="Remove a person", working_size=1024))}
    original = {p: p.read_bytes() for p in (source, mask)}
    result = runtime.fill(payload)
    assert len(attempts) == 2
    assert [c[c.index("-W") + 1] for c in attempts] == ["1024", "512"]
    assert result["metadata"]["oom_retried"]
    assert Image.open(payload["output"]).size == (1024, 768)
    assert all(p.read_bytes() == before for p, before in original.items())
    assert any("RAM/VRAM" in event.get("message", "") for event in events)


def test_mage_memory_failure_is_readable_and_retry_can_be_disabled(tmp_path):
    from dataclasses import asdict

    import pytest
    from PIL import Image

    module = _mage_worker()
    runtime = module.Runtime.__new__(module.Runtime)
    runtime.cli, runtime.models, runtime.device = Path("sd-cli.exe"), tmp_path, "cpu"
    source = tmp_path / "source.png"
    Image.new("RGB", (512, 512)).save(source)
    attempts = []

    def run(*args):
        attempts.append(args)
        raise RuntimeError("mage_flow segment failed during workspace allocation")

    runtime.run = run
    with pytest.raises(MemoryError, match="smaller Processing Resolution"):
        runtime.fill({"source": str(source), "mask": str(source), "output": str(tmp_path / "out.png"),
                          "settings": asdict(FillSettings(prompt="Edit", working_size=512, oom_retry=False))})
    assert len(attempts) == 1
    assert not (tmp_path / "out.png").exists()
    assert not module.is_memory_error("model checksum verification failed")
    assert module.is_memory_error("CUDA out of memory")
    assert module.is_memory_error("RAM weight capacity exceeded")
