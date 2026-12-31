import json

import numpy as np
import pytest

from kyven.alpha_web.verification import publish_chunks, verify_output
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import file_sha256
from kyven.ltx_clean_plate.images import read_exr

exr = pytest.importorskip("OpenEXR")
SIZE = (5, 3)


def _frame(folder, number, value, *, shape=(3, 5), dtype=np.float16, extra=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"alpha.{number:04d}.exr"
    channels = {"A": np.full(shape, value, dtype=dtype)}
    if extra:
        channels["R"] = np.ones(shape, dtype=dtype)
    exr.File({}, channels).write(str(path))
    return path, file_sha256(path)


def _artist(folder, value=.25, **kwargs):
    path, digest = _frame(folder, 1002, value, **kwargs)
    geometry = {"source_size": list(SIZE), "processing_roi": [0, 0, *SIZE]}
    key = "a" * 64
    result = {**geometry, "cache_key": key, "output_pattern": str(folder / "alpha.%04d.exr"),
              "first_frame": 1002, "last_frame": 1002, "output_count": 1}
    index = folder / "_kyven_work" / "manifests" / f"{key}.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"hashes": [digest], "geometry": geometry}), encoding="utf-8")
    return result, index, path


def test_verification_requires_exact_artist_result_and_manifest(tmp_path):
    result, index, path = _artist(tmp_path)

    def verify(**changes):
        return verify_output(tmp_path, 1002, 1002, SIZE, {**result, **changes}, CancellationToken())

    assert verify() == [file_sha256(path)]
    for change in ({"output_count": 2}, {"first_frame": 1001}, {"last_frame": 1003},
                   {"output_pattern": str(tmp_path / "other.%04d.exr")},
                   {"cache_key": "../other"}, {"cache_key": "b" * 64},
                   {"source_size": [3, 5]}, {"processing_roi": [1, 0, 5, 3]}):
        with pytest.raises(ValueError):
            verify(**change)
    _frame(tmp_path, 1002, .75)
    with pytest.raises(ValueError, match="SHA-256"):
        verify()
    record = json.loads(index.read_bytes())
    index.write_text(json.dumps({**record, "hashes": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="frame hashes"):
        verify()
    index.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        verify()


@pytest.mark.parametrize(("value", "options"), [
    (.5, {"dtype": np.float32}), (.5, {"extra": True}), (.5, {"shape": (5, 3)}),
    (np.nan, {}), (np.inf, {}), (-.25, {}), (1.25, {}),
])
def test_matching_digest_is_insufficient_for_invalid_matte(tmp_path, value, options):
    result, _, _ = _artist(tmp_path, value, **options)
    with pytest.raises(ValueError, match="alpha.1002.exr"):
        verify_output(tmp_path, 1002, 1002, SIZE, result, CancellationToken())


def test_publish_blends_only_overlap_and_verifies_entire_sequence(tmp_path):
    token = CancellationToken()
    out = tmp_path / "out"
    frames = {n: _frame(tmp_path / "left", n, 0) for n in range(1001, 1005)}
    frames[1005] = _frame(tmp_path / "right", 1005, 1)
    blends = {n: (*_frame(tmp_path / "right", n, 1), (n - 1001) / 4) for n in range(1002, 1005)}
    result = publish_chunks(out, frames, SIZE, token, overwrite=False, blends=blends)
    hashes = verify_output(out, 1001, 1005, SIZE, result, token)
    assert (hashes[0], hashes[-1]) == (frames[1001][1], frames[1005][1])
    for i, digest in enumerate(hashes):
        path = out / f"alpha.{1001 + i}.exr"
        assert file_sha256(path) == digest
        assert np.all(read_exr(path)[1]["A"] == i / 4)
    assert not list((out / "_kyven_work").glob(".merge-*"))
    with pytest.raises(ValueError, match="already exists"):
        publish_chunks(out, frames, SIZE, token, overwrite=False)
    assert verify_output(out, 1001, 1005, SIZE, result, token) == hashes


def test_invalid_overlap_and_cancellation_leave_no_published_frames(tmp_path):
    out = tmp_path / "out"
    token = CancellationToken()
    first = _frame(tmp_path / "left", 1, .1)
    right, digest = _frame(tmp_path / "right", 1, .9)
    with pytest.raises(ValueError, match="consecutive"):
        publish_chunks(out, {1: first, 3: first}, SIZE, token, overwrite=True)
    for blend in [(right, digest, 1.1), (right, "0" * 64, .5)]:
        with pytest.raises(ValueError):
            publish_chunks(out, {1: first}, SIZE, token, overwrite=True, blends={1: blend})
    token.cancel()
    with pytest.raises(KyvenError) as error:
        publish_chunks(out, {1: first}, SIZE, token, overwrite=True)
    assert error.value.code == ErrorCode.CANCELLED
    assert not list(out.glob("alpha.*.exr"))
    assert not list((out / "_kyven_work").glob(".merge-*"))
