from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kyven.cache_manifest import manifest_path
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.segment.models import BoxPrompt, ExecutionProfile, PointPrompt, ProviderCapabilities
from kyven.segment.output import write_mask_png_atomic
from kyven.segment.providers.base import SegmentationProvider
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.providers.sam2 import _key_frame_polish_neighbour
from kyven.segment.video import (
    VideoCorrection,
    VideoDirection,
    VideoSegmentRequest,
    VideoSegmentResult,
    VideoSegmentService,
)


class ThresholdVideoProvider:
    capabilities = ProviderCapabilities(
        "threshold", "Threshold", "1", "test", "test", "fixture", "CC0", "", True, True, True, 0, (),
    )

    def __init__(self, last_logits="valid"):
        self.last_logits = last_logits

    def propagate_video(self, request, token):
        outputs = []
        for index, source in enumerate(sorted(request.frames_dir.glob("*.jpg"), key=lambda p: int(p.stem))):
            with Image.open(source) as image:
                mask = np.asarray(image.convert("L")) > 127
            output = request.output_for_index(index)
            write_mask_png_atomic(output, mask)
            outputs.append(output)
            frame = request.frame_number(index)
            logits = request.logits_output_for_frame(frame)
            if logits is not None:
                mode = self.last_logits if frame == request.last_frame else "valid"
                if mode == "valid":
                    np.savez_compressed(logits, logits=np.where(mask, 2.0, -0.5))
                elif mode == "nonfinite":
                    np.savez_compressed(logits, logits=np.full(mask.shape, np.nan))
        return VideoSegmentResult(tuple(outputs), request.first_frame, request.last_frame,
                                  request.key_frame, request.direction, {})


def test_animated_roi_uses_the_same_numeric_frame_order_as_sam(tmp_path):
    source = Image.new("RGB", (32, 16))
    source.paste("white", (16, 0, 32, 16))
    rois = []
    for frame in range(1, 11):
        source.save(tmp_path / f"{frame}.jpg")
        rois.append((frame, BoxPrompt(16, 0, 32, 16) if frame == 2 else BoxPrompt(0, 0, 16, 16)))
    registry = ProviderRegistry()
    registry.register("threshold", ThresholdVideoProvider)
    request = VideoSegmentRequest(tmp_path, tmp_path / "mask.%d.png", 1, 10, 1, VideoDirection.BOTH,
                                  provider_id="threshold", points=(PointPrompt(3, 3),), rois=tuple(rois))
    result = VideoSegmentService(registry).run(request)
    assert [int(path.stem) for path in request.input_frames()] == list(range(1, 11))
    with Image.open(result.outputs[1]) as second, Image.open(result.outputs[9]) as tenth:
        assert np.all(np.asarray(second)[:, :16] == 0)
        assert np.all(np.asarray(second)[:, 16:] == 255)
        assert not np.any(np.asarray(tenth))


@pytest.mark.parametrize("role", ["logits", "trimap", "both"])
@pytest.mark.parametrize("last_logits", ["missing", "nonfinite", "valid"])
def test_tracking_confidence_outputs_must_come_from_this_run(tmp_path, role, last_logits):
    for frame in (1, 2):
        Image.new("RGB", (4, 4), "black").save(tmp_path / f"{frame}.jpg")
    request = VideoSegmentRequest(
        tmp_path, tmp_path / "mask.%d.png", 1, 2, 1, VideoDirection.BOTH,
        provider_id="threshold", points=(PointPrompt(1, 1),),
        logits_output_pattern=tmp_path / "logits.%d.npz" if role in {"logits", "both"} else None,
        trimap_output_pattern=tmp_path / "trimap.%d.png" if role in {"trimap", "both"} else None,
    )
    existing = {}
    for frame in request.output_frames():
        logits, trimap = request.logits_output_for_frame(frame), request.trimap_output_for_frame(frame)
        if logits is not None:
            np.savez_compressed(logits, logits=np.ones((4, 4)))
            existing[logits] = logits.read_bytes()
        if trimap is not None:
            Image.new("L", (4, 4), 255).save(trimap)
            existing[trimap] = trimap.read_bytes()
    registry = ProviderRegistry()
    registry.register("threshold", lambda: ThresholdVideoProvider(last_logits))
    service = VideoSegmentService(registry)
    if last_logits != "valid":
        with pytest.raises(KyvenError, match="frame 2") as caught:
            service.run(request)
        assert caught.value.code is ErrorCode.INFERENCE_FAILED
        assert not manifest_path(request.output_for_index(0)).exists()
        assert all(path.read_bytes() == previous for path, previous in existing.items())
        return
    assert not service.run(request).metadata["cache_hit"]
    assert service.run(request).metadata["cache_hit"]
    for path in existing:
        if path.suffix == ".npz":
            with np.load(path) as archive:
                assert np.all(archive["logits"] == -0.5)
        else:
            with Image.open(path) as image:
                assert np.all(np.asarray(image) == 128)
    if request.trimap_output_pattern is not None:
        changed = service.run(replace(request, confidence_width=0.25))
        assert changed.metadata["cache_hit"] == (request.logits_output_pattern is not None)
        with Image.open(request.trimap_output_for_frame(2)) as image:
            assert not np.any(np.asarray(image))


class VideoSegmentRequestTests(unittest.TestCase):
    def test_directional_cache_returns_only_produced_frames(self) -> None:
        class DirectionalProvider:
            capabilities = ProviderCapabilities(
                "test", "Test", "1", "test", "test", "test", "CC0", "", True, True, True, 0, (),
            )

            def propagate_video(self, request, token):
                first = request.key_frame if request.direction is VideoDirection.FORWARD else request.first_frame
                last = request.key_frame if request.direction is VideoDirection.BACKWARD else request.last_frame
                outputs = tuple(request.output_for_index(frame - request.first_frame)
                                for frame in range(first, last + 1))
                for output in outputs:
                    write_mask_png_atomic(output, np.full((2, 2), 127, dtype=np.uint8))
                return VideoSegmentResult(outputs, first, last, request.key_frame, request.direction, {})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for frame in range(1, 4):
                Image.new("RGB", (2, 2)).save(root / f"{frame:05d}.jpg")
            registry = ProviderRegistry()
            registry.register("test", DirectionalProvider)
            service = VideoSegmentService(registry)
            full = VideoSegmentRequest(
                root, root / "matte.%04d.png", 1, 3, 2, VideoDirection.BOTH,
                points=(PointPrompt(1, 1),), provider_id="test",
            )
            for direction, bounds in ((VideoDirection.FORWARD, (2, 3)), (VideoDirection.BACKWARD, (1, 2))):
                service.run(full)
                request = replace(full, direction=direction)
                fresh = service.run(request)
                cached = service.run(request)
                self.assertEqual((cached.first_frame, cached.last_frame), bounds)
                self.assertEqual(cached.outputs, fresh.outputs)
                self.assertTrue(cached.metadata["cache_hit"])

    def test_key_frame_polish_prefers_forward_then_falls_back_backward(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = VideoSegmentRequest(
                frames_dir=root,
                output_pattern=root / "matte.%04d.png",
                first_frame=1001,
                last_frame=1003,
                key_frame=1002,
                direction=VideoDirection.BOTH,
                points=(PointPrompt(1, 1),),
                polish_key_frame=True,
            )

            self.assertEqual(_key_frame_polish_neighbour(request, {0, 1, 2}), 2)
            self.assertEqual(_key_frame_polish_neighbour(request, {0, 1}), 0)
            self.assertIsNone(_key_frame_polish_neighbour(request, {1}))

    def test_multiple_corrections_are_translated_for_each_animated_roi(self) -> None:
        captured = {}

        class CaptureProvider:
            calls = 0

            @property
            def capabilities(self):
                return ProviderCapabilities(
                    provider_id="capture",
                    display_name="Capture",
                    provider_version="1",
                    model_family="test",
                    model_variant="test",
                    model_checksum="fixture",
                    license_name="CC0-1.0",
                    license_url="",
                    supports_cpu=True,
                    supports_points=True,
                    supports_boxes=True,
                    minimum_vram_mb=0,
                    supported_profiles=(ExecutionProfile.BALANCED,),
                )

            def propagate_video(self, request, cancellation):
                type(self).calls += 1
                captured["corrections"] = request.corrections
                outputs = []
                for index in range(request.last_frame - request.first_frame + 1):
                    output = request.output_for_index(index)
                    write_mask_png_atomic(output, np.ones((4, 4), dtype=np.bool_))
                    outputs.append(output)
                return VideoSegmentResult(
                    outputs=tuple(outputs), first_frame=1, last_frame=2,
                    key_frame=1, direction=request.direction, metadata={},
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames"
            frames.mkdir()
            Image.new("RGB", (10, 8), "white").save(frames / "00001.jpg")
            Image.new("RGB", (10, 8), "white").save(frames / "00002.jpg")
            registry = ProviderRegistry()
            registry.register("capture", CaptureProvider)
            request = VideoSegmentRequest(
                frames_dir=frames,
                output_pattern=root / "matte.%04d.png",
                first_frame=1,
                last_frame=2,
                key_frame=1,
                direction=VideoDirection.BOTH,
                corrections=(
                    VideoCorrection(1, (PointPrompt(2, 2),)),
                    VideoCorrection(2, (PointPrompt(6, 4),)),
                ),
                rois=(
                    (1, BoxPrompt(0, 0, 4, 4)),
                    (2, BoxPrompt(4, 2, 10, 8)),
                ),
                provider_id="capture",
                fill_holes=False,
            )

            service = VideoSegmentService(registry)
            first = service.run(request)
            second = service.run(request)
            self.assertEqual(CaptureProvider.calls, 1)
            self.assertFalse(first.metadata["cache_hit"])
            self.assertTrue(second.metadata["cache_hit"])

        corrections = captured["corrections"]
        self.assertEqual([item.frame for item in corrections], [1, 2])
        self.assertEqual((corrections[0].points[0].x, corrections[0].points[0].y), (2, 2))
        # Frame 2 uses a 6x6 ROI resized to the key ROI's 4x4 tracking size.
        self.assertAlmostEqual(corrections[1].points[0].x, 4 / 3)
        self.assertAlmostEqual(corrections[1].points[0].y, 4 / 3)

    def test_duplicate_correction_frames_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = VideoSegmentRequest(
                frames_dir=Path(directory),
                output_pattern=Path(directory) / "matte.%04d.png",
                first_frame=1,
                last_frame=2,
                key_frame=1,
                direction=VideoDirection.BOTH,
                corrections=(
                    VideoCorrection(1, (PointPrompt(1, 1),)),
                    VideoCorrection(1, (PointPrompt(2, 2),)),
                ),
            )
            with self.assertRaisesRegex(KyvenError, "duplicate"):
                request.validate()

    def test_key_frame_points_allow_later_animated_roi_to_move_away(self) -> None:
        class AnimatedRoiProvider(SegmentationProvider):
            @property
            def capabilities(self) -> ProviderCapabilities:
                return ProviderCapabilities(
                    provider_id="animated-roi-test",
                    display_name="Animated ROI Test",
                    provider_version="1",
                    model_family="test",
                    model_variant="test",
                    model_checksum="test",
                    license_name="CC0-1.0",
                    license_url="https://creativecommons.org/publicdomain/zero/1.0/",
                    supports_cpu=True,
                    supports_points=True,
                    supports_boxes=True,
                    minimum_vram_mb=0,
                    supported_profiles=(ExecutionProfile.BALANCED,),
                )

            def predict(self, request, cancellation):
                raise NotImplementedError

            def propagate_video(self, request, cancellation):
                outputs = []
                with Image.open(min(request.frames_dir.glob("*.jpg"))) as image:
                    size = (image.height, image.width)
                for index in range(request.last_frame - request.first_frame + 1):
                    output = request.output_for_index(index)
                    write_mask_png_atomic(output, np.ones(size, dtype=np.bool_))
                    outputs.append(output)
                return VideoSegmentResult(
                    outputs=tuple(outputs),
                    first_frame=request.first_frame,
                    last_frame=request.last_frame,
                    key_frame=request.key_frame,
                    direction=request.direction,
                    metadata={},
                )

            def unload(self) -> None:
                return

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames"
            frames.mkdir()
            Image.new("RGB", (8, 6), "white").save(frames / "00001.jpg")
            Image.new("RGB", (8, 6), "white").save(frames / "00002.jpg")
            registry = ProviderRegistry()
            registry.register("animated-roi-test", AnimatedRoiProvider)
            request = VideoSegmentRequest(
                frames_dir=frames,
                output_pattern=root / "matte.%04d.png",
                first_frame=1,
                last_frame=2,
                key_frame=1,
                direction=VideoDirection.FORWARD,
                points=(PointPrompt(2, 2),),
                rois=(
                    (1, BoxPrompt(1, 1, 4, 4)),
                    (2, BoxPrompt(4, 2, 8, 6)),
                ),
                provider_id="animated-roi-test",
                fill_holes=False,
            )

            result = VideoSegmentService(registry).run(request)

            self.assertTrue(result.metadata["animated_processing_roi"])
            with Image.open(root / "matte.0001.png") as first_mask:
                self.assertEqual(first_mask.size, (8, 6))
                self.assertEqual(first_mask.getpixel((1, 1)), 255)
                self.assertEqual(first_mask.getpixel((0, 0)), 0)
            with Image.open(root / "matte.0002.png") as second_mask:
                self.assertEqual(second_mask.getpixel((4, 2)), 255)
                self.assertEqual(second_mask.getpixel((3, 2)), 0)

    def test_video_outputs_receive_hole_postprocess(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "matte.0003.png"
            mask = np.ones((5, 5), dtype=np.bool_)
            mask[2, 2] = False
            write_mask_png_atomic(output, mask)
            request = VideoSegmentRequest(
                frames_dir=root,
                output_pattern=root / "matte.%04d.png",
                raw_output_pattern=root / "raw_matte.%04d.png",
                first_frame=1,
                last_frame=3,
                key_frame=3,
                direction=VideoDirection.FORWARD,
                points=(PointPrompt(2, 2),),
                fill_holes=True,
                max_hole_area=10,
            )
            result = VideoSegmentResult(
                outputs=(output,),
                first_frame=3,
                last_frame=3,
                key_frame=3,
                direction=VideoDirection.FORWARD,
                metadata={},
            )

            processed = VideoSegmentService._postprocess_outputs(
                result,
                request,
                CancellationToken(),
            )

            with Image.open(output) as image:
                self.assertEqual(image.getpixel((2, 2)), 255)
            with Image.open(root / "raw_matte.0003.png") as raw_image:
                self.assertEqual(raw_image.getpixel((2, 2)), 0)
            self.assertEqual(processed.metadata["postprocess"]["filled_holes"], 1)

    def test_key_index_and_output_mapping_preserve_nuke_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (2, 2), "white").save(root / "01001.jpg")
            request = VideoSegmentRequest(
                frames_dir=root,
                output_pattern=root / "matte.%04d.png",
                first_frame=1001,
                last_frame=1010,
                key_frame=1005,
                direction=VideoDirection.BOTH,
                points=(PointPrompt(1, 1),),
            )

            request.validate()
            self.assertEqual(request.key_index, 4)
            self.assertEqual(request.output_for_index(4).name, "matte.1005.png")

    def test_key_frame_must_be_inside_range(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = VideoSegmentRequest(
                frames_dir=Path(directory),
                output_pattern=Path(directory) / "matte.%04d.png",
                first_frame=1,
                last_frame=10,
                key_frame=11,
                direction=VideoDirection.FORWARD,
                points=(PointPrompt(1, 1),),
            )

            with self.assertRaises(KyvenError):
                request.validate()

    def test_animated_roi_requires_one_entry_per_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            request = VideoSegmentRequest(
                frames_dir=Path(directory),
                output_pattern=Path(directory) / "matte.%04d.png",
                first_frame=1,
                last_frame=2,
                key_frame=1,
                direction=VideoDirection.FORWARD,
                points=(PointPrompt(1, 1),),
                rois=((1, BoxPrompt(0, 0, 2, 2)),),
            )

            with self.assertRaisesRegex(KyvenError, "exactly one entry"):
                request.validate()


if __name__ == "__main__":
    unittest.main()
