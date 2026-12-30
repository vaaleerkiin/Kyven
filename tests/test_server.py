from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient, KyvenClientError
from kyven.dlss.runtime import MODEL_ID as DLSS_MODEL_ID
from kyven.models.catalog import ModelCatalog
from kyven.refine.models import RefinementCapabilities, RefinePrediction, RefineRequest
from kyven.refine.providers.base import RefinementProvider
from kyven.refine.service import RefineService
from kyven.segment.models import (
    ExecutionProfile,
    ProviderCapabilities,
    SegmentPrediction,
    SegmentRequest,
)
from kyven.segment.output import write_mask_png_atomic
from kyven.segment.providers.base import SegmentationProvider
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.segment.video import VideoSegmentResult, VideoSegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager


class ServerSyntheticProvider(SegmentationProvider):
    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id="sam2.1-small",
            display_name="Synthetic",
            provider_version="1",
            model_family="test",
            model_variant="test",
            model_checksum="fixture",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            supports_cpu=True,
            supports_points=True,
            supports_boxes=True,
            minimum_vram_mb=0,
            supported_profiles=(ExecutionProfile.BALANCED,),
        )

    def predict(self, request: SegmentRequest, cancellation: CancellationToken) -> SegmentPrediction:
        with Image.open(request.source) as image:
            return SegmentPrediction(np.ones((image.height, image.width), dtype=np.bool_), 0.75)

    def unload(self) -> None:
        return

    def propagate_video(self, request, cancellation):
        outputs = []
        for index in range(request.last_frame - request.first_frame + 1):
            cancellation.raise_if_cancelled()
            output = request.output_for_index(index)
            write_mask_png_atomic(output, np.ones((2, 2), dtype=np.bool_))
            outputs.append(output)
        return VideoSegmentResult(
            outputs=tuple(outputs),
            first_frame=request.first_frame,
            last_frame=request.last_frame,
            key_frame=request.key_frame,
            direction=request.direction,
            metadata={"provider": "synthetic"},
        )


class ServerRefineProvider(RefinementProvider):
    @property
    def capabilities(self) -> RefinementCapabilities:
        return RefinementCapabilities(
            provider_id="vitmatte-small-composition-1k",
            display_name="Synthetic Refine",
            provider_version="1",
            model_checksum="fixture",
            license_name="CC0-1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            supports_cpu=True,
            supports_tiling=True,
            minimum_vram_mb=0,
        )

    def predict(self, request: RefineRequest, cancellation: CancellationToken) -> RefinePrediction:
        with Image.open(request.source) as image:
            height, width = image.height, image.width
        return RefinePrediction(np.full((height, width), 0.5, dtype=np.float32))

    def unload(self) -> None:
        return


class ServerTests(unittest.TestCase):
    def test_prompt_fingerprint_tracks_replaced_context_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "plate.bmp"
            Image.new("RGB", (32, 32), "black").save(image)
            original = image.stat()
            for name in ("source", "mask", "model_mask"):
                with self.subTest(field=name):
                    payload = {"prompt": "remove", "context": {name: str(image)}}
                    before = JobManager._payload_fingerprint("prompt_enhance", payload)
                    self.assertEqual(before, JobManager._payload_fingerprint("prompt_enhance", payload))
                    other = Path(directory) / "new.bmp"
                    Image.new("RGB", (32, 32), (100, 100, len(name))).save(other)
                    os.utime(other, ns=(original.st_atime_ns, original.st_mtime_ns))
                    other.replace(image)
                    self.assertNotEqual(before, JobManager._payload_fingerprint("prompt_enhance", payload))

    def test_identical_active_jobs_are_single_flight(self) -> None:
        started = threading.Event()
        release = threading.Event()

        class BlockingProvider(ServerSyntheticProvider):
            def predict(self, request, cancellation):
                started.set()
                self.assert_released = release.wait(timeout=2)
                return super().predict(request, cancellation)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (4, 4), "white").save(source)
            registry = ProviderRegistry()
            registry.register("sam2.1-small", BlockingProvider)
            manager = JobManager(SegmentService(registry))
            payload = {
                "source": str(source.resolve()),
                "output": str((root / "output.png").resolve()),
                "points": [{"x": 1, "y": 1, "label": "positive"}],
                "model_id": "sam2.1-small",
                "profile": "balanced",
            }
            try:
                first = manager.submit_segment(payload)
                self.assertTrue(started.wait(timeout=2))
                second = manager.submit_segment(dict(payload))
                self.assertEqual(first, second)
                manager.cancel(first)
                retry = manager.submit_segment(dict(payload))
                self.assertNotEqual(first, retry)
                manager.cancel(first)
                self.assertEqual(manager.submit_segment(dict(payload)), retry)
                Image.new("RGB", (4, 4), "black").save(source)
                changed_source = manager.submit_segment(dict(payload))
                self.assertNotEqual(retry, changed_source)
                release.set()
                deadline = time.monotonic() + 5
                while manager.get(retry)["status"] in {"running", "queued"} and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(manager.get(first)["status"], "cancelled")
                self.assertEqual(manager.get(retry)["status"], "succeeded")
            finally:
                release.set()
                manager.shutdown()

    def test_authenticated_http_job_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            output = root / "matte.png"
            raw_output = root / "raw_matte.png"
            Image.new("RGB", (4, 4), "white").save(source)
            registry = ProviderRegistry()
            registry.register("sam2.1-small", ServerSyntheticProvider)
            registry.register("vitmatte-small-composition-1k", ServerRefineProvider)
            token = "x" * 32
            catalog = ModelCatalog.builtin()
            server = KyvenServer(
                ServerConfig(token=token, models_dir=root, port=0, available_vram_mb=8192),
                JobManager(
                    SegmentService(registry),
                    VideoSegmentService(registry),
                    RefineService(registry),
                ),
                registry,
                catalog,
            )
            server.start()
            try:
                client = KyvenClient(f"http://127.0.0.1:{server.port}", token)
                health = client.health()
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["api_version"], 68)
                self.assertEqual(health["loaded_providers"], [])
                self.assertIn("counts", health["jobs"])
                models = client.models()
                self.assertCountEqual(
                    [model["model_id"] for model in models],
                    [spec.model_id for spec in catalog.list()] + [DLSS_MODEL_ID],
                )
                self.assertNotIn("qwen-image-edit-2511-q4", {m["model_id"] for m in models})
                self.assertIn("moss-anypaint-int8", {m["model_id"] for m in models})
                self.assertEqual({m["model_id"] for m in models if m.get("download_type") == "ltx_library"},
                                 {"ltx-2.5-alpha-gen", "ltx-2.5-clean-plate"})
                self.assertEqual({m["model_id"] for m in models if m["task"] == "tracking"},
                                 {"causal-bootstapir", "tapnextpp-256"})
                self.assertNotIn("flux2-klein-base-4b-q4-lanpaint",
                                 {model["model_id"] for model in client.models()})
                operation_id = client.start_model_remove("sam2.1-tiny")
                deadline = time.monotonic() + 5
                while True:
                    operation = client.model_operation(operation_id)
                    if operation["status"] in {"succeeded", "failed", "cancelled"}:
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Model removal API did not finish")
                    time.sleep(0.01)
                self.assertEqual(operation["status"], "succeeded")
                job_id = client.submit_segment(
                    {
                        "source": str(source.resolve()),
                        "output": str(output.resolve()),
                        "raw_output": str(raw_output.resolve()),
                        "model_id": "sam2.1-small",
                        "points": [{"x": 2, "y": 2, "label": "positive"}],
                        "roi": {"x0": 1, "y0": 1, "x1": 3, "y1": 3},
                    }
                )
                result = client.wait(job_id, timeout_seconds=5)
                self.assertEqual(result["status"], "succeeded")
                self.assertEqual(result["progress"], 1.0)
                self.assertEqual(result["progress_message"], "Segmentation complete")
                self.assertTrue(output.is_file())
                self.assertTrue(raw_output.is_file())
                with Image.open(output) as image_mask:
                    self.assertEqual(image_mask.size, (4, 4))
                    self.assertEqual(image_mask.getpixel((0, 0)), 0)
                    self.assertEqual(image_mask.getpixel((1, 1)), 255)
                frames = root / "frames"
                frames.mkdir()
                Image.new("RGB", (4, 4), "white").save(frames / "00001.jpg")
                Image.new("RGB", (4, 4), "white").save(frames / "00002.jpg")
                video_job_id = client.submit_video(
                    {
                        "frames_dir": str(frames.resolve()),
                        "output_pattern": str((root / "video_matte.%04d.png").resolve()),
                        "first_frame": 1,
                        "last_frame": 2,
                        "key_frame": 1,
                        "direction": "forward",
                        "model_id": "sam2.1-small",
                        "points": [{"x": 2, "y": 2, "label": "positive"}],
                        "roi": {"x0": 1, "y0": 1, "x1": 3, "y1": 3},
                    }
                )
                video_result = client.wait(video_job_id, timeout_seconds=5)
                self.assertEqual(video_result["status"], "succeeded")
                self.assertEqual(video_result["progress"], 1.0)
                self.assertEqual(video_result["progress_message"], "Propagation complete")
                self.assertEqual(video_result["result"]["output_count"], 2)
                self.assertTrue((root / "video_matte.0002.png").is_file())
                with Image.open(root / "video_matte.0002.png") as video_mask:
                    self.assertEqual(video_mask.size, (4, 4))
                    self.assertEqual(video_mask.getpixel((0, 0)), 0)
                    self.assertEqual(video_mask.getpixel((1, 1)), 255)
                preview_mask = np.ones((5, 5), dtype=np.uint8) * 255
                preview_mask[2, 2] = 0
                preview_source = root / "preview_raw.png"
                preview_output = root / "preview_processed.png"
                Image.fromarray(preview_mask, mode="L").save(preview_source)
                postprocess = client.preview_mask_postprocess(
                    {
                        "source": str(preview_source.resolve()),
                        "output": str(preview_output.resolve()),
                        "fill_holes": True,
                        "max_hole_area": 1,
                    }
                )
                self.assertEqual(postprocess["filled_holes"], 1)
                with Image.open(preview_output) as processed:
                    self.assertEqual(processed.getpixel((2, 2)), 255)
                logits_cache = root / "sam_logits.npz"
                np.savez_compressed(
                    logits_cache,
                    logits=np.asarray([[-2.0, 0.0, 2.0]], dtype=np.float16),
                )
                confidence_output = root / "confidence_trimap.png"
                confidence = client.preview_confidence_trimap(
                    {
                        "logits": str(logits_cache.resolve()),
                        "output": str(confidence_output.resolve()),
                        "confidence_width": 1.0,
                    }
                )
                self.assertEqual(confidence["confidence_width"], 1.0)
                with Image.open(confidence_output) as trimap:
                    self.assertEqual(np.asarray(trimap).tolist(), [[0, 128, 255]])
                trimap_mask = root / "trimap_mask.png"
                trimap_preview = root / "trimap_preview.png"
                mask_pixels = np.zeros((7, 7), dtype=np.uint8)
                mask_pixels[2:5, 2:5] = 255
                Image.fromarray(mask_pixels, mode="L").save(trimap_mask)
                trimap_result = client.preview_trimap(
                    {
                        "mask": str(trimap_mask.resolve()),
                        "output": str(trimap_preview.resolve()),
                        "generate_trimap": True,
                        "foreground_radius": 1,
                        "background_radius": 1,
                    }
                )
                self.assertTrue(trimap_result["generated"])
                loaded = registry.loaded_ids
                tiles_result = client.preview_refine_tiles({
                    'mask': str(trimap_mask.resolve()),
                    'output': str(root/'tile-preview.png'), 'tile_size': 128, 'tile_overlap': 32,
                    'foreground_radius': 1, 'background_radius': 1})
                self.assertEqual(tiles_result['tiles'], 1)
                self.assertEqual(registry.loaded_ids, loaded)
                with Image.open(root/'tile-preview.png') as overlay:
                    self.assertEqual(overlay.mode, 'RGBA')
                with Image.open(trimap_preview) as preview:
                    self.assertEqual(preview.getpixel((3, 3)), 255)
                    self.assertEqual(preview.getpixel((1, 3)), 128)
                inpaint_mask_input = root / "inpaint_mask_input.png"
                inpaint_mask_preview = root / "inpaint_mask_preview.png"
                inpaint_pixels = np.zeros((9, 9), dtype=np.uint8)
                inpaint_pixels[4, 4] = 255
                Image.fromarray(inpaint_pixels, mode="L").save(inpaint_mask_input)
                inpaint_preview_result = client.preview_inpaint_mask(
                    {
                        "mask": str(inpaint_mask_input.resolve()),
                        "output": str(inpaint_mask_preview.resolve()),
                        "preprocess_mask": True,
                        "mask_grow": 1,
                    }
                )
                self.assertEqual(inpaint_preview_result["nonzero_pixels"], 9)
                with Image.open(inpaint_mask_preview) as preview:
                    self.assertEqual(preview.getpixel((3, 3)), 255)
                refine_output = root / "refined.png"
                trimap_output = root / "trimap.png"
                refine_job_id = client.submit_refine(
                    {
                        "source": str(source.resolve()),
                        "mask": str(output.resolve()),
                        "output": str(refine_output.resolve()),
                        "trimap_output": str(trimap_output.resolve()),
                        "model_id": "vitmatte-small-composition-1k",
                        "generate_trimap": True,
                        "foreground_radius": 1,
                        "background_radius": 1,
                        "tile_size": 0,
                    }
                )
                refine_result = client.wait(refine_job_id, timeout_seconds=5)
                self.assertEqual(refine_result["status"], "succeeded")
                self.assertEqual(refine_result["progress"], 1.0)
                self.assertEqual(refine_result["progress_message"], "Refinement complete")
                self.assertTrue(refine_output.is_file())
                self.assertEqual(refine_result["result"]["trimap_output"], str(trimap_output.resolve()))
                self.assertTrue(trimap_output.is_file())
                with self.assertRaises(KyvenClientError):
                    KyvenClient(f"http://127.0.0.1:{server.port}", "y" * 32).health()
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
