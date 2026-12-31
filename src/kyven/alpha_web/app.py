"""Loopback-only web adapter. Browser clients never receive the Kyven Server token."""

from __future__ import annotations

import base64
import hmac
import io
import json
import secrets
import threading
from collections.abc import Callable
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from kyven.client import KyvenClient, KyvenClientError
from kyven.errors import KyvenError
from kyven.ltx_alpha.request import FRAME_HOLDS, WINDOW_PRESETS, AlphaRequest, temporal_workload
from kyven.ltx_alpha.service import processing_region

from .colors import Transform, color_spaces, make_transform, read_mask, read_matte, read_source
from .project import ProjectConflict, load_project, save_project
from .queue import BatchQueue, describe_error
from .sequences import discover, frame_path
from .shots import Shot

_STATIC = Path(__file__).with_name("static")
_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/project.js": ("project.js", "text/javascript; charset=utf-8"),
    "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/kyven.png": ("kyven.png", "image/png"),
}


def preview(data: dict, resolve: Callable[[str, str], Transform] = make_transform) -> dict:
    """Read one requested frame. Return a scaled proof and original pixel coordinates."""
    spec, frame = data["spec"], data["frame"]
    mode = data.get("mode", "source")
    path = frame_path(spec["source_pattern"], frame)
    rgb, support = read_source(path, resolve(spec["color_space"], spec.get("ocio_config", "")))
    size = rgb.size
    crop = spec.get("crop_mode", "full")
    if crop == "auto" and spec.get("mask_pattern"):
        support = read_mask(frame_path(spec["mask_pattern"], frame))
        if support.size != size:
            raise ValueError("Mask dimensions must match the source.")
    # Use the same geometry and temporal planner before an output folder is chosen.
    request = AlphaRequest.from_payload({
        "source_pattern": str(Path(path.anchor) / "rgb.%04d.png"), "output_dir": path.anchor,
        "first_frame": frame, "last_frame": frame, "crop_mode": crop,
        "roi": spec.get("roi") or [0, 0, *size], "context_padding": spec.get("context_padding", 128),
        "long_edge": spec.get("long_edge", 1920),
    })
    bounds = support.getbbox() if support is not None else None
    region = processing_region(request, size, bounds)
    content, canvas = request.working_sizes((region.width, region.height))
    if mode != "source":
        output = Shot.parse(spec).request.output_dir / f"alpha.{frame:04d}.exr"
        if not output.is_file():
            raise ValueError(f"Frame {frame} has not been rendered in this version yet.")
        alpha = read_matte(output)
        if alpha.size != size:
            raise ValueError("Rendered alpha dimensions do not match the source.")
        if mode == "alpha":
            rgb = alpha
        elif mode == "cutout":
            rgb = Image.composite(rgb, Image.new("RGB", size), alpha)
        elif mode == "rgba":
            rgb.putalpha(alpha)
        else:
            raise ValueError("Unknown preview mode.")
    playback = data.get("playback") is True
    rgb.thumbnail((768, 480) if playback else (1280, 800), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    # Keep alpha and paused previews lossless. The player caches compressed frames.
    if playback and rgb.mode == "RGB":
        rgb.save(buf, "JPEG", quality=90)
        mime = "image/jpeg"
    else:
        rgb.save(buf, "PNG", compress_level=1)
        mime = "image/png"
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii"), "mime": mime,
            "source_size": size, "processing_roi": [region.x0, region.y0, region.x1, region.y1],
            "content_size": content, "canvas": canvas, "empty_guide": crop == "auto" and not bounds}


class WebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, client: KyvenClient, port: int = 18789, *, journal: Path | None = None) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.client = client
        self.queue = BatchQueue(client, journal)
        self._viewer = threading.Lock()
        self._preview_transform = lru_cache(maxsize=1)(make_transform)
        self.token = secrets.token_urlsafe(32)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.url = f"{self.origin}/#{self.token}"

    def server_close(self) -> None:
        super().server_close()
        if hasattr(self, "queue"):
            self.queue.close()

    def dispatch(self, path: str, data: dict) -> dict:
        if path == "/api/init":
            return {"health": self.client.health(), "spaces": color_spaces(),
                    "project_supported": True,
                    "overnight_supported": self.queue.journal is not None,
                    "windows": WINDOW_PRESETS, "holds": FRAME_HOLDS,
                    "jobs": self.queue.list(include_specs=True)}
        if path == "/api/project/load":
            return load_project(data["root"])
        if path == "/api/project/save":
            return save_project(data["root"], data["project"], data["revision"])
        if path == "/api/colors":
            return {"spaces": color_spaces(data["config"])}
        if path == "/api/discover":
            return {"shots": discover(data["path"])}
        if path == "/api/preview":
            with self._viewer:
                # Reuse the OCIO processor during playback. Resolve external LUTs
                # afresh on a still request and independently for every render.
                if data.get("playback") is not True:
                    self._preview_transform.cache_clear()
                return preview(data, self._preview_transform)
        if path == "/api/workload":
            count, window = data["count"], data["window"]
            if (not all(type(v) is int for v in (count, window, data["hold"], data["overlap"]))
                    or window not in AlphaRequest.temporal_windows or data["hold"] not in FRAME_HOLDS
                    or data["overlap"] not in (25, 50)):
                raise ValueError("Check the sampling settings.")
            plan = temporal_workload(count, data["hold"], window, data["overlap"])
            return {"held": plan.held_frames, "padded": plan.padded_frames,
                    "windows": plan.windows, "frames_per_step": plan.frames_per_step}
        if path == "/api/submit":
            return {"jobs": self.queue.submit(data["shots"], data.get("action", "render"),
                                              overnight=data.get("overnight", False),
                                              stall_minutes=data.get("stall_minutes", 60))}
        if path == "/api/jobs":
            return {"jobs": self.queue.list()}
        if path == "/api/cancel":
            self.queue.cancel(data["id"])
            return {"ok": True}
        raise ValueError("Unknown request.")


class _Handler(BaseHTTPRequestHandler):
    server: WebServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, content: dict | bytes,
              mime: str = "application/json; charset=utf-8") -> None:
        body = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def _local(self) -> bool:
        return (self.headers.get("Host") == self.server.origin.removeprefix("http://")
                and self.headers.get("Origin", self.server.origin) == self.server.origin)

    def do_GET(self) -> None:
        if not self._local():
            self._send(403, {"error": "Local access only"})
        elif self.path == "/health":
            self._send(200, {"service": "kyven-alpha-web"})
        elif self.path in _FILES:
            filename, mime = _FILES[self.path]
            self._send(200, (_STATIC / filename).read_bytes(), mime)
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self) -> None:
        auth = self.headers.get("Authorization", "").encode()
        if not self._local() or not hmac.compare_digest(auth, f"Bearer {self.server.token}".encode()):
            self._send(403, {"error": "Run alpha-web.cmd to connect."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024**2 or self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON request of up to 1 MB.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object.")
            result = self.server.dispatch(self.path, data)
        except ProjectConflict as exc:
            self._send(409, {"error": str(exc)})
        except KyvenError as exc:
            self._send(400, {"error": describe_error(exc.to_dict())})
        except KyvenClientError as exc:
            self._send(503, {"error": str(exc)})
        except (TypeError, ValueError, OSError, KeyError, AttributeError, RuntimeError,
                OverflowError, Image.DecompressionBombError) as exc:
            self._send(400, {"error": str(exc)})
        else:
            self._send(200, result)
