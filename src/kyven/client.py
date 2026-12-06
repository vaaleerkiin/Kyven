"""Dependency-light client for the authenticated local Kyven server."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class KyvenClientError(RuntimeError):
    """A server or transport failure safe to display in host adapters."""


@dataclass(frozen=True, slots=True)
class KyvenClient:
    """Small stdlib-only HTTP client suitable for embedded host Python."""

    base_url: str
    token: str
    timeout_seconds: float = 10.0

    @classmethod
    def from_token_file(
        cls,
        token_file: Path,
        *,
        port: int = 8765,
        timeout_seconds: float = 10.0,
    ) -> KyvenClient:
        token = token_file.read_text(encoding="utf-8").strip()
        if not token:
            raise KyvenClientError(f"Kyven token file is empty: {token_file}")
        return cls(f"http://127.0.0.1:{port}", token, timeout_seconds)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        data = None
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise KyvenClientError(f"Kyven server returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise KyvenClientError(f"Could not communicate with Kyven server: {exc}") from exc

    def submit_dlss(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/dlss", payload)["job_id"])

    def submit_ltx_alpha(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/ltx-alpha", payload)["job_id"])

    def submit_ltx_clean_plate(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/ltx-clean-plate", payload)["job_id"])

    def submit_ltx_inpaint(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/ltx-inpaint", payload)["job_id"])

    def submit_minimax_inpaint(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/minimax-inpaint", payload)["job_id"])

    def submit_generative_fill(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/generative-fill", payload)["job_id"])

    def submit_prompt_enhance(self, payload: dict[str, Any]) -> str:
        return str(self._request("POST", "/v1/jobs/prompt-enhance", payload)["job_id"])

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/v1/health")

    def models(self) -> list[dict[str, Any]]:
        response = self._request("GET", "/v1/models")
        return list(response["models"])

    def start_model_download(self, model_id: str, *, source: str | None = None,
                             license_accepted: bool = False, download_missing: bool = False,
                             hf_token: str | None = None, precision: str | None = None) -> str:
        payload: dict[str, Any] = {"model_id": model_id}
        if source is not None:
            payload["source"] = source
        if license_accepted:
            payload["license_accepted"] = True
        if download_missing:
            payload["download_missing"] = True
        if hf_token:
            payload["hf_token"] = hf_token
        if precision is not None:
            payload["precision"] = precision
        response = self._request("POST", "/v1/models/download", payload)
        return str(response["operation_id"])

    def start_model_remove(self, model_id: str) -> str:
        response = self._request("POST", "/v1/models/remove", {"model_id": model_id})
        return str(response["operation_id"])

    def model_operation(self, operation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/model-operations/{operation_id}")

    def cancel_model_operation(self, operation_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/model-operations/{operation_id}/cancel", {})

    def submit_segment(self, payload: dict[str, Any]) -> str:
        response = self._request("POST", "/v1/jobs/segment", payload)
        return str(response["job_id"])

    def submit_video(self, payload: dict[str, Any]) -> str:
        response = self._request("POST", "/v1/jobs/segment-video", payload)
        return str(response["job_id"])

    def submit_refine(self, payload: dict[str, Any]) -> str:
        response = self._request("POST", "/v1/jobs/refine", payload)
        return str(response["job_id"])

    def submit_inpaint(self, payload: dict[str, Any]) -> str:
        response = self._request("POST", "/v1/jobs/inpaint", payload)
        return str(response["job_id"])

    def preview_trimap(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/preview/trimap",
            payload,
            timeout_seconds=60.0,
        )

    def preview_refine_tiles(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/preview/refine-tiles", payload, timeout_seconds=60.0)

    def preview_mask_postprocess(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/preview/mask-postprocess",
            payload,
            timeout_seconds=60.0,
        )

    def preview_confidence_trimap(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "POST", "/v1/preview/confidence-trimap", payload, timeout_seconds=60.0
        )

    def preview_inpaint_mask(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/preview/inpaint-mask",
            payload,
            timeout_seconds=60.0,
        )

    def preview_fill_context(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/preview/fill-context", payload, timeout_seconds=60.0)

    def job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/jobs/{job_id}")

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/jobs/{job_id}/cancel", {})

    def unload_all(self) -> dict[str, Any]:
        return self._request("POST", "/v1/providers/unload-all", {})

    def shutdown_server(self) -> dict[str, Any]:
        return self._request("POST", "/v1/server/shutdown", {})

    def wait(
        self,
        job_id: str,
        *,
        poll_seconds: float = 0.2,
        timeout_seconds: float = 600.0,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            job = self.job(job_id)
            if job["status"] in {"succeeded", "failed", "cancelled"}:
                return job
            time.sleep(poll_seconds)
        raise KyvenClientError(f"Timed out waiting for Kyven job {job_id}.")
