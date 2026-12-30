"""Small Python 3.7-compatible client embedded with the Nuke adapter."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class NukeKyvenClientError(RuntimeError):
    pass


class NukeKyvenClient:
    def __init__(self, base_url, token, timeout_seconds=10.0):
        self.base_url = base_url
        self.token = token
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_token_file(cls, token_file, port=8765, timeout_seconds=10.0):
        token = token_file.read_text(encoding="utf-8").strip()
        if not token:
            raise NukeKyvenClientError(f"Kyven token file is empty: {token_file}")
        return cls(f"http://127.0.0.1:{port}", token, timeout_seconds)

    def _request(self, method, path, payload=None, timeout_seconds=None):
        data = None
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
            # ensure_server can return a client configured for a one-second health
            # probe. The job POST checks source revisions before returning an ID.
            # Allow for SMB recovery here. Never replay a possibly accepted POST.
            if method == "POST" and path.startswith("/v1/jobs/") and not path.endswith("/cancel"):
                timeout = max(timeout, 60.0)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise NukeKyvenClientError(
                f"Kyven server returned HTTP {exc.code}: {detail}"
            )
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise NukeKyvenClientError(f"Could not communicate with Kyven server: {exc}")

    def submit_dlss(self, payload):
        return str(self._request("POST", "/v1/jobs/dlss", payload)["job_id"])

    def submit_ltx_alpha(self, payload):
        return str(self._request("POST", "/v1/jobs/ltx-alpha", payload)["job_id"])

    def submit_ltx_clean_plate(self, payload):
        return str(self._request("POST", "/v1/jobs/ltx-clean-plate", payload)["job_id"])

    def health(self):
        return self._request("GET", "/v1/health")

    def models(self):
        # A fresh server validates its installed runtimes on the first catalog read.
        return list(self._request("GET", "/v1/models", timeout_seconds=max(30.0, self.timeout_seconds))["models"])

    def start_model_download(self, model_id, source=None, license_accepted=False, download_missing=False, hf_token=None,
                             precision=None):
        payload = {"model_id": model_id}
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

    def start_model_remove(self, model_id):
        response = self._request("POST", "/v1/models/remove", {"model_id": model_id})
        return str(response["operation_id"])

    def model_operation(self, operation_id):
        return self._request("GET", f"/v1/model-operations/{operation_id}")

    def cancel_model_operation(self, operation_id):
        return self._request("POST", f"/v1/model-operations/{operation_id}/cancel", {})

    def submit_segment(self, payload):
        return str(self._request("POST", "/v1/jobs/segment", payload)["job_id"])

    def submit_video(self, payload):
        return str(self._request("POST", "/v1/jobs/segment-video", payload)["job_id"])

    def submit_edge_extend(self, payload):
        return str(self._request("POST", "/v1/jobs/edge-extend", payload)["job_id"])

    def submit_refine(self, payload):
        return str(self._request("POST", "/v1/jobs/refine", payload)["job_id"])

    def submit_inpaint(self, payload):
        return str(self._request("POST", "/v1/jobs/inpaint", payload)["job_id"])

    def submit_generative_fill(self, payload):
        return str(self._request("POST", "/v1/jobs/generative-fill", payload)["job_id"])

    def submit_prompt_enhance(self, payload):
        return str(self._request("POST", "/v1/jobs/prompt-enhance", payload)["job_id"])

    def preview_trimap(self, payload):
        return self._request("POST", "/v1/preview/trimap", payload, timeout_seconds=60.0)

    def preview_refine_tiles(self, payload):
        return self._request("POST", "/v1/preview/refine-tiles", payload, timeout_seconds=60.0)

    def preview_mask_postprocess(self, payload):
        return self._request(
            "POST",
            "/v1/preview/mask-postprocess",
            payload,
            timeout_seconds=60.0,
        )

    def preview_confidence_trimap(self, payload):
        return self._request(
            "POST", "/v1/preview/confidence-trimap", payload, timeout_seconds=60.0
        )

    def preview_inpaint_mask(self, payload):
        return self._request("POST", "/v1/preview/inpaint-mask", payload, timeout_seconds=60.0)

    def preview_fill_context(self, payload):
        return self._request("POST", "/v1/preview/fill-context", payload, timeout_seconds=60.0)

    def job(self, job_id):
        return self._request("GET", f"/v1/jobs/{job_id}", timeout_seconds=30.0)

    def cancel(self, job_id):
        return self._request("POST", f"/v1/jobs/{job_id}/cancel", {})

    def unload_all(self):
        return self._request("POST", "/v1/providers/unload-all", {})

    def shutdown_server(self):
        return self._request("POST", "/v1/server/shutdown", {})

    def wait(
        self,
        job_id,
        poll_seconds=0.2,
        timeout_seconds=600.0,
        cancel_requested=None,
        progress_callback=None,
    ):
        # When the backend owns the execution timeout, waiting in its queue
        # must not consume that budget. Still bound a continuous loss of contact.
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        last_contact = time.monotonic()
        last_error = None
        cancellation_sent = False
        while deadline is None or time.monotonic() < deadline:
            if cancel_requested is not None and cancel_requested() and not cancellation_sent:
                self.cancel(job_id)
                cancellation_sent = True
            try:
                job = self.job(job_id)
                last_contact = time.monotonic()
                last_error = None
            except NukeKyvenClientError as exc:
                last_error = exc
                if deadline is None and time.monotonic() - last_contact > 120.0:
                    break
                time.sleep(poll_seconds)
                continue
            if progress_callback is not None:
                progress_callback(job)
            if job["status"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(poll_seconds)
        detail = f" Last connection error: {last_error}" if last_error else ""
        raise NukeKyvenClientError(f"Timed out waiting for Kyven job {job_id}.{detail}")
