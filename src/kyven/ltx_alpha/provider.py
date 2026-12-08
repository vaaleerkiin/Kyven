"""Isolated CUDA inference, scheduled by the shared Kyven GPU queue."""
from __future__ import annotations

import json
import subprocess
from collections import deque
from pathlib import Path

from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.runtime import (
    LICENSE_NAME,
    LICENSE_URL,
    PROVIDER_ID,
    worker_command,
    worker_environment,
)
from kyven.segment.models import ExecutionProfile, ProviderCapabilities

WORKER = Path(__file__).with_name("worker.py")


class AlphaProvider:
    worker = None
    task_name = "Alpha Gen"
    capabilities = ProviderCapabilities(
        PROVIDER_ID, "LTX 2.5 Alpha Gen (Beta)", "1", "LTX-2.5", "22B distilled + Alpha Gen 0.9",
        "local-sha256", LICENSE_NAME, LICENSE_URL, False, False, False, 8_000,
        (ExecutionProfile.BALANCED,),
    )

    def __init__(self, device: str) -> None:
        self.device = device

    def unload(self) -> None:
        """Each invocation owns its worker and releases it before returning."""

    def generate(self, python: str, job: dict, cancellation: CancellationToken) -> dict:
        if self.device == "cpu":
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, f"LTX {self.task_name} requires CUDA.",
                             recoverable=True, suggested_action="Start Kyven Server with auto or cuda.")
        scratch = Path(job["scratch"])
        request = scratch / "job.json"
        request.write_text(json.dumps(job), encoding="utf-8")
        log = scratch / "worker.log"
        cache = scratch.parent / "worker-cache"
        env = worker_environment(cache, job.get("temporal_overlap", 0.5))
        env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch),
                   TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"))
        command = worker_command(python, job.get("bytecode"))
        cancellation.raise_if_cancelled()
        tail: deque[str] = deque(maxlen=10)
        metrics = {}
        with log.open("wb") as writer, log.open("r", encoding="utf-8", errors="replace") as reader:
            process = subprocess.Popen(
                [*command, str(self.worker or WORKER), str(request)],
                cwd=scratch, env=env, stdin=subprocess.DEVNULL, stdout=writer,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                while True:
                    cancellation.raise_if_cancelled()
                    finished = process.poll() is not None
                    while True:
                        position = reader.tell()
                        line = reader.readline()
                        if not line:
                            break
                        if not finished and not line.endswith("\n"):
                            reader.seek(position)
                            break
                        if line.startswith("KYVEN "):
                            event = json.loads(line[6:])
                            if "progress" in event:
                                cancellation.report_progress(event["progress"], event["message"])
                            if "peak_torch_vram_mb" in event:
                                metrics["peak_torch_vram_mb"] = event["peak_torch_vram_mb"]
                        elif line.strip():
                            tail.append(line.strip()[-900:])
                    if finished:
                        break
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        if process.returncode:
            detail = "\n".join(tail)
            oom = any(word in detail.lower() for word in ("out of memory", "outofmemory",
                                                         "paging file", "allocate memory"))
            raise KyvenError(
                ErrorCode.INFERENCE_FAILED,
                f"LTX {self.task_name} ran out of memory." if oom else f"The local {self.task_name} worker failed.",
                detail or f"Worker exit code {process.returncode}", True,
                "Reduce Working Long Edge or Temporal Window and retry." if oom
                else "Check the linked runtime, CUDA and the worker error details.",
            )
        return metrics
