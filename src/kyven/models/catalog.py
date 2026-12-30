"""Trusted, task-neutral model catalog."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.segment.providers.registry import ProviderRegistry


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    task: str
    display_name: str
    provider: str
    config: str
    filename: str
    source: str
    sha256: str
    size_bytes: int
    parameters_millions: float
    recommended_vram_mb: int
    supports_cpu: bool
    license: str
    license_url: str
    commercial_use: bool
    redistribution: bool
    download_type: str = "file"
    revision: str = ""
    allow_patterns: tuple[str, ...] = ()
    license_acceptance_required: bool = False
    runtime: str = ""
    retired: bool = False

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ModelSpec:
        normalized = dict(value)
        normalized["allow_patterns"] = tuple(normalized.get("allow_patterns", ()))
        return cls(**normalized)

    def path(self, models_dir: Path) -> Path:
        return models_dir / self.filename

    def snapshot(self, models_dir: Path, available_vram_mb: int | None = None) -> dict[str, Any]:
        path = self.path(models_dir)
        extra = {}
        size = self.size_bytes
        if self.download_type == "ltx_library":
            from kyven.ltx_alpha import assets, runtime
            source = assets.preferred_source(models_dir, self.model_id)
            precision = assets.selected_precision(models_dir, self.model_id)
            size = sum(w.size for w in assets.weights(self.model_id, precision).values())
            extra.update(download_type="ltx_library", library_folder=source, precision=precision,
                         models_dir=str(models_dir.resolve()))
            try:
                runtime.configuration(models_dir, model_id=self.model_id)
                installed = True
            except KyvenError:
                installed = False
        elif self.download_type == "verified_bundle":
            from kyven.generative_fill.assets import bundle_ready
            installed = bundle_ready(path, model_id=self.model_id)
        else:
            installed = (
                (path / "model_index.json").is_file()
                if self.download_type == "huggingface_snapshot"
                else path.is_file() and path.stat().st_size == self.size_bytes
                and cached_file_sha256(path) == self.sha256
            )
        return {
            **extra,
            "model_id": self.model_id,
            "task": self.task,
            "display_name": self.display_name,
            "provider": self.provider,
            "size_bytes": size,
            "parameters_millions": self.parameters_millions,
            "recommended_vram_mb": self.recommended_vram_mb,
            "supports_cpu": self.supports_cpu,
            "license": self.license,
            "license_url": self.license_url,
            "commercial_use": self.commercial_use,
            "redistribution": self.redistribution,
            "license_acceptance_required": self.license_acceptance_required,
            "runtime": self.runtime,
            "retired": self.retired,
            "installed": installed,
            "compatible": (
                None
                if available_vram_mb is None
                else available_vram_mb + 128 >= self.recommended_vram_mb
            ),
        }


class ModelCatalog:
    """Read model manifests and create lazy provider factories."""

    def __init__(self, specs: tuple[ModelSpec, ...]) -> None:
        self._specs = {spec.model_id: spec for spec in specs}

    @classmethod
    def builtin(cls) -> ModelCatalog:
        path = Path(__file__).parents[1] / "resources" / "models" / "catalog.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(tuple(ModelSpec.from_dict(item) for item in payload["models"]))

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._specs[model_id]
        except KeyError as exc:
            raise KyvenError(
                code=ErrorCode.MODEL_NOT_FOUND,
                message=f"Model is not present in the trusted catalog: {model_id}",
                suggested_action="List available Kyven models and choose one of them.",
            ) from exc

    def list(self, task: str | None = None, *, include_retired: bool = False) -> tuple[ModelSpec, ...]:
        return tuple(
            spec for spec in self._specs.values()
            if (task is None or spec.task == task) and (include_retired or not spec.retired)
        )

    def registry(self, models_dir: Path, device: str) -> ProviderRegistry:
        from kyven.inpaint.providers.big_lama import BigLamaProvider
        from kyven.inpaint.providers.lama import LamaOnnxProvider
        from kyven.refine.providers.background_matting import BackgroundMattingProvider
        from kyven.refine.providers.mematte import MEMatteProvider
        from kyven.refine.providers.vitmatte import VitMatteProvider
        from kyven.segment.providers.sam2 import Sam2Provider

        registry = ProviderRegistry()
        for spec in self.list("segment"):
            registry.register(
                spec.model_id,
                lambda spec=spec: Sam2Provider(
                    checkpoint=str(spec.path(models_dir)),
                    model_config=spec.config,
                    device=device,
                    expected_checksum=spec.sha256,
                    provider_id=spec.model_id,
                    display_name=spec.display_name,
                    hq=spec.provider == "hq-sam2",
                    minimum_vram_mb=spec.recommended_vram_mb,
                    license_url=spec.license_url,
                ),
            )
        resources = Path(__file__).parents[1] / "resources" / "models"
        for spec in self.list("edge_extend"):
            registry.register(spec.model_id, lambda spec=spec: BackgroundMattingProvider(
                spec.path(models_dir), spec.sha256, device,
            ))
        for spec in self.list("refine"):
            if spec.provider == "mematte":
                registry.register(
                    spec.model_id,
                    lambda spec=spec: MEMatteProvider(
                        checkpoint=str(spec.path(models_dir)),
                        device=device,
                        expected_checksum=spec.sha256,
                        provider_id=spec.model_id,
                        display_name=spec.display_name,
                        license_url=spec.license_url,
                        minimum_vram_mb=spec.recommended_vram_mb,
                        variant="base" if "vitb" in spec.model_id else "small",
                    ),
                )
                continue
            registry.register(
                spec.model_id,
                lambda spec=spec: VitMatteProvider(
                    checkpoint=str(spec.path(models_dir)),
                    config=str(resources / spec.config),
                    preprocessor_config=str(resources / "vitmatte-preprocessor.json"),
                    device=device,
                    expected_checksum=spec.sha256,
                    provider_id=spec.model_id,
                    display_name=spec.display_name,
                    license_url=spec.license_url,
                    minimum_vram_mb=spec.recommended_vram_mb,
                ),
            )
        for spec in self.list("inpaint"):
            if spec.provider == "big-lama-torchscript":
                registry.register(
                    spec.model_id,
                    lambda spec=spec: BigLamaProvider(
                        checkpoint=str(spec.path(models_dir)),
                        expected_checksum=spec.sha256,
                        device=device,
                    ),
                )
            else:
                registry.register(
                    spec.model_id,
                    lambda spec=spec: LamaOnnxProvider(
                        checkpoint=str(spec.path(models_dir)),
                        expected_checksum=spec.sha256,
                        device=device,
                    ),
                )
        # Optional runtime: registration does not launch a worker or load a DLL.
        from kyven.dlss.provider import ExternalDlssProvider

        registry.register("dlss-external", lambda: ExternalDlssProvider(device=device))
        from kyven.generative_fill.models import PROVIDER_ID
        from kyven.generative_fill.provider import KleinLanPaintProvider
        registry.register(PROVIDER_ID, lambda: KleinLanPaintProvider(models_dir, device=device))
        from kyven.generative_fill.anypaint_provider import MossAnyPaintProvider
        from kyven.generative_fill.models import ANYPAINT_PROVIDER_ID

        def anypaint_provider() -> MossAnyPaintProvider:
            return MossAnyPaintProvider(models_dir, device=device)

        registry.register(ANYPAINT_PROVIDER_ID, anypaint_provider,
                          available=lambda: anypaint_provider().is_installed())
        from kyven.generative_fill.models import MOSS_PROVIDER_ID
        from kyven.generative_fill.moss_provider import MossLanPaintProvider
        registry.register(MOSS_PROVIDER_ID, lambda: MossLanPaintProvider(models_dir, device=device))
        from kyven.generative_fill.base_provider import KleinBaseProvider
        from kyven.generative_fill.models import BASE_PROVIDER_ID
        registry.register(BASE_PROVIDER_ID, lambda: KleinBaseProvider(models_dir, device=device))
        from kyven.generative_fill.mage_provider import MageProvider
        from kyven.generative_fill.models import MAGE_PROVIDER_ID

        def mage_provider() -> MageProvider:
            return MageProvider(models_dir, device=device)

        registry.register(MAGE_PROVIDER_ID, mage_provider,
                          available=lambda: mage_provider().is_installed())
        from kyven.generative_fill.models import QWEN_PROVIDER_ID
        from kyven.generative_fill.qwen_provider import QwenImageProvider

        def qwen_provider() -> QwenImageProvider:
            return QwenImageProvider(models_dir, device=device)

        registry.register(QWEN_PROVIDER_ID, qwen_provider,
                          available=lambda: qwen_provider().is_installed())
        from kyven.ltx_alpha.provider import AlphaProvider
        from kyven.ltx_alpha.runtime import PROVIDER_ID as ALPHA_ID
        from kyven.ltx_alpha.runtime import directory as alpha_directory

        registry.register(ALPHA_ID, lambda: AlphaProvider(device),
                          available=lambda: (alpha_directory(models_dir) / "local.json").is_file())
        from kyven.ltx_alpha.runtime import CLEAN_ID, manifest
        from kyven.ltx_clean_plate.provider import CleanPlateProvider
        registry.register(CLEAN_ID, lambda: CleanPlateProvider(device),
                          available=lambda: manifest(models_dir, CLEAN_ID).is_file())
        return registry

    def download(
        self,
        model_id: str,
        models_dir: Path,
        progress: Callable[[int, int], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        spec = self.get(model_id)
        if spec.download_type == "ltx_library":
            from kyven.ltx_alpha import assets, runtime
            assets.install_bundle(models_dir, model_id, download_missing=True, cancelled=cancelled)
            return runtime.manifest(models_dir, model_id)
        models_dir.mkdir(parents=True, exist_ok=True)
        target = spec.path(models_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        if spec.download_type == "verified_bundle":
            from kyven.generative_fill.assets import download_bundle
            return download_bundle(target, progress, cancelled, model_id=spec.model_id)
        if spec.download_type == "huggingface_snapshot":
            return self._download_snapshot(spec, models_dir, target, progress, cancelled)
        if target.is_file() and self._sha256(target) == spec.sha256:
            return target
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}-", suffix=".download", dir=target.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            downloaded = 0
            with urllib.request.urlopen(spec.source, timeout=30) as response, temporary.open("wb") as stream:
                while True:
                    if cancelled is not None and cancelled():
                        raise KyvenError(ErrorCode.CANCELLED, f"Download cancelled: {model_id}")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, spec.size_bytes)
            if temporary.stat().st_size != spec.size_bytes:
                raise KyvenError(
                    code=ErrorCode.MODEL_NOT_FOUND,
                    message=f"Downloaded model size is invalid for {model_id}.",
                    suggested_action="Retry the download from the official source.",
                )
            checksum = self._sha256(temporary)
            if checksum != spec.sha256:
                raise KyvenError(
                    code=ErrorCode.MODEL_NOT_FOUND,
                    message=f"Downloaded model checksum is invalid for {model_id}.",
                    technical_detail=f"Expected {spec.sha256}, received {checksum}.",
                    suggested_action="Delete the download and retry from the official source.",
                )
            os.replace(temporary, target)
            return target
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _download_snapshot(
        spec: ModelSpec,
        models_dir: Path,
        target: Path,
        progress: Callable[[int, int], None] | None,
        cancelled: Callable[[], bool] | None,
    ) -> Path:
        if (target / "model_index.json").is_file():
            return target
        if cancelled is not None and cancelled():
            raise KyvenError(ErrorCode.CANCELLED, f"Download cancelled: {spec.model_id}")
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise KyvenError(
                ErrorCode.PROVIDER_UNAVAILABLE,
                "Hugging Face Hub support is not installed.",
                suggested_action="Run install.ps1 again before installing snapshot models.",
            ) from exc
        temporary = Path(tempfile.mkdtemp(prefix=f".{spec.filename}-", dir=models_dir))
        monitor_stop = threading.Event()

        def monitor_download() -> None:
            while not monitor_stop.wait(0.5):
                if progress is None:
                    continue
                try:
                    downloaded = sum(
                        path.stat().st_size for path in temporary.rglob("*") if path.is_file()
                    )
                    progress(min(downloaded, max(1, spec.size_bytes - 1)), spec.size_bytes)
                except OSError:
                    time.sleep(0.1)

        monitor = threading.Thread(
            target=monitor_download,
            name=f"kyven-download-progress-{spec.model_id}",
            daemon=True,
        )
        try:
            if progress is not None:
                progress(1, max(1, spec.size_bytes))
            monitor.start()
            snapshot_download(
                repo_id=spec.source.removeprefix("hf://"),
                revision=spec.revision or None,
                local_dir=temporary,
                allow_patterns=list(spec.allow_patterns) or None,
            )
            if not (temporary / "model_index.json").is_file():
                raise KyvenError(
                    ErrorCode.MODEL_NOT_FOUND,
                    f"The pinned model snapshot is incomplete: {spec.model_id}",
                )
            if cancelled is not None and cancelled():
                raise KyvenError(ErrorCode.CANCELLED, f"Download cancelled: {spec.model_id}")
            if target.exists():
                shutil.rmtree(target)
            os.replace(temporary, target)
            if progress is not None:
                progress(spec.size_bytes, spec.size_bytes)
            return target
        finally:
            monitor_stop.set()
            if monitor.is_alive():
                monitor.join(timeout=1.0)
            if temporary.exists():
                shutil.rmtree(temporary)

    def remove(self, model_id: str, models_dir: Path) -> bool:
        spec = self.get(model_id)
        if spec.download_type == "ltx_library":
            from kyven.ltx_alpha.runtime import manifest
            link = manifest(models_dir, model_id)
            present = link.exists()
            link.unlink(missing_ok=True)
            return present
        models_root = models_dir.resolve()
        target = spec.path(models_root).resolve()
        if models_root not in target.parents:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Model path is outside the models directory.")
        if not target.exists():
            return False
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return True

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
