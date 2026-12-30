"""Lazy provider registry that avoids loading disabled models."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from kyven.errors import ErrorCode, KyvenError

ProviderFactory = Callable[[], Any]


@dataclass(frozen=True, slots=True)
class _Registration:
    factory: ProviderFactory
    available: Callable[[], bool] | None


class ProviderRegistry:
    """Register factories without constructing model providers."""

    def __init__(self) -> None:
        self._registrations: dict[str, _Registration] = {}
        self._instances: dict[str, Any] = {}
        self._updating: set[str] = set()
        self._lock = threading.RLock()

    def _check_ready(self, provider_id: str) -> None:
        if provider_id in self._updating:
            raise KyvenError(
                ErrorCode.PROVIDER_UNAVAILABLE, f"Model files are being updated: {provider_id}",
                recoverable=True, suggested_action="Wait for Model Manager to finish, then retry.",
            )

    @contextmanager
    def updating(self, provider_id: str) -> Iterator[None]:
        """Stop new activations before queuing unload. Never hold the lock across queue waits or I/O."""
        with self._lock:
            self._check_ready(provider_id)
            self._updating.add(provider_id)
        try:
            yield
        finally:
            with self._lock:
                self._updating.remove(provider_id)

    def register(self, provider_id: str, factory: ProviderFactory, *,
                 available: Callable[[], bool] | None = None) -> None:
        """Register a factory and an optional installation check for provider selection."""

        self._registrations[provider_id] = _Registration(factory, available)

    def is_available(self, provider_id: str) -> bool:
        """Check whether an optional provider can be selected without evicting the active one."""
        with self._lock:
            if provider_id in self._updating:
                return False
        registration = self._registrations.get(provider_id)
        return registration is not None and (
            registration.available is None or registration.available()
        )

    def _create(self, provider_id: str) -> Any:
        if provider_id not in self._registrations:
            raise KyvenError(
                code=ErrorCode.PROVIDER_UNAVAILABLE,
                message=f"Model provider is not available: {provider_id}",
                recoverable=True,
                suggested_action="List installed providers and select an available one.",
            )
        return self._registrations[provider_id].factory()

    def capabilities(self, provider_id: str) -> Any:
        """Read model identity without changing which providers are resident."""
        with self._lock:
            self._check_ready(provider_id)
            provider = self._instances.get(provider_id)
        if provider is None:
            provider = self._create(provider_id)
        return provider.capabilities

    def get(self, provider_id: str) -> Any:
        """Construct a provider only when it is first selected."""
        with self._lock:
            self._check_ready(provider_id)
            if provider_id not in self._instances:
                self._instances[provider_id] = self._create(provider_id)
            return self._instances[provider_id]

    def activate(self, provider_id: str) -> Any:
        """Keep only the selected provider resident before returning it."""

        with self._lock:
            self._check_ready(provider_id)
        for loaded_id in self.loaded_ids:
            if loaded_id != provider_id:
                self.unload(loaded_id)
        return self.get(provider_id)

    def unload(self, provider_id: str) -> None:
        """Unload and forget one constructed provider."""

        with self._lock:
            provider = self._instances.pop(provider_id, None)
        if provider is not None:
            provider.unload()

    def unload_all(self) -> None:
        """Unload every constructed provider."""

        for provider_id in self.loaded_ids:
            self.unload(provider_id)

    @property
    def registered_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._registrations))

    @property
    def loaded_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._instances))


def default_registry(
    *,
    checkpoint: str,
    model_config: str,
    device: str = "auto",
    expected_checksum: str | None = None,
) -> ProviderRegistry:
    """Create the built-in registry without importing or loading SAM 2."""

    from kyven.segment.providers.sam2 import Sam2Provider

    registry = ProviderRegistry()
    registry.register(
        "sam2",
        lambda: Sam2Provider(
            checkpoint=checkpoint,
            model_config=model_config,
            device=device,
            expected_checksum=expected_checksum,
        ),
    )
    return registry
