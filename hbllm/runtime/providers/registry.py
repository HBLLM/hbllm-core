"""Provider Registry — runtime discovery and lifecycle management.

Queries by CAPABILITY, not model name::

    registry.find_capability("transcribe_speech")  # → [WhisperProvider]
    registry.find_capability("visual_question_answering")  # → [VLMProvider]
    registry.find_by_modality("audio")  # → [WhisperProvider, YAMNetProvider]

The registry is the central index for all perception, cognition,
and action providers.  It enables the Cognitive Budget Engine to
select the best available cognitive capability without hardcoding
model names.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from hbllm.runtime.providers.capability import ProviderCapability

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """Thread-safe runtime discovery and atomic index management for all providers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._revision: int = 0
        self._providers: dict[str, Any] = {}
        self._capabilities: dict[str, ProviderCapability] = {}

        # Indexes for fast lookup (rebuilt/maintained atomically under _lock)
        self._by_capability: dict[str, list[str]] = {}
        self._by_modality: dict[str, list[str]] = {}
        self._by_type: dict[str, list[str]] = {}

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def _add_index_locked(self, pid: str, capability: ProviderCapability) -> None:
        for cap in dict.fromkeys(capability.capabilities):
            lst = self._by_capability.setdefault(cap, [])
            if pid not in lst:
                lst.append(pid)
        for mod in dict.fromkeys(capability.modalities):
            lst = self._by_modality.setdefault(mod, [])
            if pid not in lst:
                lst.append(pid)
        ptype_lst = self._by_type.setdefault(capability.provider_type, [])
        if pid not in ptype_lst:
            ptype_lst.append(pid)

    def _remove_index_locked(self, pid: str, capability: ProviderCapability) -> None:
        for cap in capability.capabilities:
            if cap in self._by_capability:
                self._by_capability[cap] = [p for p in self._by_capability[cap] if p != pid]
                if not self._by_capability[cap]:
                    del self._by_capability[cap]
        for mod in capability.modalities:
            if mod in self._by_modality:
                self._by_modality[mod] = [p for p in self._by_modality[mod] if p != pid]
                if not self._by_modality[mod]:
                    del self._by_modality[mod]
        ptype = capability.provider_type
        if ptype in self._by_type:
            self._by_type[ptype] = [p for p in self._by_type[ptype] if p != pid]
            if not self._by_type[ptype]:
                del self._by_type[ptype]

    # ── Registration ─────────────────────────────────────────────────────

    def register(
        self,
        provider: Any,
        capability: ProviderCapability,
    ) -> None:
        """Register a provider with a validated immutable capability snapshot."""
        snapshot = ProviderCapability.model_validate(capability.model_dump())
        pid = snapshot.provider_id
        with self._lock:
            if pid in self._providers:
                raise ValueError(
                    f"Provider '{pid}' is already registered. Unregister it first to replace."
                )
            self._providers[pid] = provider
            self._capabilities[pid] = snapshot
            self._add_index_locked(pid, snapshot)
            self._revision += 1

        logger.info(
            "Registered provider '%s' (type=%s, capabilities=%s, modalities=%s)",
            pid,
            snapshot.provider_type,
            snapshot.capabilities,
            snapshot.modalities,
        )

    def replace(self, provider: Any, capability: ProviderCapability) -> None:
        """Atomically register or replace an existing provider and reindex."""
        snapshot = ProviderCapability.model_validate(capability.model_dump())
        pid = snapshot.provider_id
        with self._lock:
            old_cap = self._capabilities.get(pid)
            if old_cap is not None:
                self._remove_index_locked(pid, old_cap)
            self._providers[pid] = provider
            self._capabilities[pid] = snapshot
            self._add_index_locked(pid, snapshot)
            self._revision += 1

    def unregister(self, provider_id: str) -> None:
        """Remove a provider from the registry atomically."""
        with self._lock:
            if provider_id not in self._providers:
                raise KeyError(f"Provider '{provider_id}' is not registered.")
            capability = self._capabilities[provider_id]
            self._remove_index_locked(provider_id, capability)
            del self._providers[provider_id]
            del self._capabilities[provider_id]
            self._revision += 1

        logger.info("Unregistered provider '%s'", provider_id)

    # ── Discovery ────────────────────────────────────────────────────────

    def find_capability(self, capability: str) -> list[Any]:
        with self._lock:
            pids = list(self._by_capability.get(capability, ()))
            return [self._providers[pid] for pid in pids if pid in self._providers]

    def find_entries_by_capability(
        self, capability: str
    ) -> list[tuple[str, Any, ProviderCapability]]:
        """Return `(provider_id, provider, capability)` triples in registration order."""
        with self._lock:
            pids = list(self._by_capability.get(capability, ()))
            return [
                (pid, self._providers[pid], self._capabilities[pid])
                for pid in pids
                if pid in self._providers and pid in self._capabilities
            ]

    def find_entries_by_type(self, provider_type: str) -> list[tuple[str, Any, ProviderCapability]]:
        """Return `(provider_id, provider, capability)` triples for a provider_type."""
        with self._lock:
            pids = list(self._by_type.get(provider_type, ()))
            return [
                (pid, self._providers[pid], self._capabilities[pid])
                for pid in pids
                if pid in self._providers and pid in self._capabilities
            ]

    def find_by_modality(self, modality: str) -> list[Any]:
        with self._lock:
            pids = list(self._by_modality.get(modality, ()))
            return [self._providers[pid] for pid in pids if pid in self._providers]

    def find_by_type(self, provider_type: str) -> list[Any]:
        with self._lock:
            pids = list(self._by_type.get(provider_type, ()))
            return [self._providers[pid] for pid in pids if pid in self._providers]

    def get_provider(self, provider_id: str) -> Any:
        with self._lock:
            if provider_id not in self._providers:
                raise KeyError(f"Provider '{provider_id}' is not registered.")
            return self._providers[provider_id]

    def get_capability(self, provider_id: str) -> ProviderCapability:
        with self._lock:
            if provider_id not in self._capabilities:
                raise KeyError(f"Provider '{provider_id}' is not registered.")
            return self._capabilities[provider_id]

    # ── Queries ──────────────────────────────────────────────────────────

    def is_available(self, capability: str) -> bool:
        with self._lock:
            return bool(self._by_capability.get(capability))

    def all_capabilities(self) -> list[ProviderCapability]:
        with self._lock:
            return list(self._capabilities.values())

    def all_provider_ids(self) -> list[str]:
        with self._lock:
            return list(self._providers.keys())

    @property
    def provider_count(self) -> int:
        with self._lock:
            return len(self._providers)

    def find_best_for(
        self,
        capability: str,
        *,
        prefer_low_latency: bool = False,
        prefer_high_quality: bool = False,
        require_local: bool = False,
    ) -> Any | None:
        """Find the best provider for a capability honoring locality, joint tradeoffs, and risk/cost tie-breaks."""
        with self._lock:
            pids = list(self._by_capability.get(capability, ()))
            if not pids:
                return None
            candidates: list[tuple[str, ProviderCapability]] = [
                (pid, self._capabilities[pid])
                for pid in pids
                if pid in self._capabilities and pid in self._providers
            ]
            if require_local:
                candidates = [(pid, cap) for pid, cap in candidates if not cap.requires_network]
            if not candidates:
                return None

            latency_order = {"very_low": 0, "low": 1, "medium": 2, "high": 3, "variable": 4}
            quality_order = {"very_high": 0, "high": 1, "medium": 2, "low": 3}
            risk_order = {"none": 0, "low": 1, "medium": 2, "high": 3}

            def sort_key(item: tuple[str, ProviderCapability]) -> tuple[Any, ...]:
                pid, cap = item
                lat = latency_order.get(cap.latency_profile, 2)
                qual = quality_order.get(cap.quality_profile, 2)
                risk = risk_order.get(cap.risk_profile, 1)
                tie = (risk, cap.monetary_cost, cap.energy_cost, pid)
                if prefer_low_latency and prefer_high_quality:
                    return (lat + qual, lat, qual, *tie)
                if prefer_low_latency:
                    return (lat, qual, *tie)
                if prefer_high_quality:
                    return (qual, lat, *tie)
                return (lat + qual, 0, *tie)

            candidates.sort(key=sort_key)
            best_pid = candidates[0][0]
            return self._providers[best_pid]
