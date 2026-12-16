"""Explicit per-turn context for tenant, speaker, session, and principal scoping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TurnContext:
    """Immutable conversational turn identity used to isolate discourse state."""

    tenant_id: str = "default"
    speaker_id: str = "human"
    session_id: str = "default"
    language: str = "en"
    principal: Any | None = None

    def scope_key(self) -> tuple[str, str, str]:
        """Return canonical `(tenant_id, speaker_id, session_id)` key."""
        return (
            (self.tenant_id or "default").strip() or "default",
            (self.speaker_id or "human").strip() or "human",
            (self.session_id or "default").strip() or "default",
        )
