"""
Tenant Bridge — Lazy-import bridge between network and security layers.

Provides a helper that bus dispatch implementations call to restore
TenantContext from Message fields without hard-coupling the network
package to the security package.

If the security package is not available (e.g., minimal install),
the helper gracefully falls back to a no-op context manager.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator


@contextmanager
def restore_tenant_ctx(message: Any, *, strict: bool | None = None) -> Generator[None, None, None]:
    """
    Restore ambient TenantContext from a Message during handler dispatch.

    Lazy-imports ``restore_tenant_context`` from the security package.
    Falls back to a no-op if the security package is unavailable (unless ``strict``
    is enabled via argument or ``HBLLM_STRICT_TENANT_BRIDGE=1``). Handler
    ``ImportError``s propagate cleanly without entering a second ``yield``.
    """
    enforce_strict = (
        strict
        if strict is not None
        else os.getenv("HBLLM_STRICT_TENANT_BRIDGE", "").strip().lower() in {"1", "true", "yes"}
    )
    restore_fn: Any = None
    try:
        from hbllm.security.tenant_interceptor import restore_tenant_context as _restore_fn

        restore_fn = _restore_fn
    except ImportError:
        if enforce_strict:
            raise

    if restore_fn is None:
        yield
        return

    with restore_fn(message):
        yield
