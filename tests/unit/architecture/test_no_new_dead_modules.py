"""Ratchet: no new dead modules under hbllm/hcir.

Fails if a Python module under ``hbllm/hcir`` has zero importers anywhere in
``hbllm/``, ``plugins/``, ``benchmarks/``, or ``tests/``.  The allowlist below
captures the modules already known to be dead at the time of the audit; they
await a deletion decision and must not grow.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SEARCH_ROOTS = ("hbllm", "plugins", "benchmarks", "tests")

# Known-dead modules (await deletion decision — do not add new entries).
KNOWN_DEAD: frozenset[str] = frozenset(
    {
        "hbllm.hcir.reasoning.contradiction_detector",
        "hbllm.hcir.reasoning.belief_store",
        "hbllm.hcir.reasoning.reality_graph",
        "hbllm.hcir.reasoning.source_verifier",
        "hbllm.hcir.reasoning.evidence",
        "hbllm.hcir.reasoning.context_window",
        "hbllm.hcir.world.counterfactual_simulation",
        "hbllm.hcir.world.prediction_lifecycle",
        "hbllm.hcir.world.symbolic_constraints",
        # Additionally found dead at ratchet time; same deletion-decision status.
        "hbllm.hcir.grounding.concepts.bridge",
        # Re-export shim retained for the Phase-11 prediction API; last
        # importer removed when the stale integration test was updated.
        "hbllm.hcir.world.prediction_types",
    }
)

_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([\w.]+)\s+import\s+([^\n()]+|\([^)]*\))|import\s+([^\n]+))",
    re.MULTILINE,
)


def _module_name(path: Path) -> str:
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = [p for p in rel.parts if p != "__init__"]
    return ".".join(parts)


def _resolve_relative(py: Path, src: str) -> str:
    """Resolve a possibly-relative ``from`` target against the file's package."""
    if not src.startswith("."):
        return src
    rel = py.relative_to(REPO_ROOT).parent
    pkg_parts = list(rel.parts)
    dots = len(src) - len(src.lstrip("."))
    if dots > 1:
        pkg_parts = pkg_parts[: -(dots - 1)] if dots - 1 <= len(pkg_parts) else []
    tail = src.lstrip(".")
    return ".".join(pkg_parts + ([tail] if tail else []))


def _imported_modules() -> set[str]:
    imported: set[str] = set()
    for root in SEARCH_ROOTS:
        root_path = REPO_ROOT / root
        if not root_path.exists():
            continue
        for py in root_path.rglob("*.py"):
            if "__pycache__" in py.parts:
                continue
            try:
                text = py.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in _IMPORT_RE.finditer(text):
                if m.group(1):  # from X import a, b
                    src = _resolve_relative(py, m.group(1))
                    imported.add(src)
                    names = (m.group(2) or "").replace("(", " ").replace(")", " ")
                    for piece in names.split(","):
                        piece = piece.strip().split(" ")[0]
                        if piece:
                            imported.add(f"{src}.{piece}")
                else:
                    for piece in (m.group(3) or "").split(","):
                        piece = piece.strip().split(" ")[0]
                        if piece:
                            imported.add(piece)
    return imported


def test_no_new_dead_modules() -> None:
    imported = _imported_modules()
    hcir_dir = REPO_ROOT / "hbllm" / "hcir"
    dead: list[str] = []
    for py in hcir_dir.rglob("*.py"):
        if "__pycache__" in py.parts or py.name == "__init__.py":
            continue
        mod = _module_name(py)
        # A module counts as imported if any import statement references it
        # directly or as a parent package of an imported symbol.
        if not any(imp == mod or imp.startswith(mod + ".") for imp in imported):
            dead.append(mod)
    unexpected = sorted(set(dead) - KNOWN_DEAD)
    assert not unexpected, (
        "New dead modules under hbllm/hcir with zero importers "
        "(wire them in, move them to plugins/, or get a deletion decision): "
        + ", ".join(unexpected)
    )
