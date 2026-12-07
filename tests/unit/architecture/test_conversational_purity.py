"""Architectural Purity Guard for Conversational Pragmatics (C5).

Enforces the Zero-Hardcoded-Words & Pure-HCIR invariants across the new
conversational dialogue runtime and offline corpus inducer:
- Zero hardcoded greetings, farewells, acknowledgments, emotion words, or canned replies.
- Zero external LLM imports (openai, anthropic, litellm, transformers).
- Zero direct sqlite3 / aiosqlite connections.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_GUARDED_MODULES: tuple[Path, ...] = (
    _ROOT / "hbllm" / "hcir" / "language" / "core" / "dialogue_state.py",
    _ROOT / "hbllm" / "hcir" / "language" / "core" / "pragmatic_dialogue.py",
    _ROOT / "plugins" / "hbllm_hf_trainer" / "dialogue_inducer.py",
)

_FORBIDDEN_LEXICAL_LITERALS: frozenset[str] = frozenset(
    {
        "hello",
        "hi there",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "how are you",
        "goodbye",
        "see you later",
        "thank you",
        "thanks",
        "you are welcome",
        "you're welcome",
        "nice to meet you",
        "sorry to hear",
        "doing well",
        "ආයුබෝවන්",
        "කොහොමද",
        "ස්තූතියි",
        "வணக்கம்",
        "நன்றி",
    }
)

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"openai", "anthropic", "litellm", "transformers", "sqlite3", "aiosqlite"}
)


@pytest.mark.parametrize("module_path", _GUARDED_MODULES, ids=lambda p: p.name)
def test_conversational_modules_have_zero_hardcoded_words_or_llms(module_path: Path) -> None:
    """Verify AST contains zero natural-language lexical literals, LLMs, or raw SQLite."""
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in _FORBIDDEN_IMPORTS, (
                    f"Forbidden import {alias.name!r} in {module_path.name}:{node.lineno}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in _FORBIDDEN_IMPORTS, (
                f"Forbidden import-from {node.module!r} in {module_path.name}:{node.lineno}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.strip().lower()
            for forbidden in _FORBIDDEN_LEXICAL_LITERALS:
                assert forbidden not in low, (
                    f"Hardcoded natural-language literal {forbidden!r} found in "
                    f"{module_path.name}:{node.lineno}: {node.value!r}"
                )
