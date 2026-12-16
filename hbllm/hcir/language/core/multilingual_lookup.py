"""Shared SQLite-backed lookup resolution for Sinhala and Tamil lexicons."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

TEntry = TypeVar("TEntry")


def resolve_multilingual_lexicon_lookup(
    word: str,
    *,
    language: str,
    local_entries: Mapping[str, list[TEntry]],
    ontology_store: Any | None,
    pos_map: Mapping[str, Any],
    default_pos: Any,
    entry_factory: Callable[[str, Any, str], TEntry],
) -> list[TEntry]:
    """Resolve native/romanized/inflected tokens returning deduplicated multi-sense candidates."""
    key = word.strip()
    if not key:
        return []
    combined: list[TEntry] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add(entry: TEntry) -> None:
        ekey = (
            str(getattr(entry, "lemma", "")).lower(),
            str(getattr(entry, "pos", "")).lower(),
            str(getattr(entry, "semantic_predicate", "")).lower(),
        )
        if ekey not in seen_keys:
            seen_keys.add(ekey)
            combined.append(entry)

    local = local_entries.get(key)
    if local:
        for e in local:
            _add(e)
    if ontology_store is None:
        return combined

    candidates = [key]
    if key.isascii() and hasattr(ontology_store, "transliterate_romanized"):
        candidates.extend(ontology_store.transliterate_romanized(key, language=language, limit=2))

    for cand in candidates:
        cand_local = local_entries.get(cand)
        if cand_local:
            for e in cand_local:
                _add(e)
        stored = ontology_store.lookup(cand, language=language)
        if not stored and hasattr(ontology_store, "lemmatize_surface"):
            for lemma, _ in ontology_store.lemmatize_surface(cand, language=language):
                stored = ontology_store.lookup(lemma, language=language)
                if stored:
                    break
        if stored:
            for s in stored:
                aligned = (
                    ontology_store.align_to_english(s.lemma, language=language)
                    if hasattr(ontology_store, "align_to_english")
                    else None
                )
                pos_val = pos_map.get(str(getattr(s, "pos", "")).lower(), default_pos)
                _add(entry_factory(s.lemma, pos_val, aligned or s.lemma))
        elif hasattr(ontology_store, "align_to_english"):
            aligned = ontology_store.align_to_english(cand, language=language)
            if aligned:
                _add(entry_factory(cand, default_pos, aligned))
    return combined
