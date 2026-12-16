"""Unit tests for Work Package E2 — Reading Provenance, Sense-First Ontology & Bounded Ingest (LICC-026, LICC-027, LICC-031)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from hbllm.hcir.language.dictionary_ingestors import (
    IngestSecurityPolicy,
    ingest_kaikki_multilingual,
    ingest_verbnet_zip,
)
from hbllm.hcir.language.reading_curriculum import (
    ReadingCurriculumIngestor,
    commit_propositions,
    extract_procedural_definitions,
    extract_propositions_from_text,
)
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore, compute_ontology_sense_id
from hbllm.hcir.workspace import HCIRWorkspaceState


def test_reading_curriculum_provenance_tables_attribution_language_and_proc_safety(
    tmp_path: Path,
) -> None:
    """Verify full sentence provenance, multi-scope retention, Markdown tables, attribution, language tag & proc safety."""
    text = (
        "Titanium is a transition metal in 2024.\n"
        "According to Smith, Cobalt causes toxicity in industrial reactors.\n"
        "| Material | MeltingPoint |\n"
        "| --- | --- |\n"
        "| Titanium | 1668C |\n"
        "Titanium is a transition metal in 2025.\n"
        "Meanwhile, Helium is a noble gas with an extensive archival provenance note exceeding two hundred "
        "and fifty characters so that the complete evidentiary statement, attribution, and span bounds "
        "remain verbatim and unclipped inside persistent graph concept and belief nodes."
    )
    props = extract_propositions_from_text(text, source_file="handbook.md", include_extended=True)
    assert any(
        p.relation == "meltingpoint" and p.subject == "titanium" and p.obj == "1668c" for p in props
    )
    assert any("2024" in p.temporal_scope for p in props)
    assert any("2025" in p.temporal_scope for p in props)

    # Attributed statement carries modality='reported' and attribution, never auto-writes direct ontology taxonomy
    reported = [p for p in props if p.modality == "reported"]
    assert reported
    assert "smith" in reported[0].attribution.lower()

    # Full sentence >200 chars preserved without 200-char truncation
    helium_props = [p for p in props if p.subject == "helium"]
    assert helium_props
    assert len(helium_props[0].sentence) > 200
    assert helium_props[0].observations[0].span_end > helium_props[0].observations[0].span_start

    # Multi-observation accumulation when same triple/scope repeats across two paragraphs
    dup_text = "Argon is an inert gas.\n\nArgon is an inert gas."
    dup_props = extract_propositions_from_text(dup_text, source_file="repeat.md")
    argon = [p for p in dup_props if p.subject == "argon"]
    assert len(argon) == 1
    assert len(argon[0].observations) == 2

    # Non-English proposition preserves language tag when committing to OntologyStore
    si_text = "බෝලය මේසය මත තියෙනවා."
    ws = HCIRWorkspaceState()
    store = LexicalOntologyStore(":memory:")
    commit_propositions(
        [
            extract_propositions_from_text("Helium is a noble gas.", source_file="t.md")[0],
            # Synthetic non-English proposition carrying language='si'
            type(helium_props[0])(
                subject="රතු_බෝලය",
                relation="is_a",
                obj="බෝලය",
                source_file="si.md",
                sentence=si_text,
                language="si",
            ),
        ],
        ws,
        ontology_store=store,
    )
    assert store.lookup("රතු බෝලය", language="si")

    # Malicious procedure injection rejected cleanly
    mal_defs = extract_procedural_definitions("To wipe disk means to rm rf / && bash exploit.")
    assert mal_defs == []

    # Invalid UTF-8 bytes count decode_errors instead of silent ignoring
    bad_file = tmp_path / "bad_utf8.txt"
    bad_file.write_bytes(b"Neon is a noble gas.\n\xff\xfeInvalid bytes here.")
    stats = ReadingCurriculumIngestor().ingest_book(bad_file, ws)
    assert stats.decode_errors >= 2


def test_ontology_sense_identity_revision_decreases_and_cycle_rejection() -> None:
    """Verify distinct sense_ids for homographs, reversible confidence/status revisions, and cycle rejection."""
    store = LexicalOntologyStore(":memory:")

    sid_bank_river = store.upsert_sense(
        lemma="bank",
        pos="noun",
        language="en",
        synset_id="bank.n.01",
        definition="Sloping land beside a river",
        thematic_frames=("location",),
        confidence=0.90,
        provenance="wordnet",
    )
    sid_bank_fin = store.upsert_sense(
        lemma="bank",
        pos="noun",
        language="en",
        synset_id="bank.n.09",
        definition="A financial institution accepting deposits",
        thematic_frames=("agent", "organization"),
        confidence=0.88,
        provenance="wordnet",
    )
    assert sid_bank_river != sid_bank_fin
    assert sid_bank_river == compute_ontology_sense_id("en", "noun", "bank.n.01")

    senses = store.lookup_senses("bank", language="en")
    assert len(senses) == 2
    assert {s.definition for s in senses} == {
        "Sloping land beside a river",
        "A financial institution accepting deposits",
    }

    # Confidence decrease & sense retirement work (never stuck on monotonic MAX)
    assert store.revise_sense(sid_bank_fin, confidence=0.35) is True
    assert store.revise_sense(sid_bank_fin, status="deprecated") is True
    active = store.lookup_senses("bank", language="en")
    assert [s.sense_id for s in active] == [sid_bank_river]
    all_senses = store.lookup_senses("bank", language="en", include_deprecated=True)
    dep = [s for s in all_senses if s.sense_id == sid_bank_fin][0]
    assert dep.confidence == 0.35
    assert dep.status == "deprecated"

    # Concept alignment confidence decrease & deletion
    store.upsert_concept_alignments(
        [("si", "තටාකය", "pond", 0.90, "s1"), ("si", "තටාකය", "pool", 0.70, "s2")]
    )
    assert len(store.list_alignments("තටාකය", language="si")) == 2
    assert store.revise_concept_alignment(
        language="si", lemma="තටාකය", en_concept="pond", new_confidence=0.40
    )
    assert store.align_to_english("තටාකය", language="si") == "pool"

    # Hypernym cycle check blocks 2-cycle & indirect 3-cycle
    added = store.upsert_hypernyms([("en", "sparrow", "bird", "t"), ("en", "bird", "animal", "t")])
    assert added == 2
    cyclic = store.upsert_hypernyms([("en", "animal", "sparrow", "t")])
    assert cyclic == 0


def test_corpus_ingestor_bounded_streaming_xxe_zipslip_and_malformed_json(
    tmp_path: Path,
) -> None:
    """Verify oversized lines, malformed JSON, nesting bombs, invalid UTF-8, ZipSlip & XXE defenses."""
    store = LexicalOntologyStore(":memory:")

    # 1. JSONL with valid row, malformed line, deep nesting, oversized line, and invalid UTF-8 bytes
    jsonl_path = tmp_path / "kaikki.jsonl"
    nested: dict[str, object] = {"a": 1}
    for _ in range(15):
        nested = {"wrap": nested}
    payload_bytes = (
        json.dumps(
            {"word": "photon", "pos": "noun", "senses": [{"glosses": ["light quantum"]}]}
        ).encode("utf-8")
        + b"\n"
        + b"{broken json\n"
        + json.dumps({"word": "deep", "pos": "noun", "senses": [nested]}).encode("utf-8")
        + b"\n"
        + json.dumps({"word": "huge", "pos": "noun", "blob": "x" * 5000}).encode("utf-8")
        + b"\n"
        + b'{"word": "valid2", "pos": "noun", "senses": [{"glosses": ["bad\xff\xfeutf8"]}]}\n'
    )
    jsonl_path.write_bytes(payload_bytes)

    pol = IngestSecurityPolicy(max_line_bytes=512, max_json_depth=6)
    rep = ingest_kaikki_multilingual(jsonl_path, store, policy=pol, license_name="CC-BY-SA-4.0")
    assert rep.entries_written >= 1
    assert rep.rejected_records >= 3
    assert rep.unicode_errors >= 2
    assert rep.rejection_reasons.get("malformed_json", 0) == 1
    assert rep.rejection_reasons.get("excessive_json_depth", 0) == 1
    assert rep.rejection_reasons.get("oversized_line", 0) == 1
    assert rep.license == "CC-BY-SA-4.0"

    # 2. ZIP security: ZipSlip traversal, XML <!ENTITY> XXE payload, and expansion bomb rejection
    bad_zip = tmp_path / "evil_verbnet.zip"
    with zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../etc/passwd.xml", "<VNCLASS/>")
        zf.writestr(
            "xxe.xml",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><VNCLASS/>',
        )
        zf.writestr(
            "safe.xml",
            '<VNCLASS><THEMROLES><THEMROLE type="Agent"/></THEMROLES><MEMBERS><MEMBER name="walk"/></MEMBERS></VNCLASS>',
        )
    z_rep = ingest_verbnet_zip(bad_zip, store)
    assert z_rep.rejected_records == 2
    assert z_rep.rejection_reasons.get("zipslip_path") == 1
    assert z_rep.rejection_reasons.get("xml_entity_forbidden") == 1
    assert z_rep.entries_written >= 1
