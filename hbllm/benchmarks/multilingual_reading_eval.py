"""Independent Exit Gate E Multilingual, Translation, Reading & Ontology Benchmark (LICC-015..017, 026..027, 031)."""

from __future__ import annotations

import json
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.language.core.profile import (
    LANGUAGE_CAPABILITY_MATRIX,
    detect_language_with_confidence,
)
from hbllm.hcir.language.core.translation import TranslationStatus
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
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.language.sinhala.lexicon import SinhalaLexicon, SinhalaPOS
from hbllm.hcir.language.tamil.lexicon import TamilLexicon, TamilPOS
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore, compute_ontology_sense_id
from hbllm.hcir.workspace import HCIRWorkspaceState


def run_multilingual_reading_eval(work_dir: Path | str | None = None) -> dict[str, Any]:
    """Run Exit Gate E covering translation, multilingual grammar, reading, ontology & security."""
    t0 = time.monotonic()
    cleanup_dir = None
    if work_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory()
        base = Path(cleanup_dir.name)
    else:
        base = Path(work_dir)

    checks: list[tuple[str, str, bool]] = []

    try:
        # --------------------------------------------------------------
        # Track 1: Translation Fidelity & Non-Fabrication (LICC-016)
        # --------------------------------------------------------------
        store = LexicalOntologyStore(":memory:")
        store.upsert_concept_alignments(
            [
                ("si", "දොර", "front_door", 0.9, "eval"),
                ("si", "ටයිටේනියම්", "titanium", 0.95, "eval"),
                ("ta", "டைட்டானியம்", "titanium", 0.95, "eval"),
            ]
        )
        graph = CognitiveGraph()
        n0, e0 = len(graph.nodes), len(graph.edges)
        rt = MultilingualLanguageRuntime(graph, ontology_store=store)

        r_neg = rt.translate_rich(
            "The ball is not on the table.", source_lang="en", target_lang="si"
        )
        r_yn = rt.translate_rich("Is the ball on the table?", source_lang="en", target_lang="ta")
        r_cmd = rt.translate_rich("Open the front door.", source_lang="en", target_lang="si")
        r_lit = rt.translate_rich("Titanium is 1668 C.", source_lang="en", target_lang="ta")
        r_unsup = rt.translate_rich("The ball is on the table.", source_lang="en", target_lang="zz")

        checks.append(
            (
                "translation",
                "polarity_preserved_en_si",
                r_neg.preserved_polarity is False
                and "නැහැ" in r_neg.translated_text
                and r_neg.side_effects == 0,
            )
        )
        checks.append(
            (
                "translation",
                "illocution_yesno_en_ta",
                "query:verification" in r_yn.preserved_illocution and "?" in r_yn.translated_text,
            )
        )
        checks.append(
            (
                "translation",
                "command_en_si",
                r_cmd.preserved_illocution == "command"
                and ("අරින්න" in r_cmd.translated_text or "විවෘත" in r_cmd.translated_text),
            )
        )
        checks.append(
            (
                "translation",
                "protected_literal_quantity_en_ta",
                "1668" in r_lit.translated_text and "டைட்டானியம்" in r_lit.translated_text,
            )
        )
        checks.append(
            (
                "translation",
                "unsupported_no_spatial_fabrication",
                r_unsup.status == TranslationStatus.UNSUPPORTED
                and r_unsup.translated_text == ""
                and len(graph.nodes) == n0
                and len(graph.edges) == e0,
            )
        )

        # --------------------------------------------------------------
        # Track 2: Script Detection, Localization & Morphology (LICC-015/017)
        # --------------------------------------------------------------
        det_mix = detect_language_with_confidence("Process running on port හොඳින් ක්‍රියාත්මකයි")
        det_de = detect_language_with_confidence("Wo ist der rote Ball auf dem Tisch?")
        det_amb = detect_language_with_confidence("ok")
        det_ovr = detect_language_with_confidence("Hello world", explicit_override="si")
        checks.append(
            (
                "multilingual",
                "script_detection_code_switch_and_override",
                det_mix.is_code_switched
                and det_de.language == "de"
                and det_amb.ambiguous
                and det_ovr.language == "si"
                and det_ovr.override_applied,
            )
        )

        si_store = LexicalOntologyStore(":memory:")
        si_store.upsert_concept_alignments([("si", "unk_x", "unk_x", 0.8, "eval")])
        si_lex = SinhalaLexicon(ontology_store=si_store)
        ta_lex = TamilLexicon(ontology_store=si_store)
        si_store.upsert_concept_alignments([("ta", "unk_t", "unk_t", 0.8, "eval")])
        checks.append(
            (
                "multilingual",
                "unknown_pos_not_coerced_to_noun_and_capabilities_honest",
                si_lex.lookup("unk_x")[0].pos == SinhalaPOS.UNKNOWN
                and ta_lex.lookup("unk_t")[0].pos == TamilPOS.UNKNOWN
                and LANGUAGE_CAPABILITY_MATRIX["de"]["dialogue"] == "unsupported"
                and bool(
                    (rt.get_profile("si").localized_messages or {}).get("unsupported_language")
                ),
            )
        )

        # --------------------------------------------------------------
        # Track 3: Reading Provenance, Tables, Attribution & Ontology (LICC-026/027)
        # --------------------------------------------------------------
        doc = (
            "Vanadium is a transition metal in 2024.\n"
            "According to Curie, Radium causes luminescence in dark rooms.\n"
            "| Element | AtomicNumber |\n"
            "| --- | --- |\n"
            "| Titanium | 22 |\n"
            "Vanadium is a transition metal in 2024."
        )
        props = extract_propositions_from_text(doc, source_file="physics.md", include_extended=True)
        has_table = any(
            p.subject == "titanium" and p.relation == "atomicnumber" and p.obj == "22"
            for p in props
        )
        rep_props = [p for p in props if p.modality == "reported"]
        van_props = [p for p in props if p.subject == "vanadium"]
        checks.append(
            (
                "reading",
                "tables_attribution_temporal_and_multi_observation",
                has_table
                and bool(rep_props)
                and "curie" in rep_props[0].attribution.lower()
                and len(van_props) == 1
                and "2024" in van_props[0].temporal_scope
                and len(van_props[0].observations) == 2,
            )
        )

        # Malicious procedure & Unicode decode check
        mal_procs = extract_procedural_definitions("To destroy data means to sudo rm -rf /;")
        bad_txt = base / "bad.txt"
        bad_txt.write_bytes(b"Argon is a noble gas.\n\xff\xfe")
        ws = HCIRWorkspaceState()
        r_stats = ReadingCurriculumIngestor().ingest_book(bad_txt, ws)
        # Verify non-English proposition keeps target language in OntologyStore
        si_p = [
            type(van_props[0])(
                subject="රන්_බෝලය",
                relation="is_a",
                obj="බෝලය",
                source_file="si.md",
                sentence="රන් බෝලය බෝලයකි.",
                language="si",
            )
        ]
        commit_propositions(si_p, ws, ontology_store=store)
        checks.append(
            (
                "reading",
                "proc_safety_decode_tracking_and_language_tag",
                mal_procs == []
                and r_stats.decode_errors >= 2
                and bool(store.lookup("රන් බෝලය", language="si")),
            )
        )

        # Sense-first ontology & cycle rejection
        s1 = store.upsert_sense(
            lemma="crane",
            pos="noun",
            language="en",
            synset_id="crane.n.01",
            definition="Large wading bird",
            confidence=0.90,
        )
        s2 = store.upsert_sense(
            lemma="crane",
            pos="noun",
            language="en",
            synset_id="crane.n.04",
            definition="Machine for lifting heavy objects",
            confidence=0.85,
        )
        store.revise_sense(s2, confidence=0.30, status="deprecated")
        active_crane = store.lookup_senses("crane", language="en")
        store.upsert_hypernyms([("en", "falcon", "bird", "e"), ("en", "bird", "animal", "e")])
        cyc_added = store.upsert_hypernyms([("en", "animal", "falcon", "e")])
        checks.append(
            (
                "ontology",
                "sense_identity_confidence_decrease_and_cycle_block",
                s1 != s2
                and s1 == compute_ontology_sense_id("en", "noun", "crane.n.01")
                and [s.sense_id for s in active_crane] == [s1]
                and cyc_added == 0,
            )
        )

        # --------------------------------------------------------------
        # Track 4: Corpus Ingest Security Bounds (LICC-031)
        # --------------------------------------------------------------
        jpath = base / "corpus.jsonl"
        jpath.write_bytes(
            json.dumps(
                {"word": "quark", "pos": "noun", "senses": [{"glosses": ["elementary particle"]}]}
            ).encode()
            + b"\n{corrupt\n"
            + json.dumps({"word": "big", "pos": "noun", "pad": "x" * 2048}).encode()
            + b"\n"
        )
        jrep = ingest_kaikki_multilingual(
            jpath, store, policy=IngestSecurityPolicy(max_line_bytes=512)
        )
        zpath = base / "sec.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("../escape.xml", "<VNCLASS/>")
            zf.writestr("xxe.xml", '<!DOCTYPE a [<!ENTITY x "y">]><VNCLASS/>')
            zf.writestr(
                "ok.xml",
                '<VNCLASS><THEMROLES><THEMROLE type="Agent"/></THEMROLES><MEMBERS><MEMBER name="run"/></MEMBERS></VNCLASS>',
            )
        zrep = ingest_verbnet_zip(zpath, store)
        checks.append(
            (
                "ingest_security",
                "bounded_jsonl_and_zip_guards",
                jrep.entries_written >= 1
                and jrep.rejection_reasons.get("malformed_json") == 1
                and jrep.rejection_reasons.get("oversized_line") == 1
                and zrep.rejection_reasons.get("zipslip_path") == 1
                and zrep.rejection_reasons.get("xml_entity_forbidden") == 1
                and zrep.entries_written >= 1,
            )
        )

        passed = sum(1 for _, _, ok in checks if ok)
        total = len(checks)
        return {
            "all_passed": passed == total,
            "passed": passed,
            "total": total,
            "score": round(passed / float(max(1, total)), 4),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "checks": [{"track": trk, "name": nm, "passed": ok} for trk, nm, ok in checks],
        }
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


__all__ = ["run_multilingual_reading_eval"]
