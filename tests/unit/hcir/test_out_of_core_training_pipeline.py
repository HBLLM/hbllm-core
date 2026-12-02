"""End-to-end tests for out-of-core training, resumable T4 span reading, and verified SFT/DPO export."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from hbllm.hcir.graph import HCIREdgeType
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import BeliefNode, ConceptNode
from hbllm.hcir.planning.contract_registry import ContractKind, ContractRegistry, OutputContract
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    SynthesisContext,
    UnitStatus,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.stores import SQLiteSpanStore, ingest_text
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.model.config import ModelConfig
from hbllm.model.transformer import HBLLMForCausalLM
from hbllm.training.cognitive_trainer import CognitiveConfig, CognitiveTrainer
from hbllm.training.out_of_core_training import (
    OutOfCoreTrainingCorpus,
    compile_verified_training_datasets,
)
from hbllm.training.trainer import TrainingConfig


class TestOutOfCoreTrainingCorpusAndReplay:
    def test_streaming_jsonl_cognitive_trainer_and_hard_span_replay(self, tmp_path: Path) -> None:
        jsonl_path = tmp_path / "corpus.jsonl"
        rows = [
            {
                "doc_id": "doc_python_async",
                "text": (
                    "def async_worker():\n    import asyncio\n    "
                    "return 'FastAPI WebSocket JWT telemetry stream handler'\n"
                ),
            },
            {
                "doc_id": "doc_math_proof",
                "text": (
                    "Theorem on algebraic integral derivative matrix variance polynomial.\n"
                    "Proof follows by induction over the lattice.\n"
                ),
            },
        ]
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        db_path = tmp_path / "train_spans.db"
        corpus = OutOfCoreTrainingCorpus(db_path=db_path, tenant_id="training")
        try:
            summary = corpus.ingest_jsonl_files(
                [jsonl_path],
                target_span_bytes=128,
                min_span_bytes=64,
                overlap_bytes=0,
            )
            assert summary.docs_ingested == 2
            assert summary.spans_indexed >= 2
            assert len(corpus.span_refs) == summary.spans_indexed

            model = HBLLMForCausalLM(
                ModelConfig(
                    name="tiny-train-ooc",
                    vocab_size=256,
                    hidden_size=64,
                    num_layers=2,
                    num_attention_heads=4,
                    num_kv_heads=2,
                    intermediate_size=128,
                    max_position_embeddings=64,
                )
            )
            ckpt_out = tmp_path / "cog_ckpt"
            train_cfg = TrainingConfig(
                max_steps=4,
                micro_batch_size=1,
                gradient_accumulation_steps=1,
                checkpoint_dir=str(ckpt_out / "weights"),
            )
            cog_cfg = CognitiveConfig(
                output_dir=str(ckpt_out),
                cognitive_interval=1,
                use_out_of_core_corpus=False,
                span_store_path=str(db_path),
                hcir_commit_curriculum=True,
            )
            trainer = CognitiveTrainer(model, train_cfg, cog_cfg, torch.device("cpu"))
            trainer.out_of_core_corpus = corpus

            input_ids = torch.randint(0, 256, (1, 16))
            batch = {"input_ids": input_ids, "labels": input_ids.clone()}
            ref0 = [corpus.span_refs[0]]
            texts0 = corpus.read_span_batch(ref0)
            metrics = trainer.cognitive_train_step(batch, texts0, span_refs=ref0)
            assert "loss" in metrics
            assert trainer.training_memory is not None

            # Record explicit span-indexed hard loss entry for deterministic replay assertion
            hard_ref = corpus.span_refs[-1]
            hard_text = corpus.read_span_batch([hard_ref])[0]
            trainer.training_memory.record(
                hard_text,
                loss=19.5,
                step=trainer._step_count,
                doc_id=hard_ref[0],
                span_id=hard_ref[1],
            )
            hard_refs = trainer.training_memory.get_hard_span_refs(top_k=5)
            assert hard_refs[0][:2] == hard_ref
            replay_texts = trainer.get_hard_replay_texts(top_k=1)
            assert replay_texts == [hard_text]

            saved_dir = trainer.save_cognitive_checkpoint(loss=float(metrics["loss"]))
            assert (saved_dir / "training_memory.json").exists()
        finally:
            corpus.close()

        # Rehydrate fresh corpus process pointing at the same SQLiteSpanStore
        reopened = OutOfCoreTrainingCorpus(db_path=db_path, tenant_id="training")
        try:
            reloaded = reopened.rehydrate_span_refs()
            assert reloaded >= 2
            sft_ev = reopened.generate_evidence_sft_examples(
                doc_id="doc_math_proof",
                queries=["algebraic integral proof"],
                task_mode=NavigatorTaskMode.LOCAL,
            )
            assert len(sft_ev) == 1
            assert "algebraic integral" in sft_ev[0]["input"].lower()
            assert "Sources:" in sft_ev[0]["output"]
        finally:
            reopened.close()


class TestResumableT4SpanCurriculumAndVerifiedSFTDPO:
    def test_resumable_ingest_span_store_and_contradiction_audit(self, tmp_path: Path) -> None:
        span_db = SQLiteSpanStore(tmp_path / "t4_spans.db")
        ws = HCIRWorkspaceState()
        ingestor = ReadingCurriculumIngestor()

        text = (
            "Raft is a consensus protocol.\n"
            "Replication requires quorum acknowledgement.\n"
            "Disk corruption causes node failure.\n"
            "Strict tenant isolation is enabled across shards.\n"
            + "".join(f"Background architectural telemetry log line {i}.\n" for i in range(40))
            + "Strict tenant isolation is not enabled across shards.\n"
        )
        ingest_text(
            span_db,
            text,
            tenant_id="t4_tenant",
            doc_id="architecture_handbook",
            target_span_bytes=512,
            min_span_bytes=128,
            overlap_bytes=0,
        )

        seen_hashes: set[str] = set()
        stats1 = ingestor.ingest_span_store(
            span_db,
            ws,
            tenant_id="t4_tenant",
            max_propositions=200,
            resume_hashes=seen_hashes,
            audit_contradictions=True,
        )
        assert stats1.files_read == 1
        assert stats1.spans_scanned >= 2
        assert stats1.nodes_committed >= 2
        assert stats1.edges_committed >= 2
        assert stats1.contradictions_flagged >= 1
        assert any(isinstance(n, (ConceptNode, BeliefNode)) for n in ws.graph.all_nodes())
        assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())

        # Resuming with populated hash checkpoint skips all previously processed spans
        stats2 = ingestor.ingest_span_store(
            span_db,
            ws,
            tenant_id="t4_tenant",
            max_propositions=200,
            resume_hashes=seen_hashes,
            audit_contradictions=False,
        )
        assert stats2.spans_scanned == 0
        assert stats2.spans_skipped_resumed == stats1.spans_scanned
        span_db.close()

    def test_output_compiler_verified_sft_and_dpo_preference_export(self, tmp_path: Path) -> None:
        class _LeakyDraftSynthesizer(DeterministicArtifactSynthesizer):
            def synthesize(self, context: SynthesisContext) -> str:
                if context.unit.unit_id == "u_api" and context.attempt_number == 1:
                    # Uses forbidden terminology alias & omits required symbol on first attempt
                    return "def legacy_handler() -> str:\n    return 'legacy_auth'\n"
                return super().synthesize(context)

        reg = ContractRegistry()
        reg.register_many(
            [
                OutputContract(
                    contract_id="c_term_auth",
                    tenant_id="t_ds",
                    kind=ContractKind.TERMINOLOGY,
                    target_unit_ids=("u_api",),
                    spec={"canonical": "oauth2_bearer", "forbidden_aliases": ["legacy_auth"]},
                ),
                OutputContract(
                    contract_id="c_sym_verify",
                    tenant_id="t_ds",
                    kind=ContractKind.SYMBOL,
                    target_unit_ids=("u_api",),
                    spec={"required_symbols": ["verify_token"]},
                ),
            ]
        )

        bp = ArtifactBlueprint(
            blueprint_id="bp_sft_dpo",
            tenant_id="t_ds",
            doc_id="auth_service",
            title="Verified Auth Module",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u_api",
                    title="Token Verifier API",
                    ordinal=0,
                    artifact_format=ArtifactFormat.PYTHON,
                    file_path="auth_verify.py",
                    exported_symbols=("verify_token",),
                    spec_text="Implement verify_token for oauth2_bearer authentication.",
                ),
            ),
        )

        compiler = OutputCompiler(
            contract_registry=reg,
            synthesizer=_LeakyDraftSynthesizer(),
            max_repairs_per_unit=2,
            record_training_traces=True,
        )
        out_dir = tmp_path / "datasets"
        res, sft_rows, dpo_rows = compile_verified_training_datasets(
            bp, compiler=compiler, output_dir=out_dir
        )

        assert res.passed is True
        assert res.units["u_api"].status == UnitStatus.VERIFIED
        assert res.units["u_api"].repair_count == 1
        assert len(sft_rows) == 1
        assert "def verify_token" in sft_rows[0]["output"]
        assert "Contracts:" in sft_rows[0]["input"]

        assert len(dpo_rows) == 1
        assert "legacy_auth" in dpo_rows[0]["rejected"]
        assert "def verify_token" in dpo_rows[0]["chosen"]
        assert dpo_rows[0]["chosen"] != dpo_rows[0]["rejected"]
        assert len(dpo_rows[0]["metadata"]["violation_reasons"]) >= 1

        # Verify persisted JSONL files are valid & non-empty
        sft_disk = [
            json.loads(line) for line in (out_dir / "sft_verified.jsonl").read_text().splitlines()
        ]
        dpo_disk = [
            json.loads(line) for line in (out_dir / "dpo_repairs.jsonl").read_text().splitlines()
        ]
        assert len(sft_disk) == 1
        assert len(dpo_disk) == 1
