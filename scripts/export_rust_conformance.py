#!/usr/bin/env python3
"""Export a self-contained, BLAKE3/SHA-256-verified Pure-Rust Conformance & Benchmark Bundle.

Generates deterministic JSONL golden vectors, `.hcir` seed copies, and non-sealed
benchmark manifests + seeded initial environment snapshots from the authoritative
Python HCIR Cognitive OS oracle, ready to drop directly into a standalone pure-Rust
repository.

Held-Out Anti-Tamper Gate:
- Never reads or executes `benchmarks/suites/heldout.yaml` or `heldout_v1_retired.yaml`.
- Never writes to `reports/heldout/`.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Literal

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from benchmarks.suites.runner import (
    _is_death_outcome,
    _is_exploration_death,
    _lift_benchmark_observation,
    _load_env_class,
)
from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.fuzzy import FuzzyExpr, RelationCompositionPolicy, RelationCompositionRule
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
from hbllm.hcir.language.reading_curriculum import extract_propositions_from_text
from hbllm.hcir.nodes import (
    AdaptiveMembershipNode,
    ConceptNode,
    ConstructionNode,
    FactNode,
    HCIREdgeType,
    HCIRNodeType,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.query import GraphQuery
from hbllm.hcir.sexpr import (
    HCIRParseError,
    blake3_hex,
    format_hcir,
    parse_hcir,
    semantic_digest,
)
from hbllm.hcir.skills.declarative import SymbolicExpr
from hbllm.hcir.skills.library_learner import (
    LibraryLearner,
    compute_mdl_gain,
    rewrite_stream_with_library,
)
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex, PythonHybridSpanIndex
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.unification import EdgePattern, GraphPattern, NodePattern
from hbllm.hcir.world.percept import EpisodeBoundary, EpisodeBoundaryKind
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

BUNDLE_SCHEMA_VERSION = "hbllm.rust_conformance_bundle.v1"
DEFAULT_OUT_DIR = ROOT / "build" / "rust_conformance_bundle"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_HELDOUT_SUITES: frozenset[str] = frozenset(
    {
        "heldout",
        "heldout.yaml",
        "heldout.json",
        "heldout_v1_retired",
        "heldout_v1_retired.yaml",
        "heldout_v1_retired.json",
    }
)

ALLOWED_BENCHMARK_YAML_FILES: tuple[str, ...] = (
    "dev.yaml",
    "widened_dev.yaml",
    "independent.yaml",
    "novelty.yaml",
    "language_licc_dev_v1.yaml",
    "language_heldout.yaml",
    "language_multilingual_heldout.yaml",
)

EXPECTED_PACK_IDS: tuple[str, ...] = (
    "01_codec_and_seed",
    "02_graph_and_kernel_tx",
    "03_vm_isa_v2_traces",
    "04_cortical_world_and_ssp",
    "05_language_and_reading",
    "06_http_ws_mcp_wire",
)


def _canonicalize_for_json(val: Any) -> Any:
    """Recursively convert values into strict, deterministic JSON-compatible primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} is forbidden in conformance vectors")
        return 0.0 if val == 0.0 else val
    if isinstance(val, bytes):
        return val.hex()
    if isinstance(val, Path):
        return val.as_posix()
    if isinstance(val, Enum):
        return _canonicalize_for_json(val.value)
    if hasattr(val, "tolist") and callable(val.tolist):
        return _canonicalize_for_json(val.tolist())
    if hasattr(val, "item") and callable(val.item):
        return _canonicalize_for_json(val.item())
    if isinstance(val, (list, tuple)):
        return [_canonicalize_for_json(item) for item in val]
    if isinstance(val, (set, frozenset)):
        items = [_canonicalize_for_json(item) for item in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":")))
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            out[str(k)] = _canonicalize_for_json(v)
        return out
    if hasattr(val, "model_dump") and callable(val.model_dump):
        return _canonicalize_for_json(val.model_dump())
    raise TypeError(f"Unsupported value type {type(val).__name__} in conformance payload")


def _strict_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    norm = _canonicalize_for_json(obj)
    if indent is not None:
        return json.dumps(norm, sort_keys=True, indent=indent, ensure_ascii=False, allow_nan=False)
    return json.dumps(
        norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha(repo_dir: Path = ROOT) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=str(repo_dir),
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_strict_json_dumps(rec) for rec in records]
    payload = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(payload, encoding="utf-8")
    return {
        "bytes": path.stat().st_size,
        "record_count": len(lines),
        "sha256": _file_sha256(path),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Component A — Seed `.hcir` Bundle Copy & Validation
# ═══════════════════════════════════════════════════════════════════════════


def _export_seed_files(out_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_src_dir = ROOT / "hbllm" / "hcir" / "seed"
    seed_dst_dir = out_dir / "seed"
    seed_dst_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    seed_vectors: list[dict[str, Any]] = []

    for src_path in sorted(seed_src_dir.glob("*.hcir")):
        dst_path = seed_dst_dir / src_path.name
        shutil.copyfile(src_path, dst_path)
        raw_text = src_path.read_text(encoding="utf-8")
        parsed = parse_hcir(raw_text)
        canonical_text = format_hcir(parsed, mode="canonical")
        reparsed = parse_hcir(canonical_text)
        roundtrip_text = format_hcir(reparsed, mode="canonical")
        if roundtrip_text != canonical_text:
            raise RuntimeError(f"Canonical round-trip drift detected in seed {src_path.name}")
        sem_blake3 = semantic_digest(reparsed)

        manifest_entries.append(
            {
                "bytes": dst_path.stat().st_size,
                "name": src_path.name,
                "rel_path": f"seed/{src_path.name}",
                "semantic_blake3": sem_blake3,
                "sha256": _file_sha256(dst_path),
            }
        )
        seed_vectors.append(
            {
                "canonical_hcir": canonical_text,
                "category": "seed_bundle_roundtrip",
                "doc_kind": parsed.get("kind", "seed-bundle")
                if isinstance(parsed, Mapping)
                else "seed-bundle",
                "expected_valid": True,
                "id": f"seed_{src_path.stem}",
                "language": parsed.get("language") if isinstance(parsed, Mapping) else None,
                "raw_hcir": raw_text,
                "semantic_blake3": sem_blake3,
            }
        )
    return manifest_entries, seed_vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 01 — Codec, Seed & Typed Nodes
# ═══════════════════════════════════════════════════════════════════════════


def _build_pack_01_vectors(seed_vectors: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = list(seed_vectors)

    skill_stream = InstructionStream(
        id="stream_unlock_v1",
        author="conformance_oracle",
        description="Parameterized homoiconic unlock behavior",
        instructions=[
            Instruction(
                id="ins_u1",
                opcode=Opcode.UNIFY,
                params={"pattern": {"affords": "?target", "role": "tool"}, "bind": "$r0"},
                cost_estimate=5,
            ),
            Instruction(
                id="ins_b1",
                opcode=Opcode.BRANCH,
                params={"if_empty": "$r0", "target_label": "miss_exit"},
                cost_estimate=1,
            ),
            Instruction(
                id="ins_c1",
                opcode=Opcode.CALL,
                params={"goal_pattern": {"intent": "navigate_to", "target": "$r0"}},
                cost_estimate=10,
            ),
            Instruction(
                id="ins_e1",
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {"target": "$r0"}},
                cost_estimate=15,
            ),
            Instruction(
                id="ins_r1",
                label="miss_exit",
                opcode=Opcode.RETURN,
                params={"value": "$r0"},
                cost_estimate=0,
            ),
        ],
    )

    typed_cases: list[tuple[str, str, Any]] = [
        ("typed_stream_isa_v2", "stream", skill_stream),
        (
            "typed_graph_pattern_fuzzy",
            "pattern",
            GraphPattern(
                nodes=[
                    NodePattern(
                        var="?tool",
                        node_type="concept",
                        min_confidence=0.75,
                        tags=["portable"],
                        attributes={"role": "tool"},
                        fuzzy_memberships={"proximity_near": 0.8},
                        numeric_tolerances={"mass_kg": {"center": 1.0, "tol": 0.25}},
                    ),
                    NodePattern(
                        var="?door",
                        node_type="concept",
                        attributes={"locked": True},
                    ),
                ],
                edges=[
                    EdgePattern(
                        edge_type="enables",
                        source="?tool",
                        target="?door",
                    )
                ],
                distinct_nodes=True,
            ),
        ),
        (
            "typed_symbolic_expr",
            "expr",
            SymbolicExpr(
                op="and",
                alu_syscall="math.logic.and",
                children=[
                    SymbolicExpr(op="eq", args={"lhs": "?door_state", "rhs": "locked"}),
                    SymbolicExpr(op="gt", args={"lhs": "?confidence", "rhs": 0.6}),
                ],
            ),
        ),
        (
            "typed_fuzzy_expr_hedge_cut",
            "fuzzy-expr",
            FuzzyExpr(
                op="alpha_cut",
                args={"threshold": 0.7},
                children=[
                    FuzzyExpr(
                        op="hedge",
                        args={"hedge": "very"},
                        children=[
                            FuzzyExpr(op="var", args={"default": 0.85, "name": "nearness"}),
                        ],
                    )
                ],
            ),
        ),
        (
            "typed_concept_node",
            "concept",
            ConceptNode(
                id="concept_brass_key",
                label="brass_key",
                definition="Portable key opening brass lock mechanisms",
                domain="spatial_mechanics",
                confidence=0.95,
            ),
        ),
        (
            "typed_skill_node_homoiconic",
            "skill",
            SkillNode(
                id="skill_unlock_door",
                skill_name="unlock_target_with_tool",
                description="Unify afforded tool, navigate, and interact",
                lifecycle=NodeLifecycle.ACTIVE,
                parameters=[{"name": "?target", "role": "entity"}],
                precondition_pattern={"role": "locked_mechanism"},
                postcondition_pattern={"role": "unlocked_mechanism"},
                bytecode_stream=skill_stream.model_dump(),
                alpha_success=8.0,
                beta_failure=1.0,
            ),
        ),
        (
            "typed_construction_node_en",
            "construction",
            ConstructionNode(
                id="cxn_en_unlock_x",
                construction_name="imperative_unlock_target",
                language="en",
                intent_type="command",
                syntactic_template="unlock the ?target",
                trigger_tokens=["unlock"],
                slot_constraints={"?target": {"category": "physical_entity"}},
                semantic_mapping={"action": "unlock", "patient": "?target"},
                compiled_hcir_template=[ins.model_dump() for ins in skill_stream.instructions],
                parameters=[{"name": "?target", "role": "patient"}],
                bytecode_stream=skill_stream.model_dump(),
            ),
        ),
        (
            "typed_learned_rule_node",
            "rule",
            LearnedRuleNode(
                id="rule_key_unlocks_door",
                condition="holding_key_adjacent_to_locked_door",
                prediction="interact_transitions_door_to_open",
                confidence=0.92,
                domain="causal_dynamics",
                applies_to_types=["mechanism"],
                parameters=[{"name": "?target", "role": "mechanism"}],
                bytecode_stream=skill_stream.model_dump(),
            ),
        ),
        (
            "typed_adaptive_membership_node",
            "adaptive-membership",
            AdaptiveMembershipNode(
                id="am_near_spatial",
                model_id="near_spatial_v1",
                target_id="rel_near",
                contextual_scope="room_scale",
                kernel_family="gaussian",
                reference_scale_kind="body_relative",
                learned_parameters={"center": 0.0, "sigma": 1.25},
                sample_count=12,
                version=1,
            ),
        ),
        (
            "typed_relation_composition_policy",
            "composition-policy",
            RelationCompositionPolicy(
                policy_id="spatial_transitivity_v1",
                rules=(
                    RelationCompositionRule(
                        first_relation="inside",
                        second_relation="inside",
                        composed_relation="inside",
                        directionality="forward",
                        geometric_guard="topological_closure",
                        composition_operator="product",
                        attenuation_factor=0.95,
                    ),
                ),
            ),
        ),
        (
            "typed_hyperedge",
            "edge",
            HCIREdge(
                id="edge_key_enables_door",
                edge_type=HCIREdgeType.DEPENDS_ON,
                sources=["skill_unlock_door"],
                targets=["concept_brass_key"],
                properties={"weight": 1.0},
            ),
        ),
    ]

    for vec_id, doc_type, obj in typed_cases:
        canon_txt = format_hcir(obj, mode="canonical")
        parsed_obj = parse_hcir(canon_txt, expected_type=doc_type)
        re_canon = format_hcir(parsed_obj, mode="canonical")
        if re_canon != canon_txt:
            raise RuntimeError(f"Pack 01 canonical round-trip mismatch on {vec_id}")
        sem_hash = semantic_digest(parsed_obj)
        vectors.append(
            {
                "canonical_hcir": canon_txt,
                "category": "typed_object_roundtrip",
                "doc_type": doc_type,
                "expected_valid": True,
                "id": vec_id,
                "raw_hcir": canon_txt,
                "semantic_blake3": sem_hash,
            }
        )

    # Negative zero canonicalization vector (-0.0 -> 0.0 with identical semantic digest)
    neg_zero_raw = "(hcir :version 1 :type fuzzy-expr (const -0.0))\n"
    pos_zero_raw = "(hcir :version 1 :type fuzzy-expr (const 0.0))\n"
    p_neg = parse_hcir(neg_zero_raw, expected_type="fuzzy-expr")
    p_pos = parse_hcir(pos_zero_raw, expected_type="fuzzy-expr")
    c_neg = format_hcir(p_neg, mode="canonical")
    d_neg = semantic_digest(p_neg)
    d_pos = semantic_digest(p_pos)
    if d_neg != d_pos or "-0.0" in c_neg:
        raise RuntimeError("Negative zero failed to normalize to +0.0")
    vectors.append(
        {
            "canonical_hcir": c_neg,
            "category": "float_canonicalization",
            "doc_type": "fuzzy-expr",
            "expected_valid": True,
            "id": "float_negative_zero_normalizes_to_positive_zero",
            "raw_hcir": neg_zero_raw,
            "semantic_blake3": d_neg,
        }
    )

    # Negative / Rule-0 forbidden & malformed parse vectors
    negative_cases: list[tuple[str, str]] = [
        ("reject_rule0_eval", "(eval x)"),
        ("reject_rule0_lambda", "(lambda (x) x)"),
        ("reject_rule0_defmacro", "(defmacro m (x) x)"),
        ("reject_rule0_quote", "(quote (a b))"),
        ("reject_nonfinite_nan", "(const nan)"),
        ("reject_nonfinite_neg_nan", "(const -NaN)"),
        (
            "reject_out_of_range_register",
            "(hcir :version 1 :type stream (stream (RETURN :value $r9)))",
        ),
        ("reject_unclosed_list", "((stream (RETURN :value $r0)"),
        ("reject_unterminated_string", '(concept :label "unterminated)'),
    ]
    for neg_id, bad_src in negative_cases:
        rejected = False
        err_msg = ""
        try:
            parse_hcir(bad_src)
        except HCIRParseError as exc:
            rejected = True
            err_msg = str(exc)
        if not rejected:
            raise RuntimeError(f"Negative codec case {neg_id} unexpectedly parsed: {bad_src!r}")
        vectors.append(
            {
                "category": "rule0_and_syntax_rejection",
                "error_detail": err_msg,
                "error_kind": "HCIRParseError",
                "expected_valid": False,
                "id": neg_id,
                "raw_hcir": bad_src,
            }
        )

    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 02 — Graph CoW, Kernel Transactions & Constitutional Governance
# ═══════════════════════════════════════════════════════════════════════════


def _build_pack_02_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        sys_a = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="pack02_tx",
                tenant_id="tenant_alpha",
                memory_dir=str(Path(tmp_dir) / "ws_a"),
                load_core_priors=False,
                enable_grounding=False,
            )
        )
        sys_b = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="pack02_tx",
                tenant_id="tenant_beta",
                memory_dir=str(Path(tmp_dir) / "ws_b"),
                load_core_priors=False,
                enable_grounding=False,
            )
        )
        try:
            ws = sys_a.workspace
            ws_b = sys_b.workspace
            pre_digest = semantic_digest(ws.graph)

            n1 = ConceptNode(
                id="n_alpha",
                label="alpha_sensor",
                definition="Primary optical sensor",
                domain="devices",
                scope=Scope(tenant_id="tenant_alpha"),
            )
            n2 = ConceptNode(
                id="n_beta",
                label="beta_controller",
                definition="Downstream actuator controller",
                domain="devices",
                scope=Scope(tenant_id="tenant_alpha"),
            )
            e1 = HCIREdge(
                id="e_alpha_feeds_beta",
                edge_type=HCIREdgeType.REFERENCES,
                sources=["n_alpha"],
                targets=["n_beta"],
            )
            tx_commit = ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n1.id,
                        node_data=n1.model_dump(),
                    ),
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n2.id,
                        node_data=n2.model_dump(),
                    ),
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge_id=e1.id,
                        edge_data=e1.model_dump(),
                    ),
                ],
                author="conformance_oracle",
                tenant_id="tenant_alpha",
            )
            post_digest = semantic_digest(ws.graph)
            if not tx_commit.is_committed or pre_digest == post_digest:
                raise RuntimeError("Pack 02 atomic commit vector failed to commit")

            vectors.append(
                {
                    "category": "transactional_commit",
                    "committed": bool(tx_commit.is_committed),
                    "edge_count": len(ws.graph.edges),
                    "id": "kernel_atomic_upsert_and_edge_commit",
                    "node_count": len(ws.graph.nodes),
                    "post_semantic_blake3": post_digest,
                    "pre_semantic_blake3": pre_digest,
                }
            )

            # 2. Multi-tenant isolation vector (both scope rejection & query partitioning)
            n_foreign = ConceptNode(
                id="n_foreign_beta",
                label="tenant_beta_secret",
                definition="Isolated foreign tenant concept",
                domain="devices",
                scope=Scope(tenant_id="tenant_beta"),
            )
            cross_tx = ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n_foreign.id,
                        node_data=n_foreign.model_dump(),
                    )
                ],
                author="conformance_oracle",
                tenant_id="tenant_alpha",
            )
            if cross_tx.is_committed:
                raise RuntimeError("Cross-tenant write was unexpectedly allowed on tenant_alpha")
            beta_tx = ws_b.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n_foreign.id,
                        node_data=n_foreign.model_dump(),
                    )
                ],
                author="conformance_oracle",
                tenant_id="tenant_beta",
            )
            if not beta_tx.is_committed:
                raise RuntimeError("Tenant beta write failed in its own isolated workspace")
            q_alpha = ws.query(GraphQuery(scope_tenant="tenant_alpha"))
            q_beta = ws_b.query(GraphQuery(scope_tenant="tenant_beta"))
            q_alpha_for_beta = ws.query(GraphQuery(scope_tenant="tenant_beta"))
            alpha_ids = sorted(node.id for node in q_alpha.nodes)
            beta_ids = sorted(node.id for node in q_beta.nodes)
            cross_query_ids = sorted(node.id for node in q_alpha_for_beta.nodes)
            if "n_foreign_beta" in alpha_ids or "n_alpha" in beta_ids or cross_query_ids:
                raise RuntimeError("Cross-tenant leakage detected in Pack 02")

            vectors.append(
                {
                    "category": "multi_tenant_isolation",
                    "cross_tenant_write_rejected": not cross_tx.is_committed,
                    "id": "kernel_tenant_scoped_graph_query_isolation",
                    "tenant_alpha_query_for_beta_ids": cross_query_ids,
                    "tenant_alpha_visible_ids": alpha_ids,
                    "tenant_beta_visible_ids": beta_ids,
                    "zero_overlap": set(alpha_ids).isdisjoint(beta_ids),
                }
            )

            # 3. CoW fork_branch() & O(dirty) diff_branch() parity
            parent_before_fork = semantic_digest(ws.graph)
            branch_ws = ws.fork_branch("speculative_cow")
            n_spec = ConceptNode(
                id="n_spec_added",
                label="speculative_hypothesis",
                definition="Remains on branch until merged",
                domain="devices",
                scope=Scope(tenant_id="tenant_alpha"),
            )
            n_scratch = ConceptNode(
                id="n_ephemeral_scratch",
                label="ephemeral",
                definition="Added then removed on branch (net-zero diff)",
                domain="devices",
                scope=Scope(tenant_id="tenant_alpha"),
            )
            branch_ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n_spec.id,
                        node_data=n_spec.model_dump(),
                    ),
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=n_scratch.id,
                        node_data=n_scratch.model_dump(),
                    ),
                ],
                author="conformance_oracle",
                tenant_id="tenant_alpha",
            )
            branch_ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.REMOVE_NODE,
                        node_id=n_scratch.id,
                    )
                ],
                author="conformance_oracle",
                tenant_id="tenant_alpha",
            )
            parent_after_fork = semantic_digest(ws.graph)
            branch_digest = semantic_digest(branch_ws.graph)
            diff_ops = ws.diff_branch("speculative_cow")
            diff_summary = [
                {"edge_id": op.edge_id, "node_id": op.node_id, "op": op.op.value} for op in diff_ops
            ]
            if parent_after_fork != parent_before_fork:
                raise RuntimeError("Parent workspace mutated during CoW branch edits")
            if any(d["node_id"] == "n_ephemeral_scratch" for d in diff_summary):
                raise RuntimeError("Add-then-remove scratch node leaked into O(dirty) diff")

            vectors.append(
                {
                    "branch_semantic_blake3": branch_digest,
                    "category": "cow_fork_and_dirty_diff",
                    "diff_operations": diff_summary,
                    "id": "graph_cow_fork_add_remove_net_zero_diff",
                    "parent_semantic_blake3": parent_after_fork,
                    "parent_unchanged": parent_after_fork == parent_before_fork,
                }
            )

            # 4. ConstitutionalVerifier fail-closed rollback on dangling hyperedge
            pre_invalid_digest = semantic_digest(ws.graph)
            bad_edge = HCIREdge(
                id="e_dangling_invalid",
                edge_type=HCIREdgeType.DEPENDS_ON,
                sources=["non_existent_source_999"],
                targets=["non_existent_target_999"],
            )
            bad_tx = HCIRTransaction(
                author="conformance_oracle",
                tenant_id="tenant_alpha",
                operations=[
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge_id=bad_edge.id,
                        edge_data=bad_edge.model_dump(),
                    )
                ],
            )
            rejected_tx = sys_a.services.transaction_manager.commit(bad_tx)
            post_invalid_digest = semantic_digest(ws.graph)
            if rejected_tx.is_committed or post_invalid_digest != pre_invalid_digest:
                raise RuntimeError("Invalid dangling edge transaction was not rolled back")

            vectors.append(
                {
                    "category": "constitutional_fail_closed_rollback",
                    "committed": bool(rejected_tx.is_committed),
                    "graph_digest_unchanged": post_invalid_digest == pre_invalid_digest,
                    "id": "kernel_rejects_dangling_edge_with_atomic_rollback",
                    "post_semantic_blake3": post_invalid_digest,
                    "pre_semantic_blake3": pre_invalid_digest,
                    "status": rejected_tx.status.value,
                }
            )
        finally:
            sys_b.close()
            sys_a.close()

    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 03 — ISA v2 VM, Unification, Allowlist & Wake-Sleep LibraryLearner
# ═══════════════════════════════════════════════════════════════════════════


def _build_pack_03_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="pack03_vm",
                memory_dir=str(Path(tmp_dir) / "vm_ws"),
                load_core_priors=False,
                enable_grounding=False,
                enable_fuzzy_reasoning=True,
            )
        )
        try:
            ws = system.workspace
            interp = HCIRInterpreter(
                ws,
                system.services,
                enable_fuzzy_reasoning=True,
            )

            # Seed a tool concept + homoiconic subroutine SkillNode
            tool_node = ConceptNode(
                id="tool_key_01",
                label="master_key",
                definition="Unlocks vault_door_01",
                domain="spatial",
                properties={"affords": "vault_door_01", "proximity_near": 0.9, "role": "tool"},
            )
            fact_unlocked = FactNode(
                id="fact_vault_unlocked",
                statement="Vault door 01 transitioned to unlocked",
                properties={"state": "unlocked", "target": "vault_door_01"},
            )
            callee_stream = InstructionStream(
                id="callee_unlock_stream",
                author="conformance_oracle",
                instructions=[
                    Instruction(
                        id="cal_1",
                        opcode=Opcode.ASSERT,
                        params={"node_data": fact_unlocked.model_dump()},
                    ),
                    Instruction(
                        id="cal_2",
                        opcode=Opcode.RETURN,
                        params={"value": "unlocked_ok"},
                    ),
                ],
            )
            sub_skill = SkillNode(
                id="skill_sub_unlock",
                skill_name="subroutine_unlock_vault",
                description="Commits unlocked state fact and returns status",
                lifecycle=NodeLifecycle.ACTIVE,
                parameters=[{"name": "?target", "role": "mechanism"}],
                bytecode_stream=callee_stream.model_dump(),
            )
            ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=tool_node.id,
                        node_data=tool_node.model_dump(),
                    ),
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=sub_skill.id,
                        node_data=sub_skill.model_dump(),
                    ),
                ],
                author="conformance_oracle",
            )

            # 1. UNIFY + CALL + QUERY + RETURN
            caller_stream = InstructionStream(
                id="caller_main_stream",
                author="conformance_oracle",
                instructions=[
                    Instruction(
                        id="m_1",
                        opcode=Opcode.UNIFY,
                        params={
                            "bind": "$r0",
                            "pattern": GraphPattern(
                                nodes=[
                                    NodePattern(
                                        var="?t",
                                        node_type="concept",
                                        attributes={"role": "tool"},
                                    )
                                ]
                            ).model_dump(),
                        },
                    ),
                    Instruction(
                        id="m_2",
                        opcode=Opcode.CALL,
                        params={"bind": "$r1", "skill_id": "skill_sub_unlock"},
                    ),
                    Instruction(
                        id="m_3",
                        opcode=Opcode.QUERY,
                        params={"bind": "$r2", "node_type": HCIRNodeType.FACT.value},
                    ),
                    Instruction(
                        id="m_4",
                        opcode=Opcode.RETURN,
                        params={"value": "$r1"},
                    ),
                ],
            )
            exec_res = asyncio.run(interp.execute(caller_stream))
            if not exec_res.success or not ws.graph.has_node("fact_vault_unlocked"):
                raise RuntimeError(f"Pack 03 VM CALL/RETURN vector failed: {exec_res}")
            exec_term = exec_res.events[0] if exec_res.events else {}

            vectors.append(
                {
                    "category": "vm_unify_call_return",
                    "fact_committed": ws.graph.has_node("fact_vault_unlocked"),
                    "id": "isa_v2_unify_call_subroutine_and_return",
                    "post_semantic_blake3": semantic_digest(ws.graph),
                    "return_value": exec_term.get("return_value"),
                    "steps_executed": len(exec_term.get("results", [])),
                    "stream_hcir": format_hcir(caller_stream, mode="canonical"),
                    "succeeded": bool(exec_res.success),
                }
            )

            # 2. FORK + speculative ASSERT + ROLLBACK leaves main graph untouched
            pre_rb_digest = semantic_digest(ws.graph)
            spec_bad_fact = FactNode(
                id="fact_speculative_discarded",
                statement="Must vanish on ROLLBACK",
            )
            rb_stream = InstructionStream(
                id="fork_rollback_stream",
                author="conformance_oracle",
                instructions=[
                    Instruction(
                        id="rb_1",
                        opcode=Opcode.FORK,
                        params={"branch_name": "sim_rollback"},
                    ),
                    Instruction(
                        id="rb_2",
                        opcode=Opcode.ASSERT,
                        params={
                            "branch_name": "sim_rollback",
                            "node_data": spec_bad_fact.model_dump(),
                        },
                    ),
                    Instruction(
                        id="rb_3",
                        opcode=Opcode.ROLLBACK,
                        params={"branch_name": "sim_rollback"},
                    ),
                    Instruction(id="rb_4", opcode=Opcode.RETURN, params={"value": "rolled_back"}),
                ],
            )
            rb_res = asyncio.run(interp.execute(rb_stream))
            post_rb_digest = semantic_digest(ws.graph)
            if post_rb_digest != pre_rb_digest or ws.graph.has_node("fact_speculative_discarded"):
                raise RuntimeError("Pack 03 FORK/ROLLBACK mutated main workspace")

            vectors.append(
                {
                    "category": "vm_fork_rollback",
                    "id": "isa_v2_fork_speculative_assert_rollback",
                    "main_digest_unchanged": post_rb_digest == pre_rb_digest,
                    "post_semantic_blake3": post_rb_digest,
                    "pre_semantic_blake3": pre_rb_digest,
                    "succeeded": bool(rb_res.success),
                }
            )

            # 3. FORK + speculative ASSERT + MERGE commits cleanly into main graph
            pre_mg_digest = semantic_digest(ws.graph)
            spec_good_fact = FactNode(
                id="fact_speculative_merged",
                statement="Promoted to main graph on MERGE",
            )
            mg_stream = InstructionStream(
                id="fork_merge_stream",
                author="conformance_oracle",
                instructions=[
                    Instruction(
                        id="mg_1",
                        opcode=Opcode.FORK,
                        params={"branch_name": "sim_merge"},
                    ),
                    Instruction(
                        id="mg_2",
                        opcode=Opcode.ASSERT,
                        params={
                            "branch_name": "sim_merge",
                            "node_data": spec_good_fact.model_dump(),
                        },
                    ),
                    Instruction(
                        id="mg_3",
                        opcode=Opcode.MERGE,
                        params={"branch_name": "sim_merge"},
                    ),
                    Instruction(id="mg_4", opcode=Opcode.RETURN, params={"value": "merged"}),
                ],
            )
            mg_res = asyncio.run(interp.execute(mg_stream))
            post_mg_digest = semantic_digest(ws.graph)
            if not ws.graph.has_node("fact_speculative_merged") or post_mg_digest == pre_mg_digest:
                raise RuntimeError("Pack 03 FORK/MERGE failed to merge node into main graph")

            vectors.append(
                {
                    "category": "vm_fork_merge",
                    "id": "isa_v2_fork_speculative_assert_merge",
                    "merged_node_present": ws.graph.has_node("fact_speculative_merged"),
                    "post_semantic_blake3": post_mg_digest,
                    "pre_semantic_blake3": pre_mg_digest,
                    "succeeded": bool(mg_res.success),
                }
            )

            # 4. Graded Fuzzy UNIFY + ALPHA_CUT BRANCH
            fuzzy_stream = InstructionStream(
                id="fuzzy_unify_branch_stream",
                author="conformance_oracle",
                instructions=[
                    Instruction(
                        id="fz_1",
                        opcode=Opcode.UNIFY,
                        params={
                            "alpha_cut": 0.75,
                            "bind": "$r0",
                            "pattern": GraphPattern(
                                nodes=[
                                    NodePattern(
                                        var="?near_tool",
                                        node_type="concept",
                                        fuzzy_memberships={"proximity_near": 0.8},
                                    )
                                ]
                            ).model_dump(),
                        },
                    ),
                    Instruction(
                        id="fz_2",
                        opcode=Opcode.BRANCH,
                        params={"if_empty": "$r0", "target_label": "below_cut"},
                    ),
                    Instruction(
                        id="fz_3",
                        opcode=Opcode.RETURN,
                        params={"value": "above_alpha_cut"},
                    ),
                    Instruction(
                        id="fz_4",
                        label="below_cut",
                        opcode=Opcode.RETURN,
                        params={"value": "missed_alpha_cut"},
                    ),
                ],
            )
            fz_res = asyncio.run(interp.execute(fuzzy_stream))
            fz_term = fz_res.events[0] if fz_res.events else {}
            vectors.append(
                {
                    "category": "vm_fuzzy_unify_alpha_cut",
                    "id": "isa_v2_graded_fuzzy_unify_and_branch",
                    "return_value": fz_term.get("return_value"),
                    "steps_executed": len(fz_term.get("results", [])),
                    "stream_hcir": format_hcir(fuzzy_stream, mode="canonical"),
                    "succeeded": bool(fz_res.success),
                }
            )

            # 5. Layer-0 SyscallAllowlist strict boundary classification
            allowlist = SyscallAllowlist(strict=True)
            probe_caps = (
                "motor.interact",
                "sensor.read_frame",
                "math.fuzzy.tnorm",
                "world.evaluate_error",
                "memory.query_spans",
                "tool.sandboxed.exec",
                "planning.solve_maze",
                "reasoning.deduce",
                "causal_analysis",
                "skill_extraction",
            )
            classifications = {cap: allowlist.classify(cap) for cap in probe_caps}
            if (
                classifications["motor.interact"] != "allowed"
                or classifications["planning.solve_maze"] != "rejected"
            ):
                raise RuntimeError("SyscallAllowlist strict invariant check failed")

            vectors.append(
                {
                    "category": "syscall_allowlist_strict",
                    "classifications": classifications,
                    "id": "isa_v2_layer0_syscall_allowlist_matrix",
                }
            )

            # 6. Wake-Sleep LibraryLearner LGG anti-unification & Opcode.CALL folding
            learner = LibraryLearner(
                tiered_workspace=system.tiered_workspace,
                min_mdl_gain=0.01,
                strict_mode=False,
            )

            def _make_wake_trace(idx: int, door_id: str, coords: list[int]) -> InstructionStream:
                return InstructionStream(
                    id=f"wake_trace_{idx}",
                    author="wake_explorer",
                    instructions=[
                        Instruction(
                            id=f"w{idx}_1",
                            opcode=Opcode.UNIFY,
                            params={
                                "bind": "$r0",
                                "pattern": {"affords": door_id, "role": "key_tool"},
                            },
                        ),
                        Instruction(
                            id=f"w{idx}_2",
                            opcode=Opcode.EXECUTE,
                            params={
                                "capability": "motor.navigate",
                                "params": {"coord": coords, "mode": "geodesic"},
                            },
                        ),
                        Instruction(
                            id=f"w{idx}_3",
                            opcode=Opcode.EXECUTE,
                            params={
                                "capability": "motor.interact",
                                "params": {"action": "unlock", "target": door_id},
                            },
                        ),
                    ],
                )

            for ep_idx, (door_name, xy) in enumerate(
                (("door_a1", [2, 5]), ("door_b2", [4, 5]), ("door_c3", [7, 5])),
                start=1,
            ):
                rec_out = learner.record_stream(
                    _make_wake_trace(ep_idx, door_name, xy),
                    success=True,
                    episode_epoch=ep_idx,
                    goal_verified=True,
                    trial_id=f"trial_{ep_idx}",
                    dependence_group=f"dep_group_{ep_idx}",
                )
                if not rec_out.accepted:
                    raise RuntimeError(f"LibraryLearner rejected wake trace {ep_idx}: {rec_out}")

            consolidation = learner.sleep_consolidation(
                system.tiered_workspace,
                require_behavioral_validation=False,
                require_durable_commit=False,
            )
            promoted_list = list(learner.promoted_skills.values())
            novel_trace = _make_wake_trace(4, "door_d4", [8, 5])
            rewritten = (
                rewrite_stream_with_library(novel_trace, promoted_list)
                if promoted_list
                else novel_trace
            )
            raw_cost, compressed_cost, mdl_gain = compute_mdl_gain(
                novel_trace.instructions, param_count=2, support_count=3
            )

            vectors.append(
                {
                    "category": "wake_sleep_library_learner",
                    "compressed_cost_3_episodes": round(float(compressed_cost), 6),
                    "folded_to_call": any(
                        ins.opcode == Opcode.CALL for ins in rewritten.instructions
                    ),
                    "id": "wake_sleep_lgg_mdl_and_call_rewrite",
                    "mdl_gain_3_episodes": round(float(mdl_gain), 6),
                    "promoted_skill_count": len(promoted_list),
                    "raw_cost_3_episodes": round(float(raw_cost), 6),
                    "rewritten_opcodes": [ins.opcode.value for ins in rewritten.instructions],
                    "sleep_summary_promoted": int(
                        consolidation.get("promoted_count", len(promoted_list))
                    ),
                }
            )
        finally:
            system.close()

    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 04 — Cortical World, Dirichlet TransitionKB & SSP Planning
# ═══════════════════════════════════════════════════════════════════════════


def _run_cortical_episode_trace(
    *,
    task_id: str,
    env_class_path: str,
    seed: int,
    max_budget: int,
    episodes: int = 1,
) -> list[dict[str, Any]]:
    env_cls = _load_env_class(env_class_path)
    out_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"pack04_{task_id}_s{seed}",
                memory_dir=tmp_dir,
                enable_grounding=True,
                enable_fuzzy_grounding=True,
                enable_fuzzy_reasoning=True,
                perception_mode="handcrafted",
            )
        )
        try:
            engine = system.engine
            prev_succ = False
            for ep_idx in range(episodes):
                if ep_idx > 0:
                    b_kind = (
                        EpisodeBoundaryKind.LEVEL_COMPLETE
                        if prev_succ
                        else EpisodeBoundaryKind.DEATH
                    )
                    engine.on_boundary(EpisodeBoundary(kind=b_kind, same_level=True))

                env = env_cls(max_steps=max_budget)
                obs = env.reset(seed=seed)
                lifter_state: dict[str, Any] = {}
                init_lifted = _lift_benchmark_observation(obs, dict(lifter_state))

                step_trace: list[dict[str, Any]] = []
                succ = False
                died = False
                exp_death = False
                steps_taken = 0

                for step_num in range(1, max_budget + 1):
                    steps_taken = step_num
                    lifted = _lift_benchmark_observation(obs, lifter_state)
                    raw_act = engine.step(lifted)
                    if isinstance(raw_act, tuple) and len(raw_act) > 1:
                        action, meta = raw_act[0], raw_act[1]
                    else:
                        action, meta = raw_act, {}

                    pre_obs = obs
                    calib_fn = getattr(engine, "is_action_calibrated", None)
                    pre_uncalib = (
                        (not calib_fn(action))
                        if (calib_fn is not None and callable(calib_fn))
                        else False
                    )

                    obs, reward, done, info = env.step(action)
                    branch_name = (
                        str((meta or {}).get("branch", "")) if isinstance(meta, Mapping) else ""
                    )
                    step_trace.append(
                        {
                            "action": action,
                            "branch": branch_name,
                            "done": bool(done),
                            "reward": round(float(reward), 6),
                            "step": step_num,
                        }
                    )
                    if done:
                        succ = bool(info.get("success", False) or reward > 0.5)
                        died = _is_death_outcome(succ, obs, info if isinstance(info, dict) else {})
                        exp_death = _is_exploration_death(
                            engine,
                            pre_obs,
                            action,
                            meta if isinstance(meta, dict) else None,
                            died,
                            "system",
                            pre_uncalibrated=pre_uncalib,
                        )
                        break

                prev_succ = succ
                theory = getattr(engine, "symbolic_theory", None)
                goal_feats = sorted(int(x) for x in getattr(theory, "goal_features", set()))
                lethal_feats = sorted(int(x) for x in getattr(theory, "lethal_features", set()))
                actuator_feats = sorted(int(x) for x in getattr(theory, "actuator_features", set()))

                out_records.append(
                    {
                        "available_actions": list(getattr(init_lifted, "available_actions", ())),
                        "category": "cortical_closed_loop_episode",
                        "died": died,
                        "env_class": env_class_path,
                        "episode_idx": ep_idx,
                        "exploration_death": exp_death,
                        "id": f"cortical_{task_id}_seed{seed}_ep{ep_idx}",
                        "initial_facts": dict(getattr(init_lifted, "facts", {})),
                        "learned_theory": {
                            "actuator_features": actuator_feats,
                            "goal_features": goal_feats,
                            "lethal_features": lethal_feats,
                        },
                        "max_budget": max_budget,
                        "seed": seed,
                        "step_trace": step_trace,
                        "steps": steps_taken,
                        "success": succ,
                        "task_id": task_id,
                    }
                )
        finally:
            system.close()

    return out_records


def _build_pack_04_vectors(profile: Literal["quick", "full"]) -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []
    if profile == "quick":
        specs: list[tuple[str, str, int, int, int]] = [
            ("grid_nav_dev", "benchmarks.envs.grid_nav.GridNavEnvironment", 10, 100, 2),
            (
                "continuous_reach_dev",
                "benchmarks.envs.continuous_reach.ContinuousReachEnvironment",
                50,
                60,
                1,
            ),
            (
                "symbolic_rules_dev",
                "benchmarks.envs.symbolic_rules.SymbolicRulesEnvironment",
                70,
                80,
                1,
            ),
            (
                "language_goal_dev",
                "benchmarks.envs.widened_dev_envs.LanguageGoalSelectEnv",
                1100,
                80,
                1,
            ),
        ]
    else:
        specs = []
        for yaml_name in ("dev.yaml", "widened_dev.yaml"):
            suite = yaml.safe_load((ROOT / "benchmarks" / "suites" / yaml_name).read_text("utf-8"))
            for task in suite.get("tasks", []):
                t_id = str(task["id"])
                e_cls = str(task["env_class"])
                budget = int(task.get("max_budget", 100))
                seeds = [int(s) for s in task.get("seeds", [])][:3]
                for idx, s in enumerate(seeds):
                    specs.append((t_id, e_cls, s, budget, 2 if idx == 0 else 1))

    for task_id, env_cls_path, seed, budget, eps in specs:
        vectors.extend(
            _run_cortical_episode_trace(
                task_id=task_id,
                env_class_path=env_cls_path,
                seed=seed,
                max_budget=budget,
                episodes=eps,
            )
        )
    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 05 — Multilingual Constructions (`en`/`si`/`ta`) & Out-of-Core Reading
# ═══════════════════════════════════════════════════════════════════════════


def _evaluate_language_case_expectations(
    case: Mapping[str, Any], response_text: str, is_success: bool
) -> bool:
    low = response_text.lower()
    if "expect_success" in case and bool(case["expect_success"]) != bool(is_success):
        return False
    any_subs = case.get("expect_substrings")
    if isinstance(any_subs, list) and any_subs:
        if not any(str(sub).lower() in low or str(sub) in response_text for sub in any_subs):
            return False
    all_subs = case.get("expect_all_substrings")
    if isinstance(all_subs, list) and all_subs:
        if not all(str(sub).lower() in low or str(sub) in response_text for sub in all_subs):
            return False
    return True


def _build_pack_05_vectors(profile: Literal["quick", "full"]) -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    # 1. Multilingual dialogue (`en` / `si` / `ta` / fuzzy hedges / OOV abstention)
    multilingual_suite = yaml.safe_load(
        (ROOT / "benchmarks" / "suites" / "language_multilingual_heldout.yaml").read_text("utf-8")
    )
    dev_lang_suite = yaml.safe_load(
        (ROOT / "benchmarks" / "suites" / "language_licc_dev_v1.yaml").read_text("utf-8")
    )
    selected_cases: list[dict[str, Any]] = list(multilingual_suite.get("cases", []))
    dev_cases = list(dev_lang_suite.get("cases", []))
    if profile == "quick":
        selected_cases.extend(dev_cases[:9])
    else:
        selected_cases.extend(dev_cases)
        en_heldout = yaml.safe_load(
            (ROOT / "benchmarks" / "suites" / "language_heldout.yaml").read_text("utf-8")
        )
        selected_cases.extend(list(en_heldout.get("cases", [])))

    with tempfile.TemporaryDirectory() as tmp_dir:
        system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="pack05_language",
                memory_dir=tmp_dir,
                enable_grounding=True,
                enable_fuzzy_grounding=True,
                enable_fuzzy_reasoning=True,
            )
        )
        try:
            for case in selected_cases:
                case_id = str(case["id"])
                utterance = str(case["utterance"])
                lang = case.get("language")
                group_session = str(case.get("group") or f"iso_{case_id}")
                turn = system.process_dialogue(
                    utterance,
                    speaker_id="conformance_user",
                    language=str(lang) if lang else None,
                    session_id=group_session,
                )
                resp_text = str(getattr(turn, "response_text", ""))
                is_succ = bool(getattr(turn, "is_success", False))
                passed_check = _evaluate_language_case_expectations(case, resp_text, is_succ)
                vectors.append(
                    {
                        "case_category": str(case.get("category", "general")),
                        "category": "multilingual_dialogue_turn",
                        "expect_abstention": bool(case.get("expect_abstention", False)),
                        "expect_all_substrings": list(case.get("expect_all_substrings", [])),
                        "expect_substrings": list(case.get("expect_substrings", [])),
                        "id": f"lang_{case_id}",
                        "is_success": is_succ,
                        "language": str(getattr(turn, "language", lang or "en")),
                        "passed_oracle_check": passed_check,
                        "response_text": resp_text,
                        "session_id": group_session,
                        "utterance": utterance,
                    }
                )
        finally:
            system.close()

    # 2. Out-of-Core HybridSpanIndex RRF parity vectors (Python vs Native Rust)
    py_idx = PythonHybridSpanIndex()
    native_idx = HybridSpanIndex(use_native=True)
    corpus_spans: list[tuple[str, str, str, int, str, tuple[str, ...]]] = [
        (
            "tenant_main",
            "sp_01",
            "doc_arch",
            0,
            "NativeHybridSpanIndex fuses exact substring, symbol postings, Okapi BM25, and TF-IDF with RRF.",
            ("NativeHybridSpanIndex", "HybridSpanIndex"),
        ),
        (
            "tenant_main",
            "sp_02",
            "doc_plan",
            1,
            "solve_stochastic_shortest_path computes Dirichlet risk Bellman backups for cortical planning.",
            ("solve_stochastic_shortest_path", "TransitionKnowledgeBase"),
        ),
        (
            "tenant_main",
            "sp_03",
            "doc_vm",
            0,
            "HCIRInterpreter executes twelve ISA v2 opcodes over working-memory registers $r0 through $r7.",
            ("HCIRInterpreter", "InstructionStream"),
        ),
        (
            "tenant_main",
            "sp_04",
            "doc_si",
            0,
            "බෝලය මේසය මත ඇත සහ පොත පෙට්ටිය තුළ ඇත.",
            (),
        ),
        (
            "tenant_main",
            "sp_05",
            "doc_ta",
            0,
            "பந்து மேசை மேல் உள்ளது மற்றும் புத்தகம் பெட்டி உள்ளே உள்ளது.",
            (),
        ),
        (
            "tenant_other",
            "sp_99",
            "doc_secret",
            0,
            "Foreign tenant confidential NativeHybridSpanIndex deployment credentials.",
            ("NativeHybridSpanIndex",),
        ),
    ]
    for tid, sid, did, ord_i, txt, syms in corpus_spans:
        py_idx.upsert_span(tid, sid, did, ord_i, txt, symbols=syms)
        native_idx.upsert_span(
            tenant_id=tid,
            span_id=sid,
            doc_id=did,
            ordinal=ord_i,
            text=txt,
            symbols=syms,
        )

    search_queries: list[tuple[str, str, str]] = [
        ("rrf_exact_and_symbol", "tenant_main", "NativeHybridSpanIndex RRF"),
        ("rrf_snake_case_identifier", "tenant_main", "stochastic shortest path Bellman"),
        ("rrf_vm_registers", "tenant_main", "ISA v2 opcodes registers"),
        ("rrf_unicode_sinhala", "tenant_main", "බෝලය මේසය"),
        ("rrf_tenant_isolation_negative", "tenant_main", "confidential deployment credentials"),
    ]
    for q_id, q_tenant, q_text in search_queries:
        py_hits = py_idx.query(q_tenant, q_text, top_k=5)
        nat_hits = native_idx.query(tenant_id=q_tenant, query_text=q_text, top_k=5)
        py_top_ids = [h[0] for h in py_hits]
        nat_top_ids = [h.span_id for h in nat_hits]
        if any(sid == "sp_99" for sid in py_top_ids) or any(sid == "sp_99" for sid in nat_top_ids):
            raise RuntimeError("Foreign tenant span leaked into tenant_main HybridSpanIndex query")
        if native_idx.is_native and py_top_ids[:1] != nat_top_ids[:1]:
            raise RuntimeError(
                f"HybridSpanIndex top-1 parity mismatch on {q_id}: py={py_top_ids} rust={nat_top_ids}"
            )
        vectors.append(
            {
                "category": "hybrid_span_index_rrf",
                "hits": [
                    {
                        "doc_id": h[1],
                        "ordinal": int(h[2]),
                        "rrf_score": round(float(h[3]), 6),
                        "span_id": h[0],
                    }
                    for h in py_hits
                ],
                "id": q_id,
                "native_verified": native_idx.is_native,
                "query_text": q_text,
                "tenant_id": q_tenant,
            }
        )

    # 3. Track T4 ReadingCurriculumIngestor deterministic proposition extraction
    reading_prose = (
        "A prism is an optical instrument. "
        "Friction causes thermal dissipation. "
        "Combustion requires oxygen. "
        "Catalysis enables rapid reaction."
    )
    extracted = extract_propositions_from_text(
        reading_prose,
        source_file="conformance_curriculum.md",
        include_extended=True,
    )
    triples = [
        {
            "obj": p.obj,
            "polarity": bool(p.polarity),
            "relation": p.relation,
            "subject": p.subject,
        }
        for p in extracted
    ]
    if not triples:
        raise RuntimeError("ReadingCurriculumIngestor failed to extract any propositions")

    vectors.append(
        {
            "category": "reading_curriculum_propositions",
            "extracted_triples": triples,
            "id": "t4_deterministic_proposition_extraction",
            "source_text": reading_prose,
        }
    )

    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Pack 06 — HTTP / WS / MCP Wire Contracts & Capability Closure Matrix
# ═══════════════════════════════════════════════════════════════════════════


def _build_pack_06_vectors() -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []

    ep_tsv = ROOT / "reports" / "migration-current" / "entrypoint_closure_211.tsv"
    with ep_tsv.open("r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh, delimiter="\t")):
            vectors.append(
                {
                    "admin_only": row["admin_only"].strip().lower() == "true",
                    "auth_mechanism": row["auth_mechanism"],
                    "auth_required": row["auth_required"].strip().lower() == "true",
                    "category": "wire_entrypoint_contract",
                    "detail": row["detail"],
                    "disposition": row["current_disposition"],
                    "entrypoint_id": row["entrypoint_id"],
                    "id": f"ep_{idx:03d}",
                    "path_or_symbol": row["path_or_symbol"],
                    "transport": row["transport"],
                }
            )

    cap_tsv = ROOT / "reports" / "migration-current" / "capability_closure_84.tsv"
    with cap_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            cap_name = row["capability_name"]
            vectors.append(
                {
                    "capability_name": cap_name,
                    "category": "vm_capability_contract",
                    "disposition": row["current_disposition"],
                    "effect_class": row["effect_class"],
                    "id": f"cap_{cap_name.replace('.', '_')}",
                    "seven_stage_gated": row["seven_stage_gated"].strip().lower() == "true",
                    "version": row["version"],
                }
            )

    shared_fix_path = ROOT / "tests" / "fixtures" / "parity_shared_fixture.json"
    shared_fix = json.loads(shared_fix_path.read_text(encoding="utf-8"))
    vectors.append(
        {
            "category": "shared_oracle_permission_and_replay_fixture",
            "fixture_blake3": blake3_hex(shared_fix_path.read_bytes()),
            "id": "shared_parity_v1_contract",
            "payload": shared_fix,
        }
    )

    return vectors


# ═══════════════════════════════════════════════════════════════════════════
# Component H — Non-Sealed Benchmark Manifests & Deterministic Env Snapshots
# ═══════════════════════════════════════════════════════════════════════════


def _export_benchmarks_and_env_snapshots(
    out_dir: Path, profile: Literal["quick", "full"]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bench_dst = out_dir / "benchmarks"
    bench_dst.mkdir(parents=True, exist_ok=True)
    suites_src = ROOT / "benchmarks" / "suites"

    manifest_entries: list[dict[str, Any]] = []
    for yaml_name in ALLOWED_BENCHMARK_YAML_FILES:
        if yaml_name in FORBIDDEN_HELDOUT_SUITES:
            raise AssertionError(f"Held-Out Anti-Tamper violation: forbidden suite {yaml_name}")
        src_path = suites_src / yaml_name
        raw_suite = yaml.safe_load(src_path.read_text(encoding="utf-8"))
        suite_id = src_path.stem
        if suite_id in FORBIDDEN_HELDOUT_SUITES:
            raise AssertionError(f"Held-Out Anti-Tamper violation: forbidden suite_id {suite_id}")

        dst_json = bench_dst / f"{suite_id}.json"
        dst_json.write_text(_strict_json_dumps(raw_suite, indent=2) + "\n", encoding="utf-8")
        items = raw_suite.get("tasks") or raw_suite.get("cases") or []
        manifest_entries.append(
            {
                "bytes": dst_json.stat().st_size,
                "item_count": len(items),
                "rel_path": f"benchmarks/{dst_json.name}",
                "sha256": _file_sha256(dst_json),
                "split": str(raw_suite.get("split", suite_id)),
                "suite_id": suite_id,
            }
        )

    # Export seeded initial observation snapshots for dev & widened_dev
    seed_limit = 2 if profile == "quick" else 20
    snapshots: list[dict[str, Any]] = []
    for yaml_name in ("dev.yaml", "widened_dev.yaml"):
        raw_suite = yaml.safe_load((suites_src / yaml_name).read_text(encoding="utf-8"))
        for task in raw_suite.get("tasks", []):
            task_id = str(task["id"])
            env_class_path = str(task["env_class"])
            max_budget = int(task.get("max_budget", 100))
            env_cls = _load_env_class(env_class_path)
            for seed in [int(s) for s in task.get("seeds", [])][:seed_limit]:
                env = env_cls(max_steps=max_budget)
                obs = env.reset(seed=seed)
                lifted = _lift_benchmark_observation(obs, {})
                oracle_fn = getattr(env, "get_oracle_action", None)
                first_oracle = oracle_fn() if callable(oracle_fn) else None
                raw_lattice = getattr(obs, "lattice", None)
                if raw_lattice is None:
                    raw_lattice = getattr(obs, "grid", None)
                snap_payload = {
                    "available_actions": list(getattr(lifted, "available_actions", ())),
                    "env_class": env_class_path,
                    "facts": dict(getattr(lifted, "facts", {})),
                    "first_oracle_action": first_oracle,
                    "lattice": raw_lattice,
                    "max_budget": max_budget,
                    "seed": seed,
                    "task_id": task_id,
                }
                snap_digest = blake3_hex(_strict_json_dumps(snap_payload).encode("utf-8"))
                snapshots.append(
                    {
                        **snap_payload,
                        "id": f"snap_{task_id}_seed{seed}",
                        "initial_obs_blake3": snap_digest,
                    }
                )

    snap_path = bench_dst / "env_seed_snapshots.jsonl"
    snap_meta = _write_jsonl(snap_path, snapshots)
    snapshot_summary = {
        "rel_path": "benchmarks/env_seed_snapshots.jsonl",
        **snap_meta,
    }
    return manifest_entries, snapshot_summary


# ═══════════════════════════════════════════════════════════════════════════
# Top-Level Export & Cryptographic Bundle Verification
# ═══════════════════════════════════════════════════════════════════════════


def export_conformance_bundle(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    profile: Literal["quick", "full"] = "quick",
) -> dict[str, Any]:
    """Export all 6 conformance packs, `.hcir` seeds, and non-sealed benchmark manifests."""
    if profile not in ("quick", "full"):
        raise ValueError(f"Unsupported profile {profile!r}; expected 'quick' or 'full'")

    out_path = Path(out_dir).resolve()
    if (
        out_path == (ROOT / "reports" / "heldout").resolve()
        or (ROOT / "reports" / "heldout").resolve() in out_path.parents
    ):
        raise ValueError("Refusing to write inside sealed reports/heldout directory")

    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    seed_entries, seed_vectors = _export_seed_files(out_path)

    pack_builders: tuple[tuple[str, list[dict[str, Any]]], ...] = (
        ("01_codec_and_seed", _build_pack_01_vectors(seed_vectors)),
        ("02_graph_and_kernel_tx", _build_pack_02_vectors()),
        ("03_vm_isa_v2_traces", _build_pack_03_vectors()),
        ("04_cortical_world_and_ssp", _build_pack_04_vectors(profile)),
        ("05_language_and_reading", _build_pack_05_vectors(profile)),
        ("06_http_ws_mcp_wire", _build_pack_06_vectors()),
    )

    pack_entries: list[dict[str, Any]] = []
    for pack_id, records in pack_builders:
        rel_path = f"conformance/{pack_id}/vectors.jsonl"
        meta = _write_jsonl(out_path / rel_path, records)
        pack_entries.append(
            {
                "pack_id": pack_id,
                "rel_path": rel_path,
                **meta,
            }
        )

    bench_entries, snapshot_summary = _export_benchmarks_and_env_snapshots(out_path, profile)

    manifest: dict[str, Any] = {
        "benchmark_manifests": bench_entries,
        "env_seed_snapshots": snapshot_summary,
        "packs": pack_entries,
        "profile": profile,
        "python_oracle_git_sha": _git_head_sha(),
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "seed_files": seed_entries,
        "total_conformance_vectors": sum(int(p["record_count"]) for p in pack_entries),
    }

    manifest_path = out_path / "MANIFEST.json"
    manifest_path.write_text(_strict_json_dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _check_digest_fields(obj: Any, context: str, errors: list[str]) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k.endswith("_blake3") or k == "sha256":
                if not isinstance(v, str) or not HEX64_RE.match(v):
                    errors.append(f"{context}: invalid 64-hex digest for {k!r}: {v!r}")
            else:
                _check_digest_fields(v, context, errors)
    elif isinstance(obj, list):
        for item in obj:
            _check_digest_fields(item, context, errors)
    elif isinstance(obj, float) and not math.isfinite(obj):
        errors.append(f"{context}: non-finite float encountered")


def verify_conformance_bundle(out_dir: Path = DEFAULT_OUT_DIR) -> tuple[bool, list[str]]:
    """Verify SHA-256 integrity, JSONL schemas, BLAKE3 digests, and anti-tamper rules."""
    out_path = Path(out_dir).resolve()
    errors: list[str] = []

    manifest_path = out_path / "MANIFEST.json"
    if not manifest_path.is_file():
        return False, [f"Missing MANIFEST.json in {out_path}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Failed to parse MANIFEST.json: {exc}"]

    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version {manifest.get('schema_version')!r} != {BUNDLE_SCHEMA_VERSION!r}"
        )

    # Anti-tamper check on benchmarks directory and manifest entries
    bench_dir = out_path / "benchmarks"
    if bench_dir.is_dir():
        for fpath in sorted(bench_dir.iterdir()):
            if fpath.name in FORBIDDEN_HELDOUT_SUITES or fpath.stem in FORBIDDEN_HELDOUT_SUITES:
                errors.append(
                    f"Held-Out Anti-Tamper violation: forbidden file {fpath.name} present in benchmarks/"
                )

    for b_entry in manifest.get("benchmark_manifests", []):
        suite_id = str(b_entry.get("suite_id", ""))
        rel_path = str(b_entry.get("rel_path", ""))
        if suite_id in FORBIDDEN_HELDOUT_SUITES or Path(rel_path).name in FORBIDDEN_HELDOUT_SUITES:
            errors.append(
                f"Held-Out Anti-Tamper violation: forbidden suite {suite_id!r} in MANIFEST.json"
            )
        target = out_path / rel_path
        if not target.is_file():
            errors.append(f"Missing benchmark manifest file: {rel_path}")
            continue
        if target.stat().st_size != int(b_entry.get("bytes", -1)):
            errors.append(f"Byte-size mismatch on {rel_path}")
        if _file_sha256(target) != b_entry.get("sha256"):
            errors.append(f"SHA-256 mismatch on {rel_path}")

    # Verify seed files
    seed_files = manifest.get("seed_files", [])
    if not seed_files:
        errors.append("MANIFEST.json contains zero seed_files")
    for s_entry in seed_files:
        rel_path = str(s_entry.get("rel_path", ""))
        target = out_path / rel_path
        if not target.is_file():
            errors.append(f"Missing seed file: {rel_path}")
            continue
        if target.stat().st_size != int(s_entry.get("bytes", -1)):
            errors.append(f"Byte-size mismatch on {rel_path}")
        if _file_sha256(target) != s_entry.get("sha256"):
            errors.append(f"SHA-256 mismatch on {rel_path}")
        _check_digest_fields(s_entry, rel_path, errors)

    # Verify all 6 conformance JSONL packs
    packs = manifest.get("packs", [])
    seen_pack_ids = [str(p.get("pack_id", "")) for p in packs]
    if tuple(seen_pack_ids) != EXPECTED_PACK_IDS:
        errors.append(f"Pack list {seen_pack_ids} != expected {list(EXPECTED_PACK_IDS)}")

    for p_entry in packs:
        pack_id = str(p_entry.get("pack_id", ""))
        rel_path = str(p_entry.get("rel_path", ""))
        target = out_path / rel_path
        if not target.is_file():
            errors.append(f"Missing conformance pack file: {rel_path}")
            continue
        if target.stat().st_size != int(p_entry.get("bytes", -1)):
            errors.append(f"Byte-size mismatch on {rel_path}")
        if _file_sha256(target) != p_entry.get("sha256"):
            errors.append(f"SHA-256 mismatch on {rel_path}")

        lines = [ln for ln in target.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != int(p_entry.get("record_count", -1)):
            errors.append(
                f"Record count mismatch on {rel_path}: actual={len(lines)} manifest={p_entry.get('record_count')}"
            )
        if len(lines) < 4:
            errors.append(f"Pack {pack_id} has fewer than 4 conformance vectors ({len(lines)})")

        seen_ids: set[str] = set()
        for line_no, raw_line in enumerate(lines, start=1):
            try:
                rec = json.loads(
                    raw_line,
                    parse_constant=lambda c: (_ for _ in ()).throw(
                        ValueError(f"Forbidden JSON constant {c}")
                    ),
                )
            except Exception as exc:
                errors.append(f"{rel_path}:{line_no}: invalid JSONL record: {exc}")
                continue
            rec_id = rec.get("id")
            if not isinstance(rec_id, str) or not rec_id.strip():
                errors.append(f"{rel_path}:{line_no}: missing non-empty string 'id'")
            elif rec_id in seen_ids:
                errors.append(f"{rel_path}:{line_no}: duplicate vector id {rec_id!r}")
            else:
                seen_ids.add(rec_id)
            if not isinstance(rec.get("category"), str) or not rec["category"].strip():
                errors.append(f"{rel_path}:{line_no}: missing non-empty 'category'")
            _check_digest_fields(rec, f"{rel_path}:{line_no}", errors)

    # Verify env_seed_snapshots.jsonl
    snap_meta = manifest.get("env_seed_snapshots", {})
    snap_rel = str(snap_meta.get("rel_path", ""))
    snap_target = out_path / snap_rel
    if not snap_rel or not snap_target.is_file():
        errors.append(f"Missing env_seed_snapshots file: {snap_rel!r}")
    else:
        if snap_target.stat().st_size != int(snap_meta.get("bytes", -1)):
            errors.append(f"Byte-size mismatch on {snap_rel}")
        if _file_sha256(snap_target) != snap_meta.get("sha256"):
            errors.append(f"SHA-256 mismatch on {snap_rel}")
        snap_lines = [
            ln for ln in snap_target.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if len(snap_lines) != int(snap_meta.get("record_count", -1)):
            errors.append(f"Record count mismatch on {snap_rel}")

    return len(errors) == 0, errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export or verify a Pure-Rust Conformance & Benchmark Bundle."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Target bundle output directory (default: build/rust_conformance_bundle)",
    )
    parser.add_argument(
        "--profile",
        choices=("quick", "full"),
        default="quick",
        help="Vector sampling profile ('quick' for CI/unit checks, 'full' for multi-seed export)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing conformance bundle without regenerating it",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_only:
        ok, errs = verify_conformance_bundle(args.out_dir)
        print(
            _strict_json_dumps(
                {"errors": errs, "ok": ok, "out_dir": str(args.out_dir.resolve())},
                indent=2,
            )
        )
        return 0 if ok else 1

    manifest = export_conformance_bundle(args.out_dir, profile=args.profile)
    ok, errs = verify_conformance_bundle(args.out_dir)
    summary = {
        "benchmark_suites": len(manifest["benchmark_manifests"]),
        "env_seed_snapshots": manifest["env_seed_snapshots"]["record_count"],
        "errors": errs,
        "ok": ok,
        "out_dir": str(args.out_dir.resolve()),
        "packs": {p["pack_id"]: p["record_count"] for p in manifest["packs"]},
        "profile": manifest["profile"],
        "python_oracle_git_sha": manifest["python_oracle_git_sha"],
        "seed_files": len(manifest["seed_files"]),
        "total_conformance_vectors": manifest["total_conformance_vectors"],
    }
    print(_strict_json_dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
