"""Word-Blind Pragmatic Dialogue Unifier, Realizer & Bottom-Up Learner (C2/C4b).

Zero hardcoded natural-language lexical lists exist in this module:
- All conversational templates, trigger tokens, and responses live exclusively in
  ``ConstructionNode(intent_type="converse")`` nodes stored inside ``TieredWorkspace``
  (hydrated from ``.hcir`` seeds or induced from experience).
- Matching & surface anti-unification delegate to Rust ``hbllm_concept_extract``
  (with pure-Python parity fallback when the native module is absent).
- Induced constructions + executable ``SkillNode``s are committed transactionally via
  ``commit_operations`` with strict ``tenant_id`` isolation and ADR 009 taint tagging.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import (
    CognitiveGraph,
    ConstructionNode,
    HCIRNodeType,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.language.core.dialogue_state import DialogueContextSnapshot, DialogueStateManager
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel

logger = logging.getLogger(__name__)

_STRIP_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~؟。、！？…—–“”‘’«»¿¡।"
_SLOT_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_]+)(\?)?\}")
_TRUSTED_SEED_AUTHORS = frozenset(
    {"core_seed", "constructions_seed", "hcir_seed_loader", "system", "hcir_seed"}
)
_ACTIVE_LIFECYCLES = frozenset({NodeLifecycle.ACTIVE, NodeLifecycle.VALIDATED})
_SAFE_PERSIST_SLOTS = frozenset(
    {"speaker_name", "speaker_mood", "preferred_language", "preferred_topic"}
)
_UNSAFE_TEMPLATE_RE = re.compile(
    r"(?:\bcapability\s*:|motor\.[a-z_]+|kernel\.[a-z_]+|system\.[a-z_]+|\{![a-z_]+|<script|\bEXECUTE\b)",
    re.IGNORECASE,
)


def _tokenize_surface(text: str) -> list[tuple[str, str]]:
    """Tokenize arbitrary Unicode script into ``(norm, raw)`` tuples preserving Indic marks."""
    tokens: list[tuple[str, str]] = []
    for part in text.split():
        trimmed = part.strip(_STRIP_PUNCT)
        if trimmed:
            tokens.append((trimmed.lower(), trimmed))
    return tokens


@dataclass(frozen=True)
class MatchBudget:
    """Deterministic resource bounds for bounded chart/DP construction matching."""

    max_input_bytes: int = 32_768
    max_tokens: int = 128
    max_template_parts: int = 32
    max_slots: int = 8
    max_templates: int = 1_000
    max_steps: int = 4_096
    max_pairs: int = 2_000


@dataclass
class MatchStats:
    """Telemetry recorded during bounded native or Python construction matching."""

    budget_exceeded: bool = False
    reason: str = ""
    steps_used: int = 0
    templates_evaluated: int = 0
    truncated_templates: int = 0
    rejected_duplicate_slot_templates: int = 0
    truncated_tokens: bool = False


def _parse_template_parts_checked(
    template: str,
) -> tuple[list[tuple[str, str, bool]], bool, int]:
    """Return ``(parts, has_duplicate_slot, slot_count)`` validating unique slot names."""
    parts: list[tuple[str, str, bool]] = []
    seen_slots: set[str] = set()
    has_duplicate_slot = False
    slot_count = 0
    for raw_part in template.split():
        s = raw_part.strip()
        if s.startswith("{") and s.endswith("}") and len(s) > 2:
            inner = s[1:-1]
            optional = inner.endswith("?")
            name = (inner[:-1] if optional else inner).strip()
            if name:
                norm_slot = name.lower()
                if norm_slot in seen_slots:
                    has_duplicate_slot = True
                seen_slots.add(norm_slot)
                slot_count += 1
                parts.append(("slot", name, optional))
                continue
        for norm, _ in _tokenize_surface(s):
            parts.append(("lit", norm, False))
    return parts, has_duplicate_slot, slot_count


def _parse_template_parts(template: str) -> list[tuple[str, str, bool]]:
    """Return list of ``(kind, value, optional)`` where kind is ``'slot'`` or ``'lit'``."""
    return _parse_template_parts_checked(template)[0]


_STEP_EXCEEDED = -1


def _match_parts_memoized(
    parts: list[tuple[str, str, bool]],
    p_idx: int,
    tokens: list[tuple[str, str]],
    t_idx: int,
    bindings: list[tuple[str, str]],
    failed_states: set[tuple[int, int]],
    step_state: list[int],
    max_steps: int,
) -> int:
    """Memoized bounded chart matcher matching Rust ``match_parts_memoized`` semantics.

    Returns ``1`` on match, ``0`` on mismatch, or ``_STEP_EXCEEDED`` (`-1`) if ``max_steps`` hit.
    """
    if step_state[0] >= max_steps:
        return _STEP_EXCEEDED
    step_state[0] += 1

    if p_idx == len(parts):
        return 1 if t_idx == len(tokens) else 0

    state_key = (p_idx, t_idx)
    if state_key in failed_states:
        return 0

    rem_min_tokens = sum(1 if k == "lit" else (0 if opt else 1) for k, _, opt in parts[p_idx:])
    if t_idx + rem_min_tokens > len(tokens):
        failed_states.add(state_key)
        return 0

    kind, val, optional = parts[p_idx]
    if kind == "lit":
        if t_idx < len(tokens) and tokens[t_idx][0] == val:
            res = _match_parts_memoized(
                parts, p_idx + 1, tokens, t_idx + 1, bindings, failed_states, step_state, max_steps
            )
            if res == 0:
                failed_states.add(state_key)
            return res
        failed_states.add(state_key)
        return 0

    rem_lits = sum(1 for k, _, _ in parts[p_idx + 1 :] if k == "lit")
    max_end = max(t_idx, len(tokens) - rem_lits)
    if p_idx + 1 == len(parts):
        span = max(0, len(tokens) - t_idx)
        lengths = [0] if (optional and span == 0) else ([span] if span >= 1 else [])
    else:
        lengths = [end - t_idx for end in range(t_idx + 1, max_end + 1)]
        if optional:
            lengths.append(0)

    for span_len in lengths:
        saved = len(bindings)
        if span_len > 0:
            captured = " ".join(tokens[i][1] for i in range(t_idx, t_idx + span_len))
            bindings.append((val, captured))
        res = _match_parts_memoized(
            parts,
            p_idx + 1,
            tokens,
            t_idx + span_len,
            bindings,
            failed_states,
            step_state,
            max_steps,
        )
        if res == 1:
            return 1
        del bindings[saved:]
        if res == _STEP_EXCEEDED:
            return _STEP_EXCEEDED
    failed_states.add(state_key)
    return 0


def _py_match_construction_templates_bounded(
    utterance: str,
    templates: list[tuple[str, str, list[str], float]],
    min_score: float,
    budget: MatchBudget | None = None,
) -> tuple[list[tuple[str, float, bool, list[tuple[str, str]]]], MatchStats]:
    """Bounded pure-Python parity matcher mirroring Rust ``match_construction_templates_bounded``."""
    cfg = budget or MatchBudget()
    stats = MatchStats()
    raw_bytes = len(utterance.encode("utf-8", errors="ignore"))
    if raw_bytes > cfg.max_input_bytes:
        stats.budget_exceeded = True
        stats.reason = f"input_bytes_exceeded:{raw_bytes}>{cfg.max_input_bytes}"
        return [], stats

    utt_tokens = _tokenize_surface(utterance)
    if not utt_tokens:
        return [], stats
    if len(utt_tokens) > cfg.max_tokens:
        stats.budget_exceeded = True
        stats.truncated_tokens = True
        stats.reason = f"input_tokens_exceeded:{len(utt_tokens)}>{cfg.max_tokens}"
        return [], stats

    utt_norms = [n for n, _ in utt_tokens]
    utt_set = set(utt_norms)
    results: list[tuple[str, float, bool, list[tuple[str, str]]]] = []
    eval_limit = min(len(templates), cfg.max_templates)
    if len(templates) > cfg.max_templates:
        stats.budget_exceeded = True
        stats.truncated_templates = len(templates) - cfg.max_templates
        if not stats.reason:
            stats.reason = f"templates_exceeded:{len(templates)}>{cfg.max_templates}"

    for cxn_id, syntactic_template, triggers, prior_weight in templates[:eval_limit]:
        stats.templates_evaluated += 1
        best_base = 0.0
        best_exact = False
        best_bindings: list[tuple[str, str]] = []

        parts, has_dup_slot, slot_count = _parse_template_parts_checked(syntactic_template)
        if has_dup_slot:
            stats.rejected_duplicate_slot_templates += 1
            continue
        if parts:
            if len(parts) > cfg.max_template_parts or slot_count > cfg.max_slots:
                stats.budget_exceeded = True
                stats.truncated_templates += 1
                if not stats.reason:
                    stats.reason = (
                        f"template_complexity_exceeded:parts={len(parts)}/slots={slot_count}"
                    )
                continue
            lit_count = sum(1 for k, _, _ in parts if k == "lit")
            bindings: list[tuple[str, str]] = []
            failed_states: set[tuple[int, int]] = set()
            step_state = [0]
            status = _match_parts_memoized(
                parts, 0, utt_tokens, 0, bindings, failed_states, step_state, cfg.max_steps
            )
            stats.steps_used += step_state[0]
            if status == 1:
                if lit_count > 0:
                    best_base = 1.0 if slot_count == 0 else 0.96
                    best_exact = True
                    best_bindings = bindings
                elif slot_count > 0 and not triggers:
                    best_base = 0.58
                    best_exact = False
                    best_bindings = bindings
            elif status == _STEP_EXCEEDED:
                stats.budget_exceeded = True
                stats.truncated_templates += 1
                if not stats.reason:
                    stats.reason = f"dp_step_budget_exceeded:{cfg.max_steps}"

        for trig in triggers[:64]:
            trig_toks = [n for n, _ in _tokenize_surface(trig)]
            if not trig_toks or len(trig_toks) > cfg.max_tokens:
                continue
            if utt_norms == trig_toks:
                if 1.0 > best_base:
                    best_base = 1.0
                    best_exact = True
                    best_bindings = []
            elif len(trig_toks) <= len(utt_norms) and any(
                utt_norms[i : i + len(trig_toks)] == trig_toks
                for i in range(len(utt_norms) - len(trig_toks) + 1)
            ):
                coverage = len(trig_toks) / max(1, len(utt_norms))
                score = min(0.88, 0.72 + 0.16 * coverage)
                if score > best_base:
                    best_base = score
                    best_exact = False
            else:
                trig_set = set(trig_toks)
                inter = len(utt_set & trig_set)
                if inter > 0:
                    jaccard = inter / max(1, len(utt_set | trig_set))
                    score = min(0.84, 0.50 + 0.35 * jaccard)
                    if score > best_base:
                        best_base = score

        if best_base >= min_score:
            p = min(1.0, max(0.0, prior_weight))
            final_score = (
                (0.95 + 0.05 * p)
                if (best_exact and abs(best_base - 1.0) < 1e-9)
                else (best_base * (0.85 + 0.15 * p))
            )
            results.append((cxn_id, final_score, best_exact, best_bindings))

    results.sort(key=lambda item: (-int(item[2]), -item[1], item[0]))
    return results, stats


def _py_match_construction_templates(
    utterance: str,
    templates: list[tuple[str, str, list[str], float]],
    min_score: float,
) -> list[tuple[str, float, bool, list[tuple[str, str]]]]:
    """Pure-Python parity fallback matching Rust ``match_construction_templates``."""
    return _py_match_construction_templates_bounded(utterance, templates, min_score)[0]


def _py_anti_unify_surface_pairs(
    pairs: list[tuple[str, str]],
    min_support: int = 2,
) -> list[tuple[str, list[str], int]]:
    """Pure-Python parity fallback matching Rust ``anti_unify_surface_pairs``."""
    threshold = max(1, min_support)
    max_pairs = MatchBudget().max_pairs
    bounded_pairs = pairs[:max_pairs]
    exact_clusters: dict[str, list[str]] = defaultdict(list)
    tokenized_pairs: list[tuple[list[tuple[str, str]], str]] = []

    for inp, rep in bounded_pairs:
        if len(inp) > 8_192 or len(rep) > 8_192:
            continue
        toks = _tokenize_surface(inp)
        rep_clean = rep.strip()
        if not toks or len(toks) > 64 or not rep_clean:
            continue
        norm_key = " ".join(n for n, _ in toks)
        exact_clusters[norm_key].append(rep_clean)
        tokenized_pairs.append((toks, rep_clean))

    out: list[tuple[str, list[str], int]] = []
    seen_templates: set[str] = set()
    for norm_key, reps in exact_clusters.items():
        if len(reps) >= threshold:
            seen_templates.add(norm_key)
            counts = Counter(reps)
            ranked = [r for r, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
            out.append((norm_key, ranked, len(reps)))

    by_len: dict[int, list[tuple[list[tuple[str, str]], str]]] = defaultdict(list)
    for item in tokenized_pairs:
        if 2 <= len(item[0]) <= 12:
            by_len[len(item[0])].append(item)

    for tok_len, items in by_len.items():
        if len(items) < threshold:
            continue
        buckets: dict[tuple[int, str], list[tuple[list[tuple[str, str]], str]]] = defaultdict(list)
        for toks, rep in items:
            buckets[(0, toks[0][0])].append((toks, rep))
            if tok_len > 1:
                buckets[(tok_len - 1, toks[-1][0])].append((toks, rep))
        for bucket in buckets.values():
            if len(bucket) < threshold:
                continue
            if len({" ".join(n for n, _ in t) for t, _ in bucket}) < 2:
                continue
            slot_positions: list[int] = []
            tpl_parts: list[str] = []
            lit_count = 0
            for pos in range(tok_len):
                first = bucket[0][0][pos][0]
                if all(t[pos][0] == first for t, _ in bucket):
                    tpl_parts.append(first)
                    lit_count += 1
                else:
                    s_idx = len(slot_positions)
                    slot_positions.append(pos)
                    tpl_parts.append(f"{{slot_{s_idx}}}")
            if lit_count == 0 or not (1 <= len(slot_positions) <= 2):
                continue
            tpl = " ".join(tpl_parts)
            if tpl in seen_templates:
                continue
            seen_templates.add(tpl)
            rep_counts: Counter[str] = Counter()
            for toks, rep in bucket:
                gen_rep = rep
                for s_idx, pos in enumerate(slot_positions):
                    val_norm, val_raw = toks[pos]
                    gen_rep = re.sub(
                        re.escape(val_raw),
                        f"{{slot_{s_idx}}}",
                        gen_rep,
                        count=1,
                        flags=re.IGNORECASE,
                    )
                    _ = val_norm
                rep_counts[gen_rep] += 1
            ranked_reps = [
                r for r, _ in sorted(rep_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
            ]
            out.append((tpl, ranked_reps, len(bucket)))

    out.sort(key=lambda item: (-item[2], item[0]))
    return out


def _call_rust_match_bounded(
    utterance: str,
    templates: list[tuple[str, str, list[str], float]],
    min_score: float,
    budget: MatchBudget | None = None,
) -> tuple[list[tuple[str, float, bool, list[tuple[str, str]]]], MatchStats]:
    cfg = budget or MatchBudget()
    try:
        import hbllm_concept_extract  # type: ignore[import-not-found]

        bounded_fn = getattr(hbllm_concept_extract, "match_construction_templates_bounded", None)
        if bounded_fn is not None:
            matches, raw_stats = bounded_fn(
                utterance,
                templates,
                float(min_score),
                int(cfg.max_input_bytes),
                int(cfg.max_tokens),
                int(cfg.max_template_parts),
                int(cfg.max_slots),
                int(cfg.max_templates),
                int(cfg.max_steps),
            )
            stats = MatchStats(
                budget_exceeded=bool(raw_stats[0]),
                reason=str(raw_stats[1]),
                steps_used=int(raw_stats[2]),
                templates_evaluated=int(raw_stats[3]),
                truncated_templates=int(raw_stats[4]),
                rejected_duplicate_slot_templates=int(raw_stats[5]),
                truncated_tokens=bool(raw_stats[6]),
            )
            return list(matches), stats
        fn = getattr(hbllm_concept_extract, "match_construction_templates", None)
        if fn is not None:
            return list(fn(utterance, templates, float(min_score))), MatchStats(
                templates_evaluated=min(len(templates), cfg.max_templates)
            )
    except ImportError as exc:
        logger.debug(
            "Rust match_construction_templates unavailable, using Python fallback: %s", exc
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        # Native validation/budget failure must NOT trigger an unbounded Python retry.
        return [], MatchStats(budget_exceeded=True, reason=f"native_error:{exc}")
    return _py_match_construction_templates_bounded(utterance, templates, min_score, cfg)


def _call_rust_match(
    utterance: str,
    templates: list[tuple[str, str, list[str], float]],
    min_score: float,
) -> list[tuple[str, float, bool, list[tuple[str, str]]]]:
    return _call_rust_match_bounded(utterance, templates, min_score)[0]


def _call_rust_anti_unify(
    pairs: list[tuple[str, str]],
    min_support: int,
) -> list[tuple[str, list[str], int]]:
    try:
        import hbllm_concept_extract  # type: ignore[import-not-found]

        fn = getattr(hbllm_concept_extract, "anti_unify_surface_pairs", None)
        if fn is not None:
            return list(fn(pairs, int(min_support)))
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Rust anti_unify_surface_pairs unavailable, using Python fallback: %s", exc)
    return _py_anti_unify_surface_pairs(pairs, min_support)


@dataclass(frozen=True)
class ConstructionMatch:
    """Matched conversational ConstructionNode and bound surface slots."""

    construction: ConstructionNode
    score: float
    exact_match: bool
    bindings: dict[str, str]


@dataclass(frozen=True)
class PragmaticTurnResult:
    """Resolved pragmatic response and recorded conversational provenance."""

    pragmatic_act: str
    response_text: str
    construction_id: str
    score: float
    bindings: dict[str, str]
    is_fallback: bool
    episode_id: str | None
    plan_payload: dict[str, Any] | None = field(default=None, repr=False, compare=False)


class PragmaticDialogueEngine:
    """Word-blind conversational matcher, realizer, and bottom-up construction learner."""

    def __init__(
        self,
        *,
        graph: CognitiveGraph,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        dialogue_state: DialogueStateManager | None = None,
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace
        self._dialogue_state = dialogue_state or DialogueStateManager(
            graph=graph, workspace=workspace, tiered_workspace=tiered_workspace
        )
        self._cxn_index_cache: dict[
            tuple[str, str], tuple[tuple[tuple[int, int], ...], list[ConstructionNode]]
        ] = {}
        self.last_match_stats: MatchStats = MatchStats()

    def sync_tiered_workspace(self, tiered_workspace: Any | None) -> None:
        """Attach or refresh the TieredWorkspace reference."""
        if tiered_workspace is not None:
            self._tiered_workspace = tiered_workspace
            self._dialogue_state.sync_tiered_workspace(tiered_workspace)

    def _candidate_graphs(self) -> list[CognitiveGraph]:
        graphs: list[CognitiveGraph] = []
        seen: set[int] = set()
        if self._tiered_workspace is not None:
            for tier_name in ("working_state", "persistent", "brain"):
                ws = getattr(self._tiered_workspace, tier_name, None)
                g = getattr(ws, "graph", None)
                if g is not None and id(g) not in seen:
                    graphs.append(g)
                    seen.add(id(g))
        ws_graph = getattr(self._workspace, "graph", None)
        if ws_graph is not None and id(ws_graph) not in seen:
            graphs.append(ws_graph)
            seen.add(id(ws_graph))
        if id(self._graph) not in seen:
            graphs.append(self._graph)
        return graphs

    def _learning_target(self) -> tuple[Any | None, Any | None]:
        """Return ``(workspace, grant)`` for durable construction & skill commits."""
        if self._tiered_workspace is not None:
            target = (
                getattr(self._tiered_workspace, "persistent", None)
                or getattr(self._tiered_workspace, "working_state", None)
                or self._workspace
            )
            grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
                target, "system_grant", None
            )
            return target, grant
        if self._workspace is not None:
            return self._workspace, getattr(self._workspace, "system_grant", None)
        return None, None

    @staticmethod
    def _is_verified_system_seed(node: ConstructionNode, *, tenant_id: str | None = None) -> bool:
        """Accept system seeds ONLY when tenant/security/provenance are all verified."""
        node_scope = getattr(node, "scope", None)
        node_tenant = getattr(node_scope, "tenant_id", "default")
        sec_level = getattr(node_scope, "security_level", SecurityLevel.USER)
        author = str(getattr(getattr(node, "provenance", None), "created_by", "") or "")
        allowed_tenants = {"default", "system"}
        if tenant_id:
            allowed_tenants.add(tenant_id)
        return (
            sec_level == SecurityLevel.SYSTEM
            and node_tenant in allowed_tenants
            and author in _TRUSTED_SEED_AUTHORS
            and "quarantined_construction" not in node.tags
        )

    def _collect_converse_constructions(
        self, *, language: str, tenant_id: str
    ) -> list[ConstructionNode]:
        """Collect active, non-quarantined conversational ConstructionNodes with revision caching."""
        cand_graphs = self._candidate_graphs()
        rev_sig = tuple((id(g), int(getattr(g, "_revision", 0))) for g in cand_graphs)
        cache_key = (language, tenant_id)
        cached = self._cxn_index_cache.get(cache_key)
        if cached is not None and cached[0] == rev_sig:
            return list(cached[1])

        visible: dict[str, tuple[int, ConstructionNode]] = {}
        for g in cand_graphs:
            for node in g.nodes_by_type(HCIRNodeType.CONSTRUCTION):
                if not isinstance(node, ConstructionNode):
                    continue
                if node.intent_type != "converse":
                    continue
                if getattr(node, "lifecycle", None) not in _ACTIVE_LIFECYCLES:
                    continue
                if "quarantined_construction" in (node.tags or ()):
                    continue
                mapping = node.semantic_mapping or {}
                if mapping.get("quarantined") or getattr(
                    getattr(node, "provenance", None), "non_executable", False
                ):
                    continue
                if node.language not in (language, "*", ""):
                    continue
                node_scope = getattr(node, "scope", None)
                node_tenant = getattr(node_scope, "tenant_id", "default")
                is_system_seed = self._is_verified_system_seed(node)
                if node_tenant != tenant_id and not is_system_seed:
                    continue
                # Strip poisoned templates containing capability/tool escalation markers
                templates = self._candidate_templates_for(node)
                if any(_UNSAFE_TEMPLATE_RE.search(t) for t in templates):
                    continue
                rank = 2 if node_tenant == tenant_id else 1
                prev = visible.get(node.id)
                if prev is None or rank >= prev[0]:
                    visible[node.id] = (rank, node)
        out = [pair[1] for pair in visible.values()]
        if len(self._cxn_index_cache) >= 128:
            self._cxn_index_cache.pop(next(iter(self._cxn_index_cache)))
        self._cxn_index_cache[cache_key] = (rev_sig, out)
        return out

    def match_utterance(
        self,
        text: str,
        *,
        language: str,
        tenant_id: str = "default",
        min_score: float = 0.60,
        include_fallback: bool = False,
        ambiguity_margin: float = 0.08,
        literal_or_seed_only: bool = False,
    ) -> ConstructionMatch | None:
        """Rank matching active conversational ConstructionNodes via Rust ALU with margin gate."""
        all_cxns = self._collect_converse_constructions(language=language, tenant_id=tenant_id)
        if not all_cxns:
            return None

        cxn_by_id: dict[str, ConstructionNode] = {}
        tpl_inputs: list[tuple[str, str, list[str], float]] = []
        for cxn in all_cxns:
            mapping = cxn.semantic_mapping or {}
            is_fb = bool(mapping.get("is_fallback", False))
            if is_fb and not include_fallback:
                continue
            parts = _parse_template_parts(cxn.syntactic_template or "")
            lit_cnt = sum(1 for k, _, _ in parts if k == "lit")
            slot_cnt = sum(1 for k, _, _ in parts if k == "slot")
            has_triggers = any(str(t).strip() for t in (cxn.trigger_tokens or ()))
            if lit_cnt == 0 and not has_triggers and not is_fb:
                continue
            if (
                literal_or_seed_only
                and slot_cnt > 0
                and not self._is_verified_system_seed(cxn, tenant_id=tenant_id)
            ):
                continue
            cxn_by_id[cxn.id] = cxn
            tpl_inputs.append(
                (
                    cxn.id,
                    cxn.syntactic_template or "",
                    [str(t) for t in cxn.trigger_tokens],
                    float(cxn.reliability_mean),
                )
            )

        if not tpl_inputs:
            return None

        ranked, stats = _call_rust_match_bounded(text, tpl_inputs, min_score)
        self.last_match_stats = stats
        if not ranked:
            return None
        top_id, top_score, top_exact, top_bindings = ranked[0]
        matched_cxn = cxn_by_id.get(top_id)
        if matched_cxn is None:
            return None

        # Check second-best margin across distinct pragmatic acts when match is non-exact
        if not top_exact and len(ranked) > 1 and ambiguity_margin > 0.0:
            second_id, second_score, _, _ = ranked[1]
            second_cxn = cxn_by_id.get(second_id)
            top_act = (matched_cxn.semantic_mapping or {}).get("pragmatic_act", matched_cxn.id)
            sec_act = (
                (second_cxn.semantic_mapping or {}).get("pragmatic_act", second_id)
                if second_cxn is not None
                else second_id
            )
            if top_act != sec_act and (float(top_score) - float(second_score)) < ambiguity_margin:
                return None

        return ConstructionMatch(
            construction=matched_cxn,
            score=float(top_score),
            exact_match=bool(top_exact),
            bindings={str(k): str(v) for k, v in top_bindings},
        )

    @staticmethod
    def _candidate_templates_for(cxn: ConstructionNode) -> list[str]:
        mapping = cxn.semantic_mapping or {}
        candidates: list[str] = []
        raw_list = mapping.get("response_templates")
        if isinstance(raw_list, (list, tuple)):
            for item in raw_list:
                s = str(item).strip()
                if s and s not in candidates:
                    candidates.append(s)
        single = mapping.get("response_template")
        if isinstance(single, str) and single.strip() and single.strip() not in candidates:
            candidates.append(single.strip())
        return candidates

    def realize_match(
        self,
        match: ConstructionMatch,
        *,
        context: DialogueContextSnapshot,
        utterance: str,
        speaker_id: str,
        topic_hint: str = "",
    ) -> tuple[str, str]:
        """Select & render the highest-utility non-repetitive graph response template.

        Returns ``(rendered_response, template_key)``.
        """
        cxn = match.construction
        templates = self._candidate_templates_for(cxn)
        if not templates:
            return "", ""

        merged_bindings: dict[str, str] = {}
        merged_bindings.update(context.speaker_slots)
        merged_bindings.update(match.bindings)
        if "speaker" not in merged_bindings:
            speaker_val = context.speaker_slots.get("speaker_name") or (
                "" if speaker_id == "user" else speaker_id
            )
            if speaker_val:
                merged_bindings["speaker"] = speaker_val
        active_topic = topic_hint.strip() or (
            context.active_topics[-1] if context.active_topics else ""
        )
        if active_topic and "topic" not in merged_bindings:
            merged_bindings["topic"] = active_topic
        merged_bindings["utterance"] = utterance.strip()

        best_score = float("-inf")
        best_rendered = ""
        best_key = ""

        posterior = float(cxn.reliability_mean)
        recent_keys = set(context.recent_construction_ids)

        for idx, raw_tpl in enumerate(templates):
            placeholders = _SLOT_PLACEHOLDER_RE.findall(raw_tpl)
            missing_required = [
                name for name, opt in placeholders if not opt and not merged_bindings.get(name)
            ]
            if missing_required:
                continue

            # Deterministic rendering of optional and required placeholders
            def _sub(m: re.Match[str]) -> str:
                slot_name = m.group(1)
                return merged_bindings.get(slot_name, "")

            rendered = _SLOT_PLACEHOLDER_RE.sub(_sub, raw_tpl)
            rendered = re.sub(r"\s+([,.;!?])", r"\1", rendered)
            rendered = re.sub(r"\s{2,}", " ", rendered).strip()
            if not rendered:
                continue

            tpl_key = f"{cxn.id}#{idx}"
            # Score: posterior + bonus for binding captured/known slots - recency penalty
            slot_bonus = 0.08 * sum(1 for name, _ in placeholders if merged_bindings.get(name))
            recency_penalty = 0.0
            if tpl_key in recent_keys:
                recency_penalty += 0.45
            if rendered == context.last_system_response:
                recency_penalty += 0.60
            util = posterior + slot_bonus - recency_penalty - (idx * 1e-4)
            if util > best_score:
                best_score = util
                best_rendered = rendered
                best_key = tpl_key

        return best_rendered, best_key

    def match_and_plan_turn(
        self,
        utterance: str,
        *,
        language: str,
        speaker_id: str = "user",
        tenant_id: str = "default",
        session_id: str = "default",
        min_score: float = 0.60,
        allow_fallback: bool = False,
        topic_hint: str = "",
        exact_only: bool = False,
        literal_or_seed_only: bool = False,
        turn_context: Any | None = None,
    ) -> tuple[PragmaticTurnResult, dict[str, Any]] | None:
        """Pure side-effect-free turn matching and realization against DialogueStateManager."""
        ctx = self._dialogue_state.get_context(
            tenant_id=tenant_id,
            speaker_id=speaker_id,
            session_id=session_id,
            turn_context=turn_context,
        )

        match = self.match_utterance(
            utterance,
            language=language,
            tenant_id=tenant_id,
            min_score=min_score,
            include_fallback=False,
            literal_or_seed_only=literal_or_seed_only,
        )
        if exact_only and match is not None and not match.exact_match:
            match = None

        is_fallback = False
        if match is None and allow_fallback and not exact_only:
            fb_candidates = [
                cxn
                for cxn in self._collect_converse_constructions(
                    language=language, tenant_id=tenant_id
                )
                if bool((cxn.semantic_mapping or {}).get("is_fallback", False))
            ]
            if fb_candidates:
                fb_candidates.sort(key=lambda c: (-c.reliability_mean, c.id))
                fb_cxn = fb_candidates[0]
                match = ConstructionMatch(
                    construction=fb_cxn,
                    score=0.50,
                    exact_match=False,
                    bindings={"utterance": utterance.strip()},
                )
                is_fallback = True

        if match is None:
            return None

        rendered, tpl_key = self.realize_match(
            match,
            context=ctx,
            utterance=utterance,
            speaker_id=speaker_id,
            topic_hint=topic_hint,
        )
        if not rendered:
            return None

        mapping = match.construction.semantic_mapping or {}
        pragmatic_act = str(
            mapping.get("pragmatic_act") or match.construction.construction_name or "converse"
        )
        persist_slots = [str(s) for s in (mapping.get("persist_slots") or ())]
        plan_payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "speaker_id": speaker_id,
            "session_id": session_id,
            "language": language,
            "pragmatic_act": pragmatic_act,
            "construction_id": match.construction.id,
            "template_key": tpl_key,
            "utterance": utterance,
            "response": rendered,
            "bindings": dict(match.bindings),
            "persist_slots": persist_slots,
            "topic_hint": topic_hint,
            "pending_unknown": is_fallback,
        }
        result = PragmaticTurnResult(
            pragmatic_act=pragmatic_act,
            response_text=rendered,
            construction_id=match.construction.id,
            score=match.score,
            bindings=match.bindings,
            is_fallback=is_fallback,
            episode_id=None,
        )
        return result, plan_payload

    def commit_planned_turn(
        self,
        payload: dict[str, Any],
        *,
        turn_context: Any | None = None,
        persist_long_term: bool = True,
        session_only: bool = False,
    ) -> str | None:
        """Persist a previously planned conversational turn atomically."""
        merged = dict(payload)
        merged.setdefault("persist_long_term", persist_long_term)
        merged.setdefault("session_only", session_only)
        return self._dialogue_state.record_turn(**merged, turn_context=turn_context)

    def handle_turn(
        self,
        utterance: str,
        *,
        language: str,
        speaker_id: str = "user",
        tenant_id: str = "default",
        session_id: str = "default",
        min_score: float = 0.60,
        allow_fallback: bool = False,
        topic_hint: str = "",
        exact_only: bool = False,
        literal_or_seed_only: bool = False,
        commit: bool = True,
        turn_context: Any | None = None,
    ) -> PragmaticTurnResult | None:
        """Match and realize a conversational turn using only graph ConstructionNodes."""
        planned = self.match_and_plan_turn(
            utterance,
            language=language,
            speaker_id=speaker_id,
            tenant_id=tenant_id,
            session_id=session_id,
            min_score=min_score,
            allow_fallback=allow_fallback,
            topic_hint=topic_hint,
            exact_only=exact_only,
            literal_or_seed_only=literal_or_seed_only,
            turn_context=turn_context,
        )
        if planned is None:
            return None
        result, payload = planned
        if not commit:
            return PragmaticTurnResult(
                pragmatic_act=result.pragmatic_act,
                response_text=result.response_text,
                construction_id=result.construction_id,
                score=result.score,
                bindings=result.bindings,
                is_fallback=result.is_fallback,
                episode_id=None,
                plan_payload=payload,
            )
        ep_id = self.commit_planned_turn(payload, turn_context=turn_context)
        return PragmaticTurnResult(
            pragmatic_act=result.pragmatic_act,
            response_text=result.response_text,
            construction_id=result.construction_id,
            score=result.score,
            bindings=result.bindings,
            is_fallback=result.is_fallback,
            episode_id=ep_id,
        )

    def observe_turn_pair(
        self,
        input_text: str,
        response_text: str,
        *,
        language: str,
        pragmatic_act: str = "learned_exchange",
        tenant_id: str = "default",
        author: str = "pragmatic_dialogue_learner",
        trigger_tokens: Sequence[str] | None = None,
        syntactic_template: str | None = None,
        response_templates: Sequence[str] | None = None,
        persist_slots: Sequence[str] = (),
        support_count: int = 1,
        source_trust: float = 1.0,
        authenticated: bool = True,
    ) -> tuple[ConstructionNode, SkillNode]:
        """Learn or strengthen a validated conversational ConstructionNode + executable SkillNode."""
        clean_tpl = (
            syntactic_template.strip()
            if syntactic_template and syntactic_template.strip()
            else " ".join(n for n, _ in _tokenize_surface(input_text))
        )
        if not clean_tpl:
            clean_tpl = input_text.strip()

        rep_list: list[str] = []
        for item in response_templates or (response_text,):
            s = str(item).strip()
            if s and s not in rep_list:
                rep_list.append(s)
        if not rep_list and response_text.strip():
            rep_list.append(response_text.strip())

        if any(_UNSAFE_TEMPLATE_RE.search(r) for r in rep_list) or _UNSAFE_TEMPLATE_RE.search(
            clean_tpl
        ):
            raise ValueError(
                "Rejected unsafe template containing tool/capability escalation markers"
            )

        safe_persist_slots = [s for s in persist_slots if str(s) in _SAFE_PERSIST_SLOTS]

        if trigger_tokens is not None:
            trigs = [str(t).strip() for t in trigger_tokens if str(t).strip()]
        else:
            lit_tokens = [
                n
                for n, _ in _tokenize_surface(clean_tpl)
                if not (n.startswith("{") and n.endswith("}"))
            ]
            parts = _parse_template_parts(clean_tpl)
            lit_only = [val for kind, val, _ in parts if kind == "lit"]
            if lit_only:
                trigs = [" ".join(lit_only)]
            else:
                trigs = [" ".join(lit_tokens)] if lit_tokens else []

        parts_parsed = _parse_template_parts(clean_tpl)
        lit_count = sum(1 for k, _, _ in parts_parsed if k == "lit")
        slot_count = sum(1 for k, _, _ in parts_parsed if k == "slot")
        too_broad = lit_count == 0 or (slot_count >= 2 and lit_count < 2)
        should_quarantine = (not authenticated) or float(source_trust) < 0.70 or too_broad
        eff_lifecycle = NodeLifecycle.CREATED if should_quarantine else NodeLifecycle.VALIDATED

        digest = hashlib.blake2b(
            f"{tenant_id}:{language}:{clean_tpl}".encode(), digest_size=8
        ).hexdigest()
        cxn_id = f"cxn_conv_{language}_{digest}"
        skill_id = f"skill_conv_{language}_{digest}"

        # Check whether identical (tenant_id, language, template) construction already exists
        existing: ConstructionNode | None = None
        for cxn in self._collect_converse_constructions(language=language, tenant_id=tenant_id):
            if cxn.id == cxn_id or (
                cxn.language == language
                and (cxn.syntactic_template or "").strip().lower() == clean_tpl.lower()
                and getattr(cxn.scope, "tenant_id", "default") == tenant_id
            ):
                existing = cxn
                cxn_id = cxn.id
                break

        merged_replies: list[str] = []
        if existing is not None:
            for existing_rep in self._candidate_templates_for(existing):
                if existing_rep not in merged_replies:
                    merged_replies.append(existing_rep)
        for rep in rep_list:
            if rep not in merged_replies:
                merged_replies.append(rep)

        prior_alpha = float(existing.alpha_success) if existing is not None else 2.0
        prior_beta = float(existing.beta_failure) if existing is not None else 1.0
        capped_delta = min(3.0, max(0.25, float(support_count))) * min(
            1.0, max(0.0, float(source_trust))
        )
        new_alpha = prior_alpha + (0.0 if should_quarantine else capped_delta)

        stream = InstructionStream(
            author=author,
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    cost_estimate=5,
                    params={
                        "pattern": {
                            "intent": "converse",
                            "pragmatic_act": pragmatic_act,
                            "language": language,
                            "construction_id": cxn_id,
                        },
                        "bind": "$r0",
                    },
                ),
                Instruction(
                    opcode=Opcode.QUERY,
                    cost_estimate=5,
                    params={"node_id": cxn_id, "bind": "$r1"},
                ),
                Instruction(opcode=Opcode.RETURN, cost_estimate=1, params={"yield": ["$r1"]}),
            ],
        )

        scope = Scope(tenant_id=tenant_id, security_level=SecurityLevel.USER)
        prov = Provenance(created_by=author, non_executable=should_quarantine)

        cxn_node = ConstructionNode(
            id=cxn_id,
            construction_name=f"{language}_{pragmatic_act}_{digest[:6]}",
            language=language,
            intent_type="converse",
            syntactic_template=clean_tpl,
            trigger_tokens=trigs,
            semantic_mapping={
                "pragmatic_act": pragmatic_act,
                "priority": "high",
                "response_templates": merged_replies,
                "persist_slots": safe_persist_slots,
                "epistemic_origin": "conversational_context",
                "modality": "conversational_context",
                "quarantined": should_quarantine,
                "skill_id": skill_id,
            },
            compiled_hcir_template=[ins.model_dump(mode="json") for ins in stream.instructions],
            bytecode_stream=stream.model_dump(mode="json"),
            alpha_success=new_alpha,
            beta_failure=prior_beta,
            lifecycle=eff_lifecycle,
            provenance=prov,
            scope=scope,
            tags=(
                [
                    "conversational_construction",
                    "conversational_context",
                    f"lang:{language}",
                    pragmatic_act,
                ]
                + (["quarantined_construction"] if should_quarantine else [])
            ),
        )

        skill_node = SkillNode(
            id=skill_id,
            skill_name=f"converse_{language}_{pragmatic_act}_{digest[:6]}",
            description=f"Realize {pragmatic_act} construction in {language}",
            precondition_pattern={
                "intent": "converse",
                "language": language,
                "template": clean_tpl,
            },
            postcondition_pattern={"pragmatic_act": pragmatic_act, "construction_id": cxn_id},
            bytecode_stream=stream.model_dump(mode="json"),
            alpha_success=new_alpha,
            beta_failure=prior_beta,
            success_rate=min(1.0, new_alpha / max(1e-9, new_alpha + prior_beta)),
            invocation_count=(1 if existing is None else 2),
            lifecycle=eff_lifecycle,
            provenance=prov,
            scope=scope,
            tags=[
                "conversational_skill",
                "conversational_context",
                f"lang:{language}",
                pragmatic_act,
            ],
        )

        target_ws, grant = self._learning_target()
        if target_ws is not None and hasattr(target_ws, "commit_operations"):
            ops = [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cxn_node.id,
                    node_data=cxn_node.model_dump(),
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=skill_node.id,
                    node_data=skill_node.model_dump(),
                ),
            ]
            res = target_ws.commit_operations(ops, author=author, grant=grant, tenant_id=tenant_id)
            if not res.is_committed:
                raise RuntimeError(f"Failed to commit learned conversational skill: {res.status}")

        return cxn_node, skill_node

    def observe_examples_and_induce(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        language: str,
        pragmatic_act: str = "induced_exchange",
        tenant_id: str = "default",
        author: str = "dialogue_surface_inducer",
        min_support: int = 2,
    ) -> list[tuple[ConstructionNode, SkillNode]]:
        """Anti-unify raw ``(input, reply)`` pairs in Rust and commit induced constructions."""
        clean_pairs = [
            (str(a).strip(), str(b).strip()) for a, b in pairs if str(a).strip() and str(b).strip()
        ]
        if not clean_pairs:
            return []
        induced = _call_rust_anti_unify(clean_pairs, min_support)
        committed: list[tuple[ConstructionNode, SkillNode]] = []
        for tpl, ranked_replies, support in induced:
            if not ranked_replies:
                continue
            cxn, skill = self.observe_turn_pair(
                tpl,
                ranked_replies[0],
                language=language,
                pragmatic_act=pragmatic_act,
                tenant_id=tenant_id,
                author=author,
                syntactic_template=tpl,
                response_templates=ranked_replies,
                support_count=support,
            )
            committed.append((cxn, skill))
        return committed

    def record_feedback(
        self,
        construction_id: str,
        *,
        positive: bool,
        tenant_id: str = "default",
        event_id: str | None = None,
        outcome_verified: bool = True,
        authenticated: bool = True,
    ) -> bool:
        """Update Beta posterior atomically with lifecycle & idempotency verification."""
        if not authenticated or not outcome_verified:
            return False
        target_node: ConstructionNode | None = None
        for g in self._candidate_graphs():
            node = g.get_node(construction_id)
            if not isinstance(node, ConstructionNode):
                continue
            if getattr(node, "lifecycle", None) not in _ACTIVE_LIFECYCLES:
                continue
            node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default")
            if node_tenant == tenant_id or self._is_verified_system_seed(node):
                target_node = node
                break

        if target_node is None:
            return False

        mapping = dict(target_node.semantic_mapping or {})
        applied_events = [str(x) for x in (mapping.get("feedback_event_ids") or ())]
        if event_id is not None:
            if not event_id.strip():
                return False
            if event_id in applied_events:
                return True
            applied_events.append(event_id)
            mapping["feedback_event_ids"] = applied_events[-128:]

        updated_scope = target_node.scope
        # Never mutate shared global default seed weight on behalf of another tenant: clone into tenant scope
        if getattr(updated_scope, "tenant_id", "default") != tenant_id:
            updated_scope = Scope(tenant_id=tenant_id, security_level=SecurityLevel.USER)

        updated = target_node.model_copy(
            update={
                "alpha_success": float(target_node.alpha_success) + (1.0 if positive else 0.0),
                "beta_failure": float(target_node.beta_failure) + (0.0 if positive else 1.0),
                "semantic_mapping": mapping,
                "scope": updated_scope,
            }
        )
        target_ws, grant = self._learning_target()
        if target_ws is None or not hasattr(target_ws, "commit_operations"):
            return False
        res = target_ws.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=updated.id,
                    node_data=updated.model_dump(),
                )
            ],
            author="pragmatic_dialogue_feedback",
            grant=grant,
            tenant_id=tenant_id,
        )
        return bool(res.is_committed)
