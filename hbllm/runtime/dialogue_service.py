"""Dialogue Turn Execution & Formatting Service extracted from runtime/bootstrap.py."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hbllm.hcir.language.core.semantic_frame import FrameType

if TYPE_CHECKING:
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.workspace import HCIRWorkspaceState
    from hbllm.hcir.workspace_tiers import TieredWorkspace

logger = logging.getLogger("hbllm.runtime.dialogue")

_QUESTION_STOPWORDS = frozenset(
    "what when where which who whom whose why how is are was were be been being "
    "do does did can could will would should may might have has had "
    "the a an of to in on for with at by from as and or all its it this that "
    "tell me about explain summarize happen happens happened".split()
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PROFILES_DIR = Path(__file__).resolve().parents[1] / "hcir" / "language" / "profiles"


@lru_cache(maxsize=16)
def _load_language_question_cues(language: str) -> tuple[frozenset[str], frozenset[str]]:
    """Load interrogative markers and particles dynamically from ``language/profiles/*.json``."""
    profile_path = _PROFILES_DIR / f"{language}.json"
    if not profile_path.is_file():
        profile_path = _PROFILES_DIR / "en.json"
    if not profile_path.is_file():
        return frozenset(), frozenset()
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except Exception:
        return frozenset(), frozenset()
    closed_class = data.get("closed_class") if isinstance(data, dict) else None
    if not isinstance(closed_class, dict):
        return frozenset(), frozenset()
    raw_markers = closed_class.get("question_markers") or {}
    raw_particles = closed_class.get("question_particles") or []
    markers = frozenset(
        str(k).strip().lower() for k in raw_markers.keys() if isinstance(k, str) and k.strip()
    )
    particles = frozenset(
        str(p).strip().lower() for p in raw_particles if isinstance(p, str) and p.strip()
    )
    return markers, particles


def _format_capability_result(receipt: Any) -> str:
    """Format a CapabilityDispatcher receipt safely without leaking raw Python dicts or enums."""
    from hbllm.hcir.kernel.cognitive_abi import (
        CapabilityStatus,
        is_failure_capability_status,
        normalize_capability_status,
    )

    verb = str(getattr(receipt, "verb", "command") or "command")
    if getattr(receipt, "success", True) is False:
        err = str(getattr(receipt, "error", None) or "execution_failed")
        return f"Command '{verb}' failed: {err}"
    res = getattr(receipt, "result", None)
    if not isinstance(res, dict):
        if getattr(receipt, "success", None) is True:
            return f"Completed {verb}."
        return f"Command '{verb}' returned an unrecognized or incomplete result."
    if "status" in res:
        norm_status = normalize_capability_status(res.get("status"))
        if is_failure_capability_status(norm_status):
            err = str(
                res.get("error") or res.get("stderr") or res.get("reason") or norm_status.value
            )
            return f"Command '{verb}' {norm_status.value.lower()}: {err}"
    if res.get("ok") is False or (
        isinstance(res.get("exit_code"), int) and int(res["exit_code"]) != 0
    ):
        err = str(res.get("error") or res.get("stderr") or f"exit_code={res.get('exit_code')}")
        return f"Command '{verb}' failed: {err}"

    if res.get("unsupported_portions"):
        from hbllm.hcir.language.core.response_planner import (
            AtomicClaim,
            OutputMode,
            ResponsePlanner,
        )

        planner = ResponsePlanner()
        verb = str(getattr(receipt, "verb", "action") or "action")
        status_txt = str(
            res.get("content") or res.get("status_summary") or f"Partial execution for {verb}."
        )
        out = planner.generate(
            topic=verb,
            claims=[
                AtomicClaim(
                    claim_id="receipt_1",
                    subject=verb,
                    relation="receipt_status",
                    obj=status_txt,
                    text=status_txt,
                )
            ],
            mode=OutputMode.TOOL_RECEIPT,
            unsupported_portions=tuple(str(x) for x in res["unsupported_portions"]),
        )
        return out.text

    content = res.get("content")
    if isinstance(content, str) and content.strip():
        return content

    entries = res.get("entries")
    if isinstance(entries, list) and entries:
        return "\n".join(
            str(e.get("name", e)) if isinstance(e, dict) else str(e) for e in entries[:20]
        )

    matches = res.get("matches")
    if isinstance(matches, list) and matches:
        return "\n".join(
            str(m.get("name", m.get("path", m))) if isinstance(m, dict) else str(m)
            for m in matches[:20]
        )

    stdout = res.get("stdout")
    if isinstance(stdout, str) and stdout.strip():
        return stdout.strip()

    lines = res.get("lines")
    if isinstance(lines, list) and lines:
        return "\n".join(str(line) for line in lines[:30])

    if "functions" in res or "classes" in res:
        fns = res.get("functions") or []
        clss = res.get("classes") or []
        return f"Code AST analyzed ({len(clss)} classes, {len(fns)} functions)."

    if "candidates_generated" in res:
        count = int(res.get("candidates_generated", 0) or 0)
        selected = res.get("selected_plan", "none")
        return f"Generated {count} candidate plans (selected {selected})."

    if "valid" in res:
        valid = bool(res.get("valid"))
        reasons = res.get("reasons") or []
        detail = f": {'; '.join(str(r) for r in reasons)}" if reasons else "."
        return ("Plan validation passed" if valid else "Plan validation failed") + detail

    subgoal_desc = res.get("active_subgoal_description")
    if isinstance(subgoal_desc, str) and subgoal_desc.strip():
        return f"Active subgoal: {subgoal_desc.strip()}."

    if res.get("error"):
        return str(res["error"])

    if res.get("ok") is True or (
        "status" in res
        and normalize_capability_status(res.get("status")) == CapabilityStatus.SUCCESS
    ):
        return f"Executed {verb}."
    return f"Command '{verb}' returned an unrecognized or incomplete result."


class DialogueService:
    """Encapsulates Pure-HCIR multi-clause & single-turn dialogue execution."""

    def __init__(
        self,
        *,
        services: KernelServices,
        workspace: HCIRWorkspaceState,
        tiered_workspace: TieredWorkspace,
        config: Any,
        bridge: Any | None = None,
        brain: Any | None = None,
    ) -> None:
        self.services = services
        self.workspace = workspace
        self.tiered_workspace = tiered_workspace
        self.config = config
        self.bridge = bridge
        self.brain = brain
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run_async(self, coro: Any) -> Any:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None and running.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result(timeout=30.0)
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(coro)

    def attach_ontology_store(self, store: Any) -> None:
        """Attach or update a LexicalOntologyStore across language runtime, parsers, and capability executors."""
        lang_rt = self.services.language_runtime or self.services.extensions.get("language_runtime")
        if lang_rt is not None and hasattr(lang_rt, "attach_ontology_store"):
            lang_rt.attach_ontology_store(store)
        for cap_name in (
            "knowledge.explain",
            "knowledge.explain_why",
            "knowledge.explain_how",
            "memory.recall",
        ):
            for impl in self.services.capability_resolver.list_implementations(cap_name):
                ex = getattr(impl, "executor", None)
                if ex is not None and hasattr(ex, "_ontology_store"):
                    ex._ontology_store = store
                    if hasattr(ex, "_explainer"):
                        ex._explainer = None
        self.services.ontology_store = store

    def _retrieve_evidence_bundle(
        self,
        query_text: str,
        *,
        target_subject: str | None = None,
        language: str = "en",
        meaning_ir: Any | None = None,
        principal: Any | None = None,
        turn_context: Any | None = None,
        quote_only: bool = False,
        top_k: int = 8,
    ) -> Any | None:
        """Retrieve support-calibrated evidence from out-of-core spans via VerifiedEvidenceRetriever."""
        span_store = getattr(self.services, "span_store", None)
        hybrid_index = getattr(self.services, "hybrid_span_index", None)
        if span_store is None or hybrid_index is None:
            return None

        from hbllm.hcir.language.core.evidence_retrieval import VerifiedEvidenceRetriever

        tenant_id = getattr(self.config, "tenant_id", None) or "default"
        retriever = VerifiedEvidenceRetriever(
            span_store=span_store,
            hybrid_index=hybrid_index,
            ontology_store=getattr(self.services, "ontology_store", None),
        )
        principal_id = (
            getattr(principal, "principal_id", None) or getattr(principal, "id", None)
            if principal is not None
            else None
        )
        auth_projects = (
            getattr(principal, "authorized_project_ids", None) if principal is not None else None
        )
        session_id = getattr(turn_context, "session_id", None) if turn_context is not None else None
        q_low = query_text.lower()
        wants_quote = quote_only or any(
            kw in q_low for kw in ("quote", "verbatim", "exact line", "exact excerpt")
        )
        return retriever.retrieve(
            query_text,
            tenant_id=tenant_id,
            language=language,
            target_subject=target_subject,
            meaning_ir=meaning_ir,
            authorized_project_ids=auth_projects,
            principal_id=principal_id,
            session_id=session_id,
            top_k=top_k,
            min_support_threshold=0.38,
            quote_only=wants_quote,
        )

    def _answer_from_span_store(
        self,
        query_text: str,
        *,
        target_subject: str | None = None,
        language: str = "en",
        principal: Any | None = None,
        turn_context: Any | None = None,
    ) -> tuple[str, int] | None:
        """Retrieve verified sentence excerpts from out-of-core spans for natural questions."""
        bundle = self._retrieve_evidence_bundle(
            query_text,
            target_subject=target_subject,
            language=language,
            principal=principal,
            turn_context=turn_context,
        )
        if bundle is None:
            return None
        if bundle.is_contradicted:
            return bundle.synthesized_answer, 0
        if not bundle.is_known or not bundle.supporting_hits:
            return None

        excerpts = [f"- {m.sentence} {m.citation}" for m in bundle.supporting_hits[:3]]
        header = "Based on verified ingested evidence:\n" + "\n".join(excerpts)
        if not bundle.coverage.complete and bundle.coverage.truncated_reason:
            header += f"\n\n[Coverage notice: {bundle.coverage.truncated_reason}]"
        return header, len(bundle.supporting_hits)

    def _is_natural_question(self, text: str, *, language: str = "en") -> bool:
        """Detect interrogatives via punctuation, language profile cues, and HCIR query constructions."""
        stripped = text.strip().lower()
        if not stripped:
            return False
        if stripped.endswith("?"):
            return True

        markers, particles = _load_language_question_cues(language)
        tokens = stripped.split()
        if not tokens:
            return False
        first_tok = tokens[0].rstrip("?,.:;")
        if first_tok in markers:
            return True
        if particles and any(tok.rstrip("?,.:;") in particles for tok in tokens):
            return True

        # Also recognize query ConstructionNodes learned/seeded in HCIR graphs.
        from hbllm.hcir.nodes import HCIRNodeType

        graphs = [self.workspace.graph]
        if self.tiered_workspace is not None:
            graphs.extend(
                [self.tiered_workspace.brain.graph, self.tiered_workspace.persistent.graph]
            )
        for graph in graphs:
            for node in graph.nodes_by_type(HCIRNodeType.CONSTRUCTION):
                if str(getattr(node, "intent_type", "")).lower() != "query":
                    continue
                triggers = [
                    str(t).strip().lower() for t in (getattr(node, "trigger_tokens", None) or ())
                ]
                if first_tok in triggers:
                    return True
                tmpl = str(getattr(node, "syntactic_template", "") or "").strip().lower()
                if tmpl and not tmpl.startswith("{") and tmpl.split()[0] == first_tok:
                    return True
        return False

    def execute_language_turn(
        self,
        turn: Any,
        lang_rt: Any,
        speaker: str,
        *,
        principal: Any | None = None,
        turn_context: Any | None = None,
        expected_revision: tuple[int, int] | None = None,
        frozen_capability: str | None = None,
    ) -> Any:
        """Execute post-parse cognitive actions (curiosity fallback & command dispatch)."""
        if not turn.is_success:
            return turn

        curiosity = (
            self.services.epistemic_curiosity
            or self.services.curiosity_controller
            or self.services.extensions.get("epistemic_curiosity")
        )
        if (
            curiosity is not None
            and turn.semantic_frame.frame_type == FrameType.QUERY
            and turn.epistemic_state is not None
            and not turn.epistemic_state.is_known
            and turn.epistemic_state.target_subject
        ):
            q_target = turn.semantic_frame.query_target or "definition"
            q_mode = (
                "why"
                if q_target == "cause"
                else ("how" if q_target == "procedure" else "definition")
            )
            try:
                cur_res = self._run_async(
                    curiosity.research_concept(
                        turn.epistemic_state.target_subject,
                        query_mode=q_mode,
                        uncertainty=float(turn.epistemic_state.uncertainty),
                    )
                )
                if cur_res.researched:
                    re_state = lang_rt._gateway._lookup_epistemic_prior(
                        turn.epistemic_state.target_subject,
                        query_target=q_target,
                    )
                    if re_state is not None and re_state.is_known:
                        turn.epistemic_state = re_state
                        realizer = lang_rt._realizers.get(turn.language)
                        if realizer is not None:
                            turn.response_text = realizer.realize(
                                re_state, original_frame=turn.semantic_frame
                            )
                    elif cur_res.summary:
                        turn.response_text = cur_res.summary
                    if cur_res.sources:
                        turn.response_text = (
                            f"{turn.response_text}\n\n"
                            f"[Learned autonomously via web research "
                            f"({cur_res.propositions_ingested} facts ingested); "
                            f"source: {cur_res.sources[0]}]"
                        )
            except Exception as exc:
                logger.debug("Autonomous curiosity query fallback skipped: %s", exc)

        if turn.semantic_frame.frame_type == FrameType.COMMAND and turn.semantic_frame.predicate:
            from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher

            dispatcher = self.services.command_dispatcher or self.services.extensions.get(
                "command_dispatcher"
            )
            if dispatcher is None:
                dispatcher = CommandDispatcher(
                    self.services.capability_resolver,
                    workspace=self.workspace,
                    intervention_service=getattr(self.services, "intervention_service", None),
                )
                self.services.command_dispatcher = dispatcher

            resolved_cap = dispatcher._resolve_capability(
                turn.semantic_frame.predicate, frame=turn.semantic_frame
            )
            grounded_ents = (
                getattr(turn.grounded_frame, "grounded_entities", {})
                if turn.grounded_frame is not None
                else {}
            )
            if resolved_cap is None and turn.hcir_node_id is not None and grounded_ents:
                return turn

            try:
                receipt = self._run_async(
                    dispatcher.dispatch(
                        turn.semantic_frame,
                        principal=principal,
                        turn_context=turn_context,
                        expected_revision=expected_revision,
                        frozen_capability=frozen_capability,
                    )
                )
                if receipt.success:
                    result_summary = _format_capability_result(receipt)
                    turn.response_text = result_summary
                    from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState

                    concept_target = str(receipt.result.get("concept", receipt.verb))
                    has_gap = "do not have" in result_summary.lower() or not receipt.result.get(
                        "ok", True
                    )
                    turn.epistemic_state = CognitiveEpistemicState(
                        target_predicate=str(receipt.capability),
                        target_subject=concept_target,
                        is_known=not has_gap,
                        confidence=0.10 if has_gap else 0.96,
                        uncertainty=0.90 if has_gap else 0.04,
                        support_count=1 if not has_gap else 0,
                    )
                elif getattr(receipt, "pending_intervention", False):
                    turn.response_text = (
                        f"Action '{receipt.verb}' requires approval "
                        f"(intervention_id={receipt.intervention_id}): {receipt.error}"
                    )
                    turn.intervention_id = receipt.intervention_id
                    turn.pending_intervention = True
                    turn.is_success = False
                else:
                    turn.response_text = f"Command '{receipt.verb}' failed: {receipt.error}"
                    turn.is_success = False
            except Exception as exc:
                turn.response_text = f"Command dispatch error: {exc}"
                turn.is_success = False

        response_low = (getattr(turn, "response_text", None) or "").lower()
        target_pred = str(getattr(turn.epistemic_state, "target_predicate", "") or "")
        is_knowledge_turn = (
            turn.semantic_frame.frame_type == FrameType.QUERY
            or target_pred.startswith("knowledge.")
        )
        query_unknown = (
            turn.epistemic_state is not None and not turn.epistemic_state.is_known
        ) or ("do not have recorded" in response_low or "no recorded knowledge" in response_low)
        if turn.is_success and is_knowledge_turn and query_unknown:
            subj = turn.epistemic_state.target_subject if turn.epistemic_state is not None else None
            bundle = self._retrieve_evidence_bundle(
                turn.raw_input,
                target_subject=subj,
                language=turn.language,
                meaning_ir=getattr(turn, "meaning_ir", None),
                principal=principal,
                turn_context=turn_context,
            )
            if bundle is not None and (bundle.is_known or bundle.is_contradicted):
                from hbllm.hcir.language.core.epistemic_policy import (
                    CognitiveEpistemicState,
                    TruthState,
                )

                if bundle.is_contradicted:
                    grounded_text = bundle.synthesized_answer
                    t_state = TruthState.CONFLICTED
                    fresh_val = max(
                        (h.freshness_score for h in bundle.contradicting_hits), default=1.0
                    )
                    sup_cnt = len(bundle.supporting_hits)
                    con_cnt = len(bundle.contradicting_hits)
                    conf_val = bundle.calibrated_confidence
                    unc_val = bundle.uncertainty
                    known_flag = False
                else:
                    excerpts = [f"- {m.sentence} {m.citation}" for m in bundle.supporting_hits[:3]]
                    grounded_text = "Based on verified ingested evidence:\n" + "\n".join(excerpts)
                    if not bundle.coverage.complete and bundle.coverage.truncated_reason:
                        grounded_text += (
                            f"\n\n[Coverage notice: {bundle.coverage.truncated_reason}]"
                        )
                    t_state = TruthState.TRUE
                    fresh_val = max(
                        (h.freshness_score for h in bundle.supporting_hits), default=1.0
                    )
                    sup_cnt = len(bundle.supporting_hits)
                    con_cnt = 0
                    conf_val = bundle.calibrated_confidence
                    unc_val = bundle.uncertainty
                    known_flag = True

                turn.response_text = grounded_text
                if turn.epistemic_state is None:
                    turn.epistemic_state = CognitiveEpistemicState(
                        target_predicate="span_retrieval",
                        target_subject=turn.raw_input.strip(),
                        is_known=known_flag,
                        confidence=conf_val,
                        uncertainty=unc_val,
                        support_count=sup_cnt,
                        contradiction_count=con_cnt,
                        freshness=fresh_val,
                        truth_state=t_state,
                        conflict=1.0 if bundle.is_contradicted else 0.0,
                        raw_belief_value=grounded_text,
                        provenance="out_of_core_span_store",
                    )
                else:
                    turn.epistemic_state = CognitiveEpistemicState(
                        target_predicate=turn.epistemic_state.target_predicate,
                        target_subject=turn.epistemic_state.target_subject,
                        target_object=turn.epistemic_state.target_object,
                        is_known=known_flag,
                        confidence=conf_val,
                        uncertainty=unc_val,
                        support_count=sup_cnt,
                        contradiction_count=con_cnt,
                        freshness=fresh_val,
                        source_quality=turn.epistemic_state.source_quality,
                        truth_state=t_state,
                        conflict=1.0 if bundle.is_contradicted else 0.0,
                        raw_belief_value=grounded_text,
                        provenance="out_of_core_span_store",
                        semantic_degree=turn.epistemic_state.semantic_degree,
                        degree_hedge=turn.epistemic_state.degree_hedge,
                    )

        pers_svc = getattr(self.services, "personalization_service", None)
        if (
            pers_svc is not None
            and principal is not None
            and turn.is_success
            and getattr(turn, "response_text", "")
            and not getattr(turn, "pending_intervention", False)
        ):
            eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
            profile = pers_svc.resolve_profile(tenant_id=eff_tenant, principal=principal)
            turn.response_text = pers_svc.apply_response_style(turn.response_text, profile)

        return turn

    def _get_command_dispatcher(self) -> Any:
        from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher

        dispatcher = self.services.command_dispatcher or self.services.extensions.get(
            "command_dispatcher"
        )
        if dispatcher is None:
            dispatcher = CommandDispatcher(
                self.services.capability_resolver,
                workspace=self.workspace,
                intervention_service=getattr(self.services, "intervention_service", None),
            )
            self.services.command_dispatcher = dispatcher
        return dispatcher

    def _preflight_and_freeze(
        self,
        lang_rt: Any,
        segments: list[str],
        *,
        language: str,
        speaker: str,
        session_id: str,
        turn_ctx: Any,
        raw_text: str,
        principal: Any | None = None,
    ) -> tuple[Any | None, list[dict[str, Any]]]:
        """Pure turn-wide preflight on a private overlay, freezing validated plans."""
        from hbllm.hcir.language.core.semantic_frame import FrameType as _FT
        from hbllm.hcir.language.core.semantic_frame import LanguageErrorType
        from hbllm.hcir.language.runtime import LanguageTurnResult as _LTR

        overlay = lang_rt._ref_resolver.fork_overlay(turn_context=turn_ctx)
        staged_concepts: set[str] = set()
        dispatcher = self._get_command_dispatcher()
        frozen_plans: list[dict[str, Any]] = []
        any_command = False
        first_parse_failure: Any | None = None

        overlay.next_turn(turn_context=turn_ctx)
        for seg in segments:
            early, frame, grounded, _ = lang_rt.analyze_turn(
                seg,
                language=language,
                speaker=speaker,
                session_id=session_id,
                advance_turn=False,
                turn_context=turn_ctx,
                commit_social=False,
                reference_resolver_override=overlay,
            )
            if early is not None:
                explicit_refusal_reasons = (
                    "quoted_or_conditional_instruction_not_executed",
                    "conditional_or_reported_instruction_not_executed",
                )
                is_explicit_cmd_refusal = (
                    getattr(early, "error_detail", "") in explicit_refusal_reasons
                )
                should_abort_early = (
                    early.error_type == LanguageErrorType.AMBIGUOUS_REFERENCE
                    or is_explicit_cmd_refusal
                    or (
                        len(segments) <= 1
                        and early.error_type == LanguageErrorType.UNSUPPORTED_CONSTRUCTION
                    )
                )
                if not early.is_success and should_abort_early:
                    return (
                        _LTR(
                            raw_input=raw_text,
                            language=language,
                            semantic_frame=early.semantic_frame,
                            grounded_frame=early.grounded_frame,
                            is_success=False,
                            error_type=early.error_type,
                            error_detail=early.error_detail,
                            response_text=early.response_text,
                            turn_status="aborted",
                            meaning_ir=getattr(early, "meaning_ir", None),
                            parse_result=getattr(early, "parse_result", None),
                        ),
                        [],
                    )
                if not early.is_success and first_parse_failure is None:
                    first_parse_failure = early
                frozen_plans.append(
                    {
                        "seg": seg,
                        "early": early,
                        "frame": None,
                        "grounded": None,
                        "reground": False,
                        "frozen_capability": None,
                        "revision": None,
                    }
                )
                continue

            assert frame is not None and grounded is not None
            if frame.frame_type == _FT.COMMAND:
                any_command = True
            denied = lang_rt.authorize_plan(seg, frame, grounded, turn_ctx, commit_social=False)
            reground = False
            if denied is not None and not denied.is_success:
                needed_targets = [
                    ref.concept_name.strip().lower()
                    for ref in frame.arguments.values()
                    if ref is not None and ref.concept_name
                ]
                staged_hit = (
                    frame.frame_type == _FT.QUERY
                    and denied.error_type == LanguageErrorType.GROUNDING_FAILED
                    and not lang_rt._has_anaphoric_argument(frame)
                    and bool(needed_targets)
                    and all(t in staged_concepts for t in needed_targets)
                )
                if staged_hit:
                    reground = True
                elif frame.frame_type in (_FT.COMMAND, _FT.QUERY):
                    return (
                        _LTR(
                            raw_input=raw_text,
                            language=language,
                            semantic_frame=denied.semantic_frame,
                            grounded_frame=denied.grounded_frame,
                            is_success=False,
                            error_type=denied.error_type,
                            error_detail=denied.error_detail,
                            response_text=denied.response_text,
                            turn_status="aborted",
                            meaning_ir=getattr(denied, "meaning_ir", None),
                            parse_result=getattr(denied, "parse_result", None),
                        ),
                        [],
                    )
                elif any_command or first_parse_failure is None:
                    first_parse_failure = denied
            elif (
                frame.frame_type == _FT.QUERY
                and not grounded.grounded_entities
                and any(
                    ref.concept_name.strip().lower() in staged_concepts
                    for ref in frame.arguments.values()
                    if ref is not None and ref.concept_name
                )
            ):
                reground = True

            # Check failed ASSERTION grounding when turn includes a command
            if (
                frame.frame_type == _FT.ASSERTION
                and not grounded.grounding_success
                and first_parse_failure is None
            ):
                first_parse_failure = _LTR(
                    raw_input=seg,
                    language=language,
                    semantic_frame=frame,
                    grounded_frame=grounded,
                    is_success=False,
                    error_type=grounded.grounding_error or LanguageErrorType.GROUNDING_FAILED,
                    error_detail=grounded.grounding_error_detail,
                    response_text="I could not ground all entities in that assertion.",
                    turn_status="aborted",
                )

            frozen_cap: str | None = None
            rev: tuple[int, int] | None = None
            if frame.frame_type == _FT.COMMAND:
                preflight = dispatcher.preflight_check(frame, principal=principal)
                grounded_ents = getattr(grounded, "grounded_entities", {}) or {}
                if (
                    not preflight.allowed
                    and not preflight.requires_confirmation
                    and not (not preflight.capability and bool(grounded_ents))
                ):
                    return (
                        _LTR(
                            raw_input=raw_text,
                            language=language,
                            semantic_frame=frame,
                            grounded_frame=grounded,
                            is_success=False,
                            error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                            error_detail=preflight.reason,
                            response_text=preflight.reason or "Command authorization failed.",
                            turn_status="aborted",
                        ),
                        [],
                    )
                frozen_cap = preflight.capability or None
                rev = preflight.revision

            lang_rt._commit_pending_mentions(grounded, turn_ctx, reference_resolver=overlay)
            if frame.frame_type != _FT.COMMAND:
                lang_rt._register_frame_topics(
                    frame, grounded, turn_context=turn_ctx, reference_resolver=overlay
                )
            if frame.frame_type == _FT.ASSERTION:
                for _, c_name, _ in grounded.pending_mentions:
                    if c_name and str(c_name).strip():
                        staged_concepts.add(str(c_name).strip().lower())
                for ref in frame.arguments.values():
                    if ref is not None and ref.concept_name:
                        staged_concepts.add(str(ref.concept_name).strip().lower())

            frozen_plans.append(
                {
                    "seg": seg,
                    "early": None,
                    "frame": frame,
                    "grounded": grounded,
                    "reground": reground,
                    "frozen_capability": frozen_cap,
                    "revision": rev,
                }
            )

        if any_command and first_parse_failure is not None:
            return (
                _LTR(
                    raw_input=raw_text,
                    language=language,
                    semantic_frame=first_parse_failure.semantic_frame,
                    grounded_frame=first_parse_failure.grounded_frame,
                    is_success=False,
                    error_type=first_parse_failure.error_type,
                    error_detail=first_parse_failure.error_detail,
                    response_text=first_parse_failure.response_text,
                    turn_status="aborted",
                    meaning_ir=getattr(first_parse_failure, "meaning_ir", None),
                    parse_result=getattr(first_parse_failure, "parse_result", None),
                ),
                [],
            )

        return None, frozen_plans

    def process_dialogue(
        self,
        dialogue: Any,
        speaker_id: str = "user",
        language: str | None = None,
        *,
        session_id: str = "default",
        principal: Any | None = None,
        persist_long_term: bool = True,
        session_only: bool = False,
        preference_conflict_policy: str = "latest_wins",
        read_only: bool = False,
        deadline_mono: float | None = None,
        max_steps: int | None = None,
        cancel_event: Any | None = None,
        ephemeral_evidence: Any | None = None,
        authorized_evidence_scopes: frozenset[str] | None = None,
        trusted_evidence_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> Any:
        """Process natural language dialogue via Pure-HCIR multi-clause & single-turn pipeline."""
        import time as _time

        from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
        from hbllm.hcir.language.core.discourse import (
            DiscourseSegmenter,
            ExpositoryProseProcessor,
        )
        from hbllm.hcir.language.core.semantic_frame import (
            FrameType,
            LanguageErrorType,
            LanguageMetadata,
            SemanticFrame,
        )
        from hbllm.hcir.language.runtime import LanguageTurnResult, MultilingualLanguageRuntime

        if read_only:
            persist_long_term = False
            session_only = True

        social_recorded = False

        if isinstance(dialogue, ObservationEnvelope):
            import math as _math

            meta = dialogue.metadata or {}
            eff_lang = language or "en"
            raw_text = meta.get("text") or meta.get("transcript") or meta.get("ocr_text")
            if raw_text is None and isinstance(getattr(dialogue, "payload", None), dict):
                raw_text = dialogue.payload.get("text")
            text = str(raw_text) if raw_text is not None else ""

            # CU-R05: Unified observation admission runs BEFORE live bridge, text, and non-text branches.
            caller_pid = getattr(principal, "principal_id", None) if principal is not None else None
            ws_tenant = str(getattr(self.workspace, "tenant_id", "") or "")
            meta_tenant = str(meta.get("tenant_id") or "").strip()
            owner_pid = str(meta.get("owner_principal_id") or "").strip()
            if (meta_tenant and ws_tenant and meta_tenant != ws_tenant) or (
                owner_pid and (not caller_pid or owner_pid != caller_pid)
            ):
                return LanguageTurnResult(
                    raw_input=str(meta.get("query") or text),
                    language=eff_lang,
                    semantic_frame=SemanticFrame(
                        frame_type=FrameType.ERROR,
                        metadata=LanguageMetadata(language=eff_lang, raw_text=""),
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="observation_scope_denied",
                    ),
                    is_success=False,
                    error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                    error_detail="observation_scope_denied",
                    response_text="Observation read access denied by scope ACL.",
                    turn_status="denied",
                    memory_commit_status="read_only_skipped",
                )

            if dialogue.payload_hash == dialogue.provenance_hash:
                return LanguageTurnResult(
                    raw_input=str(meta.get("query") or text),
                    language=eff_lang,
                    semantic_frame=SemanticFrame(
                        frame_type=FrameType.ERROR,
                        metadata=LanguageMetadata(language=eff_lang, raw_text=""),
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="observation_hash_conflation",
                    ),
                    is_success=False,
                    error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                    error_detail="observation_hash_conflation",
                    response_text="Invalid observation: payload_hash and provenance_hash must differ.",
                    turn_status="invalid",
                    memory_commit_status="read_only_skipped",
                )

            if "value" in meta:
                raw_val = meta["value"]
                if (
                    isinstance(raw_val, bool)
                    or not isinstance(raw_val, (int, float))
                    or not _math.isfinite(float(raw_val))
                ):
                    return LanguageTurnResult(
                        raw_input=str(meta.get("query") or text),
                        language=eff_lang,
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.ERROR,
                            metadata=LanguageMetadata(language=eff_lang, raw_text=""),
                            error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                            error_detail="invalid_observation_value",
                        ),
                        is_success=False,
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="invalid_observation_value",
                        response_text="Invalid observation: value must be a finite number.",
                        turn_status="invalid",
                        memory_commit_status="read_only_skipped",
                    )

            if "readings" in meta:
                raw_readings = meta["readings"]
                if (
                    not isinstance(raw_readings, (list, tuple))
                    or len(raw_readings) == 0
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not _math.isfinite(float(v))
                        for v in raw_readings
                    )
                ):
                    return LanguageTurnResult(
                        raw_input=str(meta.get("query") or text),
                        language=eff_lang,
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.ERROR,
                            metadata=LanguageMetadata(language=eff_lang, raw_text=""),
                            error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                            error_detail="invalid_observation_readings",
                        ),
                        is_success=False,
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="invalid_observation_readings",
                        response_text="Invalid observation: readings must be a non-empty list of finite numbers.",
                        turn_status="invalid",
                        memory_commit_status="read_only_skipped",
                    )

            if not read_only and self.bridge is not None:
                return self.bridge.process_dialogue(dialogue, speaker_id=speaker_id)

            if read_only and not text.strip():
                # Require genuine sensory payload keys (a bare "query" key is NOT sensory data, CU-R05).
                has_sensory_data = any(
                    k in meta for k in ("value", "readings", "channel_id", "label")
                )
                if has_sensory_data:
                    summary_parts = [f"modality={dialogue.source_modality.value}"]
                    if "channel_id" in meta:
                        summary_parts.append(f"channel={meta['channel_id']}")
                    if "label" in meta:
                        summary_parts.append(f"label={meta['label']}")
                    if "value" in meta:
                        unit_s = f" {meta['unit']}" if meta.get("unit") else ""
                        summary_parts.append(f"value={meta['value']}{unit_s}")
                    if "readings" in meta:
                        summary_parts.append(f"readings={meta['readings']}")

                    obs_query = str(meta.get("query") or "").strip()
                    if obs_query:
                        # Bounded read-only snapshot lookup against principal-scoped FrozenGraphView
                        from hbllm.hcir.reasoning.operators.base import FrozenGraphView

                        frozen_view = FrozenGraphView.from_graph(self.workspace.graph)
                        matched_ids: list[str] = []
                        ch_tok = str(meta.get("channel_id") or meta.get("label") or "").lower()
                        if ch_tok:
                            for nid in frozen_view.all_node_ids():
                                nd = frozen_view.get_node(nid)
                                if nd is None:
                                    continue
                                n_scope = getattr(nd, "scope", None)
                                n_props = getattr(nd, "properties", None) or {}
                                allows_fn = getattr(n_scope, "allows_principal", None)
                                if callable(allows_fn):
                                    if not allows_fn(
                                        tenant_id=ws_tenant,
                                        principal_id=caller_pid,
                                        properties=n_props,
                                    ):
                                        continue
                                else:
                                    n_tenant = (
                                        getattr(n_scope, "tenant_id", None) if n_scope else None
                                    )
                                    if ws_tenant and n_tenant and n_tenant != ws_tenant:
                                        continue
                                    n_owner = str(n_props.get("owner_principal_id") or "").strip()
                                    if n_owner and (not caller_pid or n_owner != caller_pid):
                                        continue
                                if (
                                    ch_tok in str(getattr(nd, "id", "")).lower()
                                    or ch_tok in str(getattr(nd, "label", "")).lower()
                                ):
                                    matched_ids.append(str(nid))
                        obs_summary = (
                            f"Read-only observation evaluated ({', '.join(summary_parts)}; "
                            f"obs_id={dialogue.observation_id}; matching_graph_nodes={len(matched_ids)}; "
                            f"evidence_ids={matched_ids[:16]}; mutations_applied=0)."
                        )
                        out_status = "read_only_evaluated"
                    else:
                        obs_summary = (
                            f"Read-only observation admitted ({', '.join(summary_parts)}; "
                            f"obs_id={dialogue.observation_id}; no query requested; mutations_applied=0)."
                        )
                        out_status = "read_only_admitted"
                    return LanguageTurnResult(
                        raw_input=obs_query,
                        language=eff_lang,
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.ASSERTION,
                            metadata=LanguageMetadata(language=eff_lang, raw_text=obs_summary),
                        ),
                        is_success=True,
                        response_text=obs_summary,
                        turn_status=out_status,
                        memory_commit_status="read_only_skipped",
                    )
                return LanguageTurnResult(
                    raw_input="",
                    language=eff_lang,
                    semantic_frame=SemanticFrame(
                        frame_type=FrameType.ERROR,
                        metadata=LanguageMetadata(
                            language=eff_lang,
                            raw_text="",
                        ),
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="read_only_observation_payload_unavailable",
                    ),
                    is_success=False,
                    error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                    error_detail="read_only_observation_payload_unavailable",
                    response_text="",
                    turn_status="unavailable",
                    memory_commit_status="read_only_skipped",
                )
        else:
            text = str(dialogue)
        speaker = (
            str(dialogue.metadata.get("speaker_id", speaker_id))
            if isinstance(dialogue, ObservationEnvelope)
            else speaker_id
        )

        if language is None:
            if any("\u0d80" <= ch <= "\u0dff" for ch in text):
                language = "si"
            elif any("\u0b80" <= ch <= "\u0bff" for ch in text):
                language = "ta"
            else:
                language = "en"

        lang_rt = self.services.language_runtime or self.services.extensions.get("language_runtime")
        if lang_rt is None:
            ont_store = self.services.ontology_store or self.services.extensions.get(
                "ontology_store"
            )
            if ont_store is None and self.config.memory_dir is None:
                from hbllm.hcir.language.ontology_store import LexicalOntologyStore

                ont_store = LexicalOntologyStore(":memory:")
                self.services.ontology_store = ont_store

            lang_rt = MultilingualLanguageRuntime(
                self.workspace.graph,
                workspace=self.workspace,
                ontology_store=ont_store,
            )
            if self.tiered_workspace is not None:
                lang_rt._sync_tiered_workspace(self.tiered_workspace)
            self.services.language_runtime = lang_rt
        elif self.tiered_workspace is not None and hasattr(lang_rt, "_sync_tiered_workspace"):
            lang_rt._sync_tiered_workspace(self.tiered_workspace)

        active_parser = (
            lang_rt._parsers[language] if language in lang_rt._parsers else lang_rt._parsers["en"]
        )
        lang_rt._sync_dynamic_vocabulary(active_parser)
        segments = DiscourseSegmenter.segment(text)
        prose_proc = ExpositoryProseProcessor()

        eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
        from hbllm.hcir.language.core.turn_context import TurnContext

        turn_ctx = TurnContext(
            tenant_id=eff_tenant,
            speaker_id=speaker,
            session_id=session_id,
            language=language,
            principal=principal,
            authority_registry=getattr(self.services, "commit_authority_registry", None),
        )
        try:
            turn_ctx.validate_principal_tenant(eff_tenant)
        except PermissionError as exc:
            return LanguageTurnResult(
                raw_input=text,
                language=language,
                semantic_frame=SemanticFrame(
                    frame_type=FrameType.ERROR,
                    error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                    error_detail=str(exc),
                    metadata=LanguageMetadata(language=language, raw_text=text),
                ),
                is_success=False,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                error_detail=str(exc),
                response_text="Permission denied for principal tenant scope.",
            )

        # Governed zero-persistence ephemeral evidence grounding (strictly turn-scoped, R11-R16).
        if ephemeral_evidence is not None:
            from hbllm.hcir.language.core.ephemeral_evidence import (
                ground_and_answer_ephemeral,
                resolve_authorized_evidence_scopes,
            )
            from hbllm.hcir.language.core.epistemic_policy import (
                CognitiveEpistemicState,
                TruthState,
            )
            from hbllm.hcir.types import TrustTier as _TrustTier

            eff_world = str(getattr(self.config, "world_id", "") or "").strip()
            eff_pid = str(getattr(principal, "principal_id", "") or "").strip()
            try:
                eff_is_admin = int(getattr(principal, "trust_tier", _TrustTier.UNTRUSTED)) >= int(
                    _TrustTier.ADMIN
                )
            except (TypeError, ValueError):
                eff_is_admin = False
            eff_scopes = resolve_authorized_evidence_scopes(
                principal,
                tenant_id=eff_tenant,
                requested_scopes=authorized_evidence_scopes,
            )
            ev_res = ground_and_answer_ephemeral(
                text,
                ephemeral_evidence,
                authorized_scopes=eff_scopes,
                tenant_id=eff_tenant,
                world_id=eff_world,
                principal_id=eff_pid,
                is_admin=eff_is_admin,
                trusted_metadata=trusted_evidence_metadata,
                require_trusted_metadata=trusted_evidence_metadata is not None,
                max_steps=max_steps if max_steps is not None else 128,
                deadline_mono=deadline_mono,
                cancel_event=cancel_event,
            )
            t_state = (
                TruthState.CONFLICTED
                if ev_res.is_contradicted
                else (TruthState.TRUE if ev_res.is_known else TruthState.UNKNOWN)
            )
            if ev_res.partial_aborted:
                ev_turn_status = (
                    "cancelled" if ev_res.reason_code == "cancelled" else "budget_exceeded"
                )
            elif ev_res.refused:
                ev_turn_status = "refused"
            else:
                ev_turn_status = "read_only" if read_only else "ephemeral_grounded"
            return LanguageTurnResult(
                raw_input=text,
                language=language,
                semantic_frame=SemanticFrame(
                    frame_type=FrameType.QUERY,
                    predicate="ephemeral_evidence_grounding",
                    query_target=ev_res.reason_code,
                    metadata=LanguageMetadata(language=language, raw_text=text),
                ),
                epistemic_state=CognitiveEpistemicState(
                    target_predicate="ephemeral_evidence_grounding",
                    target_subject=text.strip(),
                    confidence=ev_res.confidence,
                    uncertainty=round(max(0.0, 1.0 - ev_res.confidence), 4),
                    support_count=len(ev_res.cited_source_ids),
                    contradiction_count=1 if ev_res.is_contradicted else 0,
                    freshness=1.0,
                    truth_state=t_state,
                    conflict=1.0 if ev_res.is_contradicted else 0.0,
                    is_known=ev_res.is_known,
                    raw_belief_value=ev_res.answer_text or None,
                    provenance=ev_res.provenance_kind or "ephemeral_acl_grounded",
                ),
                response_text=ev_res.answer_text,
                is_success=(
                    ev_res.is_known
                    and not ev_res.abstained
                    and not ev_res.refused
                    and not ev_res.partial_aborted
                ),
                pending_intervention=(
                    ev_res.is_contradicted or ev_res.refused or ev_res.partial_aborted
                ),
                turn_status=ev_turn_status,
                memory_commit_status="skipped_read_only" if read_only else "skipped_ephemeral",
                steps_executed=ev_res.steps_executed,
                cited_source_ids=ev_res.cited_source_ids,
                provenance_kind=ev_res.provenance_kind,
                confidence_kind=ev_res.confidence_kind,
                derivation=list(ev_res.derivation),
            )

        if read_only:
            ro_steps = 1  # segmentation & language detection

            def _ro_abort(detail: str, status: str) -> LanguageTurnResult:
                return LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=SemanticFrame(
                        frame_type=FrameType.ERROR,
                        error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                        error_detail=detail,
                        metadata=LanguageMetadata(language=language, raw_text=text),
                    ),
                    is_success=False,
                    error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                    error_detail=detail,
                    response_text="",
                    turn_status=status,
                    memory_commit_status="skipped_read_only",
                    steps_executed=ro_steps,
                )

            def _ro_check() -> LanguageTurnResult | None:
                if cancel_event is not None and cancel_event.is_set():
                    return _ro_abort("cancelled", "cancelled")
                if deadline_mono is not None and _time.monotonic() > deadline_mono:
                    return _ro_abort("wall_budget_exceeded", "budget_exceeded")
                if max_steps is not None and ro_steps > max_steps:
                    return _ro_abort("step_budget_exceeded", "budget_exceeded")
                return None

            aborted = _ro_check()
            if aborted is not None:
                return aborted

            eval_segments = segments if segments else [text]
            ro_steps += len(eval_segments)
            aborted = _ro_check()
            if aborted is not None:
                return aborted

            # Read-only preflight uses an overlay ReferenceResolver and performs zero mutations.
            preflight_fail, frozen_plans = self._preflight_and_freeze(
                lang_rt,
                eval_segments,
                language=language,
                speaker=speaker,
                session_id=session_id,
                turn_ctx=turn_ctx,
                raw_text=text,
                principal=principal,
            )
            aborted = _ro_check()
            if aborted is not None:
                return aborted

            def _ro_graph_recall() -> LanguageTurnResult | None:
                import json as _json

                from hbllm.hcir.graph import HCIRNodeType
                from hbllm.hcir.language.core.meaning_reasoning import (
                    _is_node_acl_visible,
                    _is_node_blocked_lifecycle,
                )
                from hbllm.hcir.types import SecurityLevel, TrustTier

                nonlocal ro_steps
                eff_world = str(getattr(self.config, "world_id", "") or "").strip()
                eff_pid = str(getattr(principal, "principal_id", "") or speaker or "").strip()
                tier_raw = getattr(principal, "trust_tier", TrustTier.UNTRUSTED)
                try:
                    eff_tier = int(tier_raw)
                except (TypeError, ValueError):
                    eff_tier = int(TrustTier.UNTRUSTED)
                is_admin = eff_tier >= int(TrustTier.ADMIN)

                q_toks = {
                    t
                    for t in text.lower().replace("?", "").replace(".", "").split()
                    if len(t) >= 3
                    and t
                    not in {"what", "where", "when", "which", "who", "the", "are", "was", "is"}
                }
                if not q_toks:
                    return None
                best_claim = ""
                best_hits = 0
                best_id = ""
                graphs = []
                if self.tiered_workspace is not None:
                    for tier_name in ("working_state", "brain", "persistent"):
                        ws = getattr(self.tiered_workspace, tier_name, None)
                        g = getattr(ws, "graph", None) if ws is not None else None
                        if g is not None:
                            graphs.append(g)
                elif self.workspace is not None:
                    graphs.append(self.workspace.graph)
                for g in graphs:
                    for ntype in (
                        HCIRNodeType.BELIEF,
                        HCIRNodeType.FACT,
                        HCIRNodeType.EVIDENCE,
                        HCIRNodeType.EPISODE,
                    ):
                        for node in g.nodes_by_type(ntype):
                            ro_steps += 1
                            ro_abort = _ro_check()
                            if ro_abort is not None:
                                return ro_abort
                            n_scope = getattr(node, "scope", None)
                            n_tenant = str(getattr(n_scope, "tenant_id", "") or "").strip()
                            # R12: Strict tenant isolation (reject missing/foreign tenant).
                            if eff_tenant != "default":
                                if n_tenant != eff_tenant:
                                    continue
                            elif n_tenant and n_tenant != "default":
                                continue
                            # R12: Strict lifecycle check (never resurrect archived/superseded/retracted).
                            if _is_node_blocked_lifecycle(node):
                                continue
                            n_props = getattr(node, "properties", None) or {}
                            # R12: Strict world isolation when world_id is attached to node.
                            n_world = str(n_props.get("world_id", "") or "").strip()
                            if eff_world and n_world and n_world != eff_world:
                                continue
                            # R12: Strict principal / private scope isolation.
                            n_sec = getattr(n_scope, "security_level", None)
                            n_owner = str(
                                getattr(n_scope, "user_id", "")
                                or n_props.get("owner_principal_id", "")
                                or ""
                            ).strip()
                            is_priv_node = bool(n_props.get("private_to_principal")) or (
                                n_sec == SecurityLevel.USER
                            )
                            if is_priv_node and not is_admin:
                                if not eff_pid or n_owner != eff_pid:
                                    continue
                            if not is_admin and not _is_node_acl_visible(node, eff_pid):
                                continue
                            if ntype == HCIRNodeType.EPISODE:
                                if bool(n_props.get("retracted", False)):
                                    continue
                                if str(n_props.get("turn_type", "")) != "assertion":
                                    continue
                            txt = str(
                                getattr(node, "claim", "")
                                or getattr(node, "statement", "")
                                or getattr(node, "content", "")
                                or getattr(node, "description", "")
                                or n_props.get("utterance", "")
                                or ""
                            ).strip()
                            if not txt and n_props.get("meaning_ir_json"):
                                try:
                                    txt = str(
                                        _json.loads(str(n_props["meaning_ir_json"])).get(
                                            "raw_text", ""
                                        )
                                        or ""
                                    ).strip()
                                except Exception:
                                    txt = ""
                            if not txt:
                                continue
                            low_toks = set(txt.lower().replace(".", "").replace(",", "").split())
                            hits = len(q_toks & low_toks)
                            if hits >= 2 and hits > best_hits:
                                best_hits = hits
                                best_claim = txt
                                best_id = str(getattr(node, "id", ""))
                if not best_claim:
                    return None
                from hbllm.hcir.language.core.epistemic_policy import (
                    CognitiveEpistemicState,
                    TruthState,
                )

                return LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=SemanticFrame(
                        frame_type=FrameType.QUERY,
                        predicate="hcir_graph_recall",
                        query_target=best_id,
                        metadata=LanguageMetadata(language=language, raw_text=text),
                    ),
                    epistemic_state=CognitiveEpistemicState(
                        target_predicate="hcir_graph_recall",
                        target_subject=text.strip(),
                        confidence=round(min(0.9, 0.5 + 0.1 * best_hits), 4),
                        uncertainty=0.2,
                        support_count=1,
                        freshness=1.0,
                        truth_state=TruthState.TRUE,
                        is_known=True,
                        raw_belief_value=best_claim,
                        provenance="hcir_graph_read_only",
                    ),
                    response_text=best_claim,
                    is_success=True,
                    turn_status="read_only",
                    memory_commit_status="skipped_read_only",
                    steps_executed=ro_steps + 1,
                    cited_source_ids=[best_id] if best_id else [],
                    provenance_kind="retrieved_evidence",
                    confidence_kind="heuristic",
                    derivation=[f"ro_graph_recall({best_id})"] if best_id else [],
                )

            if preflight_fail is not None:
                if self._is_natural_question(text, language=language):
                    recalled = _ro_graph_recall()
                    if recalled is not None:
                        return recalled
                preflight_fail.turn_status = "read_only"
                preflight_fail.memory_commit_status = "skipped_read_only"
                preflight_fail.pending_social_plan = None
                preflight_fail.steps_executed = ro_steps
                return preflight_fail

            if self._is_natural_question(text, language=language):
                ro_steps += 1
                aborted = _ro_check()
                if aborted is not None:
                    return aborted
                bundle = self._retrieve_evidence_bundle(
                    text,
                    language=language,
                    principal=principal,
                    turn_context=turn_ctx,
                )
                if bundle is not None and (bundle.is_known or bundle.is_contradicted):
                    from hbllm.hcir.language.core.epistemic_policy import (
                        CognitiveEpistemicState,
                        TruthState,
                    )

                    return LanguageTurnResult(
                        raw_input=text,
                        language=language,
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.QUERY,
                            predicate="span_retrieval",
                            query_target="span_evidence",
                            metadata=LanguageMetadata(language=language, raw_text=text),
                        ),
                        epistemic_state=CognitiveEpistemicState(
                            target_predicate="span_retrieval",
                            target_subject=text.strip(),
                            confidence=bundle.calibrated_confidence,
                            uncertainty=bundle.uncertainty,
                            support_count=len(bundle.supporting_hits),
                            contradiction_count=len(bundle.contradicting_hits),
                            freshness=max(
                                (h.freshness_score for h in bundle.supporting_hits), default=1.0
                            ),
                            truth_state=(
                                TruthState.CONFLICTED if bundle.is_contradicted else TruthState.TRUE
                            ),
                            conflict=1.0 if bundle.is_contradicted else 0.0,
                            is_known=bundle.is_known,
                            raw_belief_value=bundle.synthesized_answer,
                            provenance="out_of_core_span_store",
                        ),
                        response_text=bundle.synthesized_answer,
                        is_success=True,
                        pending_intervention=bool(bundle.is_contradicted),
                        turn_status="read_only",
                        memory_commit_status="skipped_read_only",
                        steps_executed=ro_steps,
                    )

                recalled = _ro_graph_recall()
                if recalled is not None:
                    return recalled

            first_plan = frozen_plans[0] if frozen_plans else {}
            early = first_plan.get("early")
            if early is not None:
                early.pending_social_plan = None
                early.turn_status = "read_only"
                early.memory_commit_status = "skipped_read_only"
                early.steps_executed = ro_steps
                return early
            frame = first_plan.get("frame") or SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                metadata=LanguageMetadata(language=language, raw_text=text),
            )
            grounded = first_plan.get("grounded")
            return LanguageTurnResult(
                raw_input=text,
                language=language,
                semantic_frame=frame,
                grounded_frame=grounded,
                response_text="",
                is_success=True,
                pending_intervention=False,
                turn_status="read_only",
                memory_commit_status="skipped_read_only",
                steps_executed=ro_steps,
            )

        if len(segments) <= 1:
            preflight_fail, frozen_plans = self._preflight_and_freeze(
                lang_rt,
                [text],
                language=language,
                speaker=speaker,
                session_id=session_id,
                turn_ctx=turn_ctx,
                raw_text=text,
                principal=principal,
            )
            if preflight_fail is not None:
                turn = preflight_fail
            else:
                plan = frozen_plans[0]
                if plan["early"] is not None:
                    turn = plan["early"]
                    if getattr(turn, "pending_social_plan", None) is not None and turn.is_success:
                        lang_rt._ref_resolver.next_turn(turn_context=turn_ctx)
                        turn.hcir_node_id = lang_rt._pragmatic_dialogue.commit_planned_turn(
                            turn.pending_social_plan,
                            turn_context=turn_ctx,
                            persist_long_term=persist_long_term,
                            session_only=session_only,
                        )
                        turn.pending_social_plan = None
                        social_recorded = True
                else:
                    lang_rt._ref_resolver.next_turn(turn_context=turn_ctx)
                    turn = lang_rt.execute_plan(
                        plan["seg"], plan["frame"], plan["grounded"], turn_ctx
                    )
            if (
                turn.is_success
                and turn.semantic_frame.frame_type == FrameType.COMMAND
                and turn.hcir_node_id is not None
            ):
                pass
            if not turn.is_success and self._is_natural_question(text, language=language):
                bundle = self._retrieve_evidence_bundle(
                    text,
                    language=language,
                    principal=principal,
                    turn_context=turn_ctx,
                )
                if bundle is not None and (bundle.is_known or bundle.is_contradicted):
                    from hbllm.hcir.language.core.epistemic_policy import (
                        CognitiveEpistemicState,
                        TruthState,
                    )

                    if bundle.is_contradicted:
                        grounded_text = bundle.synthesized_answer
                    else:
                        excerpts = [
                            f"- {m.sentence} {m.citation}" for m in bundle.supporting_hits[:3]
                        ]
                        grounded_text = "Based on verified ingested evidence:\n" + "\n".join(
                            excerpts
                        )
                        if not bundle.coverage.complete and bundle.coverage.truncated_reason:
                            grounded_text += (
                                f"\n\n[Coverage notice: {bundle.coverage.truncated_reason}]"
                            )

                    span_turn = LanguageTurnResult(
                        raw_input=text,
                        language=language,
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.QUERY,
                            predicate="span_retrieval",
                            query_target="span_evidence",
                            metadata=LanguageMetadata(language=language, raw_text=text),
                        ),
                        epistemic_state=CognitiveEpistemicState(
                            target_predicate="span_retrieval",
                            target_subject=text.strip(),
                            confidence=bundle.calibrated_confidence,
                            uncertainty=bundle.uncertainty,
                            support_count=len(bundle.supporting_hits),
                            contradiction_count=len(bundle.contradicting_hits),
                            freshness=max(
                                (h.freshness_score for h in bundle.supporting_hits), default=1.0
                            ),
                            truth_state=(
                                TruthState.CONFLICTED if bundle.is_contradicted else TruthState.TRUE
                            ),
                            conflict=1.0 if bundle.is_contradicted else 0.0,
                            is_known=bundle.is_known,
                            raw_belief_value=grounded_text,
                            provenance="out_of_core_span_store",
                        ),
                        response_text=grounded_text,
                        is_success=True,
                    )
                    dialogue_state = getattr(lang_rt, "_dialogue_state", None)
                    if dialogue_state is not None:
                        dialogue_state.record_language_turn(
                            span_turn,
                            turn_context=turn_ctx,
                            persist_long_term=persist_long_term,
                            session_only=session_only,
                            preference_conflict_policy=preference_conflict_policy,
                        )
                    return span_turn
            has_complex_clause = any(
                kw in text.lower()
                for kw in (" and ", " because ", " that ", " which ", " who ", " to ")
            )
            if (
                not turn.is_success
                and getattr(turn, "turn_status", "") != "aborted"
                and turn.error_type == LanguageErrorType.UNRESOLVED_LANGUAGE
                and len(text.split()) >= 5
            ) or (
                turn.is_success
                and not (
                    getattr(turn.semantic_frame, "meaning_ir", None) is not None
                    and getattr(
                        turn.semantic_frame.meaning_ir, "is_lossy_for_semantic_frame", False
                    )
                )
                and turn.semantic_frame.frame_type == FrameType.ASSERTION
                and has_complex_clause
            ):
                summary = prose_proc.ingest_prose(
                    text,
                    workspace=self.workspace,
                    tiered_workspace=self.tiered_workspace,
                    ontology_store=lang_rt._ontology_store,
                    reference_resolver=lang_rt._ref_resolver,
                    parser=active_parser,
                    source_label="user_dialogue",
                    turn_context=turn_ctx,
                )
                if summary.propositions and not turn.is_success:
                    turn = LanguageTurnResult(
                        raw_input=text,
                        language="en",
                        semantic_frame=SemanticFrame(
                            frame_type=FrameType.ASSERTION,
                            predicate="expository_prose",
                            metadata=LanguageMetadata(language="en", raw_text=text),
                        ),
                        response_text=summary.summary_text,
                        is_success=True,
                    )
            if turn.is_success:
                if turn.semantic_frame.frame_type != FrameType.SOCIAL:
                    f_cap = None
                    f_rev = None
                    if len(segments) <= 1 and frozen_plans:
                        f_cap = frozen_plans[0].get("frozen_capability")
                        f_rev = frozen_plans[0].get("revision")
                    turn = self.execute_language_turn(
                        turn,
                        lang_rt,
                        speaker,
                        principal=principal,
                        turn_context=turn_ctx,
                        expected_revision=f_rev,
                        frozen_capability=f_cap,
                    )
                else:
                    pers_svc = getattr(self.services, "personalization_service", None)
                    if pers_svc is not None and principal is not None and bool(turn.response_text):
                        eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
                        profile = pers_svc.resolve_profile(
                            tenant_id=eff_tenant, principal=principal
                        )
                        turn.response_text = pers_svc.apply_response_style(
                            turn.response_text, profile
                        )
            elif (
                turn.error_type == LanguageErrorType.UNRESOLVED_LANGUAGE
                and getattr(turn, "turn_status", "") != "aborted"
                and not self._is_natural_question(text, language=language)
            ):
                pragmatic_eng = getattr(lang_rt, "_pragmatic_dialogue", None)
                if pragmatic_eng is not None:
                    eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
                    curiosity = pragmatic_eng.handle_turn(
                        text,
                        language=language,
                        speaker_id=speaker,
                        tenant_id=eff_tenant,
                        session_id=session_id,
                        allow_fallback=True,
                        turn_context=turn_ctx,
                    )
                    if curiosity is not None:
                        turn = lang_rt._build_social_turn_result(
                            raw_input=text, language=language, pragmatic=curiosity
                        )
                        social_recorded = True
                        pers_svc = getattr(self.services, "personalization_service", None)
                        if (
                            pers_svc is not None
                            and principal is not None
                            and bool(turn.response_text)
                        ):
                            profile = pers_svc.resolve_profile(
                                tenant_id=eff_tenant, principal=principal
                            )
                            turn.response_text = pers_svc.apply_response_style(
                                turn.response_text, profile
                            )
        else:
            preflight_fail, frozen_plans = self._preflight_and_freeze(
                lang_rt,
                segments,
                language=language,
                speaker=speaker,
                session_id=session_id,
                turn_ctx=turn_ctx,
                raw_text=text,
                principal=principal,
            )
            if preflight_fail is not None:
                turn = preflight_fail
            else:
                eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
                lang_rt._ref_resolver.next_turn(turn_context=turn_ctx)
                sub_turns: list[LanguageTurnResult] = []
                for plan in frozen_plans:
                    seg = plan["seg"]
                    if plan["early"] is not None:
                        sub = plan["early"]
                        if getattr(sub, "pending_social_plan", None) is not None and sub.is_success:
                            sub.hcir_node_id = lang_rt._pragmatic_dialogue.commit_planned_turn(
                                sub.pending_social_plan,
                                turn_context=turn_ctx,
                            )
                            sub.pending_social_plan = None
                    else:
                        eff_grounded = plan["grounded"]
                        if plan["reground"]:
                            eff_grounded = lang_rt._grounding_resolver.ground_frame(
                                plan["frame"],
                                turn_context=turn_ctx,
                                commit_staged=False,
                            )
                        sub = lang_rt.execute_plan(seg, plan["frame"], eff_grounded, turn_ctx)
                    if sub.is_success:
                        sub = self.execute_language_turn(
                            sub,
                            lang_rt,
                            speaker,
                            principal=principal,
                            turn_context=turn_ctx,
                            expected_revision=plan.get("revision"),
                            frozen_capability=plan.get("frozen_capability"),
                        )
                        sub_turns.append(sub)
                    else:
                        has_prior_cmd = any(
                            p.get("frame") is not None
                            and p["frame"].frame_type == FrameType.COMMAND
                            for p in frozen_plans
                        )
                        summary = (
                            None
                            if has_prior_cmd
                            else prose_proc.ingest_prose(
                                seg,
                                workspace=self.workspace,
                                tiered_workspace=self.tiered_workspace,
                                ontology_store=lang_rt._ontology_store,
                                reference_resolver=lang_rt._ref_resolver,
                                parser=active_parser,
                                source_label="user_dialogue",
                                turn_context=turn_ctx,
                            )
                        )
                        if summary is not None and summary.propositions and summary.is_success:
                            from hbllm.hcir.language.core.epistemic_policy import (
                                CognitiveEpistemicState,
                            )

                            sub_turns.append(
                                LanguageTurnResult(
                                    raw_input=seg,
                                    language="en",
                                    semantic_frame=SemanticFrame(
                                        frame_type=FrameType.ASSERTION,
                                        predicate="expository_prose",
                                        metadata=LanguageMetadata(language="en", raw_text=seg),
                                    ),
                                    epistemic_state=CognitiveEpistemicState(
                                        target_predicate="expository_prose",
                                        target_subject="prose",
                                        confidence=0.96,
                                        uncertainty=0.04,
                                        support_count=len(summary.propositions),
                                        is_known=True,
                                    ),
                                    response_text=summary.summary_text,
                                    is_success=True,
                                )
                            )
                        else:
                            sub_turns.append(sub)

                actionable = [
                    t
                    for t in sub_turns
                    if t.semantic_frame.frame_type in (FrameType.QUERY, FrameType.COMMAND)
                ]
                assertions = [
                    t for t in sub_turns if t.semantic_frame.frame_type == FrameType.ASSERTION
                ]
                if assertions and len(actionable) == 0:
                    holistic = prose_proc.ingest_prose(
                        text,
                        workspace=self.workspace,
                        tiered_workspace=self.tiered_workspace,
                        ontology_store=lang_rt._ontology_store,
                        reference_resolver=lang_rt._ref_resolver,
                        parser=active_parser,
                        source_label="user_dialogue",
                        turn_context=turn_ctx,
                    )
                else:
                    holistic = None

                if actionable:
                    if len(actionable) == 1:
                        response_text = actionable[0].response_text
                    else:
                        response_text = "\n\n".join(
                            f"[Step {idx}] {t.response_text}" for idx, t in enumerate(actionable, 1)
                        )
                    overall_success = all(t.is_success for t in actionable)
                    rep = actionable[-1]
                elif holistic is not None and holistic.propositions:
                    response_text = holistic.summary_text
                    overall_success = True
                    rep = next((t for t in reversed(sub_turns) if t.is_success), sub_turns[-1])
                elif all(t.is_success for t in sub_turns):
                    ok_resps = [
                        t.response_text for t in sub_turns if t.is_success and t.response_text
                    ]
                    response_text = ok_resps[-1] if len(ok_resps) == 1 else " ".join(ok_resps)
                    overall_success = True
                    rep = next(t for t in reversed(sub_turns) if t.is_success)
                else:
                    response_text = sub_turns[0].response_text or "I did not understand that input."
                    overall_success = False
                    rep = sub_turns[0]

                overall_ep = rep.epistemic_state
                if overall_ep is None and overall_success:
                    from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState

                    overall_ep = CognitiveEpistemicState(
                        target_predicate="composite_utterance",
                        target_subject="composite",
                        confidence=0.96,
                        uncertainty=0.04,
                        support_count=len(sub_turns),
                        is_known=True,
                    )

                turn = LanguageTurnResult(
                    raw_input=text,
                    language=rep.language,
                    semantic_frame=rep.semantic_frame,
                    grounded_frame=rep.grounded_frame,
                    epistemic_state=overall_ep,
                    response_text=response_text,
                    is_success=overall_success,
                    error_type=None if overall_success else rep.error_type,
                    error_detail="" if overall_success else rep.error_detail,
                    hcir_node_id=rep.hcir_node_id,
                    sub_results=sub_turns,
                )
                # A persistence failure in any sub-turn must not be hidden by
                # sibling successes — the turn as a whole failed durably.
                persist_failed = next(
                    (t for t in sub_turns if t.error_type == LanguageErrorType.PERSISTENCE_FAILED),
                    None,
                )
                if persist_failed is not None:
                    turn.is_success = False
                    turn.error_type = LanguageErrorType.PERSISTENCE_FAILED
                    turn.error_detail = persist_failed.error_detail
                    turn.response_text = (
                        persist_failed.response_text
                        or "I could not store that in memory right now."
                    )

        ext_metrics = self.services.extensions.get("autonomy_metrics")
        metrics = ext_metrics if ext_metrics is not None else self.services.autonomy_metrics
        if metrics is None:
            metrics = {
                "parse_attempts": 0,
                "parse_hcir_success": 0,
                "realize_attempts": 0,
                "realize_hcir_success": 0,
                "shadow_invocations": 0,
                "distilled_lessons": 0,
            }
        self.services.autonomy_metrics = metrics
        if hasattr(metrics, "record_parse"):
            metrics.record_parse(turn.is_success)
            metrics.record_realize(bool(turn.is_success and turn.response_text))
        else:
            metrics["parse_attempts"] += 1
            if turn.is_success:
                metrics["parse_hcir_success"] += 1
            metrics["realize_attempts"] += 1
            if turn.is_success and turn.response_text:
                metrics["realize_hcir_success"] += 1

        dialogue_state = getattr(lang_rt, "_dialogue_state", None)
        if dialogue_state is not None:
            if social_recorded:
                receipt = dialogue_state.last_receipt(turn_context=turn_ctx)
                if receipt is not None and hasattr(turn, "memory_commit_status"):
                    turn.transition_status = receipt.transition_status
                    turn.memory_commit_status = receipt.memory_commit_status
                    turn.context_version = receipt.context_version
            else:
                dialogue_state.record_language_turn(
                    turn,
                    turn_context=turn_ctx,
                    persist_long_term=persist_long_term,
                    session_only=session_only,
                    preference_conflict_policy=preference_conflict_policy,
                )

        neuromod = self.services.neuromodulation or self.services.extensions.get("neuromodulation")
        if turn.is_success:
            if neuromod is not None and hasattr(neuromod, "signal_reward"):
                neuromod.signal_reward(0.2)
            return turn

        if neuromod is not None and hasattr(neuromod, "signal_novelty"):
            neuromod.signal_novelty(0.3)

        if getattr(turn, "trace", None) is None and hasattr(lang_rt, "_finalize_turn_trace"):
            lang_rt._finalize_turn_trace(turn, text=text, turn_ctx=turn_ctx, elapsed_ms=0.0)

        scaffold = self.services.extensions.get("llm_scaffold")
        if (
            scaffold is not None
            and not getattr(scaffold, "retired", False)
            and self.config.enable_brain_llm
        ):
            from hbllm.hcir.language.core.trace import NativeExecutionAuditor

            NativeExecutionAuditor.record_external_call("llm_scaffold")
            scaffold_res = scaffold.advise_and_distill(text, self.workspace, speaker_id=speaker)
            if not hasattr(metrics, "record_parse"):
                metrics["shadow_invocations"] += 1
                if scaffold_res.get("distilled"):
                    metrics["distilled_lessons"] += 1
            return scaffold_res

        if self.bridge is not None:
            return self.bridge.process_dialogue(dialogue, speaker_id=speaker_id)
        return turn

    def _ensure_language_runtime(self) -> Any:
        from hbllm.hcir.language.runtime import MultilingualLanguageRuntime

        lang_rt = self.services.language_runtime or self.services.extensions.get("language_runtime")
        if lang_rt is None:
            ont_store = self.services.ontology_store or self.services.extensions.get(
                "ontology_store"
            )
            if ont_store is None and self.config.memory_dir is None:
                from hbllm.hcir.language.ontology_store import LexicalOntologyStore

                ont_store = LexicalOntologyStore(":memory:")
                self.services.ontology_store = ont_store
            lang_rt = MultilingualLanguageRuntime(
                self.workspace.graph,
                workspace=self.workspace,
                ontology_store=ont_store,
            )
            self.services.language_runtime = lang_rt
        if self.tiered_workspace is not None and hasattr(lang_rt, "_sync_tiered_workspace"):
            lang_rt._sync_tiered_workspace(self.tiered_workspace)
        return lang_rt

    def observe_conversation_pair(
        self,
        input_text: str,
        response_text: str,
        *,
        language: str = "en",
        pragmatic_act: str = "learned_exchange",
        trigger_tokens: Any | None = None,
        syntactic_template: str | None = None,
        response_templates: Any | None = None,
        persist_slots: tuple[str, ...] = (),
    ) -> Any:
        """Teach a conversational pair bottom-up (ConstructionNode + executable SkillNode)."""
        lang_rt = self._ensure_language_runtime()
        eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
        return lang_rt.observe_conversation_pair(
            input_text,
            response_text,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=eff_tenant,
            trigger_tokens=trigger_tokens,
            syntactic_template=syntactic_template,
            response_templates=response_templates,
            persist_slots=persist_slots,
        )

    def observe_conversation_examples(
        self,
        pairs: list[tuple[str, str]],
        *,
        language: str = "en",
        pragmatic_act: str = "induced_exchange",
        min_support: int = 2,
    ) -> Any:
        """Induce generalized conversational ConstructionNodes from raw turn pairs."""
        lang_rt = self._ensure_language_runtime()
        eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
        return lang_rt.observe_conversation_examples(
            pairs,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=eff_tenant,
            min_support=min_support,
        )

    def record_conversation_feedback(self, construction_id: str, *, positive: bool) -> bool:
        """Record positive or negative feedback on a learned/seeded conversational node."""
        lang_rt = self._ensure_language_runtime()
        eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
        return bool(
            lang_rt.record_conversation_feedback(
                construction_id, positive=positive, tenant_id=eff_tenant
            )
        )

    def plan_and_generate_response(
        self,
        query_text: str,
        *,
        topic: str | None = None,
        mode: str = "grounded_answer",
        output_format: str = "prose",
        audience: str = "general",
        style: str = "expository",
        target_word_count: int = 120,
        language: str = "en",
        principal: Any | None = None,
        turn_context: Any | None = None,
        assumptions: tuple[str, ...] = (),
        unsupported_portions: tuple[str, ...] = (),
        seed: int = 42,
    ) -> Any:
        """Plan, retrieve verified evidence, realize multi-modal output, and verify claims."""
        from hbllm.hcir.language.core.response_planner import (
            AtomicClaim,
            OutputFormat,
            OutputMode,
            ResponsePlanner,
            TargetAudience,
        )

        eff_topic = (topic or query_text).strip() or "topic"
        bundle = self._retrieve_evidence_bundle(
            query_text,
            target_subject=eff_topic,
            language=language,
            principal=principal,
            turn_context=turn_context,
        )

        claims: list[AtomicClaim] = []
        uncertainty_notes: list[str] = []
        unsupported = list(unsupported_portions)

        if bundle is not None:
            for idx, match in enumerate(bundle.supporting_hits, 1):
                claims.append(
                    AtomicClaim(
                        claim_id=f"ev_{idx}",
                        subject=eff_topic,
                        relation="span_evidence",
                        obj="",
                        text=match.sentence,
                        evidence_ids=(f"{match.doc_id} ({match.span_id})",),
                        confidence=match.support_score,
                        grounded=True,
                    )
                )
            if bundle.is_contradicted:
                uncertainty_notes.append(bundle.abstention_reason)
                for idx, cm in enumerate(bundle.contradicting_hits, 1):
                    uncertainty_notes.append(f"Conflicting {cm.citation}: {cm.sentence}")
            elif not bundle.is_known:
                unsupported.append(
                    bundle.abstention_reason or f"No verified evidence for '{eff_topic}'."
                )
            if not bundle.coverage.complete and bundle.coverage.truncated_reason:
                uncertainty_notes.append(bundle.coverage.truncated_reason)

        if not claims and mode == OutputMode.CLARIFICATION.value:
            claims.append(
                AtomicClaim(
                    claim_id="clarify_ctx",
                    subject=eff_topic,
                    relation="context",
                    obj="",
                    text=f"Additional detail is needed to resolve {eff_topic}.",
                    grounded=False,
                )
            )

        import time

        from hbllm.hcir.language.core.trace import (
            ClaimEvalOutcome,
            NativeExecutionAuditor,
            TurnTrace,
            current_peak_rss_kb,
            redact_sensitive_content,
        )

        t0 = time.perf_counter()
        planner = ResponsePlanner()
        realized = planner.generate(
            topic=eff_topic,
            claims=claims,
            mode=OutputMode(mode.lower()),
            output_format=OutputFormat(output_format.lower()),
            language=language,
            audience=TargetAudience(audience.lower()),
            style=style,
            target_word_count=target_word_count,
            uncertainty_notes=uncertainty_notes,
            assumptions=assumptions,
            unsupported_portions=unsupported,
            seed=seed,
            evidence_bundle=bundle,
        )
        lang_rt = self._ensure_language_runtime()
        trace_store = getattr(lang_rt, "_trace_store", None)
        if trace_store is not None:
            tenant_id = getattr(self.workspace, "tenant_id", None) or "default"
            claim_outcomes = tuple(
                ClaimEvalOutcome(
                    claim_id=c.claim_id,
                    subject=c.subject,
                    relation=c.relation,
                    obj=c.obj,
                    truth_state="true" if c.grounded else "unknown",
                    supported=bool(c.grounded),
                    verified=bool(realized.verification.passed),
                    evidence_ids=c.evidence_ids,
                )
                for c in realized.plan.required_claims
            )
            trace = TurnTrace(
                trace_id=TurnTrace.build_id(
                    tenant_id, "response_planner", query_text, trace_store.next_seq()
                ),
                tenant_id=tenant_id,
                session_id="response_planner",
                speaker_id="dialogue_service",
                input_language=language,
                redacted_input=redact_sensitive_content(query_text),
                parse_candidates_count=1,
                parse_status="planned",
                evidence_ids=realized.plan.evidence_ids,
                claim_outcomes=claim_outcomes,
                response_plan_id=realized.plan.plan_id,
                verifier_passed=realized.verification.passed,
                native_path="native_hcir",
                external_llm_calls=NativeExecutionAuditor.current_calls(),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                peak_rss_kb=current_peak_rss_kb(),
                calibration_confidence=float(realized.verification.claim_precision),
                operational_success=bool(realized.verification.passed),
            )
            trace_store.record(trace)
        return realized

    def get_turn_traces(
        self, *, tenant_id: str | None = None, session_id: str | None = None
    ) -> list[Any]:
        """Return sanitized TurnTrace history scoped by tenant and session."""
        lang_rt = self._ensure_language_runtime()
        return list(lang_rt.get_turn_traces(tenant_id=tenant_id, session_id=session_id))

    def purge_turn_traces(
        self,
        *,
        tenant_id: str | None = None,
        session_id: str | None = None,
        before_timestamp: float | None = None,
    ) -> int:
        """Purge TurnTrace history for retention or GDPR deletion."""
        lang_rt = self._ensure_language_runtime()
        return int(
            lang_rt.purge_turn_traces(
                tenant_id=tenant_id,
                session_id=session_id,
                before_timestamp=before_timestamp,
            )
        )
