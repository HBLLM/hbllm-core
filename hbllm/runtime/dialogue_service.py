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
    res = getattr(receipt, "result", None)
    if not isinstance(res, dict):
        return f"Completed {getattr(receipt, 'verb', 'action')}."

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

    return f"Executed {getattr(receipt, 'verb', 'command')}."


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

    def _answer_from_span_store(
        self,
        query_text: str,
        *,
        target_subject: str | None = None,
    ) -> tuple[str, int] | None:
        """Retrieve grounded sentence excerpts from out-of-core spans for natural questions."""
        span_store = getattr(self.services, "span_store", None)
        hybrid_index = getattr(self.services, "hybrid_span_index", None)
        if span_store is None or hybrid_index is None:
            return None

        tenant_id = getattr(self.config, "tenant_id", None) or "default"
        if hybrid_index.span_count(tenant_id) == 0:
            loaded = 0
            for tid, did in span_store.list_all_documents():
                if tid != tenant_id:
                    continue
                for sp in span_store.list_document_spans(tid, did):
                    txt = span_store.read_span_text(tid, sp.span_id, include_overlap=False) or ""
                    if not txt.strip():
                        continue
                    hybrid_index.upsert_span(
                        tenant_id=tid,
                        span_id=sp.span_id,
                        doc_id=sp.doc_id,
                        ordinal=sp.ordinal,
                        text=txt,
                        symbols=sp.symbols,
                        section_path=sp.section_path,
                    )
                    loaded += 1
                    if loaded >= 2000:
                        break
                if loaded >= 2000:
                    break
            if loaded == 0:
                return None

        raw_tokens = re.findall(r"[a-zA-Z0-9_-]{2,}", query_text.lower())
        kw_tokens = [tok for tok in raw_tokens if tok not in _QUESTION_STOPWORDS]
        kw_query = " ".join(kw_tokens) if kw_tokens else query_text.strip()
        proper_nouns = {
            tok.lower()
            for idx, tok in enumerate(re.findall(r"[A-Za-z][a-zA-Z0-9_-]{1,}", query_text))
            if idx > 0 and tok[0].isupper() and tok.lower() not in _QUESTION_STOPWORDS
        }

        candidates: list[str] = []
        if kw_query:
            candidates.append(kw_query)
        if target_subject and target_subject.strip() and target_subject.strip() not in candidates:
            candidates.append(target_subject.strip())
        if query_text.strip() not in candidates:
            candidates.append(query_text.strip())

        hits: list[Any] = []
        for search_q in candidates:
            hits = hybrid_index.query(tenant_id=tenant_id, query_text=search_q, top_k=8)
            if hits:
                break
        if not hits:
            return None

        kw_set = set(kw_tokens or raw_tokens)
        ranked_spans: list[tuple[int, float, Any, str]] = []
        for hit in hits:
            span_txt = (
                span_store.read_span_text(tenant_id, hit.span_id, include_overlap=False) or ""
            )
            if not span_txt.strip():
                continue
            span_words = set(re.findall(r"[a-zA-Z0-9_-]{2,}", span_txt.lower()))
            distinct_kw = len(kw_set & span_words)
            proper_bonus = 2 * len(proper_nouns & span_words)
            ranked_spans.append(
                (distinct_kw + proper_bonus, float(getattr(hit, "score", 0.0)), hit, span_txt)
            )
        ranked_spans.sort(key=lambda item: (item[0], item[1]), reverse=True)

        excerpts: list[str] = []
        seen_sentences: set[str] = set()
        for _rank, _score, hit, span_txt in ranked_spans[:2]:
            scored_sents: list[tuple[int, int, str]] = []
            for idx, sent in enumerate(_SENTENCE_SPLIT_RE.split(span_txt)):
                cleaned = re.sub(r"\s+", " ", sent).strip()
                if len(cleaned) < 20:
                    continue
                sent_words = set(re.findall(r"[a-zA-Z0-9_-]{2,}", cleaned.lower()))
                overlap = len(kw_set & sent_words) + 2 * len(proper_nouns & sent_words)
                scored_sents.append((overlap, -idx, cleaned))
            scored_sents.sort(reverse=True)
            chosen = (
                [s for _, _, s in scored_sents[:2]] if scored_sents else [span_txt[:240].strip()]
            )
            for sent in chosen:
                if sent in seen_sentences:
                    continue
                seen_sentences.add(sent)
                snippet = sent if len(sent) <= 280 else sent[:277].rstrip() + "..."
                excerpts.append(f"- {snippet} [Source: {hit.doc_id} ({hit.span_id})]")

        if not excerpts:
            return None
        return "Based on ingested knowledge:\n" + "\n".join(excerpts), len(hits)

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
            grounded = self._answer_from_span_store(turn.raw_input, target_subject=subj)
            if grounded is not None:
                from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState

                grounded_text, hit_count = grounded
                turn.response_text = grounded_text
                if turn.epistemic_state is None:
                    turn.epistemic_state = CognitiveEpistemicState(
                        target_predicate="span_retrieval",
                        target_subject=turn.raw_input.strip(),
                        is_known=True,
                        confidence=0.80,
                        uncertainty=0.20,
                        support_count=max(1, hit_count),
                        raw_belief_value=grounded_text,
                        provenance="out_of_core_span_store",
                    )
                else:
                    turn.epistemic_state = CognitiveEpistemicState(
                        target_predicate=turn.epistemic_state.target_predicate,
                        target_subject=turn.epistemic_state.target_subject,
                        target_object=turn.epistemic_state.target_object,
                        is_known=True,
                        confidence=0.80,
                        uncertainty=0.20,
                        support_count=max(1, hit_count),
                        freshness=turn.epistemic_state.freshness,
                        source_quality=turn.epistemic_state.source_quality,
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

    def _preflight_segments(
        self,
        lang_rt: Any,
        segments: list[str],
        *,
        language: str,
        speaker: str,
        session_id: str,
        turn_ctx: Any,
        raw_text: str,
    ) -> Any | None:
        """Pure turn-wide preflight: abort the whole turn before any write or execution.

        Analyses and authorizes every segment against a scoped discourse snapshot that is
        always restored afterwards. Only COMMAND/QUERY failures (unresolved/ambiguous
        references, refused quoted/conditional instructions, denied plans) abort the turn.
        """
        from hbllm.hcir.language.core.semantic_frame import FrameType as _FT
        from hbllm.hcir.language.core.semantic_frame import LanguageErrorType
        from hbllm.hcir.language.runtime import LanguageTurnResult as _LTR

        resolver = lang_rt._ref_resolver
        snap = resolver.snapshot_scope(turn_context=turn_ctx)
        staged_concepts: set[str] = set()
        try:
            resolver.next_turn(turn_context=turn_ctx)
            for seg in segments:
                early, frame, grounded, _ = lang_rt.analyze_turn(
                    seg,
                    language=language,
                    speaker=speaker,
                    session_id=session_id,
                    advance_turn=False,
                    turn_context=turn_ctx,
                    commit_social=False,
                )
                failure: Any | None = None
                if early is not None:
                    if (
                        not early.is_success
                        and early.error_type == LanguageErrorType.UNSUPPORTED_CONSTRUCTION
                    ):
                        failure = early
                elif frame is not None and grounded is not None:
                    denied = lang_rt.authorize_plan(
                        seg, frame, grounded, turn_ctx, commit_social=False
                    )
                    if (
                        denied is not None
                        and not denied.is_success
                        and frame.frame_type in (_FT.COMMAND, _FT.QUERY)
                    ):
                        # If a prior ASSERTION in the same turn staged the queried entity,
                        # Phase 2 will materialize it before this QUERY executes.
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
                        if not staged_hit:
                            failure = denied
                    elif denied is None:
                        lang_rt._commit_pending_mentions(grounded, turn_ctx)
                        if frame.frame_type != _FT.COMMAND:
                            lang_rt._register_frame_topics(frame, grounded, turn_context=turn_ctx)
                        if frame.frame_type == _FT.ASSERTION:
                            for _, c_name, _ in grounded.pending_mentions:
                                if c_name and str(c_name).strip():
                                    staged_concepts.add(str(c_name).strip().lower())
                            for ref in frame.arguments.values():
                                if ref is not None and ref.concept_name:
                                    staged_concepts.add(str(ref.concept_name).strip().lower())
                if failure is not None:
                    return _LTR(
                        raw_input=raw_text,
                        language=language,
                        semantic_frame=failure.semantic_frame,
                        grounded_frame=failure.grounded_frame,
                        is_success=False,
                        error_type=failure.error_type,
                        error_detail=failure.error_detail,
                        response_text=failure.response_text,
                        turn_status="aborted",
                    )
            return None
        finally:
            resolver.restore_scope(snap, turn_context=turn_ctx)

    def process_dialogue(
        self,
        dialogue: Any,
        speaker_id: str = "user",
        language: str | None = None,
        *,
        session_id: str = "default",
        principal: Any | None = None,
    ) -> Any:
        """Process natural language dialogue via Pure-HCIR multi-clause & single-turn pipeline."""
        from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
        from hbllm.hcir.language.core.discourse import (
            DiscourseSegmenter,
            ExpositoryProseProcessor,
        )
        from hbllm.hcir.language.core.semantic_frame import (
            LanguageErrorType,
            LanguageMetadata,
            SemanticFrame,
        )
        from hbllm.hcir.language.runtime import LanguageTurnResult, MultilingualLanguageRuntime

        if isinstance(dialogue, ObservationEnvelope) and self.bridge is not None:
            return self.bridge.process_dialogue(dialogue, speaker_id=speaker_id)

        text = (
            str(dialogue.metadata.get("text", ""))
            if isinstance(dialogue, ObservationEnvelope)
            else str(dialogue)
        )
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

        if len(segments) <= 1:
            turn = lang_rt.process_utterance(
                text,
                language=language,
                speaker=speaker,
                session_id=session_id,
                turn_context=turn_ctx,
            )
            if not turn.is_success and self._is_natural_question(text, language=language):
                grounded = self._answer_from_span_store(text)
                if grounded is not None:
                    from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState

                    grounded_text, hit_count = grounded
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
                            confidence=0.80,
                            uncertainty=0.20,
                            support_count=max(1, hit_count),
                            is_known=True,
                            raw_belief_value=grounded_text,
                            provenance="out_of_core_span_store",
                        ),
                        response_text=grounded_text,
                        is_success=True,
                    )
            has_complex_clause = any(
                kw in text.lower()
                for kw in (" and ", " because ", " that ", " which ", " who ", " to ")
            )
            if (
                not turn.is_success
                and turn.error_type == LanguageErrorType.UNRESOLVED_LANGUAGE
                and len(text.split()) >= 5
            ) or (
                turn.is_success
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
                    turn = self.execute_language_turn(
                        turn,
                        lang_rt,
                        speaker,
                        principal=principal,
                        turn_context=turn_ctx,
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
            elif turn.error_type == LanguageErrorType.UNRESOLVED_LANGUAGE:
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
                    )
                    if curiosity is not None:
                        turn = lang_rt._build_social_turn_result(
                            raw_input=text, language=language, pragmatic=curiosity
                        )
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
            preflight_fail = self._preflight_segments(
                lang_rt,
                segments,
                language=language,
                speaker=speaker,
                session_id=session_id,
                turn_ctx=turn_ctx,
                raw_text=text,
            )
            if preflight_fail is not None:
                turn = preflight_fail
            else:
                eff_tenant = getattr(self.workspace, "tenant_id", None) or "default"
                lang_rt._ref_resolver.next_turn(turn_context=turn_ctx)
                sub_turns: list[LanguageTurnResult] = []
                for seg in segments:
                    sub = lang_rt.process_utterance(
                        seg,
                        language=language,
                        speaker=speaker,
                        session_id=session_id,
                        advance_turn=False,
                        turn_context=turn_ctx,
                    )
                    if sub.is_success:
                        sub = self.execute_language_turn(
                            sub,
                            lang_rt,
                            speaker,
                            principal=principal,
                            turn_context=turn_ctx,
                        )
                        sub_turns.append(sub)
                    else:
                        summary = prose_proc.ingest_prose(
                            seg,
                            workspace=self.workspace,
                            tiered_workspace=self.tiered_workspace,
                            ontology_store=lang_rt._ontology_store,
                            reference_resolver=lang_rt._ref_resolver,
                            parser=active_parser,
                            source_label="user_dialogue",
                            turn_context=turn_ctx,
                        )
                        if summary.propositions:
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

        neuromod = self.services.neuromodulation or self.services.extensions.get("neuromodulation")
        if turn.is_success:
            if neuromod is not None and hasattr(neuromod, "signal_reward"):
                neuromod.signal_reward(0.2)
            return turn

        if neuromod is not None and hasattr(neuromod, "signal_novelty"):
            neuromod.signal_novelty(0.3)

        scaffold = self.services.extensions.get("llm_scaffold")
        if (
            scaffold is not None
            and not getattr(scaffold, "retired", False)
            and self.config.enable_brain_llm
        ):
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
