"""Multilingual Non-LLM Language Runtime for A16.

The unified orchestrator connecting natural language utterances to HCIR cognition:
1. Pluggable Language Engines (English, Sinhala, etc.)
2. Language-Neutral SemanticFrames
3. Reference & Grounding Resolver (A13/A15)
4. HCIR Gateway (Evidence, Queries, Goals)
5. Calibrated Surface Realization
6. Interlingual Semantic Transfer
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.graph import (
    CognitiveGraph,
    ConceptNode,
    ConstructionNode,
    GroundedConceptNode,
    HCIRNodeType,
    PhysicalEntityNode,
    SkillNode,
)
from hbllm.hcir.language.core.dialogue_state import DialogueStateManager
from hbllm.hcir.language.core.discourse import DiscourseSegmenter
from hbllm.hcir.language.core.epistemic_policy import (
    CognitiveEpistemicState,
    EpistemicRealizationPolicy,
)
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.grounding import GroundingResolver
from hbllm.hcir.language.core.pragmatic_dialogue import PragmaticDialogueEngine, PragmaticTurnResult
from hbllm.hcir.language.core.profile import LanguageProfile
from hbllm.hcir.language.core.protocol import LanguageParser, LanguageRealizer
from hbllm.hcir.language.core.reference import ReferenceResolver, is_anaphoric_term
from hbllm.hcir.language.core.semantic_frame import (
    FrameType,
    GroundedSemanticFrame,
    LanguageErrorType,
    LanguageMetadata,
    SemanticFrame,
)
from hbllm.hcir.language.core.trace import (
    ClaimEvalOutcome,
    NativeExecutionAuditor,
    TurnTrace,
    TurnTraceStore,
    current_peak_rss_kb,
    redact_sensitive_content,
)
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.core.universal_engine import (
    UniversalLanguageParser,
    UniversalLanguageRealizer,
)
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.language.english.realizer import EnglishRealizer
from hbllm.hcir.language.sinhala.parser import SinhalaParser
from hbllm.hcir.language.sinhala.realizer import SinhalaRealizer
from hbllm.hcir.language.tamil.parser import TamilParser
from hbllm.hcir.language.tamil.realizer import TamilRealizer

logger = logging.getLogger(__name__)

DEFAULT_PROFILES_DIR: Path = Path(__file__).resolve().parent / "profiles"


@dataclass
class LanguageTurnResult:
    """Complete result of processing a language turn."""

    raw_input: str
    language: str
    semantic_frame: SemanticFrame
    grounded_frame: GroundedSemanticFrame | None = None
    epistemic_state: CognitiveEpistemicState | None = None
    response_text: str = ""
    is_success: bool = True
    error_type: LanguageErrorType | None = None
    error_detail: str = ""
    hcir_node_id: str | None = (
        None  # EvidenceNode ID (for assertions) or GoalNode ID (for commands)
    )
    intervention_id: str | None = None
    pending_intervention: bool = False
    sub_results: list[LanguageTurnResult] = field(default_factory=list)
    turn_status: str = "committed"
    transition_status: str = "completed"
    memory_commit_status: str = "committed"
    context_version: int = 0
    pending_social_plan: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    meaning_ir: Any | None = None
    parse_result: Any | None = None
    trace: TurnTrace | None = None
    steps_executed: int = 0
    cited_source_ids: list[str] = field(default_factory=list)
    provenance_kind: str = ""
    confidence_kind: str = "unavailable"
    derivation: list[str] = field(default_factory=list)


class MultilingualLanguageRuntime:
    """Orchestrates non-LLM multilingual parsing, grounding, and realization.

    Usage::

        runtime = MultilingualLanguageRuntime(graph)

        # 1. Assertion
        res = runtime.process_utterance("The red ball is on the table.")

        # 2. Query
        res = runtime.process_utterance("Where is the red ball?")
        # res.response_text -> "The ball is on the table."

        # 3. Multilingual Query in Sinhala
        res = runtime.process_utterance("බෝලය කොහෙද?", language="si")
        # res.response_text -> "බෝලය මේසය මත තියෙනවා."

        # 4. Interlingual Semantic Transfer (English -> Sinhala)
        sin_text = runtime.translate("The red ball is on the table.", source_lang="en", target_lang="si")
    """

    def __init__(
        self,
        graph: CognitiveGraph,
        reference_resolver: ReferenceResolver | None = None,
        epistemic_policy: EpistemicRealizationPolicy | None = None,
        workspace: Any | None = None,
        ontology_store: Any | None = None,
    ) -> None:
        self._graph = graph
        self._workspace = workspace
        self._ref_resolver = reference_resolver or ReferenceResolver()
        self._epistemic_policy = epistemic_policy or EpistemicRealizationPolicy()
        tiered_ws = getattr(workspace, "_tiered_workspace", None)
        self._gateway = HCIRGateway(
            graph,
            workspace=workspace,
            ontology_store=None,  # Set after ontology_store init below
            tiered_workspace=tiered_ws,
        )
        self._dialogue_state = DialogueStateManager(
            graph=graph, workspace=workspace, tiered_workspace=tiered_ws
        )
        self._pragmatic_dialogue = PragmaticDialogueEngine(
            graph=graph,
            workspace=workspace,
            tiered_workspace=tiered_ws,
            dialogue_state=self._dialogue_state,
        )
        self._dyn_vocab_sigs: dict[str, tuple[Any, ...]] = {}
        self._profile_versions: dict[str, int] = {}
        self._seed_command_verbs: tuple[str, ...] | None = None
        self._trace_store = TurnTraceStore(max_traces=512)

        if ontology_store is None:
            from hbllm.hcir.language.ontology_store import (
                DEFAULT_ONTOLOGY_DB,
                LexicalOntologyStore,
            )

            try:
                ontology_store = LexicalOntologyStore(DEFAULT_ONTOLOGY_DB)
            except Exception as exc:
                logger.debug("Failed to initialize LexicalOntologyStore: %s", exc)
        self._ontology_store = ontology_store

        # Wire ontology_store into gateway and dialogue state manager
        self._gateway._ontology_store = ontology_store
        self._dialogue_state.attach_ontology_store(ontology_store)

        # Register language engines
        en_parser = EnglishParser()
        si_parser = SinhalaParser()
        ta_parser = TamilParser()
        if ontology_store is not None:
            en_parser._lexicon.attach_ontology_store(ontology_store)
            si_parser._lexicon.attach_ontology_store(ontology_store)
            ta_parser._lexicon.attach_ontology_store(ontology_store)
        if graph.node_count > 0:
            from hbllm.hcir.language.ontology_bootstrap import OntologyBootstrapper

            OntologyBootstrapper.hydrate_lexicon(graph, en_parser._lexicon, language="en")

        self._grounding_resolver = GroundingResolver(
            graph,
            self._ref_resolver,
            workspace=workspace,
            lexicon=en_parser._lexicon,
        )

        self._parsers: dict[str, LanguageParser] = {
            "en": en_parser,
            "si": si_parser,
            "ta": ta_parser,
        }
        self._realizers: dict[str, LanguageRealizer] = {
            "en": EnglishRealizer(self._epistemic_policy),
            "si": SinhalaRealizer(self._epistemic_policy),
            "ta": TamilRealizer(self._epistemic_policy),
        }

        # Auto-discover declarative LanguageProfiles (Universal Cognitive Grammar)
        self._profiles: dict[str, LanguageProfile] = {}
        self._load_default_profiles()

    def _sync_tiered_workspace(self, tiered_workspace: Any | None) -> None:
        """Keep TieredWorkspace attached consistently across gateway and dialogue components."""
        if tiered_workspace is None:
            return
        self._gateway._tiered_workspace = tiered_workspace
        self._dialogue_state.sync_tiered_workspace(tiered_workspace)
        self._pragmatic_dialogue.sync_tiered_workspace(tiered_workspace)

    def observe_conversation_pair(
        self,
        input_text: str,
        response_text: str,
        *,
        language: str = "en",
        pragmatic_act: str = "learned_exchange",
        tenant_id: str | None = None,
        trigger_tokens: Sequence[str] | None = None,
        syntactic_template: str | None = None,
        response_templates: Sequence[str] | None = None,
        persist_slots: Sequence[str] = (),
    ) -> tuple[ConstructionNode, SkillNode]:
        """Teach a new conversational exchange pair bottom-up (ConstructionNode + SkillNode)."""
        eff_tenant = tenant_id or getattr(self._workspace, "tenant_id", None) or "default"
        return self._pragmatic_dialogue.observe_turn_pair(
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
        pairs: Sequence[tuple[str, str]],
        *,
        language: str = "en",
        pragmatic_act: str = "induced_exchange",
        tenant_id: str | None = None,
        min_support: int = 2,
    ) -> list[tuple[ConstructionNode, SkillNode]]:
        """Induce generalized conversational constructions from raw ``(input, reply)`` pairs."""
        eff_tenant = tenant_id or getattr(self._workspace, "tenant_id", None) or "default"
        return self._pragmatic_dialogue.observe_examples_and_induce(
            pairs,
            language=language,
            pragmatic_act=pragmatic_act,
            tenant_id=eff_tenant,
            min_support=min_support,
        )

    def record_conversation_feedback(
        self,
        construction_id: str,
        *,
        positive: bool,
        tenant_id: str | None = None,
    ) -> bool:
        """Update Beta posterior for a conversational ConstructionNode."""
        eff_tenant = tenant_id or getattr(self._workspace, "tenant_id", None) or "default"
        return self._pragmatic_dialogue.record_feedback(
            construction_id, positive=positive, tenant_id=eff_tenant
        )

    @staticmethod
    def _build_social_turn_result(
        *,
        raw_input: str,
        language: str,
        pragmatic: PragmaticTurnResult,
    ) -> LanguageTurnResult:
        meta = LanguageMetadata(
            language=language,
            raw_text=raw_input,
            pragmatic_act=pragmatic.pragmatic_act,
        )
        frame = SemanticFrame(
            frame_type=FrameType.SOCIAL,
            predicate=pragmatic.pragmatic_act,
            metadata=meta,
            provenance="pragmatic_dialogue",
        )
        ep = CognitiveEpistemicState(
            target_predicate=pragmatic.pragmatic_act,
            target_subject=pragmatic.construction_id,
            confidence=0.25 if pragmatic.is_fallback else min(0.95, max(0.5, pragmatic.score)),
            uncertainty=0.75
            if pragmatic.is_fallback
            else max(0.05, 1.0 - min(0.95, pragmatic.score)),
            support_count=0 if pragmatic.is_fallback else 1,
            is_known=not pragmatic.is_fallback,
            provenance="curiosity_fallback" if pragmatic.is_fallback else "conversational_context",
        )
        return LanguageTurnResult(
            raw_input=raw_input,
            language=language,
            semantic_frame=frame,
            epistemic_state=ep,
            response_text=pragmatic.response_text,
            is_success=True,
            turn_status="curiosity_fallback" if pragmatic.is_fallback else "committed",
            transition_status="partial" if pragmatic.is_fallback else "completed",
            hcir_node_id=pragmatic.episode_id,
            pending_social_plan=pragmatic.plan_payload,
        )

    def attach_ontology_store(self, ontology_store: Any) -> None:
        """Attach or update the LexicalOntologyStore across parsers and gateway."""
        self._ontology_store = ontology_store
        self._gateway._ontology_store = ontology_store
        self._dialogue_state.attach_ontology_store(ontology_store)
        for lang, parser in self._parsers.items():
            if hasattr(parser, "_lexicon") and hasattr(parser._lexicon, "attach_ontology_store"):
                parser._lexicon.attach_ontology_store(ontology_store)

    def _load_default_profiles(self) -> None:
        """Auto-discover and load declarative LanguageProfiles from profiles/."""
        if not DEFAULT_PROFILES_DIR.exists():
            return
        for json_file in sorted(DEFAULT_PROFILES_DIR.glob("*.json")):
            try:
                prof = LanguageProfile.from_file(json_file)
                self.register_profile(prof)
            except Exception as exc:
                logger.debug("Failed to load language profile %s: %s", json_file, exc)

    def register_profile(self, profile: LanguageProfile) -> None:
        """Register or atomically reload a declarative LanguageProfile."""
        iso = profile.iso_code
        prev_prof = self._profiles.get(iso)
        self._profiles[iso] = profile
        self._profile_versions[iso] = self._profile_versions.get(iso, 0) + 1
        existing_parser = self._parsers.get(iso)
        if existing_parser is None or (
            prev_prof is not None and isinstance(existing_parser, UniversalLanguageParser)
        ):
            self._parsers[iso] = UniversalLanguageParser(
                profile, ontology_store=self._ontology_store
            )
        existing_realizer = self._realizers.get(iso)
        if existing_realizer is None or (
            prev_prof is not None and isinstance(existing_realizer, UniversalLanguageRealizer)
        ):
            self._realizers[iso] = UniversalLanguageRealizer(
                profile, epistemic_policy=self._epistemic_policy
            )
        self._dyn_vocab_sigs.pop(iso, None)

    def capability_matrix(self) -> dict[str, dict[str, str]]:
        """Return per-language tested capability matrix without claiming parity."""
        from hbllm.hcir.language.core.profile import get_language_capabilities

        return {lang: get_language_capabilities(lang) for lang in self.supported_languages}

    def load_profile(self, path_or_code: str | Path) -> LanguageProfile:
        """Load and register a LanguageProfile from a file path or known ISO code."""
        p = Path(path_or_code)
        if not p.exists() and isinstance(path_or_code, str):
            p = DEFAULT_PROFILES_DIR / f"{path_or_code}.json"
        if not p.exists():
            raise FileNotFoundError(f"Language profile not found: {path_or_code}")
        prof = LanguageProfile.from_file(p)
        self.register_profile(prof)
        return prof

    def get_profile(self, lang_code: str) -> LanguageProfile | None:
        """Get the registered LanguageProfile for *lang_code* if available."""
        return self._profiles.get(lang_code)

    @property
    def supported_languages(self) -> list[str]:
        """Return list of all supported ISO language codes."""
        return sorted(self._parsers.keys())

    def register_language(
        self,
        lang_code: str,
        parser: LanguageParser,
        realizer: LanguageRealizer,
    ) -> None:
        """Register a new language engine."""
        self._parsers[lang_code] = parser
        self._realizers[lang_code] = realizer

    # ── Utterance Processing Pipeline ─────────────────────────────────

    def _sync_dynamic_vocabulary(self, parser: LanguageParser) -> None:
        """Keep parser's Tier-1 typo normalizer synchronized via per-parser revision keys."""
        if not hasattr(parser, "set_dynamic_vocabulary"):
            return
        tiered_ws = self._gateway._tiered_workspace or getattr(
            self._workspace, "_tiered_workspace", None
        )
        p_graph = getattr(getattr(tiered_ws, "persistent", None), "graph", None)
        p_rev = int(getattr(p_graph, "revision", p_graph.node_count if p_graph is not None else 0))
        w_rev = int(getattr(self._graph, "revision", self._graph.node_count))
        ont_rev = int(getattr(self._ontology_store, "revision", 0)) if self._ontology_store else 0
        tenant_id = getattr(self._workspace, "tenant_id", None) or "default"
        p_lang = getattr(getattr(parser, "profile", None), "iso_code", None) or (
            "en" if isinstance(parser, EnglishParser) else "unknown"
        )
        prof = self._profiles.get(p_lang)
        prof_ver = (
            getattr(prof, "profile_version", "1.0.0"),
            self._profile_versions.get(p_lang, 0),
        )
        cache_key = f"{tenant_id}:{p_lang}:{id(parser)}"
        sig = (w_rev, p_rev, ont_rev, prof_ver, tenant_id, p_lang)
        if sig == self._dyn_vocab_sigs.get(cache_key):
            return
        self._dyn_vocab_sigs[cache_key] = sig

        vocab: list[str] = []
        learned_verbs: set[str] = set()
        if self._seed_command_verbs is None:
            from hbllm.hcir.seed.loader import load_constructions_spec

            seed_vmap = (load_constructions_spec("en").get("lexical_rules") or {}).get(
                "verb_capability_map"
            ) or {}
            self._seed_command_verbs = tuple(sorted(str(k).strip().lower() for k in seed_vmap if k))
        learned_verbs.update(self._seed_command_verbs)

        def _visible_to_tenant(node: Any) -> bool:
            if not tenant_id:
                return True
            scope = getattr(node, "scope", None)
            if scope is None:
                return True
            sec = getattr(scope, "security_level", None)
            sec_val = str(getattr(sec, "value", sec) or "").lower()
            if sec_val in ("system", "public"):
                return True
            node_tenant = getattr(scope, "tenant_id", None)
            return node_tenant in (None, tenant_id, "system")

        for node in self._graph.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
            if (
                isinstance(node, PhysicalEntityNode)
                and node.entity_type
                and _visible_to_tenant(node)
            ):
                vocab.append(node.entity_type)
        for node in self._graph.nodes_by_type(HCIRNodeType.GROUNDED_CONCEPT):
            if (
                isinstance(node, GroundedConceptNode)
                and node.concept_name
                and _visible_to_tenant(node)
            ):
                vocab.append(node.concept_name)
        for g_src in (self._graph, p_graph):
            if g_src is None:
                continue
            for node in g_src.nodes_by_type(HCIRNodeType.CONCEPT):
                if isinstance(node, ConceptNode) and node.label and _visible_to_tenant(node):
                    vocab.append(node.label)
            for node in g_src.nodes_by_type(HCIRNodeType.CONSTRUCTION):
                if isinstance(node, ConstructionNode) and _visible_to_tenant(node):
                    # Promote triggers as command verbs ONLY for verified executable command schemas
                    intent = str(getattr(node, "intent_type", "") or "").lower()
                    mapping = getattr(node, "semantic_mapping", None) or {}
                    has_exec_cap = intent == "command" or bool(mapping.get("capability"))
                    if has_exec_cap:
                        learned_verbs.update(node.trigger_tokens)
            for node in g_src.nodes_by_type(HCIRNodeType.SKILL):
                if isinstance(node, SkillNode) and node.skill_name and _visible_to_tenant(node):
                    bstream = getattr(node, "bytecode_stream", None) or {}
                    instrs = bstream.get("instructions", []) if isinstance(bstream, dict) else []
                    has_execute = any(
                        str(ins.get("opcode", "")).lower() == "execute"
                        for ins in instrs
                        if isinstance(ins, dict)
                    )
                    if has_execute:
                        learned_verbs.add(node.skill_name)
        vocab.extend(sorted(learned_verbs))
        parser.set_dynamic_vocabulary(vocab)
        if hasattr(parser, "set_command_verbs"):
            parser.set_command_verbs(learned_verbs)
        elif learned_verbs and isinstance(parser, (EnglishParser, UniversalLanguageParser)):
            parser.register_command_verbs(learned_verbs)

    def process_discourse(
        self,
        text: str,
        language: str = "en",
        speaker: str = "human",
        *,
        session_id: str = "default",
        turn_context: TurnContext | None = None,
    ) -> list[LanguageTurnResult]:
        """Process multi-sentence / multi-clause discourse sequentially within one turn."""
        segments = DiscourseSegmenter.segment(text) if language == "en" else [text]
        if not segments:
            segments = [text]
        eff_tenant = getattr(self._workspace, "tenant_id", None) or "default"
        turn_ctx = turn_context or TurnContext(
            tenant_id=eff_tenant,
            speaker_id=speaker,
            session_id=session_id,
            language=language,
        )
        try:
            turn_ctx.validate_principal_tenant(eff_tenant)
        except PermissionError as exc:
            err_frame = SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                error_detail=str(exc),
            )
            return [
                LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=err_frame,
                    is_success=False,
                    error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                    error_detail=str(exc),
                    response_text="Permission denied for principal tenant scope.",
                )
            ]
        self._ref_resolver.next_turn(turn_context=turn_ctx)
        return [
            self.process_utterance(
                seg,
                language=language,
                speaker=speaker,
                session_id=session_id,
                advance_turn=False,
                turn_context=turn_ctx,
            )
            for seg in segments
        ]

    @staticmethod
    def _has_anaphoric_argument(frame: SemanticFrame) -> bool:
        """Return True if any argument in *frame* is an anaphoric pronoun."""
        for ref in frame.arguments.values():
            if ref is None:
                continue
            if ref.specifier == "anaphoric" or is_anaphoric_term(ref.concept_name):
                return True
        return False

    def analyze_turn(
        self,
        text: str,
        *,
        language: str = "en",
        speaker: str = "human",
        session_id: str = "default",
        advance_turn: bool = True,
        turn_context: TurnContext | None = None,
        commit_social: bool = True,
        reference_resolver_override: ReferenceResolver | None = None,
    ) -> tuple[
        LanguageTurnResult | None, SemanticFrame | None, GroundedSemanticFrame | None, TurnContext
    ]:
        """Pure pre-commit turn analysis: scope context, parse, and side-effect-free grounding."""
        parser = self._parsers.get(language)
        realizer = self._realizers.get(language)
        eff_tenant = getattr(self._workspace, "tenant_id", None) or "default"
        turn_ctx = turn_context or TurnContext(
            tenant_id=eff_tenant,
            speaker_id=speaker,
            session_id=session_id,
            language=language,
        )
        try:
            turn_ctx.validate_principal_tenant(eff_tenant)
        except PermissionError as exc:
            err_frame = SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                error_detail=str(exc),
            )
            prof = self._profiles.get(language)
            perm_msg = (
                (prof.localized_messages or {}).get("permission_denied")
                if prof is not None
                else None
            ) or "Permission denied for principal tenant scope."
            return (
                LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=err_frame,
                    is_success=False,
                    error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                    error_detail=str(exc),
                    response_text=perm_msg,
                ),
                None,
                None,
                turn_ctx,
            )

        ref_resolver = reference_resolver_override or self._ref_resolver
        if not parser or not realizer:
            social_unknown = self._pragmatic_dialogue.handle_turn(
                text,
                language=language,
                speaker_id=speaker,
                tenant_id=eff_tenant,
                session_id=session_id,
                exact_only=False,
                allow_fallback=False,
                commit=commit_social,
                turn_context=turn_ctx,
            )
            if social_unknown is not None:
                if advance_turn:
                    ref_resolver.next_turn(turn_context=turn_ctx)
                return (
                    self._build_social_turn_result(
                        raw_input=text, language=language, pragmatic=social_unknown
                    ),
                    None,
                    None,
                    turn_ctx,
                )
            err_prof = self._profiles.get(language) or self._profiles.get("en")
            unsup_tpl = (
                (err_prof.localized_messages or {}).get("unsupported_language")
                if err_prof is not None
                else None
            ) or "Language '{language}' is not supported."
            unsup_msg = unsup_tpl.format(language=language)
            err_frame = SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNSUPPORTED_LANGUAGE,
                error_detail=unsup_msg,
            )
            return (
                LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=err_frame,
                    is_success=False,
                    error_type=LanguageErrorType.UNSUPPORTED_LANGUAGE,
                    error_detail=unsup_msg,
                    response_text=unsup_msg,
                ),
                None,
                None,
                turn_ctx,
            )

        if advance_turn:
            ref_resolver.next_turn(turn_context=turn_ctx)
        self._sync_dynamic_vocabulary(parser)

        exact_social = self._pragmatic_dialogue.handle_turn(
            text,
            language=language,
            speaker_id=speaker,
            tenant_id=eff_tenant,
            session_id=session_id,
            exact_only=True,
            literal_or_seed_only=True,
            allow_fallback=False,
            commit=commit_social,
            turn_context=turn_ctx,
        )
        if exact_social is not None:
            return (
                self._build_social_turn_result(
                    raw_input=text, language=language, pragmatic=exact_social
                ),
                None,
                None,
                turn_ctx,
            )

        parse_res = None
        if hasattr(parser, "parse_meaning"):
            parse_res = parser.parse_meaning(text)
            from hbllm.hcir.language.core.meaning_ir import (
                ConditionalClause,
                ConditionalKind,
                IllocutionaryAct,
                InstructionPlanIR,
                ParseStatus,
                QuotationAttribution,
            )

            if parse_res.status == ParseStatus.AMBIGUOUS:
                frame = parse_res.to_semantic_frame_or_error()
                return (
                    LanguageTurnResult(
                        raw_input=text,
                        language=language,
                        semantic_frame=frame,
                        is_success=False,
                        error_type=LanguageErrorType.AMBIGUOUS_REFERENCE,
                        error_detail="; ".join(parse_res.diagnostics),
                        response_text="Your phrasing has multiple possible meanings; please clarify the attachment or target.",
                        turn_status="aborted",
                        meaning_ir=parse_res.primary_meaning,
                        parse_result=parse_res,
                    ),
                    None,
                    None,
                    turn_ctx,
                )
            if parse_res.status == ParseStatus.PARTIAL:
                frame = parse_res.to_semantic_frame_or_error()
                return (
                    LanguageTurnResult(
                        raw_input=text,
                        language=language,
                        semantic_frame=frame,
                        is_success=False,
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail=frame.error_detail,
                        response_text="I only understood part of that sentence and cannot execute or store a truncated meaning.",
                        turn_status="aborted",
                        meaning_ir=parse_res.primary_meaning,
                        parse_result=parse_res,
                    ),
                    None,
                    None,
                    turn_ctx,
                )
            if (
                parse_res.status == ParseStatus.COMPLETE
                and parse_res.primary_meaning is not None
                and parse_res.primary_meaning.is_lossy_for_semantic_frame
            ):
                mir = parse_res.primary_meaning
                # Refuse commands inside reported speech without executing
                is_hypothetical_command = (
                    isinstance(mir.root, ConditionalClause)
                    and mir.root.kind
                    in (
                        ConditionalKind.IF,
                        ConditionalKind.UNLESS,
                    )
                    and (
                        isinstance(mir.root.consequent, InstructionPlanIR)
                        or isinstance(mir.root.alternative, InstructionPlanIR)
                    )
                )
                if is_hypothetical_command or (
                    isinstance(mir.root, QuotationAttribution)
                    and isinstance(mir.root.embedded_meaning, InstructionPlanIR)
                ):
                    err_q = SemanticFrame(
                        frame_type=FrameType.ERROR,
                        error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
                        error_detail="conditional_or_reported_instruction_not_executed",
                        metadata=LanguageMetadata(language=language, raw_text=text),
                        meaning_ir=mir,
                    )
                    refusal = self._non_executing_refusal(text, language, err_q)
                    refusal.meaning_ir = mir
                    refusal.parse_result = parse_res
                    return refusal, None, None, turn_ctx

                comp_ftype = (
                    FrameType.QUERY
                    if mir.illocutionary_act in (IllocutionaryAct.QUERY, IllocutionaryAct.COMPARE)
                    else FrameType.ASSERTION
                )
                comp_frame = SemanticFrame(
                    frame_type=comp_ftype,
                    predicate="meaning_ir_compositional",
                    metadata=LanguageMetadata(language=language, raw_text=text),
                    provenance=mir.schema_version,
                    meaning_ir=mir,
                    parse_status=ParseStatus.COMPLETE.value,
                )
                grounded_comp = self._grounding_resolver.ground_meaning_ir(
                    mir,
                    comp_frame,
                    turn_context=turn_ctx,
                    reference_resolver=ref_resolver,
                )
                return None, comp_frame, grounded_comp, turn_ctx

        frame = (
            parse_res.legacy_frame
            if parse_res is not None and getattr(parse_res, "legacy_frame", None) is not None
            else parser.parse(text)
        )
        if (
            parse_res is not None
            and frame.meaning_ir is None
            and getattr(parse_res, "primary_meaning", None) is not None
        ):
            frame.meaning_ir = parse_res.primary_meaning
        if self._conditional_or_quoted_command(parser, text, frame):
            return (
                self._non_executing_refusal(text, language, frame),
                None,
                None,
                turn_ctx,
            )
        if frame.is_error:
            soft_social = self._pragmatic_dialogue.handle_turn(
                text,
                language=language,
                speaker_id=speaker,
                tenant_id=eff_tenant,
                session_id=session_id,
                min_score=0.60,
                exact_only=False,
                allow_fallback=False,
                commit=commit_social,
                turn_context=turn_ctx,
            )
            if soft_social is not None:
                return (
                    self._build_social_turn_result(
                        raw_input=text, language=language, pragmatic=soft_social
                    ),
                    None,
                    None,
                    turn_ctx,
                )
            return (
                LanguageTurnResult(
                    raw_input=text,
                    language=language,
                    semantic_frame=frame,
                    is_success=False,
                    error_type=frame.error_type,
                    error_detail=frame.error_detail,
                    response_text="I did not understand that sentence.",
                ),
                None,
                None,
                turn_ctx,
            )

        grounded = self._grounding_resolver.ground_frame(
            frame,
            turn_context=turn_ctx,
            commit_staged=False,
            reference_resolver=ref_resolver,
        )
        return None, frame, grounded, turn_ctx

    @staticmethod
    def _non_executing_refusal(
        text: str, language: str, frame: SemanticFrame
    ) -> LanguageTurnResult:
        """Typed refusal for quoted/conditional instructions (no execution, no writes)."""
        detail = "quoted_or_conditional_instruction_not_executed"
        return LanguageTurnResult(
            raw_input=text,
            language=language,
            semantic_frame=frame,
            is_success=False,
            error_type=LanguageErrorType.UNSUPPORTED_CONSTRUCTION,
            error_detail=detail,
            response_text="I will not act on a quoted, negated, reported, or conditional instruction.",
            turn_status="aborted",
        )

    @staticmethod
    def _conditional_or_quoted_command(
        parser: LanguageParser, text: str, frame: SemanticFrame
    ) -> bool:
        """Structural detection of non-live (quoted, conditional, negated, reported) commands."""
        import re as _re

        if (
            frame.frame_type == FrameType.COMMAND
            and getattr(frame.metadata, "polarity", True) is False
        ):
            return True

        for m in _re.finditer(r'"([^"]+)"|\u201c([^\u201d]+)\u201d', text):
            inner = (m.group(1) or m.group(2) or "").strip()
            if inner and parser.parse(inner).frame_type == FrameType.COMMAND:
                return True

        m_neg = _re.match(r"^\s*(?:do\s+not|don't|never)\s+(.+)$", text, flags=_re.IGNORECASE)
        if m_neg and parser.parse(m_neg.group(1).strip()).frame_type == FrameType.COMMAND:
            return True

        m_rep = _re.match(
            r"^.+?\b(?:asked|told|said|wondered|reported|wrote)\s+(?:if|whether|that|to)\s+(.+)$",
            text,
            flags=_re.IGNORECASE,
        )
        if m_rep:
            tail_clause = _re.sub(
                r"^(?:you|we|they|he|she|i)\s+(?:could|would|should|can|might|may)\s+",
                "",
                m_rep.group(1).strip(),
                flags=_re.IGNORECASE,
            ).strip()
            if tail_clause and parser.parse(tail_clause).frame_type == FrameType.COMMAND:
                return True

        if frame.is_error and "," in text:
            head, tail = text.split(",", 1)
            if (
                head.strip()
                and tail.strip()
                and parser.parse(head.strip()).is_error
                and parser.parse(tail.strip()).frame_type == FrameType.COMMAND
            ):
                return True
        return False

    def authorize_plan(
        self,
        text: str,
        frame: SemanticFrame,
        grounded: GroundedSemanticFrame,
        turn_ctx: TurnContext,
        *,
        commit_social: bool = True,
    ) -> LanguageTurnResult | None:
        """Fail closed on ambiguous references, unresolved anaphors, or non-command grounding gaps."""
        if grounded.grounding_success:
            return None

        err_type = grounded.grounding_error or LanguageErrorType.GROUNDING_FAILED
        err_detail = grounded.grounding_error_detail
        anaphoric_failure = self._has_anaphoric_argument(frame) or (
            "anaphoric" in (err_detail or "").lower()
        )

        # COMMAND frames can ONLY use relaxed ungrounded parameter extraction when
        # grounding did NOT fail on ambiguity OR an unresolved anaphoric pronoun ("Move it...").
        if (
            frame.frame_type == FrameType.COMMAND
            and err_type != LanguageErrorType.AMBIGUOUS_REFERENCE
            and not anaphoric_failure
        ):
            return None

        if (
            frame.frame_type != FrameType.COMMAND
            and err_type != LanguageErrorType.AMBIGUOUS_REFERENCE
        ):
            grounded_social = self._pragmatic_dialogue.handle_turn(
                text,
                language=turn_ctx.language,
                speaker_id=turn_ctx.speaker_id,
                tenant_id=turn_ctx.tenant_id,
                session_id=turn_ctx.session_id,
                min_score=0.72,
                exact_only=False,
                allow_fallback=False,
                commit=commit_social,
                turn_context=turn_ctx,
            )
            if grounded_social is not None:
                return self._build_social_turn_result(
                    raw_input=text, language=turn_ctx.language, pragmatic=grounded_social
                )

        resp = "I could not identify the entity you are referring to."
        if err_type == LanguageErrorType.AMBIGUOUS_REFERENCE:
            candidates_info = ""
            if grounded.candidate_entities:
                for _role, ids in grounded.candidate_entities.items():
                    if len(ids) > 1:
                        names = []
                        for eid in ids:
                            node = self._graph.get_node(eid)
                            if node is not None:
                                props = getattr(node, "properties", {})
                                label = props.get("color", "") or props.get("name", "")
                                etype = getattr(node, "entity_type", "object")
                                names.append(f"{label} {etype}".strip() if label else etype)
                            else:
                                names.append(eid)
                        candidates_info = " (candidates: " + ", ".join(names) + ")"
                        break
            resp = (
                f"There are multiple objects matching your description"
                f"{candidates_info}; please be more specific."
            )

        return LanguageTurnResult(
            raw_input=text,
            language=turn_ctx.language,
            semantic_frame=frame,
            grounded_frame=grounded,
            is_success=False,
            error_type=err_type,
            error_detail=err_detail,
            response_text=resp,
        )

    def execute_plan(
        self,
        text: str,
        frame: SemanticFrame,
        grounded: GroundedSemanticFrame,
        turn_ctx: TurnContext,
    ) -> LanguageTurnResult:
        """Execute authorized ASSERTION, COMMAND, or QUERY plan and update scoped mentions."""
        realizer = self._realizers[turn_ctx.language]
        if frame.meaning_ir is not None and frame.meaning_ir.is_lossy_for_semantic_frame:
            from hbllm.hcir.kernel.contracts import HCIRPersistenceError

            try:
                resp_text, ep_state, node_id = self._gateway.process_meaning_ir(
                    frame.meaning_ir, turn_context=turn_ctx, grounded=grounded
                )
            except (HCIRPersistenceError, ValueError) as exc:
                return LanguageTurnResult(
                    raw_input=text,
                    language=turn_ctx.language,
                    semantic_frame=frame,
                    grounded_frame=grounded,
                    is_success=False,
                    error_type=LanguageErrorType.PERSISTENCE_FAILED,
                    error_detail=str(exc),
                    response_text="I could not process that compositional statement.",
                    meaning_ir=frame.meaning_ir,
                )
            self._commit_pending_mentions(grounded, turn_ctx)
            self._register_frame_topics(frame, grounded, turn_context=turn_ctx)
            return LanguageTurnResult(
                raw_input=text,
                language=turn_ctx.language,
                semantic_frame=frame,
                grounded_frame=grounded,
                epistemic_state=ep_state,
                is_success=True,
                hcir_node_id=node_id,
                response_text=resp_text,
                meaning_ir=frame.meaning_ir,
            )

        if frame.frame_type == FrameType.ASSERTION:
            from hbllm.hcir.kernel.contracts import HCIRPersistenceError

            try:
                evidence_node = self._gateway.process_assertion(
                    grounded, speaker=turn_ctx.speaker_id, turn_context=turn_ctx
                )
            except HCIRPersistenceError as exc:
                logger.error("Language assertion persistence failed: %s", exc)
                return LanguageTurnResult(
                    raw_input=text,
                    language=turn_ctx.language,
                    semantic_frame=frame,
                    grounded_frame=grounded,
                    is_success=False,
                    error_type=LanguageErrorType.PERSISTENCE_FAILED,
                    error_detail=str(exc),
                    response_text="I could not store that in memory right now.",
                )

            self._commit_pending_mentions(grounded, turn_ctx)
            self._register_frame_topics(frame, grounded, turn_context=turn_ctx)

            from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
            from hbllm.hcir.language.core.semantic_frame import ThematicRole

            target_subj = ""
            ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
            if ref is not None and ref.concept_name:
                target_subj = str(ref.concept_name)
            epistemic_state = CognitiveEpistemicState(
                target_predicate=frame.predicate or "assert",
                target_subject=target_subj,
                confidence=0.95,
                uncertainty=0.05,
                support_count=1,
                is_known=True,
            )
            return LanguageTurnResult(
                raw_input=text,
                language=turn_ctx.language,
                semantic_frame=frame,
                grounded_frame=grounded,
                epistemic_state=epistemic_state,
                is_success=True,
                hcir_node_id=evidence_node.id,
                response_text="Understood.",
            )

        if frame.frame_type == FrameType.COMMAND:
            from hbllm.hcir.kernel.contracts import HCIRPersistenceError

            try:
                goal_node = self._gateway.process_command(grounded, turn_context=turn_ctx)
            except (HCIRPersistenceError, ValueError) as exc:
                logger.warning("Language command commit/validation failed: %s", exc)
                err_t = (
                    LanguageErrorType.PERSISTENCE_FAILED
                    if isinstance(exc, HCIRPersistenceError)
                    else LanguageErrorType.UNRESOLVED_LANGUAGE
                )
                return LanguageTurnResult(
                    raw_input=text,
                    language=turn_ctx.language,
                    semantic_frame=frame,
                    grounded_frame=grounded,
                    is_success=False,
                    error_type=err_t,
                    error_detail=str(exc),
                    response_text="I could not commit that goal right now.",
                )
            self._commit_pending_mentions(grounded, turn_ctx)
            self._register_frame_topics(frame, grounded, turn_context=turn_ctx)
            from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState

            return LanguageTurnResult(
                raw_input=text,
                language=turn_ctx.language,
                semantic_frame=frame,
                grounded_frame=grounded,
                epistemic_state=CognitiveEpistemicState(
                    target_predicate=frame.predicate or "command",
                    target_subject=frame.predicate or "command",
                    confidence=0.96,
                    uncertainty=0.04,
                    support_count=1,
                    is_known=True,
                ),
                is_success=True,
                hcir_node_id=goal_node.id,
                response_text="Goal accepted.",
            )

        if frame.frame_type == FrameType.QUERY:
            epistemic_state = self._gateway.process_query(grounded, turn_context=turn_ctx)
            response_text = realizer.realize(epistemic_state, original_frame=frame)
            self._commit_pending_mentions(grounded, turn_ctx)
            self._register_frame_topics(frame, grounded, turn_context=turn_ctx)
            return LanguageTurnResult(
                raw_input=text,
                language=turn_ctx.language,
                semantic_frame=frame,
                grounded_frame=grounded,
                epistemic_state=epistemic_state,
                is_success=True,
                response_text=response_text,
            )

        return LanguageTurnResult(
            raw_input=text,
            language=turn_ctx.language,
            semantic_frame=frame,
            grounded_frame=grounded,
            is_success=True,
        )

    def _commit_pending_mentions(
        self,
        grounded: GroundedSemanticFrame,
        turn_ctx: TurnContext,
        *,
        reference_resolver: ReferenceResolver | None = None,
    ) -> None:
        """Register resolved entity mentions into scoped discourse memory after commit succeeds."""
        ref_res = reference_resolver or self._ref_resolver
        role_by_eid = {eid: role.value for role, eid in (grounded.grounded_entities or {}).items()}
        for ent_id, c_name, props in grounded.pending_mentions:
            g_role = role_by_eid.get(ent_id, "mention")
            ref_res.register_mention(
                entity_id=ent_id,
                concept_name=c_name,
                properties=props,
                grammatical_role=g_role,
                turn_context=turn_ctx,
            )

    def _sync_social_receipt(
        self, res: LanguageTurnResult, turn_ctx: TurnContext
    ) -> LanguageTurnResult:
        receipt = self._dialogue_state.last_receipt(turn_context=turn_ctx)
        if receipt is not None:
            res.transition_status = receipt.transition_status
            res.memory_commit_status = receipt.memory_commit_status
            res.context_version = receipt.context_version
        return res

    def get_turn_traces(
        self, *, tenant_id: str | None = None, session_id: str | None = None
    ) -> list[TurnTrace]:
        """Return bounded sanitized TurnTrace records scoped by tenant and session."""
        return self._trace_store.list_traces(tenant_id=tenant_id, session_id=session_id)

    def purge_turn_traces(
        self,
        *,
        tenant_id: str | None = None,
        session_id: str | None = None,
        before_timestamp: float | None = None,
    ) -> int:
        """Delete stored turn traces matching retention criteria."""
        return self._trace_store.purge(
            tenant_id=tenant_id,
            session_id=session_id,
            before_timestamp=before_timestamp,
        )

    def _finalize_turn_trace(
        self,
        res: LanguageTurnResult,
        *,
        text: str,
        turn_ctx: TurnContext,
        elapsed_ms: float,
    ) -> LanguageTurnResult:
        if res.trace is not None:
            return res
        pr = res.parse_result
        cand_count = 1 if pr is not None else 0
        if pr is not None and hasattr(pr, "candidates") and pr.candidates:
            cand_count = len(pr.candidates)
        parse_status = (
            str(getattr(pr, "status", "complete").value)
            if (pr is not None and hasattr(getattr(pr, "status", None), "value"))
            else ("error" if not res.is_success else "complete")
        )
        gf = res.grounded_frame
        ambig_list = list(getattr(gf, "unresolved_ambiguities", ()) or ()) if gf else []
        ambig_score = min(1.0, len(ambig_list) * 0.5) if ambig_list else 0.0
        ep = res.epistemic_state
        evidence_ids = tuple(str(x) for x in (getattr(ep, "supporting_evidence_ids", ()) or ()))
        if not evidence_ids and res.hcir_node_id:
            evidence_ids = (str(res.hcir_node_id),)
        conf = float(ep.confidence or 0.0) if ep is not None else 0.0
        corr_events = int(ep.contradiction_count) if ep is not None else 0
        claim_outcomes: tuple[ClaimEvalOutcome, ...] = ()
        if ep is not None and ep.target_subject:
            ts_obj = ep.truth_state
            ts_str = (
                str(ts_obj.value)
                if hasattr(ts_obj, "value")
                else (str(ts_obj) if ts_obj is not None else "unknown")
            )
            claim_outcomes = (
                ClaimEvalOutcome(
                    claim_id=f"turn_claim_{self._trace_store.next_seq()}",
                    subject=str(ep.target_subject),
                    relation=str(ep.target_predicate),
                    obj="",
                    truth_state=ts_str,
                    supported=bool(ep.is_known),
                    verified=bool(res.is_success),
                    evidence_ids=evidence_ids,
                ),
            )
        seq = self._trace_store.next_seq()
        try:
            import hbllm_concept_extract  # noqa: F401

            native_path = "rust+hcir"
        except ImportError:
            native_path = "python+hcir"
        trace = TurnTrace(
            trace_id=TurnTrace.build_id(turn_ctx.tenant_id, turn_ctx.session_id, text, seq),
            tenant_id=turn_ctx.tenant_id,
            session_id=turn_ctx.session_id,
            speaker_id=turn_ctx.speaker_id,
            input_language=res.language,
            redacted_input=redact_sensitive_content(text),
            parse_candidates_count=cand_count,
            parse_status=parse_status,
            ambiguity_count=len(ambig_list),
            grounding_ambiguity=round(ambig_score, 4),
            evidence_ids=evidence_ids,
            claim_outcomes=claim_outcomes,
            committed_node_ids=((str(res.hcir_node_id),) if res.hcir_node_id else ()),
            native_path=native_path,
            external_llm_calls=NativeExecutionAuditor.current_calls(),
            latency_ms=round(max(0.0, elapsed_ms), 4),
            peak_rss_kb=current_peak_rss_kb(),
            calibration_confidence=round(conf, 4),
            correction_events=corr_events,
            operational_success=bool(res.is_success),
            error_detail=redact_sensitive_content(res.error_detail),
        )
        res.trace = self._trace_store.record(trace)
        return res

    def process_utterance(
        self,
        text: str,
        language: str = "en",
        speaker: str = "human",
        *,
        session_id: str = "default",
        advance_turn: bool = True,
        turn_context: TurnContext | None = None,
        persist_long_term: bool = True,
        session_only: bool = False,
        preference_conflict_policy: str = "latest_wins",
    ) -> LanguageTurnResult:
        """Process a natural language utterance through analyze -> authorize -> execute."""
        t0 = time.perf_counter()
        early_result, frame, grounded, turn_ctx = self.analyze_turn(
            text,
            language=language,
            speaker=speaker,
            session_id=session_id,
            advance_turn=advance_turn,
            turn_context=turn_context,
        )
        if early_result is not None or frame is None or grounded is None:
            assert early_result is not None
            if early_result.semantic_frame.frame_type == FrameType.SOCIAL:
                out_social = self._sync_social_receipt(early_result, turn_ctx)
                return self._finalize_turn_trace(
                    out_social,
                    text=text,
                    turn_ctx=turn_ctx,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if advance_turn:
                self._dialogue_state.record_language_turn(
                    early_result,
                    turn_context=turn_ctx,
                    persist_long_term=persist_long_term,
                    session_only=session_only,
                    preference_conflict_policy=preference_conflict_policy,
                )
            return self._finalize_turn_trace(
                early_result,
                text=text,
                turn_ctx=turn_ctx,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        denied = self.authorize_plan(text, frame, grounded, turn_ctx)
        if denied is not None:
            if denied.semantic_frame.frame_type == FrameType.SOCIAL:
                out_denied_social = self._sync_social_receipt(denied, turn_ctx)
                return self._finalize_turn_trace(
                    out_denied_social,
                    text=text,
                    turn_ctx=turn_ctx,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if advance_turn:
                self._dialogue_state.record_language_turn(
                    denied,
                    turn_context=turn_ctx,
                    persist_long_term=persist_long_term,
                    session_only=session_only,
                    preference_conflict_policy=preference_conflict_policy,
                )
            return self._finalize_turn_trace(
                denied,
                text=text,
                turn_ctx=turn_ctx,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        result = self.execute_plan(text, frame, grounded, turn_ctx)
        if advance_turn:
            self._dialogue_state.record_language_turn(
                result,
                turn_context=turn_ctx,
                persist_long_term=persist_long_term,
                session_only=session_only,
                preference_conflict_policy=preference_conflict_policy,
            )
        return self._finalize_turn_trace(
            result,
            text=text,
            turn_ctx=turn_ctx,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _register_frame_topics(
        self,
        frame: SemanticFrame,
        grounded: Any | None = None,
        *,
        turn_context: TurnContext | None = None,
        reference_resolver: ReferenceResolver | None = None,
    ) -> None:
        """Register concrete conceptual topics from a parsed frame into scoped ReferenceResolver."""
        from hbllm.hcir.language.core.semantic_frame import ThematicRole

        ref_res = reference_resolver or self._ref_resolver
        grounded_ents = getattr(grounded, "grounded_entities", {}) if grounded is not None else {}
        for role in (ThematicRole.THEME, ThematicRole.PATIENT, ThematicRole.AGENT):
            if role in grounded_ents:
                return
            ref = frame.get_role(role)
            if ref is not None and ref.concept_name and not is_anaphoric_term(ref.concept_name):
                ref_res.register_topic(ref.concept_name, turn_context=turn_context)
                return

    # ── Interlingual Semantic Transfer ────────────────────────────────

    def detect_language(
        self,
        text: str,
        *,
        explicit_override: str | None = None,
    ) -> Any:
        """Identify script/language distribution and ambiguity across supported profiles."""
        from hbllm.hcir.language.core.profile import detect_language_with_confidence

        return detect_language_with_confidence(
            text,
            explicit_override=explicit_override,
            supported_languages=self.supported_languages or ("en", "si", "ta", "de", "fr"),
        )

    def translate_rich(
        self,
        text: str,
        source_lang: str = "en",
        target_lang: str = "si",
    ) -> Any:
        """Strictly read-only MeaningIR-backed translation returning TranslationResult diagnostics."""
        from hbllm.hcir.language.core.translation import MeaningTranslator

        translator = MeaningTranslator(ontology_store=self._ontology_store)
        return translator.translate(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            parsers=self._parsers,
            profiles=self._profiles,
        )

    def translate(
        self,
        text: str,
        source_lang: str = "en",
        target_lang: str = "si",
    ) -> str:
        """Perform read-only interlingual semantic transfer (Source -> MeaningIR -> Target)."""
        from hbllm.hcir.language.core.translation import TranslationStatus

        res = self.translate_rich(text, source_lang=source_lang, target_lang=target_lang)
        if res.status in (TranslationStatus.UNSUPPORTED, TranslationStatus.PARSE_ERROR):
            return ""
        return res.translated_text
