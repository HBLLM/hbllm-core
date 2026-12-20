"""Canonical composition root for the HBLLM Cognitive OS.

Provides `build_cognitive_system()` as the single factory for instantiating
a fully-governed, verified cognitive architecture. All entry points
(Mind CLI, Serve, MyAgent, CognitiveBlackbox) must boot through this root.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.dialogue_service import DialogueService, _format_capability_result
from hbllm.runtime.store_wiring import (
    close_runtime_stores,
    count_consolidated_skills,
    flush_persistent_stores,
    hydrate_and_recover_runtime,
    learning_storage_kwargs,
    open_runtime_stores,
    summarize_skill_inventory,
)

logger = logging.getLogger("hbllm.runtime.bootstrap")
_DEFAULT_DIR_MARKER = object()

__all__ = [
    "CognitiveSystem",
    "CognitiveSystemConfig",
    "DialogueService",
    "_format_capability_result",
    "build_cognitive_system",
    "count_consolidated_skills",
    "summarize_skill_inventory",
]


@dataclass
class CognitiveSystemConfig:
    """Configuration parameters for the unified cognitive system."""

    world_id: str = "default"
    seed: int | None = None
    exploration_budget: int = 150
    enable_logging: bool = True
    instructions: Sequence[str] | str | None = None
    memory_dir: Path | str | None = _DEFAULT_DIR_MARKER  # type: ignore[assignment]
    seed_ontology_path: Path | str | None = None
    plugin_seed_paths: Sequence[Path | str] = ()
    tenant_id: str | None = None
    enable_grounding: bool = True
    enable_fuzzy_grounding: bool = False
    enable_fuzzy_reasoning: bool = False
    enable_concept_predictions: bool = False
    perception_mode: str = "handcrafted"  # handcrafted | snn | learned
    enable_brain_llm: bool = False
    enable_autonomous_curiosity: bool = False
    load_core_priors: bool = True
    custom_verification_stages: list[Any] | None = None
    max_events_per_store: int | None = 2000
    sqlite_synchronous_full: bool = True
    postgres_dsn: str | None = None
    postgres_connection: Any | None = None
    require_commit_envelope: bool = False


@dataclass
class CognitiveSystem:
    """Container holding all components of a booted cognitive runtime."""

    services: KernelServices
    engine: Any  # AutonomousEpistemicEngine
    bridge: Any | None  # CorticalGroundingBridge
    workspace: HCIRWorkspaceState
    tiered_workspace: TieredWorkspace
    config: CognitiveSystemConfig
    runtime: Any | None = None  # ExecutiveRuntime
    reasoning_runtime: Any | None = None  # UnifiedReasoningRuntime
    brain: Any | None = None
    hydrated_count: int = 0
    innate_priors_count: int = 0
    dialogue_service: DialogueService = field(init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.dialogue_service = DialogueService(
            services=self.services,
            workspace=self.workspace,
            tiered_workspace=self.tiered_workspace,
            config=self.config,
            bridge=self.bridge,
            brain=self.brain,
        )

    def attach_ontology_store(self, store: Any) -> None:
        """Attach or update a LexicalOntologyStore across language runtime, parsers, and capability executors."""
        self.dialogue_service.attach_ontology_store(store)

    def _execute_language_turn(
        self,
        turn: Any,
        lang_rt: Any,
        speaker: str,
        *,
        principal: Any | None = None,
    ) -> Any:
        """Delegate post-parse cognitive actions to DialogueService."""
        return self.dialogue_service.execute_language_turn(
            turn, lang_rt, speaker, principal=principal
        )

    def process_dialogue(
        self,
        dialogue: Any,
        speaker_id: str = "user",
        language: str | None = None,
        *,
        session_id: str = "default",
        principal: Any | None = None,
        read_only: bool = False,
        deadline_mono: float | None = None,
        max_steps: int | None = None,
        cancel_event: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate dialogue processing to DialogueService."""
        return self.dialogue_service.process_dialogue(
            dialogue,
            speaker_id=speaker_id,
            language=language,
            session_id=session_id,
            principal=principal,
            read_only=read_only,
            deadline_mono=deadline_mono,
            max_steps=max_steps,
            cancel_event=cancel_event,
            **kwargs,
        )

    def consolidated_skills_count(self) -> int:
        """Return total distinct dependency-valid ACTIVE skills stored across TieredWorkspace."""
        return count_consolidated_skills(self)

    def skill_inventory(self) -> dict[str, int]:
        """Return separate candidate, active, durable, archived, and broken skill counts."""
        return summarize_skill_inventory(self)

    def flush_persistent(self) -> int:
        """Promote durable brain-tier knowledge to persistent storage when disk/DB-backed."""
        return flush_persistent_stores(self.tiered_workspace, self.engine)

    def __enter__(self) -> CognitiveSystem:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Flush persistent memory and release backing store connections (idempotent)."""
        if self._closed:
            return
        self._closed = True
        close_runtime_stores(self.tiered_workspace, self.engine, self.services, log=logger)


def build_cognitive_system(config: CognitiveSystemConfig | None = None) -> CognitiveSystem:
    """Build and wire the single, canonical cognitive runtime.

    Guarantees:
    1. A single verified TransactionManager owning HCIR state mutations.
    2. ConstitutionalVerifier attached to all state modification pipelines.
    3. AutonomousEpistemicEngine and CorticalGroundingBridge sharing the same KernelServices.
    4. TieredWorkspace owning 4-tier memory state.
    5. services.workspace is identical to tiered_workspace.working_state.
    """
    from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine

    cfg = config or CognitiveSystemConfig()

    # Validate configured file paths before opening backing stores
    for raw_seed in cfg.plugin_seed_paths:
        p_seed = Path(raw_seed)
        if not p_seed.exists():
            raise FileNotFoundError(f"plugin_seed_path not found: {p_seed}")
    if cfg.seed_ontology_path is not None and not Path(cfg.seed_ontology_path).exists():
        raise FileNotFoundError(f"seed_ontology_path not found: {cfg.seed_ontology_path}")

    # 1. State hierarchy & storage (Persistent Tier binding defaults to ~/.hbllm/worlds/<world_id>)
    persistent_store, pg_span_store, span_store_db_path = open_runtime_stores(
        cfg.memory_dir,
        default_dir_marker=_DEFAULT_DIR_MARKER,
        world_id=cfg.world_id,
        tenant_id=cfg.tenant_id,
        max_events_per_store=cfg.max_events_per_store,
        postgres_dsn=cfg.postgres_dsn,
        postgres_connection=cfg.postgres_connection,
        synchronous_full=cfg.sqlite_synchronous_full,
    )

    services: KernelServices | None = None
    tiered_workspace: TieredWorkspace | None = None
    engine: Any | None = None
    try:
        tiered_workspace = TieredWorkspace(
            persistent_store=persistent_store,
            tenant_id=cfg.tenant_id,
        )
        # Unify workspace: services.workspace IS tiered_workspace.working_state
        workspace = tiered_workspace.working_state

        # 2. Constitutional verification pipeline
        from hbllm.hcir.types import Scope

        authority_registry = CommitAuthorityRegistry()
        verifier = ConstitutionalVerifier(authority_registry=authority_registry)
        default_scope = Scope(tenant_id=cfg.tenant_id) if cfg.tenant_id else None
        pipeline = create_default_pipeline(
            default_scope=default_scope,
            constitutional_verifier=verifier,
        )
        pipeline.extend(cfg.custom_verification_stages or ())
        # 3. Provision kernel services & out-of-core span stores (Single composition root)
        services = KernelServices.create_default(
            workspace=workspace,
            verification_pipeline=pipeline,
            tiered_workspace=tiered_workspace,
            commit_authority_registry=authority_registry,
            span_store=pg_span_store,
            span_store_db_path=span_store_db_path,
            require_context=cfg.require_commit_envelope,
            require_envelope=cfg.require_commit_envelope,
            **learning_storage_kwargs(cfg, _DEFAULT_DIR_MARKER),
        )
        services.commit_authority_registry = authority_registry
        innate_priors_count = 0
        if cfg.load_core_priors:
            from hbllm.hcir.seed.loader import hydrate_core_priors

            innate_priors_count = hydrate_core_priors(
                tiered_workspace,
                grant=tiered_workspace.system_grant,
                tenant_id=cfg.tenant_id,
            )
        if cfg.plugin_seed_paths:
            from hbllm.hcir.seed.loader import hydrate_hcir_seed

            for raw_seed in cfg.plugin_seed_paths:
                innate_priors_count += hydrate_hcir_seed(
                    tiered_workspace,
                    Path(raw_seed),
                    grant=tiered_workspace.system_grant,
                    tenant_id=cfg.tenant_id,
                )
        # 4. Instantiate Autonomous Epistemic Engine with shared KernelServices
        engine = AutonomousEpistemicEngine(
            exploration_budget=cfg.exploration_budget,
            enable_logging=cfg.enable_logging,
            instructions=cfg.instructions,
            services=services,
            world_id=cfg.world_id,
            seed=cfg.seed,
            tiered_workspace=tiered_workspace,
        )

        # Auto-hydrate world model & lifelong memory if persistent/brain state exists
        hydrated_count = 0
        if (
            persistent_store is not None
            or tiered_workspace.persistent.graph.node_count > 0
            or tiered_workspace.brain.graph.node_count > 0
        ):
            hydrated_count = engine.hydrate_from_workspace(tiered_workspace)
            engine.working_memory.symbolic_rule_planner.hydrate_from_workspace(tiered_workspace)
            if hydrated_count > 0:
                logger.info(
                    "Hydrated %d nodes into epistemic engine from persistent tier",
                    hydrated_count,
                )
        hydrate_and_recover_runtime(
            tiered_workspace, engine, services, tenant_id=cfg.tenant_id, log=logger
        )
        # 5. Wire Grounding Bridge with the exact same KernelServices only when enabled
        bridge: Any | None = None
        if cfg.enable_grounding:
            from hbllm.hcir.world.grounding import CorticalGroundingBridge

            bridge = CorticalGroundingBridge(
                workspace=workspace,
                services=services,
                transaction_manager=services.transaction_manager,
                perception_mode=cfg.perception_mode,
                enable_fuzzy_grounding=cfg.enable_fuzzy_grounding,
            )
            engine.attach_grounding_bridge(bridge)
        # 6. Instantiate Executive Runtime and wire dual rhythms + classical reasoning CPU + SNN/Language subsystems
        from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
        from hbllm.hcir.language.acquisition import LexiconAcquisitionLoop
        from hbllm.hcir.reasoning.operators.registry import create_default_operator_registry
        from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime
        from hbllm.hcir.snn.neuromodulation import NeuromodulationEngine

        neuromod = NeuromodulationEngine()
        services.neuromodulation = neuromod
        reasoning_rt = UnifiedReasoningRuntime(
            create_default_operator_registry(
                enable_fuzzy_reasoning=cfg.enable_fuzzy_reasoning,
                enable_concept_predictions=cfg.enable_concept_predictions,
                span_store=getattr(services, "span_store", None),
                neuromodulation=neuromod,
            )
        )
        services.reasoning_runtime = reasoning_rt
        services.lexicon_acquisition = LexiconAcquisitionLoop(
            workspace.graph,
            workspace=workspace,
            tiered_workspace=tiered_workspace,
            tenant_id=cfg.tenant_id or "default",
        )
        services.extensions["enable_fuzzy_reasoning"] = bool(cfg.enable_fuzzy_reasoning)
        if cfg.enable_autonomous_curiosity:
            from hbllm.hcir.capabilities.epistemic_curiosity import EpistemicCuriosityController

            curiosity_ctrl = EpistemicCuriosityController(
                capability_resolver=services.capability_resolver,
                tiered_workspace=tiered_workspace,
                neuromodulation=neuromod,
            )
            services.curiosity_controller = services.epistemic_curiosity = curiosity_ctrl
            for cap_name in ("knowledge.explain", "knowledge.explain_why", "knowledge.explain_how"):
                for impl in services.capability_resolver.list_implementations(cap_name):
                    if hasattr(impl.executor, "_curiosity_controller"):
                        impl.executor._curiosity_controller = curiosity_ctrl

        runtime = ExecutiveRuntime(services=services)
        runtime._state.tenant_id = cfg.tenant_id or "default"
        runtime.controller.attach_reasoning_runtime(reasoning_rt)
        runtime.attach_engine(engine)
        if bridge is not None:
            runtime.attach_observation_bus(bridge.bus)
            if getattr(bridge, "concept_learner", None) is not None:
                runtime.attach_concept_learner(bridge.concept_learner)
        if getattr(engine, "episodic_cortex", None):
            runtime.attach_episodic_cortex(engine.episodic_cortex)
        if getattr(engine, "library_learner", None):
            runtime.attach_library_learner(engine.library_learner)
            services.extensions["library_learner"] = engine.library_learner

        logger.info("Cognitive system booted (world=%s, seed=%s)", cfg.world_id, cfg.seed)
        system = CognitiveSystem(
            services=services,
            engine=engine,
            bridge=bridge,
            workspace=services.workspace,
            tiered_workspace=tiered_workspace,
            config=cfg,
            runtime=runtime,
            reasoning_runtime=runtime.controller.reasoning_runtime,
            hydrated_count=hydrated_count,
            innate_priors_count=innate_priors_count,
        )
        if cfg.seed_ontology_path is not None:
            from hbllm.hcir.stores.ontology_store import LexicalOntologyStore

            system.attach_ontology_store(LexicalOntologyStore(Path(cfg.seed_ontology_path)))
        return system
    except BaseException:
        if services is not None and tiered_workspace is not None:
            close_runtime_stores(tiered_workspace, engine, services, log=logger)
        else:
            for store in (persistent_store, pg_span_store):
                close_fn = getattr(store, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
        raise
