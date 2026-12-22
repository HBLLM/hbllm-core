"""
Kernel Services Container — dependency injection for the Cognitive OS.

Provides the ``KernelServices`` container that holds references
to all kernel service implementations.  Cognitive nodes receive
this container through the ABI ``execute()`` contract.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hbllm.hcir.kernel.capability_resolver import (
    CapabilityImplementation,
    CapabilityResolver,
)
from hbllm.hcir.kernel.capability_sandboxing import CapabilitySandboxManager
from hbllm.hcir.kernel.event_bus import KernelEventBus
from hbllm.hcir.kernel.executor import KernelExecutor
from hbllm.hcir.kernel.governance.governance_engine import GovernanceEngine
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.telemetry import KernelTelemetry
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.receipt import ExecutionReceiptLedger, ExecutionReceiptLookup
from hbllm.hcir.stores import IEventStore
from hbllm.hcir.workspace import HCIRWorkspaceState

if TYPE_CHECKING:
    from hbllm.hcir.adapters.hcir_bus_bridge import HCIRBusBridge
    from hbllm.hcir.cognitive_event_log import CognitiveEventLog
    from hbllm.hcir.cognitive_journal import CognitiveJournal
    from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
    from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
    from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationPolicy
    from hbllm.hcir.kernel.migration_metrics import MigrationMetrics
    from hbllm.hcir.semantic_normalizer import SemanticNormalizer
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world_kernel import WorldKernel
    from hbllm.persistence.service import PersistenceService


# Canonical world-kernel capabilities exposed through the resolver.
WORLD_CAPABILITIES: tuple[str, ...] = (
    "world.predict_outcome",
    "world.query_state",
    "world.evaluate_prediction_error",
    "world.sync_digital_twin",
    "world.select_action",
    "world.predictive_coding_cycle",
    "world.path_integrate_odometry",
    "world.assess_metacognitive_agency",
    "world.synthesize_skills",
    "world.superposition_rollout",
)

# Short-form aliases retained for the public manifest; they resolve to the canonical name.
WORLD_CAPABILITY_ALIASES: dict[str, str] = {
    "world.predict": "world.predict_outcome",
    "world.evaluate_error": "world.evaluate_prediction_error",
    "world.sync_twin": "world.sync_digital_twin",
}


MOTOR_CAPABILITIES: tuple[str, ...] = (
    "motor.navigate",
    "motor.interact",
    "motor.activate",
    "motor.pickup",
    "motor.drop",
    "motor.manipulate",
    "motor.align",
)


class DefaultWorldPredictionExecutor:
    """Default in-memory executor for world_prediction capability in simulation branches."""

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"status": "simulated", "predicted": True, **params}


class DefaultMotorExecutor:
    """Governed Layer-0 motor intent dispatcher for symbolic `motor.*` syscalls."""

    def __init__(self, default_capability: str = "motor.interact") -> None:
        self._default_capability = default_capability

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability", self._default_capability))
        return {
            "ok": True,
            "status": "dispatched",
            "capability": cap,
            "target": params.get("target"),
            **params,
        }


class _ServiceExtensions(MutableMapping[str, Any]):
    """Expose typed services under their historical extension names."""

    aliases = (
        "reasoning_runtime",
        "neuromodulation",
        "lexicon_acquisition",
        "epistemic_curiosity",
        "ontology_store",
        "command_dispatcher",
        "language_runtime",
        "autonomy_metrics",
        "intervention_service",
        "feedback_assimilator",
        "personalization_service",
    )

    def __init__(self, services: KernelServices, entries: MutableMapping[str, Any]) -> None:
        self.services = services
        self.extra: dict[str, Any] = {}
        for key, value in entries.items():
            if key not in self.aliases or getattr(services, key) is None:
                self[key] = value

    def __getitem__(self, key: str) -> Any:
        if key in self.aliases:
            value = getattr(self.services, key)
            if value is None:
                raise KeyError(key)
            return value
        return self.extra[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self.aliases:
            setattr(self.services, key, value)
        else:
            self.extra[key] = value

    def __delitem__(self, key: str) -> None:
        if key in self.aliases:
            self[key]
            setattr(self.services, key, None)
        else:
            del self.extra[key]

    def __iter__(self) -> Iterator[str]:
        yield from self.extra
        yield from (key for key in self.aliases if getattr(self.services, key) is not None)

    def __len__(self) -> int:
        return len(self.extra) + sum(
            getattr(self.services, key) is not None for key in self.aliases
        )

    def copy(self) -> dict[str, Any]:
        return dict(self)


@dataclass
class KernelServices:
    """Dependency container for all kernel services.

    Passed to cognitive nodes via the ABI ``execute()`` contract.
    Nodes interact with the kernel exclusively through this container.

    Usage::

        services = KernelServices(
            workspace=workspace,
            transaction_manager=tx_mgr,
            capability_resolver=resolver,
            scheduler=scheduler,
        )
        # Nodes receive this in execute()
    """

    workspace: HCIRWorkspaceState
    transaction_manager: TransactionManager
    capability_resolver: CapabilityResolver
    scheduler: KernelInstructionScheduler
    event_bus: KernelEventBus = field(default_factory=KernelEventBus)
    event_store: IEventStore | None = None
    governance: GovernanceEngine | None = None
    runtime_state: RuntimeState | None = None
    executor: KernelExecutor | None = None
    persistence: PersistenceService | None = None
    telemetry: KernelTelemetry | None = None
    sandbox_manager: CapabilitySandboxManager | None = None

    # ── HCIR Cognitive OS extensions ──
    tiered_workspace: TieredWorkspace | None = None
    world_kernel: WorldKernel | None = None
    cognitive_journal: CognitiveJournal | None = None
    cognitive_event_log: CognitiveEventLog | None = None
    semantic_normalizer: SemanticNormalizer | None = None
    constitutional_verifier: ConstitutionalVerifier | None = None
    bus_bridge: HCIRBusBridge | None = None
    migration_policy: MigrationPolicy | None = None
    migration_metrics: MigrationMetrics | None = None
    commit_authority_registry: CommitAuthorityRegistry | None = None

    # ── Typed Cognitive / Language Runtime Subsystems (M-4) ──
    language_runtime: Any | None = None
    ontology_store: Any | None = None
    command_dispatcher: Any | None = None
    concept_explainer: Any | None = None
    curiosity_controller: Any | None = None
    epistemic_curiosity: Any | None = None
    autonomy_metrics: Any | None = None
    reasoning_runtime: Any | None = None
    neuromodulation: Any | None = None
    lexicon_acquisition: Any | None = None
    multi_agent_coordinator: Any | None = None
    span_store: Any | None = None
    hybrid_span_index: Any | None = None
    hierarchical_corpus_index: Any | None = None
    intervention_service: Any | None = None
    feedback_assimilator: Any | None = None
    personalization_service: Any | None = None
    learner_ledger_db_path: Path | None = None
    dedup_db_path: Path | None = None
    durable_learning_required: bool = False
    durable_learning_available: bool = False
    receipt_ledger: ExecutionReceiptLedger = field(default_factory=ExecutionReceiptLedger)

    def issue_event_bus_admin_grant(
        self,
        *,
        principal_id: str = "system_kernel",
        reason: str = "internal",
        ttl_s: float | None = None,
        authority_token: str | None = None,
    ) -> Any:
        """Issue an admin EventBus grant; caller MUST supply the valid authority token (CU-R11)."""
        if not authority_token:
            raise PermissionError("Caller authority_token required to issue EventBus admin grant")
        return self.event_bus.issue_admin_grant(
            principal_id=principal_id,
            reason=reason,
            ttl_s=ttl_s,
            authority_token=authority_token,
        )

    @property
    def receipt_lookup(self) -> ExecutionReceiptLookup:
        """Read-only capability view over interpreter-issued execution receipts."""
        return self.receipt_ledger.as_read_only()

    # Extension point for future services
    extensions: MutableMapping[str, Any] = field(default_factory=dict)
    require_verified: bool = False
    allow_unverified: bool = False

    def __post_init__(self) -> None:
        self.extensions = _ServiceExtensions(self, self.extensions)
        if getattr(self.transaction_manager, "unverified", False):
            if self.require_verified or not self.allow_unverified:
                raise AssertionError(
                    "KernelServices cannot be initialized with an unverified TransactionManager"
                )

        # Ensure event_bus always has an authority token bound (fail-closed, CU-R11).
        if getattr(self.event_bus, "_authority_token", None) is None:
            self.event_bus._authority_token = secrets.token_urlsafe(24)

        # Guarantee the TM publishes lifecycle events on the shared bus so that
        # ``WAIT event_type="transaction.*"`` can resolve.
        if self.transaction_manager.event_bus is None:
            self.transaction_manager.event_bus = self.event_bus
        # Per-tier commit authorities (WP6.4): when a TieredWorkspace is
        # provisioned, ensure a registry exists (injecting it into the
        # constitutional verifier if needed) and attach per-tier TMs.
        if self.tiered_workspace is not None:
            from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
            from hbllm.hcir.kernel.governance.constitutional_verifier import (
                ConstitutionalVerifier,
            )

            if self.commit_authority_registry is None:
                self.commit_authority_registry = CommitAuthorityRegistry()
            from hbllm.hcir.kernel.verification import ScopeVerifier

            stages = list(self.transaction_manager.verification_stages)
            for stage in stages:
                if isinstance(stage, (ConstitutionalVerifier, ScopeVerifier)):
                    stage.authority_registry = self.commit_authority_registry
            self.tiered_workspace.attach_authorities(
                stages,
                self.event_bus,
                self.commit_authority_registry,
                base_manager=self.transaction_manager,
            )
        # Surface graph substrate health via telemetry (WP4).
        ws = getattr(self, "workspace", None)
        if ws is None and self.tiered_workspace is not None:
            ws = getattr(self.tiered_workspace, "working", None)
        graph = getattr(ws, "graph", None)
        if self.telemetry is not None and hasattr(graph, "native_health"):
            self.telemetry.health_probe = graph.native_health

    @classmethod
    def create_default(
        cls,
        workspace: HCIRWorkspaceState,
        verification_pipeline: list[Any] | None = None,
        tiered_workspace: TieredWorkspace | None = None,
        commit_authority_registry: CommitAuthorityRegistry | None = None,
        span_store: Any | None = None,
        span_store_db_path: Any | None = None,
        hybrid_span_index: Any | None = None,
        hierarchical_corpus_index: Any | None = None,
        enable_sandboxed_workspace_tools: bool = False,
        workspace_sandbox_root: Path | str | None = None,
        allowed_executables: Sequence[str] | None = None,
        learning_db_dir: Path | str | None = None,
        durable_learning_required: bool = False,
        durable_learning_available: bool | None = None,
        require_context: bool = False,
        require_envelope: bool = False,
        event_bus_authority_token: str | None = None,
    ) -> KernelServices:
        """Create a fully provisioned KernelServices instance with verified pipeline, executor, and telemetry.

        External HTTP/MCP/Studio ingress routes wrap commits in strict
        single-use signed transaction envelopes (``require_context=True,
        require_envelope=True``); standalone and internal in-process workspaces
        retain ``False`` defaults unless strict factory mode or
        :meth:`create_strict` is requested.
        """
        from hbllm.hcir.capabilities.memory_capabilities import (
            MEMORY_CAPABILITIES,
            MemoryCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.planning_capabilities import PlanningCapabilityExecutor
        from hbllm.hcir.capabilities.routing_capabilities import RoutingCapabilityExecutor
        from hbllm.hcir.capabilities.tool_capabilities import (
            TOOL_CAPABILITIES,
            ToolCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.world_capabilities import WorldKernelCapabilityExecutor
        from hbllm.hcir.kernel.capability_sandboxing import (
            CapabilityPermissions,
            CapabilitySandboxManager,
            IsolationMode,
            SandboxedCapabilityPolicy,
            TrustLevel,
        )
        from hbllm.hcir.kernel.commit_authority import CommitAuthorityRegistry
        from hbllm.hcir.kernel.governance.constitutional_verifier import (
            ConstitutionalVerifier,
        )
        from hbllm.hcir.kernel.verification import create_default_pipeline
        from hbllm.hcir.world_kernel import WorldKernel

        registry = commit_authority_registry
        verifier: ConstitutionalVerifier | None = None
        if verification_pipeline:
            for s in verification_pipeline:
                if isinstance(s, ConstitutionalVerifier):
                    verifier = s
                    if registry is None and s.authority_registry:
                        registry = s.authority_registry
                    break
        if registry is None:
            registry = CommitAuthorityRegistry()
        if verifier is None:
            verifier = ConstitutionalVerifier(authority_registry=registry)

        pipeline = verification_pipeline or create_default_pipeline(
            constitutional_verifier=verifier
        )
        from hbllm.hcir.kernel.verification import ScopeVerifier

        for required_stage in (ScopeVerifier, ConstitutionalVerifier):
            if not any(isinstance(stage, required_stage) for stage in pipeline):
                raise ValueError(f"Kernel pipeline requires {required_stage.__name__}")
        for stage in pipeline:
            if isinstance(stage, (ScopeVerifier, ConstitutionalVerifier)):
                stage.authority_registry = registry
        eb_authority_token = event_bus_authority_token or secrets.token_urlsafe(24)
        event_bus = KernelEventBus(authority_token=eb_authority_token)
        receipt_ledger = ExecutionReceiptLedger()
        tx_mgr = TransactionManager(
            workspace,
            verification_stages=pipeline,
            event_bus=event_bus,
            authority_registry=registry,
            require_context=require_context,
            require_envelope=require_envelope,
        )
        sandbox_mgr = CapabilitySandboxManager()
        resolver = CapabilityResolver(sandbox_manager=sandbox_mgr, strict_sandbox=True)
        effective_tenant = getattr(tiered_workspace, "tenant_id", None) or getattr(
            workspace, "tenant_id", None
        )
        dedup_db_path: Path | None = None
        learner_ledger_db_path: Path | None = None
        base_learning_dir: Path | None = None
        if learning_db_dir is not None:
            base_learning_dir = Path(learning_db_dir)
        elif span_store_db_path is not None:
            base_learning_dir = Path(span_store_db_path).parent

        if base_learning_dir is not None:
            from hbllm.hcir.kernel.tenant_paths import (
                assert_no_unmigrated_legacy_learning_dir,
                tenant_learning_scope_dir,
            )

            if effective_tenant:
                tid_str = str(effective_tenant)
                assert_no_unmigrated_legacy_learning_dir(base_learning_dir, tid_str)
                scope_dir = tenant_learning_scope_dir(base_learning_dir, tid_str)
            else:
                scope_dir = base_learning_dir
            dedup_db_path = scope_dir / "option_dedup.db"
            learner_ledger_db_path = scope_dir / "library_learner_inbox.db"
            eff_durable_required = True
            eff_durable_avail = (
                True if durable_learning_available is None else bool(durable_learning_available)
            )
        else:
            eff_durable_required = bool(durable_learning_required)
            eff_durable_avail = (
                False if durable_learning_available is None else bool(durable_learning_available)
            )

        world_k = WorldKernel(
            workspace,
            receipt_lookup=receipt_ledger.as_read_only(),
            dedup_db_path=dedup_db_path,
            tenant_id=effective_tenant,
            durable_learning_required=eff_durable_required,
            durable_learning_available=eff_durable_avail,
        )

        least_privilege_in_memory = CapabilityPermissions(
            allow_filesystem=False,
            allow_network=False,
            allow_subprocess=False,
            allow_db_write=False,
        )

        def _reg(
            cap: str,
            executor: Any,
            *,
            desc: str | None = None,
            tags: list[str] | None = None,
            req: set[str] | None = None,
            perms: CapabilityPermissions = least_privilege_in_memory,
            iso: IsolationMode = IsolationMode.IN_PROCESS,
            prio: int = 5,
            impl_id: str | None = None,
            trust: TrustLevel = TrustLevel.SYSTEM,
        ) -> None:
            pid = impl_id or f"kernel_{cap}"
            r_perms = set(req or ())
            resolver.register(
                CapabilityImplementation(
                    capability_name=cap,
                    implementation_id=pid,
                    executor=executor,
                    priority=prio,
                    description=desc or f"Kernel-governed live {cap} capability",
                    tags=tags or ["safe", "internal"],
                    required_permissions=r_perms,
                )
            )
            sandbox_mgr.register_policy(
                SandboxedCapabilityPolicy(
                    capability_name=cap,
                    provider_id=pid,
                    trust_level=trust,
                    isolation_mode=iso,
                    permissions=perms,
                    required_permissions=r_perms,
                )
            )

        _reg(
            "world_prediction",
            DefaultWorldPredictionExecutor(),
            desc="Default in-memory forward simulation executor",
            prio=1,
            impl_id="default_world_prediction",
        )
        for w_cap in [*WORLD_CAPABILITIES, *WORLD_CAPABILITY_ALIASES]:
            canonical = WORLD_CAPABILITY_ALIASES.get(w_cap, w_cap)
            _reg(
                w_cap,
                WorldKernelCapabilityExecutor(world_k, default_capability=canonical),
                desc=f"Kernel-governed live {canonical} capability"
                if canonical == w_cap
                else f"Alias of {canonical}",
                tags=["safe", "internal"] + (["alias"] if canonical != w_cap else []),
            )
        planning_executors: list[PlanningCapabilityExecutor] = []
        for p_cap in ("planning.generate_candidates", "planning.validate", "planning.expand"):
            p_exec = PlanningCapabilityExecutor(workspace=workspace, default_capability=p_cap)
            planning_executors.append(p_exec)
            _reg(p_cap, p_exec)
        for r_cap in ("routing.resolve_route", "execution.sandbox_run"):
            is_sbx = r_cap == "execution.sandbox_run"
            _reg(
                r_cap,
                RoutingCapabilityExecutor(
                    resolver=resolver, sandbox_manager=sandbox_mgr, default_capability=r_cap
                ),
                req={"subprocess"} if is_sbx else set(),
                iso=IsolationMode.SUBPROCESS if is_sbx else IsolationMode.IN_PROCESS,
                perms=(
                    CapabilityPermissions(
                        allow_filesystem=False,
                        allow_network=False,
                        allow_subprocess=True,
                        allow_db_write=False,
                    )
                    if is_sbx
                    else least_privilege_in_memory
                ),
            )
        for t_cap in TOOL_CAPABILITIES:
            # fs.* / code.python_ast stay in-process read-only against the fixed
            # sandbox root. git.status runs a real subprocess, so it is VERIFIED
            # trust + SUBPROCESS isolation (dispatched via SandboxedExecutor).
            needs_sub = t_cap == "git.status"
            _reg(
                t_cap,
                ToolCapabilityExecutor(default_capability=t_cap),
                desc=f"Kernel-governed sandboxed {t_cap} capability",
                tags=["safe", "internal", "tool"],
                req={"filesystem", "subprocess"} if needs_sub else {"filesystem"},
                perms=CapabilityPermissions(
                    allow_filesystem=True,
                    allow_network=False,
                    allow_subprocess=needs_sub,
                    allow_db_write=False,
                ),
                iso=IsolationMode.SUBPROCESS if needs_sub else IsolationMode.IN_PROCESS,
                trust=TrustLevel.VERIFIED if needs_sub else TrustLevel.SYSTEM,
            )
        if enable_sandboxed_workspace_tools:
            from hbllm.hcir.capabilities.process_execution import (
                register_sandboxed_process_tools,
            )

            register_sandboxed_process_tools(
                resolver,
                sandbox_mgr,
                root_dir=workspace_sandbox_root or Path.cwd(),
                workspace=workspace,
                allow_write=True,
                allow_exec=True,
                allowed_executables=allowed_executables,
            )

        from hbllm.hcir.language.ontology_store import DEFAULT_ONTOLOGY_DB, LexicalOntologyStore
        from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
        from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
        from hbllm.hcir.stores.span_store import InMemorySpanStore, SQLiteSpanStore

        if span_store is None:
            span_store = (
                SQLiteSpanStore(span_store_db_path)
                if span_store_db_path is not None
                else InMemorySpanStore()
            )
        if hybrid_span_index is None:
            disk_idx_path = (
                Path(span_store_db_path).with_name("span_index.db")
                if span_store_db_path is not None
                else None
            )
            hybrid_span_index = HybridSpanIndex(use_native=True, disk_index_path=disk_idx_path)
        if hierarchical_corpus_index is None:
            hierarchical_corpus_index = HierarchicalCorpusIndex(use_native_graph=True)

        ont_store = (
            LexicalOntologyStore(DEFAULT_ONTOLOGY_DB) if DEFAULT_ONTOLOGY_DB.exists() else None
        )
        for m_cap in MEMORY_CAPABILITIES:
            _reg(
                m_cap,
                MemoryCapabilityExecutor(
                    default_capability=m_cap,
                    tiered_workspace=tiered_workspace,
                    ontology_store=ont_store,
                    span_store=span_store,
                    hybrid_span_index=hybrid_span_index,
                ),
                desc=f"Kernel-governed HCIR-native {m_cap} capability",
                tags=["safe", "internal", "memory"],
            )

        from hbllm.hcir.capabilities.agent_capabilities import (
            AGENT_CAPABILITIES,
            AgentCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.audio_capabilities import (
            AUDIO_CAPABILITIES,
            AudioCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.canvas_capabilities import (
            CANVAS_CAPABILITIES,
            CanvasCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.math_capabilities import (
            MATH_CAPABILITIES,
            MathCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.motion_capabilities import (
            MOTION_CAPABILITIES,
            MotionCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.multimodal_capabilities import (
            MULTIMODAL_CAPABILITIES,
            MultimodalCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.sensory_capabilities import (
            SENSORY_CAPABILITIES,
            SensoryCapabilityExecutor,
        )
        from hbllm.hcir.capabilities.web_capabilities import WEB_CAPABILITIES, WebCapabilityExecutor
        from hbllm.network.multi_agent.coordinator import MultiAgentCoordinator

        web_perms = CapabilityPermissions(
            allow_filesystem=False, allow_network=True, allow_subprocess=False, allow_db_write=False
        )
        for w_cap in WEB_CAPABILITIES:
            _reg(
                w_cap,
                WebCapabilityExecutor(
                    default_capability=w_cap,
                    tiered_workspace=tiered_workspace,
                    ontology_store=ont_store,
                ),
                desc=f"Kernel-governed sandboxed {w_cap} capability",
                tags=["safe", "internal", "web"],
                req={"network"},
                perms=web_perms,
            )
        coordinator = MultiAgentCoordinator()
        shared_agent_handlers: dict[str, Any] = {}
        for a_cap in AGENT_CAPABILITIES:
            _reg(
                a_cap,
                AgentCapabilityExecutor(
                    coordinator,
                    workspace=workspace,
                    capability_resolver=resolver,
                    default_capability=a_cap,
                    local_handlers=shared_agent_handlers,
                ),
                desc=f"Kernel-governed multi-agent orchestration {a_cap} capability",
                tags=["safe", "internal", "multi_agent"],
            )

        shared_canvas_projector: Any | None = None
        from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
        from hbllm.hcir.grounding.motion.projector import SymbolicMotionProjector
        from hbllm.hcir.grounding.scene.projector import SymbolicSceneProjector
        from hbllm.hcir.grounding.sensory.projector import SymbolicSensoryProjector

        shared_canvas_projector = SymbolicSceneProjector()
        shared_audio_projector = SymbolicAudioProjector()
        shared_sensory_projector = SymbolicSensoryProjector()
        shared_motion_projector = SymbolicMotionProjector()
        for sys_cap, sys_exec in [
            *[
                (
                    c,
                    MathCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                        span_store=span_store,
                    ),
                )
                for c in MATH_CAPABILITIES
            ],
            *[(c, DefaultMotorExecutor(default_capability=c)) for c in MOTOR_CAPABILITIES],
            *[
                (
                    c,
                    CanvasCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                        event_bus=event_bus,
                        projector=shared_canvas_projector,
                    ),
                )
                for c in CANVAS_CAPABILITIES
            ],
            *[
                (
                    c,
                    AudioCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                        event_bus=event_bus,
                        projector=shared_audio_projector,
                    ),
                )
                for c in AUDIO_CAPABILITIES
            ],
            *[
                (
                    c,
                    SensoryCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                        event_bus=event_bus,
                        projector=shared_sensory_projector,
                    ),
                )
                for c in SENSORY_CAPABILITIES
            ],
            *[
                (
                    c,
                    MotionCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                        event_bus=event_bus,
                        projector=shared_motion_projector,
                    ),
                )
                for c in MOTION_CAPABILITIES
            ],
            *[
                (
                    c,
                    MultimodalCapabilityExecutor(
                        default_capability=c,
                        workspace=workspace,
                    ),
                )
                for c in MULTIMODAL_CAPABILITIES
            ],
        ]:
            _reg(
                sys_cap,
                sys_exec,
                desc=f"Kernel-governed Layer-0 {sys_cap} syscall",
                tags=["safe", "internal", "layer0"],
            )

        from hbllm.hcir.feedback import FeedbackAssimilator
        from hbllm.hcir.kernel.interventions import InterventionService
        from hbllm.hcir.personalization import PersonalizationService

        intervention_svc = InterventionService(
            workspace=workspace,
            event_bus=event_bus,
            tiered_workspace=tiered_workspace,
        )
        personalization_svc = PersonalizationService(
            workspace=workspace,
            tiered_workspace=tiered_workspace,
            event_bus=event_bus,
        )
        feedback_svc = FeedbackAssimilator(
            workspace=workspace,
            tiered_workspace=tiered_workspace,
            event_bus=event_bus,
            personalization_service=personalization_svc,
        )
        feedback_svc.attach_event_bus(event_bus)

        services = cls(
            workspace=workspace,
            transaction_manager=tx_mgr,
            capability_resolver=resolver,
            scheduler=KernelInstructionScheduler(),
            event_bus=event_bus,
            executor=KernelExecutor(),
            telemetry=KernelTelemetry(),
            tiered_workspace=tiered_workspace,
            commit_authority_registry=registry,
            sandbox_manager=sandbox_mgr,
            runtime_state=RuntimeState(),
            world_kernel=world_k,
            constitutional_verifier=verifier,
            multi_agent_coordinator=coordinator,
            span_store=span_store,
            hybrid_span_index=hybrid_span_index,
            hierarchical_corpus_index=hierarchical_corpus_index,
            intervention_service=intervention_svc,
            feedback_assimilator=feedback_svc,
            personalization_service=personalization_svc,
            learner_ledger_db_path=learner_ledger_db_path,
            dedup_db_path=dedup_db_path,
            durable_learning_required=eff_durable_required,
            durable_learning_available=eff_durable_avail,
            receipt_ledger=receipt_ledger,
        )
        if planning_executors:
            from hbllm.hcir.counterfactual_planner import CounterfactualPlanner
            from hbllm.hcir.subgoal_decomposer import HierarchicalGoalDecomposer

            bound_planner = CounterfactualPlanner(workspace, services)
            bound_decomposer = HierarchicalGoalDecomposer()
            for p_exec in planning_executors:
                p_exec._services = services
                p_exec._planner = bound_planner
                p_exec._decomposer = bound_decomposer
        return services

    @classmethod
    def create_strict(
        cls,
        workspace: HCIRWorkspaceState,
        **kwargs: Any,
    ) -> KernelServices:
        """Create KernelServices enforcing mandatory signed transaction envelopes at all commits."""
        kwargs.setdefault("require_context", True)
        kwargs.setdefault("require_envelope", True)
        return cls.create_default(workspace, **kwargs)
