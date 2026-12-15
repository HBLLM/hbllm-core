"""Reusable role-scoped minimal-seed & bottom-up observation plugin (outside core).

Demonstrates HBLLM's primary path (**Observe → Learn bottom-up → Use → Execute**):
any real-world role starts with a minimal declarative affordance seed on the
unchanged core and builds higher-level operational, diagnostic, or repair skills
bottom-up from observed experience via ``LibraryLearner``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConceptNode, HCIREdge, NodeLifecycle, SkillNode
from hbllm.hcir.nodes import HCIREdgeType
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


def _collect_var_params(mapping: Mapping[str, Any]) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _walk(val: Any, key: str = "") -> None:
        if isinstance(val, str) and val.startswith("?") and len(val) > 1:
            name = val[1:]
            if name not in seen:
                seen.add(name)
                params.append(
                    {"name": name, "role": key or name, "required": False, "default": None}
                )
        elif isinstance(val, Mapping):
            for k, v in val.items():
                _walk(v, str(k))
        elif isinstance(val, (list, tuple)):
            for item in val:
                _walk(item, key)

    _walk(mapping)
    return params


@dataclass(frozen=True)
class RoleAffordance:
    """Minimal atomic capability affordance seeded for a specific role."""

    action_id: str
    capability: str = "motor.interact"
    description: str = ""
    params_template: dict[str, Any] = field(default_factory=lambda: {"target": "?target"})


@dataclass(frozen=True)
class RoleSeedPack:
    """Minimal role bootstrap knowledge (atomic affordances + optional concept facts)."""

    role_name: str
    domain: str
    affordances: tuple[RoleAffordance, ...]
    seed_facts: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class RoleObservationEpisode:
    """Observed sequence of `(action_id, params)` steps executed or demonstrated for a role."""

    steps: tuple[tuple[str, dict[str, Any]], ...]
    success: bool = True


class RolePluginTrainer:
    """Bootstraps minimal role seeds and drives uniform bottom-up skill composition."""

    def bootstrap_minimal_seed(
        self,
        system: Any,
        seed_pack: RoleSeedPack,
        *,
        tenant_id: str,
    ) -> list[str]:
        """Commit minimal Level-1 role affordances and seed facts into ``persistent``."""
        ws = system.tiered_workspace
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(created_by=f"role_plugin:{seed_pack.role_name}")
        ops: list[TransactionOperation] = []
        skill_ids: list[str] = []

        for aff in seed_pack.affordances:
            param_dict = {"action_id": aff.action_id, **dict(aff.params_template)}
            params_meta = _collect_var_params(param_dict)
            stream = InstructionStream(
                author=f"role_seed_{seed_pack.role_name}",
                description=aff.description or f"{seed_pack.role_name} affordance {aff.action_id}",
                instructions=[
                    Instruction(
                        opcode=Opcode.UNIFY,
                        cost_estimate=5,
                        params={"pattern": dict(param_dict), "bind_all": "$r0"},
                    ),
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        cost_estimate=10,
                        params={"capability": aff.capability, "params": dict(param_dict)},
                    ),
                    Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                ],
            )
            sid = f"skill_role_{seed_pack.role_name}_{aff.action_id}"
            skill = SkillNode(
                id=sid,
                skill_name=aff.action_id,
                description=aff.description or f"{seed_pack.role_name}: {aff.action_id}",
                parameters=params_meta,
                precondition_pattern={"role": seed_pack.role_name, "action_id": aff.action_id},
                postcondition_pattern={"role": seed_pack.role_name, "completed": aff.action_id},
                bytecode_stream=stream.model_dump(),
                alpha_success=3.0,
                beta_failure=1.0,
                success_rate=0.75,
                lifecycle=NodeLifecycle.ACTIVE,
                provenance=prov,
                scope=scope,
                tags=["role_seed", seed_pack.role_name, seed_pack.domain],
                properties={"hierarchy_level": 1, "role": seed_pack.role_name},
            )
            skill_ids.append(sid)
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=skill.id,
                    node_data=skill.model_dump(),
                )
            )

        seen_concepts: set[str] = set()
        for subj, rel, obj in seed_pack.seed_facts:
            subj_id = f"concept_{hashlib.sha256(subj.lower().encode()).hexdigest()[:10]}"
            obj_id = f"concept_{hashlib.sha256(obj.lower().encode()).hexdigest()[:10]}"
            for cid, label in ((subj_id, subj), (obj_id, obj)):
                if cid not in seen_concepts:
                    seen_concepts.add(cid)
                    cnode = ConceptNode(
                        id=cid,
                        label=label,
                        domain=seed_pack.domain,
                        provenance=prov,
                        scope=scope,
                    )
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=cnode.id,
                            node_data=cnode.model_dump(),
                        )
                    )
            edge_id = f"edge_{hashlib.sha256(f'{subj}:{rel}:{obj}'.encode()).hexdigest()[:10]}"
            edge_type = (
                HCIREdgeType.CAUSES
                if rel in ("causes", "triggers", "enables", "fixes")
                else HCIREdgeType.REQUIRES
                if rel == "requires"
                else HCIREdgeType.GENERALIZES
                if rel == "is_a"
                else HCIREdgeType.CORRELATES_WITH
            )
            edge = HCIREdge(
                id=edge_id,
                edge_type=edge_type,
                sources=[subj_id],
                targets=[obj_id],
                properties={"relation": rel, "role": seed_pack.role_name},
                provenance=prov,
                scope=scope,
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge_id=edge.id,
                    edge_data=edge.model_dump(),
                )
            )

        if ops:
            res = ws.persistent.commit_operations(
                ops,
                author=f"role_plugin:{seed_pack.role_name}",
                grant=ws.system_grant,
                tenant_id=tenant_id,
            )
            if not res.is_committed:
                raise RuntimeError(f"Role seed commit rejected: {getattr(res, 'error', '')}")

        return skill_ids

    def observe_and_learn(
        self,
        system: Any,
        episodes: Sequence[RoleObservationEpisode],
        *,
        tenant_id: str,
        domain: str = "",
    ) -> dict[str, Any]:
        """Feed observed role episodes into unified ``LibraryLearner`` for bottom-up consolidation."""
        learner = LibraryLearner(tiered_workspace=system.tiered_workspace, tenant_id=tenant_id)
        for ep in episodes:
            if not ep.success or len(ep.steps) < 2:
                continue
            instructions: list[Instruction] = []
            for action_id, params in ep.steps:
                cap = str(params.get("capability", "motor.interact"))
                payload = {
                    "action_id": action_id,
                    **{k: v for k, v in params.items() if k != "capability"},
                }
                instructions.append(
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        cost_estimate=10,
                        params={"capability": cap, "params": payload},
                    )
                )
            instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}))
            stream = InstructionStream(
                author=f"role_obs_{domain or 'generic'}",
                description="Observed role experience",
                instructions=instructions,
            )
            learner.record_stream(
                stream,
                tenant_id=tenant_id,
                domain=domain or "role_observation",
            )

        return learner.sleep_consolidation(system.tiered_workspace, tenant_id=tenant_id)
