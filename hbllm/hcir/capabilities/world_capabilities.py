"""
World Capabilities — Privileged World Kernel Capability Provider Registration.

Registers world capabilities in HCIR KernelCapabilityRegistry:
    - world.predict
    - world.evaluate_error
    - world.sync_twin
    - world.query_state
    - world.select_action
"""

from __future__ import annotations

import logging

from hbllm.hcir.kernel.cognitive_abi import CapabilityCall, CapabilityManifest, CapabilityResult

logger = logging.getLogger(__name__)

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hbllm.hcir.world_kernel import WorldKernel

WORLD_MANIFESTS: list[CapabilityManifest] = [
    CapabilityManifest(
        name="world.predict",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.evaluate_error",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.sync_twin",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.query_state",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.select_action",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
]

FRONTIER_WORLD_MANIFESTS: list[CapabilityManifest] = [
    CapabilityManifest(
        name="world.predictive_coding_cycle",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.path_integrate_odometry",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.assess_metacognitive_agency",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.synthesize_skills",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.superposition_rollout",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
]

EXTENDED_WORLD_MANIFESTS: list[CapabilityManifest] = [
    *WORLD_MANIFESTS,
    *FRONTIER_WORLD_MANIFESTS,
    CapabilityManifest(
        name="world.predict_outcome",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.evaluate_prediction_error",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
    CapabilityManifest(
        name="world.sync_digital_twin",
        version="1.0",
        owner="world_kernel",
        authority="cognitive",
        tenant_required=True,
    ),
]


def _world_unavailable(name: str, reason: str = "WorldKernel is not bound") -> CapabilityResult:
    from hbllm.hcir.kernel.cognitive_abi import CapabilityStatus

    return CapabilityResult(
        capability_name=name,
        status=CapabilityStatus.UNAVAILABLE,
        error=reason,
        output={"available": False, "synced": False, "error": reason},
    )


def execute_world_capability(
    call: CapabilityCall, kernel: WorldKernel | None = None
) -> CapabilityResult:
    """Execute governed World Kernel capability call (fails closed when kernel is absent)."""
    from hbllm.hcir.kernel.cognitive_abi import CapabilityStatus

    name = call.capability_name
    params = getattr(call, "arguments", None) or getattr(call, "parameters", None) or {}

    if kernel is None:
        return _world_unavailable(name)

    if name in ("world.predict", "world.predict_outcome", "world_prediction"):
        alias_values = {
            k: str(params[k]).strip()
            for k in ("action_intent", "action", "hypothesis", "scenario", "intent")
            if k in params and str(params[k] or "").strip()
        }
        distinct_vals = set(alias_values.values())
        if len(distinct_vals) > 1:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.INVALID,
                error=f"Conflicting action aliases supplied: {sorted(alias_values.keys())}",
                output={"error": "conflicting_action_aliases", "aliases": alias_values},
            )
        action_intent = next(iter(distinct_vals), "") or str(params.get("target") or "").strip()
        if not action_intent:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.INVALID,
                error="action_intent is required",
                output={"error": "action_intent is required"},
            )
        from hbllm.hcir.graph import ActionNode

        pred = kernel.predict(ActionNode(intent=action_intent))
        conf = pred.uncertainty.confidence if pred.uncertainty else None
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.SUCCESS,
            output={
                "predicted_outcome": pred.claim,
                "confidence": conf,
                "confidence_kind": "model_prediction" if conf is not None else "unmeasured",
                "epistemic_kind": "predicted",
                "prediction_id": pred.id,
            },
        )
    elif name in ("world.evaluate_error", "world.evaluate_prediction_error"):
        expected = params.get("expected", {})
        actual = params.get("actual", {})
        eval_res = kernel.surprise_engine.evaluate(expected, actual)
        score = getattr(eval_res, "surprise_score", getattr(eval_res, "raw_surprise", 0.0))
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.SUCCESS,
            output={
                "surprise_score": score,
                "is_surprising": eval_res.is_surprising,
                "epistemic_kind": "prediction_error",
            },
        )
    elif name == "world.select_action":
        candidates = params.get("candidate_intents")
        if not isinstance(candidates, list) or not candidates:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.INVALID,
                error="candidate_intents must be a non-empty list",
                output={"error": "candidate_intents must be a non-empty list"},
            )
        from hbllm.hcir.graph import ActionNode

        scored: list[tuple[float, str]] = []
        for raw_intent in candidates:
            intent = str(raw_intent or "").strip()
            if not intent:
                continue
            try:
                pred = kernel.predict(ActionNode(intent=intent))
                score = float(pred.uncertainty.confidence) if pred.uncertainty else 0.0
                scored.append((score, intent))
            except Exception:
                continue
        if not scored:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.NO_RESULT,
                error="No candidate action could be evaluated",
                output={"evaluated": False, "selected_action_intent": None},
            )
        best_score, best_intent = max(scored, key=lambda pair: pair[0])
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.SUCCESS,
            output={
                "selected_action_intent": best_intent,
                "utility_score": best_score,
                "evaluated": True,
                "epistemic_kind": "action_recommendation",
                "confidence_kind": "heuristic_model_score",
            },
        )
    elif name == "world.query_state":
        st = kernel.get_current_world_state()
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.SUCCESS,
            output={
                "environment_name": st.environment_name,
                "overall_status": st.overall_status,
                "state_status": st.overall_status,
                "variables": st.variables,
                "entities": st.entities,
                "epistemic_kind": "observed_state",
            },
        )
    elif name in ("world.sync_twin", "world.sync_digital_twin"):
        if params.get("read_only") is True:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.DENIED,
                error="world.sync_twin denied in read_only mode",
                output={"synced": False, "error": "read_only"},
            )
        var_name = params.get("variable_name")
        val = params.get("value")
        updates = params.get("updates")
        if not var_name and not updates:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.INVALID,
                error="variable_name or updates required",
                output={"synced": False, "error": "variable_name or updates required"},
            )
        try:
            if hasattr(kernel, "sync_digital_twin"):
                kernel.sync_digital_twin(variable_name=var_name, value=val, updates=updates)
            elif var_name:
                kernel.digital_twin.sync_sensor_telemetry(var_name, val)
            else:
                return _world_unavailable(name, "Digital twin bulk update unavailable")
        except Exception as exc:
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.FAILED,
                error=str(exc),
                output={"synced": False, "error": str(exc)},
            )
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.SUCCESS,
            output={
                "synced": True,
                "variable": var_name,
                "updates": updates,
                "epistemic_kind": "actual_sync",
            },
        )
    elif name == "world.predictive_coding_cycle":
        sensory = params.get("sensory_inputs")
        priors = params.get("abstract_priors")
        if hasattr(kernel, "epistemic_engine") and hasattr(
            kernel.epistemic_engine, "step_predictive_coding"
        ):
            snap = kernel.epistemic_engine.step_predictive_coding(
                sensory_inputs=sensory,
                abstract_priors=priors,
            )
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.SUCCESS,
                output={
                    "total_free_energy": snap.total_free_energy,
                    "layer_errors": snap.layer_errors,
                    "is_structural_anomaly": snap.is_structural_anomaly,
                },
            )
        return _world_unavailable(name, "Epistemic engine method unavailable")
    elif name == "world.path_integrate_odometry":
        dr = float(params.get("delta_r", 0.0))
        dc = float(params.get("delta_c", 0.0))
        if hasattr(kernel, "epistemic_engine") and hasattr(
            kernel.epistemic_engine, "path_integrate_odometry"
        ):
            pos = kernel.epistemic_engine.path_integrate_odometry(dr, dc)
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.SUCCESS,
                output={"integrated_position": pos, "delta_r": dr, "delta_c": dc},
            )
        return _world_unavailable(name, "Epistemic engine method unavailable")
    elif name == "world.assess_metacognitive_agency":
        action_id = params.get("action_id", 0)
        raw_conf = float(params.get("raw_confidence", 0.8))
        pred_pos = (
            tuple(params["predicted_avatar_pos"])
            if "predicted_avatar_pos" in params and params["predicted_avatar_pos"]
            else None
        )
        obs_pos = (
            tuple(params["observed_avatar_pos"])
            if "observed_avatar_pos" in params and params["observed_avatar_pos"]
            else None
        )
        other_chg = int(params.get("observed_other_changes_count", 0))
        emp_succ = params.get("empirical_success")
        if hasattr(kernel, "epistemic_engine") and hasattr(
            kernel.epistemic_engine, "assess_metacognitive_agency"
        ):
            assess = kernel.epistemic_engine.assess_metacognitive_agency(
                action_id=action_id,
                raw_confidence=raw_conf,
                predicted_avatar_pos=pred_pos,
                observed_avatar_pos=obs_pos,
                observed_other_changes_count=other_chg,
                empirical_success=emp_succ,
            )
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.SUCCESS,
                output={
                    "agency_attribution_score": assess.agency_attribution_score,
                    "subjective_confidence": assess.subjective_confidence,
                    "recommended_simulation_depth": assess.recommended_simulation_depth,
                    "recommended_exploration_mode": assess.recommended_exploration_mode,
                },
            )
        return _world_unavailable(name, "Epistemic engine method unavailable")
    elif name == "world.synthesize_skills":
        min_supp = int(params.get("min_support", 2))
        if hasattr(kernel, "epistemic_engine") and hasattr(
            kernel.epistemic_engine, "synthesize_procedural_skills_from_traces"
        ):
            skills = kernel.epistemic_engine.synthesize_procedural_skills_from_traces(
                min_support=min_supp
            )
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.SUCCESS,
                output={
                    "synthesized_count": len(skills),
                    "skills": [getattr(s, "name", str(s)) for s in skills],
                },
            )
        return _world_unavailable(name, "Epistemic engine method unavailable")
    elif name == "world.superposition_rollout":
        acts = params.get("candidate_actions", [])
        sim_fn = params.get("simulator_fn")
        if not callable(sim_fn):
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.INVALID,
                error="simulator_fn callable is required for superposition_rollout",
                output={"error": "simulator_fn callable required"},
            )
        if hasattr(kernel, "epistemic_engine") and hasattr(
            kernel.epistemic_engine, "evaluate_superposition_actions"
        ):
            results = kernel.epistemic_engine.evaluate_superposition_actions(
                candidate_actions=acts,
                simulator_fn=sim_fn,
            )
            if not results:
                return CapabilityResult(
                    capability_name=name,
                    status=CapabilityStatus.NO_RESULT,
                    error="No rollout evaluations returned",
                    output={"evaluation_count": 0, "best_action": None},
                )
            return CapabilityResult(
                capability_name=name,
                status=CapabilityStatus.SUCCESS,
                output={
                    "best_action": results[0].action_id,
                    "evaluation_count": len(results),
                    "expected_utility": results[0].expected_utility,
                },
            )
        return _world_unavailable(name, "Epistemic engine method unavailable")
    else:
        return CapabilityResult(
            capability_name=name,
            status=CapabilityStatus.UNSUPPORTED,
            error=f"Unknown world capability: {name}",
            output=None,
        )


class WorldKernelCapabilityExecutor:
    """ICapabilityExecutor adapter binding WorldKernel to CapabilityResolver."""

    def __init__(self, kernel: WorldKernel, default_capability: str | None = None) -> None:
        self.kernel = kernel
        self.default_capability = default_capability

    @property
    def is_available(self) -> bool:
        return self.kernel is not None

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        from hbllm.hcir.kernel.cognitive_abi import CapabilityStatus

        cap = params.get("capability") or self.default_capability or "world.predict_outcome"
        call = CapabilityCall(capability_name=cap, arguments=params)
        res = execute_world_capability(call, self.kernel)
        if res.status == CapabilityStatus.SUCCESS:
            out = dict(res.output) if isinstance(res.output, dict) else {"result": res.output}
            out["receipt_id"] = res.receipt_id
            if "action_intent" in params or cap in (
                "world.predict",
                "world.predict_outcome",
                "world_prediction",
            ):
                out["status"] = "simulated"
                out["predicted"] = True
                out["claim"] = out.get("predicted_outcome", "")
            else:
                out["status"] = "success"
            return out
        err_out = dict(res.output) if isinstance(res.output, dict) else {}
        err_out.update(
            {
                "status": str(res.status).lower(),
                "ok": False,
                "receipt_id": res.receipt_id,
                "error": res.error or f"Capability '{cap}' returned {res.status}",
            }
        )
        return err_out
