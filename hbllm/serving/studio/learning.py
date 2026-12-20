"""
Studio Learning Pipeline Endpoints.

Exposes the self-learning pipeline: DPO queue status, micro-learning
trigger/preview, synaptic weight reset, evaluation and reflection stats.

Extracted from ``_legacy.py`` — see Work Stream 1.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pathlib
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from hbllm.network.messages import Message, MessageType
from hbllm.serving.studio.helpers import get_brain, get_node_map, require_bus

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/studio/learning")
async def studio_learning() -> Any:
    """Detailed self-learning pipeline status for real-time observability.

    Combines LearnerNode stats, EvaluationNode aggregate, ReflectionNode
    insights, and DPO queue preview into a single diagnostic view.
    """
    brain = get_brain()
    node_map = get_node_map()
    result: dict[str, Any] = {"status": "active"}

    # ── Learner / HCIR stats ──
    ln = node_map.get("LearnerNode")
    if ln and hasattr(ln, "micro_learning_stats"):
        result["learner"] = ln.micro_learning_stats()
        dpo_queue_depth = 0
        dpo_preview: list[str] = []
        try:
            dpo_path = pathlib.Path(ln.queue_path)
            if dpo_path.exists():
                with dpo_path.open() as f:
                    queue = json.load(f)
                    dpo_queue_depth = len(queue)
                    for entry in queue[:5]:
                        if isinstance(entry, (list, tuple)) and len(entry) > 0:
                            dpo_preview.append(str(entry[0])[:80])
        except Exception:
            pass
        result["learner"]["dpo_queue_depth"] = dpo_queue_depth
        result["learner"]["dpo_queue_preview"] = dpo_preview
        micro_queue = ln.get_micro_learn_queue() if hasattr(ln, "get_micro_learn_queue") else []
        result["learner"]["micro_queue_preview"] = [
            {"query": item.get("query", "")[:80], "score": item.get("score", 0.0)}
            for item in micro_queue[:5]
        ]
    else:
        result["learner"] = {"status": "hcir_ready"}

    # ── Evaluation aggregate ──
    ev = node_map.get("EvaluationNode")
    if ev and hasattr(ev, "stats"):
        result["evaluation"] = ev.stats()
    else:
        result["evaluation"] = {"status": "not_found"}

    # ── Reflection insights ──
    rn = node_map.get("ReflectionNode")
    if rn and hasattr(rn, "stats"):
        result["reflection"] = rn.stats()
    else:
        result["reflection"] = {"status": "not_found"}

    # ── Synaptic Plasticity Weights ──
    synaptic_weights = {}
    cluster_stats = {}
    cluster_labels = {}
    memory_node = None
    if brain:
        memory_node = node_map.get("MemoryNode")
    if memory_node and hasattr(memory_node, "semantic_db"):
        synaptic_weights = memory_node.semantic_db.synaptic_weights
        cluster_stats = memory_node.semantic_db.cluster_manager.cluster_stats
        # Generate friendly labels for all categories/clusters
        for cat in list(synaptic_weights.keys()):
            if cat.startswith("cluster_"):
                try:
                    cluster_id = int(cat.split("_")[1])
                    cluster_labels[cat] = memory_node.semantic_db.cluster_manager.get_cluster_label(
                        cluster_id, memory_node.semantic_db.documents
                    )
                except (ValueError, IndexError):
                    cluster_labels[cat] = cat
            else:
                cluster_labels[cat] = cat
    else:
        result["learner"] = {}
        synaptic_weights = {}
        cluster_stats = {}
        cluster_labels = {}
        result["synaptic_weights_status"] = "unavailable"

    if "learner" not in result or not isinstance(result["learner"], dict):
        result["learner"] = {}
    result["learner"]["synaptic_weights"] = synaptic_weights
    result["learner"]["cluster_stats"] = cluster_stats
    result["learner"]["cluster_labels"] = cluster_labels

    # ── Scoped ADLI learning telemetry (ADLI-034: null rate when zero samples) ──
    lib_learner = node_map.get("LibraryLearner")
    if lib_learner is not None and callable(getattr(lib_learner, "telemetry_snapshot", None)):
        result["learning_telemetry"] = lib_learner.telemetry_snapshot()
    else:
        result["learning_telemetry"] = {
            "status": "unavailable",
            "wake_trace_count": 0,
            "active_skill_count": 0,
            "mean_skill_success_rate": None,
        }

    return result


@router.post("/studio/learning/trigger")
async def studio_learning_trigger(request: Request) -> Any:
    """Inject a synthetic evaluation event to test the learning pipeline.

    This publishes a system.evaluation event on the bus, which the LearnerNode
    listens to. Use low scores (<0.3) to trigger micro-learn queueing, then
    follow up with a high score (>0.85) on the same query to trigger actual
    micro-learning correction.

    Body:
        {
            "query": "What is the capital of France?",
            "response": "I'm not sure, maybe London?",
            "score": 0.15
        }
    """
    # ADLI-020: Isolate synthetic evaluation trigger behind explicit opt-in flag.
    if os.environ.get("HBLLM_ALLOW_SYNTHETIC_LEARNING_TRIGGER") != "1":
        raise HTTPException(
            status_code=403,
            detail=(
                "Synthetic learning trigger is disabled in production. "
                "Set HBLLM_ALLOW_SYNTHETIC_LEARNING_TRIGGER=1 only in isolated test environments."
            ),
        )

    bus = require_bus()

    body = await request.json()
    query = body.get("query", "")
    response = body.get("response", "")
    try:
        score = float(body.get("score", 0.5))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="score must be a finite number") from exc

    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise HTTPException(status_code=400, detail="score must be finite and in [0.0, 1.0]")

    if not query or not response:
        raise HTTPException(status_code=400, detail="query and response are required")

    import uuid

    eval_msg = Message(
        type=MessageType.EVENT,
        source_node_id="studio_synthetic_trigger",
        topic="system.evaluation.synthetic",
        payload={
            "correlation_id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "task_success": score,
            "plan_validity": score,
            "tool_accuracy": 0.0,
            "memory_usage": 0.0,
            "confidence_error": max(0.0, 1.0 - score),
            "overall_score": score,
            "query": query,
            "response": response,
            "synthetic_only": True,
            "authoritative_evaluation": False,
            "flags": ["synthetic_trigger", "non_authoritative"],
            "dimensions": {
                "task_success": score,
                "plan_validity": score,
            },
        },
    )
    await bus.publish("system.evaluation.synthetic", eval_msg)

    # Determine what should happen based on score
    node_map = get_node_map()
    ln = node_map.get("LearnerNode")
    threshold_info = {}
    if ln and hasattr(ln, "micro_learn_threshold"):
        threshold_info = {
            "micro_learn_threshold": ln.micro_learn_threshold,
            "distillation_threshold": getattr(ln, "distillation_threshold", 0.85),
        }

    expected_action = "no_action"
    if score < (threshold_info.get("micro_learn_threshold", 0.3)):
        expected_action = "queued_for_micro_learning"
    elif score > (threshold_info.get("distillation_threshold", 0.85)):
        expected_action = "banked_for_distillation"

    return {
        "status": "published",
        "score": score,
        "expected_action": expected_action,
        "thresholds": threshold_info,
        "tip": "To trigger micro-learning: send a low-score event, then a high-score event with the same query.",
    }


@router.post("/studio/learning/reset_weights")
async def studio_learning_reset_weights() -> Any:
    """Reset Hebbian synaptic weight matrix to defaults (requires explicit opt-in)."""
    if os.environ.get("HBLLM_ALLOW_STUDIO_WEIGHT_RESET") != "1":
        raise HTTPException(
            status_code=403,
            detail=(
                "Synaptic weight reset is disabled by default. "
                "Set HBLLM_ALLOW_STUDIO_WEIGHT_RESET=1 with authorized admin access to reset."
            ),
        )
    brain = get_brain()
    memory_node = None
    if brain:
        node_map = get_node_map()
        memory_node = node_map.get("MemoryNode")

    categories = ["physics", "math", "coding", "finance", "personal", "general"]
    if memory_node and hasattr(memory_node, "semantic_db"):
        db = memory_node.semantic_db
        with db._lock:
            db.synaptic_weights = {}
            for cat in categories:
                db.synaptic_weights[cat] = {
                    other: 1.0 if cat == other else 0.0 for other in categories
                }
            db._retrieval_priming_history = {}
            db._priming_history_keys = []

            try:
                db.save_to_disk(memory_node._persistence_dir / "semantic")
            except Exception as e:
                logger.error("Failed to save reset synaptic weights: %s", e)

    return {"status": "success", "message": "Synaptic connection weights reset to default."}
