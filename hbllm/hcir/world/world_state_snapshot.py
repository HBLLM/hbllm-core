"""World State Snapshot — Immutable State Container for Deterministic Simulation & Replay.

Provides chronological state timelines, multidimensional state delta computation,
formal transition sequence modeling, and thermodynamic reversibility analysis lifted
to declarative CausalPredicates, ActionAffordances, and atomic TransactionOperations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from hbllm.hcir.nodes import BeliefTransitionNode, EnvironmentStateNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate

_MISSING = object()


def _freeze_value(value: Any) -> Any:
    """Recursively copy and freeze mutable state containers so snapshots remain immutable."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        frozen_arr = value.copy()
        frozen_arr.flags.writeable = False
        return frozen_arr
    if isinstance(value, Mapping):
        frozen_dict = {copy.deepcopy(k): _freeze_value(v) for k, v in value.items()}
        return MappingProxyType(frozen_dict)
    if isinstance(value, tuple):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(v) for v in value)
    return copy.deepcopy(value)


def _to_json_native(value: Any) -> Any:
    """Recursively convert frozen MappingProxyType/frozenset/tuple values into JSON-safe objects."""
    if isinstance(value, Mapping):
        return {str(k): _to_json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_native(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_to_json_native(v) for v in value), key=repr)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _canonicalize_for_hash(obj: Any) -> Any:
    """Convert any supported Python/NumPy object into a type-preserving canonical JSON structure."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return {"__t__": "bool", "v": obj}
    if isinstance(obj, int):
        return {"__t__": "int", "v": obj}
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__t__": "float", "v": "NaN"}
        if math.isinf(obj):
            return {"__t__": "float", "v": "+Inf" if obj > 0 else "-Inf"}
        return {"__t__": "float", "v": 0.0 if obj == 0.0 else obj}
    if isinstance(obj, str):
        return {"__t__": "str", "v": obj}
    if isinstance(obj, bytes):
        return {"__t__": "bytes", "v": obj.hex()}
    if isinstance(obj, np.ndarray):
        contig = np.ascontiguousarray(obj)
        if np.issubdtype(contig.dtype, np.floating) and np.isnan(contig).any():
            # Canonicalize NaN payloads identically across different NaN bit-patterns
            flat_vals = [_canonicalize_for_hash(x) for x in contig.ravel().tolist()]
            return {
                "__t__": "ndarray",
                "shape": list(contig.shape),
                "dtype": contig.dtype.str,
                "vals": flat_vals,
            }
        return {
            "__t__": "ndarray",
            "shape": list(contig.shape),
            "dtype": contig.dtype.str,
            "sha256": hashlib.sha256(contig.tobytes()).hexdigest(),
        }
    if isinstance(obj, np.generic):
        return _canonicalize_for_hash(obj.item())
    if isinstance(obj, Mapping):
        items = sorted(
            ((_canonicalize_for_hash(k), _canonicalize_for_hash(v)) for k, v in obj.items()),
            key=lambda kv: json.dumps(
                kv[0], sort_keys=True, separators=(",", ":"), allow_nan=False
            ),
        )
        return {"__t__": "dict", "items": items}
    if isinstance(obj, tuple):
        return {"__t__": "tuple", "items": [_canonicalize_for_hash(v) for v in obj]}
    if isinstance(obj, list):
        return {"__t__": "list", "items": [_canonicalize_for_hash(v) for v in obj]}
    if isinstance(obj, (set, frozenset)):
        kind = "frozenset" if isinstance(obj, frozenset) else "set"
        encoded_items = sorted(
            (_canonicalize_for_hash(v) for v in obj),
            key=lambda item: json.dumps(
                item, sort_keys=True, separators=(",", ":"), allow_nan=False
            ),
        )
        return {"__t__": kind, "items": encoded_items}
    return {"__t__": f"{type(obj).__module__}.{type(obj).__qualname__}", "v": repr(obj)}


@dataclass(frozen=True)
class WorldStateSnapshot:
    """Immutable snapshot of environmental variables and physical entity states."""

    world_id: str
    timestamp: float = field(default_factory=time.time)
    variables: Mapping[str, Any] = field(default_factory=dict)
    entity_states: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    full_state_hash: str = field(init=False)
    state_hash: str = field(init=False)

    def __post_init__(self) -> None:
        """Deep-freeze container state and compute versioned deterministic SHA-256 hashes."""
        frozen_vars = _freeze_value(dict(self.variables))
        frozen_ents = _freeze_value({str(k): str(v) for k, v in self.entity_states.items()})
        frozen_meta = _freeze_value(dict(self.metadata))
        object.__setattr__(self, "variables", frozen_vars)
        object.__setattr__(self, "entity_states", frozen_ents)
        object.__setattr__(self, "metadata", frozen_meta)

        canonical_payload = {
            "version": 2,
            "world_id": self.world_id,
            "variables": _canonicalize_for_hash(frozen_vars),
            "entity_states": _canonicalize_for_hash(frozen_ents),
        }
        encoded = json.dumps(
            canonical_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        full_digest = hashlib.sha256(encoded).hexdigest()
        object.__setattr__(self, "full_state_hash", full_digest)
        object.__setattr__(self, "state_hash", full_digest[:16])

    def to_causal_predicates(self) -> list[CausalPredicate]:
        """Lift snapshot variables and entity states into declarative HCIR CausalPredicates."""
        preds: list[CausalPredicate] = []
        for k, v in self.variables.items():
            if isinstance(v, float) and not math.isfinite(v):
                continue
            if isinstance(v, (int, float, str, bool)):
                preds.append(
                    CausalPredicate(
                        variable=k,
                        operator="==",
                        value=v,
                        target_entity=self.world_id,
                    )
                )
            elif (
                isinstance(v, (tuple, list))
                and len(v) == 2
                and all(
                    isinstance(x, (int, float))
                    and not isinstance(x, bool)
                    and math.isfinite(float(x))
                    for x in v
                )
            ):
                preds.append(
                    CausalPredicate(
                        variable=k,
                        operator="==",
                        value=(int(v[0]), int(v[1])),
                        target_entity=self.world_id,
                    )
                )
        for ent_id, ent_state in self.entity_states.items():
            preds.append(
                CausalPredicate(
                    variable=f"entity:{ent_id}",
                    operator="==",
                    value=ent_state,
                    target_entity=ent_id,
                )
            )
        return preds

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR state update reflecting this snapshot."""
        serializable_vars = {
            k: _to_json_native(v)
            for k, v in self.variables.items()
            if not isinstance(v, np.ndarray)
        }
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"world_state_{self.world_id}",
                node_data=EnvironmentStateNode(
                    id=f"world_state_{self.world_id}",
                    properties={
                        "world_id": self.world_id,
                        "timestamp": self.timestamp,
                        "state_hash": self.state_hash,
                        "full_state_hash": self.full_state_hash,
                        "variables": serializable_vars,
                        "entity_states": dict(self.entity_states),
                    },
                ).model_dump(mode="json"),
            )
        ]


class TemporalStateBuffer:
    """W041, W042: Timeline buffer tracking current and previous world states."""

    def __init__(self, capacity: int = 1000) -> None:
        if capacity < 1:
            raise ValueError(f"TemporalStateBuffer capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        self._history: list[WorldStateSnapshot] = []

    def push(self, snapshot: WorldStateSnapshot) -> None:
        """Append a new state snapshot to the chronological history."""
        self._history.append(snapshot)
        if len(self._history) > self.capacity:
            self._history.pop(0)

    @property
    def current_state(self) -> WorldStateSnapshot | None:
        """W041: Active current-state representation."""
        return self._history[-1] if self._history else None

    @property
    def previous_state(self) -> WorldStateSnapshot | None:
        """W042: Immediately preceding previous-state representation."""
        return self._history[-2] if len(self._history) >= 2 else None

    def get_history(self) -> list[WorldStateSnapshot]:
        """Return shallow copy of chronological state sequence."""
        return list(self._history)

    def rollback(self, steps: int = 1) -> WorldStateSnapshot | None:
        """Roll back buffer state by N steps, returning the restored state."""
        if steps <= 0:
            return self.current_state
        for _ in range(min(steps, len(self._history))):
            self._history.pop()
        return self.current_state


@dataclass
class StateDifferenceResult:
    """W043-W047: Quantified delta between two world states."""

    is_identical: bool
    changed_variables: dict[str, tuple[Any, Any]] = field(default_factory=dict)  # W045
    changed_entities: dict[str, tuple[str, str]] = field(default_factory=dict)
    changed_positions: dict[str, tuple[tuple[int, int], tuple[int, int]]] = field(
        default_factory=dict
    )  # W046
    changed_cells: list[tuple[int, int]] = field(default_factory=list)  # W044
    bounding_box_of_change: tuple[int, int, int, int] | None = None  # W044
    structural_changes: list[str] = field(default_factory=list)  # W047

    def to_causal_predicates(self) -> list[CausalPredicate]:
        """Export state delta into declarative causal predicates."""
        preds: list[CausalPredicate] = []
        for k, (_pre_val, post_val) in self.changed_variables.items():
            if isinstance(post_val, (int, float, str, bool)):
                preds.append(
                    CausalPredicate(
                        variable=k,
                        operator="==",
                        value=post_val,
                        relation="delta",
                    )
                )
        for ent, (_pre_s, post_s) in self.changed_entities.items():
            preds.append(
                CausalPredicate(
                    variable=f"entity:{ent}",
                    operator="==",
                    value=post_s,
                    target_entity=ent,
                    relation="state_change",
                )
            )
        for struct_chg in self.structural_changes:
            preds.append(
                CausalPredicate(
                    variable="structural_mutation",
                    operator="==",
                    value=struct_chg,
                    relation="topology",
                )
            )
        return preds

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transactions applying this state delta."""
        ops: list[TransactionOperation] = []
        for k, (_pre_val, post_val) in self.changed_variables.items():
            if not isinstance(post_val, np.ndarray):
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.MODIFY_NODE,
                        node_id=f"world_var_{k}",
                        changes={"value": post_val},
                    )
                )
        for ent, (_pre_s, post_s) in self.changed_entities.items():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.MODIFY_NODE,
                    node_id=f"entity_{ent}",
                    changes={"state": post_s},
                )
            )
        return ops


class StateDifferenceComputer:
    """W043-W047: Computes multidimensional state differences, localized changes, and structural mutations."""

    @classmethod
    def compute_difference(
        cls, pre: WorldStateSnapshot, post: WorldStateSnapshot
    ) -> StateDifferenceResult:
        """W043: State difference computation between two state snapshots."""

        def _differs(a: Any, b: Any) -> bool:
            if a is _MISSING or b is _MISSING:
                return a is not b
            if a is None or b is None:
                return a is not b
            if isinstance(a, bool) != isinstance(b, bool):
                return True
            if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
                return False
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                    if a.dtype != b.dtype or a.shape != b.shape:
                        return True
                    if np.issubdtype(a.dtype, np.floating):
                        return not np.array_equal(a, b, equal_nan=True)
                    return not np.array_equal(a, b)
                return True
            if isinstance(a, Mapping) and isinstance(b, Mapping):
                if set(a.keys()) != set(b.keys()):
                    return True
                return any(_differs(a[k], b[k]) for k in a)
            if isinstance(a, tuple) and isinstance(b, tuple):
                return len(a) != len(b) or any(_differs(x, y) for x, y in zip(a, b))
            if type(a) is not type(b) and (
                isinstance(a, (tuple, list, set, frozenset))
                or isinstance(b, (tuple, list, set, frozenset))
            ):
                return True
            try:
                return bool(a != b)
            except Exception:
                return True

        changed_vars: dict[str, tuple[Any, Any]] = {}
        all_var_keys = set(pre.variables.keys()) | set(post.variables.keys())
        for k in sorted(all_var_keys):
            v_pre = pre.variables.get(k, _MISSING)
            v_post = post.variables.get(k, _MISSING)
            if _differs(v_pre, v_post):
                changed_vars[k] = (
                    "<absent>" if v_pre is _MISSING else v_pre,
                    "<absent>" if v_post is _MISSING else v_post,
                )

        changed_ents: dict[str, tuple[str, str]] = {}
        all_ent_keys = set(pre.entity_states.keys()) | set(post.entity_states.keys())
        for e in sorted(all_ent_keys):
            s_pre = pre.entity_states.get(e, "<absent>")
            s_post = post.entity_states.get(e, "<absent>")
            if s_pre != s_post:
                changed_ents[e] = (s_pre, s_post)

        if not changed_vars and not changed_ents and pre.world_id == post.world_id:
            return StateDifferenceResult(is_identical=True)

        # Position changes (W046) from variables or entity states
        changed_positions: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
        for k, (v_pre, v_post) in changed_vars.items():
            if (
                isinstance(v_pre, (tuple, list))
                and isinstance(v_post, (tuple, list))
                and len(v_pre) == 2
                and len(v_post) == 2
                and all(
                    isinstance(x, (int, float))
                    and not isinstance(x, bool)
                    and math.isfinite(float(x))
                    for x in (*v_pre, *v_post)
                )
            ):
                changed_positions[k] = (
                    (int(v_pre[0]), int(v_pre[1])),
                    (int(v_post[0]), int(v_post[1])),
                )

        # Structural changes (W047)
        structural_changes: list[str] = []
        added_entities = sorted(set(post.entity_states.keys()) - set(pre.entity_states.keys()))
        removed_entities = sorted(set(pre.entity_states.keys()) - set(post.entity_states.keys()))
        for a in added_entities:
            structural_changes.append(f"ENTITY_ADDED:{a}")
        for r in removed_entities:
            structural_changes.append(f"ENTITY_REMOVED:{r}")

        # Localized cell changes if grids are present
        changed_cells: list[tuple[int, int]] = []
        bbox: tuple[int, int, int, int] | None = None
        if "grid" in pre.variables and "grid" in post.variables:
            g_pre = pre.variables["grid"]
            g_post = post.variables["grid"]
            if (
                isinstance(g_pre, np.ndarray)
                and isinstance(g_post, np.ndarray)
                and g_pre.shape == g_post.shape
                and g_pre.ndim >= 2
            ):
                diff_mask = g_pre != g_post
                coords = np.argwhere(diff_mask)
                if coords.ndim == 2 and coords.shape[0] > 0 and coords.shape[1] >= 2:
                    if coords.shape[1] == 2:
                        changed_cells = [(int(r), int(c)) for r, c in coords]
                        r_min = int(coords[:, 0].min())
                        r_max = int(coords[:, 0].max())
                        c_min = int(coords[:, 1].min())
                        c_max = int(coords[:, 1].max())
                    else:
                        changed_cells = [(int(pt[-2]), int(pt[-1])) for pt in coords]
                        r_min = int(coords[:, -2].min())
                        r_max = int(coords[:, -2].max())
                        c_min = int(coords[:, -1].min())
                        c_max = int(coords[:, -1].max())
                    bbox = (r_min, c_min, r_max, c_max)

        return StateDifferenceResult(
            is_identical=False,
            changed_variables=changed_vars,
            changed_entities=changed_ents,
            changed_positions=changed_positions,
            changed_cells=changed_cells,
            bounding_box_of_change=bbox,
            structural_changes=structural_changes,
        )


@dataclass
class StateTransitionRecord:
    """W048: Formal representation of an action-conditioned state transition."""

    transition_id: str
    pre_state: WorldStateSnapshot
    post_state: WorldStateSnapshot
    action: str | None
    delta: StateDifferenceResult
    is_reversible: bool
    timestamp: float = field(default_factory=time.time)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export state transition as a Pearl do(action) causal rule predicate."""
        return CausalPredicate(
            variable=f"transition:{self.transition_id}",
            operator="==",
            value=self.post_state.state_hash,
            relation=self.action or "NOOP",
            target_entity=self.pre_state.world_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction committing this transition to episodic memory."""
        return [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_id=self.transition_id,
                node_data=BeliefTransitionNode(
                    id=self.transition_id,
                    properties={
                        "transition_id": self.transition_id,
                        "pre_hash": self.pre_state.state_hash,
                        "post_hash": self.post_state.state_hash,
                        "action": self.action,
                        "is_reversible": self.is_reversible,
                        "timestamp": self.timestamp,
                    },
                ).model_dump(mode="json"),
            )
        ]


class ReversibilityEngine:
    """W050: Computes transition reversibility, entropy loss, and executes restoration trajectories."""

    DEFAULT_INVERSES: dict[str, str] = {
        "MOVE_UP": "MOVE_DOWN",
        "MOVE_DOWN": "MOVE_UP",
        "MOVE_LEFT": "MOVE_RIGHT",
        "MOVE_RIGHT": "MOVE_LEFT",
        "ROTATE_90_CW": "ROTATE_90_CCW",
        "ROTATE_90_CCW": "ROTATE_90_CW",
        "ROTATE_180": "ROTATE_180",
        "FLIP_H": "FLIP_H",
        "FLIP_V": "FLIP_V",
    }

    @classmethod
    def restore_state(
        cls,
        target_state: WorldStateSnapshot,
        buffer: TemporalStateBuffer,
    ) -> bool:
        """W050: Executes state restoration rollback to a verified target state."""
        history = buffer.get_history()
        for idx, snap in enumerate(reversed(history)):
            if snap.full_state_hash == target_state.full_state_hash:
                buffer.rollback(steps=idx)
                return True
        return False
