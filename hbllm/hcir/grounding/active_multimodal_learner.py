"""Active Multimodal Curiosity, Cross-Modal Self-Teaching & ISA v2 Skill Consolidation.

Zero-LLM cognitive learning loop linking open-world novelty directly to growth:
  1. Discovers unresolved ``unknown_visual_structure`` and ``unknown_spoken_word``
     ``HypothesisNode``s and formulates grounded epistemic inquiry prompts (and optional
     curiosity ``GoalNode``s).
  2. Autonomously self-teaches from unambiguous co-occurring OCR text, visual labels,
     and book concepts within spatial/temporal proximity.
  3. Resolves curiosity prompts interactively via user-supplied labels — promoting stored
     visual descriptors or speech templates directly into ``GroundedConceptNode`` /
     ``AcousticConceptNode`` without requiring re-upload of raw audio/images.
  4. Consolidates multimodal correlation -> binding -> verification sequences into executable
     parameterized homoiconic ISA v2 ``SkillNode``s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.grounding.audio.native_speech import NativeSpeechGroundingEngine
from hbllm.hcir.grounding.knowledge_bridge import (
    MultimodalKnowledgeBridge,
    _extract_tokens,
    _is_readable_concept,
)
from hbllm.hcir.grounding.scene.visual_concepts import (
    VisualConceptGroundingEngine,
    _cosine_similarity,
    _l2_normalize_np,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    ConceptNode,
    GoalLifecycle,
    GoalNode,
    GroundedConceptNode,
    HypothesisNode,
    NodeLifecycle,
    PhysicalEntityNode,
    SkillNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState

_UNKNOWN_HYP_KINDS = frozenset({"unknown_visual_structure", "unknown_spoken_word"})


@dataclass(frozen=True)
class MultimodalCuriosityPrompt:
    """Epistemic inquiry prompt derived from an unresolved multimodal novelty hypothesis."""

    hypothesis_id: str
    modality: str
    scene_id: str
    question: str
    candidate_labels: tuple[str, ...]
    spatial_or_temporal_ref: tuple[float, ...]
    novelty_score: float


@dataclass(frozen=True)
class SelfTeachingOutcome:
    """Transactional result of autonomous or interactive multimodal curiosity resolution."""

    resolved_hypothesis_ids: tuple[str, ...]
    learned_concept_ids: tuple[str, ...]
    newly_bound_words: tuple[str, ...]
    operations_count: int


def _clean_label(raw: str) -> str:
    return "_".join(_extract_tokens(raw)) or raw.strip().lower().replace(" ", "_")


def _bbox_center(bbox: list[Any] | tuple[Any, ...] | None) -> tuple[float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return x + 0.5 * w, y + 0.5 * h


class ActiveMultimodalLearner:
    """Drives active curiosity, cross-modal self-teaching, and ISA v2 multimodal skill storage."""

    def __init__(
        self,
        *,
        visual_concepts: VisualConceptGroundingEngine | None = None,
        speech_engine: NativeSpeechGroundingEngine | None = None,
        bridge: MultimodalKnowledgeBridge | None = None,
    ) -> None:
        self._vis = visual_concepts or VisualConceptGroundingEngine()
        self._spk = speech_engine or NativeSpeechGroundingEngine()
        self._bridge = bridge or MultimodalKnowledgeBridge()

    def _collect_scene_candidates(
        self, workspace: HCIRWorkspaceState, *, tenant_id: str, scene_id: str
    ) -> tuple[list[tuple[str, tuple[float, float] | None]], list[str]]:
        """Collect ``(ocr_label, center_xy)`` and recognized visual labels for ``scene_id``."""
        ocr_items: list[tuple[str, tuple[float, float] | None]] = []
        vis_labels: list[str] = []
        for node in workspace.graph.all_nodes():
            if node.scope.tenant_id != tenant_id or node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            n_scene = str(node.properties.get("scene_id") or "default")
            if n_scene != scene_id:
                continue
            if isinstance(node, PhysicalEntityNode):
                if node.entity_type == "visual_text":
                    txt = str(node.properties.get("text") or node.name or "").strip()
                    if txt:
                        ocr_items.append((txt, _bbox_center(node.properties.get("bbox"))))
                elif node.entity_type == "natural_visual_object":
                    lbl = str(node.properties.get("semantic_label") or "").strip()
                    if lbl:
                        vis_labels.append(lbl)
        return ocr_items, sorted(set(vis_labels))

    def discover_curiosity_prompts(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tenant_id: str,
        scene_id: str | None = None,
        commit_goals: bool = False,
    ) -> list[MultimodalCuriosityPrompt]:
        """List epistemic questions for all unresolved visual & spoken-word novelties."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        prompts: list[MultimodalCuriosityPrompt] = []
        goal_ops: list[TransactionOperation] = []
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="active_multimodal_learner",
            source_node="active_multimodal_learner",
        )

        for node in sorted(workspace.graph.all_nodes(), key=lambda n: n.id):
            if not isinstance(node, HypothesisNode):
                continue
            if node.scope.tenant_id != tenant_id or node.lifecycle != NodeLifecycle.OBSERVED:
                continue
            kind = str(node.properties.get("kind") or "")
            if kind not in _UNKNOWN_HYP_KINDS:
                continue
            h_scene = str(node.properties.get("scene_id") or "default")
            if scene_id is not None and h_scene != scene_id:
                continue

            ocr_items, vis_labels = self._collect_scene_candidates(
                workspace, tenant_id=tenant_id, scene_id=h_scene
            )
            cands = tuple(sorted({*[lbl for lbl, _ in ocr_items], *vis_labels}))
            novelty = float(node.properties.get("novelty_score", 0.9))

            if kind == "unknown_visual_structure":
                raw_bbox = node.properties.get("bbox") or []
                ref = tuple(float(v) for v in raw_bbox[:4])
                cand_hint = f" (nearby labels: {', '.join(cands)})" if cands else ""
                question = (
                    f"What object is shown in scene '{h_scene}' at region "
                    f"{[round(v, 1) for v in ref]}?{cand_hint}"
                )
                modality = "vision"
            else:
                st = float(node.properties.get("start_s", 0.0))
                en = float(node.properties.get("end_s", 0.0))
                ref = (st, en)
                art = [str(a) for a in (node.properties.get("articulatory_sequence") or [])[:5]]
                cand_hint = f" (possible labels: {', '.join(cands)})" if cands else ""
                question = (
                    f"What spoken word was heard in scene '{h_scene}' during "
                    f"[{st:.2f}s, {en:.2f}s] (manner={art})?{cand_hint}"
                )
                modality = "audio"

            prompts.append(
                MultimodalCuriosityPrompt(
                    hypothesis_id=node.id,
                    modality=modality,
                    scene_id=h_scene,
                    question=question,
                    candidate_labels=cands,
                    spatial_or_temporal_ref=ref,
                    novelty_score=novelty,
                )
            )
            if commit_goals:
                goal_node = GoalNode(
                    id=f"goal_curiosity_{node.id}",
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    goal_lifecycle=GoalLifecycle.CREATED,
                    description=question,
                    priority=min(0.95, max(0.3, novelty)),
                    properties={
                        "scene_id": h_scene,
                        "target_hypothesis_id": node.id,
                        "modality": modality,
                    },
                )
                goal_ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=goal_node))

        if goal_ops:
            workspace.commit_operations(
                goal_ops, author="active_multimodal_learner", tenant_id=tenant_id
            )
        return prompts

    def _upsert_visual_concept_from_descriptor(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tenant_id: str,
        label: str,
        descriptor: list[float],
    ) -> GroundedConceptNode:
        clean = _clean_label(label)
        cid = f"gvis_{tenant_id}_{clean}"
        existing = workspace.graph.get_node(cid)
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="active_multimodal_learner",
            source_node="active_multimodal_learner",
        )
        desc_vec = [float(v) for v in descriptor]
        if isinstance(existing, GroundedConceptNode) and existing.scope.tenant_id == tenant_id:
            proto = dict(existing.feature_prototype or {})
            prev_n = int(existing.exemplar_count or 1)
            prev_vec = proto.get("visual_descriptor") or desc_vec
            protos = [list(p) for p in (proto.get("prototype_descriptors") or []) if p]
            protos.append(desc_vec)
            protos = protos[-8:]
            new_n = prev_n + 1
            mean_arr = _l2_normalize_np(
                np.asarray(
                    [
                        (float(prev_vec[i]) * prev_n + desc_vec[i]) / float(new_n)
                        for i in range(len(desc_vec))
                    ],
                    dtype=np.float32,
                )
            )
            mean_list = [float(v) for v in mean_arr.tolist()]
            dispersion = sum(1.0 - _cosine_similarity(p, mean_list) for p in protos) / max(
                1, len(protos)
            )
            proto.update(
                {
                    "semantic_label": clean,
                    "visual_descriptor": mean_list,
                    "prototype_descriptors": protos,
                    "sample_count": new_n,
                    "dispersion": float(dispersion),
                }
            )
            return GroundedConceptNode(
                id=cid,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                concept_name=clean,
                feature_prototype=proto,
                exemplar_count=new_n,
                domain="natural_vision",
                formation_source="curiosity_self_teaching",
                confidence=min(0.95, 0.72 + 0.06 * min(4, new_n)),
                properties={**(existing.properties or {}), "semantic_label": clean},
            )
        return GroundedConceptNode(
            id=cid,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            concept_name=clean,
            feature_prototype={
                "semantic_label": clean,
                "visual_descriptor": desc_vec,
                "prototype_descriptors": [desc_vec],
                "sample_count": 1,
                "dispersion": 0.0,
            },
            exemplar_count=1,
            domain="natural_vision",
            formation_source="curiosity_self_teaching",
            confidence=0.72,
            properties={"semantic_label": clean},
        )

    def _upsert_speech_concept_from_template(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tenant_id: str,
        word: str,
        template: list[list[float]],
        art_seq: list[str],
        lang: str = "en",
    ) -> AcousticConceptNode:
        clean = _clean_label(word)
        cid = f"spk_word_{tenant_id}_{clean}"
        existing = workspace.graph.get_node(cid)
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="active_multimodal_learner",
            source_node="active_multimodal_learner",
        )
        tmpl = [[float(v) for v in row] for row in template]
        if isinstance(existing, AcousticConceptNode) and existing.scope.tenant_id == tenant_id:
            struct = dict(existing.structure or {})
            templates = list(struct.get("speech_templates") or [])
            templates.append(tmpl)
            templates = templates[-8:]
            art_seqs = list(struct.get("articulatory_sequences") or [])
            if art_seq:
                art_seqs.append([str(a) for a in art_seq])
            art_seqs = art_seqs[-8:]
            obs_cnt = int(existing.observation_count or len(templates) - 1) + 1
            struct.update({"speech_templates": templates, "articulatory_sequences": art_seqs})
            return AcousticConceptNode(
                id=cid,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                label=clean,
                semantic_label=clean,
                domain="native_speech",
                definition=f"Curiosity-resolved spoken-word concept for '{clean}' ({lang})",
                sound_type="speech_pattern",
                observation_count=obs_cnt,
                structure=struct,
                confidence=min(0.95, 0.74 + 0.05 * min(4, obs_cnt)),
                properties={**(existing.properties or {}), "semantic_label": clean, "lang": lang},
            )
        return AcousticConceptNode(
            id=cid,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            label=clean,
            semantic_label=clean,
            domain="native_speech",
            definition=f"Curiosity-resolved spoken-word concept for '{clean}' ({lang})",
            sound_type="speech_pattern",
            observation_count=1,
            structure={
                "speech_templates": [tmpl],
                "articulatory_sequences": [[str(a) for a in art_seq]] if art_seq else [],
                "speaker_ids": ["curiosity_resolved"],
                "lang": lang,
            },
            confidence=0.74,
            properties={"semantic_label": clean, "lang": lang},
        )

    def _validated_hypothesis(
        self,
        hyp: HypothesisNode,
        *,
        tenant_id: str,
        label: str,
        externally_verified: bool = False,
    ) -> HypothesisNode:
        # ADLI-013: single co-occurrence/OCR match is candidate evidence, not validated certainty.
        return HypothesisNode(
            id=hyp.id,
            scope=Scope(tenant_id=tenant_id),
            provenance=hyp.provenance,
            lifecycle=NodeLifecycle.VALIDATED if externally_verified else NodeLifecycle.OBSERVED,
            statement=f"{hyp.statement} [candidate={label}]"
            if not externally_verified
            else f"{hyp.statement} [resolved={label}]",
            confidence=0.85 if externally_verified else 0.55,
            properties={
                **dict(hyp.properties or {}),
                "resolved_label": label,
                "externally_verified": bool(externally_verified),
            },
        )

    def self_teach_from_cross_modal_context(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tenant_id: str,
        scene_id: str = "default",
        max_spatial_dist_px: float = 160.0,
        min_confidence: float = 0.0,
        min_cooccurrences: int = 1,
    ) -> SelfTeachingOutcome:
        """Autonomously learn new visual/speech concepts from co-occurring OCR or book labels.

        Enforces optional ``min_confidence`` / ``min_cooccurrences`` promotion thresholds (MM-010)
        so weak associations remain staged in ``NodeLifecycle.OBSERVED`` until reinforced.
        """
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        eff_min_conf = max(0.0, min(1.0, float(min_confidence)))
        eff_min_cooc = max(1, int(min_cooccurrences))

        ocr_items, vis_labels = self._collect_scene_candidates(
            workspace, tenant_id=tenant_id, scene_id=scene_id
        )
        book_terms = {
            c.label.lower()
            for c in workspace.graph.all_nodes()
            if isinstance(c, ConceptNode) and _is_readable_concept(c, tenant_id)
        }

        ops: list[TransactionOperation] = []
        resolved_ids: list[str] = []
        learned_ids: list[str] = []

        for node in sorted(workspace.graph.all_nodes(), key=lambda n: n.id):
            if not isinstance(node, HypothesisNode):
                continue
            if node.scope.tenant_id != tenant_id or node.lifecycle != NodeLifecycle.OBSERVED:
                continue
            if str(node.properties.get("scene_id") or "default") != scene_id:
                continue
            hyp_cooc = int(node.properties.get("cooccurrence_count", 1) or 1)
            hyp_conf = float(node.properties.get("association_confidence", node.confidence) or 0.0)
            if hyp_cooc < eff_min_cooc or hyp_conf < eff_min_conf:
                continue
            kind = str(node.properties.get("kind") or "")

            if kind == "unknown_visual_structure":
                desc = node.properties.get("visual_descriptor")
                if not isinstance(desc, list) or not desc:
                    continue
                chosen_label = ""
                h_center = _bbox_center(node.properties.get("bbox"))
                if h_center is not None and ocr_items:
                    best_dist = 1e9
                    for txt, c_xy in ocr_items:
                        if c_xy is None:
                            continue
                        dist = math.hypot(h_center[0] - c_xy[0], h_center[1] - c_xy[1])
                        if dist <= max_spatial_dist_px and dist < best_dist:
                            best_dist = dist
                            chosen_label = txt
                if not chosen_label and len(ocr_items) == 1:
                    chosen_label = ocr_items[0][0]
                if chosen_label:
                    clean = _clean_label(chosen_label)
                    cnode = self._upsert_visual_concept_from_descriptor(
                        workspace,
                        tenant_id=tenant_id,
                        label=clean,
                        descriptor=[float(v) for v in desc],
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=cnode))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node=self._validated_hypothesis(node, tenant_id=tenant_id, label=clean),
                        )
                    )
                    resolved_ids.append(node.id)
                    learned_ids.append(cnode.id)

            elif kind == "unknown_spoken_word":
                tmpl = node.properties.get("speech_template")
                if not isinstance(tmpl, list) or not tmpl:
                    continue
                # Unambiguous cross-modal label: single OCR or single recognized visual label matching a book concept
                cands = sorted(
                    {
                        _clean_label(lbl)
                        for lbl in [*vis_labels, *[t for t, _ in ocr_items]]
                        if lbl.strip()
                    }
                )
                matched = [c for c in cands if c in book_terms] or (
                    cands if len(cands) == 1 else []
                )
                if len(matched) == 1:
                    word = matched[0]
                    art_seq = [str(a) for a in (node.properties.get("articulatory_sequence") or [])]
                    snode = self._upsert_speech_concept_from_template(
                        workspace,
                        tenant_id=tenant_id,
                        word=word,
                        template=tmpl,
                        art_seq=art_seq,
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=snode))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node=self._validated_hypothesis(node, tenant_id=tenant_id, label=word),
                        )
                    )
                    resolved_ids.append(node.id)
                    learned_ids.append(snode.id)

        if ops:
            tx = workspace.commit_operations(
                ops, author="active_multimodal_learner", tenant_id=tenant_id
            )
            if not getattr(tx, "is_committed", False):
                return SelfTeachingOutcome(
                    resolved_hypothesis_ids=(),
                    learned_concept_ids=(),
                    newly_bound_words=(),
                    operations_count=0,
                )
            kb = self._bridge.commit_scene_to_book_knowledge(
                workspace, tenant_id=tenant_id, scene_id=scene_id
            )
            bound_words = kb.bound_words
        else:
            bound_words = ()

        return SelfTeachingOutcome(
            resolved_hypothesis_ids=tuple(resolved_ids),
            learned_concept_ids=tuple(sorted(set(learned_ids))),
            newly_bound_words=bound_words,
            operations_count=len(ops),
        )

    def resolve_curiosity_with_label(
        self,
        workspace: HCIRWorkspaceState,
        *,
        hypothesis_id: str,
        label: str,
        tenant_id: str,
        image_bytes: bytes | None = None,
        wav_bytes: bytes | None = None,
        speaker_id: str = "interactive_user",
        lang: str = "en",
        use_native: bool = True,
    ) -> SelfTeachingOutcome:
        """Resolve an unresolved novelty hypothesis interactively via user label."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        hyp = workspace.graph.get_node(hypothesis_id)
        if not isinstance(hyp, HypothesisNode) or hyp.scope.tenant_id != tenant_id:
            raise KeyError(f"Hypothesis {hypothesis_id!r} not found for tenant {tenant_id!r}")

        kind = str(hyp.properties.get("kind") or "")
        scene_id = str(hyp.properties.get("scene_id") or "default")
        clean = _clean_label(label)
        if not clean:
            raise ValueError("label must be non-empty")

        ops: list[TransactionOperation] = []
        learned_ids: list[str] = []

        if kind == "unknown_visual_structure":
            if image_bytes is not None:
                raw_bbox = hyp.properties.get("bbox")
                bbox_tuple = (
                    (
                        float(raw_bbox[0]),
                        float(raw_bbox[1]),
                        float(raw_bbox[2]),
                        float(raw_bbox[3]),
                    )
                    if isinstance(raw_bbox, list) and len(raw_bbox) >= 4
                    else None
                )
                cnode = self._vis.learn_concept_from_image(
                    workspace,
                    image_bytes,
                    concept_label=clean,
                    tenant_id=tenant_id,
                    bbox=bbox_tuple,
                    use_native=use_native,
                )
                learned_ids.append(cnode.id)
            else:
                desc = hyp.properties.get("visual_descriptor")
                if not isinstance(desc, list) or not desc:
                    raise ValueError(
                        "Visual hypothesis has no stored visual_descriptor and no image_bytes supplied"
                    )
                cnode = self._upsert_visual_concept_from_descriptor(
                    workspace,
                    tenant_id=tenant_id,
                    label=clean,
                    descriptor=[float(v) for v in desc],
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=cnode))
                learned_ids.append(cnode.id)

        elif kind == "unknown_spoken_word":
            if wav_bytes is not None:
                anode = self._spk.learn_spoken_word(
                    workspace,
                    wav_bytes,
                    word=clean,
                    tenant_id=tenant_id,
                    speaker_id=speaker_id,
                    lang=lang,
                    use_native=use_native,
                )
                learned_ids.append(anode.id)
            else:
                tmpl = hyp.properties.get("speech_template")
                if not isinstance(tmpl, list) or not tmpl:
                    raise ValueError(
                        "Speech hypothesis has no stored speech_template and no wav_bytes supplied"
                    )
                art_seq = [str(a) for a in (hyp.properties.get("articulatory_sequence") or [])]
                anode = self._upsert_speech_concept_from_template(
                    workspace,
                    tenant_id=tenant_id,
                    word=clean,
                    template=tmpl,
                    art_seq=art_seq,
                    lang=lang,
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=anode))
                learned_ids.append(anode.id)
        else:
            raise ValueError(f"Unsupported hypothesis kind {kind!r} for curiosity resolution")

        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=self._validated_hypothesis(
                    hyp, tenant_id=tenant_id, label=clean, externally_verified=True
                ),
            )
        )
        tx = workspace.commit_operations(
            ops, author="active_multimodal_learner", tenant_id=tenant_id
        )
        if not getattr(tx, "is_committed", False):
            raise RuntimeError(f"ActiveMultimodalLearner commit rejected for hypothesis {hyp.id!r}")
        kb = self._bridge.commit_scene_to_book_knowledge(
            workspace, tenant_id=tenant_id, scene_id=scene_id
        )
        return SelfTeachingOutcome(
            resolved_hypothesis_ids=(hyp.id,),
            learned_concept_ids=tuple(sorted(set(learned_ids))),
            newly_bound_words=kb.bound_words,
            operations_count=len(ops),
        )

    def consolidate_multimodal_skill(
        self,
        workspace: HCIRWorkspaceState,
        *,
        skill_name: str,
        tenant_id: str,
        scene_id: str = "default",
        target_concept: str = "",
    ) -> SkillNode:
        """Consolidate a multimodal correlate->bind->verify loop as an executable ISA v2 SkillNode."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        clean_skill = _clean_label(skill_name)
        skill_id = f"skill_mm_{tenant_id}_{clean_skill}"
        clean_target = _clean_label(target_concept) if target_concept else "scene"

        stream = InstructionStream(
            author="active_multimodal_learner",
            description=f"Multimodal perception-to-knowledge verification skill ({clean_skill})",
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    cost_estimate=5,
                    params={
                        "pattern": {"intent": "verify_multimodal", "target": "?target"},
                        "bind": "$r0",
                    },
                ),
                Instruction(
                    opcode=Opcode.QUERY,
                    cost_estimate=5,
                    params={
                        "pattern": {"node_type": "PhysicalEntityNode", "scene_id": "?scene_id"},
                        "bind": "$r1",
                    },
                ),
                Instruction(
                    opcode=Opcode.CALL,
                    cost_estimate=10,
                    params={
                        "goal_pattern": {"intent": "correlate_and_bind", "scene_id": "?scene_id"},
                        "bind": "$r2",
                    },
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    cost_estimate=10,
                    params={
                        "capability": "world.verify_beliefs",
                        "params": {"scene_id": "?scene_id"},
                        "bind": "$r3",
                    },
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1", "$r2", "$r3"]}),
            ],
        )

        # ADLI-013: Stage consolidated skill as candidate OBSERVED pending validation.
        node = SkillNode(
            id=skill_id,
            skill_name=clean_skill,
            name=clean_skill,
            description=f"Consolidated ISA v2 multimodal grounding skill for '{clean_target}'",
            parameters=[
                {"name": "scene_id", "role": "scene", "required": False, "default": scene_id},
                {"name": "target", "role": "concept", "required": False, "default": clean_target},
            ],
            bytecode_stream=stream.model_dump(),
            alpha_success=1.0,
            beta_failure=1.0,
            success_rate=0.0,
            invocation_count=0,
            lifecycle=NodeLifecycle.OBSERVED,
            provenance=Provenance(
                created_by="active_multimodal_learner",
                source_node="active_multimodal_learner",
            ),
            scope=Scope(tenant_id=tenant_id),
            properties={
                "scene_id": scene_id,
                "target_concept": clean_target,
                "hierarchy_level": 2,
                "behavioral_validated": False,
                "validation_status": "pending_validation",
            },
            tags=["multimodal_skill", "curiosity_consolidated", "pending_validation", clean_target],
        )
        tx = workspace.commit_operations(
            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)],
            author="active_multimodal_learner",
            tenant_id=tenant_id,
        )
        if not getattr(tx, "is_committed", False):
            raise RuntimeError(f"ActiveMultimodalLearner skill commit rejected for '{skill_id}'")
        return node


__all__ = [
    "ActiveMultimodalLearner",
    "MultimodalCuriosityPrompt",
    "SelfTeachingOutcome",
]
