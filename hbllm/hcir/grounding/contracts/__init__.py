from __future__ import annotations

from hbllm.hcir.grounding.contracts.actions import (
    ActionExecutionRecord,
    ActionValidationResult,
    RenderedActionPayload,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioInputEvent,
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    AudioVerificationMetrics,
    EnvelopeADSR,
    GroundTruthAudioEvent,
    SegmentReconstructionMeasurement,
    SoundNode,
    SoundOp,
    SpeechSpan,
    SymbolicSoundForm,
    UnknownAcousticStructure,
)
from hbllm.hcir.grounding.contracts.beliefs import BeliefState
from hbllm.hcir.grounding.contracts.claims import GroundingClaim
from hbllm.hcir.grounding.contracts.decisions import GroundingDecision
from hbllm.hcir.grounding.contracts.dialogue import (
    ActionIntentProposal,
    DialogueInterpretationResult,
    DialogueUtterance,
    GoalProposal,
    QueryIntent,
)
from hbllm.hcir.grounding.contracts.enums import (
    ActionLifecycleState,
    CausalStatus,
    ClaimOrigin,
    ConceptLifecycle,
    DecisionOutcome,
    DialogueAct,
    ModalitySource,
    OverflowPolicy,
    Polarity,
    TrafficClass,
)
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.contracts.observation import (
    CoordinateType,
    ObservationEnvelope,
    ReferenceFrame,
)
from hbllm.hcir.grounding.contracts.quality import GroundingQuality
from hbllm.hcir.grounding.contracts.references import (
    EntityCandidateRef,
    GroundedConceptRef,
    GroundedEntityRef,
    GroundedRef,
    LiteralValueRef,
    TrackletRef,
    UnresolvedRef,
)
from hbllm.hcir.grounding.contracts.scene import (
    CanvasInputEvent,
    OcrTextRegion,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
    SymbolicObjectForm,
    Transform2D,
)
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryInputEvent,
    SensoryNode,
    SensoryOp,
    SensoryPacket,
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
)

__all__ = [
    # Enums
    "ModalitySource",
    "ClaimOrigin",
    "DialogueAct",
    "Polarity",
    "TrafficClass",
    "OverflowPolicy",
    "ConceptLifecycle",
    "CausalStatus",
    "DecisionOutcome",
    "ActionLifecycleState",
    # References
    "GroundedRef",
    "TrackletRef",
    "EntityCandidateRef",
    "GroundedEntityRef",
    "GroundedConceptRef",
    "LiteralValueRef",
    "UnresolvedRef",
    # Observations & Evidence
    "ObservationEnvelope",
    "ReferenceFrame",
    "CoordinateType",
    "EvidenceRecord",
    # Claims & Beliefs
    "GroundingClaim",
    "BeliefState",
    "GroundingDecision",
    "GroundingQuality",
    # Dialogue
    "DialogueUtterance",
    "QueryIntent",
    "GoalProposal",
    "ActionIntentProposal",
    "DialogueInterpretationResult",
    # Actions & Realization
    "SymbolicActionIntent",
    "RenderedActionPayload",
    "ActionValidationResult",
    "ActionExecutionRecord",
    # Symbolic Scene & Canvas
    "ShapeOp",
    "ScenePatchOpType",
    "Transform2D",
    "ShapeStyle",
    "ShapeNode",
    "OcrTextRegion",
    "SymbolicObjectForm",
    "SceneViewport",
    "ScenePatchOp",
    "ScenePatch",
    "CanvasInputEvent",
    # Symbolic Audio & Soundscape
    "SoundOp",
    "AudioPatchOpType",
    "EnvelopeADSR",
    "AudioPlacement",
    "SoundNode",
    "SpeechSpan",
    "SymbolicSoundForm",
    "AudioPatchOp",
    "AudioPatch",
    "AudioInputEvent",
    "GroundTruthAudioEvent",
    "SegmentReconstructionMeasurement",
    "AudioVerificationMetrics",
    "UnknownAcousticStructure",
    # Symbolic Universal Sensory
    "SensoryOp",
    "SensoryPatchOpType",
    "SensoryChannelSpec",
    "SensoryNode",
    "DiscreteSensorReading",
    "SensoryPacket",
    "SensoryPatchOp",
    "SensoryPatch",
    "SensoryInputEvent",
]
