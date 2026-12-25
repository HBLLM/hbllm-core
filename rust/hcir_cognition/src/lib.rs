//! Pure-Rust M4/R3 integrated cognitive domain layer covering all 9 CRASP workstreams,
//! `G05`/`G07`/`G08`/`G29`/`G30`, `A07`/`A09`/`A10`, and all 6 Section 7 experiments
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub use hbllm_hcir_graph;
pub use hbllm_perception_rs;

pub mod cortical;
pub mod experiments;
pub mod fuzzy;
pub mod integrated;
pub mod language;
pub mod learning;
pub mod modalities;
pub mod planning;
pub mod world;

pub use cortical::{
    AssimilationOutput, CorticalCycleResult, CorticalInput, CorticalPipeline, DeliberationOutput,
    HabenularIOR, HypothesisType, MotorProposal, PerceptionOutput, ProposedGraphOp,
    SimulationOutput, SubgoalStack, TransitionHypothesis, TransitionKnowledgeBase,
};
pub use experiments::{
    run_all_section7_experiments, run_exp1_prelinguistic_learning, run_exp2_literacy,
    run_exp3_quantity_and_reasoning, run_exp4_action_learning, run_exp5_continual_learning,
    run_exp6_research, ExperimentResult, Section7Report,
};
pub use fuzzy::{apply_hedge, fuzzy_and, fuzzy_or, validate_grade, Hedge, TNorm};
pub use hbllm_hcir_kernel::ReceiptFusedSummary;
pub use integrated::{
    IntegratedAudioInput, IntegratedError, IntegratedEvidenceInput, IntegratedQuantityCheck,
    IntegratedReceipt, IntegratedRequest, IntegratedRuntime, IntegratedVisionInput,
};
pub use language::{
    AnswerPlanner, ConstructionGrammar, ConstructionTemplate, DialogueState, EvidenceRetriever,
    LearnedConstructionCommit, RoleBoundClaim, TemplatePart, UnknownResolution,
};
pub use learning::{
    anti_unify_tokens, fold_trace_with_library, induce_repeated_skills, DurableReceiptInbox,
    FeedbackDisposition, FeedbackOutcome, InducedSkill, LearningFeedbackGate, PendingIntent,
    PromotedSkill, PromotionGovernor,
};
pub use modalities::{
    AudioError, AudioPipeline, ObservationEnvelope, OcrSpan, OutputEventKind, OutputLifecycleEvent,
    SampleDelta, SensorFusionEngine, SensorSample, TrackedObject, TranscriptEvent, VisionPipeline,
};
pub use planning::{
    validate_and_order_plan, AlternativePlan, CompiledPlan, CounterfactualPlanEvaluator,
    EvaluatedPlan, InterruptionPolicy, OutputCompiler, PlanError, PlanStep, SubgoalDecomposer,
    SubgoalSpec,
};
pub use world::{
    AbductiveHypothesis, AutonomyCalibrationHistory, CalibrationRecord, CausalLaw, ClaimEntry,
    ContradictionPair, Interval, QuantitativeReasoner, Quantity, Rational, ReasoningEngine,
    SnnCognitiveBridge, SnnStepReport, WorldModel,
};
