//! Pure-Rust M4/R3 integrated cognitive domain layer covering all 9 CRASP workstreams,
//! `G05`/`G07`/`G08`/`G29`/`G30`, `A07`/`A09`/`A10`, and all 6 Section 7 experiments
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub use hbllm_hcir_graph;
pub use hbllm_perception_rs;

pub mod cortical;
pub mod cortical_faculties;
pub mod experiments;
pub mod fuzzy;
pub mod general_learner;
pub mod grounding_core;
pub mod hand_eye;
pub mod integrated;
pub mod language;
pub mod language_core;
pub mod learning;
pub mod mind_graph;
pub mod modalities;
pub mod multimodal_cycle;
pub mod planning;
pub mod planning_alus;
pub mod planning_continuous;
pub mod planning_evaluation;
pub mod reasoning_ops;
pub mod video_decoder;
pub mod video_motion;
pub mod video_pattern;
pub mod world;

pub use cortical::{
    AssimilationOutput, CorticalCycleResult, CorticalFaculties, CorticalInput, CorticalPipeline,
    DeliberationOutput, HabenularIOR, HypothesisType, MotorProposal, PerceptionOutput,
    ProposedGraphOp, SimulationOutput, SubgoalStack, TransitionHypothesis, TransitionKnowledgeBase,
};
pub use cortical_faculties::{
    is_valid_remote_mechanism, AccConflictMonitor, BodySchema, BudgetGovernor, HazardTracker,
    PredictionBudget, RemoteCausalTracker,
};
pub use experiments::{
    run_all_section7_experiments, run_exp1_prelinguistic_learning, run_exp2_literacy,
    run_exp3_quantity_and_reasoning, run_exp4_action_learning, run_exp5_continual_learning,
    run_exp6_research, ExperimentResult, Section7Report, TrialRecord,
};
pub use fuzzy::{
    aggregate_bipolar_evidence, apply_hedge, clamp01, evaluate_membership_kernel,
    evaluate_membership_kernel_batch, fuzzy_and, fuzzy_or, normalize_by_reference_scale,
    validate_grade, AdaptiveMembershipModel, BipolarEvidenceState, BipolarObservation,
    BipolarPolarity, FuzzyAssertion, FuzzyEvalExpr, FuzzyLogicProfile, Hedge,
    MembershipKernelFamily, NegationMode, ReferenceScaleKind, RelationCompositionPolicy,
    RelationCompositionResult, RelationCompositionRule, TNorm,
};
pub use general_learner::{
    anti_unify_lcs, char_ngrams, dice_similarity, is_permitted_experience_source,
    match_variable_pattern, normalize_unicode_word, split_unicode_clauses, tokenize_unicode_words,
    CalibrationReport, ConfidenceLevel, EpisodeRecordInput, ExperienceEpisode, ExperienceLookup,
    ExperienceMatch, ExperienceMemory, InducedVariableTemplate, ScoreCalibrator, TokenIdfIndex,
    MAX_EPISODE_ID_BYTES, MAX_EPISODE_TEXT_BYTES, MAX_EXPERIENCE_EPISODES, MAX_IDF_VOCAB,
    MAX_INDUCED_TEMPLATES, MAX_LCS_TOKENS, MAX_MATCH_STEPS, MAX_MATCH_TOKENS, MAX_NGRAM_CHARS,
    MAX_REWARD_SUM_ABS,
};
pub use grounding_core::{
    classify_allen_relation, AllenRelation, ConceptPrototype, GroundedConceptStore,
    GroundedTracklet, RingObservationBuffer, TrackletLifecycle, TrackletRegistry,
};
pub use hand_eye::{
    ActionAuthorizationGate, CrossModalAuthorizationGate, CrossModalCoordinatorState,
    CrossModalCycleTrace, CrossModalLoopCoordinator, CrossModalTransport, EmergencyStop,
    HandEyeCommand, HandEyeCoordinator, HandEyeCycleTrace, HandEyeFeedback, HandEyeTransport,
    ModalityKind, OutputCommand, OutputFeedback, SensoryInputEvent,
    SerializableNeuromodulatorState, SerializableReasoningState, SerializableReflexState,
    SpatialRelation, TemporalAlignmentPolicy, TemporalCycleReport, WorkspaceObservation,
};
pub use hbllm_compute;
pub use hbllm_hcir_kernel::ReceiptFusedSummary;
pub use integrated::{
    CognitiveCycleContract, IntegratedAudioInput, IntegratedError, IntegratedEvidenceInput,
    IntegratedQuantityCheck, IntegratedReceipt, IntegratedRequest, IntegratedRuntime,
    IntegratedVisionInput, TemporalConstraintSpec, TrustedVerificationEnv,
};
pub use language::{
    AnswerPlanner, ConstructionGrammar, ConstructionTemplate, DialogueState, EvidenceRetriever,
    LearnedConstructionCommit, RoleBoundClaim, TemplatePart, UnknownResolution,
};
pub use language_core::{
    expand_tokens_with_profile_synonyms, extract_declarative_clauses, DiscourseStructure,
    ExtractedClauseFact, LanguageRuntime,
};
pub use learning::{
    anti_unify_tokens, fold_trace_with_library, induce_repeated_skills, DurableReceiptInbox,
    FeedbackDisposition, FeedbackOutcome, InducedSkill, LearningFeedbackGate, PendingIntent,
    PromotedSkill, PromotionGovernor, SourceSequenceState, DEFAULT_NEGATIVE_EVIDENCE_SUSPEND,
    MAX_FEEDBACK_REWARD_ABS,
};
pub use mind_graph::{
    affordance_node_id, affordance_to_node, causal_law_node_id, causal_law_to_node, claim_node_id,
    claim_to_graph_ops, claim_to_node, co_occurs_edge, combine_sensor_sufficient_stats,
    compute_calibrated_confidence, concept_node_id, concept_to_node, construction_node_id,
    construction_to_graph_ops, construction_to_node, discover_codepoint_bigrams,
    discover_grapheme_bigrams, episode_node_id, episode_to_node, extract_acoustic_segment_codes,
    forget_concept_in_graph, form_node_id, form_to_node, hydrate_construction_grammar_from_graph,
    hydrate_experience_memory_from_graph, hydrate_promotion_governor,
    hydrate_promotion_governor_from_graph, hydrate_reasoning_engine,
    hydrate_reasoning_engine_from_graph, hydrate_vision_pipeline,
    hydrate_vision_pipeline_from_graph, hydrate_world_model, hydrate_world_model_from_graph,
    inactive_claims_from_graph, lookup_concepts_for_audio, lookup_concepts_for_form,
    lookup_concepts_for_sensor, lookup_concepts_for_unnamed_audio, lookup_concepts_for_visual,
    lookup_forms_for_concept, lookup_pronunciations_for_form, merge_concepts_in_graph,
    named_by_edge, node_to_affordances, node_to_causal_law, node_to_claim, node_to_concept,
    node_to_construction, node_to_episode, node_to_form, node_to_observation, node_to_preference,
    node_to_skill, node_to_tracked_object, normalize_sensor_unit_value, observation_node_id,
    observation_to_node, observed_as_edge, preference_node_id, preference_to_node,
    resolve_active_concept_id, retract_claim_in_graph, retract_claims_for_subject_in_graph,
    segment_grapheme_clusters, segment_unicode_views, skill_node_id, skill_to_graph_ops,
    skill_to_node, split_concept_in_graph, supersede_claim_in_graph, supersede_named_by_edge,
    tracked_object_node_id, tracked_object_to_node, traverse_dependent_skills,
    unmerge_concept_in_graph, ConceptRecord, ConstructionNodeMeta, FormRecord,
    MultimodalObservationRecord, UnicodeTextViews, EDGE_TYPE_AFFORDS, EDGE_TYPE_CLAIM_RELATES,
    EDGE_TYPE_COMPOSED_OF, EDGE_TYPE_CO_OCCURS_WITH, EDGE_TYPE_DEPENDS_ON, EDGE_TYPE_DERIVED_FROM,
    EDGE_TYPE_HAS_PRONUNCIATION, EDGE_TYPE_MERGED_INTO, EDGE_TYPE_NAMED_BY, EDGE_TYPE_OBSERVED_AS,
    EDGE_TYPE_SPLIT_FROM, EDGE_TYPE_SUPERSEDES, MAX_AUDIO_PROTOTYPES, MAX_VISUAL_PROTOTYPES,
    MIND_SCHEMA_VERSION, NODE_TYPE_AFFORDANCE, NODE_TYPE_CAUSAL_LAW, NODE_TYPE_CLAIM,
    NODE_TYPE_CONCEPT, NODE_TYPE_CONSTRUCTION, NODE_TYPE_EPISODE, NODE_TYPE_FORM,
    NODE_TYPE_OBSERVATION, NODE_TYPE_PREFERENCE, NODE_TYPE_SKILL, NODE_TYPE_TRACKED_OBJECT,
    VALIDITY_ACTIVE, VALIDITY_ERASED, VALIDITY_FORGOTTEN, VALIDITY_MERGED, VALIDITY_RETRACTED,
    VALIDITY_SUPERSEDED,
};
pub use modalities::{
    AudioError, AudioPipeline, ObservationEnvelope, OcrSpan, OutputEventKind, OutputLifecycleEvent,
    SampleDelta, SelfOutputRecord, SensorFusionEngine, SensorSample, TrackedObject,
    TranscriptEvent, VisionPipeline,
};
pub use multimodal_cycle::{
    is_permitted_for_learning, render_synthetic_rgba, AttachmentMeta, ConceptHypothesis,
    DelayedNamingEvent, FusionOutcome, GroundedPrediction, ModalityWeights, MultimodalBatch,
    MultimodalCycleLearner, MultimodalLearnerConfig, RawAudioStimulus, RawSensorStimulus,
    RawTextStimulus, RawUnlabeledEpisode, RawVisionStimulus, MM_OBS_SCHEMA_VERSION,
    MULTIMODAL_DEDUP_EXT_KEY,
};
pub use planning::{
    apply_strips_operator, solve_ssp_grid, solve_strips_plan, validate_and_order_plan,
    AlternativePlan, CompiledPlan, CounterfactualPlanEvaluator, DirichletRiskPosterior,
    EvaluatedPlan, InterruptionPolicy, OutputCompiler, PlanError, PlanStep, SspGridRequest,
    SspPlanResult, StripsOperator, StripsPlanError, StripsPlanResult, StripsStepSummary,
    SubgoalDecomposer, SubgoalSpec, MAX_STRIPS_DEPTH, MAX_STRIPS_EXPANDED, MAX_STRIPS_FRONTIER,
    MAX_STRIPS_OPS,
};
pub use planning_alus::{
    plan_spacetime_reach, predict_dynamic_tracks, ContractKind, ContractRegistry,
    ContractVerificationResult, ContractViolation, DynamicTrack, OccupancyTimeline, OutputContract,
    SimpleTemporalNetwork,
};
pub use planning_continuous::{
    rotation_matrix_zyx, solve_cem_mppi_action, solve_ilqr, solve_ilqr_checked, wrap_angle_rad,
    BilevelTAMPPlanner, ContinuousRRTStarPlanner, ContinuousWorkspaceGeometry, GeneralMPCPlanner,
    IlqrError, IlqrProblem, IlqrSolution, IlqrTerminationReason, IterativeLQRPlanner,
    LocalAffineDynamics, MpcConfig, MpcObjective, RrtStarConfig, SE3BodyDynamics, SE3Pose,
    SymbolicOperatorSpec, TampDecision,
};
pub use planning_evaluation::{
    build_plan_evaluation, resolve_causal_precondition_boosts, solve_linear_assignment_min_cost,
    CausalUnlockRule, OutcomeBucket, PlanEvaluationContract, StochasticTransitionModel,
};
pub use reasoning_ops::{
    analyze_disagreement, forward_chain_deduction, rank_abductive_candidates, AbductiveCandidate,
    BayesianOddsUpdater, DisagreementReport, EvidenceBundle, EvidenceItem, HornRule,
    NavigatorTaskMode, PredictorOutput,
};
pub use video_decoder::{decode_video_streaming_for_stream, decode_video_streaming_with_mode};
pub use video_motion::{
    cancel_stream_job, decode_video_streaming, demux_video_with_ffmpeg, erase_stream_evidence,
    get_stream_state, list_active_motion_events, list_active_motion_patterns,
    plan_simulated_from_pattern, predict_track_suffix, query_motion_pattern,
    reconstruct_track_with_evidence, validate_clip_packet, KeyframeState, MotionEventRecord,
    MotionIntervalRecord, MotionTrackRecord, ReconstructedTrack, ResourceUsage,
    StreamingDecodeOptions, TimingQuality, TrackSample2D, VideoClipPacket, VideoError,
    VideoFramePixel, VideoIngestReport, VideoJobState, VideoSamplingMode, VideoStreamConfig,
    VideoStreamSession, VideoStreamState, MAX_DEFAULT_DECODED_BYTES, MAX_DEFAULT_DIM,
    MAX_DEFAULT_FRAMES, NODE_TYPE_MOTION_EVENT, NODE_TYPE_MOTION_INTERVAL,
    NODE_TYPE_MOTION_PATTERN, NODE_TYPE_MOTION_TRACK, VIDEO_DEDUP_EXT_KEY, VIDEO_SCHEMA_VERSION,
    VIDEO_STATE_EXT_KEY,
};
#[allow(deprecated)]
pub use video_pattern::evaluate_prefix_prediction;
pub use video_pattern::{
    build_ordered_motion_pattern, consolidate_motion_pattern_into_graph, detect_repetition_count,
    evaluate_prefix_forecast, extract_temporal_spatial_relations, match_ordered_pattern,
    motion_event_node_id, motion_interval_node_id, motion_track_node_id, promote_causal_hypothesis,
    recompute_motion_concept_from_graph, score_ordered_patterns, verify_motion_graph_invariants,
    MotionConsolidationContext, MotionMatchConfig, OrderedMotionPattern, OrderedSegmentFeature,
    PatternCandidate, PatternMatchResult, PredictionEvaluation, TemporalSpatialRelation,
    MAX_MOTION_PROTOTYPES, REL_AFTER, REL_APPROACHES, REL_BEFORE, REL_CAUSES_HYPOTHESIS,
    REL_CONTACT_CANDIDATE, REL_CORRELATES_WITH, REL_DURING, REL_MOVES_RELATIVE_TO, REL_OVERLAPS,
    REL_PREDICTS, REL_SEPARATES,
};
pub use world::{
    AbductiveHypothesis, AutonomyCalibrationHistory, CalibrationRecord, CausalLaw, ClaimEntry,
    ContradictionPair, EntityExplanation, Interval, QuantitativeReasoner, Quantity, Rational,
    ReasoningEngine, SnnCognitiveBridge, SnnStepReport, WorldModel,
};
