//! Candidate pattern mining (`LibraryLearner` foundation, `E03`).
//!
//! IMPORTANT: Repeated instruction windows are emitted strictly as **unactivated**
//! `CandidatePattern` records with verified ISA v2 streams and provenance.
//! They are NOT auto-activated or claimed as parameterized/generalized skills.
//! Outstanding M4 work: anti-unification/parameter abstraction, negative evidence,
//! controlled promotion gates, and retraction.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{verify_stream, Instruction, InstructionStream, Opcode, StreamLimits};
use serde::{Deserialize, Serialize};

/// Unactivated candidate pattern mined from repeated ISA v2 instruction windows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InducedSkill {
    pub skill_id: String,
    pub support_count: usize,
    pub source_trace_ids: Vec<String>,
    pub verified: bool,
    pub auto_activated: bool,
    pub stream: InstructionStream,
    pub semantic_digest: String,
}

/// Discover repeated contiguous instruction windows across verified ISA v2 traces.
/// Invalid candidate streams are rejected explicitly (`R27-15`), and emitted
/// candidates ALWAYS have `auto_activated = false`.
pub fn induce_repeated_skills(
    traces: &[InstructionStream],
    min_support: usize,
    window_len: usize,
) -> Vec<InducedSkill> {
    if window_len < 2 || min_support == 0 {
        return Vec::new();
    }
    let limits = StreamLimits::default();
    let mut counts: BTreeMap<String, (usize, BTreeSet<String>, Vec<Instruction>)> = BTreeMap::new();
    for trace in traces {
        if verify_stream(trace, limits).is_err() || trace.instructions.len() < window_len {
            continue;
        }
        for win in trace.instructions.windows(window_len) {
            let mut body: Vec<Instruction> = win.to_vec();
            body.push(Instruction {
                id: "ret".to_string(),
                opcode: Opcode::Return,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 0,
            });
            let candidate = InstructionStream {
                id: "cand".to_string(),
                author: "library_learner".to_string(),
                description: "unactivated candidate pattern".to_string(),
                instructions: body.clone(),
            };
            // Never emit an unverified or invalid instruction stream (`E03`, `R27-15`).
            if verify_stream(&candidate, limits).is_err() {
                continue;
            }
            if let Ok(digest) = candidate.semantic_digest() {
                let entry = counts
                    .entry(digest)
                    .or_insert_with(|| (0, BTreeSet::new(), body));
                entry.0 += 1;
                entry.1.insert(trace.id.clone());
            }
        }
    }

    let mut out = Vec::new();
    for (digest, (support, sources, instructions)) in counts {
        if support >= min_support {
            let short = &digest[..12.min(digest.len())];
            let stream = InstructionStream {
                id: format!("cand_{short}"),
                author: "library_learner".to_string(),
                description: format!("unactivated candidate ({support} occurrences)"),
                instructions,
            };
            out.push(InducedSkill {
                skill_id: format!("cand_{short}"),
                support_count: support,
                source_trace_ids: sources.into_iter().collect(),
                verified: true,
                auto_activated: false,
                stream,
                semantic_digest: digest,
            });
        }
    }
    out
}

// ── G05 · Verified feedback gate before live learning ───────────────────────

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PendingIntent {
    pub intent_id: String,
    pub operation_id: String,
    pub device_generation: u64,
    pub expected_source_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FeedbackOutcome {
    pub receipt_id: String,
    pub intent_id: Option<String>,
    pub operation_id: Option<String>,
    pub device_generation: Option<u64>,
    pub source_id: String,
    pub bridge_present: bool,
    pub verified: bool,
    pub reward: i64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum FeedbackDisposition {
    AcceptedForLearning,
    DiagnosticOnly,
    RejectedDuplicate,
}

/// Strictly enforces `G05`: requires explicit `intent_id`, `operation_id`,
/// `device_generation`, `bridge_present`, matching source, and verified evidence.
/// Unverified/mismatched/delayed outcomes stay diagnostic with ZERO reward/rule/promotion updates.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LearningFeedbackGate {
    pending: BTreeMap<String, PendingIntent>,
    seen_receipts: BTreeSet<String>,
    pub total_reward: i64,
    pub rule_updates: u64,
    pub promotion_count: u64,
    pub diagnostic_observations: u64,
}

impl LearningFeedbackGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_intent(&mut self, intent: PendingIntent) {
        self.pending.insert(intent.intent_id.clone(), intent);
    }

    pub fn admit(&mut self, out: &FeedbackOutcome) -> FeedbackDisposition {
        if self.seen_receipts.contains(&out.receipt_id) {
            return FeedbackDisposition::RejectedDuplicate;
        }
        let (Some(intent_id), Some(op_id), Some(dev_gen)) =
            (&out.intent_id, &out.operation_id, out.device_generation)
        else {
            self.diagnostic_observations += 1;
            return FeedbackDisposition::DiagnosticOnly;
        };
        if !out.bridge_present || !out.verified {
            self.diagnostic_observations += 1;
            return FeedbackDisposition::DiagnosticOnly;
        }
        let Some(pending) = self.pending.get(intent_id) else {
            self.diagnostic_observations += 1;
            return FeedbackDisposition::DiagnosticOnly;
        };
        if pending.operation_id != *op_id
            || pending.device_generation != dev_gen
            || pending.expected_source_id != out.source_id
        {
            self.diagnostic_observations += 1;
            return FeedbackDisposition::DiagnosticOnly;
        }
        self.seen_receipts.insert(out.receipt_id.clone());
        self.pending.remove(intent_id);
        self.total_reward += out.reward;
        self.rule_updates += 1;
        FeedbackDisposition::AcceptedForLearning
    }
}

// ── A10 · Durable eviction-safe receipt inbox (> 1,024 events) ──────────────

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DurableReceiptInbox {
    seen_receipt_digests: BTreeSet<String>,
    expected_next_seq: u64,
    sequence_gaps: BTreeSet<u64>,
    poison_receipts: BTreeMap<String, String>,
}

impl DurableReceiptInbox {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seen_count(&self) -> usize {
        self.seen_receipt_digests.len()
    }

    pub fn sequence_gaps(&self) -> &BTreeSet<u64> {
        &self.sequence_gaps
    }

    /// Admit a training receipt with durable dedup well beyond `1,024` events.
    /// Rejects anonymous receipts (empty `source_id`) and duplicate digests forever.
    pub fn submit(
        &mut self,
        receipt_digest: &str,
        sequence: u64,
        source_id: &str,
    ) -> Result<bool, &'static str> {
        if source_id.trim().is_empty() {
            self.poison_receipts
                .insert(receipt_digest.to_string(), "anonymous_source".to_string());
            return Err("anonymous training receipt rejected");
        }
        if !self.seen_receipt_digests.insert(receipt_digest.to_string()) {
            return Ok(false); // duplicate permanently rejected (no eviction window!)
        }
        if sequence > self.expected_next_seq {
            for gap in self.expected_next_seq..sequence {
                self.sequence_gaps.insert(gap);
            }
            self.expected_next_seq = sequence + 1;
        } else {
            self.sequence_gaps.remove(&sequence);
            if sequence == self.expected_next_seq {
                self.expected_next_seq += 1;
            }
        }
        Ok(true)
    }
}

// ── G29 / A09 · Anti-unification & generation-gated Skill promotion ─────────

/// Minimal anti-unifier replacing differing string tokens with typed slot variables `?v0..`.
pub fn anti_unify_tokens(a: &[&str], b: &[&str]) -> Vec<String> {
    if a.len() != b.len() {
        return Vec::new();
    }
    let mut slot_idx = 0usize;
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            if x == y {
                (*x).to_string()
            } else {
                let s = format!("?v{slot_idx}");
                slot_idx += 1;
                s
            }
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PromotedSkill {
    pub skill_id: String,
    pub stream: InstructionStream,
    pub base_generation: u64,
    pub dependencies: BTreeSet<String>,
    pub active: bool,
    pub negative_evidence_count: u64,
}

/// Generation-gated skill promotion registry enforcing `G29` & `A09`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PromotionGovernor {
    skills: BTreeMap<String, PromotedSkill>,
}

impl PromotionGovernor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn promote(
        &mut self,
        candidate: &InducedSkill,
        candidate_meta: &hbllm_hcir_kernel::CandidatePromotion,
        live_generation: u64,
        dependencies: BTreeSet<String>,
    ) -> Result<(), hbllm_hcir_kernel::KernelError> {
        hbllm_hcir_kernel::validate_promotion(candidate_meta, live_generation)?;
        if verify_stream(&candidate.stream, StreamLimits::default()).is_err() {
            return Err(hbllm_hcir_kernel::KernelError::InvalidReceipt(
                "invalid skill bytecode".to_string(),
            ));
        }
        self.skills.insert(
            candidate.skill_id.clone(),
            PromotedSkill {
                skill_id: candidate.skill_id.clone(),
                stream: candidate.stream.clone(),
                base_generation: live_generation,
                dependencies,
                active: true,
                negative_evidence_count: 0,
            },
        );
        Ok(())
    }

    /// Revoke a dependency, invalidating ONLY dependent skills while retaining unrelated ones.
    pub fn revoke_dependency(&mut self, dependency_id: &str) -> usize {
        let mut invalidated = 0usize;
        for skill in self.skills.values_mut() {
            if skill.active && skill.dependencies.contains(dependency_id) {
                skill.active = false;
                invalidated += 1;
            }
        }
        invalidated
    }

    pub fn record_negative_evidence(&mut self, skill_id: &str) {
        if let Some(s) = self.skills.get_mut(skill_id) {
            s.negative_evidence_count += 1;
        }
    }

    pub fn active_skill(&self, skill_id: &str) -> Option<&PromotedSkill> {
        self.skills.get(skill_id).filter(|s| s.active)
    }

    pub fn active_skills(&self) -> Vec<&PromotedSkill> {
        self.skills.values().filter(|s| s.active).collect()
    }

    pub fn all_skills(&self) -> Vec<&PromotedSkill> {
        self.skills.values().collect()
    }

    /// Reconstruct a governor from graph-stored [`PromotedSkill`] records,
    /// re-verifying every executable ISA v2 `InstructionStream`.
    pub fn from_validated_skills(
        skills: Vec<PromotedSkill>,
    ) -> Result<Self, hbllm_hcir_kernel::KernelError> {
        let limits = StreamLimits::default();
        let mut map = BTreeMap::new();
        for skill in skills {
            if verify_stream(&skill.stream, limits).is_err() {
                return Err(hbllm_hcir_kernel::KernelError::InvalidReceipt(format!(
                    "invalid stored skill bytecode for {:?}",
                    skill.skill_id
                )));
            }
            map.insert(skill.skill_id.clone(), skill);
        }
        Ok(Self { skills: map })
    }
}

/// Hierarchical bottom-up trace folding (`AGENTS.md` Rule 1.10):
/// folds contiguous instruction windows matching any active [`PromotedSkill`] body
/// (excluding trailing `RETURN`) into `Opcode::Call { "skill": skill_id }`.
/// Returns a statically verified folded [`InstructionStream`].
pub fn fold_trace_with_library(
    trace: &InstructionStream,
    governor: &PromotionGovernor,
) -> Result<InstructionStream, String> {
    let mut skills: Vec<(&PromotedSkill, &[Instruction])> = governor
        .active_skills()
        .into_iter()
        .filter_map(|s| {
            let body = s
                .stream
                .instructions
                .split_last()
                .filter(|(last, rest)| last.opcode == Opcode::Return && !rest.is_empty())
                .map(|(_, rest)| rest)?;
            Some((s, body))
        })
        .collect();
    // Match longest skill body first, then deterministic skill_id order.
    skills.sort_by(|a, b| {
        b.1.len()
            .cmp(&a.1.len())
            .then_with(|| a.0.skill_id.cmp(&b.0.skill_id))
    });

    let src = &trace.instructions;
    let mut folded = Vec::with_capacity(src.len());
    let mut i = 0usize;
    let mut call_seq = 0usize;
    while i < src.len() {
        let mut matched: Option<(&PromotedSkill, usize)> = None;
        for &(skill, body) in &skills {
            if i + body.len() <= src.len()
                && body
                    .iter()
                    .zip(&src[i..i + body.len()])
                    .all(|(bi, ti)| bi.opcode == ti.opcode && bi.params == ti.params)
            {
                matched = Some((skill, body.len()));
                break;
            }
        }
        if let Some((skill, len)) = matched {
            folded.push(Instruction {
                id: format!("fold_call_{call_seq}"),
                opcode: Opcode::Call,
                params: BTreeMap::from([("skill".to_string(), serde_json::json!(skill.skill_id))]),
                label: None,
                cost_estimate: 1,
            });
            call_seq += 1;
            i += len;
        } else {
            folded.push(src[i].clone());
            i += 1;
        }
    }

    let out = InstructionStream {
        id: format!("{}:folded", trace.id),
        author: trace.author.clone(),
        description: trace.description.clone(),
        instructions: folded,
    };
    verify_stream(&out, StreamLimits::default())
        .map_err(|errs| format!("folded stream failed verification: {errs:?}"))?;
    Ok(out)
}
