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
