//! Bottom-up homoiconic skill induction (`LibraryLearner` core).
//! Every induced skill carries an executable ISA v2 `InstructionStream` (never metadata-only).

use std::collections::BTreeMap;

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use serde::{Deserialize, Serialize};

/// A bottom-up induced skill candidate carrying its executable bytecode stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InducedSkill {
    pub skill_id: String,
    pub support_count: usize,
    pub stream: InstructionStream,
    pub semantic_digest: String,
}

/// Discover repeated contiguous opcode-bigram+ sequences across ISA v2 traces
/// and emit parameterized `InducedSkill`s carrying executable bytecode streams.
pub fn induce_repeated_skills(
    traces: &[InstructionStream],
    min_support: usize,
    window_len: usize,
) -> Vec<InducedSkill> {
    if window_len < 2 || min_support == 0 {
        return Vec::new();
    }
    let mut counts: BTreeMap<String, (usize, Vec<Instruction>)> = BTreeMap::new();
    for trace in traces {
        if trace.instructions.len() < window_len {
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
                description: "induced macro skill".to_string(),
                instructions: body.clone(),
            };
            if let Ok(digest) = candidate.semantic_digest() {
                let entry = counts.entry(digest).or_insert((0, body));
                entry.0 += 1;
            }
        }
    }

    let mut out = Vec::new();
    for (digest, (support, instructions)) in counts {
        if support >= min_support {
            let short = &digest[..12.min(digest.len())];
            let stream = InstructionStream {
                id: format!("skill_{short}"),
                author: "library_learner".to_string(),
                description: format!("bottom-up induced ({support} occurrences)"),
                instructions,
            };
            out.push(InducedSkill {
                skill_id: format!("skill_{short}"),
                support_count: support,
                stream,
                semantic_digest: digest,
            });
        }
    }
    out
}
