//! G21–G24 · Language-neutral identity, epistemic kinds, R20A revision checks,
//! truth maintenance (TMS), versioned envelopes, and replay receipts.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::authority::KernelError;

pub const SCHEMA_VERSION: &str = "hcir-schema/1.0";
pub const CODEC_VERSION: &str = "hcir-codec/1.0";
pub const STORAGE_VERSION: &str = "hcir-storage/1.0";
pub const CAPABILITY_ABI_VERSION: &str = "hcir-cap-abi/1.0";

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct SymbolId(pub [u8; 16]);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct RelationId(pub [u8; 16]);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct RoleId(pub [u8; 16]);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct EvidenceId(pub [u8; 16]);

/// Required epistemic distinction (G21).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ClaimKind {
    Observation,
    Measurement,
    Delta,
    Association,
    CausalHypothesis,
    Procedure,
    Prediction,
    Counterfactual,
    Instruction,
    Goal,
    Constraint,
    Uncertainty,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SupportEntry {
    pub version: u64,
    /// Fixed-point millionths `[0, 1_000_000]`. Zero represents a tombstone.
    pub weight_millionths: u32,
}

/// R20A-compliant support snapshot preserving independent sources alongside whole overrides.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SupportSnapshot {
    pub generation: u64,
    pub whole: Option<SupportEntry>,
    pub sources: BTreeMap<EvidenceId, SupportEntry>,
}

impl SupportSnapshot {
    /// Plan a whole-claim override without mutating `self` on rejection/replay.
    /// - Returns `Ok(None)` for an idempotent identical replay at the same version.
    /// - Returns `Err(KernelError::Conflict)` on conflicting weight at the same version or out-of-range weight.
    /// - Returns `Err(KernelError::StaleRevision)` if any existing version is newer than `proposed.version`.
    pub fn plan_whole_override(
        &self,
        proposed: SupportEntry,
    ) -> Result<Option<SupportSnapshot>, KernelError> {
        if proposed.weight_millionths > 1_000_000 {
            return Err(KernelError::Conflict);
        }
        if self
            .sources
            .values()
            .chain(self.whole.iter())
            .any(|x| x.version > proposed.version)
        {
            return Err(KernelError::StaleRevision);
        }
        if let Some(prior) = &self.whole {
            if prior.version == proposed.version {
                return if prior == &proposed {
                    Ok(None)
                } else {
                    Err(KernelError::Conflict)
                };
            }
        }
        let mut next = self.clone();
        next.generation = self
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        for src in next.sources.values_mut() {
            *src = SupportEntry {
                version: proposed.version,
                weight_millionths: 0,
            };
        }
        next.whole = Some(proposed);
        Ok(Some(next))
    }

    /// M04: Add or update an independent source entry under R20A version monotonicity.
    /// - Rejects invalid weight (`> 1_000_000`) with `Conflict`.
    /// - Rejects updates older than or equal to a whole-record override barrier with `StaleRevision`.
    /// - Rejects updates older than the existing source entry with `StaleRevision`.
    /// - Returns `Ok(None)` on identical replay without incrementing generation.
    /// - Rejects same-version conflicting weight with `Conflict`.
    pub fn add_source(
        &self,
        evidence: EvidenceId,
        entry: SupportEntry,
    ) -> Result<Option<SupportSnapshot>, KernelError> {
        if entry.weight_millionths > 1_000_000 {
            return Err(KernelError::Conflict);
        }
        if let Some(whole) = &self.whole {
            if entry.version <= whole.version {
                return Err(KernelError::StaleRevision);
            }
        }
        if let Some(existing) = self.sources.get(&evidence) {
            if entry.version < existing.version {
                return Err(KernelError::StaleRevision);
            }
            if entry.version == existing.version {
                return if existing == &entry {
                    Ok(None)
                } else {
                    Err(KernelError::Conflict)
                };
            }
        }
        let mut next = self.clone();
        next.generation = self
            .generation
            .checked_add(1)
            .ok_or(KernelError::Exhausted)?;
        next.sources.insert(evidence, entry);
        Ok(Some(next))
    }

    /// Maximum active independent source weight (ignoring tombstones).
    pub fn effective_support_millionths(&self) -> u32 {
        self.sources
            .values()
            .map(|e| e.weight_millionths)
            .filter(|&w| w > 0)
            .max()
            .unwrap_or_else(|| self.whole.as_ref().map_or(0, |w| w.weight_millionths))
    }
}

/// G22 · Truth maintenance distinguishing alternative proofs from cycles.
#[derive(Clone, Debug, Default)]
pub struct TruthMaintenance {
    /// Claims directly grounded by external observations/evidence.
    grounded_roots: BTreeSet<SymbolId>,
    /// Each claim has one or more alternative proofs; each proof is a set of required premises.
    proofs: BTreeMap<SymbolId, Vec<BTreeSet<SymbolId>>>,
}

impl TruthMaintenance {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn assert_root(&mut self, claim: SymbolId) {
        self.grounded_roots.insert(claim);
    }

    pub fn retract_root(&mut self, claim: SymbolId) {
        self.grounded_roots.remove(&claim);
    }

    pub fn add_proof(&mut self, conclusion: SymbolId, required_premises: BTreeSet<SymbolId>) {
        self.proofs
            .entry(conclusion)
            .or_default()
            .push(required_premises);
    }

    /// Compute the least fixed-point of claims with an acyclic grounding chain.
    /// A pure cycle with no external supporting premise is never established.
    pub fn supported_claims(&self) -> BTreeSet<SymbolId> {
        let mut supported = self.grounded_roots.clone();
        loop {
            let mut changed = false;
            for (conclusion, alt_proofs) in &self.proofs {
                if supported.contains(conclusion) {
                    continue;
                }
                if alt_proofs
                    .iter()
                    .any(|premises| !premises.is_empty() && premises.is_subset(&supported))
                {
                    supported.insert(*conclusion);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        supported
    }
}

/// G23 · Separately versioned interchange envelope with unknown-extension rules.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    pub schema_version: String,
    pub codec_version: String,
    pub storage_version: String,
    pub capability_abi_version: String,
    pub payload_json: String,
    /// Unknown optional extensions are preserved losslessly.
    pub optional_extensions: BTreeMap<String, String>,
    /// Unknown required features cause explicit rejection before import.
    pub required_features: BTreeSet<String>,
}

impl Envelope {
    pub fn new(payload_json: impl Into<String>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION.to_string(),
            codec_version: CODEC_VERSION.to_string(),
            storage_version: STORAGE_VERSION.to_string(),
            capability_abi_version: CAPABILITY_ABI_VERSION.to_string(),
            payload_json: payload_json.into(),
            optional_extensions: BTreeMap::new(),
            required_features: BTreeSet::new(),
        }
    }

    /// M06: Independently validate schema, codec, storage, capability ABI versions
    /// and all declared required features.
    pub fn validate(&self, supported_features: &BTreeSet<String>) -> Result<(), KernelError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(KernelError::UnsupportedSchema(self.schema_version.clone()));
        }
        if self.codec_version != CODEC_VERSION {
            return Err(KernelError::UnsupportedSchema(self.codec_version.clone()));
        }
        if self.storage_version != STORAGE_VERSION {
            return Err(KernelError::UnsupportedSchema(self.storage_version.clone()));
        }
        if self.capability_abi_version != CAPABILITY_ABI_VERSION {
            return Err(KernelError::UnsupportedSchema(
                self.capability_abi_version.clone(),
            ));
        }
        for feat in &self.required_features {
            if !supported_features.contains(feat) {
                return Err(KernelError::UnsupportedSchema(feat.clone()));
            }
        }
        Ok(())
    }
}

/// G24 · Deterministic replay receipt binding inputs, commit order, clock, and digest.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReplayReceipt {
    pub input_digest: String,
    pub commit_order: Vec<String>,
    pub logical_clock: u64,
    pub seed: u64,
    pub snapshot_hash: String,
}

impl ReplayReceipt {
    pub fn compute(
        events_in_commit_order: &[String],
        logical_clock: u64,
        seed: u64,
        snapshot_hash: impl Into<String>,
    ) -> Self {
        let mut h = blake3::Hasher::new();
        for ev in events_in_commit_order {
            h.update((ev.len() as u64).to_le_bytes().as_slice());
            h.update(ev.as_bytes());
        }
        h.update(logical_clock.to_le_bytes().as_slice());
        h.update(seed.to_le_bytes().as_slice());
        Self {
            input_digest: h.finalize().to_hex().to_string(),
            commit_order: events_in_commit_order.to_vec(),
            logical_clock,
            seed,
            snapshot_hash: snapshot_hash.into(),
        }
    }
}
