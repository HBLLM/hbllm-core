//! Layer-0 fuzzy logic profile ALUs (ADR 006 Phase F0).
//! Membership grades are strictly orthogonal to epistemic belief/confidence.
//! Full pure-Rust parity with `hbllm/hcir/fuzzy.py` (zero Python/`skfuzzy`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Canonical fuzzy t-norm family (backwards-compatible shorthand for `FuzzyProfileId`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TNorm {
    Godel,
    Product,
    Lukasiewicz,
}

/// Negation semantics paired with a residuated lattice profile.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NegationMode {
    #[default]
    Standard,
    StrictGodel,
}

/// Linguistic degree hedge modifiers (language-neutral mathematical transforms).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hedge {
    Identity,
    Slightly,
    Somewhat,
    Very,
    Extremely,
    Intensify,
}

/// Dimensionless parametric membership kernel families.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MembershipKernelFamily {
    #[default]
    Gaussian,
    Trapezoidal,
    Sigmoid,
    MahalanobisRbf,
}

/// Dimensionless reference normalizers compliant with `priors.md`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceScaleKind {
    #[default]
    Raw,
    EntityExtent,
    NavigableDiameter,
    ClosingTtc,
    FeatureZscore,
}

/// Clamp a finite grade into `[0.0, 1.0]`, returning `0.0` for NaN (matching Python `_clamp01`).
pub fn clamp01(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else {
        value
    }
}

/// Clamp a finite grade into `[0.0, 1.0]`, returning `Err` on NaN/Inf.
pub fn validate_grade(g: f64) -> Result<f64, &'static str> {
    if !g.is_finite() {
        return Err("non-finite fuzzy grade");
    }
    Ok(g.clamp(0.0, 1.0))
}

/// Apply a monotonic linguistic hedge mathematically to a membership grade.
/// Matches `hbllm/hcir/fuzzy.py::apply_hedge` exactly (`Slightly`/`Somewhat` = `sqrt(mu)`).
pub fn apply_hedge(grade: f64, hedge: Hedge) -> Result<f64, &'static str> {
    let g = validate_grade(grade)?;
    let out = match hedge {
        Hedge::Identity => g,
        Hedge::Slightly | Hedge::Somewhat => g.sqrt(),
        Hedge::Very => g * g,
        Hedge::Extremely => g * g * g,
        Hedge::Intensify => {
            if g <= 0.5 {
                2.0 * g * g
            } else {
                1.0 - 2.0 * (1.0 - g) * (1.0 - g)
            }
        }
    };
    Ok(out.clamp(0.0, 1.0))
}

/// Fuzzy conjunction (`AND`) under the selected t-norm.
pub fn fuzzy_and(a: f64, b: f64, tnorm: TNorm) -> Result<f64, &'static str> {
    let x = validate_grade(a)?;
    let y = validate_grade(b)?;
    let out = match tnorm {
        TNorm::Godel => x.min(y),
        TNorm::Product => x * y,
        TNorm::Lukasiewicz => (x + y - 1.0).max(0.0),
    };
    Ok(out.clamp(0.0, 1.0))
}

/// Fuzzy disjunction (`OR`) dual to the selected t-norm.
pub fn fuzzy_or(a: f64, b: f64, tnorm: TNorm) -> Result<f64, &'static str> {
    let x = validate_grade(a)?;
    let y = validate_grade(b)?;
    let out = match tnorm {
        TNorm::Godel => x.max(y),
        TNorm::Product => x + y - x * y,
        TNorm::Lukasiewicz => (x + y).min(1.0),
    };
    Ok(out.clamp(0.0, 1.0))
}

/// Coherent residuated-lattice algebra tuple `(t-norm, t-conorm, negation, residuum)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FuzzyLogicProfile {
    pub profile_id: TNorm,
    pub negation_mode: NegationMode,
}

impl Default for FuzzyLogicProfile {
    fn default() -> Self {
        Self {
            profile_id: TNorm::Product,
            negation_mode: NegationMode::Standard,
        }
    }
}

impl FuzzyLogicProfile {
    pub fn new(profile_id: TNorm, negation_mode: NegationMode) -> Self {
        Self {
            profile_id,
            negation_mode,
        }
    }

    pub fn t_norm(&self, a: f64, b: f64) -> f64 {
        let (x, y) = (clamp01(a), clamp01(b));
        match self.profile_id {
            TNorm::Godel => x.min(y),
            TNorm::Product => x * y,
            TNorm::Lukasiewicz => (x + y - 1.0).max(0.0),
        }
    }

    pub fn t_norm_many(&self, values: impl IntoIterator<Item = f64>) -> f64 {
        let mut acc = 1.0;
        for v in values {
            acc = self.t_norm(acc, v);
            if acc <= 0.0 && self.profile_id != TNorm::Lukasiewicz {
                return 0.0;
            }
        }
        acc
    }

    pub fn t_conorm(&self, a: f64, b: f64) -> f64 {
        let (x, y) = (clamp01(a), clamp01(b));
        match self.profile_id {
            TNorm::Godel => x.max(y),
            TNorm::Product => clamp01(x + y - x * y),
            TNorm::Lukasiewicz => (x + y).min(1.0),
        }
    }

    pub fn t_conorm_many(&self, values: impl IntoIterator<Item = f64>) -> f64 {
        let mut acc = 0.0;
        for v in values {
            acc = self.t_conorm(acc, v);
            if acc >= 1.0 {
                return 1.0;
            }
        }
        acc
    }

    pub fn negate(&self, a: f64) -> f64 {
        let x = clamp01(a);
        match self.negation_mode {
            NegationMode::StrictGodel => {
                if x <= 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            NegationMode::Standard => 1.0 - x,
        }
    }

    /// Algebraic residuum `a => b` adjoint to this profile's t-norm.
    pub fn residuum(&self, a: f64, b: f64) -> f64 {
        let (x, y) = (clamp01(a), clamp01(b));
        match self.profile_id {
            TNorm::Godel => {
                if x <= y + 1e-12 {
                    1.0
                } else {
                    y
                }
            }
            TNorm::Product => {
                if x <= y + 1e-12 || x <= 0.0 {
                    1.0
                } else {
                    clamp01(y / x)
                }
            }
            TNorm::Lukasiewicz => (1.0 - x + y).min(1.0),
        }
    }

    /// Fuzzy equivalence `(a => b) AND (b => a)`.
    pub fn bi_residuum(&self, a: f64, b: f64) -> f64 {
        self.t_norm(self.residuum(a, b), self.residuum(b, a))
    }

    pub fn alpha_cut(&self, degree: f64, alpha: f64, strict: bool) -> bool {
        let d = clamp01(degree);
        let a = clamp01(alpha);
        if strict {
            d > a
        } else {
            d >= a
        }
    }
}

/// Graded concept or relation assertion strictly distinct from epistemic belief confidence.
/// Uses `#[serde(deny_unknown_fields)]` so JSON containing `"confidence"` fails deserialization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuzzyAssertion {
    pub assertion_id: String,
    pub subject_ref: String,
    #[serde(default)]
    pub target_ref: Option<String>,
    pub semantics: String,
    pub degree: f64,
    #[serde(default)]
    pub degree_interval: Option<(f64, f64)>,
    #[serde(default = "default_product_tnorm")]
    pub profile_id: TNorm,
    #[serde(default = "default_context_ref")]
    pub context_ref: String,
    pub model_id: String,
    #[serde(default = "default_model_version")]
    pub model_version: u64,
    #[serde(default)]
    pub evidence_refs: Vec<String>,
    #[serde(default)]
    pub snapshot_sequence: u64,
}

fn default_product_tnorm() -> TNorm {
    TNorm::Product
}
fn default_context_ref() -> String {
    "default".to_string()
}
fn default_model_version() -> u64 {
    1
}

impl FuzzyAssertion {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.degree.is_finite() || !(0.0..=1.0).contains(&self.degree) {
            return Err("degree must be finite in [0.0, 1.0]");
        }
        if self.model_version < 1 {
            return Err("model_version must be >= 1");
        }
        if let Some((lo, hi)) = self.degree_interval {
            if !lo.is_finite() || !hi.is_finite() {
                return Err("degree_interval bounds must be finite");
            }
            if lo > hi {
                return Err("degree_interval lower bound > upper bound");
            }
            if self.degree < lo - 1e-9 || self.degree > hi + 1e-9 {
                return Err("degree must lie inside degree_interval");
            }
        }
        Ok(())
    }
}

/// Polarity of a bipolar evidence observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BipolarPolarity {
    Support,
    Refute,
}

/// Single positive or refuting observation with correlation-cluster provenance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BipolarObservation {
    pub evidence_id: String,
    pub polarity: BipolarPolarity,
    pub strength: f64,
    pub source_weight: f64,
    pub dependency_group: String,
    pub source_channel_id: String,
    pub tracklet_epoch: i64,
    pub timestamp: f64,
}

/// Correlation-normalized bipolar support/refutation, ignorance, and paraconsistent conflict.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BipolarEvidenceState {
    pub support_mass: f64,
    pub refutation_mass: f64,
    pub support_share: f64,
    pub refutation_share: f64,
    pub ignorance: f64,
    pub conflict: f64,
    pub independent_support_clusters: usize,
    pub independent_refute_clusters: usize,
    pub profile_id: TNorm,
    pub ignorance_prior: f64,
    pub saturation_scale: f64,
}

/// Aggregate observations with Stage-1 within-cluster Gödel idempotence and Stage-2 bipolar scoring.
pub fn aggregate_bipolar_evidence(
    observations: &[BipolarObservation],
    profile_id: TNorm,
    ignorance_prior: f64,
    saturation_scale: f64,
    half_life_seconds: Option<f64>,
) -> Result<BipolarEvidenceState, &'static str> {
    if !ignorance_prior.is_finite() || ignorance_prior <= 0.0 {
        return Err("ignorance_prior must be finite and > 0");
    }
    if !saturation_scale.is_finite() || saturation_scale <= 0.0 {
        return Err("saturation_scale must be finite and > 0");
    }
    let profile = FuzzyLogicProfile::new(profile_id, NegationMode::Standard);
    let hl = half_life_seconds.filter(|v| v.is_finite() && *v > 0.0);

    type ClusterKey = (BipolarPolarity, String, String, i64);
    let mut clusters: BTreeMap<ClusterKey, Vec<&BipolarObservation>> = BTreeMap::new();
    for obs in observations {
        let key = (
            obs.polarity,
            obs.dependency_group.clone(),
            obs.source_channel_id.clone(),
            obs.tracklet_epoch,
        );
        clusters.entry(key).or_default().push(obs);
    }

    let mut ordered: Vec<(f64, ClusterKey, Vec<&BipolarObservation>)> = clusters
        .into_iter()
        .map(|(k, items)| {
            let min_ts = items
                .iter()
                .map(|o| o.timestamp)
                .fold(f64::INFINITY, f64::min);
            (min_ts, k, items)
        })
        .collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut last_channel_ts: BTreeMap<(BipolarPolarity, String), f64> = BTreeMap::new();
    let mut support_mass = 0.0;
    let mut refutation_mass = 0.0;
    let mut sup_clusters = 0usize;
    let mut ref_clusters = 0usize;

    for (_, (polarity, _, channel_id, _), items) in ordered {
        let cluster_strength = items
            .iter()
            .map(|o| clamp01(o.strength))
            .fold(0.0_f64, f64::max);
        let cluster_weight = items
            .iter()
            .map(|o| clamp01(o.source_weight))
            .fold(0.0_f64, f64::max);
        let cluster_ts = items
            .iter()
            .map(|o| o.timestamp)
            .fold(f64::NEG_INFINITY, f64::max);

        let mut novelty_factor = 1.0;
        if let Some(half_life) = hl {
            if cluster_ts > 0.0 {
                let ch_key = (polarity, channel_id);
                if let Some(&prev_ts) = last_channel_ts.get(&ch_key) {
                    let dt = (cluster_ts - prev_ts).max(0.0);
                    // Matches NoveltyPolicy.compute_temporal_novelty: 1 - 2^(-dt / half_life).
                    novelty_factor = clamp01(1.0 - 2.0_f64.powf(-dt / half_life));
                }
                last_channel_ts
                    .entry(ch_key)
                    .and_modify(|t| *t = t.max(cluster_ts))
                    .or_insert(cluster_ts);
            }
        }

        let contrib = cluster_weight * cluster_strength * novelty_factor;
        match polarity {
            BipolarPolarity::Support => {
                support_mass += contrib;
                sup_clusters += 1;
            }
            BipolarPolarity::Refute => {
                refutation_mass += contrib;
                ref_clusters += 1;
            }
        }
    }

    let denom = support_mass + refutation_mass + ignorance_prior;
    let support_share = clamp01(support_mass / denom);
    let refutation_share = clamp01(refutation_mass / denom);
    let ignorance = clamp01(ignorance_prior / denom);
    let sat_s = clamp01(1.0 - (-support_mass / saturation_scale).exp());
    let sat_r = clamp01(1.0 - (-refutation_mass / saturation_scale).exp());
    let conflict = profile.t_norm(sat_s, sat_r);

    Ok(BipolarEvidenceState {
        support_mass,
        refutation_mass,
        support_share,
        refutation_share,
        ignorance,
        conflict,
        independent_support_clusters: sup_clusters,
        independent_refute_clusters: ref_clusters,
        profile_id,
        ignorance_prior,
        saturation_scale,
    })
}

/// Convert raw physical/feature measurements into a dimensionless quantity per `priors.md`.
pub fn normalize_by_reference_scale(
    raw_value: f64,
    scale_kind: ReferenceScaleKind,
    ctx: &BTreeMap<String, f64>,
) -> f64 {
    let eps = ctx.get("epsilon").copied().unwrap_or(1e-6).max(1e-9);
    match scale_kind {
        ReferenceScaleKind::Raw => raw_value,
        ReferenceScaleKind::EntityExtent => {
            let l_sub = ctx.get("subject_extent").copied().unwrap_or(0.5).max(0.0);
            let l_obj = ctx.get("object_extent").copied().unwrap_or(0.5).max(0.0);
            let r = ctx
                .get("reference_extent")
                .copied()
                .unwrap_or(l_sub + l_obj)
                .max(eps);
            raw_value / r
        }
        ReferenceScaleKind::NavigableDiameter => {
            let diam = ctx
                .get("navigable_diameter")
                .copied()
                .unwrap_or(1.0)
                .max(eps);
            raw_value / diam
        }
        ReferenceScaleKind::ClosingTtc => {
            let speed = ctx.get("closing_speed").copied().unwrap_or(0.0);
            if speed <= eps {
                if raw_value > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                }
            } else {
                raw_value.max(0.0) / speed
            }
        }
        ReferenceScaleKind::FeatureZscore => {
            let mean = ctx.get("mean").copied().unwrap_or(0.0);
            let std = ctx.get("std").copied().unwrap_or(1.0).max(eps);
            (raw_value - mean).abs() / std
        }
    }
}

/// Evaluate a dimensionless membership kernel at scalar `x`.
pub fn evaluate_membership_kernel(
    x: f64,
    kernel_family: MembershipKernelFamily,
    params: &BTreeMap<String, f64>,
) -> Result<f64, &'static str> {
    if x.is_nan() {
        return Ok(0.0);
    }
    match kernel_family {
        MembershipKernelFamily::Gaussian => {
            if x.is_infinite() {
                return Ok(0.0);
            }
            let center = params.get("center").copied().unwrap_or(0.0);
            let sigma = params.get("sigma").copied().unwrap_or(1.0).max(1e-6);
            let z = (x - center) / sigma;
            Ok(clamp01((-0.5 * z * z).exp()))
        }
        MembershipKernelFamily::MahalanobisRbf => {
            if x.is_infinite() {
                return Ok(0.0);
            }
            let sigma = params.get("sigma").copied().unwrap_or(1.0).max(1e-6);
            let z = x / sigma;
            Ok(clamp01((-0.5 * z * z).exp()))
        }
        MembershipKernelFamily::Trapezoidal => {
            let a = params.get("a").copied().unwrap_or(0.0);
            let b = params.get("b").copied().unwrap_or(a);
            let c = params.get("c").copied().unwrap_or(b);
            let d = params.get("d").copied().unwrap_or(c);
            if !(a <= b && b <= c && c <= d) {
                return Err("Trapezoidal parameters must satisfy a <= b <= c <= d");
            }
            if x.is_infinite() || x < a || x > d {
                return Ok(0.0);
            }
            if b <= x && x <= c {
                return Ok(1.0);
            }
            if x < b {
                return Ok(if b <= a + 1e-12 {
                    1.0
                } else {
                    clamp01((x - a) / (b - a))
                });
            }
            Ok(if d <= c + 1e-12 {
                1.0
            } else {
                clamp01((d - x) / (d - c))
            })
        }
        MembershipKernelFamily::Sigmoid => {
            let slope = params.get("slope").copied().unwrap_or(1.0);
            let midpoint = params.get("midpoint").copied().unwrap_or(0.0);
            if x.is_infinite() {
                let eff = if x > 0.0 { slope } else { -slope };
                return Ok(if eff > 0.0 {
                    1.0
                } else if eff < 0.0 {
                    0.0
                } else {
                    0.5
                });
            }
            let arg = (-slope * (x - midpoint)).clamp(-60.0, 60.0);
            Ok(clamp01(1.0 / (1.0 + arg.exp())))
        }
    }
}

/// Evaluate a membership kernel over a slice of inputs.
pub fn evaluate_membership_kernel_batch(
    xs: &[f64],
    kernel_family: MembershipKernelFamily,
    params: &BTreeMap<String, f64>,
) -> Result<Vec<f64>, &'static str> {
    xs.iter()
        .map(|&x| evaluate_membership_kernel(x, kernel_family, params))
        .collect()
}

/// Immutable, versioned adaptive membership model (ADR 006 §4.4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveMembershipModel {
    pub model_id: String,
    pub target_id: String,
    pub contextual_scope: String,
    pub kernel_family: MembershipKernelFamily,
    pub reference_scale_kind: ReferenceScaleKind,
    pub learned_parameters: BTreeMap<String, f64>,
    pub sample_count: u64,
    pub version: u64,
    pub parent_version: Option<u64>,
    pub parent_hash: Option<String>,
    pub version_snapshots: BTreeMap<u64, BTreeMap<String, f64>>,
}

impl AdaptiveMembershipModel {
    pub fn content_hash(&self) -> String {
        let canonical = serde_json::json!({
            "model_id": self.model_id,
            "target_id": self.target_id,
            "contextual_scope": self.contextual_scope,
            "kernel_family": self.kernel_family,
            "reference_scale_kind": self.reference_scale_kind,
            "learned_parameters": self.learned_parameters,
            "sample_count": self.sample_count,
            "version": self.version,
            "parent_version": self.parent_version,
            "parent_hash": self.parent_hash,
        });
        let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
        blake3::hash(&bytes).to_hex()[..16].to_string()
    }

    pub fn evaluate(
        &self,
        raw_value: f64,
        scale_context: &BTreeMap<String, f64>,
    ) -> Result<f64, &'static str> {
        let scaled =
            normalize_by_reference_scale(raw_value, self.reference_scale_kind, scale_context);
        evaluate_membership_kernel(scaled, self.kernel_family, &self.learned_parameters)
    }

    /// Evaluate a specific historical snapshot version without mutating current state.
    pub fn evaluate_version(
        &self,
        version: u64,
        raw_value: f64,
        scale_context: &BTreeMap<String, f64>,
    ) -> Result<f64, &'static str> {
        let params = if let Some(snap) = self.version_snapshots.get(&version) {
            snap
        } else if version == self.version {
            &self.learned_parameters
        } else {
            return Err("snapshot version not found");
        };
        let scaled =
            normalize_by_reference_scale(raw_value, self.reference_scale_kind, scale_context);
        evaluate_membership_kernel(scaled, self.kernel_family, params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_assertion(
        &self,
        assertion_id: String,
        subject_ref: String,
        target_ref: Option<String>,
        raw_value: f64,
        semantics: String,
        scale_context: &BTreeMap<String, f64>,
        profile_id: TNorm,
        snapshot_sequence: u64,
    ) -> Result<FuzzyAssertion, &'static str> {
        let degree = self.evaluate(raw_value, scale_context)?;
        let a = FuzzyAssertion {
            assertion_id,
            subject_ref,
            target_ref,
            semantics,
            degree,
            degree_interval: None,
            profile_id,
            context_ref: self.contextual_scope.clone(),
            model_id: self.model_id.clone(),
            model_version: self.version,
            evidence_refs: Vec::new(),
            snapshot_sequence,
        };
        a.validate()?;
        Ok(a)
    }

    /// Evolve to version `v + 1` immutably, preserving historical snapshot params.
    pub fn evolve(
        &self,
        new_parameters: BTreeMap<String, f64>,
        sample_delta: u64,
    ) -> AdaptiveMembershipModel {
        let mut snaps = self.version_snapshots.clone();
        snaps
            .entry(self.version)
            .or_insert_with(|| self.learned_parameters.clone());
        let next_ver = self.version + 1;
        snaps.insert(next_ver, new_parameters.clone());
        AdaptiveMembershipModel {
            model_id: self.model_id.clone(),
            target_id: self.target_id.clone(),
            contextual_scope: self.contextual_scope.clone(),
            kernel_family: self.kernel_family,
            reference_scale_kind: self.reference_scale_kind,
            learned_parameters: new_parameters,
            sample_count: self.sample_count + sample_delta,
            version: next_ver,
            parent_version: Some(self.version),
            parent_hash: Some(self.content_hash()),
            version_snapshots: snaps,
        }
    }
}

/// Serializable homoiconic fuzzy evaluation tree evaluated under a [`FuzzyLogicProfile`].
///
/// Distinct from the canonical wire/S-expression AST `hbllm_hcir_codec::FuzzyExpr`
/// (which converts losslessly into [`FuzzyEvalExpr`] via `From<&hbllm_hcir_codec::FuzzyExpr>`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuzzyEvalExpr {
    pub op: String,
    #[serde(default)]
    pub args: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub children: Vec<FuzzyEvalExpr>,
}

impl From<&hbllm_hcir_codec::FuzzyExpr> for FuzzyEvalExpr {
    fn from(expr: &hbllm_hcir_codec::FuzzyExpr) -> Self {
        use hbllm_hcir_codec::FuzzyExpr as IrFuzzy;
        match expr {
            IrFuzzy::Literal { degree } => Self {
                op: "const".to_string(),
                args: BTreeMap::from([("value".to_string(), serde_json::json!(degree))]),
                children: Vec::new(),
            },
            IrFuzzy::Atom { name } => Self {
                op: "var".to_string(),
                args: BTreeMap::from([("name".to_string(), serde_json::json!(name))]),
                children: Vec::new(),
            },
            IrFuzzy::Not { arg } => Self {
                op: "not".to_string(),
                args: BTreeMap::new(),
                children: vec![Self::from(arg.as_ref())],
            },
            IrFuzzy::And { args } => Self {
                op: "and".to_string(),
                args: BTreeMap::new(),
                children: args.iter().map(Self::from).collect(),
            },
            IrFuzzy::Or { args } => Self {
                op: "or".to_string(),
                args: BTreeMap::new(),
                children: args.iter().map(Self::from).collect(),
            },
            IrFuzzy::Hedge { hedge, arg } => Self {
                op: "hedge".to_string(),
                args: BTreeMap::from([("hedge".to_string(), serde_json::json!(hedge))]),
                children: vec![Self::from(arg.as_ref())],
            },
        }
    }
}

impl FuzzyEvalExpr {
    pub fn evaluate(
        &self,
        bindings: &BTreeMap<String, f64>,
        profile: &FuzzyLogicProfile,
    ) -> Result<f64, &'static str> {
        match self.op.as_str() {
            "const" => Ok(clamp01(
                self.args
                    .get("value")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            )),
            "var" => {
                let name = self
                    .args
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or("FuzzyExpr 'var' requires args.name")?;
                let default = self
                    .args
                    .get("default")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                Ok(clamp01(bindings.get(name).copied().unwrap_or(default)))
            }
            "and" => {
                let mut vals = Vec::with_capacity(self.children.len());
                for c in &self.children {
                    vals.push(c.evaluate(bindings, profile)?);
                }
                Ok(profile.t_norm_many(vals))
            }
            "or" => {
                let mut vals = Vec::with_capacity(self.children.len());
                for c in &self.children {
                    vals.push(c.evaluate(bindings, profile)?);
                }
                Ok(profile.t_conorm_many(vals))
            }
            "not" => {
                let Some(c) = self.children.first() else {
                    return Ok(1.0);
                };
                Ok(profile.negate(c.evaluate(bindings, profile)?))
            }
            "implies" => {
                if self.children.len() < 2 {
                    return Err("FuzzyExpr 'implies' requires 2 children");
                }
                let a = self.children[0].evaluate(bindings, profile)?;
                let b = self.children[1].evaluate(bindings, profile)?;
                Ok(profile.residuum(a, b))
            }
            "equiv" => {
                if self.children.len() < 2 {
                    return Err("FuzzyExpr 'equiv' requires 2 children");
                }
                let a = self.children[0].evaluate(bindings, profile)?;
                let b = self.children[1].evaluate(bindings, profile)?;
                Ok(profile.bi_residuum(a, b))
            }
            "hedge" => {
                let Some(c) = self.children.first() else {
                    return Err("FuzzyExpr 'hedge' requires 1 child");
                };
                let deg = c.evaluate(bindings, profile)?;
                let hedge_str = self
                    .args
                    .get("hedge")
                    .and_then(|v| v.as_str())
                    .unwrap_or("identity");
                let h = match hedge_str {
                    "identity" => Hedge::Identity,
                    "very" => Hedge::Very,
                    "extremely" => Hedge::Extremely,
                    "somewhat" => Hedge::Somewhat,
                    "slightly" => Hedge::Slightly,
                    "intensify" => Hedge::Intensify,
                    _ => return Err("unsupported FuzzyExpr hedge"),
                };
                apply_hedge(deg, h)
            }
            "alpha_cut" => {
                let Some(c) = self.children.first() else {
                    return Err("FuzzyExpr 'alpha_cut' requires 1 child");
                };
                let deg = c.evaluate(bindings, profile)?;
                let alpha = self
                    .args
                    .get("alpha")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5);
                let strict = self
                    .args
                    .get("strict")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                Ok(if profile.alpha_cut(deg, alpha, strict) {
                    1.0
                } else {
                    0.0
                })
            }
            "membership" => {
                let raw = match self.args.get("value").and_then(|v| v.as_f64()) {
                    Some(v) => v,
                    None => {
                        let var_name = self.args.get("var").and_then(|v| v.as_str());
                        var_name
                            .and_then(|k| bindings.get(k).copied())
                            .unwrap_or(0.0)
                    }
                };
                let fam = match self
                    .args
                    .get("kernel_family")
                    .and_then(|v| v.as_str())
                    .unwrap_or("gaussian")
                {
                    "gaussian" => MembershipKernelFamily::Gaussian,
                    "trapezoidal" => MembershipKernelFamily::Trapezoidal,
                    "sigmoid" => MembershipKernelFamily::Sigmoid,
                    "mahalanobis_rbf" => MembershipKernelFamily::MahalanobisRbf,
                    _ => return Err("unsupported kernel_family"),
                };
                let mut params = BTreeMap::new();
                if let Some(obj) = self.args.get("parameters").and_then(|v| v.as_object()) {
                    for (k, v) in obj {
                        if let Some(f) = v.as_f64() {
                            params.insert(k.clone(), f);
                        }
                    }
                }
                evaluate_membership_kernel(raw, fam, &params)
            }
            _ => Err("unsupported FuzzyExpr op"),
        }
    }
}

/// Declarative rule governing whether and how two graded relations compose (ADR 006 §4.5).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationCompositionRule {
    pub first_relation: String,
    pub second_relation: String,
    pub composed_relation: Option<String>,
    pub geometric_guard: String,
    pub max_scale_ratio: Option<f64>,
    pub contextual_scope: String,
    pub composition_operator: String,
    pub attenuation_factor: f64,
}

/// Deterministic outcome of composing two graded relations under [`RelationCompositionPolicy`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationCompositionResult {
    pub allowed: bool,
    pub composed_relation: Option<String>,
    pub degree: f64,
    pub reason: String,
    pub rule_matched: bool,
}

/// Declarative, context- and scale-guarded spatial/relational composition policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelationCompositionPolicy {
    pub policy_id: String,
    pub rules: Vec<RelationCompositionRule>,
}

impl RelationCompositionPolicy {
    pub fn resolve_rule(
        &self,
        first_relation: &str,
        second_relation: &str,
        contextual_scope: &str,
    ) -> Option<&RelationCompositionRule> {
        let r1 = first_relation.trim().to_ascii_lowercase();
        let r2 = second_relation.trim().to_ascii_lowercase();
        let ctx = contextual_scope.trim().to_ascii_lowercase();
        let mut wildcard = None;
        for rule in &self.rules {
            if rule.first_relation.trim().to_ascii_lowercase() != r1
                || rule.second_relation.trim().to_ascii_lowercase() != r2
            {
                continue;
            }
            let r_ctx = rule.contextual_scope.trim().to_ascii_lowercase();
            if r_ctx == ctx {
                return Some(rule);
            }
            if r_ctx == "*" && wildcard.is_none() {
                wildcard = Some(rule);
            }
        }
        wildcard
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compose(
        &self,
        first_relation: &str,
        second_relation: &str,
        degree_ab: f64,
        degree_bc: f64,
        contextual_scope: &str,
        geometry_context: &BTreeMap<String, f64>,
        same_axis_aligned: Option<bool>,
    ) -> RelationCompositionResult {
        let Some(rule) = self.resolve_rule(first_relation, second_relation, contextual_scope)
        else {
            return RelationCompositionResult {
                allowed: false,
                composed_relation: None,
                degree: 0.0,
                reason: format!("No composition rule for {first_relation} o {second_relation}"),
                rule_matched: false,
            };
        };
        let Some(composed) = rule.composed_relation.as_deref() else {
            return RelationCompositionResult {
                allowed: false,
                composed_relation: None,
                degree: 0.0,
                reason: format!(
                    "Composition {first_relation} o {second_relation} explicitly forbidden"
                ),
                rule_matched: true,
            };
        };

        let mut slack = 1.0;
        match rule.geometric_guard.as_str() {
            "directional_alignment" => {
                if same_axis_aligned == Some(false) {
                    return RelationCompositionResult {
                        allowed: false,
                        composed_relation: None,
                        degree: 0.0,
                        reason: "Directional axis alignment guard failed".to_string(),
                        rule_matched: true,
                    };
                }
            }
            "triangle_inequality_bound" => {
                if let Some(max_r) = rule.max_scale_ratio {
                    let diam_b = geometry_context
                        .get("intermediate_diameter")
                        .copied()
                        .unwrap_or(0.0);
                    let ref_c = geometry_context
                        .get("reference_scale")
                        .copied()
                        .unwrap_or(1.0)
                        .max(1e-9);
                    let ratio = diam_b / ref_c;
                    if ratio > max_r {
                        return RelationCompositionResult {
                            allowed: false,
                            composed_relation: None,
                            degree: 0.0,
                            reason: format!(
                                "Scale ratio diam(B)/L_ref(C)={ratio:.3} exceeds max_scale_ratio={max_r:.3}"
                            ),
                            rule_matched: true,
                        };
                    }
                    slack = (1.0 - ratio / (max_r * 2.0).max(1e-9)).max(0.0);
                }
            }
            "extent_bounded" => {
                if let Some(max_r) = rule.max_scale_ratio {
                    let diam_b = geometry_context
                        .get("intermediate_diameter")
                        .copied()
                        .unwrap_or(1.0)
                        .max(1e-9);
                    let diam_c = geometry_context
                        .get("target_diameter")
                        .copied()
                        .unwrap_or(diam_b);
                    let ratio = diam_c / diam_b;
                    if ratio > max_r {
                        return RelationCompositionResult {
                            allowed: false,
                            composed_relation: None,
                            degree: 0.0,
                            reason: format!(
                                "Container scale diam(C)/diam(B)={ratio:.3} exceeds max_scale_ratio={max_r:.3}"
                            ),
                            rule_matched: true,
                        };
                    }
                }
            }
            _ => {}
        }

        let (d1, d2) = (clamp01(degree_ab), clamp01(degree_bc));
        let raw = match rule.composition_operator.as_str() {
            "godel" => d1.min(d2),
            "lukasiewicz" => (d1 + d2 - 1.0).max(0.0),
            "attenuated_product" => d1 * d2 * rule.attenuation_factor * slack,
            _ => d1 * d2,
        };
        RelationCompositionResult {
            allowed: true,
            composed_relation: Some(composed.to_string()),
            degree: clamp01(raw),
            reason: format!(
                "Composed via {} ({})",
                rule.composition_operator, rule.geometric_guard
            ),
            rule_matched: true,
        }
    }

    /// Canonical ADR 006 §4.5 spatial relation composition policy (no Sorites chains).
    pub fn default_spatial_policy() -> Self {
        let mk = |r1: &str,
                  r2: &str,
                  out: Option<&str>,
                  guard: &str,
                  max_r: Option<f64>,
                  op: &str,
                  att: f64| RelationCompositionRule {
            first_relation: r1.to_string(),
            second_relation: r2.to_string(),
            composed_relation: out.map(str::to_string),
            geometric_guard: guard.to_string(),
            max_scale_ratio: max_r,
            contextual_scope: "*".to_string(),
            composition_operator: op.to_string(),
            attenuation_factor: att,
        };
        Self {
            policy_id: "default_spatial_policy".to_string(),
            rules: vec![
                mk(
                    "inside",
                    "inside",
                    Some("inside"),
                    "topological_closure",
                    None,
                    "godel",
                    1.0,
                ),
                mk(
                    "contains",
                    "contains",
                    Some("contains"),
                    "topological_closure",
                    None,
                    "godel",
                    1.0,
                ),
                mk(
                    "above",
                    "above",
                    Some("above"),
                    "directional_alignment",
                    None,
                    "product",
                    1.0,
                ),
                mk(
                    "below",
                    "below",
                    Some("below"),
                    "directional_alignment",
                    None,
                    "product",
                    1.0,
                ),
                mk(
                    "left_of",
                    "left_of",
                    Some("left_of"),
                    "directional_alignment",
                    None,
                    "product",
                    1.0,
                ),
                mk(
                    "right_of",
                    "right_of",
                    Some("right_of"),
                    "directional_alignment",
                    None,
                    "product",
                    1.0,
                ),
                mk(
                    "inside",
                    "near",
                    Some("near"),
                    "triangle_inequality_bound",
                    Some(0.5),
                    "attenuated_product",
                    0.90,
                ),
                mk(
                    "near",
                    "inside",
                    None,
                    "extent_bounded",
                    Some(1.5),
                    "attenuated_product",
                    1.0,
                ),
                mk("near", "near", None, "none", None, "product", 1.0),
                mk("far", "far", None, "none", None, "product", 1.0),
            ],
        }
    }
}
