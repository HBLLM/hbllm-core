//! Layer-0 fuzzy logic profile ALUs (ADR 006).
//! Membership grades are strictly orthogonal to epistemic belief/confidence.

use serde::{Deserialize, Serialize};

/// Canonical fuzzy t-norm family.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TNorm {
    Godel,
    Product,
    Lukasiewicz,
}

/// Linguistic degree hedge modifiers (language-neutral mathematical transforms).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hedge {
    Slightly,
    Somewhat,
    Very,
    Extremely,
}

/// Clamp a finite grade into `[0.0, 1.0]`, returning `Err` on NaN/Inf.
pub fn validate_grade(g: f64) -> Result<f64, &'static str> {
    if !g.is_finite() {
        return Err("non-finite fuzzy grade");
    }
    Ok(g.clamp(0.0, 1.0))
}

/// Apply a linguistic hedge mathematically to a membership grade.
pub fn apply_hedge(grade: f64, hedge: Hedge) -> Result<f64, &'static str> {
    let g = validate_grade(grade)?;
    let out = match hedge {
        Hedge::Slightly => g.powf(0.5),
        Hedge::Somewhat => g.powf(0.75),
        Hedge::Very => g * g,
        Hedge::Extremely => g * g * g,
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
