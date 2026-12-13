//! Domain-independent Layer-0 Quantitative Normalization & Interval ALU.
//!
//! Converts physical, temporal, and computing quantities into canonical SI / binary
//! units and checks interval/tolerance compatibility deterministically.

use std::collections::{HashMap, HashSet};

/// Normalize `(value, unit)` into `(canonical_value, canonical_unit)`.
///
/// Returns `None` if `value` is non-finite or `unit` is unrecognized.
pub fn normalize_quantity(value: f64, unit: &str) -> Option<(f64, String)> {
    if !value.is_finite() {
        return None;
    }
    let u = unit.trim().to_ascii_lowercase();
    match u.as_str() {
        // Length -> meters ("m")
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => {
            Some((value * 0.001, "m".to_string()))
        }
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => {
            Some((value * 0.01, "m".to_string()))
        }
        "m" | "meter" | "meters" | "metre" | "metres" => Some((value, "m".to_string())),
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => {
            Some((value * 1000.0, "m".to_string()))
        }
        "in" | "inch" | "inches" => Some((value * 0.0254, "m".to_string())),
        "ft" | "foot" | "feet" => Some((value * 0.3048, "m".to_string())),

        // Pressure / Stress -> Pascals ("pa")
        "pa" | "pascal" | "pascals" => Some((value, "pa".to_string())),
        "kpa" => Some((value * 1_000.0, "pa".to_string())),
        "mpa" => Some((value * 1_000_000.0, "pa".to_string())),
        "gpa" => Some((value * 1_000_000_000.0, "pa".to_string())),
        "psi" => Some((value * 6894.757293168361, "pa".to_string())),
        "ksi" => Some((value * 6_894_757.293168361, "pa".to_string())),
        "bar" => Some((value * 100_000.0, "pa".to_string())),

        // Mass -> kilograms ("kg")
        "mg" => Some((value * 1e-6, "kg".to_string())),
        "g" | "gram" | "grams" => Some((value * 0.001, "kg".to_string())),
        "kg" | "kilogram" | "kilograms" => Some((value, "kg".to_string())),
        "t" | "tonne" | "tonnes" => Some((value * 1000.0, "kg".to_string())),
        "lb" | "lbs" | "pound" | "pounds" => Some((value * 0.45359237, "kg".to_string())),
        "oz" | "ounce" | "ounces" => Some((value * 0.028349523125, "kg".to_string())),

        // Duration -> seconds ("s")
        "ms" | "millisecond" | "milliseconds" => Some((value * 0.001, "s".to_string())),
        "s" | "sec" | "secs" | "second" | "seconds" => Some((value, "s".to_string())),
        "min" | "mins" | "minute" | "minutes" => Some((value * 60.0, "s".to_string())),
        "h" | "hr" | "hrs" | "hour" | "hours" => Some((value * 3600.0, "s".to_string())),
        "d" | "day" | "days" => Some((value * 86400.0, "s".to_string())),
        "wk" | "wks" | "week" | "weeks" => Some((value * 604800.0, "s".to_string())),

        // Data size -> bytes ("B", IEC 1024-base)
        "b" | "byte" | "bytes" => Some((value, "B".to_string())),
        "kb" | "kib" => Some((value * 1024.0, "B".to_string())),
        "mb" | "mib" => Some((value * 1024.0 * 1024.0, "B".to_string())),
        "gb" | "gib" => Some((value * 1024.0 * 1024.0 * 1024.0, "B".to_string())),
        "tb" | "tib" => Some((value * 1024.0 * 1024.0 * 1024.0 * 1024.0, "B".to_string())),

        // Rate -> Hz ("rate_hz")
        "req/s" | "rps" | "ops/s" | "hz" => Some((value, "rate_hz".to_string())),

        // Temperature -> Kelvin ("K")
        "k" | "kelvin" => Some((value, "K".to_string())),
        "c" | "°c" | "celsius" => Some((value + 273.15, "K".to_string())),
        "f" | "°f" | "fahrenheit" => {
            Some(((value - 32.0) * (5.0 / 9.0) + 273.15, "K".to_string()))
        }

        // Thermal resistance ("r_value") & dimensionless percentage ("ratio")
        "r_value" | "r-value" => Some((value, "r_value".to_string())),
        "%" | "percent" | "pct" => Some((value * 0.01, "ratio".to_string())),

        _ => None,
    }
}

/// Return true when *unit_a* and *unit_b* normalize into the same canonical dimension.
pub fn dimensions_compatible(unit_a: &str, unit_b: &str) -> bool {
    match (
        normalize_quantity(1.0, unit_a),
        normalize_quantity(1.0, unit_b),
    ) {
        (Some((_, ca)), Some((_, cb))) => ca == cb,
        _ => false,
    }
}

fn approx_equal(a: f64, b: f64, rel_tol: f64, abs_tol: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1e-12);
    let bound = abs_tol.max(0.0).max(rel_tol.max(1e-12) * scale);
    (a - b).abs() <= bound
}

/// Evaluate whether two normalized quantitative constraints `(op, lo, hi)` are compatible.
///
/// Operators: `"eq"`, `"gte"`, `"lte"`, `"gt"`, `"lt"`, `"range"`, `"tolerance"`.
///
/// Exact mathematical comparison is the default (`rel_tol = 1e-6, abs_tol = 0.0`);
/// domain-specific acceptance tolerances are passed explicitly by callers/plugins.
#[allow(clippy::too_many_arguments)]
pub fn intervals_compatible(
    op_a: &str,
    lo_a: f64,
    hi_a: f64,
    op_b: &str,
    lo_b: f64,
    hi_b: f64,
    rel_tol: f64,
    abs_tol: f64,
) -> bool {
    if !lo_a.is_finite() || !hi_a.is_finite() || !lo_b.is_finite() || !hi_b.is_finite() {
        return false;
    }
    let oa = op_a.trim().to_ascii_lowercase();
    let ob = op_b.trim().to_ascii_lowercase();
    let (a_lo, a_hi) = if lo_a <= hi_a {
        (lo_a, hi_a)
    } else {
        (hi_a, lo_a)
    };
    let (b_lo, b_hi) = if lo_b <= hi_b {
        (lo_b, hi_b)
    } else {
        (hi_b, lo_b)
    };
    let r_tol = rel_tol.max(1e-12);
    let a_tol = abs_tol.max(0.0);

    match (oa.as_str(), ob.as_str()) {
        ("eq", "eq") => approx_equal(a_lo, b_lo, r_tol, a_tol),
        ("gte" | "gt", "gte" | "gt") => approx_equal(a_lo, b_lo, r_tol, a_tol),
        ("lte" | "lt", "lte" | "lt") => approx_equal(a_hi, b_hi, r_tol, a_tol),

        ("gte" | "gt", "lte" | "lt") => {
            a_lo <= b_hi && approx_equal(a_lo, b_hi, r_tol, a_tol) && oa == "gte" && ob == "lte"
        }
        ("lte" | "lt", "gte" | "gt") => {
            b_lo <= a_hi && approx_equal(b_lo, a_hi, r_tol, a_tol) && ob == "gte" && oa == "lte"
        }

        ("gte", "eq" | "range" | "tolerance") => {
            if ob == "eq" {
                approx_equal(a_lo, b_lo, r_tol, a_tol)
            } else {
                b_hi >= a_lo || approx_equal(b_hi, a_lo, r_tol, a_tol)
            }
        }
        ("eq" | "range" | "tolerance", "gte") => {
            if oa == "eq" {
                approx_equal(b_lo, a_lo, r_tol, a_tol)
            } else {
                a_hi >= b_lo || approx_equal(a_hi, b_lo, r_tol, a_tol)
            }
        }
        ("gt", "eq" | "range" | "tolerance") => b_hi > a_lo,
        ("eq" | "range" | "tolerance", "gt") => a_hi > b_lo,

        ("lte", "eq" | "range" | "tolerance") => {
            if ob == "eq" {
                approx_equal(a_hi, b_hi, r_tol, a_tol)
            } else {
                b_lo <= a_hi || approx_equal(b_lo, a_hi, r_tol, a_tol)
            }
        }
        ("eq" | "range" | "tolerance", "lte") => {
            if oa == "eq" {
                approx_equal(b_hi, a_hi, r_tol, a_tol)
            } else {
                a_lo <= b_hi || approx_equal(a_lo, b_hi, r_tol, a_tol)
            }
        }
        ("lt", "eq" | "range" | "tolerance") => b_lo < a_hi,
        ("eq" | "range" | "tolerance", "lt") => a_lo < b_hi,

        // range / tolerance / eq overlap
        _ => {
            let max_lo = a_lo.max(b_lo);
            let min_hi = a_hi.min(b_hi);
            max_lo <= min_hi || approx_equal(max_lo, min_hi, r_tol, a_tol)
        }
    }
}

/// Find all ordered claim index pairs `(i, j)` (`i < j`) sharing at least `min_shared_tokens`
/// whose quantitative intervals are incompatible under `(rel_tol, abs_tol)`.
pub fn find_incompatible_claim_pairs(
    operators: &[String],
    lows: &[f64],
    highs: &[f64],
    token_sets: &[Vec<String>],
    rel_tol: f64,
    abs_tol: f64,
    min_shared_tokens: usize,
) -> Vec<(usize, usize)> {
    let n = operators
        .len()
        .min(lows.len())
        .min(highs.len())
        .min(token_sets.len());
    if n < 2 {
        return Vec::new();
    }

    if min_shared_tokens == 0 {
        let mut out = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if !intervals_compatible(
                    &operators[i],
                    lows[i],
                    highs[i],
                    &operators[j],
                    lows[j],
                    highs[j],
                    rel_tol,
                    abs_tol,
                ) {
                    out.push((i, j));
                }
            }
        }
        return out;
    }

    let mut tok_to_id: HashMap<&str, usize> = HashMap::new();
    let mut postings: Vec<Vec<usize>> = Vec::new();
    let mut claim_toks: Vec<Vec<usize>> = Vec::with_capacity(n);

    for (i, raw_toks) in token_sets.iter().take(n).enumerate() {
        let mut seen_for_claim: HashSet<usize> = HashSet::with_capacity(raw_toks.len());
        let mut ids: Vec<usize> = Vec::with_capacity(raw_toks.len());
        for raw in raw_toks {
            let tid = match tok_to_id.get(raw.as_str()) {
                Some(&existing) => existing,
                None => {
                    let next_id = postings.len();
                    tok_to_id.insert(raw.as_str(), next_id);
                    postings.push(Vec::new());
                    next_id
                }
            };
            if seen_for_claim.insert(tid) {
                ids.push(tid);
                postings[tid].push(i);
            }
        }
        claim_toks.push(ids);
    }

    let mut counts: Vec<usize> = vec![0; n];
    let mut touched: Vec<usize> = Vec::new();
    let mut candidates: Vec<usize> = Vec::new();
    let mut out: Vec<(usize, usize)> = Vec::new();

    for i in 0..n {
        touched.clear();
        candidates.clear();
        for &tid in &claim_toks[i] {
            for &j in &postings[tid] {
                if j <= i {
                    continue;
                }
                if counts[j] == 0 {
                    touched.push(j);
                }
                counts[j] += 1;
                if counts[j] == min_shared_tokens {
                    candidates.push(j);
                }
            }
        }
        candidates.sort_unstable();
        for &j in &candidates {
            if !intervals_compatible(
                &operators[i],
                lows[i],
                highs[i],
                &operators[j],
                lows[j],
                highs[j],
                rel_tol,
                abs_tol,
            ) {
                out.push((i, j));
            }
        }
        for &idx in &touched {
            counts[idx] = 0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unit_conversions() {
        assert!(dimensions_compatible("mm", "ft"));
        assert!(!dimensions_compatible("mm", "MPa"));

        let (v1, u1) = normalize_quantity(120.0, "mm").unwrap();
        let (v2, u2) = normalize_quantity(0.10, "m").unwrap();
        assert_eq!(u1, "m");
        assert_eq!(u2, "m");
        assert!(!intervals_compatible("eq", v1, v1, "eq", v2, v2, 1e-6, 0.0));

        let (m1, mu1) = normalize_quantity(10.0, "MB").unwrap();
        let (m2, mu2) = normalize_quantity(4096.0, "KB").unwrap();
        assert_eq!(mu1, "B");
        assert_eq!(mu2, "B");
        assert!(!intervals_compatible(
            "lte", m1, m1, "lte", m2, m2, 1e-6, 0.0
        ));

        let (m4, _) = normalize_quantity(4.0, "MB").unwrap();
        assert!(intervals_compatible(
            "lte", m4, m4, "lte", m2, m2, 1e-6, 0.0
        ));

        let (p1, pu1) = normalize_quantity(35.0, "MPa").unwrap();
        let (p2, pu2) = normalize_quantity(5076.32, "psi").unwrap();
        assert_eq!(pu1, "pa");
        assert_eq!(pu2, "pa");
        assert!(intervals_compatible("eq", p1, p1, "eq", p2, p2, 0.005, 0.0));

        assert!(normalize_quantity(10.0, "widgets").is_none());
    }

    #[test]
    fn test_tolerance_uncertainty_and_acceptance_separation() {
        // 100.0 mm vs 100.5 mm is INCOMPATIBLE under exact default (rel_tol=1e-6, abs_tol=0.0)
        let (a, _) = normalize_quantity(100.0, "mm").unwrap();
        let (b, _) = normalize_quantity(100.5, "mm").unwrap();
        assert!(!intervals_compatible("eq", a, a, "eq", b, b, 1e-6, 0.0));

        // Measurement uncertainty (100.0 +/- 1.0 mm) overlaps 100.5 mm even under exact math
        let (unc_lo, _) = normalize_quantity(99.0, "mm").unwrap();
        let (unc_hi, _) = normalize_quantity(101.0, "mm").unwrap();
        assert!(intervals_compatible(
            "tolerance",
            unc_lo,
            unc_hi,
            "eq",
            b,
            b,
            1e-6,
            0.0
        ));

        // Explicit plugin acceptance tolerance abs_tol=0.001 m (1 mm) makes 100.0 vs 100.5 mm compatible
        assert!(intervals_compatible("eq", a, a, "eq", b, b, 1e-6, 0.001));

        // 40 +/- 2 MPa vs 45 MPa -> incompatible
        assert!(!intervals_compatible(
            "tolerance",
            38.0,
            42.0,
            "eq",
            45.0,
            45.0,
            1e-6,
            0.0
        ));
        // >= 365 days vs <= 90 days -> incompatible
        assert!(!intervals_compatible(
            "gte", 365.0, 365.0, "lte", 90.0, 90.0, 1e-6, 0.0
        ));
        // >= 35 MPa vs >= 40 MPa -> distinct required thresholds
        assert!(!intervals_compatible(
            "gte", 35.0, 35.0, "gte", 40.0, 40.0, 1e-6, 0.0
        ));
    }

    #[test]
    fn test_find_incompatible_claim_pairs_inverted_index_and_parity() {
        let ops = vec![
            "eq".to_string(),
            "eq".to_string(),
            "eq".to_string(),
            "eq".to_string(),
        ];
        let lows = vec![0.10, 0.12, 0.10, 0.25];
        let highs = vec![0.10, 0.12, 0.10, 0.25];
        let toks = vec![
            vec![
                "roof".to_string(),
                "insulation".to_string(),
                "thickness".to_string(),
            ],
            vec!["roof".to_string(), "insulation".to_string()],
            vec!["roof".to_string(), "insulation".to_string()],
            vec!["foundation".to_string(), "depth".to_string()],
        ];
        let pairs = find_incompatible_claim_pairs(&ops, &lows, &highs, &toks, 1e-6, 0.0, 2);
        assert_eq!(pairs, vec![(0, 1), (1, 2)]);
    }
}
