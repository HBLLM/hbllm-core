//! Pure-Rust Wave 3 planning ALUs:
//! - `SimpleTemporalNetwork` (Floyd-Warshall APSP consistency & slack windows, `resource_scheduler.py`).
//! - `ContractRegistry` (all 8 typed cross-artifact contracts, `contract_registry.py`).
//! - `DynamicTrack` + `predict_dynamic_tracks` + `plan_spacetime_reach` (Space-Time A*, `spacetime_alu.py`).
//!
//! Zero Python, zero PyO3, zero LLM dependencies, `#![forbid(unsafe_code)]`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use serde::{Deserialize, Serialize};

// ═══════════════════════════════════════════════════════════════════════════
// Simple Temporal Network (t_j - t_i <= w_ij)
// ═══════════════════════════════════════════════════════════════════════════

/// Bellman-Ford / Floyd-Warshall solver for Simple Temporal Networks.
#[derive(Clone, Debug)]
pub struct SimpleTemporalNetwork {
    nodes: Vec<String>,
    edges: Vec<(String, String, f64)>,
    infeasible: bool,
}

impl Default for SimpleTemporalNetwork {
    fn default() -> Self {
        Self::new()
    }
}

impl SimpleTemporalNetwork {
    pub fn new() -> Self {
        Self {
            nodes: vec!["__origin__".to_string()],
            edges: Vec::new(),
            infeasible: false,
        }
    }

    fn ensure_node(&mut self, name: &str) {
        if !self.nodes.iter().any(|n| n == name) {
            self.nodes.push(name.to_string());
        }
    }

    /// Constrain `earliest <= t(node) - t(__origin__) <= latest`.
    pub fn add_window(&mut self, node: &str, earliest: f64, latest: f64) {
        if !earliest.is_finite() || latest.is_nan() || earliest > latest + 1e-9 {
            self.infeasible = true;
            return;
        }
        self.ensure_node(node);
        self.edges
            .push(("__origin__".to_string(), node.to_string(), latest));
        self.edges
            .push((node.to_string(), "__origin__".to_string(), -earliest));
    }

    /// Constrain `min_lag <= t(dst) - t(src) <= max_lag`.
    pub fn add_precedence(&mut self, src: &str, dst: &str, min_lag: f64, max_lag: f64) {
        if !min_lag.is_finite() || max_lag.is_nan() || min_lag > max_lag + 1e-9 {
            self.infeasible = true;
            return;
        }
        self.ensure_node(src);
        self.ensure_node(dst);
        self.edges
            .push((dst.to_string(), src.to_string(), -min_lag));
        if max_lag.is_finite() {
            self.edges.push((src.to_string(), dst.to_string(), max_lag));
        }
    }

    /// Return consistent `{node: (earliest, latest)}` or `None` if inconsistent.
    pub fn solve_windows(&self) -> Option<BTreeMap<String, (f64, f64)>> {
        if self.infeasible {
            return None;
        }
        let n = self.nodes.len();
        let idx: BTreeMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut dist = vec![vec![f64::INFINITY; n]; n];
        for (i, row) in dist.iter_mut().enumerate() {
            row[i] = 0.0;
        }
        for (u, v, w) in &self.edges {
            if w.is_nan() {
                return None;
            }
            let ui = idx[u.as_str()];
            let vi = idx[v.as_str()];
            if *w < dist[ui][vi] {
                dist[ui][vi] = *w;
            }
        }
        for k in 0..n {
            for i in 0..n {
                if !dist[i][k].is_finite() {
                    continue;
                }
                for j in 0..n {
                    if !dist[k][j].is_finite() {
                        continue;
                    }
                    let nd = dist[i][k] + dist[k][j];
                    if nd.is_nan() {
                        return None;
                    }
                    if nd < dist[i][j] {
                        dist[i][j] = nd;
                    }
                }
                if dist[i][i] < -1e-9 {
                    return None;
                }
            }
        }
        let mut out = BTreeMap::new();
        for (name, &i) in &idx {
            if *name == "__origin__" {
                continue;
            }
            let earliest = if dist[i][0].is_finite() {
                -dist[i][0]
            } else {
                0.0
            };
            let latest = if dist[0][i].is_finite() {
                dist[0][i]
            } else {
                f64::INFINITY
            };
            if earliest.is_nan() || latest.is_nan() || earliest > latest + 1e-9 {
                return None;
            }
            out.insert((*name).to_string(), (earliest, latest));
        }
        Some(out)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Typed Cross-Artifact Contract Registry (Phase P3-B)
// ═══════════════════════════════════════════════════════════════════════════

/// All 8 contract schemas for multi-unit artifact compilation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractKind {
    Symbol,
    Type,
    Api,
    Terminology,
    Invariant,
    Dependency,
    Claim,
    Format,
}

/// Tenant-scoped contract governing one or more artifact units.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputContract {
    pub contract_id: String,
    pub tenant_id: String,
    pub kind: ContractKind,
    /// Empty means global across all units in the tenant.
    pub target_unit_ids: Vec<String>,
    pub spec: BTreeMap<String, serde_json::Value>,
    pub enforcement: String,
}

impl OutputContract {
    pub fn applies_to(&self, unit_id: &str) -> bool {
        self.target_unit_ids.is_empty() || self.target_unit_ids.iter().any(|u| u == unit_id)
    }
}

/// Diagnostic emitted when an artifact slice violates an applicable contract.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ContractViolation {
    pub contract_id: String,
    pub kind: ContractKind,
    pub unit_id: String,
    pub severity: String,
    pub reason: String,
    pub repair_hint: String,
}

/// Verification result for one unit artifact slice.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ContractVerificationResult {
    pub unit_id: String,
    pub passed: bool,
    pub violations: Vec<ContractViolation>,
}

/// Tenant-isolated store and deterministic validator for all 8 contract schemas.
#[derive(Clone, Debug, Default)]
pub struct ContractRegistry {
    contracts: BTreeMap<(String, String), OutputContract>,
    unit_exports: BTreeMap<(String, String), BTreeSet<String>>,
}

impl ContractRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, contract: OutputContract) {
        self.contracts.insert(
            (contract.tenant_id.clone(), contract.contract_id.clone()),
            contract,
        );
    }

    pub fn record_exports(&mut self, tenant_id: &str, unit_id: &str, exports: BTreeSet<String>) {
        self.unit_exports
            .insert((tenant_id.to_string(), unit_id.to_string()), exports);
    }

    pub fn list_contracts(&self, tenant_id: &str, unit_id: Option<&str>) -> Vec<&OutputContract> {
        self.contracts
            .iter()
            .filter(|((t, _), c)| t == tenant_id && unit_id.is_none_or(|u| c.applies_to(u)))
            .map(|(_, c)| c)
            .collect()
    }

    /// Deterministically verify candidate `content` against all tenant-scoped contracts.
    pub fn verify_unit(
        &self,
        tenant_id: &str,
        unit_id: &str,
        content: &str,
    ) -> ContractVerificationResult {
        let mut violations = Vec::new();
        for c in self.list_contracts(tenant_id, Some(unit_id)) {
            let sev = if c.enforcement.eq_ignore_ascii_case("HARD") {
                "ERROR"
            } else {
                "WARN"
            };
            match c.kind {
                ContractKind::Symbol | ContractKind::Type | ContractKind::Api => {
                    if let Some(req_arr) = c.spec.get("required").and_then(|v| v.as_array()) {
                        for sym in req_arr.iter().filter_map(|v| v.as_str()) {
                            if !content.contains(sym) {
                                violations.push(ContractViolation {
                                    contract_id: c.contract_id.clone(),
                                    kind: c.kind,
                                    unit_id: unit_id.to_string(),
                                    severity: sev.to_string(),
                                    reason: format!("missing required token '{sym}'"),
                                    repair_hint: format!("Add '{sym}' to unit '{unit_id}'"),
                                });
                            }
                        }
                    }
                }
                ContractKind::Terminology => {
                    if let Some(forbidden) = c.spec.get("forbidden").and_then(|v| v.as_array()) {
                        for term in forbidden.iter().filter_map(|v| v.as_str()) {
                            if content.contains(term) {
                                violations.push(ContractViolation {
                                    contract_id: c.contract_id.clone(),
                                    kind: c.kind,
                                    unit_id: unit_id.to_string(),
                                    severity: sev.to_string(),
                                    reason: format!("forbidden term '{term}' present"),
                                    repair_hint: format!("Replace deprecated term '{term}'"),
                                });
                            }
                        }
                    }
                }
                ContractKind::Invariant | ContractKind::Claim => {
                    if let Some(must_contain) = c.spec.get("must_contain").and_then(|v| v.as_str())
                    {
                        if !content.contains(must_contain) {
                            violations.push(ContractViolation {
                                contract_id: c.contract_id.clone(),
                                kind: c.kind,
                                unit_id: unit_id.to_string(),
                                severity: sev.to_string(),
                                reason: format!("invariant/claim '{must_contain}' missing"),
                                repair_hint: format!("Preserve '{must_contain}'"),
                            });
                        }
                    }
                    if let Some(must_not) = c.spec.get("must_not_contain").and_then(|v| v.as_str())
                    {
                        if content.contains(must_not) {
                            violations.push(ContractViolation {
                                contract_id: c.contract_id.clone(),
                                kind: c.kind,
                                unit_id: unit_id.to_string(),
                                severity: sev.to_string(),
                                reason: format!("contradicted invariant/claim '{must_not}' found"),
                                repair_hint: format!("Remove '{must_not}'"),
                            });
                        }
                    }
                }
                ContractKind::Dependency => {
                    if let Some(up) = c.spec.get("depends_on_unit").and_then(|v| v.as_str()) {
                        let req_sym = c.spec.get("symbol").and_then(|v| v.as_str());
                        let exported = self
                            .unit_exports
                            .get(&(tenant_id.to_string(), up.to_string()));
                        let ok = match (exported, req_sym) {
                            (Some(ex), Some(sym)) => ex.contains(sym),
                            (Some(_), None) => true,
                            (None, _) => false,
                        };
                        if !ok {
                            violations.push(ContractViolation {
                                contract_id: c.contract_id.clone(),
                                kind: c.kind,
                                unit_id: unit_id.to_string(),
                                severity: sev.to_string(),
                                reason: format!(
                                    "upstream dependency '{up}' missing required export"
                                ),
                                repair_hint: format!("Export symbol from '{up}' first"),
                            });
                        }
                    }
                }
                ContractKind::Format => {
                    if let Some(max_len) = c.spec.get("max_bytes").and_then(|v| v.as_u64()) {
                        if content.len() as u64 > max_len {
                            violations.push(ContractViolation {
                                contract_id: c.contract_id.clone(),
                                kind: c.kind,
                                unit_id: unit_id.to_string(),
                                severity: sev.to_string(),
                                reason: format!(
                                    "content length {} exceeds max_bytes {max_len}",
                                    content.len()
                                ),
                                repair_hint: "Trim unit content within max_bytes".to_string(),
                            });
                        }
                    }
                }
            }
        }
        let passed = violations.iter().all(|v| v.severity != "ERROR");
        ContractVerificationResult {
            unit_id: unit_id.to_string(),
            passed,
            violations,
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Layer-0 Space-Time A* (r, c, t) Planner (spacetime_alu.py)
// ═══════════════════════════════════════════════════════════════════════════

/// Dynamic moving entity track for Space-Time A* rollout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicTrack {
    pub pos: (f64, f64),
    pub vel: (f64, f64),
    pub is_lethal: bool,
}

/// Per-timestep occupied cell sets `(row, col)` indexed by `t in 0..=horizon`.
pub type OccupancyTimeline = Vec<BTreeSet<(usize, usize)>>;

/// Time-indexed trajectory rollout `(lethal_at, neutral_at)` across `0..=horizon`.
pub fn predict_dynamic_tracks(
    tracks: &[DynamicTrack],
    height: usize,
    width: usize,
    obstacles: &BTreeSet<(usize, usize)>,
    horizon: usize,
) -> (OccupancyTimeline, OccupancyTimeline) {
    let mut lethal_at = vec![BTreeSet::new(); horizon + 1];
    let mut neutral_at = vec![BTreeSet::new(); horizon + 1];
    if height == 0 || width == 0 {
        return (lethal_at, neutral_at);
    }
    let h_i = height as i32;
    let w_i = width as i32;

    for tr in tracks {
        let (vx, vy) = tr.vel;
        if vx.abs() <= 0.15 && vy.abs() <= 0.15 {
            continue;
        }
        let mut vr = vx.round() as i32;
        let mut vc = vy.round() as i32;
        if vr == 0 && vc == 0 {
            if vx.abs() >= vy.abs() {
                vr = if vx > 0.0 { 1 } else { -1 };
            } else {
                vc = if vy > 0.0 { 1 } else { -1 };
            }
        }
        let mut cr = (tr.pos.0.round() as i32).clamp(0, h_i - 1);
        let mut cc = (tr.pos.1.round() as i32).clamp(0, w_i - 1);
        let bucket = if tr.is_lethal {
            &mut lethal_at
        } else {
            &mut neutral_at
        };
        bucket[0].insert((cr as usize, cc as usize));
        for slot in bucket.iter_mut().skip(1) {
            let mut nr = cr + vr;
            let mut nc = cc + vc;
            if nr < 0
                || nr >= h_i
                || nc < 0
                || nc >= w_i
                || obstacles.contains(&(nr as usize, nc as usize))
            {
                vr = -vr;
                vc = -vc;
                let rr = cr + vr;
                let rc = cc + vc;
                if rr >= 0
                    && rr < h_i
                    && rc >= 0
                    && rc < w_i
                    && !obstacles.contains(&(rr as usize, rc as usize))
                {
                    nr = rr;
                    nc = rc;
                } else {
                    nr = cr;
                    nc = cc;
                }
            }
            cr = nr;
            cc = nc;
            slot.insert((cr as usize, cc as usize));
        }
    }
    (lethal_at, neutral_at)
}

#[derive(Clone, Eq, PartialEq)]
struct StState {
    f: usize,
    g: usize,
    r: usize,
    c: usize,
    t: usize,
}

impl Ord for StState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f
            .cmp(&self.f)
            .then_with(|| other.g.cmp(&self.g))
            .then_with(|| other.t.cmp(&self.t))
    }
}

impl PartialOrd for StState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Collision-free time-indexed Space-Time A* path with optional wait-in-place yields.
#[allow(clippy::too_many_arguments)]
pub fn plan_spacetime_reach(
    start: (usize, usize),
    target_cells: &BTreeSet<(usize, usize)>,
    height: usize,
    width: usize,
    obstacles: &BTreeSet<(usize, usize)>,
    tracks: &[DynamicTrack],
    allow_wait: bool,
    horizon: usize,
    max_expansions: usize,
) -> Option<Vec<(usize, usize, usize)>> {
    if height == 0 || width == 0 || start.0 >= height || start.1 >= width || target_cells.is_empty()
    {
        return None;
    }
    let (lethal_at, _) = predict_dynamic_tracks(tracks, height, width, obstacles, horizon);
    let heur = |r: usize, c: usize| -> usize {
        target_cells
            .iter()
            .map(|&(tr, tc)| r.abs_diff(tr) + c.abs_diff(tc))
            .min()
            .unwrap_or(0)
    };

    let mut heap = BinaryHeap::new();
    let mut best_g: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    let mut parent: BTreeMap<(usize, usize, usize), (usize, usize, usize)> = BTreeMap::new();
    let s0 = (start.0, start.1, 0usize);
    best_g.insert(s0, 0);
    heap.push(StState {
        f: heur(start.0, start.1),
        g: 0,
        r: start.0,
        c: start.1,
        t: 0,
    });

    let mut moves: Vec<(i32, i32)> = vec![(-1, 0), (1, 0), (0, -1), (0, 1)];
    if allow_wait {
        moves.push((0, 0));
    }

    let mut expansions = 0usize;
    while let Some(cur) = heap.pop() {
        let key = (cur.r, cur.c, cur.t);
        if cur.g > best_g.get(&key).copied().unwrap_or(usize::MAX) {
            continue;
        }
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        if cur.t > 0 && target_cells.contains(&(cur.r, cur.c)) {
            let mut path = vec![key];
            let mut k = key;
            while let Some(&p) = parent.get(&k) {
                path.push(p);
                k = p;
            }
            path.reverse();
            return Some(path);
        }
        if cur.t >= horizon {
            continue;
        }
        let nt = cur.t + 1;
        for &(dr, dc) in &moves {
            let nr = cur.r as i32 + dr;
            let nc = cur.c as i32 + dc;
            if nr < 0 || nr >= height as i32 || nc < 0 || nc >= width as i32 {
                continue;
            }
            let pos = (nr as usize, nc as usize);
            if obstacles.contains(&pos) || lethal_at[nt].contains(&pos) {
                continue;
            }
            // Reject head-on swap with a moving hazard between t and t+1.
            if lethal_at[cur.t].contains(&pos) && lethal_at[nt].contains(&(cur.r, cur.c)) {
                continue;
            }
            let nkey = (pos.0, pos.1, nt);
            let ng = cur.g + 1;
            if ng < best_g.get(&nkey).copied().unwrap_or(usize::MAX) {
                best_g.insert(nkey, ng);
                parent.insert(nkey, key);
                heap.push(StState {
                    f: ng + heur(pos.0, pos.1),
                    g: ng,
                    r: pos.0,
                    c: pos.1,
                    t: nt,
                });
            }
        }
    }
    None
}
