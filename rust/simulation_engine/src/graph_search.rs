//! Domain-blind Rust graph-frontier BFS and weighted geodesic search ALUs.
//!
//! Shared Layer-0 acceleration for general spatial, symbolic transition-graph,
//! and multi-step planning outside turn-based adversarial worlds.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};

#[derive(Clone, Copy, Eq, PartialEq)]
struct DijkstraNode {
    cost: i64,
    seq: usize,
    sq: usize,
}

impl Ord for DijkstraNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .cmp(&self.cost)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for DijkstraNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Shortest-path BFS over a compacted transition graph to any unexplored node.
///
/// `adj[u]` preserves exact candidate edge ordering `(next_node_idx, edge_id, first_ok)`
/// so tie-breaking matches pure-Python BFS ordering cleanly.
pub fn run_frontier_bfs(
    adj: &[Vec<(usize, i32, bool)>],
    unexplored: &[bool],
    start_node: usize,
    max_depth: usize,
    max_states: usize,
) -> Option<Vec<i32>> {
    let n = adj.len();
    if start_node >= n || unexplored.len() != n || n == 0 || max_depth == 0 || max_states == 0 {
        return None;
    }

    let mut visited = vec![false; n];
    let mut parent_node = vec![usize::MAX; n];
    let mut parent_edge = vec![-1i32; n];
    let mut depth_arr = vec![0usize; n];
    let mut queue = VecDeque::with_capacity(n.min(256));

    visited[start_node] = true;
    let mut visited_count = 1usize;
    queue.push_back(start_node);

    while let Some(u) = queue.pop_front() {
        let d = depth_arr[u];
        if u != start_node && unexplored[u] {
            // Reconstruct edge sequence back to `start_node`
            let mut path = Vec::with_capacity(d);
            let mut cur = u;
            while cur != start_node {
                path.push(parent_edge[cur]);
                cur = parent_node[cur];
            }
            path.reverse();
            return Some(path);
        }
        if d >= max_depth {
            continue;
        }
        for &(v, edge_id, first_ok) in &adj[u] {
            if v >= n || visited[v] {
                continue;
            }
            if u == start_node && !first_ok {
                continue;
            }
            if visited_count >= max_states {
                break;
            }
            visited[v] = true;
            visited_count += 1;
            parent_node[v] = u;
            parent_edge[v] = edge_id;
            depth_arr[v] = d + 1;
            queue.push_back(v);
        }
        if visited_count >= max_states && queue.is_empty() {
            break;
        }
    }
    None
}

#[inline]
fn is_axial_adjacent(r1: i32, c1: i32, r2: i32, c2: i32, stride: i32) -> bool {
    let dr = (r1 - r2).abs();
    let dc = (c1 - c2).abs();
    (dr == 0 && dc >= 1 && dc <= stride) || (dc == 0 && dr >= 1 && dr <= stride)
}

#[inline]
fn has_obstacle(obstacles: &[bool], h: i32, w: i32, r: i32, c: i32) -> bool {
    if r < 0 || r >= h || c < 0 || c >= w {
        return false;
    }
    obstacles[(r as usize) * (w as usize) + (c as usize)]
}

#[inline]
fn corner_step_penalty(
    target_r: i32,
    target_c: i32,
    dr: i32,
    dc: i32,
    obstacles: &[bool],
    h: i32,
    w: i32,
) -> i64 {
    let fr = target_r + dr;
    let fc = target_c + dc;
    if has_obstacle(obstacles, h, w, fr, fc) {
        return 80;
    }
    let f2r = fr + dr;
    let f2c = fc + dc;
    let wall_r =
        has_obstacle(obstacles, h, w, fr - 1, fc) || has_obstacle(obstacles, h, w, fr + 1, fc);
    let wall_c =
        has_obstacle(obstacles, h, w, fr, fc - 1) || has_obstacle(obstacles, h, w, fr, fc + 1);
    if has_obstacle(obstacles, h, w, f2r, f2c) || (wall_r && wall_c) {
        return 60;
    }
    1
}

/// Weighted grid geodesic Dijkstra with obstacle, corner-trap, and adjacency parity.
#[allow(clippy::too_many_arguments)]
pub fn run_geodesic_reach(
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    target_r: usize,
    target_c: usize,
    target_cells: &[(usize, usize)],
    obstacles: &[bool],
    other_entities: &[bool],
    move_acts: &[(i32, i32, bool)],
    dir_blocked_vecs: &[(i32, i32)],
    adj_only: bool,
    step_stride: i32,
    max_expansions: usize,
) -> Option<Vec<usize>> {
    let n_sq = height * width;
    if height == 0
        || width == 0
        || start_r >= height
        || start_c >= width
        || obstacles.len() != n_sq
        || other_entities.len() != n_sq
    {
        return None;
    }

    let mut is_target_sq = vec![false; n_sq];
    for &(tr, tc) in target_cells {
        if tr < height && tc < width {
            is_target_sq[tr * width + tc] = true;
        }
    }

    let start_sq = start_r * width + start_c;
    let h_i = height as i32;
    let w_i = width as i32;
    let tr_i = target_r as i32;
    let tc_i = target_c as i32;

    let mut best_cost = vec![i64::MAX; n_sq];
    let mut parent_sq = vec![usize::MAX; n_sq];
    let mut parent_act = vec![usize::MAX; n_sq];
    let mut expanded_count = 1usize;
    let mut seq = 0usize;

    let mut pq = BinaryHeap::new();
    best_cost[start_sq] = 0;
    pq.push(DijkstraNode {
        cost: 0,
        seq: 0,
        sq: start_sq,
    });

    while let Some(node) = pq.pop() {
        if node.cost > best_cost[node.sq] {
            continue;
        }
        let cr = (node.sq / width) as i32;
        let cc = (node.sq % width) as i32;
        let has_step = node.sq != start_sq && parent_sq[node.sq] != usize::MAX;

        if has_step {
            let reached = if adj_only {
                target_cells
                    .iter()
                    .any(|&(tr, tc)| is_axial_adjacent(cr, cc, tr as i32, tc as i32, step_stride))
            } else {
                is_target_sq[node.sq]
            };
            if reached {
                let mut acts = Vec::new();
                let mut cur = node.sq;
                while cur != start_sq {
                    acts.push(parent_act[cur]);
                    cur = parent_sq[cur];
                }
                acts.reverse();
                return Some(acts);
            }
        }

        if expanded_count >= max_expansions {
            break;
        }

        for (act_idx, &(dr, dc, first_blocked)) in move_acts.iter().enumerate() {
            if !has_step && first_blocked {
                continue;
            }
            let nr = cr + dr;
            let nc = cc + dc;
            if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                continue;
            }
            let nxt_sq = (nr as usize) * width + (nc as usize);
            if obstacles[nxt_sq] {
                continue;
            }
            if !is_target_sq[nxt_sq] && other_entities[nxt_sq] {
                continue;
            }
            let mut step_pen = 1i64;
            if is_target_sq[nxt_sq] {
                if dir_blocked_vecs
                    .iter()
                    .any(|&(bdr, bdc)| bdr == dr && bdc == dc)
                {
                    continue;
                }
                step_pen = corner_step_penalty(tr_i, tc_i, dr, dc, obstacles, h_i, w_i);
            }
            let new_cost = node.cost + step_pen;
            if new_cost < best_cost[nxt_sq] {
                if best_cost[nxt_sq] == i64::MAX {
                    if expanded_count >= max_expansions {
                        continue;
                    }
                    expanded_count += 1;
                }
                best_cost[nxt_sq] = new_cost;
                parent_sq[nxt_sq] = node.sq;
                parent_act[nxt_sq] = act_idx;
                seq += 1;
                pq.push(DijkstraNode {
                    cost: new_cost,
                    seq,
                    sq: nxt_sq,
                });
            }
        }
    }
    None
}

/// Incremental domain-blind transition graph stored natively across planner turns.
#[derive(Default)]
pub struct TransitionGraphEngine {
    sig_to_id: HashMap<Vec<u8>, usize>,
    adj: Vec<Vec<(usize, i32)>>,
    unexplored: Vec<bool>,
}

impl TransitionGraphEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.sig_to_id.clear();
        self.adj.clear();
        self.unexplored.clear();
    }

    pub fn ensure_node(&mut self, sig: &[u8]) -> usize {
        if let Some(&id) = self.sig_to_id.get(sig) {
            return id;
        }
        let id = self.adj.len();
        self.sig_to_id.insert(sig.to_vec(), id);
        self.adj.push(Vec::new());
        self.unexplored.push(true);
        id
    }

    pub fn set_unexplored(&mut self, sig: &[u8], unexplored: bool) -> usize {
        let id = self.ensure_node(sig);
        self.unexplored[id] = unexplored;
        id
    }

    pub fn upsert_edge(&mut self, src_sig: &[u8], dst_sig: &[u8], edge_id: i32) {
        let u = self.ensure_node(src_sig);
        let v = self.ensure_node(dst_sig);
        if let Some(slot) = self.adj[u].iter_mut().find(|(_, eid)| *eid == edge_id) {
            slot.0 = v;
        } else {
            self.adj[u].push((v, edge_id));
        }
    }

    pub fn bfs_frontier(
        &self,
        start_sig: &[u8],
        blocked_first_edges: &[i32],
        max_depth: usize,
        max_states: usize,
    ) -> Option<Vec<i32>> {
        let &start_node = self.sig_to_id.get(start_sig)?;
        let n = self.adj.len();
        if n == 0 || max_depth == 0 || max_states == 0 {
            return None;
        }
        let blocked: HashSet<i32> = blocked_first_edges.iter().copied().collect();
        let mut visited = vec![false; n];
        let mut parent_node = vec![usize::MAX; n];
        let mut parent_edge = vec![-1i32; n];
        let mut depth_arr = vec![0usize; n];
        let mut queue = VecDeque::with_capacity(n.min(256));

        visited[start_node] = true;
        let mut visited_count = 1usize;
        queue.push_back(start_node);

        while let Some(u) = queue.pop_front() {
            let d = depth_arr[u];
            if u != start_node && self.unexplored[u] {
                let mut path = Vec::with_capacity(d);
                let mut cur = u;
                while cur != start_node {
                    path.push(parent_edge[cur]);
                    cur = parent_node[cur];
                }
                path.reverse();
                return Some(path);
            }
            if d >= max_depth {
                continue;
            }
            for &(v, edge_id) in &self.adj[u] {
                if v >= n || visited[v] {
                    continue;
                }
                if u == start_node && blocked.contains(&edge_id) {
                    continue;
                }
                if visited_count >= max_states {
                    break;
                }
                visited[v] = true;
                visited_count += 1;
                parent_node[v] = u;
                parent_edge[v] = edge_id;
                depth_arr[v] = d + 1;
                queue.push_back(v);
            }
            if visited_count >= max_states && queue.is_empty() {
                break;
            }
        }
        None
    }
}

/// Scalar fact representation for fast deterministic forward symbolic rule search.
#[derive(Clone, Debug)]
pub enum FactVal {
    Missing,
    NoneVal,
    Bool(bool),
    Int(i64),
    Float(f64),
    Sym(i32),
}

impl PartialEq for FactVal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Missing, Self::Missing) | (Self::NoneVal, Self::NoneVal) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => {
                let na = if *a == 0.0 { 0.0 } else { *a };
                let nb = if *b == 0.0 { 0.0 } else { *b };
                na.to_bits() == nb.to_bits()
            }
            (Self::Int(a), Self::Float(b)) | (Self::Float(b), Self::Int(a)) => (*a as f64) == *b,
            (Self::Sym(a), Self::Sym(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for FactVal {}

impl Hash for FactVal {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Missing => 0u8.hash(state),
            Self::NoneVal => 1u8.hash(state),
            Self::Bool(v) => {
                2u8.hash(state);
                v.hash(state);
            }
            Self::Int(v) => {
                3u8.hash(state);
                ((*v as f64) + 0.0).to_bits().hash(state);
            }
            Self::Float(v) => {
                3u8.hash(state);
                let n = if *v == 0.0 { 0.0 } else { *v };
                n.to_bits().hash(state);
            }
            Self::Sym(v) => {
                4u8.hash(state);
                v.hash(state);
            }
        }
    }
}

impl FactVal {
    #[inline]
    pub fn is_present_non_null(&self) -> bool {
        !matches!(self, Self::Missing | Self::NoneVal)
    }

    #[inline]
    pub fn is_absent_for_goal(&self, empty_sym_id: i32) -> bool {
        match self {
            Self::Missing | Self::NoneVal | Self::Bool(false) | Self::Int(0) => true,
            Self::Float(f) => *f == 0.0,
            Self::Sym(id) => empty_sym_id >= 0 && *id == empty_sym_id,
            _ => false,
        }
    }

    #[inline]
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum PrecondVal {
    Wildcard,
    Exact(FactVal),
}

#[derive(Clone, Debug)]
pub struct RuleInput {
    pub preconditions: Vec<(usize, PrecondVal)>,
    pub effects: Vec<(usize, FactVal)>,
    pub delta_effects: Vec<(usize, f64)>,
    pub prefix_failed: bool,
    pub osc_if_non_goal: bool,
    pub osc_if_goal: bool,
}

#[derive(Clone, Debug)]
pub struct GoalInput {
    pub target_facts: Vec<(usize, FactVal)>,
    pub absent_keys: Vec<usize>,
    pub weight: f64,
    pub empty_sym_id: i32,
}

impl GoalInput {
    #[inline]
    pub fn evaluate_distance(&self, facts: &[FactVal]) -> f64 {
        let mut dist = 0.0f64;
        for (k, desired) in &self.target_facts {
            let actual = facts.get(*k).unwrap_or(&FactVal::Missing);
            if actual != desired {
                if let (Some(d_num), Some(a_num)) = (desired.as_num(), actual.as_num()) {
                    dist += (d_num - a_num).abs().min(5.0);
                } else {
                    dist += 1.0;
                }
            }
        }
        for &k in &self.absent_keys {
            let actual = facts.get(k).unwrap_or(&FactVal::Missing);
            if !actual.is_absent_for_goal(self.empty_sym_id) {
                dist += 1.0;
            }
        }
        dist * self.weight
    }
}

#[derive(Clone)]
struct RuleSearchItem {
    f_score: f64,
    g_cost: usize,
    seq: usize,
    facts: Vec<FactVal>,
    path: Vec<usize>,
}

impl PartialEq for RuleSearchItem {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits()
            && self.g_cost == other.g_cost
            && self.seq == other.seq
    }
}

impl Eq for RuleSearchItem {}

impl Ord for RuleSearchItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| other.g_cost.cmp(&self.g_cost))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for RuleSearchItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Weighted Best-First / A* search over symbolic transition rules matching Python parity.
pub fn run_multi_step_rules(
    init_facts: Vec<FactVal>,
    rules: &[RuleInput],
    goal: &GoalInput,
    has_override_goals: bool,
    max_depth: usize,
    max_expansions: usize,
) -> Option<(Vec<usize>, f64)> {
    if rules.is_empty() || max_depth == 0 || max_expansions == 0 {
        return None;
    }
    let d0 = goal.evaluate_distance(&init_facts);
    if d0 <= 1e-9 {
        return None;
    }

    let mut pq = BinaryHeap::new();
    let mut visited: HashSet<Vec<FactVal>> = HashSet::with_capacity(max_expansions.min(1024));
    visited.insert(init_facts.clone());
    pq.push(RuleSearchItem {
        f_score: d0,
        g_cost: 0,
        seq: 0,
        facts: init_facts,
        path: Vec::new(),
    });

    let mut best_path: Option<Vec<usize>> = None;
    let mut best_dist = d0;
    let mut expansions = 0usize;
    let mut seq = 0usize;
    let mut nxt = Vec::new();

    while let Some(item) = pq.pop() {
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        if item.path.len() >= max_depth {
            continue;
        }
        let is_root = item.path.is_empty();
        for (r_idx, rule) in rules.iter().enumerate() {
            if is_root && rule.prefix_failed {
                continue;
            }
            if rule.effects.is_empty() && rule.delta_effects.is_empty() {
                continue;
            }
            let matches = rule.preconditions.iter().all(|(k, cond)| {
                let val = item.facts.get(*k).unwrap_or(&FactVal::Missing);
                match cond {
                    PrecondVal::Wildcard => val.is_present_non_null(),
                    PrecondVal::Exact(target) => val == target,
                }
            });
            if !matches {
                continue;
            }

            nxt.clear();
            nxt.extend_from_slice(&item.facts);
            let mut changed = false;
            for (k, v) in &rule.effects {
                if *k >= nxt.len() {
                    continue;
                }
                match v {
                    FactVal::Missing => {
                        if !matches!(nxt[*k], FactVal::Missing) {
                            nxt[*k] = FactVal::Missing;
                            changed = true;
                        }
                    }
                    _ => {
                        if nxt[*k] != *v {
                            nxt[*k] = v.clone();
                            changed = true;
                        }
                    }
                }
            }
            for &(k, dv) in &rule.delta_effects {
                if k >= nxt.len() || dv.abs() <= 1e-9 {
                    continue;
                }
                match nxt[k] {
                    FactVal::Int(cur_i) => {
                        let sum = ((cur_i as f64 + dv) * 10_000.0).round() / 10_000.0;
                        if (dv - dv.round()).abs() < 1e-6 {
                            nxt[k] = FactVal::Int(sum.round() as i64);
                        } else {
                            nxt[k] = FactVal::Float(sum);
                        }
                        changed = true;
                    }
                    FactVal::Float(cur_f) => {
                        let sum = ((cur_f + dv) * 10_000.0).round() / 10_000.0;
                        nxt[k] = FactVal::Float(sum);
                        changed = true;
                    }
                    _ => {}
                }
            }
            if !changed || visited.contains(&nxt) {
                continue;
            }

            let d_nxt = goal.evaluate_distance(&nxt);
            let reaches_top_goal = d_nxt <= 1e-9 && !has_override_goals;
            if is_root {
                let first_osc = if reaches_top_goal {
                    rule.osc_if_goal
                } else {
                    rule.osc_if_non_goal
                };
                if first_osc {
                    continue;
                }
            }

            let state_owned = nxt.clone();
            visited.insert(state_owned.clone());
            let mut nxt_path = Vec::with_capacity(item.path.len() + 1);
            nxt_path.extend_from_slice(&item.path);
            nxt_path.push(r_idx);

            if d_nxt < best_dist - 1e-6 {
                best_dist = d_nxt;
                best_path = Some(nxt_path.clone());
            }
            if d_nxt <= 1e-9 {
                best_path = Some(nxt_path);
                break;
            }
            seq += 1;
            pq.push(RuleSearchItem {
                f_score: d_nxt + ((item.g_cost + 1) as f64) * 0.25,
                g_cost: item.g_cost + 1,
                seq,
                facts: state_owned,
                path: nxt_path,
            });
        }
        if best_path.is_some() && best_dist <= 1e-9 {
            break;
        }
    }

    best_path.map(|p| (p, best_dist))
}

/// Stochastic Shortest-Path (SSP) Bellman risk-backup solver over empirical displacement kernels.
#[allow(clippy::too_many_arguments)]
pub fn run_stochastic_shortest_path(
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    target_cells: &[(usize, usize)],
    obstacles: &[bool],
    lethal_costs: &[f64],
    action_kernels: &[Vec<(i32, i32, f64)>],
    first_blocked: &[bool],
    adj_only: bool,
    step_stride: i32,
    max_iters: usize,
    max_plan_len: usize,
) -> Option<Vec<usize>> {
    let n_sq = height * width;
    if height == 0
        || width == 0
        || start_r >= height
        || start_c >= width
        || obstacles.len() != n_sq
        || lethal_costs.len() != n_sq
        || action_kernels.is_empty()
        || first_blocked.len() != action_kernels.len()
        || max_plan_len == 0
    {
        return None;
    }
    for &cost in lethal_costs {
        if !cost.is_finite() || cost < 0.0 {
            return None;
        }
    }
    for kernel in action_kernels {
        if kernel.is_empty() {
            continue;
        }
        let mut p_sum = 0.0_f64;
        for &(_, _, prob) in kernel {
            if !prob.is_finite() || prob < 0.0 {
                return None;
            }
            p_sum += prob;
        }
        if (p_sum - 1.0).abs() > 1e-3 {
            return None;
        }
    }

    let h_i = height as i32;
    let w_i = width as i32;
    let mut is_goal_sq = vec![false; n_sq];
    if adj_only {
        for r in 0..height {
            for c in 0..width {
                let sq = r * width + c;
                if obstacles[sq] || lethal_costs[sq] > 0.0 {
                    continue;
                }
                if target_cells.iter().any(|&(tr, tc)| {
                    is_axial_adjacent(r as i32, c as i32, tr as i32, tc as i32, step_stride)
                }) {
                    is_goal_sq[sq] = true;
                }
            }
        }
    } else {
        for &(tr, tc) in target_cells {
            if tr < height && tc < width {
                let sq = tr * width + tc;
                if !obstacles[sq] && lethal_costs[sq] <= 0.0 {
                    is_goal_sq[sq] = true;
                }
            }
        }
    }

    if !is_goal_sq.iter().any(|&g| g) {
        return None;
    }

    let inf = 1_000_000.0_f64;
    let start_sq = start_r * width + start_c;
    if is_goal_sq[start_sq] {
        return None;
    }
    let mut val = vec![inf; n_sq];
    for sq in 0..n_sq {
        if is_goal_sq[sq] {
            val[sq] = 0.0;
        }
    }

    let eval_q = |sq: usize, a_idx: usize, v: &[f64]| -> f64 {
        let cr = (sq / width) as i32;
        let cc = (sq % width) as i32;
        let kernel = &action_kernels[a_idx];
        if kernel.is_empty() {
            return inf;
        }
        let mut p_stay = 0.0_f64;
        let mut exp_non_stay = 0.0_f64;
        for &(dr, dc, prob) in kernel {
            if prob <= 0.0 {
                continue;
            }
            if dr == 0 && dc == 0 {
                p_stay += prob;
                continue;
            }
            let nr = cr + dr;
            let nc = cc + dc;
            if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                p_stay += prob;
                continue;
            }
            let nxt_sq = (nr as usize) * width + (nc as usize);
            if obstacles[nxt_sq] {
                p_stay += prob;
            } else if lethal_costs[nxt_sq] > 0.0 {
                exp_non_stay += prob * lethal_costs[nxt_sq];
            } else if is_goal_sq[nxt_sq] {
                exp_non_stay += 0.0;
            } else {
                exp_non_stay += prob * v[nxt_sq];
            }
        }
        if p_stay >= 0.999 {
            return inf;
        }
        ((1.0 + exp_non_stay) / (1.0 - p_stay)).min(inf)
    };

    let iters = max_iters.max(1);
    for _ in 0..iters {
        let mut max_delta = 0.0_f64;
        for sq in 0..n_sq {
            if obstacles[sq] || lethal_costs[sq] > 0.0 || is_goal_sq[sq] {
                continue;
            }
            let mut best_q = inf;
            for a_idx in 0..action_kernels.len() {
                let q = eval_q(sq, a_idx, &val);
                if q < best_q {
                    best_q = q;
                }
            }
            let delta = (val[sq] - best_q).abs();
            if delta > max_delta {
                max_delta = delta;
            }
            val[sq] = best_q;
        }
        if max_delta < 1e-3 {
            break;
        }
    }

    let nominal_delta = |a_idx: usize| -> Option<(i32, i32)> {
        action_kernels[a_idx]
            .iter()
            .copied()
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal))
            .map(|(dr, dc, _)| (dr, dc))
    };

    let mut path = Vec::new();
    let mut cur_sq = start_sq;
    let mut seen_rollout = vec![false; n_sq];
    seen_rollout[cur_sq] = true;
    let mut reached_goal = false;

    for step_idx in 0..max_plan_len {
        let mut best_a = usize::MAX;
        let mut best_q = inf;
        let mut best_nxt = usize::MAX;
        let cr = (cur_sq / width) as i32;
        let cc = (cur_sq % width) as i32;
        for (a_idx, &blk) in first_blocked.iter().enumerate() {
            if step_idx == 0 && blk {
                continue;
            }
            let Some((dr, dc)) = nominal_delta(a_idx) else {
                continue;
            };
            let nr = cr + dr;
            let nc = cc + dc;
            if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                continue;
            }
            let nxt_sq = (nr as usize) * width + (nc as usize);
            if obstacles[nxt_sq] || lethal_costs[nxt_sq] > 0.0 || seen_rollout[nxt_sq] {
                continue;
            }
            let q = eval_q(cur_sq, a_idx, &val);
            if q < best_q - 1e-9 {
                best_q = q;
                best_a = a_idx;
                best_nxt = nxt_sq;
            }
        }
        if best_a == usize::MAX || best_nxt == usize::MAX || best_q >= 0.9 * inf {
            break;
        }
        path.push(best_a);
        if is_goal_sq[best_nxt] {
            reached_goal = true;
            break;
        }
        seen_rollout[best_nxt] = true;
        cur_sq = best_nxt;
    }

    if !reached_goal || path.is_empty() {
        None
    } else {
        Some(path)
    }
}

pub type WeightedCutSetOutput = (
    bool,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
    Vec<(usize, usize, usize, usize, f64)>,
);

pub type WeightedMinCutOutput = (
    f64,
    Vec<((usize, usize), (usize, usize))>,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
    Vec<(usize, usize)>,
);

/// Pure Layer-0 weighted topological cut-set discovery over a 2D lattice.
#[allow(clippy::too_many_arguments)]
pub fn run_weighted_cut_set(
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    goal_r: usize,
    goal_c: usize,
    blocked: &[bool],
    node_capacities: &[f64],
    deltas: &[(i32, i32)],
    goal_tolerance: f64,
) -> Result<WeightedCutSetOutput, String> {
    let n_sq = height
        .checked_mul(width)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if height == 0 || width == 0 {
        return Err("height and width must be > 0".to_string());
    }
    if blocked.len() != n_sq {
        return Err(format!(
            "blocked length {} does not match height*width {}",
            blocked.len(),
            n_sq
        ));
    }
    if !node_capacities.is_empty() && node_capacities.len() != n_sq {
        return Err(format!(
            "node_capacities length {} does not match height*width {}",
            node_capacities.len(),
            n_sq
        ));
    }
    if start_r >= height || start_c >= width || goal_r >= height || goal_c >= width {
        return Err("start or goal coordinates out of grid bounds".to_string());
    }

    let h_i = height as i32;
    let w_i = width as i32;
    let start_sq = start_r * width + start_c;
    let goal_sq = goal_r * width + goal_c;

    let mut norm_deltas: Vec<(i32, i32)> = Vec::with_capacity(deltas.len().max(4));
    for &(dr, dc) in deltas {
        if (dr != 0 || dc != 0) && !norm_deltas.contains(&(dr, dc)) {
            norm_deltas.push((dr, dc));
        }
    }

    let bfs_component =
        |seed_sq: usize, allow_seed_if_blocked: bool| -> (Vec<bool>, Vec<(usize, usize)>) {
            let mut visited = vec![false; n_sq];
            let mut comp = Vec::new();
            if blocked[seed_sq] && !allow_seed_if_blocked {
                return (visited, comp);
            }
            let mut q = VecDeque::new();
            visited[seed_sq] = true;
            q.push_back(seed_sq);
            while let Some(sq) = q.pop_front() {
                let r = sq / width;
                let c = sq % width;
                comp.push((r, c));
                for &(dr, dc) in &norm_deltas {
                    let nr = r as i32 + dr;
                    let nc = c as i32 + dc;
                    if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                        continue;
                    }
                    let n_sq_idx = (nr as usize) * width + (nc as usize);
                    if visited[n_sq_idx] {
                        continue;
                    }
                    if blocked[n_sq_idx] && !(allow_seed_if_blocked && n_sq_idx == seed_sq) {
                        continue;
                    }
                    visited[n_sq_idx] = true;
                    q.push_back(n_sq_idx);
                }
            }
            (visited, comp)
        };

    let (in_start, mut c_start) = bfs_component(start_sq, false);
    let (in_goal, mut c_goal) = bfs_component(goal_sq, true);

    let tol = if goal_tolerance.is_finite() && goal_tolerance > 0.0 {
        goal_tolerance
    } else {
        1.5
    };
    let goal_reached = in_start[goal_sq]
        || c_start.iter().any(|&(r, c)| {
            let dr = (r as f64) - (goal_r as f64);
            let dc = (c as f64) - (goal_c as f64);
            dr.hypot(dc) < tol
        });

    c_start.sort_unstable();
    c_goal.sort_unstable();

    if goal_reached {
        return Ok((false, c_start, c_goal, Vec::new()));
    }

    let scan_deltas: Vec<(i32, i32)> = if norm_deltas.is_empty() {
        vec![(-1, 0), (1, 0), (0, -1), (0, 1)]
    } else {
        norm_deltas.clone()
    };

    let mut rev_deltas: Vec<(i32, i32)> = Vec::new();
    for &(dr, dc) in &scan_deltas {
        if !rev_deltas.contains(&(-dr, -dc)) {
            rev_deltas.push((-dr, -dc));
        }
    }
    for &(dr, dc) in &scan_deltas {
        if !rev_deltas.contains(&(dr, dc)) {
            rev_deltas.push((dr, dc));
        }
    }
    for d in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        if !rev_deltas.contains(&d) {
            rev_deltas.push(d);
        }
    }

    let mut approach_for_blocked = vec![usize::MAX; n_sq];
    let mut cut_entries: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
    for &(r, c) in &c_start {
        let u_sq = r * width + c;
        for &(dr, dc) in &scan_deltas {
            let nr = r as i32 + dr;
            let nc = c as i32 + dc;
            if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                continue;
            }
            let b_r = nr as usize;
            let b_c = nc as usize;
            let b_sq = b_r * width + b_c;
            if !blocked[b_sq] {
                continue;
            }
            let adj_goal = rev_deltas.iter().any(|&(gdr, gdc)| {
                let gr2 = nr + gdr;
                let gc2 = nc + gdc;
                gr2 >= 0
                    && gr2 < h_i
                    && gc2 >= 0
                    && gc2 < w_i
                    && in_goal[(gr2 as usize) * width + (gc2 as usize)]
            });
            if adj_goal && approach_for_blocked[b_sq] == usize::MAX {
                approach_for_blocked[b_sq] = u_sq;
                let cap = if !node_capacities.is_empty()
                    && node_capacities[b_sq].is_finite()
                    && node_capacities[b_sq] > 0.0
                {
                    node_capacities[b_sq]
                } else {
                    1.0
                };
                cut_entries.push((b_r, b_c, r, c, cap));
            }
        }
    }
    cut_entries.sort_by_key(|&(gr, gc, _, _, _)| (gr, gc));
    Ok((true, c_start, c_goal, cut_entries))
}

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: f64,
    orig_cap: f64,
}

/// Pure Layer-0 weighted s-t min-cut / max-flow solver via Dinic's algorithm.
#[allow(clippy::too_many_arguments)]
pub fn run_weighted_min_cut(
    height: usize,
    width: usize,
    start_r: usize,
    start_c: usize,
    goal_r: usize,
    goal_c: usize,
    traversable: &[bool],
    blocked: &[bool],
    node_capacities: &[f64],
) -> Result<WeightedMinCutOutput, String> {
    let n_sq = height
        .checked_mul(width)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if height == 0 || width == 0 {
        return Err("height and width must be > 0".to_string());
    }
    if traversable.len() != n_sq || blocked.len() != n_sq {
        return Err(format!(
            "traversable ({}) and blocked ({}) lengths must match height*width ({})",
            traversable.len(),
            blocked.len(),
            n_sq
        ));
    }
    if !node_capacities.is_empty() && node_capacities.len() != n_sq {
        return Err(format!(
            "node_capacities length {} does not match height*width {}",
            node_capacities.len(),
            n_sq
        ));
    }
    if start_r >= height || start_c >= width || goal_r >= height || goal_c >= width {
        return Err("start or goal coordinates out of grid bounds".to_string());
    }

    let start_sq = start_r * width + start_c;
    let goal_sq = goal_r * width + goal_c;
    let active: Vec<bool> = (0..n_sq).map(|i| traversable[i] || blocked[i]).collect();

    if !active[start_sq] || !active[goal_sq] || start_sq == goal_sq {
        let mut sink_partition = Vec::with_capacity(n_sq);
        for (sq, &is_act) in active.iter().enumerate() {
            if is_act && sq != start_sq {
                sink_partition.push((sq / width, sq % width));
            }
        }
        return Ok((
            0.0,
            Vec::new(),
            vec![(start_r, start_c)],
            sink_partition,
            Vec::new(),
        ));
    }

    const INF_CAP: f64 = 1000.0;
    let node_cap = |sq: usize| -> f64 {
        if !blocked[sq] {
            INF_CAP
        } else if !node_capacities.is_empty()
            && node_capacities[sq].is_finite()
            && node_capacities[sq] > 0.0
        {
            node_capacities[sq]
        } else {
            1.0
        }
    };

    let mut adj: Vec<Vec<FlowEdge>> = vec![Vec::new(); n_sq];
    let h_i = height as i32;
    let w_i = width as i32;
    for sq in 0..n_sq {
        if !active[sq] {
            continue;
        }
        let r = (sq / width) as i32;
        let c = (sq % width) as i32;
        for &(dr, dc) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
            let nr = r + dr;
            let nc = c + dc;
            if nr < 0 || nr >= h_i || nc < 0 || nc >= w_i {
                continue;
            }
            let n_sq_idx = (nr as usize) * width + (nc as usize);
            if !active[n_sq_idx] {
                continue;
            }
            let cap = if !blocked[sq] && !blocked[n_sq_idx] {
                INF_CAP
            } else {
                node_cap(sq).min(node_cap(n_sq_idx))
            };
            let fwd_idx = adj[sq].len();
            let rev_idx = adj[n_sq_idx].len();
            adj[sq].push(FlowEdge {
                to: n_sq_idx,
                rev: rev_idx,
                cap,
                orig_cap: cap,
            });
            adj[n_sq_idx].push(FlowEdge {
                to: sq,
                rev: fwd_idx,
                cap: 0.0,
                orig_cap: 0.0,
            });
        }
    }

    let mut level = vec![-1i32; n_sq];
    let mut ptr = vec![0usize; n_sq];
    let mut bfs_q = VecDeque::with_capacity(n_sq.min(256));

    let bfs_level = |adj_ref: &[Vec<FlowEdge>], lvl: &mut [i32], q: &mut VecDeque<usize>| -> bool {
        lvl.fill(-1);
        q.clear();
        lvl[start_sq] = 0;
        q.push_back(start_sq);
        while let Some(u) = q.pop_front() {
            let next_lvl = lvl[u] + 1;
            for e in &adj_ref[u] {
                if e.cap > 1e-6 && lvl[e.to] < 0 {
                    lvl[e.to] = next_lvl;
                    q.push_back(e.to);
                }
            }
        }
        lvl[goal_sq] >= 0
    };

    fn dinic_dfs(
        u: usize,
        goal_sq: usize,
        pushed: f64,
        adj: &mut [Vec<FlowEdge>],
        level: &[i32],
        ptr: &mut [usize],
    ) -> f64 {
        if pushed <= 1e-9 || u == goal_sq {
            return pushed;
        }
        while ptr[u] < adj[u].len() {
            let idx = ptr[u];
            let to = adj[u][idx].to;
            let cap = adj[u][idx].cap;
            if level[to] == level[u] + 1 && cap > 1e-6 {
                let tr = dinic_dfs(to, goal_sq, pushed.min(cap), adj, level, ptr);
                if tr > 1e-9 {
                    let rev = adj[u][idx].rev;
                    adj[u][idx].cap -= tr;
                    adj[to][rev].cap += tr;
                    return tr;
                }
            }
            ptr[u] += 1;
        }
        0.0
    }

    let mut max_flow = 0.0_f64;
    while bfs_level(&adj, &mut level, &mut bfs_q) {
        ptr.fill(0);
        loop {
            let pushed = dinic_dfs(start_sq, goal_sq, 1e12, &mut adj, &level, &mut ptr);
            if pushed <= 1e-9 {
                break;
            }
            max_flow += pushed;
            if max_flow > 10_000.0 {
                break;
            }
        }
        if max_flow > 10_000.0 {
            break;
        }
    }

    // Residual BFS for source partition S and sink partition T
    let mut in_source = vec![false; n_sq];
    let mut reach_q = VecDeque::with_capacity(n_sq.min(256));
    in_source[start_sq] = true;
    reach_q.push_back(start_sq);
    while let Some(u) = reach_q.pop_front() {
        for e in &adj[u] {
            if e.cap > 1e-6 && !in_source[e.to] {
                in_source[e.to] = true;
                reach_q.push_back(e.to);
            }
        }
    }

    let mut source_partition = Vec::new();
    let mut sink_partition = Vec::new();
    let mut cut_edges = Vec::new();
    let mut critical_flags = vec![false; n_sq];

    for sq in 0..n_sq {
        if !active[sq] {
            continue;
        }
        let coord = (sq / width, sq % width);
        if in_source[sq] {
            source_partition.push(coord);
            for e in &adj[sq] {
                if !in_source[e.to] && e.orig_cap > 0.0 {
                    cut_edges.push((coord, (e.to / width, e.to % width)));
                    if blocked[sq] {
                        critical_flags[sq] = true;
                    }
                    if blocked[e.to] {
                        critical_flags[e.to] = true;
                    }
                }
            }
        } else {
            sink_partition.push(coord);
        }
    }

    let critical_cut_cells: Vec<(usize, usize)> = (0..n_sq)
        .filter(|&sq| critical_flags[sq])
        .map(|sq| (sq / width, sq % width))
        .collect();

    Ok((
        max_flow,
        cut_edges,
        source_partition,
        sink_partition,
        critical_cut_cells,
    ))
}

pub type BettiInvariantsOutput = (
    usize,
    usize,
    i64,
    Vec<Vec<(usize, usize)>>,
    Vec<(usize, usize)>,
);

/// Pure Layer-0 persistent homology invariants, iterative Tarjan bottlenecks, and cavities.
pub fn run_betti_invariants(
    height: usize,
    width: usize,
    traversable: &[bool],
) -> Result<BettiInvariantsOutput, String> {
    let n_sq = height
        .checked_mul(width)
        .ok_or_else(|| "grid dimensions overflow".to_string())?;
    if height == 0 || width == 0 {
        return Err("height and width must be > 0".to_string());
    }
    if traversable.len() != n_sq {
        return Err(format!(
            "traversable length {} does not match height*width {}",
            traversable.len(),
            n_sq
        ));
    }

    let mut vert_count = 0usize;
    for &is_t in traversable {
        if is_t {
            vert_count += 1;
        }
    }
    if vert_count == 0 {
        return Ok((0, 0, 0, Vec::new(), Vec::new()));
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_sq];
    let mut edge_count = 0usize;
    for r in 0..height {
        for c in 0..width {
            let u = r * width + c;
            if !traversable[u] {
                continue;
            }
            if c + 1 < width {
                let v = u + 1;
                if traversable[v] {
                    adj[u].push(v);
                    adj[v].push(u);
                    edge_count += 1;
                }
            }
            if r + 1 < height {
                let v = u + width;
                if traversable[v] {
                    adj[u].push(v);
                    adj[v].push(u);
                    edge_count += 1;
                }
            }
        }
    }

    // 1. Connected components (b_0)
    let mut visited = vec![false; n_sq];
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut bfs_q = VecDeque::new();
    for u in 0..n_sq {
        if traversable[u] && !visited[u] {
            let mut comp = Vec::new();
            visited[u] = true;
            bfs_q.push_back(u);
            while let Some(curr) = bfs_q.pop_front() {
                comp.push(curr);
                for &nbr in &adj[curr] {
                    if !visited[nbr] {
                        visited[nbr] = true;
                        bfs_q.push_back(nbr);
                    }
                }
            }
            components.push(comp);
        }
    }

    let b_0 = components.len();
    let chi = (vert_count as i64) - (edge_count as i64);
    let b_1 = (edge_count + b_0).saturating_sub(vert_count);

    // 2. Iterative Tarjan articulation points (bottlenecks)
    let mut is_bottleneck = vec![false; n_sq];
    let mut tin = vec![0usize; n_sq];
    let mut low = vec![0usize; n_sq];
    let mut timer = 0usize;
    let mut stack: Vec<(usize, usize, usize, usize)> = Vec::new();

    for comp in &components {
        if comp.is_empty() {
            continue;
        }
        let root = comp[0];
        timer += 1;
        tin[root] = timer;
        low[root] = timer;
        stack.push((root, usize::MAX, 0, 0));

        while let Some(&(u, p, edge_idx, children)) = stack.last() {
            if edge_idx < adj[u].len() {
                let v = adj[u][edge_idx];
                if let Some(top) = stack.last_mut() {
                    top.2 = edge_idx + 1;
                }
                if v == p {
                    continue;
                }
                if tin[v] != 0 {
                    low[u] = low[u].min(tin[v]);
                } else {
                    timer += 1;
                    tin[v] = timer;
                    low[v] = timer;
                    stack.push((v, u, 0, 0));
                }
            } else {
                stack.pop();
                if p == usize::MAX {
                    if children > 1 {
                        is_bottleneck[u] = true;
                    }
                } else if let Some(parent_frame) = stack.last_mut() {
                    let pu = parent_frame.0;
                    let pp = parent_frame.1;
                    low[pu] = low[pu].min(low[u]);
                    if low[u] >= tin[pu] && pp != usize::MAX {
                        is_bottleneck[pu] = true;
                    }
                    parent_frame.3 += 1;
                }
            }
        }
    }

    let bottlenecks: Vec<(usize, usize)> = (0..n_sq)
        .filter(|&sq| is_bottleneck[sq])
        .map(|sq| (sq / width, sq % width))
        .collect();

    // 3. Dead-end cavities (walking from degree <= 1 nodes while degree <= 2 and non-bottleneck)
    let mut seen_cavities: HashSet<Vec<usize>> = HashSet::new();
    let mut cavities: Vec<Vec<(usize, usize)>> = Vec::new();
    for de in 0..n_sq {
        if !traversable[de] || adj[de].len() > 1 {
            continue;
        }
        let mut cavity_sq: Vec<usize> = Vec::new();
        let mut in_cav: HashSet<usize> = HashSet::new();
        let mut curr = de;
        let mut prev = usize::MAX;
        while !is_bottleneck[curr] && adj[curr].len() <= 2 {
            if !in_cav.insert(curr) {
                break;
            }
            cavity_sq.push(curr);
            let next_cell = adj[curr].iter().copied().find(|&n| n != prev);
            let Some(nxt) = next_cell else {
                break;
            };
            prev = curr;
            curr = nxt;
        }
        if !cavity_sq.is_empty() {
            let mut key = cavity_sq.clone();
            key.sort_unstable();
            if seen_cavities.insert(key) {
                cavities.push(
                    cavity_sq
                        .into_iter()
                        .map(|sq| (sq / width, sq % width))
                        .collect(),
                );
            }
        }
    }

    Ok((b_0, b_1, chi, cavities, bottlenecks))
}

/// Bounded BFS over a compacted transition graph to recover `best_goal_node` or strictly lower goal distance.
#[allow(clippy::too_many_arguments)]
pub fn run_goal_descent_bfs(
    adj: &[Vec<(usize, i32, bool)>],
    goal_dists: &[f64],
    visit_counts: &[usize],
    start_node: usize,
    curr_gdist: f64,
    best_goal_node: usize,
    has_regression: bool,
    max_depth: usize,
    max_expansions: usize,
    max_visit_count: usize,
) -> Result<Option<Vec<i32>>, String> {
    let n = adj.len();
    if n == 0 || start_node >= n {
        return Err(format!(
            "invalid start_node {} for graph with {} nodes",
            start_node, n
        ));
    }
    if goal_dists.len() != n || visit_counts.len() != n {
        return Err(format!(
            "length mismatch: n={}, goal_dists={}, visit_counts={}",
            n,
            goal_dists.len(),
            visit_counts.len()
        ));
    }
    if !curr_gdist.is_finite() || max_depth == 0 || max_expansions == 0 {
        return Ok(None);
    }

    let mut visited = vec![false; n];
    let mut parent_node = vec![usize::MAX; n];
    let mut parent_edge = vec![-1i32; n];
    let mut depth_arr = vec![0usize; n];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(n.min(256));

    visited[start_node] = true;
    queue.push_back(start_node);
    let mut pops = 0usize;
    let mut best_recovery: Option<(f64, usize, usize)> = None; // (dist, len, target_node)

    while let Some(u) = queue.pop_front() {
        if pops >= max_expansions {
            break;
        }
        pops += 1;
        let d = depth_arr[u];
        if u != start_node {
            let cur_d = goal_dists[u];
            if cur_d.is_finite() && cur_d < curr_gdist - 1e-6 {
                let priority_match = u == best_goal_node;
                let better = match best_recovery {
                    None => true,
                    Some((bd, _, _)) => (cur_d < bd - 1e-6) || (priority_match && !has_regression),
                };
                if better {
                    best_recovery = Some((cur_d, d, u));
                }
                if priority_match || d == 1 {
                    break;
                }
            }
        }
        if d >= max_depth {
            continue;
        }
        for &(v, edge_id, first_ok) in &adj[u] {
            if v >= n || visited[v] || visit_counts[v] >= max_visit_count {
                continue;
            }
            if u == start_node && !first_ok {
                continue;
            }
            visited[v] = true;
            parent_node[v] = u;
            parent_edge[v] = edge_id;
            depth_arr[v] = d + 1;
            queue.push_back(v);
        }
    }

    let Some((_, len, target)) = best_recovery else {
        return Ok(None);
    };
    let mut path = Vec::with_capacity(len);
    let mut cur = target;
    while cur != start_node {
        path.push(parent_edge[cur]);
        cur = parent_node[cur];
    }
    path.reverse();
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use super::{
        run_betti_invariants, run_goal_descent_bfs, run_weighted_cut_set, run_weighted_min_cut,
    };

    #[test]
    fn test_weighted_cut_set_unweighted_and_weighted() {
        let h = 6usize;
        let w = 6usize;
        let mut blocked = vec![false; h * w];
        for r in 0..h {
            blocked[r * w + 3] = true;
        }
        let deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        let (part, c_start, _c_goal, cuts) =
            run_weighted_cut_set(h, w, 2, 1, 2, 5, &blocked, &[], &deltas, 1.5).unwrap();
        assert!(part);
        assert_eq!(c_start.len(), 18);
        assert_eq!(cuts.len(), h);
        assert!(cuts
            .iter()
            .all(|&(_, gc, _, _, cap)| gc == 3 && (cap - 1.0).abs() < 1e-9));

        // Now mark (4, 3) as a low-capacity gate
        let mut caps = vec![1.0; h * w];
        caps[4 * w + 3] = 0.2;
        let (_, _, _, w_cuts) =
            run_weighted_cut_set(h, w, 2, 1, 2, 5, &blocked, &caps, &deltas, 1.5).unwrap();
        let best = w_cuts
            .iter()
            .min_by(|a, b| a.4.partial_cmp(&b.4).unwrap())
            .unwrap();
        assert_eq!((best.0, best.1), (4, 3));
    }

    #[test]
    fn test_weighted_min_cut_capacity_follows_node_weights() {
        let h = 4usize;
        let w = 5usize;
        let mut blocked = vec![false; h * w];
        for r in 0..h {
            blocked[r * w + 2] = true;
        }
        let traversable: Vec<bool> = blocked.iter().map(|&b| !b).collect();
        let mut caps = vec![2.0; h * w];
        caps[w + 2] = 0.25;
        let (max_flow, cut_edges, _, _, crit) =
            run_weighted_min_cut(h, w, 1, 0, 1, 4, &traversable, &blocked, &caps).unwrap();
        // 3 rows @ 2.0 + 1 row @ 0.25 = 6.25
        assert!((max_flow - 6.25).abs() < 1e-6);
        assert!(!cut_edges.is_empty());
        assert!(crit.contains(&(1, 2)));
    }

    #[test]
    fn test_betti_invariants_corridor_and_loop() {
        let trav_corridor = vec![true; 2500];
        let (b0, b1, chi, cavities, bottlenecks) =
            run_betti_invariants(1, 2500, &trav_corridor).unwrap();
        assert_eq!(b0, 1);
        assert_eq!(b1, 0);
        assert_eq!(chi, 1);
        assert_eq!(bottlenecks.len(), 2498);
        assert!(!cavities.is_empty());

        // 3x3 hollow loop has V=8, E=8 -> b0=1, b1=1, chi=0
        let mut loop_grid = vec![true; 9];
        loop_grid[4] = false;
        let (b0_l, b1_l, chi_l, cav_l, bn_l) = run_betti_invariants(3, 3, &loop_grid).unwrap();
        assert_eq!(b0_l, 1);
        assert_eq!(b1_l, 1);
        assert_eq!(chi_l, 0);
        assert!(cav_l.is_empty());
        assert!(bn_l.is_empty());
    }

    #[test]
    fn test_goal_descent_bfs_finds_multi_hop_recovery() {
        let adj = vec![
            vec![(1, 10, true)],
            vec![(2, 11, true)],
            vec![(3, 12, true)],
            vec![],
        ];
        let gd = vec![5.0, 5.0, 5.0, 1.0];
        let visits = vec![0, 0, 0, 0];
        let res = run_goal_descent_bfs(&adj, &gd, &visits, 0, 5.0, 3, false, 10, 1024, 4).unwrap();
        assert_eq!(res, Some(vec![10, 11, 12]));
    }
}
