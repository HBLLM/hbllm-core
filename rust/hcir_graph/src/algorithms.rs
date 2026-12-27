//! Pure-Rust spatial and hashing algorithms for the HCIR graph substrate.
//!
//! Zero PyO3 or Python dependencies. Safe to link into standalone Rust binaries,
//! mobile targets, and CLI tools compiled with `--no-default-features`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};

/// Canonical BLAKE3 hashing of arbitrary byte buffers (grids, AST chunks, state diffs).
pub fn blake3_hash(data: &[u8]) -> String {
    blake3::hash(data).to_hex().to_string()
}

/// Fast BFS connected components labeling for 2D spatial lattices.
pub fn topological_connected_components(
    height: usize,
    width: usize,
    barriers: Vec<(usize, usize)>,
) -> Vec<Vec<(usize, usize)>> {
    if height == 0 || width == 0 {
        return Vec::new();
    }

    let mut is_barrier = vec![false; height * width];
    for (r, c) in barriers {
        if r < height && c < width {
            is_barrier[r * width + c] = true;
        }
    }

    let mut visited = vec![false; height * width];
    let mut components = Vec::new();
    let mut queue = VecDeque::new();

    for r in 0..height {
        for c in 0..width {
            let idx = r * width + c;
            if is_barrier[idx] || visited[idx] {
                continue;
            }

            let mut comp = Vec::new();
            visited[idx] = true;
            queue.push_back((r, c));

            while let Some((curr_r, curr_c)) = queue.pop_front() {
                comp.push((curr_r, curr_c));

                if curr_r > 0 {
                    let nidx = (curr_r - 1) * width + curr_c;
                    if !is_barrier[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((curr_r - 1, curr_c));
                    }
                }
                if curr_r + 1 < height {
                    let nidx = (curr_r + 1) * width + curr_c;
                    if !is_barrier[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((curr_r + 1, curr_c));
                    }
                }
                if curr_c > 0 {
                    let nidx = curr_r * width + (curr_c - 1);
                    if !is_barrier[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((curr_r, curr_c - 1));
                    }
                }
                if curr_c + 1 < width {
                    let nidx = curr_r * width + (curr_c + 1);
                    if !is_barrier[nidx] && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back((curr_r, curr_c + 1));
                    }
                }
            }

            components.push(comp);
        }
    }

    components
}

/// Sweeps forward space-time collision cones against a target position over a time horizon.
/// Returns the earliest time_step (1-indexed) where an intercept occurs within clearance distance,
/// or `None` if no collision occurs within `max_horizon`.
///
/// `trajectories`: `Vec<(init_r, init_c, vel_r, vel_c, max_steps)>`
pub fn fast_collision_cone_sweep(
    trajectories: Vec<(i32, i32, i32, i32, usize)>,
    target_pos: (i32, i32),
    max_horizon: usize,
    clearance: i32,
) -> Option<usize> {
    let (tr, tc) = target_pos;
    for step in 1..=max_horizon {
        let step_i32 = step as i32;
        for &(r0, c0, vr, vc, max_s) in &trajectories {
            if max_s > 0 && step > max_s {
                continue;
            }
            let pos_r = r0 + vr * step_i32;
            let pos_c = c0 + vc * step_i32;
            let dr = (pos_r - tr).abs();
            let dc = (pos_c - tc).abs();
            if dr <= clearance && dc <= clearance {
                return Some(step);
            }
        }
    }
    None
}

#[derive(Copy, Clone, PartialEq)]
struct AStarNode {
    cost: f64,
    f_score: f64,
    r: usize,
    c: usize,
}

impl Eq for AStarNode {}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .partial_cmp(&self.f_score)
            .unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes the optimal geodesic collision-free path on a 2D grid via accelerated A*.
#[allow(clippy::too_many_arguments)]
pub fn fast_geodesic_astar(
    height: usize,
    width: usize,
    start: (usize, usize),
    goal: (usize, usize),
    barriers: Vec<(usize, usize)>,
    step_size: Option<usize>,
    max_iterations: Option<usize>,
    allow_partial: Option<bool>,
    standoff_goal: Option<bool>,
) -> Vec<(usize, usize)> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let (sr, sc) = start;
    let (gr, gc) = goal;
    if sr >= height || sc >= width || gr >= height || gc >= width {
        return Vec::new();
    }

    let partial_ok = allow_partial.unwrap_or(false);
    let standoff = standoff_goal.unwrap_or(false);
    let step = step_size.unwrap_or(1).max(1);
    let max_iter = max_iterations.unwrap_or(3500);

    let mut is_barrier = vec![false; height * width];
    for (r, c) in barriers {
        if r < height && c < width {
            is_barrier[r * width + c] = true;
        }
    }

    let start_idx = sr * width + sc;
    if is_barrier[start_idx] {
        return Vec::new();
    }
    if start == goal {
        return vec![start];
    }

    let goal_idx = gr * width + gc;
    if !standoff && is_barrier[goal_idx] && !partial_ok {
        return Vec::new();
    }

    let is_reached = |r: usize, c: usize| -> bool {
        if (r, c) == goal && !is_barrier[goal_idx] {
            return true;
        }
        if standoff && is_barrier[goal_idx] {
            let dr = r.abs_diff(gr);
            let dc = c.abs_diff(gc);
            return dr + dc <= step;
        }
        false
    };

    if is_reached(sr, sc) {
        return vec![start];
    }

    let heuristic = |r: usize, c: usize| -> f64 {
        let dr = (gr as f64) - (r as f64);
        let dc = (gc as f64) - (c as f64);
        (dr * dr + dc * dc).sqrt()
    };

    let mut g_score = vec![f64::INFINITY; height * width];
    let mut came_from = vec![usize::MAX; height * width];
    let mut heap = BinaryHeap::new();

    g_score[start_idx] = 0.0;
    heap.push(AStarNode {
        cost: 0.0,
        f_score: heuristic(sr, sc),
        r: sr,
        c: sc,
    });

    let mut best_r = sr;
    let mut best_c = sc;
    let mut min_h = heuristic(sr, sc);
    let mut iters = 0;

    let deltas: [(i32, i32); 4] = [
        (-(step as i32), 0),
        (step as i32, 0),
        (0, -(step as i32)),
        (0, step as i32),
    ];

    let h_i = height as i32;
    let w_i = width as i32;

    while let Some(current) = heap.pop() {
        let curr_idx = current.r * width + current.c;
        if current.cost > g_score[curr_idx] {
            continue;
        }
        iters += 1;
        if iters > max_iter {
            break;
        }

        if is_reached(current.r, current.c) {
            let mut path = Vec::new();
            let mut curr = curr_idx;
            path.push((curr / width, curr % width));
            while came_from[curr] != usize::MAX {
                curr = came_from[curr];
                path.push((curr / width, curr % width));
            }
            path.reverse();
            return path;
        }

        let h_curr = heuristic(current.r, current.c);
        if h_curr < min_h {
            min_h = h_curr;
            best_r = current.r;
            best_c = current.c;
        }

        for &(dr, dc) in &deltas {
            let nr_i = (current.r as i32) + dr;
            let nc_i = (current.c as i32) + dc;
            if nr_i < 0 || nr_i >= h_i || nc_i < 0 || nc_i >= w_i {
                continue;
            }
            // Verify every swept intermediate cell when step > 1
            let sgn_r = dr.signum();
            let sgn_c = dc.signum();
            let mut swept_ok = true;
            for k in 1..=(step as i32) {
                let sr_i = (current.r as i32) + sgn_r * k;
                let sc_i = (current.c as i32) + sgn_c * k;
                if sr_i < 0 || sr_i >= h_i || sc_i < 0 || sc_i >= w_i {
                    swept_ok = false;
                    break;
                }
                let sidx = (sr_i as usize) * width + (sc_i as usize);
                if is_barrier[sidx] {
                    swept_ok = false;
                    break;
                }
            }
            if !swept_ok {
                continue;
            }

            let nr = nr_i as usize;
            let nc = nc_i as usize;
            let nidx = nr * width + nc;

            let tentative_g = current.cost + (step as f64);
            if tentative_g < g_score[nidx] {
                g_score[nidx] = tentative_g;
                came_from[nidx] = curr_idx;
                let f = tentative_g + heuristic(nr, nc);
                heap.push(AStarNode {
                    cost: tentative_g,
                    f_score: f,
                    r: nr,
                    c: nc,
                });
            }
        }
    }

    if !partial_ok {
        return Vec::new();
    }

    let mut path = Vec::new();
    let mut curr = best_r * width + best_c;
    path.push((best_r, best_c));
    while came_from[curr] != usize::MAX {
        curr = came_from[curr];
        path.push((curr / width, curr % width));
    }
    path.reverse();
    path
}

#[derive(Copy, Clone, PartialEq)]
struct WeightedNode<'a> {
    dist: f64,
    id: &'a str,
}

impl Eq for WeightedNode<'_> {}

impl Ord for WeightedNode<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.id.cmp(self.id))
    }
}

impl PartialOrd for WeightedNode<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes exact Brandes (2001) betweenness centrality for all nodes.
///
/// Self-loops are ignored, undirected mode halves raw scores, and graphs with `<= 2` nodes
/// return `0.0` for every node. Matches `hbllm.hcir.algorithms.betweenness_centrality`.
pub fn betweenness_centrality(
    nodes: &[String],
    edges: &[(String, String)],
    normalized: bool,
    directed: bool,
) -> BTreeMap<String, f64> {
    let mut node_set: BTreeSet<&str> = BTreeSet::new();
    for n in nodes {
        node_set.insert(n.as_str());
    }
    let mut cb: BTreeMap<String, f64> = node_set.iter().map(|&n| (n.to_string(), 0.0)).collect();
    let n = node_set.len();
    if n <= 2 {
        return cb;
    }

    let ordered: Vec<&str> = node_set.iter().copied().collect();
    let id_to_idx: HashMap<&str, usize> =
        ordered.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, v) in edges {
        if u == v {
            continue;
        }
        if let (Some(&ui), Some(&vi)) = (id_to_idx.get(u.as_str()), id_to_idx.get(v.as_str())) {
            adj[ui].push(vi);
            if !directed {
                adj[vi].push(ui);
            }
        }
    }

    let mut scores = vec![0.0_f64; n];
    let mut stack: Vec<usize> = Vec::with_capacity(n);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut sigma = vec![0.0_f64; n];
    let mut dist = vec![-1_i64; n];
    let mut delta = vec![0.0_f64; n];
    let mut queue = VecDeque::with_capacity(n);

    for s in 0..n {
        stack.clear();
        for p in &mut preds {
            p.clear();
        }
        sigma.fill(0.0);
        dist.fill(-1);
        delta.fill(0.0);
        queue.clear();

        sigma[s] = 1.0;
        dist[s] = 0;
        queue.push_back(s);

        while let Some(v) = queue.pop_front() {
            stack.push(v);
            let dv = dist[v];
            for &w in &adj[v] {
                if dist[w] < 0 {
                    dist[w] = dv + 1;
                    queue.push_back(w);
                }
                if dist[w] == dv + 1 {
                    sigma[w] += sigma[v];
                    preds[w].push(v);
                }
            }
        }

        while let Some(w) = stack.pop() {
            let sw = sigma[w];
            if sw > 0.0 {
                let coeff = (1.0 + delta[w]) / sw;
                for &v in &preds[w] {
                    delta[v] += sigma[v] * coeff;
                }
            }
            if w != s {
                scores[w] += delta[w];
            }
        }
    }

    let mut scale = if directed { 1.0 } else { 0.5 };
    if normalized {
        let denom = ((n - 1) * (n - 2)) as f64;
        scale *= if directed { 1.0 / denom } else { 2.0 / denom };
    }
    for (idx, &id) in ordered.iter().enumerate() {
        cb.insert(id.to_string(), scores[idx] * scale);
    }
    cb
}

/// Computes closeness centrality for `source` using Dijkstra shortest paths.
///
/// Rejects negative or non-finite edge weights cleanly. Returns `0.0` if `source`
/// is missing or cannot reach any other node.
/// When `wasserman_faust` is `true`, multiplies raw closeness `k / sum_d` by the
/// reachability factor `k / (n - 1)` (matching `NativeGraphAdapter.closeness_centrality`).
pub fn closeness_centrality(
    nodes: &[String],
    weighted_edges: &[(String, String, f64)],
    source: &str,
    wasserman_faust: bool,
) -> Result<f64, String> {
    let mut node_set: BTreeSet<&str> = nodes.iter().map(String::as_str).collect();
    for (u, v, w) in weighted_edges {
        if !w.is_finite() || *w < 0.0 {
            return Err(format!("invalid edge weight {w} for ({u}, {v})"));
        }
        node_set.insert(u.as_str());
        node_set.insert(v.as_str());
    }
    let total_nodes = node_set.len();
    if total_nodes <= 1 || !node_set.contains(source) {
        return Ok(0.0);
    }
    let mut adj: HashMap<&str, Vec<(&str, f64)>> = HashMap::new();
    for (u, v, w) in weighted_edges {
        adj.entry(u.as_str()).or_default().push((v.as_str(), *w));
    }
    let mut dist: HashMap<&str, f64> = HashMap::new();
    dist.insert(source, 0.0);
    let mut heap = BinaryHeap::new();
    heap.push(WeightedNode {
        dist: 0.0,
        id: source,
    });
    while let Some(cur) = heap.pop() {
        if let Some(&best) = dist.get(cur.id) {
            if cur.dist > best {
                continue;
            }
        }
        if let Some(nbrs) = adj.get(cur.id) {
            for &(nxt, w) in nbrs {
                let nd = cur.dist + w;
                let improve = dist.get(nxt).is_none_or(|&prev| nd < prev);
                if improve {
                    dist.insert(nxt, nd);
                    heap.push(WeightedNode { dist: nd, id: nxt });
                }
            }
        }
    }
    let mut count = 0usize;
    let mut sum_d = 0.0_f64;
    for (node, d) in dist {
        if node != source && d.is_finite() {
            count += 1;
            sum_d += d;
        }
    }
    if count == 0 {
        return Ok(0.0);
    }
    if sum_d <= 0.0 {
        return Ok(if wasserman_faust { 1.0 } else { 0.0 });
    }
    let raw = (count as f64) / sum_d;
    if wasserman_faust {
        Ok(((count as f64) / ((total_nodes - 1) as f64)) * raw)
    } else {
        Ok(raw)
    }
}

/// Computes a minimum spanning tree / forest via Kruskal's algorithm (stable tie ordering).
///
/// Returns `(selected_edge_indices, total_weight)`. Rejects non-finite weights explicitly.
pub fn kruskal_mst_indices(edges: &[(String, String, f64)]) -> Result<(Vec<usize>, f64), String> {
    let mut order: Vec<usize> = Vec::with_capacity(edges.len());
    for (i, (u, v, w)) in edges.iter().enumerate() {
        if !w.is_finite() {
            return Err(format!("non-finite edge weight {w} for ({u}, {v})"));
        }
        order.push(i);
    }
    order.sort_by(|&a, &b| edges[a].2.total_cmp(&edges[b].2).then_with(|| a.cmp(&b)));

    let mut id_map: HashMap<&str, usize> = HashMap::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut rank: Vec<u8> = Vec::new();
    fn ensure_id<'a>(
        s: &'a str,
        id_map: &mut HashMap<&'a str, usize>,
        parent: &mut Vec<usize>,
        rank: &mut Vec<u8>,
    ) -> usize {
        if let Some(&idx) = id_map.get(s) {
            return idx;
        }
        let idx = parent.len();
        parent.push(idx);
        rank.push(0);
        id_map.insert(s, idx);
        idx
    }
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    let mut chosen = Vec::new();
    let mut total_weight = 0.0_f64;
    for idx in order {
        let (ref u, ref v, w) = edges[idx];
        let iu = ensure_id(u.as_str(), &mut id_map, &mut parent, &mut rank);
        let iv = ensure_id(v.as_str(), &mut id_map, &mut parent, &mut rank);
        let ru = find(&mut parent, iu);
        let rv = find(&mut parent, iv);
        if ru != rv {
            if rank[ru] < rank[rv] {
                parent[ru] = rv;
            } else if rank[ru] > rank[rv] {
                parent[rv] = ru;
            } else {
                parent[rv] = ru;
                rank[ru] += 1;
            }
            chosen.push(idx);
            total_weight += w;
        }
    }
    Ok((chosen, total_weight))
}

/// Computes minimal existing edge pairs preserving all non-reflexive reachability.
///
/// Uses iterative Tarjan SCC condensation for exact DAG reduction plus deterministic minimal
/// intra-SCC strongly-connected backbones. Rejects self-loops and cycles when `strict_dag=true`.
pub fn compute_transitive_reduction_pairs(
    nodes: &[String],
    edges: &[(String, String)],
    strict_dag: bool,
) -> Result<Vec<(String, String)>, String> {
    let mut node_set: BTreeSet<String> = nodes.iter().cloned().collect();
    let mut clean_edges: BTreeSet<(String, String)> = BTreeSet::new();
    for (u, v) in edges {
        node_set.insert(u.clone());
        node_set.insert(v.clone());
        if u == v {
            if strict_dag {
                return Err(format!(
                    "Self-loop edge ({u:?}, {u:?}) violates DAG precondition"
                ));
            }
            continue;
        }
        clean_edges.insert((u.clone(), v.clone()));
    }
    if clean_edges.is_empty() {
        return Ok(Vec::new());
    }
    let ordered: Vec<String> = node_set.into_iter().collect();
    let n = ordered.len();
    let idx_of: HashMap<&str, usize> = ordered
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, v) in &clean_edges {
        let ui = idx_of[u.as_str()];
        let vi = idx_of[v.as_str()];
        adj[ui].push(vi);
        rev_adj[vi].push(ui);
    }

    // Iterative Tarjan SCC decomposition.
    let mut next_index = 0usize;
    let mut indices: Vec<Option<usize>> = vec![None; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    for start in 0..n {
        if indices[start].is_some() {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        indices[start] = Some(next_index);
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        while let Some((v, ni)) = call_stack.last_mut() {
            let v = *v;
            if *ni < adj[v].len() {
                let w = adj[v][*ni];
                *ni += 1;
                if indices[w].is_none() {
                    indices[w] = Some(next_index);
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == indices[v].unwrap() {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    let mut scc_id = vec![0usize; n];
    for (cid, comp) in sccs.iter().enumerate() {
        if strict_dag && comp.len() > 1 {
            return Err(
                "Graph contains a cycle; transitive_reduction requires a DAG when strict_dag=true"
                    .to_string(),
            );
        }
        for &u in comp {
            scc_id[u] = cid;
        }
    }

    // 1. Exact transitive reduction over the condensed SCC DAG.
    let mut dag_edges: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    let mut dag_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); sccs.len()];
    for (u, v) in &clean_edges {
        let ui = idx_of[u.as_str()];
        let vi = idx_of[v.as_str()];
        let cu = scc_id[ui];
        let cv = scc_id[vi];
        if cu != cv {
            dag_adj[cu].insert(cv);
            dag_edges.entry((cu, cv)).or_insert((ui, vi));
        }
    }
    let mut dag_reach: Vec<HashSet<usize>> = Vec::with_capacity(sccs.len());
    for cu in 0..sccs.len() {
        let mut seen = HashSet::new();
        let mut stk: Vec<usize> = dag_adj[cu].iter().copied().collect();
        while let Some(cur) = stk.pop() {
            if seen.insert(cur) {
                stk.extend(dag_adj[cur].iter().copied());
            }
        }
        dag_reach.push(seen);
    }
    let mut reduced: BTreeSet<(String, String)> = BTreeSet::new();
    for (&(cu, cv), &(ui, vi)) in &dag_edges {
        let redundant = dag_adj[cu]
            .iter()
            .any(|&cw| cw != cv && dag_reach[cw].contains(&cv));
        if !redundant {
            reduced.insert((ordered[ui].clone(), ordered[vi].clone()));
        }
    }

    // 2. Deterministic minimal strongly-connected backbone per cyclic SCC.
    for comp in &sccs {
        if comp.len() <= 1 {
            continue;
        }
        let comp_set: HashSet<usize> = comp.iter().copied().collect();
        let root = *comp.iter().min().unwrap();
        let mut kept: BTreeSet<(usize, usize)> = BTreeSet::new();

        let mut fwd_seen = HashSet::from([root]);
        let mut q_fwd = VecDeque::from([root]);
        while let Some(u) = q_fwd.pop_front() {
            for &v in &adj[u] {
                if comp_set.contains(&v) && fwd_seen.insert(v) {
                    q_fwd.push_back(v);
                    kept.insert((u, v));
                }
            }
        }

        let mut rev_seen = HashSet::from([root]);
        let mut q_rev = VecDeque::from([root]);
        while let Some(v) = q_rev.pop_front() {
            for &u in &rev_adj[v] {
                if comp_set.contains(&u) && rev_seen.insert(u) {
                    q_rev.push_back(u);
                    kept.insert((u, v));
                }
            }
        }

        let candidates: Vec<(usize, usize)> = kept.iter().copied().collect();
        for (ue, ve) in candidates {
            kept.remove(&(ue, ve));
            let mut seen_chk = HashSet::from([ue]);
            let mut q_chk = VecDeque::from([ue]);
            let mut reachable = false;
            while let Some(cur) = q_chk.pop_front() {
                if cur == ve {
                    reachable = true;
                    break;
                }
                for &(a, b) in &kept {
                    if a == cur && seen_chk.insert(b) {
                        q_chk.push_back(b);
                    }
                }
            }
            if !reachable {
                kept.insert((ue, ve));
            }
        }
        for (u, v) in kept {
            reduced.insert((ordered[u].clone(), ordered[v].clone()));
        }
    }
    Ok(reduced.into_iter().collect())
}

/// Computes all non-reflexive / reachable `(u, v)` pairs via iterative DFS (sorted).
pub fn compute_transitive_closure_pairs(
    nodes: &[String],
    edges: &[(String, String)],
) -> Vec<(String, String)> {
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = nodes
        .iter()
        .map(|n| (n.as_str(), BTreeSet::new()))
        .collect();
    for (u, v) in edges {
        adj.entry(u.as_str()).or_default().insert(v.as_str());
    }
    let mut closure: BTreeSet<(String, String)> = BTreeSet::new();
    for u in nodes {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut stk: Vec<&str> = adj
            .get(u.as_str())
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        while let Some(cur) = stk.pop() {
            if seen.insert(cur) {
                closure.insert((u.clone(), cur.to_string()));
                if let Some(nbrs) = adj.get(cur) {
                    stk.extend(nbrs.iter().copied());
                }
            }
        }
    }
    closure.into_iter().collect()
}

#[cfg(test)]
mod geodesic_tests {
    use super::fast_geodesic_astar;

    #[test]
    fn test_fast_geodesic_rejects_blocked_goal_and_swept_barrier() {
        assert!(fast_geodesic_astar(
            3,
            3,
            (0, 0),
            (0, 2),
            vec![(0, 2)],
            Some(1),
            None,
            None,
            None
        )
        .is_empty());
        assert!(fast_geodesic_astar(
            1,
            3,
            (0, 0),
            (0, 2),
            vec![(0, 1)],
            Some(2),
            None,
            None,
            None
        )
        .is_empty());
        let standoff = fast_geodesic_astar(
            3,
            3,
            (0, 0),
            (0, 2),
            vec![(0, 2)],
            Some(1),
            None,
            None,
            Some(true),
        );
        assert_eq!(standoff, vec![(0, 0), (0, 1)]);
    }

    #[test]
    fn test_betweenness_centrality_directed_undirected_and_small() {
        let line_nodes = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let line_edges = vec![
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "c".to_string()),
        ];
        let u_raw = super::betweenness_centrality(&line_nodes, &line_edges, false, false);
        assert!((u_raw["b"] - 1.0).abs() < 1e-12);
        assert!(u_raw["a"].abs() < 1e-12 && u_raw["c"].abs() < 1e-12);

        let u_norm = super::betweenness_centrality(&line_nodes, &line_edges, true, false);
        assert!((u_norm["b"] - 1.0).abs() < 1e-12);

        let d_norm = super::betweenness_centrality(&line_nodes, &line_edges, true, true);
        assert!((d_norm["b"] - 0.5).abs() < 1e-12);

        // n <= 2 always zeros
        let small = super::betweenness_centrality(&line_nodes[..2], &line_edges[..1], true, false);
        assert_eq!(small.len(), 2);
        assert!(small.values().all(|&v| v == 0.0));
    }

    #[test]
    fn test_closeness_centrality_and_validation() {
        let nodes = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let edges = vec![
            ("a".to_string(), "b".to_string(), 2.0),
            ("b".to_string(), "c".to_string(), 3.0),
        ];
        let c = super::closeness_centrality(&nodes, &edges, "a", false).unwrap();
        // reachable: b(2), c(5) -> 2 / 7
        assert!((c - (2.0 / 7.0)).abs() < 1e-12);
        assert_eq!(
            super::closeness_centrality(&nodes, &edges, "c", false).unwrap(),
            0.0
        );
        // P1-17: A->B (cost 1) + isolated C: raw=1.0 vs Wasserman-Faust=0.5
        let wf_edges = vec![("a".to_string(), "b".to_string(), 1.0)];
        assert!(
            (super::closeness_centrality(&nodes, &wf_edges, "a", false).unwrap() - 1.0).abs()
                < 1e-12
        );
        assert!(
            (super::closeness_centrality(&nodes, &wf_edges, "a", true).unwrap() - 0.5).abs()
                < 1e-12
        );
        assert!(super::closeness_centrality(
            &nodes,
            &[("a".to_string(), "b".to_string(), -1.0)],
            "a",
            false,
        )
        .is_err());
    }

    #[test]
    fn test_kruskal_mst_and_nan_rejection() {
        let edges = vec![
            ("a".to_string(), "b".to_string(), 4.0),
            ("a".to_string(), "c".to_string(), 1.0),
            ("b".to_string(), "c".to_string(), 2.0),
            ("c".to_string(), "d".to_string(), 5.0),
            ("b".to_string(), "d".to_string(), 3.0),
        ];
        let (idx, total) = super::kruskal_mst_indices(&edges).unwrap();
        assert_eq!(idx, vec![1, 2, 4]);
        assert!((total - 6.0).abs() < 1e-12);
        assert!(
            super::kruskal_mst_indices(&[("a".to_string(), "b".to_string(), f64::NAN)]).is_err()
        );
    }

    #[test]
    fn test_transitive_reduction_and_closure() {
        let nodes = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ];
        let dag_edges = vec![
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "c".to_string()),
            ("a".to_string(), "c".to_string()),
            ("c".to_string(), "d".to_string()),
            ("a".to_string(), "d".to_string()),
        ];
        let red = super::compute_transitive_reduction_pairs(&nodes, &dag_edges, true).unwrap();
        assert_eq!(
            red,
            vec![
                ("a".to_string(), "b".to_string()),
                ("b".to_string(), "c".to_string()),
                ("c".to_string(), "d".to_string()),
            ]
        );
        let clo = super::compute_transitive_closure_pairs(&nodes, &red);
        assert_eq!(clo.len(), 6);

        // Cyclic SCC accepted when strict_dag=false, rejected when strict_dag=true
        let cyc = vec![
            ("a".to_string(), "b".to_string()),
            ("b".to_string(), "c".to_string()),
            ("c".to_string(), "a".to_string()),
            ("a".to_string(), "c".to_string()),
        ];
        assert!(super::compute_transitive_reduction_pairs(&nodes[..3], &cyc, true).is_err());
        let cyc_red = super::compute_transitive_reduction_pairs(&nodes[..3], &cyc, false).unwrap();
        assert_eq!(cyc_red.len(), 3);
        // Self-loop rejected in strict_dag mode
        assert!(super::compute_transitive_reduction_pairs(
            &nodes[..1],
            &[("a".to_string(), "a".to_string())],
            true
        )
        .is_err());
    }
}
