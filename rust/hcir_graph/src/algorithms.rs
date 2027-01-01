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

// ═══════════════════════════════════════════════════════════════════════════
// Pure-Rust General Graph Algorithms (parity with hbllm/hcir/algorithms/*.py)
// ═══════════════════════════════════════════════════════════════════════════

/// Shortest unweighted directed path via BFS up to `max_depth` hops.
pub fn bfs_shortest_path(
    edges: &[(String, String)],
    start: &str,
    end: &str,
    max_depth: usize,
) -> Vec<String> {
    if start == end {
        return vec![start.to_string()];
    }
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (u, v) in edges {
        adj.entry(u.as_str()).or_default().insert(v.as_str());
    }
    let mut queue: VecDeque<(&str, Vec<String>, usize)> = VecDeque::new();
    let mut visited: HashSet<&str> = HashSet::new();
    queue.push_back((start, vec![start.to_string()], 0));
    visited.insert(start);

    while let Some((curr, path, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        if let Some(nbrs) = adj.get(curr) {
            for &nbr in nbrs {
                if nbr == end {
                    let mut out = path;
                    out.push(nbr.to_string());
                    return out;
                }
                if visited.insert(nbr) {
                    let mut next_path = path.clone();
                    next_path.push(nbr.to_string());
                    queue.push_back((nbr, next_path, depth + 1));
                }
            }
        }
    }
    Vec::new()
}

/// Single-source shortest paths result `(distances, predecessors)`.
pub type DijkstraResult = (BTreeMap<String, f64>, BTreeMap<String, String>);

/// Condensed SCC metagraph `(scc_id -> members, directed_edges)`.
pub type SccCondensation = (BTreeMap<usize, BTreeSet<String>>, Vec<(usize, usize)>);

/// Single-source shortest paths via Dijkstra's algorithm.
/// Rejects negative or non-finite edge weights cleanly.
pub fn dijkstra_shortest_paths(
    weighted_edges: &[(String, String, f64)],
    start: &str,
    end: Option<&str>,
) -> Result<DijkstraResult, String> {
    let mut adj: BTreeMap<&str, Vec<(&str, f64)>> = BTreeMap::new();
    for (u, v, w) in weighted_edges {
        if !w.is_finite() || *w < 0.0 {
            return Err(format!("invalid edge weight {w} for ({u}, {v})"));
        }
        adj.entry(u.as_str()).or_default().push((v.as_str(), *w));
    }

    let mut dist: BTreeMap<String, f64> = BTreeMap::new();
    let mut prev: BTreeMap<String, String> = BTreeMap::new();
    let mut visited: HashSet<&str> = HashSet::new();
    let mut heap = BinaryHeap::new();
    dist.insert(start.to_string(), 0.0);
    heap.push(WeightedNode {
        dist: 0.0,
        id: start,
    });

    while let Some(cur) = heap.pop() {
        if !visited.insert(cur.id) {
            continue;
        }
        if end == Some(cur.id) {
            break;
        }
        if let Some(nbrs) = adj.get(cur.id) {
            for &(nxt, w) in nbrs {
                if visited.contains(nxt) {
                    continue;
                }
                let nd = cur.dist + w;
                let improve = dist.get(nxt).is_none_or(|&old| nd < old);
                if improve {
                    dist.insert(nxt.to_string(), nd);
                    prev.insert(nxt.to_string(), cur.id.to_string());
                    heap.push(WeightedNode { dist: nd, id: nxt });
                }
            }
        }
    }
    Ok((dist, prev))
}

/// All-pairs shortest path distances and reconstructed paths via repeated Dijkstra.
#[allow(clippy::type_complexity)]
pub fn all_pairs_shortest_paths(
    nodes: &[String],
    weighted_edges: &[(String, String, f64)],
) -> Result<
    (
        BTreeMap<(String, String), f64>,
        BTreeMap<(String, String), Vec<String>>,
    ),
    String,
> {
    let mut node_set: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v, _) in weighted_edges {
        node_set.insert(u.clone());
        node_set.insert(v.clone());
    }
    let ordered: Vec<String> = node_set.into_iter().collect();
    let mut distances = BTreeMap::new();
    let mut paths = BTreeMap::new();

    for u in &ordered {
        let (dist_u, prev_u) = dijkstra_shortest_paths(weighted_edges, u, None)?;
        for v in &ordered {
            if u == v {
                distances.insert((u.clone(), v.clone()), 0.0);
                paths.insert((u.clone(), v.clone()), vec![u.clone()]);
            } else if let Some(&d) = dist_u.get(v) {
                distances.insert((u.clone(), v.clone()), d);
                let mut p = Vec::new();
                let mut seen = HashSet::new();
                let mut curr = Some(v.as_str());
                while let Some(c) = curr {
                    if c == u.as_str() {
                        p.push(u.clone());
                        break;
                    }
                    if !seen.insert(c) {
                        break;
                    }
                    p.push(c.to_string());
                    curr = prev_u.get(c).map(String::as_str);
                }
                if p.last().map(String::as_str) == Some(u.as_str()) {
                    p.reverse();
                    paths.insert((u.clone(), v.clone()), p);
                } else {
                    paths.insert((u.clone(), v.clone()), Vec::new());
                }
            } else {
                distances.insert((u.clone(), v.clone()), f64::INFINITY);
                paths.insert((u.clone(), v.clone()), Vec::new());
            }
        }
    }
    Ok((distances, paths))
}

/// Radius and diameter based on node eccentricities over finite reachable pairs.
pub fn graph_radius_and_diameter(
    nodes: &[String],
    weighted_edges: &[(String, String, f64)],
) -> Result<(f64, f64), String> {
    let (apsp, _) = all_pairs_shortest_paths(nodes, weighted_edges)?;
    let mut node_set = BTreeSet::new();
    for (u, v) in apsp.keys() {
        node_set.insert(u.as_str());
        node_set.insert(v.as_str());
    }
    if node_set.len() <= 1 {
        return Ok((0.0, 0.0));
    }
    let mut eccentricities = Vec::new();
    for u in node_set {
        let mut max_d = 0.0_f64;
        let mut any = false;
        for ((src, tgt), &d) in &apsp {
            if src == u && tgt != u && d.is_finite() {
                any = true;
                if d > max_d {
                    max_d = d;
                }
            }
        }
        if any {
            eccentricities.push(max_d);
        }
    }
    if eccentricities.is_empty() {
        return Ok((0.0, 0.0));
    }
    let radius = eccentricities.iter().copied().fold(f64::INFINITY, f64::min);
    let diameter = eccentricities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    Ok((radius, diameter))
}

/// Kahn's topological sort with deterministic sorted ordering.
pub fn topological_sort_kahn(nodes: &[String], edges: &[(String, String)]) -> Vec<String> {
    let all_ids: BTreeSet<&str> = nodes.iter().map(String::as_str).collect();
    if all_ids.is_empty() {
        return Vec::new();
    }
    let mut in_deg: BTreeMap<&str, usize> = all_ids.iter().map(|&id| (id, 0)).collect();
    let mut adj: BTreeMap<&str, Vec<&str>> = all_ids.iter().map(|&id| (id, Vec::new())).collect();
    for (u, v) in edges {
        if all_ids.contains(u.as_str()) && all_ids.contains(v.as_str()) {
            adj.get_mut(u.as_str()).unwrap().push(v.as_str());
            *in_deg.get_mut(v.as_str()).unwrap() += 1;
        }
    }
    for nbrs in adj.values_mut() {
        nbrs.sort_unstable();
    }
    let mut queue: VecDeque<&str> = all_ids
        .iter()
        .copied()
        .filter(|&id| in_deg[id] == 0)
        .collect();
    let mut order = Vec::with_capacity(all_ids.len());
    while let Some(curr) = queue.pop_front() {
        order.push(curr.to_string());
        for &nxt in &adj[curr] {
            let d = in_deg.get_mut(nxt).unwrap();
            *d -= 1;
            if *d == 0 {
                queue.push_back(nxt);
            }
        }
    }
    order
}

/// Weakly connected components of a general graph (deterministic sorted output).
pub fn connected_components_graph(
    nodes: &[String],
    edges: &[(String, String)],
) -> Vec<Vec<String>> {
    let mut all_ids: BTreeSet<&str> = nodes.iter().map(String::as_str).collect();
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (u, v) in edges {
        all_ids.insert(u.as_str());
        all_ids.insert(v.as_str());
        adj.entry(u.as_str()).or_default().insert(v.as_str());
        adj.entry(v.as_str()).or_default().insert(u.as_str());
    }
    let mut visited: HashSet<&str> = HashSet::new();
    let mut comps = Vec::new();
    for &start in &all_ids {
        if !visited.insert(start) {
            continue;
        }
        let mut comp = vec![start.to_string()];
        let mut q = VecDeque::from([start]);
        while let Some(curr) = q.pop_front() {
            if let Some(nbrs) = adj.get(curr) {
                for &n in nbrs {
                    if visited.insert(n) {
                        comp.push(n.to_string());
                        q.push_back(n);
                    }
                }
            }
        }
        comp.sort();
        comps.push(comp);
    }
    comps
}

/// Iterative Tarjan algorithm for articulation points (cut vertices) and bridges (cut edges)
/// on the undirected projection of `(nodes, edges)`.
pub fn articulation_points_and_bridges(
    nodes: &[String],
    edges: &[(String, String)],
) -> (BTreeSet<String>, Vec<(String, String)>) {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
    }
    let ordered: Vec<String> = all_ids.into_iter().collect();
    let n = ordered.len();
    let idx_of: HashMap<&str, usize> = ordered
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (u, v) in edges {
        if u == v {
            continue;
        }
        let ui = idx_of[u.as_str()];
        let vi = idx_of[v.as_str()];
        adj[ui].insert(vi);
        adj[vi].insert(ui);
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();

    let mut tin = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut visited = vec![false; n];
    let mut timer = 0usize;
    let mut art_points: BTreeSet<String> = BTreeSet::new();
    let mut bridges: Vec<(String, String)> = Vec::new();

    for root in 0..n {
        if visited[root] {
            continue;
        }
        visited[root] = true;
        timer += 1;
        tin[root] = timer;
        low[root] = timer;
        let mut stack: Vec<(usize, Option<usize>, usize, usize)> = vec![(root, None, 0, 0)];

        while let Some((u, parent, ni, children)) = stack.last_mut() {
            let u = *u;
            let parent = *parent;
            if *ni < adj_vec[u].len() {
                let v = adj_vec[u][*ni];
                *ni += 1;
                if Some(v) == parent {
                    continue;
                }
                if visited[v] {
                    low[u] = low[u].min(tin[v]);
                } else {
                    *children += 1;
                    visited[v] = true;
                    timer += 1;
                    tin[v] = timer;
                    low[v] = timer;
                    stack.push((v, Some(u), 0, 0));
                }
            } else {
                let child_count = *children;
                stack.pop();
                if let Some(p) = parent {
                    low[p] = low[p].min(low[u]);
                    if low[u] >= tin[p] && stack.last().is_some_and(|f| f.1.is_some()) {
                        art_points.insert(ordered[p].clone());
                    }
                    if low[u] > tin[p] {
                        bridges.push((ordered[p].clone(), ordered[u].clone()));
                    }
                } else if child_count > 1 {
                    art_points.insert(ordered[u].clone());
                }
            }
        }
    }
    bridges.sort();
    (art_points, bridges)
}

/// True iff the graph is connected with `>= 2` nodes and has zero articulation points and bridges.
pub fn is_biconnected(nodes: &[String], edges: &[(String, String)]) -> bool {
    let comps = connected_components_graph(nodes, edges);
    if comps.len() != 1 || comps[0].len() < 2 {
        return false;
    }
    let (art, bridges) = articulation_points_and_bridges(nodes, edges);
    art.is_empty() && bridges.is_empty()
}

/// Iterative Tarjan Strongly Connected Components (sorted deterministically).
pub fn strongly_connected_components(
    nodes: &[String],
    edges: &[(String, String)],
) -> Vec<BTreeSet<String>> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
    }
    let ordered: Vec<String> = all_ids.into_iter().collect();
    let n = ordered.len();
    if n == 0 {
        return Vec::new();
    }
    let idx_of: HashMap<&str, usize> = ordered
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for (u, v) in edges {
        if u != v {
            adj[idx_of[u.as_str()]].insert(idx_of[v.as_str()]);
        }
    }
    let adj_vec: Vec<Vec<usize>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();

    let mut next_index = 0usize;
    let mut indices: Vec<Option<usize>> = vec![None; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut t_stack = Vec::new();
    let mut sccs: Vec<BTreeSet<String>> = Vec::new();

    for start in 0..n {
        if indices[start].is_some() {
            continue;
        }
        indices[start] = Some(next_index);
        lowlink[start] = next_index;
        next_index += 1;
        t_stack.push(start);
        on_stack[start] = true;
        let mut call_stack = vec![(start, 0usize)];
        while let Some((v, ni)) = call_stack.last_mut() {
            let v = *v;
            if *ni < adj_vec[v].len() {
                let w = adj_vec[v][*ni];
                *ni += 1;
                if indices[w].is_none() {
                    indices[w] = Some(next_index);
                    lowlink[w] = next_index;
                    next_index += 1;
                    t_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(&(p, _)) = call_stack.last() {
                    lowlink[p] = lowlink[p].min(lowlink[v]);
                }
                if lowlink[v] == indices[v].unwrap() {
                    let mut comp = BTreeSet::new();
                    while let Some(w) = t_stack.pop() {
                        on_stack[w] = false;
                        comp.insert(ordered[w].clone());
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    sccs.sort_by(|a, b| a.iter().next().cmp(&b.iter().next()));
    sccs
}

/// Condense SCCs into an acyclic metagraph `(scc_map, metagraph_edges)`.
pub fn condense_scc_metagraph(nodes: &[String], edges: &[(String, String)]) -> SccCondensation {
    let sccs = strongly_connected_components(nodes, edges);
    let mut node_to_scc: HashMap<&str, usize> = HashMap::new();
    let mut scc_map = BTreeMap::new();
    for (id, comp) in sccs.into_iter().enumerate() {
        scc_map.insert(id, comp);
    }
    for (&id, comp) in &scc_map {
        for n in comp {
            node_to_scc.insert(n.as_str(), id);
        }
    }
    let mut meta_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for (u, v) in edges {
        if let (Some(&su), Some(&sv)) = (node_to_scc.get(u.as_str()), node_to_scc.get(v.as_str())) {
            if su != sv {
                meta_edges.insert((su, sv));
            }
        }
    }
    (scc_map, meta_edges.into_iter().collect())
}

/// Maximum flow from `source` to `sink` using Edmonds-Karp (BFS augmenting paths).
#[allow(clippy::type_complexity)]
pub fn edmonds_karp_max_flow(
    weighted_edges: &[(String, String, f64)],
    source: &str,
    sink: &str,
) -> Result<(f64, BTreeMap<(String, String), f64>), String> {
    if source == sink {
        return Ok((0.0, BTreeMap::new()));
    }
    let mut cap: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (u, v, c) in weighted_edges {
        if !c.is_finite() || *c < 0.0 {
            return Err(format!("invalid capacity {c} for ({u}, {v})"));
        }
        *cap.entry((u.clone(), v.clone())).or_insert(0.0) += *c;
        cap.entry((v.clone(), u.clone())).or_insert(0.0);
        adj.entry(u.clone()).or_default().insert(v.clone());
        adj.entry(v.clone()).or_default().insert(u.clone());
    }
    let mut flow: BTreeMap<(String, String), f64> = cap.keys().map(|k| (k.clone(), 0.0)).collect();
    let mut max_flow = 0.0_f64;

    loop {
        let mut parent: HashMap<String, Option<String>> = HashMap::new();
        parent.insert(source.to_string(), None);
        let mut q = VecDeque::from([source.to_string()]);
        while let Some(u) = q.pop_front() {
            if parent.contains_key(sink) {
                break;
            }
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    let residual = cap.get(&(u.clone(), v.clone())).copied().unwrap_or(0.0)
                        - flow.get(&(u.clone(), v.clone())).copied().unwrap_or(0.0);
                    if residual > 1e-9 && !parent.contains_key(v) {
                        parent.insert(v.clone(), Some(u.clone()));
                        q.push_back(v.clone());
                    }
                }
            }
        }
        if !parent.contains_key(sink) {
            break;
        }
        let mut path_flow = f64::INFINITY;
        let mut curr = sink.to_string();
        while curr != source {
            let prev = parent[&curr].clone().unwrap();
            let res = cap[&(prev.clone(), curr.clone())] - flow[&(prev.clone(), curr.clone())];
            path_flow = path_flow.min(res);
            curr = prev;
        }
        curr = sink.to_string();
        while curr != source {
            let prev = parent[&curr].clone().unwrap();
            *flow.entry((prev.clone(), curr.clone())).or_insert(0.0) += path_flow;
            *flow.entry((curr.clone(), prev.clone())).or_insert(0.0) -= path_flow;
            curr = prev;
        }
        max_flow += path_flow;
    }
    Ok((max_flow, flow))
}

/// Minimum s-t cut partitioning nodes into `(S, T, cut_value)`.
pub fn min_st_cut(
    weighted_edges: &[(String, String, f64)],
    source: &str,
    sink: &str,
) -> Result<(BTreeSet<String>, BTreeSet<String>, f64), String> {
    let (max_f, flow) = edmonds_karp_max_flow(weighted_edges, source, sink)?;
    let mut cap: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut all_nodes: BTreeSet<String> = BTreeSet::new();
    for (u, v, c) in weighted_edges {
        all_nodes.insert(u.clone());
        all_nodes.insert(v.clone());
        *cap.entry((u.clone(), v.clone())).or_insert(0.0) += *c;
        cap.entry((v.clone(), u.clone())).or_insert(0.0);
        adj.entry(u.clone()).or_default().insert(v.clone());
        adj.entry(v.clone()).or_default().insert(u.clone());
    }
    let mut s_set = BTreeSet::from([source.to_string()]);
    let mut q = VecDeque::from([source.to_string()]);
    while let Some(u) = q.pop_front() {
        if let Some(nbrs) = adj.get(&u) {
            for v in nbrs {
                let residual = cap.get(&(u.clone(), v.clone())).copied().unwrap_or(0.0)
                    - flow.get(&(u.clone(), v.clone())).copied().unwrap_or(0.0);
                if residual > 1e-9 && s_set.insert(v.clone()) {
                    q.push_back(v.clone());
                }
            }
        }
    }
    let t_set: BTreeSet<String> = all_nodes.difference(&s_set).cloned().collect();
    Ok((s_set, t_set, max_f))
}

/// Combined max-flow and minimum s-t cut edge set.
#[allow(clippy::type_complexity)]
pub fn max_flow_min_cut(
    weighted_edges: &[(String, String, f64)],
    source: &str,
    sink: &str,
) -> Result<
    (
        f64,
        Vec<(String, String)>,
        BTreeSet<String>,
        BTreeSet<String>,
    ),
    String,
> {
    let (s_cut, t_cut, max_f) = min_st_cut(weighted_edges, source, sink)?;
    let mut cut_edges = Vec::new();
    for (u, v, _) in weighted_edges {
        if s_cut.contains(u) && t_cut.contains(v) {
            cut_edges.push((u.clone(), v.clone()));
        }
    }
    Ok((max_f, cut_edges, s_cut, t_cut))
}

/// Fundamental cycle basis on the undirected projection via BFS spanning forest.
pub fn fundamental_cycle_basis(nodes: &[String], edges: &[(String, String)]) -> Vec<Vec<String>> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
        if u != v {
            adj.entry(u.clone()).or_default().insert(v.clone());
            adj.entry(v.clone()).or_default().insert(u.clone());
        }
    }
    let mut visited: HashSet<String> = HashSet::new();
    let mut parent: HashMap<String, Option<String>> = HashMap::new();
    let mut cycles = Vec::new();

    for root in &all_ids {
        if !visited.insert(root.clone()) {
            continue;
        }
        parent.insert(root.clone(), None);
        let mut q = VecDeque::from([root.clone()]);
        let mut seen_non_tree: BTreeSet<(String, String)> = BTreeSet::new();
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    if parent.get(&u).and_then(|p| p.as_deref()) == Some(v.as_str()) {
                        continue;
                    }
                    if visited.contains(v) {
                        let key = if u <= *v {
                            (u.clone(), v.clone())
                        } else {
                            (v.clone(), u.clone())
                        };
                        if !seen_non_tree.insert(key) {
                            continue;
                        }
                        // Reconstruct fundamental cycle via LCA of u and v in the BFS tree.
                        let mut anc_u = Vec::new();
                        let mut cu = Some(u.clone());
                        while let Some(x) = cu {
                            let p = parent.get(&x).cloned().flatten();
                            anc_u.push(x);
                            cu = p;
                        }
                        let mut anc_v = Vec::new();
                        let mut cv = Some(v.clone());
                        while let Some(x) = cv {
                            let p = parent.get(&x).cloned().flatten();
                            anc_v.push(x);
                            cv = p;
                        }
                        let mut pos_u = anc_u.len();
                        let mut pos_v = anc_v.len();
                        while pos_u > 0 && pos_v > 0 && anc_u[pos_u - 1] == anc_v[pos_v - 1] {
                            pos_u -= 1;
                            pos_v -= 1;
                        }
                        // Include the LCA itself if both paths diverge from it.
                        let mut cycle: Vec<String> = anc_u[..=pos_u].to_vec();
                        for node in anc_v[..pos_v].iter().rev() {
                            cycle.push(node.clone());
                        }
                        if cycle.len() >= 3 {
                            cycles.push(cycle);
                        }
                    } else {
                        visited.insert(v.clone());
                        parent.insert(v.clone(), Some(u.clone()));
                        q.push_back(v.clone());
                    }
                }
            }
        }
    }
    cycles
}

/// Approximate minimal Feedback Arc Set (Eades heuristic) returning `(feedback_edges, topo_order)`.
pub fn feedback_arc_set(
    nodes: &[String],
    edges: &[(String, String)],
) -> (Vec<(String, String)>, Vec<String>) {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
    }
    if all_ids.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut adj_out: BTreeMap<String, BTreeSet<String>> = all_ids
        .iter()
        .map(|id| (id.clone(), BTreeSet::new()))
        .collect();
    let mut adj_in: BTreeMap<String, BTreeSet<String>> = all_ids
        .iter()
        .map(|id| (id.clone(), BTreeSet::new()))
        .collect();
    let mut directed = Vec::new();
    for (u, v) in edges {
        if u != v && all_ids.contains(u) && all_ids.contains(v) {
            adj_out.get_mut(u).unwrap().insert(v.clone());
            adj_in.get_mut(v).unwrap().insert(u.clone());
            directed.push((u.clone(), v.clone()));
        }
    }
    let mut in_deg: BTreeMap<String, isize> = adj_in
        .iter()
        .map(|(k, v)| (k.clone(), v.len() as isize))
        .collect();
    let mut out_deg: BTreeMap<String, isize> = adj_out
        .iter()
        .map(|(k, v)| (k.clone(), v.len() as isize))
        .collect();
    let mut remaining = all_ids;
    let mut s1: Vec<String> = Vec::new();
    let mut s2: Vec<String> = Vec::new();

    while !remaining.is_empty() {
        let sinks: Vec<String> = remaining
            .iter()
            .filter(|u| out_deg[*u] == 0)
            .cloned()
            .collect();
        if !sinks.is_empty() {
            for u in sinks {
                if remaining.remove(&u) {
                    s2.insert(0, u.clone());
                    for p in &adj_in[&u] {
                        if remaining.contains(p) {
                            *out_deg.get_mut(p).unwrap() -= 1;
                        }
                    }
                }
            }
            continue;
        }
        let sources: Vec<String> = remaining
            .iter()
            .filter(|u| in_deg[*u] == 0)
            .cloned()
            .collect();
        if !sources.is_empty() {
            for u in sources {
                if remaining.remove(&u) {
                    s1.push(u.clone());
                    for s in &adj_out[&u] {
                        if remaining.contains(s) {
                            *in_deg.get_mut(s).unwrap() -= 1;
                        }
                    }
                }
            }
            continue;
        }
        let best = remaining
            .iter()
            .max_by(|a, b| {
                let ka = out_deg[*a] - in_deg[*a];
                let kb = out_deg[*b] - in_deg[*b];
                ka.cmp(&kb).then_with(|| b.cmp(a))
            })
            .cloned()
            .unwrap();
        remaining.remove(&best);
        s1.push(best.clone());
        for s in &adj_out[&best] {
            if remaining.contains(s) {
                *in_deg.get_mut(s).unwrap() -= 1;
            }
        }
        for p in &adj_in[&best] {
            if remaining.contains(p) {
                *out_deg.get_mut(p).unwrap() -= 1;
            }
        }
    }

    s1.extend(s2);
    let rank: HashMap<&str, usize> = s1
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let mut seen = BTreeSet::new();
    let mut fb = Vec::new();
    for (u, v) in directed {
        if rank[u.as_str()] > rank[v.as_str()] && seen.insert((u.clone(), v.clone())) {
            fb.push((u, v));
        }
    }
    (fb, s1)
}

/// Approximate minimal Feedback Vertex Set breaking all directed cycles (including self-loops).
pub fn feedback_vertex_set(nodes: &[String], edges: &[(String, String)]) -> BTreeSet<String> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    let mut directed: BTreeSet<(String, String)> = BTreeSet::new();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
        directed.insert((u.clone(), v.clone()));
    }
    if all_ids.is_empty() || directed.is_empty() {
        return BTreeSet::new();
    }
    let is_acyclic = |rem: &BTreeSet<String>| -> bool {
        let mut in_deg: HashMap<&str, usize> = rem.iter().map(|v| (v.as_str(), 0)).collect();
        let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
        for (u, v) in &directed {
            if rem.contains(u) && rem.contains(v) {
                if u == v {
                    return false;
                }
                adj.entry(u.as_str()).or_default().push(v.as_str());
                *in_deg.get_mut(v.as_str()).unwrap() += 1;
            }
        }
        let mut q: VecDeque<&str> = in_deg
            .iter()
            .filter_map(|(&v, &d)| if d == 0 { Some(v) } else { None })
            .collect();
        let mut peeled = 0usize;
        while let Some(cur) = q.pop_front() {
            peeled += 1;
            if let Some(nbrs) = adj.get(cur) {
                for &nxt in nbrs {
                    let d = in_deg.get_mut(nxt).unwrap();
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(nxt);
                    }
                }
            }
        }
        peeled == rem.len()
    };

    if is_acyclic(&all_ids) {
        return BTreeSet::new();
    }
    let mut fvs = BTreeSet::new();
    for (u, v) in &directed {
        if u == v {
            fvs.insert(u.clone());
        }
    }
    let mut curr: BTreeSet<String> = all_ids.difference(&fvs).cloned().collect();
    while !is_acyclic(&curr) {
        let mut sub_in: BTreeMap<&str, usize> = BTreeMap::new();
        let mut sub_out: BTreeMap<&str, usize> = BTreeMap::new();
        for (u, v) in &directed {
            if u != v && curr.contains(u) && curr.contains(v) {
                *sub_out.entry(u.as_str()).or_insert(0) += 1;
                *sub_in.entry(v.as_str()).or_insert(0) += 1;
            }
        }
        let best = curr
            .iter()
            .filter(|u| {
                sub_in.get(u.as_str()).copied().unwrap_or(0) > 0
                    && sub_out.get(u.as_str()).copied().unwrap_or(0) > 0
            })
            .max_by(|a, b| {
                let ia = sub_in[a.as_str()];
                let oa = sub_out[a.as_str()];
                let ib = sub_in[b.as_str()];
                let ob = sub_out[b.as_str()];
                (ia * oa)
                    .cmp(&(ib * ob))
                    .then_with(|| (ia + oa).cmp(&(ib + ob)))
                    .then_with(|| b.cmp(a))
            })
            .cloned();
        let Some(pick) = best else {
            break;
        };
        curr.remove(&pick);
        fvs.insert(pick);
    }
    let snapshot: Vec<String> = fvs.iter().cloned().collect();
    for node in snapshot {
        let mut cand: BTreeSet<String> = all_ids.difference(&fvs).cloned().collect();
        cand.insert(node.clone());
        if is_acyclic(&cand) {
            fvs.remove(&node);
        }
    }
    fvs
}

/// Greedy approximate Minimum Dominating Set on the undirected projection.
pub fn minimum_dominating_set(nodes: &[String], edges: &[(String, String)]) -> BTreeSet<String> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
    }
    if all_ids.is_empty() {
        return BTreeSet::new();
    }
    let mut nbrs: BTreeMap<String, BTreeSet<String>> = all_ids
        .iter()
        .map(|id| (id.clone(), BTreeSet::from([id.clone()])))
        .collect();
    for (u, v) in edges {
        nbrs.get_mut(u).unwrap().insert(v.clone());
        nbrs.get_mut(v).unwrap().insert(u.clone());
    }
    let mut uncovered = all_ids.clone();
    let mut dom = BTreeSet::new();
    while !uncovered.is_empty() {
        let best = all_ids
            .iter()
            .max_by(|a, b| {
                let ca = nbrs[*a].intersection(&uncovered).count();
                let cb = nbrs[*b].intersection(&uncovered).count();
                ca.cmp(&cb).then_with(|| b.cmp(a))
            })
            .cloned()
            .unwrap();
        dom.insert(best.clone());
        for covered in &nbrs[&best] {
            uncovered.remove(covered);
        }
    }
    dom
}

/// Minimum-degree greedy Maximum Independent Set on the undirected projection.
pub fn maximum_independent_set(nodes: &[String], edges: &[(String, String)]) -> BTreeSet<String> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
    }
    let mut adj: BTreeMap<String, BTreeSet<String>> = all_ids
        .iter()
        .map(|id| (id.clone(), BTreeSet::new()))
        .collect();
    for (u, v) in edges {
        if u != v {
            adj.get_mut(u).unwrap().insert(v.clone());
            adj.get_mut(v).unwrap().insert(u.clone());
        }
    }
    let mut candidates = all_ids;
    let mut mis = BTreeSet::new();
    while !candidates.is_empty() {
        let best = candidates
            .iter()
            .min_by(|a, b| {
                let da = adj[*a].intersection(&candidates).count();
                let db = adj[*b].intersection(&candidates).count();
                da.cmp(&db).then_with(|| a.cmp(b))
            })
            .cloned()
            .unwrap();
        mis.insert(best.clone());
        candidates.remove(&best);
        for n in &adj[&best] {
            candidates.remove(n);
        }
    }
    mis
}

/// Approximate Minimum Vertex Cover taking the smaller of greedy cover and Gallai duality.
pub fn minimum_vertex_cover(nodes: &[String], edges: &[(String, String)]) -> BTreeSet<String> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    let mut undir: BTreeSet<(String, String)> = BTreeSet::new();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
        if u != v {
            if u <= v {
                undir.insert((u.clone(), v.clone()));
            } else {
                undir.insert((v.clone(), u.clone()));
            }
        }
    }
    if undir.is_empty() {
        return BTreeSet::new();
    }
    let mut incident: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for (u, v) in &undir {
        incident
            .entry(u.clone())
            .or_default()
            .push((u.clone(), v.clone()));
        incident
            .entry(v.clone())
            .or_default()
            .push((u.clone(), v.clone()));
    }
    let prune = |cover: &mut BTreeSet<String>| {
        let snap: Vec<String> = cover.iter().cloned().collect();
        for node in snap {
            let redundant = incident
                .get(&node)
                .map(|es| {
                    es.iter().all(|(u, v)| {
                        let other = if u == &node { v } else { u };
                        cover.contains(other)
                    })
                })
                .unwrap_or(true);
            if redundant {
                cover.remove(&node);
            }
        }
    };

    let mut uncovered = undir.clone();
    let mut cover1 = BTreeSet::new();
    while !uncovered.is_empty() {
        let best = all_ids
            .iter()
            .max_by(|a, b| {
                let ca = incident
                    .get(*a)
                    .map(|es| es.iter().filter(|e| uncovered.contains(*e)).count())
                    .unwrap_or(0);
                let cb = incident
                    .get(*b)
                    .map(|es| es.iter().filter(|e| uncovered.contains(*e)).count())
                    .unwrap_or(0);
                ca.cmp(&cb).then_with(|| b.cmp(a))
            })
            .cloned()
            .unwrap();
        cover1.insert(best.clone());
        if let Some(es) = incident.get(&best) {
            for e in es {
                uncovered.remove(e);
            }
        }
    }
    prune(&mut cover1);

    let active: Vec<String> = incident.keys().cloned().collect();
    let active_edges: Vec<(String, String)> = undir.iter().cloned().collect();
    let mis = maximum_independent_set(&active, &active_edges);
    let mut cover2: BTreeSet<String> = active.into_iter().filter(|v| !mis.contains(v)).collect();
    prune(&mut cover2);

    if cover1.len() <= cover2.len() {
        cover1
    } else {
        cover2
    }
}

/// Proper greedy edge coloring of undirected edges (canonical `(min, max)` keys).
pub fn greedy_edge_coloring(
    nodes: &[String],
    edges: &[(String, String)],
) -> BTreeMap<(String, String), usize> {
    let mut all_ids: BTreeSet<String> = nodes.iter().cloned().collect();
    let mut undir: BTreeSet<(String, String)> = BTreeSet::new();
    for (u, v) in edges {
        all_ids.insert(u.clone());
        all_ids.insert(v.clone());
        if u != v {
            if u <= v {
                undir.insert((u.clone(), v.clone()));
            } else {
                undir.insert((v.clone(), u.clone()));
            }
        }
    }
    let mut deg: BTreeMap<String, usize> = BTreeMap::new();
    for (u, v) in &undir {
        *deg.entry(u.clone()).or_insert(0) += 1;
        *deg.entry(v.clone()).or_insert(0) += 1;
    }
    let mut sorted_edges: Vec<(String, String)> = undir.into_iter().collect();
    sorted_edges.sort_by(|a, b| {
        let da = deg.get(&a.0).copied().unwrap_or(0) + deg.get(&a.1).copied().unwrap_or(0);
        let db = deg.get(&b.0).copied().unwrap_or(0) + deg.get(&b.1).copied().unwrap_or(0);
        db.cmp(&da).then_with(|| a.cmp(b))
    });
    let mut used: BTreeMap<String, BTreeSet<usize>> = all_ids
        .into_iter()
        .map(|id| (id, BTreeSet::new()))
        .collect();
    let mut out = BTreeMap::new();
    for (u, v) in sorted_edges {
        let mut c = 0usize;
        while used[&u].contains(&c) || used[&v].contains(&c) {
            c += 1;
        }
        used.get_mut(&u).unwrap().insert(c);
        used.get_mut(&v).unwrap().insert(c);
        out.insert((u, v), c);
    }
    out
}

/// Hierholzer's Eulerian directed path or circuit traversing every edge exactly once.
pub fn find_eulerian_path_or_circuit(
    nodes: &[String],
    edges: &[(String, String)],
) -> (bool, Vec<(String, String)>) {
    if nodes.is_empty() && edges.is_empty() {
        return (true, Vec::new());
    }
    if edges.is_empty() {
        return (true, Vec::new());
    }
    let mut in_deg: BTreeMap<&str, isize> = BTreeMap::new();
    let mut out_deg: BTreeMap<&str, isize> = BTreeMap::new();
    let mut active: BTreeSet<&str> = BTreeSet::new();
    for (u, v) in edges {
        active.insert(u.as_str());
        active.insert(v.as_str());
        *out_deg.entry(u.as_str()).or_insert(0) += 1;
        *in_deg.entry(v.as_str()).or_insert(0) += 1;
    }
    let mut starts = Vec::new();
    let mut ends = Vec::new();
    for &v in &active {
        let diff = out_deg.get(v).copied().unwrap_or(0) - in_deg.get(v).copied().unwrap_or(0);
        if diff == 1 {
            starts.push(v);
        } else if diff == -1 {
            ends.push(v);
        } else if diff != 0 {
            return (false, Vec::new());
        }
    }
    let start_node = if starts.is_empty() && ends.is_empty() {
        *active.iter().next().unwrap()
    } else if starts.len() == 1 && ends.len() == 1 {
        starts[0]
    } else {
        return (false, Vec::new());
    };

    let mut sorted = edges.to_vec();
    sorted.sort_by(|a, b| b.cmp(a));
    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (u, v) in &sorted {
        adj.entry(u.as_str()).or_default().push(v.as_str());
    }
    let mut curr_path = vec![start_node];
    let mut circuit = Vec::new();
    while let Some(&curr) = curr_path.last() {
        if let Some(nbrs) = adj.get_mut(curr) {
            if let Some(nxt) = nbrs.pop() {
                curr_path.push(nxt);
                continue;
            }
        }
        circuit.push(curr_path.pop().unwrap());
    }
    circuit.reverse();
    let path_edges: Vec<(String, String)> = circuit
        .windows(2)
        .map(|w| (w[0].to_string(), w[1].to_string()))
        .collect();
    if path_edges.len() != edges.len() {
        return (false, Vec::new());
    }
    (true, path_edges)
}

/// Directed Chinese Postman Problem solver (strong-connectivity check, Dijkstra deficit pairs,
/// SPFA min-cost max-flow balancing, and Hierholzer circuit).
/// Matches `hbllm/hcir/algorithms/paths.py::_solve_directed_chinese_postman`.
pub fn directed_chinese_postman(
    directed_edges: &[(String, String, f64)],
) -> Result<(f64, Vec<(String, String)>), String> {
    if directed_edges.is_empty() {
        return Ok((0.0, Vec::new()));
    }
    let mut in_deg: BTreeMap<String, isize> = BTreeMap::new();
    let mut out_deg: BTreeMap<String, isize> = BTreeMap::new();
    let mut min_cost: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut fwd: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut rev: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut active: BTreeSet<String> = BTreeSet::new();
    let mut base_cost = 0.0_f64;

    for (u, v, w) in directed_edges {
        if !w.is_finite() || *w < 0.0 {
            return Err(format!("CPP edge weights must be finite >= 0, got {w}"));
        }
        base_cost += *w;
        active.insert(u.clone());
        active.insert(v.clone());
        *out_deg.entry(u.clone()).or_insert(0) += 1;
        *in_deg.entry(v.clone()).or_insert(0) += 1;
        fwd.entry(u.clone()).or_default().insert(v.clone());
        rev.entry(v.clone()).or_default().insert(u.clone());
        min_cost
            .entry((u.clone(), v.clone()))
            .and_modify(|cur| {
                if *w < *cur {
                    *cur = *w;
                }
            })
            .or_insert(*w);
    }

    let ordered: Vec<String> = active.into_iter().collect();
    let root = ordered[0].as_str();
    let bfs_reach = |adj: &BTreeMap<String, BTreeSet<String>>| -> usize {
        let mut seen = BTreeSet::from([root.to_string()]);
        let mut q = VecDeque::from([root.to_string()]);
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = adj.get(&u) {
                for v in nbrs {
                    if seen.insert(v.clone()) {
                        q.push_back(v.clone());
                    }
                }
            }
        }
        seen.len()
    };
    if bfs_reach(&fwd) != ordered.len() || bfs_reach(&rev) != ordered.len() {
        return Ok((f64::INFINITY, Vec::new()));
    }

    let mut demand: Vec<(String, isize)> = Vec::new();
    let mut supply: Vec<(String, isize)> = Vec::new();
    for v in &ordered {
        let diff = in_deg.get(v).copied().unwrap_or(0) - out_deg.get(v).copied().unwrap_or(0);
        if diff > 0 {
            demand.push((v.clone(), diff));
        } else if diff < 0 {
            supply.push((v.clone(), -diff));
        }
    }

    let mut augmented: Vec<(String, String)> = directed_edges
        .iter()
        .map(|(u, v, _)| (u.clone(), v.clone()))
        .collect();
    let mut added_cost = 0.0_f64;

    if !demand.is_empty() || !supply.is_empty() {
        let sp_edges: Vec<(String, String, f64)> = min_cost
            .iter()
            .map(|((u, v), &w)| (u.clone(), v.clone(), w))
            .collect();
        type PairPaths = BTreeMap<(usize, usize), (f64, Vec<(String, String)>)>;
        let mut pair_paths: PairPaths = BTreeMap::new();
        for (i, (d, _)) in demand.iter().enumerate() {
            let (dist_map, prev_map) = dijkstra_shortest_paths(&sp_edges, d, None)?;
            for (j, (s, _)) in supply.iter().enumerate() {
                let Some(&cost_ds) = dist_map.get(s) else {
                    return Ok((f64::INFINITY, Vec::new()));
                };
                let mut pe = Vec::new();
                let mut cur = s.as_str();
                while cur != d.as_str() {
                    let p = prev_map[cur].as_str();
                    pe.push((p.to_string(), cur.to_string()));
                    cur = p;
                }
                pe.reverse();
                pair_paths.insert((i, j), (cost_ds, pe));
            }
        }

        #[derive(Clone)]
        struct FlowEdge {
            to: usize,
            cap: isize,
            cost: f64,
            rev: usize,
            flow: isize,
        }
        let n_d = demand.len();
        let n_s = supply.len();
        let src = 0usize;
        let snk = 1 + n_d + n_s;
        let n_nodes = snk + 1;
        let mut g: Vec<Vec<FlowEdge>> = vec![Vec::new(); n_nodes];
        let add_edge = |g: &mut Vec<Vec<FlowEdge>>, u: usize, v: usize, cap: isize, cost: f64| {
            let rev_u = g[v].len();
            let rev_v = g[u].len();
            g[u].push(FlowEdge {
                to: v,
                cap,
                cost,
                rev: rev_u,
                flow: 0,
            });
            g[v].push(FlowEdge {
                to: u,
                cap: 0,
                cost: -cost,
                rev: rev_v,
                flow: 0,
            });
        };

        let total_req: isize = demand.iter().map(|(_, q)| *q).sum();
        for (i, &(_, dq)) in demand.iter().enumerate() {
            add_edge(&mut g, src, 1 + i, dq, 0.0);
        }
        let mut bip_refs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, &(_, dq)) in demand.iter().enumerate() {
            for (j, &(_, sq)) in supply.iter().enumerate() {
                let (c, _) = &pair_paths[&(i, j)];
                let e_idx = g[1 + i].len();
                add_edge(&mut g, 1 + i, 1 + n_d + j, dq.min(sq), *c);
                bip_refs.push((i, j, 1 + i, e_idx));
            }
        }
        for (j, &(_, sq)) in supply.iter().enumerate() {
            add_edge(&mut g, 1 + n_d + j, snk, sq, 0.0);
        }

        let mut sent = 0isize;
        while sent < total_req {
            let mut dist_f = vec![f64::INFINITY; n_nodes];
            let mut par_v = vec![usize::MAX; n_nodes];
            let mut par_e = vec![usize::MAX; n_nodes];
            let mut in_q = vec![false; n_nodes];
            dist_f[src] = 0.0;
            let mut q = VecDeque::from([src]);
            in_q[src] = true;
            while let Some(u) = q.pop_front() {
                in_q[u] = false;
                for (ei, e) in g[u].iter().enumerate() {
                    if e.cap > 0 && dist_f[u] + e.cost < dist_f[e.to] - 1e-12 {
                        dist_f[e.to] = dist_f[u] + e.cost;
                        par_v[e.to] = u;
                        par_e[e.to] = ei;
                        if !in_q[e.to] {
                            q.push_back(e.to);
                            in_q[e.to] = true;
                        }
                    }
                }
            }
            if !dist_f[snk].is_finite() {
                return Ok((f64::INFINITY, Vec::new()));
            }
            let mut aug = total_req - sent;
            let mut cv = snk;
            while cv != src {
                let pv = par_v[cv];
                aug = aug.min(g[pv][par_e[cv]].cap);
                cv = pv;
            }
            cv = snk;
            while cv != src {
                let pv = par_v[cv];
                let pe = par_e[cv];
                let rev_i = g[pv][pe].rev;
                g[pv][pe].cap -= aug;
                g[pv][pe].flow += aug;
                g[cv][rev_i].cap += aug;
                g[cv][rev_i].flow -= aug;
                cv = pv;
            }
            sent += aug;
        }

        for (i, j, u, e_idx) in bip_refs {
            let units = g[u][e_idx].flow;
            if units > 0 {
                let (c, pe) = &pair_paths[&(i, j)];
                for _ in 0..units {
                    augmented.extend(pe.iter().cloned());
                    added_cost += *c;
                }
            }
        }
    }

    let mut sorted = augmented.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    let mut adj_aug: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (u, v) in &sorted {
        adj_aug.entry(u.as_str()).or_default().push(v.as_str());
    }
    let mut curr = vec![root];
    let mut circuit = Vec::new();
    while let Some(&u) = curr.last() {
        if let Some(nbrs) = adj_aug.get_mut(u) {
            if let Some(nxt) = nbrs.pop() {
                curr.push(nxt);
                continue;
            }
        }
        circuit.push(curr.pop().unwrap());
    }
    circuit.reverse();
    let tour: Vec<(String, String)> = circuit
        .windows(2)
        .map(|w| (w[0].to_string(), w[1].to_string()))
        .collect();
    if tour.len() != augmented.len() || tour.is_empty() || tour[0].0 != tour[tour.len() - 1].1 {
        return Ok((f64::INFINITY, Vec::new()));
    }
    Ok((base_cost + added_cost, tour))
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
