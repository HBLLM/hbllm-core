//! Domain-blind Rust graph-frontier BFS and weighted geodesic search ALUs.
//!
//! Shared Layer-0 acceleration for general spatial, symbolic transition-graph,
//! and multi-step planning outside turn-based adversarial worlds.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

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
