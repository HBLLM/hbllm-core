//! Pure-Rust spatial and hashing algorithms for the HCIR graph substrate.
//!
//! Zero PyO3 or Python dependencies. Safe to link into standalone Rust binaries,
//! mobile targets, and CLI tools compiled with `--no-default-features`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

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
}
