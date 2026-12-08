//! Bounded A* counterfactual search over learned discrete variable transition stencils.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// List of `(var_idx, [(old_val, new_val), ...])` rules for one modeled operator.
pub type OpTransitions = Vec<(usize, Vec<(i32, i32)>)>;

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct SearchNode {
    f_score: usize,
    h_score: usize,
    g_score: usize,
    tie: usize,
    state: Vec<i32>,
    path: Vec<usize>,
}

#[inline]
fn predict_var(pairs: &[(i32, i32)], cur_v: i32, palette: &HashSet<i32>) -> Option<i32> {
    for &(ov, nv) in pairs {
        if ov == cur_v {
            return Some(nv);
        }
    }
    if pairs.len() >= 2 {
        let mut unique_delta: Option<i32> = None;
        for &(ov, nv) in pairs {
            let d = nv.wrapping_sub(ov);
            match unique_delta {
                None => unique_delta = Some(d),
                Some(prev_d) if prev_d == d => {}
                Some(_) => return None,
            }
        }
        if let Some(d) = unique_delta {
            let cand = cur_v.wrapping_add(d);
            if palette.is_empty() || palette.contains(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

#[inline]
fn hamming_distance(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
}

/// Bounded best-first / A* search over learned discrete variable transition rules.
pub fn rust_search_counterfactual_vars(
    start_vals: &[i32],
    goal_vals: &[i32],
    ops: &[OpTransitions],
    blocked_first_ops: &[usize],
    palette: &[i32],
    max_depth: usize,
    max_expansions: usize,
) -> Result<Option<Vec<usize>>, String> {
    if start_vals.is_empty() {
        return Err("start_vals must not be empty".to_string());
    }
    if start_vals.len() != goal_vals.len() {
        return Err(format!(
            "start_vals len ({}) != goal_vals len ({})",
            start_vals.len(),
            goal_vals.len()
        ));
    }
    let n_vars = start_vals.len();
    for (op_i, op_rules) in ops.iter().enumerate() {
        for &(var_idx, _) in op_rules {
            if var_idx >= n_vars {
                return Err(format!(
                    "operator {} var_idx {} out of bounds for {} vars",
                    op_i, var_idx, n_vars
                ));
            }
        }
    }

    let d0 = hamming_distance(start_vals, goal_vals);
    if d0 == 0 || ops.is_empty() || max_depth == 0 || max_expansions == 0 {
        return Ok(None);
    }

    let palette_set: HashSet<i32> = palette.iter().copied().collect();
    let blocked_set: HashSet<usize> = blocked_first_ops.iter().copied().collect();

    if ops.len() == 1 {
        if blocked_set.contains(&0) {
            return Ok(None);
        }
        let mut nxt = start_vals.to_vec();
        for &(var_idx, ref pairs) in &ops[0] {
            if let Some(nv) = predict_var(pairs, nxt[var_idx], &palette_set) {
                nxt[var_idx] = nv;
            }
        }
        let d1 = hamming_distance(&nxt, goal_vals);
        if d1 < d0 {
            return Ok(Some(vec![0]));
        }
        return Ok(None);
    }

    let mut tie = 0usize;
    let mut heap: BinaryHeap<Reverse<SearchNode>> = BinaryHeap::new();
    let start_vec = start_vals.to_vec();
    heap.push(Reverse(SearchNode {
        f_score: d0,
        h_score: d0,
        g_score: 0,
        tie,
        state: start_vec.clone(),
        path: Vec::new(),
    }));

    let mut visited_best_g: HashMap<Vec<i32>, usize> = HashMap::new();
    visited_best_g.insert(start_vec, 0);

    let mut expansions = 0usize;
    let mut best_reducing: Option<(usize, usize, Vec<usize>)> = None;

    while let Some(Reverse(node)) = heap.pop() {
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        if node.h_score == 0 && !node.path.is_empty() {
            return Ok(Some(node.path));
        }
        if node.state != start_vals && node.h_score < d0 && !node.path.is_empty() {
            let better = match &best_reducing {
                None => true,
                Some((bh, bg, _)) => (node.h_score, node.g_score) < (*bh, *bg),
            };
            if better {
                best_reducing = Some((node.h_score, node.g_score, node.path.clone()));
            }
        }
        if node.g_score >= max_depth {
            continue;
        }

        for (op_idx, op_rules) in ops.iter().enumerate() {
            if node.g_score == 0 && blocked_set.contains(&op_idx) {
                continue;
            }
            let mut nxt = node.state.clone();
            let mut changed_any = false;
            for &(var_idx, ref pairs) in op_rules {
                if let Some(nv) = predict_var(pairs, nxt[var_idx], &palette_set) {
                    if nv != nxt[var_idx] {
                        nxt[var_idx] = nv;
                        changed_any = true;
                    }
                }
            }
            if !changed_any {
                continue;
            }
            let ng = node.g_score + 1;
            if let Some(&prev_g) = visited_best_g.get(&nxt) {
                if prev_g <= ng {
                    continue;
                }
            }
            visited_best_g.insert(nxt.clone(), ng);
            let nh = hamming_distance(&nxt, goal_vals);
            tie += 1;
            let mut npath = node.path.clone();
            npath.push(op_idx);
            heap.push(Reverse(SearchNode {
                f_score: ng + nh,
                h_score: nh,
                g_score: ng,
                tie,
                state: nxt,
                path: npath,
            }));
        }
    }

    Ok(best_reducing.map(|(_, _, p)| p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_two_step_coupled_toggle_escapes_local_minimum() {
        let start = vec![0, 1, 0];
        let goal = vec![1, 1, 1];
        let op0 = vec![(0, vec![(0, 1), (1, 0)]), (1, vec![(0, 1), (1, 0)])];
        let op1 = vec![(1, vec![(0, 1), (1, 0)]), (2, vec![(0, 1), (1, 0)])];
        let res = rust_search_counterfactual_vars(&start, &goal, &[op0, op1], &[], &[0, 1], 6, 500)
            .expect("valid search");
        assert_eq!(res, Some(vec![0, 1]));
    }

    #[test]
    fn test_blocked_root_op_avoided() {
        let start = vec![0, 1, 0];
        let goal = vec![1, 1, 1];
        let op0 = vec![(0, vec![(0, 1), (1, 0)]), (1, vec![(0, 1), (1, 0)])];
        let op1 = vec![(1, vec![(0, 1), (1, 0)]), (2, vec![(0, 1), (1, 0)])];
        let res =
            rust_search_counterfactual_vars(&start, &goal, &[op0, op1], &[0], &[0, 1], 6, 500)
                .expect("valid search");
        // With op0 blocked at root, [op1 -> (0,0,1), op0 -> (1,1,1)] still solves it!
        assert_eq!(res, Some(vec![1, 0]));
    }

    #[test]
    fn test_invalid_bounds_return_err() {
        assert!(rust_search_counterfactual_vars(&[], &[], &[], &[], &[], 6, 500).is_err());
        assert!(rust_search_counterfactual_vars(&[0, 1], &[0], &[], &[], &[], 6, 500).is_err());
        let bad_op = vec![(5, vec![(0, 1)])];
        assert!(
            rust_search_counterfactual_vars(&[0, 1], &[1, 1], &[bad_op], &[], &[], 6, 500).is_err()
        );
    }
}
