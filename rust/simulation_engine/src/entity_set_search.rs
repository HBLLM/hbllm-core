//! Bounded multi-step search over factored non-ego entity-set dynamics.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

/// Canonical entity tuple `(feat, row, col)`.
pub type EntityTriplet = (i32, i32, i32);

/// Modeled dynamics for a single discrete action over active features.
#[derive(Clone, Debug)]
pub struct EntityActionModel {
    /// Per-feature modal displacement `(feat, dr, dc)`.
    pub feat_deltas: Vec<(i32, i32, i32)>,
    /// Global modal displacement fallback `(dr, dc)`.
    pub global_delta: Option<(i32, i32)>,
    /// Per-feature modal in-place attribute transitions `(old_feat, new_feat)`.
    pub inplace_flips: Vec<(i32, i32)>,
    /// Active features modulated by this action.
    pub active_feats: Vec<i32>,
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct AStarNode {
    f_score: usize,
    h_score: usize,
    g_score: usize,
    tie: usize,
    entities: Vec<EntityTriplet>,
    path: Vec<usize>,
}

#[inline]
fn modal_delta_for(action: &EntityActionModel, feat: i32) -> Option<(i32, i32)> {
    for &(f, dr, dc) in &action.feat_deltas {
        if f == feat {
            return Some((dr, dc));
        }
    }
    action.global_delta
}

#[inline]
fn inplace_flip_for(action: &EntityActionModel, feat: i32) -> Option<i32> {
    for &(old_f, new_f) in &action.inplace_flips {
        if old_f == feat {
            return Some(new_f);
        }
    }
    None
}

fn predict_next(
    entities: &[EntityTriplet],
    action: &EntityActionModel,
    barriers: &HashSet<(i32, i32)>,
    height: i32,
    width: i32,
) -> Option<Vec<EntityTriplet>> {
    if entities.is_empty() || height <= 0 || width <= 0 {
        return None;
    }
    let mut nxt = Vec::with_capacity(entities.len());
    let mut changed = false;
    for &(feat, rr, cc) in entities {
        if !action.active_feats.contains(&feat) {
            nxt.push((feat, rr, cc));
            continue;
        }
        if let Some((dr, dc)) = modal_delta_for(action, feat) {
            if dr != 0 || dc != 0 {
                let mut nr = (rr + dr).clamp(0, height - 1);
                let mut nc = (cc + dc).clamp(0, width - 1);
                if barriers.contains(&(nr, nc)) {
                    nr = rr;
                    nc = cc;
                }
                if nr != rr || nc != cc {
                    changed = true;
                }
                nxt.push((feat, nr, nc));
                continue;
            }
        }
        if let Some(new_f) = inplace_flip_for(action, feat) {
            if new_f != feat {
                changed = true;
            }
            nxt.push((new_f, rr, cc));
            continue;
        }
        nxt.push((feat, rr, cc));
    }
    if !changed {
        return None;
    }
    nxt.sort_unstable();
    Some(nxt)
}

#[inline]
fn project_active(entities: &[EntityTriplet], union_active: &HashSet<i32>) -> Vec<EntityTriplet> {
    if union_active.is_empty() {
        return entities.to_vec();
    }
    let sub: Vec<EntityTriplet> = entities
        .iter()
        .copied()
        .filter(|(f, _, _)| union_active.contains(f))
        .collect();
    if sub.is_empty() {
        entities.to_vec()
    } else {
        sub
    }
}

#[inline]
fn min_target_dist(
    entities: &[EntityTriplet],
    union_active: &HashSet<i32>,
    goal_targets: &[(i32, i32)],
) -> usize {
    if goal_targets.is_empty() || entities.is_empty() {
        return usize::MAX;
    }
    let mut best = usize::MAX;
    let use_filter =
        !union_active.is_empty() && entities.iter().any(|(f, _, _)| union_active.contains(f));
    for &(f, rr, cc) in entities {
        if use_filter && !union_active.contains(&f) {
            continue;
        }
        for &(gr, gc) in goal_targets {
            let d = (rr - gr).unsigned_abs() as usize + (cc - gc).unsigned_abs() as usize;
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// Search multi-step action sequences over factored active entity dynamics.
#[allow(clippy::too_many_arguments)]
pub fn rust_search_entity_set_dynamics(
    start_entities: &[EntityTriplet],
    height: i32,
    width: i32,
    barriers: &[(i32, i32)],
    actions: &[EntityActionModel],
    blocked_first_actions: &[usize],
    visited_projections: &[Vec<EntityTriplet>],
    goal_targets: &[(i32, i32)],
    max_depth: usize,
    max_expansions: usize,
) -> Result<Option<Vec<usize>>, String> {
    if height <= 0 || width <= 0 {
        return Err(format!("invalid grid shape ({height}, {width})"));
    }
    if max_depth > 16 {
        return Err(format!("max_depth ({max_depth}) exceeds cap 16"));
    }
    if max_expansions > 4096 {
        return Err(format!(
            "max_expansions ({max_expansions}) exceeds cap 4096"
        ));
    }
    if start_entities.is_empty() || actions.len() < 2 || max_depth == 0 || max_expansions == 0 {
        return Ok(None);
    }

    let mut start_sorted = start_entities.to_vec();
    start_sorted.sort_unstable();

    let barrier_set: HashSet<(i32, i32)> = barriers.iter().copied().collect();
    let blocked_set: HashSet<usize> = blocked_first_actions.iter().copied().collect();

    let mut union_active: HashSet<i32> = HashSet::new();
    for act in actions {
        for &f in &act.active_feats {
            union_active.insert(f);
        }
    }

    let mut visited_set: HashSet<Vec<EntityTriplet>> =
        HashSet::with_capacity(visited_projections.len() + 1);
    for vp in visited_projections {
        let mut s = vp.clone();
        s.sort_unstable();
        visited_set.insert(s);
    }
    visited_set.insert(project_active(&start_sorted, &union_active));

    if !goal_targets.is_empty() {
        let base_d = min_target_dist(&start_sorted, &union_active, goal_targets);
        let mut heap: BinaryHeap<Reverse<AStarNode>> = BinaryHeap::new();
        let mut seen_best_g: HashMap<Vec<EntityTriplet>, usize> = HashMap::new();
        seen_best_g.insert(start_sorted.clone(), 0);
        let mut tie = 0usize;
        heap.push(Reverse(AStarNode {
            f_score: base_d,
            h_score: base_d,
            g_score: 0,
            tie,
            entities: start_sorted.clone(),
            path: Vec::new(),
        }));

        let mut expansions = 0usize;
        let mut best_reducing: Option<(usize, usize, Vec<usize>)> = None;

        while let Some(Reverse(node)) = heap.pop() {
            expansions += 1;
            if expansions > max_expansions {
                break;
            }
            if !node.path.is_empty() && node.h_score == 0 {
                return Ok(Some(node.path));
            }
            if !node.path.is_empty() && node.entities != start_sorted && node.h_score < base_d {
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
            for (act_idx, act) in actions.iter().enumerate() {
                if node.g_score == 0 && blocked_set.contains(&act_idx) {
                    continue;
                }
                let Some(nxt) = predict_next(&node.entities, act, &barrier_set, height, width)
                else {
                    continue;
                };
                let next_g = node.g_score + 1;
                if let Some(&prev_g) = seen_best_g.get(&nxt) {
                    if prev_g <= next_g {
                        continue;
                    }
                }
                seen_best_g.insert(nxt.clone(), next_g);
                let h = min_target_dist(&nxt, &union_active, goal_targets);
                let mut nxt_path = node.path.clone();
                nxt_path.push(act_idx);
                tie += 1;
                heap.push(Reverse(AStarNode {
                    f_score: next_g.saturating_add(h),
                    h_score: h,
                    g_score: next_g,
                    tie,
                    entities: nxt,
                    path: nxt_path,
                }));
            }
        }
        return Ok(best_reducing.map(|(_, _, p)| p));
    }

    // Exploration BFS toward novel active-entity projections
    let mut queue: VecDeque<(Vec<EntityTriplet>, Vec<usize>)> = VecDeque::new();
    let mut seen: HashSet<Vec<EntityTriplet>> = HashSet::new();
    seen.insert(start_sorted.clone());
    queue.push_back((start_sorted.clone(), Vec::new()));
    let mut expansions = 0usize;

    while let Some((cur, path)) = queue.pop_front() {
        expansions += 1;
        if expansions > max_expansions {
            break;
        }
        if !path.is_empty() && cur != start_sorted {
            let proj = project_active(&cur, &union_active);
            if !visited_set.contains(&proj) {
                return Ok(Some(path));
            }
        }
        if path.len() >= max_depth {
            continue;
        }
        for (act_idx, act) in actions.iter().enumerate() {
            if path.is_empty() && blocked_set.contains(&act_idx) {
                continue;
            }
            let Some(nxt) = predict_next(&cur, act, &barrier_set, height, width) else {
                continue;
            };
            if !seen.insert(nxt.clone()) {
                continue;
            }
            let mut nxt_path = path.clone();
            nxt_path.push(act_idx);
            queue.push_back((nxt, nxt_path));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_translation_and_barrier_avoidance_to_goal() {
        let start = vec![(3, 1, 1), (9, 4, 4)]; // feat 3 is active, feat 9 is static clutter
        let actions = vec![
            EntityActionModel {
                feat_deltas: vec![(3, 0, 1)],
                global_delta: Some((0, 1)),
                inplace_flips: vec![],
                active_feats: vec![3],
            },
            EntityActionModel {
                feat_deltas: vec![(3, 1, 0)],
                global_delta: Some((1, 0)),
                inplace_flips: vec![],
                active_feats: vec![3],
            },
        ];
        let barriers = vec![(1, 2)]; // force down first, then right
        let res = rust_search_entity_set_dynamics(
            &start,
            6,
            6,
            &barriers,
            &actions,
            &[],
            &[],
            &[(2, 2)],
            8,
            512,
        )
        .expect("valid search");
        assert_eq!(res, Some(vec![1, 0]));
    }

    #[test]
    fn test_inplace_flip_reaches_novel_projection() {
        let start = vec![(5, 2, 2), (1, 0, 0)];
        let actions = vec![
            EntityActionModel {
                feat_deltas: vec![],
                global_delta: None,
                inplace_flips: vec![(5, 6)],
                active_feats: vec![5],
            },
            EntityActionModel {
                feat_deltas: vec![],
                global_delta: None,
                inplace_flips: vec![(6, 7)],
                active_feats: vec![6],
            },
        ];
        // Direct step 0 leads to (6,2,2) already visited -> BFS chains action 0 then action 1 to reach (7,2,2)!
        let visited = vec![vec![(6, 2, 2)]];
        let res = rust_search_entity_set_dynamics(
            &start,
            6,
            6,
            &[],
            &actions,
            &[],
            &visited,
            &[],
            8,
            512,
        )
        .expect("valid search");
        assert_eq!(res, Some(vec![0, 1]));
    }

    #[test]
    fn test_invalid_bounds_rejected() {
        assert!(rust_search_entity_set_dynamics(
            &[(1, 0, 0)],
            0,
            6,
            &[],
            &[],
            &[],
            &[],
            &[],
            6,
            100
        )
        .is_err());
        assert!(rust_search_entity_set_dynamics(
            &[(1, 0, 0)],
            6,
            6,
            &[],
            &[],
            &[],
            &[],
            &[],
            20,
            100
        )
        .is_err());
    }
}
