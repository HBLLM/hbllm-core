//! Compact quantized dense vector storage + deterministic pure-Rust HNSW index.
//!
//! Stores dense embeddings as `f32` (2× smaller than `f64`), symmetric scalar `i8`
//! quantized unit vectors for fast traversal, and 1-bit sign signatures.
//! Guarantees exact cosine parity with Python on small/medium pools
//! (`<= EXACT_DENSE_THRESHOLD`) and switches to deterministic multi-layer HNSW
//! with exact `f32` reranking on larger pools. Zero `unsafe`.

use roaring::RoaringBitmap;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Adaptive crossover between exact linear scan and HNSW ANN traversal.
pub const EXACT_DENSE_THRESHOLD: usize = 512;

const HNSW_M: usize = 16;
const HNSW_M_MAX0: usize = 32;
const HNSW_EF_CONSTRUCTION: usize = 64;
const HNSW_EF_SEARCH: usize = 64;
const HNSW_MAX_LEVEL: usize = 16;

#[derive(Clone, Debug)]
struct DenseEntry {
    raw_f32: Vec<f32>,
    norm_f32: f32,
    q_i8: Vec<i8>,
    q_scale: f32,
    #[allow(dead_code)]
    sign_bits: Vec<u64>,
    span_id: String,
    active: bool,
}

#[derive(Clone, Copy, Debug)]
struct ScoredSlot {
    score: f32,
    slot: u32,
}

impl PartialEq for ScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for ScoredSlot {}

impl Ord for ScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.slot.cmp(&self.slot))
    }
}

impl PartialOrd for ScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug)]
struct RevScoredSlot {
    score: f32,
    slot: u32,
}

impl PartialEq for RevScoredSlot {
    fn eq(&self, other: &Self) -> bool {
        self.slot == other.slot && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for RevScoredSlot {}

impl Ord for RevScoredSlot {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.slot.cmp(&other.slot))
    }
}

impl PartialOrd for RevScoredSlot {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn l2_norm_f32(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

fn quantize_unit_i8_and_signs(raw_f32: &[f32], norm: f32) -> (Vec<i8>, f32, Vec<u64>) {
    let dim = raw_f32.len();
    let inv_norm = 1.0_f32 / norm;
    let mut max_abs = 0.0_f32;
    for &x in raw_f32 {
        let a = (x * inv_norm).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 0.0 {
        max_abs / 127.0_f32
    } else {
        1.0_f32
    };
    let inv_scale = 1.0_f32 / scale;
    let mut q_i8 = Vec::with_capacity(dim);
    let words = dim.div_ceil(64);
    let mut sign_bits = vec![0u64; words];
    for (i, &x) in raw_f32.iter().enumerate() {
        let u = x * inv_norm;
        let q = (u * inv_scale).round().clamp(-127.0, 127.0) as i8;
        q_i8.push(q);
        if u >= 0.0 {
            sign_bits[i / 64] |= 1u64 << (i % 64);
        }
    }
    (q_i8, scale, sign_bits)
}

#[inline]
fn quantized_cosine_i8(a: &[i8], scale_a: f32, b: &[i8], scale_b: f32) -> f32 {
    let mut dot: i32 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as i32) * (y as i32);
    }
    (dot as f32) * (scale_a * scale_b)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn deterministic_level(span_id: &str) -> usize {
    let hash = blake3::hash(span_id.as_bytes());
    let bytes = hash.as_bytes();
    let val = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let u = ((val as f64) + 1.0) / ((u64::MAX as f64) + 2.0);
    let m_l = 1.0_f64 / (HNSW_M as f64).ln();
    let lvl = ((-u.ln()) * m_l).floor() as usize;
    lvl.min(HNSW_MAX_LEVEL)
}

fn to_valid_f32_vec(vec: &[f64]) -> Option<(Vec<f32>, f32)> {
    if vec.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(vec.len());
    for &x in vec {
        if !x.is_finite() {
            return None;
        }
        let f = x as f32;
        if !f.is_finite() {
            return None;
        }
        out.push(f);
    }
    let norm = l2_norm_f32(&out);
    if norm <= 0.0 || !norm.is_finite() {
        return None;
    }
    Some((out, norm))
}

#[derive(Default)]
pub struct DenseVectorStore {
    entries: Vec<Option<DenseEntry>>,
    dense_slots: RoaringBitmap,
    layers: Vec<HashMap<u32, Vec<u32>>>,
    node_levels: HashMap<u32, usize>,
    entry_point: Option<u32>,
    max_level: usize,
    dim: Option<usize>,
    mixed_dims: bool,
    tombstone_count: usize,
}

impl DenseVectorStore {
    #[cfg(test)]
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.dense_slots.is_empty()
    }

    pub fn stats(&self) -> (usize, usize, bool) {
        let count = self.dense_slots.len() as usize;
        let uses_ann = count > EXACT_DENSE_THRESHOLD && !self.mixed_dims;
        (count, self.layers.len(), uses_ann)
    }

    pub fn get_f32_slice(&self, slot: u32) -> Option<&[f32]> {
        self.entries
            .get(slot as usize)
            .and_then(|e| e.as_ref())
            .filter(|e| e.active)
            .map(|e| e.raw_f32.as_slice())
    }

    pub fn get_f64_vec(&self, slot: u32) -> Vec<f64> {
        self.get_f32_slice(slot)
            .map(|s| s.iter().map(|&x| x as f64).collect())
            .unwrap_or_default()
    }

    pub fn exact_cosine(&self, slot: u32, query_f32: &[f32], query_norm: f32) -> f64 {
        if query_norm <= 0.0 || query_f32.is_empty() {
            return 0.0;
        }
        let Some(entry) = self
            .entries
            .get(slot as usize)
            .and_then(|e| e.as_ref())
            .filter(|e| e.active)
        else {
            return 0.0;
        };
        if entry.norm_f32 <= 0.0 || entry.raw_f32.len() != query_f32.len() {
            return 0.0;
        }
        let dot = dot_f32(query_f32, &entry.raw_f32) as f64;
        let denom = (query_norm as f64) * (entry.norm_f32 as f64) + 1e-9;
        let cos = dot / denom;
        if cos > 0.0 {
            cos
        } else {
            0.0
        }
    }

    fn clear_graph(&mut self) {
        self.layers.clear();
        self.node_levels.clear();
        self.entry_point = None;
        self.max_level = 0;
        self.tombstone_count = 0;
    }

    fn rebuild_graph(&mut self) {
        self.clear_graph();
        if self.mixed_dims {
            return;
        }
        let Some(target_dim) = self.dim else {
            return;
        };
        let mut active_ids: Vec<(u32, String)> = self
            .dense_slots
            .iter()
            .filter_map(|slot| {
                self.entries
                    .get(slot as usize)
                    .and_then(|e| e.as_ref())
                    .filter(|e| e.active && e.raw_f32.len() == target_dim)
                    .map(|e| (slot, e.span_id.clone()))
            })
            .collect();
        active_ids.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        for (slot, span_id) in active_ids {
            self.link_node(slot, &span_id);
        }
    }

    pub fn upsert(&mut self, slot: u32, span_id: &str, vec: &[f64]) {
        self.remove(slot);
        let Some((raw_f32, norm_f32)) = to_valid_f32_vec(vec) else {
            return;
        };
        let dim = raw_f32.len();
        let (q_i8, q_scale, sign_bits) = quantize_unit_i8_and_signs(&raw_f32, norm_f32);

        let slot_idx = slot as usize;
        if slot_idx >= self.entries.len() {
            self.entries.resize(slot_idx + 1, None);
        }
        self.entries[slot_idx] = Some(DenseEntry {
            raw_f32,
            norm_f32,
            q_i8,
            q_scale,
            sign_bits,
            span_id: span_id.to_string(),
            active: true,
        });
        self.dense_slots.insert(slot);

        match self.dim {
            None => self.dim = Some(dim),
            Some(existing) if existing != dim => {
                if !self.mixed_dims {
                    self.mixed_dims = true;
                    self.clear_graph();
                }
                return;
            }
            Some(_) => {}
        }
        if !self.mixed_dims {
            self.link_node(slot, span_id);
        }
    }

    pub fn remove(&mut self, slot: u32) {
        if !self.dense_slots.remove(slot) {
            return;
        }
        if let Some(cell) = self.entries.get_mut(slot as usize) {
            *cell = None;
        }
        if self.node_levels.contains_key(&slot) {
            self.tombstone_count += 1;
        }
        if self.dense_slots.is_empty() {
            self.dim = None;
            self.mixed_dims = false;
            self.clear_graph();
            return;
        }
        if self.tombstone_count > 256 && self.tombstone_count * 2 > self.dense_slots.len() as usize
        {
            self.rebuild_graph();
        }
    }

    pub fn compact_remap(&mut self, slot_remap: &[(u32, u32, String)]) {
        if slot_remap.is_empty() {
            self.entries.clear();
            self.dense_slots.clear();
            self.dim = None;
            self.mixed_dims = false;
            self.clear_graph();
            return;
        }
        let old_entries = std::mem::take(&mut self.entries);
        self.dense_slots.clear();
        self.dim = None;
        self.mixed_dims = false;
        self.clear_graph();

        let mut max_new_slot = 0usize;
        for &(_, new_slot, _) in slot_remap {
            max_new_slot = max_new_slot.max(new_slot as usize + 1);
        }
        self.entries = vec![None; max_new_slot];

        for &(old_slot, new_slot, _) in slot_remap {
            if let Some(Some(entry)) = old_entries.get(old_slot as usize) {
                if !entry.active {
                    continue;
                }
                let d = entry.raw_f32.len();
                match self.dim {
                    None => self.dim = Some(d),
                    Some(prev) if prev != d => self.mixed_dims = true,
                    Some(_) => {}
                }
                self.entries[new_slot as usize] = Some(entry.clone());
                self.dense_slots.insert(new_slot);
            }
        }
        if !self.mixed_dims && self.dim.is_some() {
            self.rebuild_graph();
        }
    }

    fn pair_score_q(&self, q_i8: &[i8], q_scale: f32, slot: u32) -> Option<f32> {
        let entry = self.entries.get(slot as usize)?.as_ref()?;
        if !entry.active {
            return None;
        }
        Some(quantized_cosine_i8(
            q_i8,
            q_scale,
            &entry.q_i8,
            entry.q_scale,
        ))
    }

    fn greedy_search_layer(&self, q_i8: &[i8], q_scale: f32, mut curr: u32, layer: usize) -> u32 {
        let mut curr_score = self
            .pair_score_q(q_i8, q_scale, curr)
            .unwrap_or(f32::NEG_INFINITY);
        let Some(adj) = self.layers.get(layer) else {
            return curr;
        };
        loop {
            let mut improved = false;
            if let Some(neighbors) = adj.get(&curr) {
                for &nb in neighbors {
                    if let Some(s) = self.pair_score_q(q_i8, q_scale, nb) {
                        if s > curr_score {
                            curr_score = s;
                            curr = nb;
                            improved = true;
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
        curr
    }

    fn search_layer_ef(
        &self,
        q_i8: &[i8],
        q_scale: f32,
        entry_slot: u32,
        layer: usize,
        ef: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> Vec<ScoredSlot> {
        let mut visited: HashSet<u32> = HashSet::with_capacity(ef * 2);
        let mut candidates: BinaryHeap<ScoredSlot> = BinaryHeap::new();
        let mut results: BinaryHeap<RevScoredSlot> = BinaryHeap::new();

        visited.insert(entry_slot);
        let ep_score = self
            .pair_score_q(q_i8, q_scale, entry_slot)
            .unwrap_or(f32::NEG_INFINITY);
        candidates.push(ScoredSlot {
            score: ep_score,
            slot: entry_slot,
        });
        let ep_allowed =
            self.dense_slots.contains(entry_slot) && allowed.is_none_or(|a| a.contains(entry_slot));
        if ep_allowed {
            results.push(RevScoredSlot {
                score: ep_score,
                slot: entry_slot,
            });
        }

        let Some(adj) = self.layers.get(layer) else {
            return results
                .into_vec()
                .into_iter()
                .map(|r| ScoredSlot {
                    score: r.score,
                    slot: r.slot,
                })
                .collect();
        };

        while let Some(curr) = candidates.pop() {
            if results.len() >= ef {
                if let Some(worst) = results.peek() {
                    if curr.score < worst.score {
                        break;
                    }
                }
            }
            if let Some(neighbors) = adj.get(&curr.slot) {
                for &nb in neighbors {
                    if !visited.insert(nb) {
                        continue;
                    }
                    let Some(nb_score) = self.pair_score_q(q_i8, q_scale, nb) else {
                        // Tombstoned node: still expand edges so graph stays connected.
                        if let Some(nb_adj) = adj.get(&nb) {
                            for &hop in nb_adj {
                                if visited.insert(hop) {
                                    if let Some(hs) = self.pair_score_q(q_i8, q_scale, hop) {
                                        let should_push = results.len() < ef
                                            || results.peek().is_none_or(|w| hs >= w.score);
                                        if should_push {
                                            candidates.push(ScoredSlot {
                                                score: hs,
                                                slot: hop,
                                            });
                                            if self.dense_slots.contains(hop)
                                                && allowed.is_none_or(|a| a.contains(hop))
                                            {
                                                results.push(RevScoredSlot {
                                                    score: hs,
                                                    slot: hop,
                                                });
                                                if results.len() > ef {
                                                    results.pop();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    };
                    let should_push =
                        results.len() < ef || results.peek().is_none_or(|w| nb_score >= w.score);
                    if should_push {
                        candidates.push(ScoredSlot {
                            score: nb_score,
                            slot: nb,
                        });
                        if self.dense_slots.contains(nb) && allowed.is_none_or(|a| a.contains(nb)) {
                            results.push(RevScoredSlot {
                                score: nb_score,
                                slot: nb,
                            });
                            if results.len() > ef {
                                results.pop();
                            }
                        }
                    }
                }
            }
        }

        let mut out: Vec<ScoredSlot> = results
            .into_vec()
            .into_iter()
            .map(|r| ScoredSlot {
                score: r.score,
                slot: r.slot,
            })
            .collect();
        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.slot.cmp(&b.slot))
        });
        out
    }

    fn link_node(&mut self, slot: u32, span_id: &str) {
        let level = deterministic_level(span_id);
        while self.layers.len() <= level {
            self.layers.push(HashMap::new());
        }
        self.node_levels.insert(slot, level);

        let Some((q_i8, q_scale)) = self
            .entries
            .get(slot as usize)
            .and_then(|e| e.as_ref())
            .map(|e| (e.q_i8.clone(), e.q_scale))
        else {
            return;
        };

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(slot);
            self.max_level = level;
            for layer in self.layers.iter_mut().take(level + 1) {
                layer.entry(slot).or_default();
            }
            return;
        };

        // Ensure entry point is alive or advance from highest active layer
        if !self.dense_slots.contains(curr_ep) {
            self.entry_point = Some(slot);
            self.max_level = level;
        }

        if self.max_level > level {
            for l in ((level + 1)..=self.max_level).rev() {
                curr_ep = self.greedy_search_layer(&q_i8, q_scale, curr_ep, l);
            }
        }

        let top_connect = level.min(self.max_level);
        for l in (0..=top_connect).rev() {
            let max_m = if l == 0 { HNSW_M_MAX0 } else { HNSW_M };
            let mut found =
                self.search_layer_ef(&q_i8, q_scale, curr_ep, l, HNSW_EF_CONSTRUCTION, None);
            if let Some(best) = found.first() {
                curr_ep = best.slot;
            }
            found.retain(|s| s.slot != slot);
            found.truncate(max_m);
            let neighbors: Vec<u32> = found.into_iter().map(|s| s.slot).collect();
            self.layers[l].insert(slot, neighbors.clone());

            for nb in neighbors {
                let nb_list = self.layers[l].entry(nb).or_default();
                if !nb_list.contains(&slot) {
                    nb_list.push(slot);
                    if nb_list.len() > max_m {
                        let Some((nb_q, nb_s)) = self
                            .entries
                            .get(nb as usize)
                            .and_then(|e| e.as_ref())
                            .map(|e| (e.q_i8.clone(), e.q_scale))
                        else {
                            continue;
                        };
                        let mut scored: Vec<(f32, u32)> = nb_list
                            .iter()
                            .filter_map(|&other| {
                                self.entries
                                    .get(other as usize)
                                    .and_then(|e| e.as_ref())
                                    .filter(|e| e.active)
                                    .map(|e| {
                                        (
                                            quantized_cosine_i8(&nb_q, nb_s, &e.q_i8, e.q_scale),
                                            other,
                                        )
                                    })
                            })
                            .collect();
                        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        scored.truncate(max_m);
                        *nb_list = scored.into_iter().map(|(_, s)| s).collect();
                    }
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(slot);
        }
    }

    pub fn search_candidates(
        &self,
        query_vec: &[f64],
        top_k: usize,
        allowed: Option<&RoaringBitmap>,
    ) -> Vec<(u32, f64)> {
        if top_k == 0 || self.dense_slots.is_empty() {
            return Vec::new();
        }
        let Some((query_f32, query_norm)) = to_valid_f32_vec(query_vec) else {
            return Vec::new();
        };

        let pool_len = match allowed {
            Some(a) => (&self.dense_slots & a).len(),
            None => self.dense_slots.len(),
        };
        if pool_len == 0 {
            return Vec::new();
        }

        let total_active = self.dense_slots.len();
        let tight_filter = allowed.is_some() && pool_len.saturating_mul(20) < total_active;
        let use_exact = pool_len <= EXACT_DENSE_THRESHOLD as u64
            || self.mixed_dims
            || self.dim != Some(query_f32.len())
            || self.entry_point.is_none()
            || self.layers.is_empty()
            || tight_filter;

        if use_exact {
            let mut hits: Vec<(u32, f64)> = Vec::new();
            match allowed {
                Some(a) => {
                    for slot in &self.dense_slots & a {
                        let cos = self.exact_cosine(slot, &query_f32, query_norm);
                        if cos > 0.0 {
                            hits.push((slot, cos));
                        }
                    }
                }
                None => {
                    for slot in &self.dense_slots {
                        let cos = self.exact_cosine(slot, &query_f32, query_norm);
                        if cos > 0.0 {
                            hits.push((slot, cos));
                        }
                    }
                }
            }
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return hits;
        }

        // HNSW ANN traversal using quantized i8 cosine, then exact f32 rerank.
        let (q_i8, q_scale, _) = quantize_unit_i8_and_signs(&query_f32, query_norm);
        let mut curr_ep = match self.entry_point {
            Some(ep) => ep,
            None => return Vec::new(),
        };
        for l in (1..=self.max_level).rev() {
            curr_ep = self.greedy_search_layer(&q_i8, q_scale, curr_ep, l);
        }
        let ef = top_k.saturating_mul(8).max(HNSW_EF_SEARCH);
        let ann_cands = self.search_layer_ef(&q_i8, q_scale, curr_ep, 0, ef, allowed);
        let mut reranked: Vec<(u32, f64)> = ann_cands
            .into_iter()
            .filter_map(|c| {
                let cos = self.exact_cosine(c.slot, &query_f32, query_norm);
                if cos > 0.0 {
                    Some((c.slot, cos))
                } else {
                    None
                }
            })
            .collect();
        reranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        reranked.truncate(ef);
        reranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_vec(seed: u64, dim: usize) -> Vec<f64> {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut out = Vec::with_capacity(dim);
        for _ in 0..dim {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = ((x >> 40) as f64) / ((1u64 << 24) as f64) * 2.0 - 1.0;
            out.push(f);
        }
        out
    }

    #[test]
    fn test_exact_cosine_quantization_and_determinism() {
        let mut s1 = DenseVectorStore::new();
        let mut s2 = DenseVectorStore::new();
        for i in 0..64u32 {
            let v = pseudo_vec(i as u64 + 1, 32);
            let sid = format!("span_{i}");
            s1.upsert(i, &sid, &v);
            s2.upsert(i, &sid, &v);
        }
        assert_eq!(s1.stats(), s2.stats());
        assert!(!s1.stats().2); // <= EXACT_DENSE_THRESHOLD
        assert_eq!(s1.node_levels, s2.node_levels);
        assert_eq!(s1.entry_point, s2.entry_point);

        let q = pseudo_vec(17, 32);
        let h1 = s1.search_candidates(&q, 5, None);
        let h2 = s2.search_candidates(&q, 5, None);
        assert_eq!(h1, h2);
        assert_eq!(h1[0].0, 16);
        assert!((h1[0].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_hnsw_recall_filtering_and_compaction() {
        let n = 1500usize;
        let dim = 48usize;
        let mut store = DenseVectorStore::new();
        let mut vecs: Vec<Vec<f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let v = pseudo_vec(i as u64 + 100, dim);
            store.upsert(i as u32, &format!("s_{i:04}"), &v);
            vecs.push(v);
        }
        let (cnt, layers, uses_ann) = store.stats();
        assert_eq!(cnt, n);
        assert!(layers >= 1);
        assert!(uses_ann);

        // Check recall@10 over 20 queries anchored at corpus items plus perturbed queries.
        let mut hits_total = 0usize;
        let mut expected_total = 0usize;
        for qi in 0..20usize {
            let base = &vecs[qi * 70];
            let noise = pseudo_vec(9000 + qi as u64, dim);
            let q: Vec<f64> = base
                .iter()
                .zip(noise.iter())
                .map(|(a, b)| a + 0.05 * b)
                .collect();
            let (qf, qn) = to_valid_f32_vec(&q).unwrap();

            let mut exact: Vec<(u32, f64)> = (0..n as u32)
                .map(|s| (s, store.exact_cosine(s, &qf, qn)))
                .filter(|&(_, c)| c > 0.0)
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let exact_top10: HashSet<u32> = exact.iter().take(10).map(|&(s, _)| s).collect();

            let ann_top10: HashSet<u32> = store
                .search_candidates(&q, 10, None)
                .into_iter()
                .take(10)
                .map(|(s, _)| s)
                .collect();

            hits_total += exact_top10.intersection(&ann_top10).count();
            expected_total += exact_top10.len();
        }
        let recall = hits_total as f64 / expected_total.max(1) as f64;
        assert!(
            recall >= 0.90,
            "expected HNSW recall@10 >= 0.90, got {recall:.3}"
        );

        // Filtered RoaringBitmap search
        let mut allowed = RoaringBitmap::new();
        for s in (0..n as u32).step_by(3) {
            allowed.insert(s);
        }
        let filtered = store.search_candidates(&vecs[300], 5, Some(&allowed));
        assert!(!filtered.is_empty());
        assert_eq!(filtered[0].0, 300);
        assert!(filtered.iter().all(|&(s, _)| allowed.contains(s)));

        // Tight filter (< 5%) falls back to exact scan cleanly
        let mut tight = RoaringBitmap::new();
        tight.insert(7);
        tight.insert(42);
        let tight_hits = store.search_candidates(&vecs[42], 2, Some(&tight));
        assert_eq!(tight_hits[0].0, 42);

        // Compaction remap preserves active vectors and drops removed ones
        store.remove(300);
        let mut remap = Vec::new();
        let mut new_id = 0u32;
        for old in 0..n as u32 {
            if old == 300 {
                continue;
            }
            remap.push((old, new_id, format!("s_{old:04}")));
            new_id += 1;
        }
        store.compact_remap(&remap);
        assert_eq!(store.stats().0, n - 1);
        let post = store.search_candidates(&vecs[299], 5, None);
        assert_eq!(post[0].0, 299);
    }

    #[test]
    fn test_mixed_dims_and_nonfinite_safety() {
        let mut store = DenseVectorStore::new();
        store.upsert(0, "bad_nan", &[f64::NAN, 1.0]);
        store.upsert(1, "bad_zero", &[0.0, 0.0]);
        assert!(store.is_empty());

        store.upsert(0, "d2", &[1.0, 0.0]);
        store.upsert(1, "d3", &[0.0, 1.0, 0.0]);
        assert_eq!(store.stats().0, 2);
        assert!(!store.stats().2); // mixed dims stays on exact fallback
        let h = store.search_candidates(&[0.0, 1.0, 0.0], 5, None);
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].0, 1);
    }
}
