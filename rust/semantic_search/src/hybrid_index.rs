//! Incremental multi-tenant hybrid span index (exact, symbol, BM25, sparse TF-IDF, optional dense).

use crate::redb_store::{RedbSpanIndexStore, RedbSpanPayload};
use crate::vector_index::DenseVectorStore;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use regex::Regex;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

static TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{L}\p{M}\p{N}_]+").expect("valid token regex"));

type ChannelTuple = (f64, f64, f64, f64, f64, Option<usize>);
type HitTuple = (
    String,
    String,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    Option<usize>,
);

struct SpanRecord {
    span_id: String,
    doc_id: String,
    ordinal: usize,
    text_raw: String,
    text_lower: String,
    symbols_exact: HashSet<String>,
    symbols_lower: HashSet<String>,
    tf: HashMap<String, usize>,
    doc_len: usize,
    sym_keys: Vec<String>,
    active: bool,
}

type BatchSpanItem = (
    String,
    String,
    String,
    usize,
    String,
    Vec<String>,
    Vec<f64>,
    Option<Vec<String>>,
);

#[derive(Default)]
struct TenantIndex {
    spans: Vec<SpanRecord>,
    id_to_slot: HashMap<String, usize>,
    active_slots: RoaringBitmap,
    doc_slots: HashMap<String, RoaringBitmap>,
    postings: HashMap<String, HashMap<usize, usize>>,
    term_bitmaps: HashMap<String, RoaringBitmap>,
    symbol_postings: HashMap<String, RoaringBitmap>,
    doc_freqs: HashMap<String, usize>,
    section_paths: HashMap<String, Vec<String>>,
    dense_index: DenseVectorStore,
    non_finite_dense_ids: HashSet<String>,
    free_slots: Vec<usize>,
    active_count: usize,
    total_doc_len: usize,
}

fn tokenize_lower(text: &str) -> Vec<String> {
    TOKEN_RE
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect()
}

fn split_identifier_parts(ident: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let lower_full = ident.to_lowercase();
    if !lower_full.is_empty() {
        parts.push(lower_full);
    }
    for seg in ident.split('_').filter(|s| !s.is_empty()) {
        let low = seg.to_lowercase();
        if !parts.contains(&low) {
            parts.push(low);
        }
        // Split CamelCase boundaries
        let mut cur = String::new();
        for ch in seg.chars() {
            if ch.is_uppercase() && !cur.is_empty() {
                let p = cur.to_lowercase();
                if p.len() >= 2 && !parts.contains(&p) {
                    parts.push(p);
                }
                cur.clear();
            }
            cur.push(ch);
        }
        if !cur.is_empty() {
            let p = cur.to_lowercase();
            if p.len() >= 2 && !parts.contains(&p) {
                parts.push(p);
            }
        }
    }
    parts
}

fn extract_symbol_keys(symbols: &[String], text: &str) -> Vec<String> {
    let mut keys: HashSet<String> = HashSet::new();
    for s in symbols {
        for part in split_identifier_parts(s) {
            keys.insert(part);
        }
    }
    for m in TOKEN_RE.find_iter(text) {
        let tok = m.as_str();
        let has_internal_upper = tok.chars().skip(1).any(|c| c.is_uppercase());
        if tok.contains('_') || has_internal_upper {
            for part in split_identifier_parts(tok) {
                keys.insert(part);
            }
        }
    }
    keys.into_iter().collect()
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn to_f32_query(v: &[f64]) -> (Vec<f32>, f32) {
    let q_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let norm = q_f32.iter().map(|&x| x * x).sum::<f32>().sqrt();
    (q_f32, norm)
}

fn to_finite_f32_vec(v: &[f64]) -> Vec<f32> {
    if v.is_empty() {
        return Vec::new();
    }
    let out: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    if out.iter().any(|x| !x.is_finite()) {
        return Vec::new();
    }
    out
}

fn byte_to_char_offset(s: &str, byte_idx: usize) -> usize {
    s.get(..byte_idx).map_or(0, |prefix| prefix.chars().count())
}

impl TenantIndex {
    fn remove_slot(&mut self, slot: usize) {
        if slot >= self.spans.len() || !self.spans[slot].active {
            return;
        }
        let rec = &mut self.spans[slot];
        let slot_u32 = slot as u32;
        rec.active = false;
        self.active_count = self.active_count.saturating_sub(1);
        self.total_doc_len = self.total_doc_len.saturating_sub(rec.doc_len);
        self.active_slots.remove(slot_u32);
        self.id_to_slot.remove(&rec.span_id);
        self.section_paths.remove(&rec.span_id);
        self.non_finite_dense_ids.remove(&rec.span_id);
        if let Some(slots) = self.doc_slots.get_mut(&rec.doc_id) {
            slots.remove(slot_u32);
            if slots.is_empty() {
                self.doc_slots.remove(&rec.doc_id);
            }
        }

        for term in rec.tf.keys() {
            if let Some(p) = self.postings.get_mut(term) {
                p.remove(&slot);
                if p.is_empty() {
                    self.postings.remove(term);
                }
            }
            if let Some(tb) = self.term_bitmaps.get_mut(term) {
                tb.remove(slot_u32);
                if tb.is_empty() {
                    self.term_bitmaps.remove(term);
                }
            }
            if let Some(df) = self.doc_freqs.get_mut(term) {
                *df = df.saturating_sub(1);
                if *df == 0 {
                    self.doc_freqs.remove(term);
                }
            }
        }
        for sym in &rec.sym_keys {
            if let Some(sp) = self.symbol_postings.get_mut(sym) {
                sp.remove(slot_u32);
                if sp.is_empty() {
                    self.symbol_postings.remove(sym);
                }
            }
        }
        self.dense_index.remove(slot_u32);
        rec.span_id.clear();
        rec.span_id.shrink_to_fit();
        rec.doc_id.clear();
        rec.doc_id.shrink_to_fit();
        rec.text_raw.clear();
        rec.text_raw.shrink_to_fit();
        rec.text_lower.clear();
        rec.text_lower.shrink_to_fit();
        rec.symbols_exact.clear();
        rec.symbols_exact.shrink_to_fit();
        rec.symbols_lower.clear();
        rec.symbols_lower.shrink_to_fit();
        rec.tf.clear();
        rec.tf.shrink_to_fit();
        rec.sym_keys.clear();
        rec.sym_keys.shrink_to_fit();
        rec.doc_len = 0;
        self.free_slots.push(slot);
    }

    fn maybe_compact(&mut self) {
        if self.spans.len() <= 1024 || self.active_count.saturating_mul(4) >= self.spans.len() {
            return;
        }
        let old_spans = std::mem::take(&mut self.spans);
        self.id_to_slot.clear();
        self.active_slots.clear();
        self.doc_slots.clear();
        self.postings.clear();
        self.term_bitmaps.clear();
        self.symbol_postings.clear();
        self.free_slots.clear();
        self.spans = Vec::with_capacity(self.active_count);
        let mut dense_remap: Vec<(u32, u32, String)> = Vec::new();

        for (old_slot, rec) in old_spans.into_iter().enumerate() {
            if !rec.active {
                continue;
            }
            let new_slot = self.spans.len();
            let new_slot_u32 = new_slot as u32;
            dense_remap.push((old_slot as u32, new_slot_u32, rec.span_id.clone()));
            self.active_slots.insert(new_slot_u32);
            self.id_to_slot.insert(rec.span_id.clone(), new_slot);
            self.doc_slots
                .entry(rec.doc_id.clone())
                .or_default()
                .insert(new_slot_u32);
            for (term, &count) in &rec.tf {
                self.postings
                    .entry(term.clone())
                    .or_default()
                    .insert(new_slot, count);
                self.term_bitmaps
                    .entry(term.clone())
                    .or_default()
                    .insert(new_slot_u32);
            }
            for sym in &rec.sym_keys {
                self.symbol_postings
                    .entry(sym.clone())
                    .or_default()
                    .insert(new_slot_u32);
            }
            self.spans.push(rec);
        }
        self.dense_index.compact_remap(&dense_remap);
        self.id_to_slot.shrink_to_fit();
        self.doc_slots.shrink_to_fit();
        self.postings.shrink_to_fit();
        self.term_bitmaps.shrink_to_fit();
        self.symbol_postings.shrink_to_fit();
        self.doc_freqs.shrink_to_fit();
        self.section_paths.shrink_to_fit();
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert(
        &mut self,
        span_id: String,
        doc_id: String,
        ordinal: usize,
        text: String,
        symbols: Vec<String>,
        dense_vec: Vec<f64>,
        section_path: Option<Vec<String>>,
    ) {
        if let Some(&old_slot) = self.id_to_slot.get(&span_id) {
            self.remove_slot(old_slot);
        }

        if let Some(sec) = section_path {
            if !sec.is_empty() {
                self.section_paths.insert(span_id.clone(), sec);
            }
        }

        let tokens = tokenize_lower(&text);
        let doc_len = tokens.len();
        let mut tf: HashMap<String, usize> = HashMap::new();
        for t in tokens {
            *tf.entry(t).or_insert(0) += 1;
        }
        let sym_keys = extract_symbol_keys(&symbols, &text);
        let symbols_exact: HashSet<String> = symbols.iter().cloned().collect();
        let symbols_lower: HashSet<String> = symbols.iter().map(|s| s.to_lowercase()).collect();
        let text_lower = text.to_lowercase();

        let record = SpanRecord {
            span_id: span_id.clone(),
            doc_id: doc_id.clone(),
            ordinal,
            text_raw: text,
            text_lower,
            symbols_exact,
            symbols_lower,
            tf: tf.clone(),
            doc_len,
            sym_keys: sym_keys.clone(),
            active: true,
        };

        let slot = if let Some(reused) = self.free_slots.pop() {
            self.spans[reused] = record;
            reused
        } else {
            let s = self.spans.len();
            self.spans.push(record);
            s
        };
        let slot_u32 = slot as u32;

        self.active_slots.insert(slot_u32);
        self.id_to_slot.insert(span_id.clone(), slot);
        self.doc_slots.entry(doc_id).or_default().insert(slot_u32);
        self.active_count += 1;
        self.total_doc_len += doc_len;

        if dense_vec.iter().any(|x| !x.is_finite()) {
            self.non_finite_dense_ids.insert(span_id.clone());
        } else {
            self.non_finite_dense_ids.remove(&span_id);
            if !dense_vec.is_empty() {
                self.dense_index.upsert(slot_u32, &span_id, &dense_vec);
            }
        }

        for (term, count) in tf {
            *self.doc_freqs.entry(term.clone()).or_insert(0) += 1;
            self.postings
                .entry(term.clone())
                .or_default()
                .insert(slot, count);
            self.term_bitmaps.entry(term).or_default().insert(slot_u32);
        }
        for sym in sym_keys {
            self.symbol_postings
                .entry(sym)
                .or_default()
                .insert(slot_u32);
        }
        self.maybe_compact();
    }

    fn remove_document(&mut self, doc_id: &str) -> usize {
        let Some(slots) = self.doc_slots.remove(doc_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for slot_u32 in slots.iter() {
            let slot = slot_u32 as usize;
            if slot < self.spans.len() && self.spans[slot].active {
                self.remove_slot(slot);
                removed += 1;
            }
        }
        self.maybe_compact();
        removed
    }

    fn query(
        &self,
        query_text: &str,
        top_k: usize,
        query_vec: Option<&[f64]>,
        doc_filter: Option<&str>,
        doc_ids: Option<&HashSet<&str>>,
    ) -> Vec<HitTuple> {
        if self.active_count == 0 || top_k == 0 {
            return Vec::new();
        }
        if let Some(allowed) = doc_ids {
            if allowed.is_empty() {
                return Vec::new();
            }
        }
        let q_trim = query_text.trim();
        let q_tokens = tokenize_lower(q_trim);
        let q_lower = q_trim.to_lowercase();
        let n_docs = self.active_count as f64;
        let avgdl = (self.total_doc_len as f64 / n_docs).max(1.0);

        // Build Roaring filter bitmap upfront for O(bitmap) pushdown.
        let allowed_bitmap: Option<RoaringBitmap> = match (doc_filter, doc_ids) {
            (Some(df), Some(allowed)) => {
                if !allowed.contains(df) {
                    return Vec::new();
                }
                let Some(bm) = self.doc_slots.get(df) else {
                    return Vec::new();
                };
                Some(bm.clone())
            }
            (Some(df), None) => {
                let Some(bm) = self.doc_slots.get(df) else {
                    return Vec::new();
                };
                Some(bm.clone())
            }
            (None, Some(allowed)) => {
                let mut combined = RoaringBitmap::new();
                for &did in allowed {
                    if let Some(bm) = self.doc_slots.get(did) {
                        combined |= bm;
                    }
                }
                if combined.is_empty() {
                    return Vec::new();
                }
                Some(combined)
            }
            (None, None) => None,
        };

        // 1. Candidate slots from Roaring inverted token + symbol bitmaps
        let mut candidates = RoaringBitmap::new();
        let mut q_tf: HashMap<String, usize> = HashMap::new();
        for tok in &q_tokens {
            *q_tf.entry(tok.clone()).or_insert(0) += 1;
            if let Some(tb) = self.term_bitmaps.get(tok) {
                candidates |= tb;
            }
            if let Some(sb) = self.symbol_postings.get(tok) {
                candidates |= sb;
            }
        }

        let mut sym_query_parts: Vec<String> = Vec::new();
        for m in TOKEN_RE.find_iter(q_trim) {
            for p in split_identifier_parts(m.as_str()) {
                if !sym_query_parts.contains(&p) {
                    sym_query_parts.push(p.clone());
                    if let Some(sb) = self.symbol_postings.get(&p) {
                        candidates |= sb;
                    }
                }
            }
        }

        let scan_all_for_exact = !q_trim.is_empty() && q_tokens.is_empty();
        if scan_all_for_exact {
            candidates |= &self.active_slots;
        }

        // Push down doc_filter / doc_ids before scoring.
        if let Some(ref allowed) = allowed_bitmap {
            candidates &= allowed;
        }

        // Dense channel via exact scan (<= threshold) or quantized HNSW ANN (> threshold).
        let allow_dense = query_vec.is_some_and(|v| !v.is_empty() && l2_norm(v) > 0.0);
        let mut dense_scores: HashMap<u32, f64> = HashMap::new();
        let q_f32_pair: Option<(Vec<f32>, f32)> = if allow_dense {
            let qv = query_vec.unwrap();
            for (slot_u32, score) in
                self.dense_index
                    .search_candidates(qv, top_k, allowed_bitmap.as_ref())
            {
                candidates.insert(slot_u32);
                dense_scores.insert(slot_u32, score);
            }
            Some(to_f32_query(qv))
        } else {
            None
        };

        if candidates.is_empty() {
            return Vec::new();
        }

        // Precompute query IDF weights for BM25 & sparse TF-IDF cosine
        let mut bm25_idfs: HashMap<&str, f64> = HashMap::new();
        let mut sparse_q_weights: HashMap<&str, f64> = HashMap::new();
        let q_total = (q_tokens.len().max(1)) as f64;
        for (term, &qcnt) in &q_tf {
            let df = self.doc_freqs.get(term).copied().unwrap_or(0) as f64;
            let bm25_idf = (((n_docs - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0);
            bm25_idfs.insert(term.as_str(), bm25_idf);
            let tfidf_idf = ((n_docs + 1.0) / (df + 1.0)).ln() + 1.0;
            sparse_q_weights.insert(term.as_str(), (qcnt as f64 / q_total) * tfidf_idf);
        }
        let sparse_q_norm = sparse_q_weights.values().map(|x| x * x).sum::<f64>().sqrt();

        let mut scored: HashMap<usize, ChannelTuple> =
            HashMap::with_capacity(candidates.len() as usize);
        let k1 = 1.5_f64;
        let b = 0.75_f64;

        for slot_u32 in candidates.iter() {
            let slot = slot_u32 as usize;
            let rec = &self.spans[slot];
            if !rec.active {
                continue;
            }

            // Channel A: Exact substring / case-sensitive identifier bonus
            let mut exact_score = 0.0_f64;
            let mut exact_offset: Option<usize> = None;
            if !q_trim.is_empty() {
                if let Some(pos) = rec.text_raw.find(q_trim) {
                    exact_score = 2.0 + 0.1 * (rec.text_raw.matches(q_trim).count().min(5) as f64);
                    exact_offset = Some(byte_to_char_offset(&rec.text_raw, pos));
                } else if let Some(pos) = rec.text_lower.find(&q_lower) {
                    exact_score =
                        1.0 + 0.1 * (rec.text_lower.matches(&q_lower).count().min(5) as f64);
                    exact_offset = Some(byte_to_char_offset(&rec.text_lower, pos));
                }
            }

            // Channel B: Symbol / identifier postings
            let mut sym_score = 0.0_f64;
            if !sym_query_parts.is_empty() {
                let mut hits = 0usize;
                for sq in &sym_query_parts {
                    if rec.symbols_lower.contains(sq) || rec.sym_keys.iter().any(|k| k == sq) {
                        hits += 1;
                    }
                }
                if hits > 0 {
                    sym_score = (hits as f64) / (sym_query_parts.len() as f64);
                    if rec.symbols_exact.contains(q_trim) {
                        sym_score += 1.0;
                    } else if rec.symbols_lower.contains(&q_lower) {
                        sym_score += 0.5;
                    }
                }
            }

            // Channel C: Okapi BM25
            let mut bm25_score = 0.0_f64;
            let dl_norm = 1.0 - b + b * ((rec.doc_len as f64) / avgdl);
            for (term, &idf) in &bm25_idfs {
                if let Some(&tf_raw) = rec.tf.get(*term) {
                    let tf_f = tf_raw as f64;
                    bm25_score += idf * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * dl_norm));
                }
            }

            // Channel D: Statistical Sparse TF-IDF Cosine
            let mut sparse_score = 0.0_f64;
            if sparse_q_norm > 0.0 && rec.doc_len > 0 {
                let dl_f = rec.doc_len as f64;
                let mut dot = 0.0_f64;
                let mut d_norm_sq = 0.0_f64;
                for (term, &tf_raw) in &rec.tf {
                    let df = self.doc_freqs.get(term).copied().unwrap_or(1) as f64;
                    let idf = ((n_docs + 1.0) / (df + 1.0)).ln() + 1.0;
                    let w = (tf_raw as f64 / dl_f) * idf;
                    d_norm_sq += w * w;
                    if let Some(&qw) = sparse_q_weights.get(term.as_str()) {
                        dot += w * qw;
                    }
                }
                let d_norm = d_norm_sq.sqrt();
                if d_norm > 0.0 {
                    sparse_score = dot / (sparse_q_norm * d_norm + 1e-9);
                }
            }

            // Channel E: Optional Dense Cosine (cached HNSW/exact score or exact fallback for lexical hits)
            let dense_score = if let Some(&cached) = dense_scores.get(&slot_u32) {
                cached
            } else if let Some((ref qf, qn)) = q_f32_pair {
                self.dense_index.exact_cosine(slot_u32, qf, qn)
            } else {
                0.0
            };

            if exact_score > 0.0
                || sym_score > 0.0
                || bm25_score > 0.0
                || sparse_score > 0.0
                || dense_score > 0.0
            {
                scored.insert(
                    slot,
                    (
                        exact_score,
                        sym_score,
                        bm25_score,
                        sparse_score,
                        dense_score,
                        exact_offset,
                    ),
                );
            }
        }

        if scored.is_empty() {
            return Vec::new();
        }

        // Reciprocal Rank Fusion (RRF, k = 60.0) across non-zero channels
        let mut rrf_totals: HashMap<usize, f64> = scored.keys().map(|&s| (s, 0.0)).collect();
        let channel_weights: [(usize, f64); 5] = [
            (0, 1.5),  // exact
            (1, 1.25), // symbol
            (2, 1.0),  // bm25
            (3, 0.75), // sparse
            (4, 1.0),  // dense
        ];

        for (ch_idx, weight) in channel_weights {
            let mut ranked: Vec<(usize, f64)> = scored
                .iter()
                .filter_map(|(&slot, tup)| {
                    let v = match ch_idx {
                        0 => tup.0,
                        1 => tup.1,
                        2 => tup.2,
                        3 => tup.3,
                        _ => tup.4,
                    };
                    if v > 0.0 {
                        Some((slot, v))
                    } else {
                        None
                    }
                })
                .collect();
            ranked.sort_by(|&(sa, va), &(sb, vb)| {
                vb.total_cmp(&va)
                    .then_with(|| self.spans[sa].ordinal.cmp(&self.spans[sb].ordinal))
                    .then_with(|| self.spans[sa].span_id.cmp(&self.spans[sb].span_id))
            });
            for (rank0, (slot, _)) in ranked.into_iter().enumerate() {
                if let Some(acc) = rrf_totals.get_mut(&slot) {
                    *acc += weight / (60.0 + (rank0 as f64) + 1.0);
                }
            }
        }

        let mut results: Vec<HitTuple> = rrf_totals
            .into_iter()
            .map(|(slot, total)| {
                let rec = &self.spans[slot];
                let (ex, sy, bm, sp, dn, off) = scored[&slot];
                (
                    rec.span_id.clone(),
                    rec.doc_id.clone(),
                    rec.ordinal,
                    total,
                    ex,
                    sy,
                    bm,
                    sp,
                    dn,
                    off,
                )
            })
            .collect();

        results.sort_by(|a, b| {
            b.3.total_cmp(&a.3)
                .then_with(|| b.4.total_cmp(&a.4))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        results.truncate(top_k);
        results
    }
}

/// Incremental multi-tenant hybrid span search index (exact + symbol + BM25 + sparse + optional dense).
pub struct NativeHybridSpanIndex {
    tenants: HashMap<String, TenantIndex>,
    redb_store: Option<RedbSpanIndexStore>,
}

impl Default for NativeHybridSpanIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeHybridSpanIndex {
    pub fn new() -> Self {
        Self {
            tenants: HashMap::new(),
            redb_store: None,
        }
    }

    /// Open (or create) a durable `redb`-backed hybrid span index and hydrate all spans.
    pub fn open_redb(path: &str) -> std::io::Result<Self> {
        let store = RedbSpanIndexStore::open(std::path::Path::new(path))?;
        let mut tenants: HashMap<String, TenantIndex> = HashMap::new();
        store.load_all_spans(|tenant_id, payload| {
            let dense_f64: Vec<f64> = payload.dense_vec.into_iter().map(|x| x as f64).collect();
            let sec = if payload.section_path.is_empty() {
                None
            } else {
                Some(payload.section_path)
            };
            tenants.entry(tenant_id).or_default().upsert(
                payload.span_id,
                payload.doc_id,
                payload.ordinal,
                payload.text,
                payload.symbols,
                dense_f64,
                sec,
            );
        })?;
        Ok(Self {
            tenants,
            redb_store: Some(store),
        })
    }

    pub fn is_redb_backed(&self) -> bool {
        self.redb_store.is_some()
    }

    /// Dense vector index telemetry: `(dense_count, hnsw_layers, uses_ann)`.
    pub fn dense_stats(&self, tenant_id: &str) -> (usize, usize, bool) {
        self.tenants
            .get(tenant_id)
            .map_or((0, 0, false), |t| t.dense_index.stats())
    }

    /// Persist all active tenant spans into a new `redb` database file.
    pub fn save_redb(&self, path: &str) -> std::io::Result<usize> {
        let store = RedbSpanIndexStore::open(std::path::Path::new(path))?;
        let mut sorted_tenants: Vec<(&str, &TenantIndex)> = self
            .tenants
            .iter()
            .filter(|(_, t)| t.active_count > 0)
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        sorted_tenants.sort_by_key(|(k, _)| *k);

        let mut batch: Vec<(&str, RedbSpanPayload)> = Vec::new();
        for (tenant_id, t) in sorted_tenants {
            for (slot, s) in t.spans.iter().enumerate() {
                if !s.active {
                    continue;
                }
                let mut symbols: Vec<String> = s.symbols_exact.iter().cloned().collect();
                symbols.sort_unstable();
                let section_path = t.section_paths.get(&s.span_id).cloned().unwrap_or_default();
                let dense_vec = t
                    .dense_index
                    .get_f32_slice(slot as u32)
                    .map(|sl| sl.to_vec())
                    .unwrap_or_default();
                batch.push((
                    tenant_id,
                    RedbSpanPayload {
                        span_id: s.span_id.clone(),
                        doc_id: s.doc_id.clone(),
                        ordinal: s.ordinal,
                        text: s.text_raw.clone(),
                        symbols,
                        section_path,
                        dense_vec,
                    },
                ));
            }
        }
        store.upsert_spans_batch(&batch)
    }

    /// Replace in-memory index state from an existing `redb` database file.
    pub fn load_redb(&mut self, path: &str) -> std::io::Result<usize> {
        let store = RedbSpanIndexStore::open(std::path::Path::new(path))?;
        let mut next_tenants: HashMap<String, TenantIndex> = HashMap::new();
        let total = store.load_all_spans(|tenant_id, payload| {
            let dense_f64: Vec<f64> = payload.dense_vec.into_iter().map(|x| x as f64).collect();
            let sec = if payload.section_path.is_empty() {
                None
            } else {
                Some(payload.section_path)
            };
            next_tenants.entry(tenant_id).or_default().upsert(
                payload.span_id,
                payload.doc_id,
                payload.ordinal,
                payload.text,
                payload.symbols,
                dense_f64,
                sec,
            );
        })?;
        self.tenants = next_tenants;
        self.redb_store = Some(store);
        Ok(total)
    }

    /// Compact the backing `redb` file if attached.
    pub fn compact_redb(&mut self) -> std::io::Result<bool> {
        match self.redb_store.as_mut() {
            Some(store) => store.compact(),
            None => Ok(false),
        }
    }

    /// Durable fallible upsert (writes to `redb` before mutating memory when backed).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_span_durable(
        &mut self,
        tenant_id: String,
        span_id: String,
        doc_id: String,
        ordinal: usize,
        text: String,
        symbols: Vec<String>,
        dense_vec: Vec<f64>,
        section_path: Option<Vec<String>>,
    ) -> std::io::Result<()> {
        if let Some(ref store) = self.redb_store {
            let payload = RedbSpanPayload {
                span_id: span_id.clone(),
                doc_id: doc_id.clone(),
                ordinal,
                text: text.clone(),
                symbols: symbols.clone(),
                section_path: section_path.clone().unwrap_or_default(),
                dense_vec: to_finite_f32_vec(&dense_vec),
            };
            store.upsert_span(&tenant_id, &payload)?;
        }
        let idx = self.tenants.entry(tenant_id).or_default();
        idx.upsert(
            span_id,
            doc_id,
            ordinal,
            text,
            symbols,
            dense_vec,
            section_path,
        );
        Ok(())
    }

    /// Durable fallible batch upsert (single `redb` ACID transaction when backed).
    pub fn upsert_spans_batch_durable(
        &mut self,
        items: Vec<BatchSpanItem>,
    ) -> std::io::Result<usize> {
        if let Some(ref store) = self.redb_store {
            let batch_owned: Vec<(String, RedbSpanPayload)> = items
                .iter()
                .map(
                    |(tenant_id, span_id, doc_id, ordinal, text, symbols, dense_vec, sec)| {
                        (
                            tenant_id.clone(),
                            RedbSpanPayload {
                                span_id: span_id.clone(),
                                doc_id: doc_id.clone(),
                                ordinal: *ordinal,
                                text: text.clone(),
                                symbols: symbols.clone(),
                                section_path: sec.clone().unwrap_or_default(),
                                dense_vec: to_finite_f32_vec(dense_vec),
                            },
                        )
                    },
                )
                .collect();
            let refs: Vec<(&str, RedbSpanPayload)> = batch_owned
                .iter()
                .map(|(t, p)| (t.as_str(), p.clone()))
                .collect();
            store.upsert_spans_batch(&refs)?;
        }
        let count = items.len();
        for (tenant_id, span_id, doc_id, ordinal, text, symbols, dense_vec, section_path) in items {
            let idx = self.tenants.entry(tenant_id).or_default();
            idx.upsert(
                span_id,
                doc_id,
                ordinal,
                text,
                symbols,
                dense_vec,
                section_path,
            );
        }
        Ok(count)
    }

    /// Durable fallible span deletion.
    pub fn remove_span_durable(&mut self, tenant_id: &str, span_id: &str) -> std::io::Result<bool> {
        if let Some(ref store) = self.redb_store {
            store.remove_span(tenant_id, span_id)?;
        }
        let Some(t) = self.tenants.get_mut(tenant_id) else {
            return Ok(false);
        };
        if let Some(&slot) = t.id_to_slot.get(span_id) {
            t.remove_slot(slot);
            t.maybe_compact();
            return Ok(true);
        }
        Ok(false)
    }

    /// Durable fallible document deletion.
    pub fn remove_document_durable(
        &mut self,
        tenant_id: &str,
        doc_id: &str,
    ) -> std::io::Result<usize> {
        if let Some(ref store) = self.redb_store {
            store.remove_document(tenant_id, doc_id)?;
        }
        Ok(self
            .tenants
            .get_mut(tenant_id)
            .map_or(0, |t| t.remove_document(doc_id)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_span(
        &mut self,
        tenant_id: String,
        span_id: String,
        doc_id: String,
        ordinal: usize,
        text: String,
        symbols: Vec<String>,
        dense_vec: Vec<f64>,
        section_path: Option<Vec<String>>,
    ) {
        if let Err(e) = self.upsert_span_durable(
            tenant_id,
            span_id,
            doc_id,
            ordinal,
            text,
            symbols,
            dense_vec,
            section_path,
        ) {
            eprintln!("hbllm_semantic_search redb upsert_span error: {e}");
        }
    }

    pub fn upsert_spans_batch(&mut self, items: Vec<BatchSpanItem>) -> usize {
        let count = items.len();
        match self.upsert_spans_batch_durable(items) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("hbllm_semantic_search redb upsert_spans_batch error: {e}");
                let _ = count;
                0
            }
        }
    }

    pub fn get_section_path(&self, tenant_id: &str, span_id: &str) -> Vec<String> {
        self.tenants
            .get(tenant_id)
            .and_then(|t| t.section_paths.get(span_id))
            .cloned()
            .unwrap_or_default()
    }

    pub fn remove_span(&mut self, tenant_id: &str, span_id: &str) -> bool {
        match self.remove_span_durable(tenant_id, span_id) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("hbllm_semantic_search redb remove_span error: {e}");
                false
            }
        }
    }

    pub fn remove_document(&mut self, tenant_id: &str, doc_id: &str) -> usize {
        match self.remove_document_durable(tenant_id, doc_id) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("hbllm_semantic_search redb remove_document error: {e}");
                0
            }
        }
    }

    pub fn span_count(&self, tenant_id: &str) -> usize {
        self.tenants.get(tenant_id).map_or(0, |t| t.active_count)
    }

    /// Read-only exact scoped count of active spans belonging to `(tenant_id, doc_id)`.
    /// Used by independent deletion verifiers (`M1-19-03`) to prove actual absence.
    pub fn doc_span_count(&self, tenant_id: &str, doc_id: &str) -> usize {
        let Some(tenant) = self.tenants.get(tenant_id) else {
            return 0;
        };
        let Some(slots) = tenant.doc_slots.get(doc_id) else {
            return 0;
        };
        slots
            .iter()
            .filter(|&slot_u32| {
                let slot = slot_u32 as usize;
                tenant.spans.get(slot).is_some_and(|r| r.active)
            })
            .count()
    }

    pub fn query(
        &self,
        tenant_id: &str,
        query_text: &str,
        top_k: usize,
        query_vec: Option<Vec<f64>>,
        doc_filter: Option<&str>,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<HitTuple> {
        #[cfg(feature = "test-hooks")]
        fire_query_entry_hook();
        let Some(t) = self.tenants.get(tenant_id) else {
            return Vec::new();
        };
        let allowed_set: Option<HashSet<&str>> = doc_ids
            .as_ref()
            .map(|ids| ids.iter().map(|s| s.as_str()).collect());
        t.query(
            query_text,
            top_k,
            query_vec.as_deref(),
            doc_filter,
            allowed_set.as_ref(),
        )
    }

    /// Persist all active tenant spans into an atomic compressed `.hbhs` snapshot file.
    pub fn save_snapshot(&self, path: &str) -> std::io::Result<usize> {
        let mut sorted_tenants: Vec<(&str, &TenantIndex)> = self
            .tenants
            .iter()
            .filter(|(_, t)| t.active_count > 0)
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        sorted_tenants.sort_by_key(|(k, _)| *k);
        if sorted_tenants
            .iter()
            .any(|(_, t)| !t.non_finite_dense_ids.is_empty())
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "dense_vec contains non-finite float",
            ));
        }

        let empty_sec: Vec<String> = Vec::new();
        let tenant_count = sorted_tenants.len();
        let streamed_tenants = sorted_tenants.into_iter().map(|(tenant_id, t)| {
            let empty_ref = &empty_sec;
            let iter =
                t.spans
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.active)
                    .map(move |(slot, s)| {
                        let mut symbols: Vec<&str> =
                            s.symbols_exact.iter().map(String::as_str).collect();
                        symbols.sort_unstable();
                        let sec: &[String] = t
                            .section_paths
                            .get(&s.span_id)
                            .map_or(empty_ref.as_slice(), Vec::as_slice);
                        let dense_vec = Cow::Owned(t.dense_index.get_f64_vec(slot as u32));
                        crate::snapshot_io::SnapshotSpanRef {
                            span_id: s.span_id.as_str(),
                            doc_id: s.doc_id.as_str(),
                            ordinal: s.ordinal,
                            text: s.text_raw.as_str(),
                            symbols,
                            section_path: sec,
                            dense_vec,
                        }
                    });
            (tenant_id, t.active_count, iter)
        });
        crate::snapshot_io::write_index_snapshot_streaming(
            std::path::Path::new(path),
            tenant_count,
            streamed_tenants,
        )
    }

    /// Replace index state from an existing compressed `.hbhs` snapshot file.
    pub fn load_snapshot(&mut self, path: &str) -> std::io::Result<usize> {
        let mut next_tenants: HashMap<String, TenantIndex> = HashMap::new();
        let total = crate::snapshot_io::read_index_snapshot_streaming(
            std::path::Path::new(path),
            |tid, s| {
                let idx = next_tenants.entry(tid.to_string()).or_default();
                let sec = if s.section_path.is_empty() {
                    None
                } else {
                    Some(s.section_path)
                };
                idx.upsert(
                    s.span_id,
                    s.doc_id,
                    s.ordinal,
                    s.text,
                    s.symbols,
                    s.dense_vec,
                    sec,
                );
            },
        )?;
        self.tenants = next_tenants;
        Ok(total)
    }

    /// Construct a new `NativeHybridSpanIndex` directly from a `.hbhs` snapshot file.
    pub fn load_from_snapshot(path: &str) -> std::io::Result<Self> {
        let mut idx = Self::new();
        idx.load_snapshot(path)?;
        Ok(idx)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "NativeHybridSpanIndex")]
pub struct PyNativeHybridSpanIndex(pub NativeHybridSpanIndex);

#[cfg(feature = "python")]
#[pymethods]
impl PyNativeHybridSpanIndex {
    #[new]
    fn new() -> Self {
        Self(NativeHybridSpanIndex::new())
    }

    #[staticmethod]
    fn open_redb(path: &str) -> PyResult<Self> {
        NativeHybridSpanIndex::open_redb(path)
            .map(Self)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn save_redb(&self, path: &str) -> PyResult<usize> {
        self.0
            .save_redb(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn load_redb(&mut self, path: &str) -> PyResult<usize> {
        self.0
            .load_redb(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn compact_redb(&mut self) -> PyResult<bool> {
        self.0
            .compact_redb()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn is_redb_backed(&self) -> bool {
        self.0.is_redb_backed()
    }

    fn dense_stats(&self, tenant_id: &str) -> (usize, usize, bool) {
        self.0.dense_stats(tenant_id)
    }

    #[pyo3(signature = (tenant_id, span_id, doc_id, ordinal, text, symbols=vec![], dense_vec=vec![], section_path=None))]
    #[allow(clippy::too_many_arguments)]
    fn upsert_span(
        &mut self,
        tenant_id: String,
        span_id: String,
        doc_id: String,
        ordinal: usize,
        text: String,
        symbols: Vec<String>,
        dense_vec: Vec<f64>,
        section_path: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.0
            .upsert_span_durable(
                tenant_id,
                span_id,
                doc_id,
                ordinal,
                text,
                symbols,
                dense_vec,
                section_path,
            )
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn upsert_spans_batch(&mut self, items: Vec<BatchSpanItem>) -> PyResult<usize> {
        self.0
            .upsert_spans_batch_durable(items)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn get_section_path(&self, tenant_id: &str, span_id: &str) -> Vec<String> {
        self.0.get_section_path(tenant_id, span_id)
    }

    fn remove_span(&mut self, tenant_id: &str, span_id: &str) -> PyResult<bool> {
        self.0
            .remove_span_durable(tenant_id, span_id)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn remove_document(&mut self, tenant_id: &str, doc_id: &str) -> PyResult<usize> {
        self.0
            .remove_document_durable(tenant_id, doc_id)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn span_count(&self, tenant_id: &str) -> usize {
        self.0.span_count(tenant_id)
    }

    #[pyo3(signature = (tenant_id, query_text, top_k=10, query_vec=None, doc_filter=None, doc_ids=None))]
    #[allow(clippy::too_many_arguments)]
    fn query(
        &self,
        py: Python<'_>,
        tenant_id: &str,
        query_text: &str,
        top_k: usize,
        query_vec: Option<Vec<f64>>,
        doc_filter: Option<&str>,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<HitTuple> {
        py.allow_threads(|| {
            self.0
                .query(tenant_id, query_text, top_k, query_vec, doc_filter, doc_ids)
        })
    }

    fn save_snapshot(&self, path: &str) -> PyResult<usize> {
        self.0
            .save_snapshot(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn load_snapshot(&mut self, path: &str) -> PyResult<usize> {
        self.0
            .load_snapshot(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    #[staticmethod]
    fn load_from_snapshot(path: &str) -> PyResult<Self> {
        NativeHybridSpanIndex::load_from_snapshot(path)
            .map(Self)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }
}

#[cfg(feature = "test-hooks")]
static QUERY_ENTRY_HOOK: std::sync::Mutex<Option<std::sync::Arc<dyn Fn() + Send + Sync>>> =
    std::sync::Mutex::new(None);

#[cfg(all(test, feature = "test-hooks"))]
pub(crate) fn set_query_entry_hook(hook: Option<std::sync::Arc<dyn Fn() + Send + Sync>>) {
    *QUERY_ENTRY_HOOK.lock().unwrap() = hook;
}

#[cfg(feature = "test-hooks")]
fn fire_query_entry_hook() {
    let hook = QUERY_ENTRY_HOOK.lock().unwrap().clone();
    if let Some(cb) = hook {
        cb();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_incremental_bm25_exact_and_tenancy() {
        let mut idx = NativeHybridSpanIndex::new();
        idx.upsert_span(
            "t1".into(),
            "s0".into(),
            "d1".into(),
            0,
            "fn calculate_tax_rate(amount: f64) -> f64 { amount * 0.15 }".into(),
            vec!["calculate_tax_rate".into()],
            vec![],
            Some(vec!["tax".into()]),
        );
        idx.upsert_span(
            "t2".into(),
            "s1".into(),
            "d2".into(),
            0,
            "fn calculate_tax_rate(amount: f64) -> f64 { amount * 0.99 }".into(),
            vec!["calculate_tax_rate".into()],
            vec![],
            None,
        );

        let hits_t1 = idx.query("t1", "calculate_tax_rate", 5, None, None, None);
        assert_eq!(hits_t1.len(), 1);
        assert_eq!(hits_t1[0].0, "s0");
        assert!(hits_t1[0].4 >= 2.0);
        assert!(hits_t1[0].9 == Some(3));
        assert_eq!(idx.get_section_path("t1", "s0"), vec!["tax".to_string()]);

        // Multi-doc filter & fail-closed empty filter
        assert_eq!(
            idx.query(
                "t1",
                "calculate_tax_rate",
                5,
                None,
                None,
                Some(vec!["d1".into()])
            )
            .len(),
            1
        );
        assert!(idx
            .query("t1", "calculate_tax_rate", 5, None, None, Some(vec![]))
            .is_empty());
        assert!(idx
            .query(
                "t1",
                "calculate_tax_rate",
                5,
                None,
                None,
                Some(vec!["d99".into()])
            )
            .is_empty());

        // Snapshot binary roundtrip via R0 pure-Rust persistence
        let snap_path =
            std::env::temp_dir().join(format!("native_idx_{}.hbhs", std::process::id()));
        let saved = idx.save_snapshot(snap_path.to_str().unwrap()).unwrap();
        assert_eq!(saved, 2);
        let reloaded =
            NativeHybridSpanIndex::load_from_snapshot(snap_path.to_str().unwrap()).unwrap();
        assert_eq!(reloaded.span_count("t1"), 1);
        assert_eq!(reloaded.span_count("t2"), 1);
        assert_eq!(
            reloaded.get_section_path("t1", "s0"),
            vec!["tax".to_string()]
        );
        let _ = std::fs::remove_file(&snap_path);

        // Update s0 incrementally and verify removal decrements cleanly
        idx.upsert_span(
            "t1".into(),
            "s0".into(),
            "d1".into(),
            0,
            "def compute_discount(x): return x * 0.1".into(),
            vec!["compute_discount".into()],
            vec![],
            None,
        );
        assert_eq!(idx.span_count("t1"), 1);
        assert!(idx
            .query("t1", "calculate_tax_rate", 5, None, None, None)
            .is_empty());
        assert_eq!(idx.remove_document("t1", "d1"), 1);
        assert_eq!(idx.span_count("t1"), 0);

        // Non-finite dense_vec must fail closed on save_snapshot (HB-095)
        idx.upsert_span(
            "t1".into(),
            "bad_nan".into(),
            "d_bad".into(),
            0,
            "nan vector span".into(),
            vec![],
            vec![f64::NAN],
            None,
        );
        let bad_snap =
            std::env::temp_dir().join(format!("native_idx_bad_{}.hbhs", std::process::id()));
        let err = idx.save_snapshot(bad_snap.to_str().unwrap()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let _ = std::fs::remove_file(&bad_snap);
        // Overwriting or removing the bad span restores snapshotability
        assert_eq!(idx.remove_document("t1", "d_bad"), 1);
        assert_eq!(idx.save_snapshot(snap_path.to_str().unwrap()).unwrap(), 1);
        let _ = std::fs::remove_file(&snap_path);
        // LA-05: document removal must purge section_paths too
        assert!(idx.get_section_path("t1", "s0").is_empty());
    }

    #[test]
    fn test_la05_la12_section_path_cleanup_slot_reuse_and_compaction() {
        let mut idx = NativeHybridSpanIndex::new();
        idx.upsert_span(
            "t1".into(),
            "s1".into(),
            "d1".into(),
            0,
            "alpha".into(),
            vec![],
            vec![],
            Some(vec!["sec_a".into()]),
        );
        assert_eq!(idx.get_section_path("t1", "s1"), vec!["sec_a".to_string()]);

        // Replace with None clears stale section_path
        idx.upsert_span(
            "t1".into(),
            "s1".into(),
            "d1".into(),
            0,
            "beta".into(),
            vec![],
            vec![],
            None,
        );
        assert!(idx.get_section_path("t1", "s1").is_empty());

        // Batch upsert with empty section path clears existing path
        idx.upsert_spans_batch(vec![(
            "t1".into(),
            "s1".into(),
            "d1".into(),
            0,
            "gamma".into(),
            vec![],
            vec![],
            Some(vec!["sec_b".into()]),
        )]);
        assert_eq!(idx.get_section_path("t1", "s1"), vec!["sec_b".to_string()]);
        idx.upsert_spans_batch(vec![(
            "t1".into(),
            "s1".into(),
            "d1".into(),
            0,
            "delta".into(),
            vec![],
            vec![],
            Some(vec![]),
        )]);
        assert!(idx.get_section_path("t1", "s1").is_empty());

        // Remove span cleans section_paths and allows clean ID reuse
        idx.upsert_span(
            "t1".into(),
            "s_rm".into(),
            "d2".into(),
            0,
            "remove me".into(),
            vec![],
            vec![],
            Some(vec!["stale".into()]),
        );
        assert!(idx.remove_span("t1", "s_rm"));
        assert!(idx.get_section_path("t1", "s_rm").is_empty());
        idx.upsert_span(
            "t1".into(),
            "s_rm".into(),
            "d2".into(),
            0,
            "reused without section".into(),
            vec![],
            vec![],
            None,
        );
        assert!(idx.get_section_path("t1", "s_rm").is_empty());

        // LA-12: 500x repeated replacement of the same span_id stays bounded in slot count
        for i in 0..500usize {
            idx.upsert_span(
                "t1".into(),
                "hot_span".into(),
                "d_hot".into(),
                0,
                format!("iteration_{i}"),
                vec![format!("sym_{i}")],
                vec![],
                Some(vec![format!("s_{i}")]),
            );
        }
        let t1 = idx.tenants.get("t1").unwrap();
        assert!(
            t1.spans.len() <= 5,
            "slots grew unboundedly: {}",
            t1.spans.len()
        );
        assert_eq!(t1.doc_slots.get("d_hot").map(RoaringBitmap::len), Some(1));

        // Bulk insert + bulk remove triggers compaction cleanly while preserving live queries
        for i in 0..1200usize {
            idx.upsert_span(
                "t2".into(),
                format!("sp_{i}"),
                format!("doc_{i}"),
                0,
                format!("token_{i} common_term"),
                vec![],
                vec![],
                None,
            );
        }
        for i in 0..1150usize {
            assert!(idx.remove_span("t2", &format!("sp_{i}")));
        }
        let t2 = idx.tenants.get("t2").unwrap();
        assert_eq!(t2.active_count, 50);
        // Compaction fired when active dropped below 1200 / 4 = 300, shrinking 1200 -> 299 slots
        assert!(
            t2.spans.len() <= 300,
            "expected compacted spans <= 300, got {}",
            t2.spans.len()
        );
        let hits = idx.query("t2", "token_1199", 5, None, None, None);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, "sp_1199");
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn native_query_entry_barrier_blocks_cleanly_and_recovers_after_release() {
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        let mut idx = NativeHybridSpanIndex::new();
        idx.upsert_span(
            "t1".into(),
            "s1".into(),
            "d1".into(),
            0,
            "quantum lattice memory".into(),
            vec![],
            vec![],
            None,
        );
        let idx = Arc::new(idx);
        let (tx_entered, rx_entered) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let rx_rel = Arc::new(Mutex::new(rx_release));

        set_query_entry_hook(Some(Arc::new(move || {
            let _ = tx_entered.send(());
            let _ = rx_rel.lock().unwrap().recv_timeout(Duration::from_secs(5));
        })));

        let worker_idx = Arc::clone(&idx);
        let worker =
            std::thread::spawn(move || worker_idx.query("t1", "quantum", 5, None, None, None));

        // Confirm worker genuinely ENTERED native Rust query before releasing.
        rx_entered.recv_timeout(Duration::from_secs(5)).unwrap();

        // Simulate awaiter abandoning/canceling wait while native worker is blocked;
        // release barrier deterministically in cleanup and wait for clean worker exit.
        let _ = tx_release.send(());
        let hits = worker.join().unwrap();
        set_query_entry_hook(None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "s1");

        // Fresh subsequent query works normally with zero stale state.
        let fresh = idx.query("t1", "lattice", 5, None, None, None);
        assert_eq!(fresh.len(), 1);
        assert_eq!(fresh[0].0, "s1");
    }

    #[test]
    fn test_redb_persistence_roaring_pushdown_and_hnsw_ann() {
        let dir = std::env::temp_dir().join(format!("hbllm_hybrid_redb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("hybrid.redb");
        let db_str = db_path.to_str().unwrap();

        {
            let mut idx = NativeHybridSpanIndex::open_redb(db_str).unwrap();
            assert!(idx.is_redb_backed());
            idx.upsert_span_durable(
                "t1".into(),
                "s1".into(),
                "d1".into(),
                0,
                "verify_redb_durability alpha".into(),
                vec!["verify_redb_durability".into()],
                vec![1.0, 0.0, 0.0, 0.0],
                Some(vec!["sec1".into()]),
            )
            .unwrap();
            idx.upsert_span_durable(
                "t2".into(),
                "s1".into(),
                "d1".into(),
                0,
                "tenant two isolated payload".into(),
                vec![],
                vec![0.0, 1.0, 0.0, 0.0],
                None,
            )
            .unwrap();
        }

        // Reopen and verify full hydration & tenant isolation
        let mut reopened = NativeHybridSpanIndex::open_redb(db_str).unwrap();
        assert_eq!(reopened.span_count("t1"), 1);
        assert_eq!(reopened.span_count("t2"), 1);
        let hits = reopened.query("t1", "verify_redb_durability", 5, None, None, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, "s1");
        assert_eq!(
            reopened.get_section_path("t1", "s1"),
            vec!["sec1".to_string()]
        );
        assert!(reopened
            .query("t2", "verify_redb_durability", 5, None, None, None)
            .is_empty());

        // Add > EXACT_DENSE_THRESHOLD vectors to verify HNSW ANN mode + Roaring filter pushdown
        let dim = 24usize;
        let mut batch = Vec::with_capacity(600);
        for i in 0..600usize {
            let mut vec = vec![0.0_f64; dim];
            vec[i % dim] = 1.0;
            vec[(i * 7) % dim] += 0.25;
            batch.push((
                "t_ann".into(),
                format!("sp_{i:04}"),
                format!("doc_{}", i % 6),
                i,
                format!("corpus entry {i}"),
                vec![],
                vec,
                None,
            ));
        }
        assert_eq!(reopened.upsert_spans_batch_durable(batch).unwrap(), 600);
        let (d_cnt, d_layers, uses_ann) = reopened.dense_stats("t_ann");
        assert_eq!(d_cnt, 600);
        assert!(d_layers >= 1);
        assert!(uses_ann);

        let mut qv = vec![0.0_f64; dim];
        qv[3] = 1.0;
        qv[(3 * 7) % dim] += 0.25;
        let filtered = reopened.query(
            "t_ann",
            "",
            5,
            Some(qv),
            Some("doc_3"),
            Some(vec!["doc_1".into(), "doc_3".into()]),
        );
        assert!(!filtered.is_empty());
        assert!(filtered.iter().all(|h| h.1 == "doc_3"));

        // Save snapshot copy to a second redb path & reload
        let copy_path = dir.join("copy.redb");
        let saved = reopened.save_redb(copy_path.to_str().unwrap()).unwrap();
        assert_eq!(saved, 602);
        let mut loaded = NativeHybridSpanIndex::new();
        assert_eq!(loaded.load_redb(copy_path.to_str().unwrap()).unwrap(), 602);
        assert_eq!(loaded.span_count("t_ann"), 600);

        // Compact + delete
        assert_eq!(reopened.remove_document_durable("t1", "d1").unwrap(), 1);
        let _ = reopened.compact_redb().unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
