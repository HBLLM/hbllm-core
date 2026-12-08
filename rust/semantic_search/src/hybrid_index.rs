//! Incremental multi-tenant hybrid span index (exact, symbol, BM25, sparse TF-IDF, optional dense).

use pyo3::prelude::*;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

static TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-Za-z0-9_]+").expect("valid token regex"));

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
    dense_vec: Vec<f64>,
    dense_norm: f64,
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
    doc_slots: HashMap<String, Vec<usize>>,
    postings: HashMap<String, HashMap<usize, usize>>,
    symbol_postings: HashMap<String, HashSet<usize>>,
    doc_freqs: HashMap<String, usize>,
    section_paths: HashMap<String, Vec<String>>,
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

fn byte_to_char_offset(s: &str, byte_idx: usize) -> usize {
    s.get(..byte_idx).map_or(0, |prefix| prefix.chars().count())
}

impl TenantIndex {
    fn remove_slot(&mut self, slot: usize) {
        if slot >= self.spans.len() || !self.spans[slot].active {
            return;
        }
        let rec = &mut self.spans[slot];
        rec.active = false;
        self.active_count = self.active_count.saturating_sub(1);
        self.total_doc_len = self.total_doc_len.saturating_sub(rec.doc_len);
        self.id_to_slot.remove(&rec.span_id);

        for term in rec.tf.keys() {
            if let Some(p) = self.postings.get_mut(term) {
                p.remove(&slot);
                if p.is_empty() {
                    self.postings.remove(term);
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
                sp.remove(&slot);
                if sp.is_empty() {
                    self.symbol_postings.remove(sym);
                }
            }
        }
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
        rec.dense_vec.clear();
        rec.dense_vec.shrink_to_fit();
        rec.dense_norm = 0.0;
        rec.doc_len = 0;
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
    ) {
        if let Some(&old_slot) = self.id_to_slot.get(&span_id) {
            self.remove_slot(old_slot);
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
        let dense_norm = l2_norm(&dense_vec);

        let slot = self.spans.len();
        self.spans.push(SpanRecord {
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
            dense_vec,
            dense_norm,
            active: true,
        });

        self.id_to_slot.insert(span_id, slot);
        self.doc_slots.entry(doc_id).or_default().push(slot);
        self.active_count += 1;
        self.total_doc_len += doc_len;

        for (term, count) in tf {
            *self.doc_freqs.entry(term.clone()).or_insert(0) += 1;
            self.postings.entry(term).or_default().insert(slot, count);
        }
        for sym in sym_keys {
            self.symbol_postings.entry(sym).or_default().insert(slot);
        }
    }

    fn remove_document(&mut self, doc_id: &str) -> usize {
        let Some(slots) = self.doc_slots.remove(doc_id) else {
            return 0;
        };
        let mut removed = 0usize;
        for slot in slots {
            if slot < self.spans.len() && self.spans[slot].active {
                self.remove_slot(slot);
                removed += 1;
            }
        }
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

        // 1. Candidate slots from inverted token + symbol postings (or all active if non-token query)
        let mut candidates: HashSet<usize> = HashSet::new();
        let mut q_tf: HashMap<String, usize> = HashMap::new();
        for tok in &q_tokens {
            *q_tf.entry(tok.clone()).or_insert(0) += 1;
            if let Some(pmap) = self.postings.get(tok) {
                candidates.extend(pmap.keys().copied());
            }
            if let Some(smap) = self.symbol_postings.get(tok) {
                candidates.extend(smap.iter().copied());
            }
        }

        let mut sym_query_parts: Vec<String> = Vec::new();
        for m in TOKEN_RE.find_iter(q_trim) {
            for p in split_identifier_parts(m.as_str()) {
                if !sym_query_parts.contains(&p) {
                    sym_query_parts.push(p.clone());
                    if let Some(smap) = self.symbol_postings.get(&p) {
                        candidates.extend(smap.iter().copied());
                    }
                }
            }
        }

        let scan_all_for_exact = !q_trim.is_empty() && q_tokens.is_empty();
        let allow_dense = query_vec.is_some_and(|v| !v.is_empty() && l2_norm(v) > 0.0);
        if scan_all_for_exact || allow_dense {
            for (slot, rec) in self.spans.iter().enumerate() {
                if rec.active {
                    candidates.insert(slot);
                }
            }
        }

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
        let qv_norm = query_vec.map(l2_norm).unwrap_or(0.0);

        let mut scored: HashMap<usize, ChannelTuple> = HashMap::with_capacity(candidates.len());
        let k1 = 1.5_f64;
        let b = 0.75_f64;

        for &slot in &candidates {
            let rec = &self.spans[slot];
            if !rec.active {
                continue;
            }
            if let Some(df) = doc_filter {
                if rec.doc_id != df {
                    continue;
                }
            }
            if let Some(allowed) = doc_ids {
                if !allowed.contains(rec.doc_id.as_str()) {
                    continue;
                }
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

            // Channel E: Optional Dense Cosine
            let mut dense_score = 0.0_f64;
            if let Some(qv) = query_vec {
                if qv_norm > 0.0 && rec.dense_norm > 0.0 && rec.dense_vec.len() == qv.len() {
                    let dot: f64 = qv
                        .iter()
                        .zip(rec.dense_vec.iter())
                        .map(|(x, y)| x * y)
                        .sum();
                    let cos = dot / (qv_norm * rec.dense_norm + 1e-9);
                    if cos > 0.0 {
                        dense_score = cos;
                    }
                }
            }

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
#[pyclass]
pub struct NativeHybridSpanIndex {
    tenants: HashMap<String, TenantIndex>,
}

#[pymethods]
impl NativeHybridSpanIndex {
    #[new]
    fn new() -> Self {
        Self {
            tenants: HashMap::new(),
        }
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
    ) {
        let idx = self.tenants.entry(tenant_id).or_default();
        if let Some(sec) = section_path {
            if sec.is_empty() {
                idx.section_paths.remove(&span_id);
            } else {
                idx.section_paths.insert(span_id.clone(), sec);
            }
        }
        idx.upsert(span_id, doc_id, ordinal, text, symbols, dense_vec);
    }

    /// Upsert an entire batch of spans across tenants in a single PyO3 call.
    fn upsert_spans_batch(&mut self, items: Vec<BatchSpanItem>) -> usize {
        let count = items.len();
        for (tenant_id, span_id, doc_id, ordinal, text, symbols, dense_vec, section_path) in items {
            let idx = self.tenants.entry(tenant_id).or_default();
            if let Some(sec) = section_path {
                if sec.is_empty() {
                    idx.section_paths.remove(&span_id);
                } else {
                    idx.section_paths.insert(span_id.clone(), sec);
                }
            }
            idx.upsert(span_id, doc_id, ordinal, text, symbols, dense_vec);
        }
        count
    }

    /// Return the stored section_path tuple for an indexed span, if recorded.
    fn get_section_path(&self, tenant_id: &str, span_id: &str) -> Vec<String> {
        self.tenants
            .get(tenant_id)
            .and_then(|t| t.section_paths.get(span_id))
            .cloned()
            .unwrap_or_default()
    }

    fn remove_span(&mut self, tenant_id: &str, span_id: &str) -> bool {
        let Some(t) = self.tenants.get_mut(tenant_id) else {
            return false;
        };
        if let Some(&slot) = t.id_to_slot.get(span_id) {
            t.remove_slot(slot);
            return true;
        }
        false
    }

    fn remove_document(&mut self, tenant_id: &str, doc_id: &str) -> usize {
        self.tenants
            .get_mut(tenant_id)
            .map_or(0, |t| t.remove_document(doc_id))
    }

    fn span_count(&self, tenant_id: &str) -> usize {
        self.tenants.get(tenant_id).map_or(0, |t| t.active_count)
    }

    #[pyo3(signature = (tenant_id, query_text, top_k=10, query_vec=None, doc_filter=None, doc_ids=None))]
    fn query(
        &self,
        tenant_id: &str,
        query_text: &str,
        top_k: usize,
        query_vec: Option<Vec<f64>>,
        doc_filter: Option<&str>,
        doc_ids: Option<Vec<String>>,
    ) -> Vec<HitTuple> {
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
    fn save_snapshot(&self, path: &str) -> PyResult<usize> {
        let mut sorted_tenants: Vec<(&str, &TenantIndex)> =
            self.tenants.iter().map(|(k, v)| (k.as_str(), v)).collect();
        sorted_tenants.sort_by_key(|(k, _)| *k);

        let payload: Vec<(&str, Vec<crate::snapshot_io::SnapshotSpan>)> = sorted_tenants
            .into_iter()
            .filter(|(_, t)| t.active_count > 0)
            .map(|(tenant_id, t)| {
                let spans = t
                    .spans
                    .iter()
                    .filter(|s| s.active)
                    .map(|s| {
                        let mut symbols: Vec<String> = s.symbols_exact.iter().cloned().collect();
                        symbols.sort();
                        let section_path =
                            t.section_paths.get(&s.span_id).cloned().unwrap_or_default();
                        crate::snapshot_io::SnapshotSpan {
                            span_id: s.span_id.clone(),
                            doc_id: s.doc_id.clone(),
                            ordinal: s.ordinal,
                            text: s.text_raw.clone(),
                            symbols,
                            section_path,
                            dense_vec: s.dense_vec.clone(),
                        }
                    })
                    .collect();
                (tenant_id, spans)
            })
            .collect();

        crate::snapshot_io::write_index_snapshot(std::path::Path::new(path), &payload)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    /// Replace index state from an existing compressed `.hbhs` snapshot file.
    fn load_snapshot(&mut self, path: &str) -> PyResult<usize> {
        let loaded = crate::snapshot_io::read_index_snapshot(std::path::Path::new(path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        self.tenants.clear();
        let mut total: usize = 0;
        for (tenant_id, spans) in loaded {
            let idx = self.tenants.entry(tenant_id).or_default();
            for s in spans {
                total += 1;
                if !s.section_path.is_empty() {
                    idx.section_paths.insert(s.span_id.clone(), s.section_path);
                }
                idx.upsert(
                    s.span_id,
                    s.doc_id,
                    s.ordinal,
                    s.text,
                    s.symbols,
                    s.dense_vec,
                );
            }
        }
        Ok(total)
    }

    /// Construct a new `NativeHybridSpanIndex` directly from a `.hbhs` snapshot file.
    #[staticmethod]
    fn load_from_snapshot(path: &str) -> PyResult<Self> {
        let mut idx = Self::new();
        idx.load_snapshot(path)?;
        Ok(idx)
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
    }
}
