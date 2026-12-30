//! HBLLM Semantic Search — fast cosine similarity and TF-IDF encoding.
//!
//! Provides:
//! - Batch cosine similarity scoring with optional SIMD
//! - TF-IDF vocabulary building and encoding
//! - Content hashing (MD5) for deduplication

use md5::{Digest, Md5};
#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;
use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

mod hybrid_index;
pub use hybrid_index::NativeHybridSpanIndex;
#[cfg(feature = "python")]
pub use hybrid_index::PyNativeHybridSpanIndex;
mod redb_store;
pub use redb_store::{RedbSpanIndexStore, RedbSpanPayload};
mod snapshot_io;
mod span_ops;
mod vector_index;
pub use span_ops::{
    chunk_bytes_core, compress_blob_raw, decompress_blob_raw, filter_matching_indices_core,
    scan_terms_lines_core,
};
#[cfg(feature = "python")]
pub use span_ops::{
    compress_span_blob, decompress_span_blob, native_chunk_and_extract,
    native_filter_matching_indices, native_scan_terms_lines,
};
pub use vector_index::EXACT_DENSE_THRESHOLD;

static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b\w+\b").unwrap());

// ── Cosine Similarity ───────────────────────────────────────────────────────

fn cosine_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Compute cosine similarity between a query vector and a matrix of document vectors.
/// Returns a Vec of similarity scores.
pub fn cosine_similarity_batch(
    query: &[f64],
    matrix: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> Vec<f64> {
    let query_norm = norm(query);
    if query_norm == 0.0 {
        return vec![0.0; n_rows];
    }

    (0..n_rows)
        .into_par_iter()
        .map(|i| {
            let row = &matrix[i * n_cols..(i + 1) * n_cols];
            let row_norm = norm(row);
            if row_norm == 0.0 {
                0.0
            } else {
                cosine_dot(query, row) / (query_norm * row_norm + 1e-9)
            }
        })
        .collect()
}

// ── TF-IDF ──────────────────────────────────────────────────────────────────

/// Pure-Rust TF-IDF encoder (vocabulary, IDF, and L2-normalized dense vector encoding).
#[derive(Clone, Debug, Default)]
pub struct TfIdfEncoderCore {
    vocab: HashMap<String, usize>,
    idf: HashMap<String, f64>,
    doc_freqs: HashMap<String, usize>,
    doc_count: usize,
}

impl TfIdfEncoderCore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a document to the vocabulary and update IDF.
    pub fn fit_token(&mut self, text: &str) {
        let tokens: Vec<String> = WORD_RE
            .find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .collect();

        for token in &tokens {
            let next_idx = self.vocab.len();
            self.vocab.entry(token.clone()).or_insert(next_idx);
        }

        let unique: std::collections::HashSet<&String> = tokens.iter().collect();
        for token in &unique {
            *self.doc_freqs.entry((*token).clone()).or_insert(0) += 1;
        }
        self.doc_count += 1;

        for (term, df) in &self.doc_freqs {
            self.idf.insert(
                term.clone(),
                ((self.doc_count as f64 + 1.0) / (*df as f64 + 1.0)).ln() + 1.0,
            );
        }
    }

    /// Encode a single text into an L2-normalized TF-IDF vector.
    pub fn encode_one(&self, text: &str) -> Vec<f64> {
        let dim = self.vocab.len().max(1);
        let mut vec = vec![0.0f64; dim];

        let tokens: Vec<String> = WORD_RE
            .find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .collect();

        let total = tokens.len().max(1) as f64;
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in &tokens {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }

        for (term, count) in &tf {
            if let Some(&idx) = self.vocab.get(*term) {
                let idf = self.idf.get(*term).copied().unwrap_or(1.0);
                vec[idx] = (*count as f64 / total) * idf;
            }
        }

        let n: f64 = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 0.0 {
            for v in &mut vec {
                *v /= n;
            }
        }
        vec
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }
}

#[cfg(feature = "python")]
#[pyclass]
struct TfIdfEncoder {
    inner: TfIdfEncoderCore,
}

#[cfg(feature = "python")]
#[pymethods]
impl TfIdfEncoder {
    #[new]
    fn new() -> Self {
        Self {
            inner: TfIdfEncoderCore::new(),
        }
    }

    fn fit_token(&mut self, text: &str) {
        self.inner.fit_token(text);
    }

    fn encode_one<'py>(&self, py: Python<'py>, text: &str) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.encode_one(text))
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
}

// ── Python-Facing Functions ─────────────────────────────────────────────────

/// Batch cosine similarity: query (1D) × matrix (2D) → scores (1D).
#[cfg(feature = "python")]
#[pyfunction]
fn batch_cosine_similarity<'py>(
    py: Python<'py>,
    query: PyReadonlyArray1<'py, f64>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = matrix.shape();
    let (n_rows, n_cols) = (shape[0], shape[1]);
    let q_owned = query.as_array().as_standard_layout().to_owned();
    if q_owned.len() != n_cols {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "query length ({}) must equal matrix column count ({})",
            q_owned.len(),
            n_cols
        )));
    }
    let mat_owned = matrix.as_array().as_standard_layout().to_owned();
    let scores = py.allow_threads(|| {
        let q = q_owned.as_slice().unwrap_or(&[]);
        let mat = mat_owned.as_slice().unwrap_or(&[]);
        cosine_similarity_batch(q, mat, n_rows, n_cols)
    });
    Ok(PyArray1::from_vec(py, scores))
}

/// MD5 content hash for deduplication.
#[cfg_attr(feature = "python", pyfunction)]
pub fn content_hash(text: &str) -> String {
    let mut hasher = Md5::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

#[cfg(feature = "python")]
#[pymodule]
fn hbllm_semantic_search(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TfIdfEncoder>()?;
    m.add_class::<PyNativeHybridSpanIndex>()?;
    m.add_function(wrap_pyfunction!(batch_cosine_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(content_hash, m)?)?;
    m.add_function(wrap_pyfunction!(compress_span_blob, m)?)?;
    m.add_function(wrap_pyfunction!(decompress_span_blob, m)?)?;
    m.add_function(wrap_pyfunction!(native_chunk_and_extract, m)?)?;
    m.add_function(wrap_pyfunction!(native_filter_matching_indices, m)?)?;
    m.add_function(wrap_pyfunction!(native_scan_terms_lines, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_identical_vectors() {
        let v = vec![1.0, 2.0, 3.0];
        let scores = cosine_similarity_batch(&v, &v, 1, 3);
        assert!(
            (scores[0] - 1.0).abs() < 1e-6,
            "cos(v,v) should be 1.0, got {}",
            scores[0]
        );
    }

    #[test]
    fn test_cosine_orthogonal() {
        let query = vec![1.0, 0.0];
        let matrix = vec![0.0, 1.0]; // single row
        let scores = cosine_similarity_batch(&query, &matrix, 1, 2);
        assert!(
            scores[0].abs() < 1e-6,
            "cos([1,0],[0,1]) should be 0.0, got {}",
            scores[0]
        );
    }

    #[test]
    fn test_cosine_zero_vector() {
        let query = vec![0.0, 0.0, 0.0];
        let matrix = vec![1.0, 2.0, 3.0];
        let scores = cosine_similarity_batch(&query, &matrix, 1, 3);
        assert_eq!(scores[0], 0.0, "Zero query should produce 0.0");
    }

    #[test]
    fn test_cosine_batch_dimensions() {
        let query = vec![1.0, 0.0, 0.0];
        let matrix = vec![
            1.0, 0.0, 0.0, // row 0: identical
            0.0, 1.0, 0.0, // row 1: orthogonal
            0.5, 0.5, 0.0, // row 2: partial
        ];
        let scores = cosine_similarity_batch(&query, &matrix, 3, 3);
        assert_eq!(scores.len(), 3);
        assert!((scores[0] - 1.0).abs() < 1e-6);
        assert!(scores[1].abs() < 1e-6);
        assert!(scores[2] > 0.5);
    }

    #[test]
    fn test_norm_unit_vector() {
        let v = vec![1.0, 0.0, 0.0];
        assert!((norm(&v) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_norm_zero_vector() {
        let v = vec![0.0, 0.0, 0.0];
        assert_eq!(norm(&v), 0.0);
    }

    #[test]
    fn test_content_hash_deterministic() {
        let h1 = content_hash("hello world");
        let h2 = content_hash("hello world");
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_content_hash_different() {
        let h1 = content_hash("hello");
        let h2 = content_hash("world");
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_tfidf_and_span_scan_pure_rust() {
        let mut enc = TfIdfEncoderCore::new();
        enc.fit_token("rust kernel memory");
        enc.fit_token("rust graph search");
        assert_eq!(enc.vocab_size(), 5);
        let v = enc.encode_one("rust memory");
        let norm_sq: f64 = v.iter().map(|x| x * x).sum();
        assert!((norm_sq - 1.0).abs() < 1e-6);

        let texts = vec![
            "alpha beta".into(),
            "gamma delta".into(),
            "alpha 123".into(),
        ];
        let hits = filter_matching_indices_core(&texts, r"^alpha\s+\d+$").unwrap();
        assert_eq!(hits, vec![2]);
        assert!(filter_matching_indices_core(&texts, "[unclosed").is_err());

        let items = vec![("s1".into(), 0, "Hello World\nOther line".into())];
        let term_hits = scan_terms_lines_core(&items, &["hello".into(), "world".into()]);
        assert_eq!(term_hits.len(), 1);
        assert_eq!(term_hits[0].0, "s1");
    }
}
