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
#[cfg(feature = "python")]
use regex::Regex;
#[cfg(feature = "python")]
use std::collections::HashMap;
#[cfg(feature = "python")]
use std::sync::LazyLock;

mod hybrid_index;
pub use hybrid_index::NativeHybridSpanIndex;
#[cfg(feature = "python")]
pub use hybrid_index::PyNativeHybridSpanIndex;
mod snapshot_io;
mod span_ops;
pub use span_ops::{chunk_bytes_core, compress_blob_raw, decompress_blob_raw};
#[cfg(feature = "python")]
pub use span_ops::{
    compress_span_blob, decompress_span_blob, native_chunk_and_extract,
    native_filter_matching_indices, native_scan_terms_lines,
};

#[cfg(feature = "python")]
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

#[cfg(feature = "python")]
#[pyclass]
struct TfIdfEncoder {
    vocab: HashMap<String, usize>,
    idf: HashMap<String, f64>,
    doc_freqs: HashMap<String, usize>,
    doc_count: usize,
}

#[cfg(feature = "python")]
#[pymethods]
impl TfIdfEncoder {
    #[new]
    fn new() -> Self {
        TfIdfEncoder {
            vocab: HashMap::new(),
            idf: HashMap::new(),
            doc_freqs: HashMap::new(),
            doc_count: 0,
        }
    }

    /// Add a document to the vocabulary and update IDF.
    fn fit_token(&mut self, text: &str) {
        let tokens: Vec<String> = WORD_RE
            .find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .collect();

        // Update vocabulary
        for token in &tokens {
            let next_idx = self.vocab.len();
            self.vocab.entry(token.clone()).or_insert(next_idx);
        }

        // Update document frequencies (unique tokens per doc)
        let unique: std::collections::HashSet<&String> = tokens.iter().collect();
        for token in &unique {
            *self.doc_freqs.entry((*token).clone()).or_insert(0) += 1;
        }
        self.doc_count += 1;

        // Recompute IDF
        for (term, df) in &self.doc_freqs {
            self.idf.insert(
                term.clone(),
                ((self.doc_count as f64 + 1.0) / (*df as f64 + 1.0)).ln() + 1.0,
            );
        }
    }

    /// Encode a single text into a TF-IDF vector (returned as numpy array).
    fn encode_one<'py>(&self, py: Python<'py>, text: &str) -> Bound<'py, PyArray1<f64>> {
        let dim = self.vocab.len().max(1);
        let mut vec = vec![0.0f64; dim];

        let tokens: Vec<String> = WORD_RE
            .find_iter(&text.to_lowercase())
            .map(|m| m.as_str().to_string())
            .collect();

        let total = tokens.len().max(1) as f64;

        // Compute TF
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in &tokens {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }

        // TF-IDF
        for (term, count) in &tf {
            if let Some(&idx) = self.vocab.get(*term) {
                let idf = self.idf.get(*term).copied().unwrap_or(1.0);
                vec[idx] = (*count as f64 / total) * idf;
            }
        }

        // L2 normalize
        let n: f64 = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n > 0.0 {
            for v in &mut vec {
                *v /= n;
            }
        }

        PyArray1::from_vec(py, vec)
    }

    /// Get current vocabulary size.
    fn vocab_size(&self) -> usize {
        self.vocab.len()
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
}
