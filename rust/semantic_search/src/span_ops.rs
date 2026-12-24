//! Out-of-core VerbatimSpan chunking, compression, structural extraction, and Rayon scanning.
//!
//! Designed for strict parity with ``hbllm/hcir/stores/span_store.py``:
//! - Valid UTF-8 char-boundary splitting on structural/prose boundaries
//! - Exact BLAKE3 hashes matching ``hbllm_hcir_graph.blake3_hash``
//! - Magic-prefixed zlib blob compression (``HBZ1``) for transparent Python interoperability
//! - GIL-free Rayon parallel span pre-filtering & line matching for global 1M+ sweeps

use std::collections::HashSet;
use std::io::{Read, Write};
use std::sync::LazyLock;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyBytes;
use rayon::prelude::*;
use regex::Regex;

const COMPRESSED_MAGIC: &[u8; 4] = b"HBZ1";
const RAW_ESCAPE_MAGIC: &[u8; 4] = b"HBR0";
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

static HEADING_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$").unwrap());
static CODE_DEF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:async\s+def|def|class|pub\s+(?:async\s+)?fn|fn|struct|enum|trait|impl|function|export\s+(?:class|function|interface))\s+([A-Za-z_][A-Za-z0-9_:]*)",
    )
    .unwrap()
});
static IDENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z_][A-Za-z0-9_]{2,63}\b").unwrap());

#[inline]
fn is_utf8_char_start(b: u8) -> bool {
    (b & 0xC0) != 0x80
}

fn adjust_utf8_boundary(buf: &[u8], pos: usize, minimum: usize) -> usize {
    let min_clamped = minimum.min(buf.len());
    let mut p = pos.min(buf.len()).max(min_clamped);
    while p > min_clamped && p < buf.len() && !is_utf8_char_start(buf[p]) {
        p -= 1;
    }
    p
}

fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn pick_split_offset(buf: &[u8], target_bytes: usize, min_bytes: usize) -> usize {
    let n = buf.len();
    if n <= target_bytes {
        return n;
    }
    let lo = min_bytes.min(target_bytes.saturating_sub(1)).max(1);
    let hi = target_bytes.min(n);
    let window = &buf[lo..hi];

    for sep in [
        b"\n# ".as_slice(),
        b"\n## ".as_slice(),
        b"\nclass ".as_slice(),
        b"\ndef ".as_slice(),
        b"\npub fn ".as_slice(),
        b"\nfn ".as_slice(),
        b"\n\n".as_slice(),
    ] {
        if let Some(idx) = rfind_bytes(window, sep) {
            return adjust_utf8_boundary(buf, lo + idx + 1, lo);
        }
    }

    for sep in [
        b"\n".as_slice(),
        b". ".as_slice(),
        b"; ".as_slice(),
        b" ".as_slice(),
    ] {
        if let Some(idx) = rfind_bytes(window, sep) {
            return adjust_utf8_boundary(buf, lo + idx + sep.len(), lo);
        }
    }

    adjust_utf8_boundary(buf, hi, lo)
}

fn utf8_tail_start(data: &[u8], max_bytes: usize) -> usize {
    if max_bytes == 0 || data.is_empty() {
        return data.len();
    }
    let mut start = data.len().saturating_sub(max_bytes);
    while start < data.len() && !is_utf8_char_start(data[start]) {
        start += 1;
    }
    start
}

fn extract_structural_metadata(
    text: &str,
    active_section: &[String],
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut section_stack: Vec<String> = active_section.to_vec();
    let mut symbols: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for line in text.lines() {
        if let Some(cap) = HEADING_RE.captures(line) {
            let level = cap[1].len();
            let title = cap[2].trim().to_string();
            let keep = level.saturating_sub(1).min(section_stack.len());
            section_stack.truncate(keep);
            section_stack.push(title.clone());
            if !title.is_empty() && seen.insert(title.clone()) {
                symbols.push(title);
            }
            continue;
        }
        if let Some(cap) = CODE_DEF_RE.captures(line) {
            let sym = cap[1].to_string();
            if seen.insert(sym.clone()) {
                symbols.push(sym.clone());
                if section_stack.is_empty() {
                    section_stack.push(sym);
                }
            }
        }
    }

    for m in IDENT_RE.find_iter(text) {
        let tok = m.as_str();
        let mut chars = tok.chars();
        let _ = chars.next();
        let has_upper_tail = chars.any(|c| c.is_ascii_uppercase());
        if (tok.contains('_') || has_upper_tail) && seen.insert(tok.to_string()) {
            symbols.push(tok.to_string());
            if symbols.len() >= 32 {
                break;
            }
        }
    }

    (section_stack.clone(), symbols, section_stack)
}

fn escape_raw_if_magic(data: &[u8]) -> Vec<u8> {
    if data.starts_with(COMPRESSED_MAGIC) || data.starts_with(RAW_ESCAPE_MAGIC) {
        let mut out = Vec::with_capacity(RAW_ESCAPE_MAGIC.len() + data.len());
        out.extend_from_slice(RAW_ESCAPE_MAGIC);
        out.extend_from_slice(data);
        out
    } else {
        data.to_vec()
    }
}

pub fn compress_blob_raw(data: &[u8], threshold: usize) -> Vec<u8> {
    if data.len() < threshold {
        return escape_raw_if_magic(data);
    }
    let mut enc = ZlibEncoder::new(Vec::with_capacity(data.len() / 2), Compression::fast());
    if enc.write_all(data).is_err() {
        return escape_raw_if_magic(data);
    }
    let Ok(compressed) = enc.finish() else {
        return escape_raw_if_magic(data);
    };
    if compressed.len() + COMPRESSED_MAGIC.len() + 8 <= data.len() {
        let mut out = Vec::with_capacity(COMPRESSED_MAGIC.len() + compressed.len());
        out.extend_from_slice(COMPRESSED_MAGIC);
        out.extend_from_slice(&compressed);
        out
    } else {
        escape_raw_if_magic(data)
    }
}

pub fn decompress_blob_raw(data: &[u8]) -> Result<Vec<u8>, std::io::Error> {
    if data.starts_with(RAW_ESCAPE_MAGIC) {
        return Ok(data[RAW_ESCAPE_MAGIC.len()..].to_vec());
    }
    if data.starts_with(COMPRESSED_MAGIC) {
        let mut dec = ZlibDecoder::new(&data[COMPRESSED_MAGIC.len()..])
            .take((MAX_DECOMPRESSED_BYTES + 1) as u64);
        let mut out = Vec::new();
        dec.read_to_end(&mut out)?;
        if out.len() > MAX_DECOMPRESSED_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Decompressed span exceeds 64 MiB safety limit",
            ));
        }
        Ok(out)
    } else {
        Ok(data.to_vec())
    }
}

pub type ChunkTuple = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    String,
    Vec<String>,
    Vec<String>,
);

pub fn chunk_bytes_core(
    data: &[u8],
    target_span_bytes: usize,
    min_span_bytes: usize,
    overlap_bytes: usize,
    initial_section: &[String],
) -> Vec<ChunkTuple> {
    if data.is_empty() {
        return Vec::new();
    }
    let target_b = target_span_bytes.max(256);
    let min_b = min_span_bytes.min(target_b.saturating_sub(64)).max(64);
    let ov_b = overlap_bytes;

    // 1. Compute exact disjoint split byte ranges sequentially (fast pointer walk)
    let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    let mut prev_tail_len = 0usize;
    while cursor < data.len() {
        let rem = &data[cursor..];
        let cut = if rem.len() >= target_b {
            pick_split_offset(rem, target_b, min_b)
        } else {
            rem.len()
        };
        let end = cursor + cut;
        let ctx_start = if ov_b > 0 && prev_tail_len > 0 {
            cursor - prev_tail_len
        } else {
            cursor
        };
        ranges.push((cursor, end, ctx_start, end));
        prev_tail_len = if ov_b > 0 {
            let slice = &data[cursor..end];
            slice.len() - utf8_tail_start(slice, ov_b)
        } else {
            0
        };
        cursor = end;
    }

    // 2. Hash & compute char counts in parallel across chunks via Rayon
    let hashes_and_chars: Vec<(String, usize, usize)> = ranges
        .par_iter()
        .map(|&(bs, be, _, _)| {
            let slice = &data[bs..be];
            let hash = blake3::hash(slice).to_hex().to_string();
            let text_lossy = String::from_utf8_lossy(slice);
            let char_len = text_lossy.chars().count();
            let tok_est = if char_len > 0 {
                char_len.div_ceil(4).max(1)
            } else {
                0
            };
            (hash, char_len, tok_est)
        })
        .collect();

    // 3. Extract heading hierarchy sequentially (preserves nested heading state across chunks)
    let mut active_section = initial_section.to_vec();
    let mut out = Vec::with_capacity(ranges.len());
    for (idx, &(bs, be, cbs, cbe)) in ranges.iter().enumerate() {
        let slice = &data[bs..be];
        let text_lossy = String::from_utf8_lossy(slice);
        let (sec_path, syms, next_active) =
            extract_structural_metadata(&text_lossy, &active_section);
        active_section = next_active;
        let (hash, char_len, tok_est) = &hashes_and_chars[idx];
        out.push((
            bs,
            be,
            cbs,
            cbe,
            *char_len,
            *tok_est,
            hash.clone(),
            sec_path,
            syms,
        ));
    }
    out
}

/// Compress a span payload with the ``HBZ1`` magic header when beneficial.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, threshold=256))]
pub fn compress_span_blob<'py>(
    py: Python<'py>,
    data: &[u8],
    threshold: usize,
) -> Bound<'py, PyBytes> {
    let out = py.allow_threads(|| compress_blob_raw(data, threshold));
    PyBytes::new(py, &out)
}

/// Decompress a span payload if prefixed with ``HBZ1``; otherwise return raw bytes verbatim.
#[cfg(feature = "python")]
#[pyfunction]
pub fn decompress_span_blob<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out = py
        .allow_threads(|| decompress_blob_raw(data))
        .map_err(|e| PyValueError::new_err(format!("Span decompression error: {e}")))?;
    Ok(PyBytes::new(py, &out))
}

/// Split raw bytes into UTF-8 & structurally aligned spans, hashes, sections, and symbols.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, target_span_bytes=6144, min_span_bytes=2048, overlap_bytes=512, initial_section=None))]
pub fn native_chunk_and_extract(
    py: Python<'_>,
    data: &[u8],
    target_span_bytes: usize,
    min_span_bytes: usize,
    overlap_bytes: usize,
    initial_section: Option<Vec<String>>,
) -> Vec<ChunkTuple> {
    let init = initial_section.unwrap_or_default();
    py.allow_threads(|| {
        chunk_bytes_core(
            data,
            target_span_bytes,
            min_span_bytes,
            overlap_bytes,
            &init,
        )
    })
}

/// Pure-Rust parallel regex filter returning indices of matching span texts.
pub fn filter_matching_indices_core(texts: &[String], pattern: &str) -> Result<Vec<usize>, String> {
    let rx = Regex::new(pattern).map_err(|e| format!("Invalid regex pattern: {e}"))?;
    Ok(texts
        .par_iter()
        .enumerate()
        .filter_map(|(idx, txt)| if rx.is_match(txt) { Some(idx) } else { None })
        .collect())
}

/// Pure-Rust parallel scan for lines containing all lowercase query terms.
pub fn scan_terms_lines_core(
    items: &[(String, usize, String)],
    terms_lower: &[String],
) -> Vec<(String, usize, String, usize)> {
    if terms_lower.is_empty() {
        return Vec::new();
    }
    items
        .par_iter()
        .flat_map_iter(|(span_id, ordinal, txt)| {
            let mut hits = Vec::new();
            for (line_no, ln) in txt.lines().enumerate() {
                let low = ln.to_ascii_lowercase();
                if terms_lower.iter().all(|t| low.contains(t.as_str())) {
                    hits.push((span_id.clone(), *ordinal, ln.trim().to_string(), line_no));
                }
            }
            hits
        })
        .collect()
}

/// Scan span texts in parallel via Rayon and return matching indices for regex filter.
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_filter_matching_indices(
    py: Python<'_>,
    texts: Vec<String>,
    pattern: &str,
) -> PyResult<Vec<usize>> {
    py.allow_threads(|| filter_matching_indices_core(&texts, pattern))
        .map_err(PyValueError::new_err)
}

/// Scan spans in parallel via Rayon for lines containing all lowercase query terms.
#[cfg(feature = "python")]
#[pyfunction]
pub fn native_scan_terms_lines(
    py: Python<'_>,
    items: Vec<(String, usize, String)>,
    terms_lower: Vec<String>,
) -> Vec<(String, usize, String, usize)> {
    py.allow_threads(|| scan_terms_lines_core(&items, &terms_lower))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_reconstructs_exact_utf8_and_hashes() {
        let text = "# Section One\ndef helper_fn():\n    return 'αβγδε'\n".repeat(40);
        let raw = text.as_bytes();
        let chunks = chunk_bytes_core(raw, 512, 128, 64, &[]);
        assert!(chunks.len() >= 2);
        let mut rebuilt = Vec::with_capacity(raw.len());
        for (idx, (bs, be, _, _, _, _, hash, _, _)) in chunks.iter().enumerate() {
            if idx == 0 {
                assert_eq!(*bs, 0);
            }
            assert_eq!(*bs, rebuilt.len());
            assert!(std::str::from_utf8(&raw[*bs..*be]).is_ok());
            assert_eq!(*hash, blake3::hash(&raw[*bs..*be]).to_hex().to_string());
            rebuilt.extend_from_slice(&raw[*bs..*be]);
        }
        assert_eq!(rebuilt, raw);
    }

    #[test]
    fn test_compression_roundtrip_and_passthrough() {
        let sample = "Repeated architectural provenance telemetry span.\n".repeat(30);
        let compressed = compress_blob_raw(sample.as_bytes(), 256);
        assert!(compressed.starts_with(COMPRESSED_MAGIC));
        assert!(compressed.len() < sample.len());
        let restored = decompress_blob_raw(&compressed).unwrap();
        assert_eq!(restored, sample.as_bytes());

        // Legacy/tampered uncompressed payload passes through unmodified
        let legacy = b"corrupted_raw_bytes";
        assert_eq!(decompress_blob_raw(legacy).unwrap(), legacy);
    }
}
