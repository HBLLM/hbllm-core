//! Pure-Rust gzipped binary snapshot persistence for `NativeHybridSpanIndex`.
//!
//! Stores active span payloads (`tenant_id`, `span_id`, `doc_id`, `ordinal`,
//! `text`, `symbols`, `section_path`, `dense_vec`) so loading reconstructs
//! inverted postings and term DF tables cleanly without redundant disk bloat.

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const SNAPSHOT_MAGIC: &[u8; 8] = b"HBHSv001";
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;
const MAX_TOTAL_TENANTS: usize = 100_000;
const MAX_TOTAL_SPANS: usize = 10_000_000;
const MAX_VEC_ITEMS: usize = 50_000_000;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy)]
struct SnapshotLimits {
    max_decompressed_bytes: u64,
    max_blob_bytes: usize,
    max_total_tenants: usize,
    max_total_spans: usize,
    max_total_vec_elements: usize,
}

impl Default for SnapshotLimits {
    fn default() -> Self {
        Self {
            max_decompressed_bytes: MAX_DECOMPRESSED_BYTES,
            max_blob_bytes: MAX_BLOB_BYTES,
            max_total_tenants: MAX_TOTAL_TENANTS,
            max_total_spans: MAX_TOTAL_SPANS,
            max_total_vec_elements: MAX_VEC_ITEMS,
        }
    }
}

struct BoundedReader<R: Read> {
    inner: R,
    bytes_read: u64,
    max_bytes: u64,
}

impl<R: Read> BoundedReader<R> {
    fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            max_bytes,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.max_bytes.saturating_sub(self.bytes_read);
        if remaining == 0 && !buf.is_empty() {
            let mut probe = [0u8; 1];
            if self.inner.read(&mut probe)? > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "decompressed snapshot exceeds aggregate byte limit",
                ));
            }
            return Ok(0);
        }
        let max_len = (buf.len() as u64).min(remaining) as usize;
        let n = self.inner.read(&mut buf[..max_len])?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn defuse(mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.path {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn create_exclusive_temp(target: &Path) -> io::Result<(File, PathBuf)> {
    let pid = std::process::id();
    let base_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("hybrid_index");
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!("{base_name}.tmp.{pid}.{seq}");
        let tmp_path = target.with_file_name(tmp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((f, tmp_path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to allocate unique temporary snapshot path",
    ))
}

/// Owned serializable snapshot record for a single indexed span.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotSpan {
    pub span_id: String,
    pub doc_id: String,
    pub ordinal: usize,
    pub text: String,
    pub symbols: Vec<String>,
    pub section_path: Vec<String>,
    pub dense_vec: Vec<f64>,
}

/// Borrowed serializable snapshot record for zero-copy streaming export.
pub struct SnapshotSpanRef<'a> {
    pub span_id: &'a str,
    pub doc_id: &'a str,
    pub ordinal: usize,
    pub text: &'a str,
    pub symbols: Vec<&'a str>,
    pub section_path: &'a [String],
    pub dense_vec: Cow<'a, [f64]>,
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64<W: Write>(w: &mut W, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "string exceeds u32::MAX"))?;
    write_u32(w, len)?;
    w.write_all(bytes)
}

fn write_str_slices<W: Write>(w: &mut W, items: &[&str]) -> io::Result<()> {
    let len = u32::try_from(items.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "vec exceeds u32::MAX"))?;
    write_u32(w, len)?;
    for &item in items {
        write_str(w, item)?;
    }
    Ok(())
}

fn write_str_vec<W: Write>(w: &mut W, items: &[String]) -> io::Result<()> {
    let len = u32::try_from(items.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "vec exceeds u32::MAX"))?;
    write_u32(w, len)?;
    for item in items {
        write_str(w, item)?;
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_str<R: Read>(r: &mut R, max_blob_bytes: usize) -> io::Result<String> {
    let len = read_u32(r)? as usize;
    if len > max_blob_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string length exceeds snapshot safety bound",
        ));
    }
    let mut buf = Vec::with_capacity(len.min(64 * 1024));
    let n = r.take(len as u64).read_to_end(&mut buf)?;
    if n != len || buf.len() != len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated string payload in snapshot",
        ));
    }
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_str_vec<R: Read>(
    r: &mut R,
    max_blob_bytes: usize,
    total_vec_elements: &mut usize,
    max_total_vec_elements: usize,
) -> io::Result<Vec<String>> {
    let len = read_u32(r)? as usize;
    let next_total = total_vec_elements
        .checked_add(len)
        .filter(|&v| v <= max_total_vec_elements)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "aggregate vector element count exceeds snapshot safety bound",
            )
        })?;
    *total_vec_elements = next_total;
    let mut out = Vec::with_capacity(len.min(4096));
    for _ in 0..len {
        out.push(read_str(r, max_blob_bytes)?);
    }
    Ok(out)
}

/// Atomically persist streamed tenant span references without cloning payloads in RAM.
pub fn write_index_snapshot_streaming<'a, F, S>(
    path: &Path,
    tenant_count: usize,
    tenants: F,
) -> io::Result<usize>
where
    F: IntoIterator<Item = (&'a str, usize, S)>,
    S: IntoIterator<Item = SnapshotSpanRef<'a>>,
{
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let (file, tmp_path) = create_exclusive_temp(path)?;
    let guard = TempFileGuard {
        path: Some(tmp_path.clone()),
    };

    let mut total_spans: usize = 0;
    {
        let writer = BufWriter::new(file);
        let mut gz = GzEncoder::new(writer, Compression::fast());

        gz.write_all(SNAPSHOT_MAGIC)?;
        let n_tenants = u32::try_from(tenant_count)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many tenants"))?;
        write_u32(&mut gz, n_tenants)?;

        for (tenant_id, span_count, spans) in tenants {
            write_str(&mut gz, tenant_id)?;
            let n_spans = u32::try_from(span_count)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many spans"))?;
            write_u32(&mut gz, n_spans)?;
            for s in spans {
                total_spans += 1;
                write_str(&mut gz, s.span_id)?;
                write_str(&mut gz, s.doc_id)?;
                write_u64(&mut gz, s.ordinal as u64)?;
                write_str(&mut gz, s.text)?;
                write_str_slices(&mut gz, &s.symbols)?;
                write_str_vec(&mut gz, s.section_path)?;
                let dv_len = u32::try_from(s.dense_vec.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "dense vec too long")
                })?;
                write_u32(&mut gz, dv_len)?;
                for &val in s.dense_vec.as_ref() {
                    if !val.is_finite() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "dense_vec contains non-finite float",
                        ));
                    }
                    gz.write_all(&val.to_le_bytes())?;
                }
            }
        }
        let writer = gz.finish()?;
        let inner = writer.into_inner()?;
        inner.sync_all()?;
    }

    std::fs::rename(&tmp_path, path)?;
    guard.defuse();
    #[cfg(unix)]
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(total_spans)
}

/// Atomically persist tenant span records to a compressed `.hbhs` binary file.
#[allow(dead_code)]
pub fn write_index_snapshot(
    path: &Path,
    tenants: &[(&str, Vec<SnapshotSpan>)],
) -> io::Result<usize> {
    let streamed = tenants.iter().map(|(tid, spans)| {
        let refs = spans.iter().map(|s| SnapshotSpanRef {
            span_id: s.span_id.as_str(),
            doc_id: s.doc_id.as_str(),
            ordinal: s.ordinal,
            text: s.text.as_str(),
            symbols: s.symbols.iter().map(String::as_str).collect(),
            section_path: s.section_path.as_slice(),
            dense_vec: Cow::Borrowed(s.dense_vec.as_slice()),
        });
        (*tid, spans.len(), refs)
    });
    write_index_snapshot_streaming(path, tenants.len(), streamed)
}

fn read_index_snapshot_streaming_with_limits<F>(
    path: &Path,
    limits: SnapshotLimits,
    mut on_span: F,
) -> io::Result<usize>
where
    F: FnMut(&str, SnapshotSpan),
{
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut gz = BoundedReader::new(GzDecoder::new(reader), limits.max_decompressed_bytes);

    let mut magic = [0u8; 8];
    gz.read_exact(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid hybrid index snapshot magic header",
        ));
    }

    let n_tenants = read_u32(&mut gz)? as usize;
    if n_tenants > limits.max_total_tenants {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tenant count exceeds snapshot safety bound",
        ));
    }

    let mut total_spans = 0usize;
    let mut total_vec_elements = 0usize;
    for _ in 0..n_tenants {
        let tenant_id = read_str(&mut gz, limits.max_blob_bytes)?;
        let n_spans = read_u32(&mut gz)? as usize;
        let next_spans = total_spans
            .checked_add(n_spans)
            .filter(|&v| v <= limits.max_total_spans)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "aggregate span count exceeds snapshot safety bound",
                )
            })?;
        total_spans = next_spans;
        for _ in 0..n_spans {
            let span_id = read_str(&mut gz, limits.max_blob_bytes)?;
            let doc_id = read_str(&mut gz, limits.max_blob_bytes)?;
            let ordinal = usize::try_from(read_u64(&mut gz)?)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ordinal overflow"))?;
            let text = read_str(&mut gz, limits.max_blob_bytes)?;
            let symbols = read_str_vec(
                &mut gz,
                limits.max_blob_bytes,
                &mut total_vec_elements,
                limits.max_total_vec_elements,
            )?;
            let section_path = read_str_vec(
                &mut gz,
                limits.max_blob_bytes,
                &mut total_vec_elements,
                limits.max_total_vec_elements,
            )?;
            let dv_len = read_u32(&mut gz)? as usize;
            let next_vec = total_vec_elements
                .checked_add(dv_len)
                .filter(|&v| v <= limits.max_total_vec_elements)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "aggregate vector element count exceeds snapshot safety bound",
                    )
                })?;
            total_vec_elements = next_vec;
            let mut dense_vec = Vec::with_capacity(dv_len.min(4096));
            for _ in 0..dv_len {
                let mut fbuf = [0u8; 8];
                gz.read_exact(&mut fbuf)?;
                let val = f64::from_le_bytes(fbuf);
                if !val.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "dense_vec contains non-finite float",
                    ));
                }
                dense_vec.push(val);
            }
            on_span(
                &tenant_id,
                SnapshotSpan {
                    span_id,
                    doc_id,
                    ordinal,
                    text,
                    symbols,
                    section_path,
                    dense_vec,
                },
            );
        }
    }

    let mut trailing = [0u8; 1];
    if gz.read(&mut trailing)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing bytes after snapshot payload",
        ));
    }

    Ok(total_spans)
}

/// Stream compressed `.hbhs` snapshot records one span at a time into `on_span`.
pub fn read_index_snapshot_streaming<F>(path: &Path, on_span: F) -> io::Result<usize>
where
    F: FnMut(&str, SnapshotSpan),
{
    read_index_snapshot_streaming_with_limits(path, SnapshotLimits::default(), on_span)
}

/// Load compressed `.hbhs` snapshot records into memory.
#[allow(dead_code)]
pub fn read_index_snapshot(path: &Path) -> io::Result<Vec<(String, Vec<SnapshotSpan>)>> {
    let mut by_tenant: Vec<(String, Vec<SnapshotSpan>)> = Vec::new();
    let mut pos: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    read_index_snapshot_streaming(path, |tid, span| {
        if let Some(&idx) = pos.get(tid) {
            by_tenant[idx].1.push(span);
        } else {
            pos.insert(tid.to_string(), by_tenant.len());
            by_tenant.push((tid.to_string(), vec![span]));
        }
    })?;
    Ok(by_tenant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snapshot_roundtrip_and_invalid_magic() {
        let dir = std::env::temp_dir().join(format!("hbhs_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let snap_path = dir.join("idx.hbhs");

        let s1 = SnapshotSpan {
            span_id: "s1".into(),
            doc_id: "d1".into(),
            ordinal: 3,
            text: "Photosynthesis converts light energy into chemical energy.".into(),
            symbols: vec!["photosynthesis".into()],
            section_path: vec!["biology".into(), "plants".into()],
            dense_vec: vec![0.25, -0.5, 0.75],
        };
        let written = write_index_snapshot(&snap_path, &[("t1", vec![s1.clone()])]).unwrap();
        assert_eq!(written, 1);

        let loaded = read_index_snapshot(&snap_path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0, "t1");
        assert_eq!(loaded[0].1, vec![s1]);

        let bad_path = dir.join("bad.hbhs");
        {
            let mut gz = GzEncoder::new(File::create(&bad_path).unwrap(), Compression::fast());
            gz.write_all(b"BADMAGIC").unwrap();
            gz.finish().unwrap();
        }
        assert!(read_index_snapshot(&bad_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_snapshot_rejects_nonfinite_trailing_truncated_and_aggregate_limits() {
        let dir = std::env::temp_dir().join(format!("hbhs_limits_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bad_vec_span = SnapshotSpan {
            span_id: "s1".into(),
            doc_id: "d1".into(),
            ordinal: 0,
            text: "ok".into(),
            symbols: vec![],
            section_path: vec![],
            dense_vec: vec![f64::NAN],
        };
        let nan_path = dir.join("nan.hbhs");
        assert!(write_index_snapshot(&nan_path, &[("t1", vec![bad_vec_span])]).is_err());
        // Temp file cleaned up on error
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftovers.is_empty());

        // Craft a raw gzipped payload containing NaN to verify reader rejection too
        {
            let mut gz = GzEncoder::new(File::create(&nan_path).unwrap(), Compression::fast());
            gz.write_all(SNAPSHOT_MAGIC).unwrap();
            write_u32(&mut gz, 1).unwrap(); // 1 tenant
            write_str(&mut gz, "t1").unwrap();
            write_u32(&mut gz, 1).unwrap(); // 1 span
            write_str(&mut gz, "s1").unwrap();
            write_str(&mut gz, "d1").unwrap();
            write_u64(&mut gz, 0).unwrap();
            write_str(&mut gz, "txt").unwrap();
            write_str_vec(&mut gz, &[]).unwrap();
            write_str_vec(&mut gz, &[]).unwrap();
            write_u32(&mut gz, 1).unwrap();
            gz.write_all(&f64::INFINITY.to_le_bytes()).unwrap();
            gz.finish().unwrap();
        }
        assert!(read_index_snapshot(&nan_path).is_err());

        // Trailing bytes rejected
        let trail_path = dir.join("trail.hbhs");
        {
            let mut gz = GzEncoder::new(File::create(&trail_path).unwrap(), Compression::fast());
            gz.write_all(SNAPSHOT_MAGIC).unwrap();
            write_u32(&mut gz, 0).unwrap(); // 0 tenants
            gz.write_all(b"EXTRA").unwrap();
            gz.finish().unwrap();
        }
        assert!(read_index_snapshot(&trail_path).is_err());

        // Valid multi-span snapshot fails predictably under tiny aggregate bounds
        let multi_path = dir.join("multi.hbhs");
        let s1 = SnapshotSpan {
            span_id: "s1".into(),
            doc_id: "d1".into(),
            ordinal: 0,
            text: "alpha beta gamma".into(),
            symbols: vec!["a".into(), "b".into()],
            section_path: vec!["sec".into()],
            dense_vec: vec![1.0, 2.0, 3.0],
        };
        let s2 = SnapshotSpan {
            span_id: "s2".into(),
            doc_id: "d1".into(),
            ordinal: 1,
            text: "delta epsilon".into(),
            symbols: vec!["c".into()],
            section_path: vec!["sec".into()],
            dense_vec: vec![4.0, 5.0],
        };
        write_index_snapshot(&multi_path, &[("t1", vec![s1, s2])]).unwrap();
        let tiny_bytes = SnapshotLimits {
            max_decompressed_bytes: 32,
            ..SnapshotLimits::default()
        };
        assert!(
            read_index_snapshot_streaming_with_limits(&multi_path, tiny_bytes, |_, _| {}).is_err()
        );
        let tiny_vecs = SnapshotLimits {
            max_total_vec_elements: 4,
            ..SnapshotLimits::default()
        };
        assert!(
            read_index_snapshot_streaming_with_limits(&multi_path, tiny_vecs, |_, _| {}).is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_snapshot_concurrent_writers_barrier_no_corruption() {
        let dir = std::env::temp_dir().join(format!("hbhs_concurrent_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let snap_path = std::sync::Arc::new(dir.join("shared.hbhs"));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));

        let mut handles = Vec::new();
        for tid in 0..4usize {
            let p = snap_path.clone();
            let b = barrier.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                for iter in 0..5usize {
                    let span = SnapshotSpan {
                        span_id: format!("s_{tid}_{iter}"),
                        doc_id: "doc".into(),
                        ordinal: iter,
                        text: format!("payload-{tid}-{iter}"),
                        symbols: vec!["sym".into()],
                        section_path: vec!["root".into()],
                        dense_vec: vec![tid as f64, iter as f64],
                    };
                    write_index_snapshot(&p, &[("t1", vec![span])]).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let loaded = read_index_snapshot(&snap_path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].1.len(), 1);
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
