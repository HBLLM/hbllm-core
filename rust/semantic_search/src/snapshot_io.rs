//! Pure-Rust gzipped binary snapshot persistence for `NativeHybridSpanIndex`.
//!
//! Stores active span payloads (`tenant_id`, `span_id`, `doc_id`, `ordinal`,
//! `text`, `symbols`, `section_path`, `dense_vec`) so loading reconstructs
//! inverted postings and term DF tables cleanly without redundant disk bloat.

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

const SNAPSHOT_MAGIC: &[u8; 8] = b"HBHSv001";
const MAX_BLOB_BYTES: usize = 64 * 1024 * 1024;
const MAX_VEC_ITEMS: usize = 10_000_000;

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
    pub dense_vec: &'a [f64],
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

fn read_str<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u32(r)? as usize;
    if len > MAX_BLOB_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string length exceeds snapshot safety bound",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_str_vec<R: Read>(r: &mut R) -> io::Result<Vec<String>> {
    let len = read_u32(r)? as usize;
    if len > MAX_VEC_ITEMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string vec exceeds snapshot safety bound",
        ));
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(read_str(r)?);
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
    let pid = std::process::id();
    let tmp_name = format!(
        "{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("hybrid_index"),
        pid
    );
    let tmp_path = path.with_file_name(tmp_name);

    let mut total_spans: usize = 0;
    {
        let file = File::create(&tmp_path)?;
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
                for &val in s.dense_vec {
                    gz.write_all(&val.to_le_bytes())?;
                }
            }
        }
        let writer = gz.finish()?;
        let inner = writer.into_inner()?;
        inner.sync_all()?;
    }

    std::fs::rename(&tmp_path, path)?;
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
            dense_vec: s.dense_vec.as_slice(),
        });
        (*tid, spans.len(), refs)
    });
    write_index_snapshot_streaming(path, tenants.len(), streamed)
}

/// Stream compressed `.hbhs` snapshot records one span at a time into `on_span`.
pub fn read_index_snapshot_streaming<F>(path: &Path, mut on_span: F) -> io::Result<usize>
where
    F: FnMut(&str, SnapshotSpan),
{
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut gz = GzDecoder::new(reader);

    let mut magic = [0u8; 8];
    gz.read_exact(&mut magic)?;
    if &magic != SNAPSHOT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid hybrid index snapshot magic header",
        ));
    }

    let n_tenants = read_u32(&mut gz)? as usize;
    if n_tenants > MAX_VEC_ITEMS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tenant count exceeds snapshot safety bound",
        ));
    }

    let mut total = 0usize;
    for _ in 0..n_tenants {
        let tenant_id = read_str(&mut gz)?;
        let n_spans = read_u32(&mut gz)? as usize;
        if n_spans > MAX_VEC_ITEMS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "span count exceeds snapshot safety bound",
            ));
        }
        for _ in 0..n_spans {
            let span_id = read_str(&mut gz)?;
            let doc_id = read_str(&mut gz)?;
            let ordinal = usize::try_from(read_u64(&mut gz)?)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ordinal overflow"))?;
            let text = read_str(&mut gz)?;
            let symbols = read_str_vec(&mut gz)?;
            let section_path = read_str_vec(&mut gz)?;
            let dv_len = read_u32(&mut gz)? as usize;
            if dv_len > MAX_VEC_ITEMS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "dense vec length exceeds snapshot safety bound",
                ));
            }
            let mut dense_vec = Vec::with_capacity(dv_len.min(4096));
            for _ in 0..dv_len {
                let mut fbuf = [0u8; 8];
                gz.read_exact(&mut fbuf)?;
                dense_vec.push(f64::from_le_bytes(fbuf));
            }
            total += 1;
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

    Ok(total)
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
}
