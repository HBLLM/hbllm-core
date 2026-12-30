//! Pure-Rust ACID embedded span index store powered by `redb`.
//!
//! Stores per-tenant span payloads in copy-on-write B+trees with:
//! - Injective length-prefixed composite keys (no cross-tenant collisions)
//! - `HBR1` binary framing + BLAKE3 integrity digest verified on every read
//! - Optional `HBZ1` blob compression (reusing `span_ops::compress_blob_raw`)
//! - Secondary `(tenant_id, doc_id, span_id)` table for `O(doc_spans)` deletes
//!
//! Zero `unsafe`, zero C/SQLite dependencies.

use crate::span_ops::{compress_blob_raw, decompress_blob_raw};
use redb::{
    CompactionMode, Database, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction,
};
use std::fs;
use std::io;
use std::path::Path;

const SPANS_TABLE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("hbllm_spans_v1");
const DOC_SPANS_TABLE: TableDefinition<&[u8], ()> = TableDefinition::new("hbllm_doc_spans_v1");
const META_TABLE: TableDefinition<&str, u64> = TableDefinition::new("hbllm_meta_v1");

const SCHEMA_VERSION_KEY: &str = "schema_version";
const COMMIT_SEQ_KEY: &str = "commit_seq";
const SCHEMA_VERSION: u64 = 1;

const FRAME_MAGIC: &[u8; 4] = b"HBR1";
const HEADER_LEN: usize = 4 + 32; // magic + blake3 digest

const MAX_STR_BYTES: usize = 64 * 1024 * 1024;
const MAX_VEC_LEN: usize = 65_536;
const MAX_LIST_ITEMS: usize = 1_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct RedbSpanPayload {
    pub span_id: String,
    pub doc_id: String,
    pub ordinal: usize,
    pub text: String,
    pub symbols: Vec<String>,
    pub section_path: Vec<String>,
    pub dense_vec: Vec<f32>,
}

pub struct RedbSpanIndexStore {
    db: Database,
}

fn to_io_err(msg: impl std::fmt::Display) -> io::Error {
    io::Error::other(msg.to_string())
}

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn encode_pair(tenant_id: &str, span_id: &str) -> Vec<u8> {
    let t = tenant_id.as_bytes();
    let s = span_id.as_bytes();
    let mut out = Vec::with_capacity(4 + t.len() + s.len());
    out.extend_from_slice(&(t.len() as u32).to_be_bytes());
    out.extend_from_slice(t);
    out.extend_from_slice(s);
    out
}

fn decode_pair(key: &[u8]) -> io::Result<(String, String)> {
    if key.len() < 4 {
        return Err(invalid_data("redb span key shorter than 4 bytes"));
    }
    let t_len = u32::from_be_bytes([key[0], key[1], key[2], key[3]]) as usize;
    let t_end = 4usize
        .checked_add(t_len)
        .ok_or_else(|| invalid_data("redb span key tenant length overflow"))?;
    if t_end > key.len() {
        return Err(invalid_data("redb span key tenant slice out of bounds"));
    }
    let tenant = std::str::from_utf8(&key[4..t_end])
        .map_err(|_| invalid_data("redb span key tenant is not valid UTF-8"))?;
    let span_id = std::str::from_utf8(&key[t_end..])
        .map_err(|_| invalid_data("redb span key span_id is not valid UTF-8"))?;
    Ok((tenant.to_string(), span_id.to_string()))
}

fn encode_doc_prefix(tenant_id: &str, doc_id: &str) -> Vec<u8> {
    let t = tenant_id.as_bytes();
    let d = doc_id.as_bytes();
    let mut out = Vec::with_capacity(8 + t.len() + d.len());
    out.extend_from_slice(&(t.len() as u32).to_be_bytes());
    out.extend_from_slice(t);
    out.extend_from_slice(&(d.len() as u32).to_be_bytes());
    out.extend_from_slice(d);
    out
}

fn encode_triple(tenant_id: &str, doc_id: &str, span_id: &str) -> Vec<u8> {
    let mut out = encode_doc_prefix(tenant_id, doc_id);
    out.extend_from_slice(span_id.as_bytes());
    out
}

fn next_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    for b in end.iter_mut().rev() {
        if *b < u8::MAX {
            *b += 1;
            return Some(end);
        }
        *b = 0;
    }
    None
}

fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_STR_BYTES {
        return Err(invalid_data("redb payload field exceeds maximum byte cap"));
    }
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn read_bytes<'a>(data: &'a [u8], cursor: &mut usize) -> io::Result<&'a [u8]> {
    let end_len = cursor
        .checked_add(4)
        .ok_or_else(|| invalid_data("redb cursor overflow"))?;
    if end_len > data.len() {
        return Err(invalid_data("truncated redb field length"));
    }
    let len = u32::from_le_bytes([
        data[*cursor],
        data[*cursor + 1],
        data[*cursor + 2],
        data[*cursor + 3],
    ]) as usize;
    *cursor = end_len;
    if len > MAX_STR_BYTES {
        return Err(invalid_data("redb field length exceeds maximum cap"));
    }
    let end_val = cursor
        .checked_add(len)
        .ok_or_else(|| invalid_data("redb field end overflow"))?;
    if end_val > data.len() {
        return Err(invalid_data("truncated redb field bytes"));
    }
    let slice = &data[*cursor..end_val];
    *cursor = end_val;
    Ok(slice)
}

fn write_str(buf: &mut Vec<u8>, s: &str) -> io::Result<()> {
    write_bytes(buf, s.as_bytes())
}

fn read_str(data: &[u8], cursor: &mut usize) -> io::Result<String> {
    let b = read_bytes(data, cursor)?;
    std::str::from_utf8(b)
        .map(|s| s.to_string())
        .map_err(|_| invalid_data("redb UTF-8 decode error"))
}

fn write_str_vec(buf: &mut Vec<u8>, items: &[String]) -> io::Result<()> {
    if items.len() > MAX_LIST_ITEMS {
        return Err(invalid_data("redb list exceeds item cap"));
    }
    buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        write_str(buf, item)?;
    }
    Ok(())
}

fn read_str_vec(data: &[u8], cursor: &mut usize) -> io::Result<Vec<String>> {
    let end_len = cursor
        .checked_add(4)
        .ok_or_else(|| invalid_data("redb list cursor overflow"))?;
    if end_len > data.len() {
        return Err(invalid_data("truncated redb list count"));
    }
    let count = u32::from_le_bytes([
        data[*cursor],
        data[*cursor + 1],
        data[*cursor + 2],
        data[*cursor + 3],
    ]) as usize;
    *cursor = end_len;
    if count > MAX_LIST_ITEMS {
        return Err(invalid_data("redb list count exceeds cap"));
    }
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        out.push(read_str(data, cursor)?);
    }
    Ok(out)
}

fn encode_frame(span: &RedbSpanPayload) -> io::Result<Vec<u8>> {
    if span.dense_vec.len() > MAX_VEC_LEN {
        return Err(invalid_data("redb dense vector exceeds dimension cap"));
    }
    let mut body = Vec::with_capacity(64 + span.text.len() + span.dense_vec.len() * 4);
    write_str(&mut body, &span.doc_id)?;
    body.extend_from_slice(&(span.ordinal as u64).to_le_bytes());
    let text_blob = compress_blob_raw(span.text.as_bytes(), 256);
    write_bytes(&mut body, &text_blob)?;
    write_str_vec(&mut body, &span.symbols)?;
    write_str_vec(&mut body, &span.section_path)?;
    body.extend_from_slice(&(span.dense_vec.len() as u32).to_le_bytes());
    for &f in &span.dense_vec {
        if !f.is_finite() {
            return Err(invalid_data("redb dense vector contains non-finite float"));
        }
        body.extend_from_slice(&f.to_le_bytes());
    }

    let digest = blake3::hash(&body);
    let mut frame = Vec::with_capacity(HEADER_LEN + body.len());
    frame.extend_from_slice(FRAME_MAGIC);
    frame.extend_from_slice(digest.as_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

fn decode_frame(span_id: String, frame: &[u8]) -> io::Result<RedbSpanPayload> {
    if frame.len() < HEADER_LEN {
        return Err(invalid_data("redb frame shorter than HBR1 header"));
    }
    if &frame[..4] != FRAME_MAGIC {
        return Err(invalid_data("redb frame magic mismatch"));
    }
    let expected_hash = &frame[4..HEADER_LEN];
    let body = &frame[HEADER_LEN..];
    let actual_hash = blake3::hash(body);
    if actual_hash.as_bytes() != expected_hash {
        return Err(invalid_data("redb frame BLAKE3 integrity check failed"));
    }

    let mut cursor = 0usize;
    let doc_id = read_str(body, &mut cursor)?;
    let ord_end = cursor
        .checked_add(8)
        .ok_or_else(|| invalid_data("redb ordinal cursor overflow"))?;
    if ord_end > body.len() {
        return Err(invalid_data("truncated redb ordinal"));
    }
    let ordinal = u64::from_le_bytes([
        body[cursor],
        body[cursor + 1],
        body[cursor + 2],
        body[cursor + 3],
        body[cursor + 4],
        body[cursor + 5],
        body[cursor + 6],
        body[cursor + 7],
    ]) as usize;
    cursor = ord_end;

    let text_blob = read_bytes(body, &mut cursor)?;
    let text_bytes = decompress_blob_raw(text_blob)?;
    let text = String::from_utf8(text_bytes)
        .map_err(|_| invalid_data("redb span text is not valid UTF-8"))?;
    let symbols = read_str_vec(body, &mut cursor)?;
    let section_path = read_str_vec(body, &mut cursor)?;

    let vlen_end = cursor
        .checked_add(4)
        .ok_or_else(|| invalid_data("redb vec length cursor overflow"))?;
    if vlen_end > body.len() {
        return Err(invalid_data("truncated redb dense vector length"));
    }
    let vlen = u32::from_le_bytes([
        body[cursor],
        body[cursor + 1],
        body[cursor + 2],
        body[cursor + 3],
    ]) as usize;
    cursor = vlen_end;
    if vlen > MAX_VEC_LEN {
        return Err(invalid_data("redb dense vector length exceeds cap"));
    }
    let vbytes_len = vlen
        .checked_mul(4)
        .ok_or_else(|| invalid_data("redb vector byte length overflow"))?;
    let vend = cursor
        .checked_add(vbytes_len)
        .ok_or_else(|| invalid_data("redb vector slice overflow"))?;
    if vend > body.len() {
        return Err(invalid_data("truncated redb dense vector data"));
    }
    let mut dense_vec = Vec::with_capacity(vlen);
    for chunk in body[cursor..vend].as_chunks::<4>().0 {
        let f = f32::from_le_bytes(*chunk);
        if !f.is_finite() {
            return Err(invalid_data("redb dense vector contains non-finite float"));
        }
        dense_vec.push(f);
    }
    cursor = vend;

    if cursor != body.len() {
        return Err(invalid_data("unexpected trailing bytes in redb frame"));
    }

    Ok(RedbSpanPayload {
        span_id,
        doc_id,
        ordinal,
        text,
        symbols,
        section_path,
        dense_vec,
    })
}

fn read_doc_id_from_frame(frame: &[u8]) -> io::Result<String> {
    if frame.len() < HEADER_LEN || &frame[..4] != FRAME_MAGIC {
        return Err(invalid_data("invalid redb frame header"));
    }
    let expected_hash = &frame[4..HEADER_LEN];
    let body = &frame[HEADER_LEN..];
    if blake3::hash(body).as_bytes() != expected_hash {
        return Err(invalid_data("redb frame BLAKE3 integrity check failed"));
    }
    let mut cursor = 0usize;
    read_str(body, &mut cursor)
}

fn bump_commit_seq(wtxn: &WriteTransaction) -> io::Result<()> {
    let mut meta = wtxn.open_table(META_TABLE).map_err(to_io_err)?;
    let next = meta
        .get(COMMIT_SEQ_KEY)
        .map_err(to_io_err)?
        .map(|g| g.value())
        .unwrap_or(0)
        .saturating_add(1);
    meta.insert(COMMIT_SEQ_KEY, next).map_err(to_io_err)?;
    Ok(())
}

impl RedbSpanIndexStore {
    pub fn open(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let db = Database::builder()
            .set_check_integrity_on_open(true)
            .create(path)
            .map_err(to_io_err)?;
        let wtxn = db.begin_write().map_err(to_io_err)?;
        {
            let _ = wtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
            let _ = wtxn.open_table(DOC_SPANS_TABLE).map_err(to_io_err)?;
            let mut meta = wtxn.open_table(META_TABLE).map_err(to_io_err)?;
            let existing_ver = meta
                .get(SCHEMA_VERSION_KEY)
                .map_err(to_io_err)?
                .map(|g| g.value());
            if let Some(ver) = existing_ver {
                if ver != SCHEMA_VERSION {
                    return Err(invalid_data(format!(
                        "unsupported redb span store schema_version: {ver}"
                    )));
                }
            } else {
                meta.insert(SCHEMA_VERSION_KEY, SCHEMA_VERSION)
                    .map_err(to_io_err)?;
                meta.insert(COMMIT_SEQ_KEY, 0).map_err(to_io_err)?;
            }
        }
        wtxn.commit().map_err(to_io_err)?;
        Ok(Self { db })
    }

    pub fn upsert_span(&self, tenant_id: &str, span: &RedbSpanPayload) -> io::Result<()> {
        let frame = encode_frame(span)?;
        let key = encode_pair(tenant_id, &span.span_id);
        let new_triple = encode_triple(tenant_id, &span.doc_id, &span.span_id);

        let wtxn = self.db.begin_write().map_err(to_io_err)?;
        {
            let mut spans_tbl = wtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
            let mut doc_tbl = wtxn.open_table(DOC_SPANS_TABLE).map_err(to_io_err)?;

            let prev_doc = spans_tbl
                .get(key.as_slice())
                .map_err(to_io_err)?
                .map(|g| read_doc_id_from_frame(g.value()))
                .transpose()?;
            if let Some(old_doc) = prev_doc {
                if old_doc != span.doc_id {
                    let old_triple = encode_triple(tenant_id, &old_doc, &span.span_id);
                    doc_tbl.remove(old_triple.as_slice()).map_err(to_io_err)?;
                }
            }
            spans_tbl
                .insert(key.as_slice(), frame.as_slice())
                .map_err(to_io_err)?;
            doc_tbl
                .insert(new_triple.as_slice(), ())
                .map_err(to_io_err)?;
        }
        bump_commit_seq(&wtxn)?;
        wtxn.commit().map_err(to_io_err)?;
        Ok(())
    }

    pub fn upsert_spans_batch(&self, items: &[(&str, RedbSpanPayload)]) -> io::Result<usize> {
        if items.is_empty() {
            return Ok(0);
        }
        struct EncodedBatchItem {
            key: Vec<u8>,
            frame: Vec<u8>,
            tenant_id: String,
            doc_id: String,
            span_id: String,
        }
        let mut encoded: Vec<EncodedBatchItem> = Vec::with_capacity(items.len());
        for (tenant_id, span) in items {
            let key = encode_pair(tenant_id, &span.span_id);
            let frame = encode_frame(span)?;
            encoded.push(EncodedBatchItem {
                key,
                frame,
                tenant_id: (*tenant_id).to_string(),
                doc_id: span.doc_id.clone(),
                span_id: span.span_id.clone(),
            });
        }

        let wtxn = self.db.begin_write().map_err(to_io_err)?;
        {
            let mut spans_tbl = wtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
            let mut doc_tbl = wtxn.open_table(DOC_SPANS_TABLE).map_err(to_io_err)?;
            for item in &encoded {
                let prev_doc = spans_tbl
                    .get(item.key.as_slice())
                    .map_err(to_io_err)?
                    .map(|g| read_doc_id_from_frame(g.value()))
                    .transpose()?;
                if let Some(old_doc) = prev_doc {
                    if old_doc != item.doc_id {
                        let old_triple = encode_triple(&item.tenant_id, &old_doc, &item.span_id);
                        doc_tbl.remove(old_triple.as_slice()).map_err(to_io_err)?;
                    }
                }
                let new_triple = encode_triple(&item.tenant_id, &item.doc_id, &item.span_id);
                spans_tbl
                    .insert(item.key.as_slice(), item.frame.as_slice())
                    .map_err(to_io_err)?;
                doc_tbl
                    .insert(new_triple.as_slice(), ())
                    .map_err(to_io_err)?;
            }
        }
        bump_commit_seq(&wtxn)?;
        wtxn.commit().map_err(to_io_err)?;
        Ok(encoded.len())
    }

    pub fn remove_span(&self, tenant_id: &str, span_id: &str) -> io::Result<bool> {
        let key = encode_pair(tenant_id, span_id);
        let wtxn = self.db.begin_write().map_err(to_io_err)?;
        let removed = {
            let mut spans_tbl = wtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
            let mut doc_tbl = wtxn.open_table(DOC_SPANS_TABLE).map_err(to_io_err)?;
            let prev = spans_tbl.remove(key.as_slice()).map_err(to_io_err)?;
            if let Some(guard) = prev {
                let doc_id = read_doc_id_from_frame(guard.value())?;
                let triple = encode_triple(tenant_id, &doc_id, span_id);
                doc_tbl.remove(triple.as_slice()).map_err(to_io_err)?;
                true
            } else {
                false
            }
        };
        if removed {
            bump_commit_seq(&wtxn)?;
        }
        wtxn.commit().map_err(to_io_err)?;
        Ok(removed)
    }

    pub fn remove_document(&self, tenant_id: &str, doc_id: &str) -> io::Result<usize> {
        let prefix = encode_doc_prefix(tenant_id, doc_id);
        let end = next_prefix(&prefix);

        let wtxn = self.db.begin_write().map_err(to_io_err)?;
        let removed = {
            let mut spans_tbl = wtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
            let mut doc_tbl = wtxn.open_table(DOC_SPANS_TABLE).map_err(to_io_err)?;
            let mut to_remove: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
            {
                let range = match end.as_deref() {
                    Some(end_bytes) => doc_tbl.range(prefix.as_slice()..end_bytes),
                    None => doc_tbl.range(prefix.as_slice()..),
                }
                .map_err(to_io_err)?;
                for item in range {
                    let (k, _) = item.map_err(to_io_err)?;
                    let kb = k.value();
                    if !kb.starts_with(&prefix) {
                        break;
                    }
                    let span_id_bytes = &kb[prefix.len()..];
                    let span_id = std::str::from_utf8(span_id_bytes)
                        .map_err(|_| invalid_data("redb doc index span_id not UTF-8"))?;
                    to_remove.push((kb.to_vec(), encode_pair(tenant_id, span_id)));
                }
            }
            let mut count = 0usize;
            for (triple, pair_key) in to_remove {
                doc_tbl.remove(triple.as_slice()).map_err(to_io_err)?;
                if spans_tbl
                    .remove(pair_key.as_slice())
                    .map_err(to_io_err)?
                    .is_some()
                {
                    count += 1;
                }
            }
            count
        };
        if removed > 0 {
            bump_commit_seq(&wtxn)?;
        }
        wtxn.commit().map_err(to_io_err)?;
        Ok(removed)
    }

    pub fn load_all_spans<F>(&self, mut cb: F) -> io::Result<usize>
    where
        F: FnMut(String, RedbSpanPayload),
    {
        let rtxn = self.db.begin_read().map_err(to_io_err)?;
        let table = rtxn.open_table(SPANS_TABLE).map_err(to_io_err)?;
        let mut count = 0usize;
        for entry in table.iter().map_err(to_io_err)? {
            let (k, v) = entry.map_err(to_io_err)?;
            let (tenant_id, span_id) = decode_pair(k.value())?;
            let payload = decode_frame(span_id, v.value())?;
            cb(tenant_id, payload);
            count += 1;
        }
        Ok(count)
    }

    pub fn compact(&mut self) -> io::Result<bool> {
        self.db.compact(CompactionMode::Balanced).map_err(to_io_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db_path(label: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hbllm_redb_{label}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("spans.redb")
    }

    fn sample_span(span_id: &str, doc_id: &str, ordinal: usize, text: &str) -> RedbSpanPayload {
        RedbSpanPayload {
            span_id: span_id.into(),
            doc_id: doc_id.into(),
            ordinal,
            text: text.into(),
            symbols: vec!["fn_alpha".into()],
            section_path: vec!["sec".into(), "sub".into()],
            dense_vec: vec![1.0_f32, 0.5_f32, -0.25_f32],
        }
    }

    #[test]
    fn test_redb_roundtrip_tenancy_move_and_compact() {
        let path = temp_db_path("roundtrip");
        let dir = path.parent().unwrap().to_path_buf();
        {
            let store = RedbSpanIndexStore::open(&path).unwrap();
            let s1 = sample_span("s1", "d1", 0, "hello redb world ".repeat(30).trim());
            let s2 = sample_span("s2", "d1", 1, "second entry");
            let sb = sample_span("s1", "d1", 0, "tenant b isolated");
            store.upsert_span("t1", &s1).unwrap();
            store
                .upsert_spans_batch(&[("t1", s2.clone()), ("t2", sb.clone())])
                .unwrap();

            // Move t1/s1 from d1 to d2; stale d1 index entry must be cleared.
            let s1_moved = sample_span("s1", "d2", 0, "moved payload");
            store.upsert_span("t1", &s1_moved).unwrap();

            // Removing d1 must remove only s2, NOT moved s1 and NOT t2/s1.
            assert_eq!(store.remove_document("t1", "d1").unwrap(), 1);
            assert!(!store.remove_span("t1", "missing").unwrap());
        }

        // Reopen and verify persistence & isolation
        let mut reopened = RedbSpanIndexStore::open(&path).unwrap();
        let mut loaded: Vec<(String, RedbSpanPayload)> = Vec::new();
        let count = reopened.load_all_spans(|t, p| loaded.push((t, p))).unwrap();
        assert_eq!(count, 2);
        assert!(loaded
            .iter()
            .any(|(t, p)| t == "t1" && p.span_id == "s1" && p.doc_id == "d2"));
        assert!(loaded
            .iter()
            .any(|(t, p)| t == "t2" && p.span_id == "s1" && p.text == "tenant b isolated"));

        let _ = reopened.compact().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_redb_frame_tamper_rejected() {
        let s = sample_span("s1", "d1", 0, "integrity check payload");
        let mut frame = encode_frame(&s).unwrap();
        let last = frame.len() - 1;
        frame[last] ^= 0xFF;
        assert!(decode_frame("s1".into(), &frame).is_err());

        // Bad magic
        frame[0] = b'X';
        assert!(decode_frame("s1".into(), &frame).is_err());
    }
}
