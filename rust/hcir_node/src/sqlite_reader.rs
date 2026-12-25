//! Zero-dependency, `#![forbid(unsafe_code)]`, pure-Rust SQLite format-3 + WAL reader
//! for offline `G09` legacy database inspection and migration (zero Python, zero C `libsqlite3`).
//!
//! Supports:
//! - SQLite format-3 header validation (UTF-8 encoding, page size 512..=65536, reserved space).
//! - WAL (`<db>-wal`) frame overlay with header/frame checksums, salt matching, and
//!   commit-boundary filtering (`db_size_after_commit != 0` — uncommitted frames ignored).
//! - Table B-tree traversal (interior `0x05`, leaf `0x0D`) with cycle detection and page caps.
//! - Overflow page chaining, varints, and all standard record serial types.
//! - `sqlite_schema` table discovery and `CREATE TABLE` column name extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
const WAL_MAGIC_LE: u32 = 0x377f_0682;
const WAL_MAGIC_BE: u32 = 0x377f_0683;
const MAX_OVERFLOW_PAGES: usize = 16_384;
const MAX_BTREE_PAGES_VISITED: usize = 131_072;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum SqliteValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl SqliteValue {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            SqliteValue::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn to_lossless_string(&self) -> String {
        match self {
            SqliteValue::Null => String::new(),
            SqliteValue::Integer(v) => v.to_string(),
            SqliteValue::Real(v) => format!("{v}"),
            SqliteValue::Text(s) => s.clone(),
            SqliteValue::Blob(b) => blake3::hash(b).to_hex().to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SqliteRow {
    pub rowid: i64,
    pub values: BTreeMap<String, SqliteValue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SqliteTableDump {
    pub name: String,
    pub rootpage: u32,
    pub columns: Vec<String>,
    pub rows: Vec<SqliteRow>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SqliteDatabaseSnapshot {
    pub page_size: usize,
    pub committed_wal_frames: usize,
    pub ignored_uncommitted_wal_frames: usize,
    pub tables: Vec<SqliteTableDump>,
}

/// Pure-Rust SQLite format-3 reader with committed-only WAL overlay.
pub struct SqliteReader {
    db_bytes: Vec<u8>,
    page_size: usize,
    usable_size: usize,
    db_pages: u32,
    wal_overlay: BTreeMap<u32, Vec<u8>>,
    pub committed_wal_frames: usize,
    pub ignored_uncommitted_wal_frames: usize,
}

impl SqliteReader {
    /// Open a SQLite database file and overlay only committed frames from `<path>-wal` if present.
    pub fn open(path: &Path) -> Result<Self, String> {
        let db_bytes = fs::read(path).map_err(|e| format!("read sqlite {path:?}: {e}"))?;
        if db_bytes.len() < 100 || &db_bytes[..16] != SQLITE_MAGIC {
            return Err(format!("{path:?} is not a valid SQLite format 3 database"));
        }
        let raw_ps = u16::from_be_bytes([db_bytes[16], db_bytes[17]]);
        let page_size = if raw_ps == 1 { 65_536 } else { raw_ps as usize };
        if !page_size.is_power_of_two() || !(512..=65_536).contains(&page_size) {
            return Err(format!("invalid sqlite page size: {page_size}"));
        }
        let reserved = db_bytes[20] as usize;
        if reserved >= page_size.saturating_sub(35) {
            return Err(format!("invalid sqlite reserved space: {reserved}"));
        }
        let usable_size = page_size - reserved;
        let encoding = u32::from_be_bytes([db_bytes[56], db_bytes[57], db_bytes[58], db_bytes[59]]);
        if encoding != 1 && encoding != 0 {
            return Err(format!(
                "unsupported sqlite text encoding {encoding} (UTF-8 required)"
            ));
        }
        let header_pages =
            u32::from_be_bytes([db_bytes[28], db_bytes[29], db_bytes[30], db_bytes[31]]);
        let file_pages = (db_bytes.len() / page_size) as u32;
        let db_pages = if header_pages > 0 {
            header_pages.min(file_pages.max(header_pages))
        } else {
            file_pages
        };

        let mut reader = Self {
            db_bytes,
            page_size,
            usable_size,
            db_pages,
            wal_overlay: BTreeMap::new(),
            committed_wal_frames: 0,
            ignored_uncommitted_wal_frames: 0,
        };

        let mut wal_os = path.as_os_str().to_os_string();
        wal_os.push("-wal");
        let wal_path = Path::new(&wal_os);
        if wal_path.exists() {
            let wal_bytes =
                fs::read(wal_path).map_err(|e| format!("read wal {wal_path:?}: {e}"))?;
            reader.apply_wal(&wal_bytes)?;
        }
        Ok(reader)
    }

    fn apply_wal(&mut self, wal: &[u8]) -> Result<(), String> {
        if wal.len() < 32 {
            return Ok(());
        }
        let magic = read_u32_be(&wal[0..4]);
        let big_endian_cksum = match magic {
            WAL_MAGIC_LE => false,
            WAL_MAGIC_BE => true,
            _ => return Ok(()),
        };
        let wal_ps = read_u32_be(&wal[8..12]) as usize;
        if wal_ps != self.page_size {
            return Err(format!(
                "WAL page size {wal_ps} does not match DB page size {}",
                self.page_size
            ));
        }
        let salt1 = read_u32_be(&wal[16..20]);
        let salt2 = read_u32_be(&wal[20..24]);
        let hdr_c1 = read_u32_be(&wal[24..28]);
        let hdr_c2 = read_u32_be(&wal[28..32]);
        let (mut s1, mut s2) = wal_checksum(&wal[0..24], 0, 0, big_endian_cksum);
        if s1 != hdr_c1 || s2 != hdr_c2 {
            return Ok(());
        }

        let frame_stride = 24 + self.page_size;
        let mut offset = 32usize;
        let mut pending: Vec<(u32, Vec<u8>)> = Vec::new();
        while offset + frame_stride <= wal.len() {
            let hdr = &wal[offset..offset + 24];
            let page = &wal[offset + 24..offset + frame_stride];
            let page_no = read_u32_be(&hdr[0..4]);
            let db_size_after = read_u32_be(&hdr[4..8]);
            let f_salt1 = read_u32_be(&hdr[8..12]);
            let f_salt2 = read_u32_be(&hdr[12..16]);
            let f_c1 = read_u32_be(&hdr[16..20]);
            let f_c2 = read_u32_be(&hdr[20..24]);
            if f_salt1 != salt1 || f_salt2 != salt2 || page_no == 0 {
                break;
            }
            let (ns1, ns2) = wal_checksum(&hdr[0..8], s1, s2, big_endian_cksum);
            let (ns1, ns2) = wal_checksum(page, ns1, ns2, big_endian_cksum);
            if ns1 != f_c1 || ns2 != f_c2 {
                break;
            }
            s1 = ns1;
            s2 = ns2;
            pending.push((page_no, page.to_vec()));
            if db_size_after != 0 {
                self.committed_wal_frames += pending.len();
                for (pno, bytes) in pending.drain(..) {
                    self.wal_overlay.insert(pno, bytes);
                }
                self.db_pages = db_size_after;
            }
            offset += frame_stride;
        }
        self.ignored_uncommitted_wal_frames = pending.len();
        Ok(())
    }

    fn read_page(&self, page_no: u32) -> Result<&[u8], String> {
        if page_no == 0 {
            return Err("sqlite page number 0 is invalid".to_string());
        }
        if let Some(p) = self.wal_overlay.get(&page_no) {
            return Ok(p.as_slice());
        }
        let start = (page_no as usize - 1)
            .checked_mul(self.page_size)
            .ok_or_else(|| "sqlite page offset overflow".to_string())?;
        let end = start
            .checked_add(self.page_size)
            .ok_or_else(|| "sqlite page end overflow".to_string())?;
        if end > self.db_bytes.len() {
            return Err(format!("sqlite page {page_no} out of range"));
        }
        Ok(&self.db_bytes[start..end])
    }

    /// Read all user tables and their committed rows from `sqlite_schema` (rootpage 1).
    pub fn read_all_tables(&self) -> Result<SqliteDatabaseSnapshot, String> {
        let schema_rows = self.scan_table_btree(1)?;
        let mut tables = Vec::new();
        for (_rowid, cols) in schema_rows {
            if cols.len() < 5 {
                continue;
            }
            let obj_type = cols[0].as_text().unwrap_or("");
            let name = cols[1].as_text().unwrap_or("");
            if obj_type != "table" || name.starts_with("sqlite_") {
                continue;
            }
            let rootpage = match cols[3] {
                SqliteValue::Integer(v) if v > 0 && v <= u32::MAX as i64 => v as u32,
                _ => continue,
            };
            let create_sql = cols[4].as_text().unwrap_or("");
            let col_names = parse_create_table_columns(create_sql);
            let raw_rows = self.scan_table_btree(rootpage)?;
            let mut rows = Vec::with_capacity(raw_rows.len());
            for (rowid, vals) in raw_rows {
                let mut map = BTreeMap::new();
                for (i, v) in vals.into_iter().enumerate() {
                    let key = col_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("col_{i}"));
                    map.insert(key, v);
                }
                rows.push(SqliteRow { rowid, values: map });
            }
            tables.push(SqliteTableDump {
                name: name.to_string(),
                rootpage,
                columns: col_names,
                rows,
            });
        }
        Ok(SqliteDatabaseSnapshot {
            page_size: self.page_size,
            committed_wal_frames: self.committed_wal_frames,
            ignored_uncommitted_wal_frames: self.ignored_uncommitted_wal_frames,
            tables,
        })
    }

    fn scan_table_btree(&self, rootpage: u32) -> Result<Vec<(i64, Vec<SqliteValue>)>, String> {
        let mut visited = BTreeSet::new();
        let mut rows = Vec::new();
        self.visit_table_page(rootpage, &mut visited, &mut rows)?;
        Ok(rows)
    }

    fn visit_table_page(
        &self,
        page_no: u32,
        visited: &mut BTreeSet<u32>,
        out: &mut Vec<(i64, Vec<SqliteValue>)>,
    ) -> Result<(), String> {
        if !visited.insert(page_no) {
            return Err(format!("cycle detected in sqlite B-tree at page {page_no}"));
        }
        if visited.len() > MAX_BTREE_PAGES_VISITED || (self.db_pages > 0 && page_no > self.db_pages)
        {
            return Err(format!(
                "sqlite B-tree page limit/bounds exceeded at {page_no}"
            ));
        }
        let page = self.read_page(page_no)?;
        let hdr_off = if page_no == 1 { 100 } else { 0 };
        if hdr_off + 8 > page.len() {
            return Err(format!("truncated B-tree header on page {page_no}"));
        }
        let page_type = page[hdr_off];
        let cell_count = u16::from_be_bytes([page[hdr_off + 3], page[hdr_off + 4]]) as usize;
        match page_type {
            0x05 => {
                // Interior table B-tree page
                if hdr_off + 12 > page.len() {
                    return Err("truncated interior table header".to_string());
                }
                let right_child = read_u32_be(&page[hdr_off + 8..hdr_off + 12]);
                let ptr_start = hdr_off + 12;
                for i in 0..cell_count {
                    let po = ptr_start + i * 2;
                    if po + 2 > page.len() {
                        return Err("truncated cell pointer array".to_string());
                    }
                    let cell_off = u16::from_be_bytes([page[po], page[po + 1]]) as usize;
                    if cell_off + 4 > page.len() {
                        return Err("truncated interior table cell".to_string());
                    }
                    let left_child = read_u32_be(&page[cell_off..cell_off + 4]);
                    self.visit_table_page(left_child, visited, out)?;
                }
                self.visit_table_page(right_child, visited, out)?;
            }
            0x0D => {
                // Leaf table B-tree page
                let ptr_start = hdr_off + 8;
                for i in 0..cell_count {
                    let po = ptr_start + i * 2;
                    if po + 2 > page.len() {
                        return Err("truncated cell pointer array".to_string());
                    }
                    let mut cur = u16::from_be_bytes([page[po], page[po + 1]]) as usize;
                    let (payload_len_u, n1) = read_varint(&page[cur..])?;
                    cur += n1;
                    let (rowid_u, n2) = read_varint(&page[cur..])?;
                    cur += n2;
                    let payload = self.read_cell_payload(page, cur, payload_len_u as usize)?;
                    let values = decode_record(&payload)?;
                    out.push((rowid_u as i64, values));
                }
            }
            other => {
                return Err(format!(
                    "unexpected sqlite table B-tree page type 0x{other:02x} on page {page_no}"
                ));
            }
        }
        Ok(())
    }

    fn read_cell_payload(
        &self,
        page: &[u8],
        start: usize,
        payload_len: usize,
    ) -> Result<Vec<u8>, String> {
        let u = self.usable_size;
        let max_local = u - 35;
        if payload_len <= max_local {
            let end = start
                .checked_add(payload_len)
                .ok_or_else(|| "payload length overflow".to_string())?;
            if end > page.len() {
                return Err("truncated local sqlite cell payload".to_string());
            }
            return Ok(page[start..end].to_vec());
        }
        let min_local = ((u - 12) * 32 / 255) - 23;
        let mut local = min_local + (payload_len - min_local) % (u - 4);
        if local > max_local {
            local = min_local;
        }
        if start + local + 4 > page.len() {
            return Err("truncated overflow pointer in sqlite cell".to_string());
        }
        let mut out = Vec::with_capacity(payload_len);
        out.extend_from_slice(&page[start..start + local]);
        let mut next_ovf = read_u32_be(&page[start + local..start + local + 4]);
        let mut hops = 0usize;
        let mut seen = BTreeSet::new();
        while out.len() < payload_len && next_ovf != 0 {
            if !seen.insert(next_ovf) || hops >= MAX_OVERFLOW_PAGES {
                return Err("overflow page cycle or limit exceeded".to_string());
            }
            hops += 1;
            let ovf_page = self.read_page(next_ovf)?;
            let take = (payload_len - out.len()).min(u - 4);
            if 4 + take > ovf_page.len() {
                return Err("truncated sqlite overflow page".to_string());
            }
            out.extend_from_slice(&ovf_page[4..4 + take]);
            next_ovf = read_u32_be(&ovf_page[0..4]);
        }
        if out.len() != payload_len {
            return Err("incomplete sqlite overflow chain".to_string());
        }
        Ok(out)
    }
}

fn read_u32_be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn wal_checksum(data: &[u8], mut s1: u32, mut s2: u32, big_endian: bool) -> (u32, u32) {
    let mut i = 0usize;
    while i + 8 <= data.len() {
        let w0 = if big_endian {
            u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
        } else {
            u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]])
        };
        let w1 = if big_endian {
            u32::from_be_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]])
        } else {
            u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]])
        };
        s1 = s1.wrapping_add(w0).wrapping_add(s2);
        s2 = s2.wrapping_add(w1).wrapping_add(s1);
        i += 8;
    }
    (s1, s2)
}

fn read_varint(buf: &[u8]) -> Result<(u64, usize), String> {
    let mut val = 0u64;
    for (i, &byte) in buf.iter().take(9).enumerate() {
        if i == 8 {
            val = (val << 8) | u64::from(byte);
            return Ok((val, 9));
        }
        val = (val << 7) | u64::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            return Ok((val, i + 1));
        }
    }
    Err("truncated sqlite varint".to_string())
}

fn decode_record(payload: &[u8]) -> Result<Vec<SqliteValue>, String> {
    let (hdr_len_u, mut hdr_pos) = read_varint(payload)?;
    let hdr_len = hdr_len_u as usize;
    if hdr_len > payload.len() || hdr_pos > hdr_len {
        return Err("invalid sqlite record header length".to_string());
    }
    let mut serial_types = Vec::new();
    while hdr_pos < hdr_len {
        let (st, n) = read_varint(&payload[hdr_pos..hdr_len])?;
        serial_types.push(st);
        hdr_pos += n;
    }
    let mut pos = hdr_len;
    let mut values = Vec::with_capacity(serial_types.len());
    for st in serial_types {
        match st {
            0 => values.push(SqliteValue::Null),
            1 => {
                take_bytes(payload, &mut pos, 1)
                    .map(|b| values.push(SqliteValue::Integer(b[0] as i8 as i64)))?;
            }
            2 => {
                let b = take_bytes(payload, &mut pos, 2)?;
                values.push(SqliteValue::Integer(i16::from_be_bytes([b[0], b[1]]) as i64));
            }
            3 => {
                let b = take_bytes(payload, &mut pos, 3)?;
                let mut v = ((b[0] as i32) << 16) | ((b[1] as i32) << 8) | (b[2] as i32);
                if (v & 0x0080_0000) != 0 {
                    v |= !0x00FF_FFFF;
                }
                values.push(SqliteValue::Integer(v as i64));
            }
            4 => {
                let b = take_bytes(payload, &mut pos, 4)?;
                values.push(SqliteValue::Integer(
                    i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64,
                ));
            }
            5 => {
                let b = take_bytes(payload, &mut pos, 6)?;
                let mut v = ((b[0] as i64) << 40)
                    | ((b[1] as i64) << 32)
                    | ((b[2] as i64) << 24)
                    | ((b[3] as i64) << 16)
                    | ((b[4] as i64) << 8)
                    | (b[5] as i64);
                if (v & 0x0000_8000_0000_0000) != 0 {
                    v |= !0x0000_FFFF_FFFF_FFFF;
                }
                values.push(SqliteValue::Integer(v));
            }
            6 => {
                let b = take_bytes(payload, &mut pos, 8)?;
                values.push(SqliteValue::Integer(i64::from_be_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ])));
            }
            7 => {
                let b = take_bytes(payload, &mut pos, 8)?;
                values.push(SqliteValue::Real(f64::from_be_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ])));
            }
            8 => values.push(SqliteValue::Integer(0)),
            9 => values.push(SqliteValue::Integer(1)),
            10 | 11 => return Err(format!("reserved sqlite serial type {st}")),
            n if n >= 12 && n.is_multiple_of(2) => {
                let len = ((n - 12) / 2) as usize;
                let b = take_bytes(payload, &mut pos, len)?;
                values.push(SqliteValue::Blob(b.to_vec()));
            }
            n => {
                let len = ((n - 13) / 2) as usize;
                let b = take_bytes(payload, &mut pos, len)?;
                let txt = String::from_utf8(b.to_vec())
                    .map_err(|e| format!("invalid UTF-8 sqlite text: {e}"))?;
                values.push(SqliteValue::Text(txt));
            }
        }
    }
    Ok(values)
}

fn take_bytes<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], String> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| "sqlite record offset overflow".to_string())?;
    if end > buf.len() {
        return Err("truncated sqlite record payload".to_string());
    }
    let slice = &buf[*pos..end];
    *pos = end;
    Ok(slice)
}

/// Extract column names from a `CREATE TABLE ... (...)` DDL string.
pub fn parse_create_table_columns(sql: &str) -> Vec<String> {
    let Some(open) = sql.find('(') else {
        return Vec::new();
    };
    let Some(close) = sql.rfind(')') else {
        return Vec::new();
    };
    if close <= open {
        return Vec::new();
    }
    let body = &sql[open + 1..close];
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut in_quote: Option<char> = None;
    for (i, ch) in body.char_indices() {
        match in_quote {
            Some(q) if ch == q => in_quote = None,
            Some(_) => {}
            None => match ch {
                '\'' | '"' | '`' => in_quote = Some(ch),
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    parts.push(body[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            },
        }
    }
    let tail = body[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }

    let mut cols = Vec::new();
    for part in parts {
        let upper = part.to_ascii_uppercase();
        if upper.starts_with("PRIMARY ")
            || upper.starts_with("UNIQUE ")
            || upper.starts_with("UNIQUE(")
            || upper.starts_with("FOREIGN ")
            || upper.starts_with("CHECK ")
            || upper.starts_with("CHECK(")
            || upper.starts_with("CONSTRAINT ")
        {
            continue;
        }
        let first_tok = if let Some(rest) = part.strip_prefix('"') {
            rest.split('"').next().unwrap_or("")
        } else if let Some(rest) = part.strip_prefix('[') {
            rest.split(']').next().unwrap_or("")
        } else if let Some(rest) = part.strip_prefix('`') {
            rest.split('`').next().unwrap_or("")
        } else {
            part.split_whitespace().next().unwrap_or("")
        };
        if !first_tok.is_empty() {
            cols.push(first_tok.to_string());
        }
    }
    cols
}
