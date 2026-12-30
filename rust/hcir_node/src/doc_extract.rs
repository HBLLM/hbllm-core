//! Bounded pure-Rust multipart & document format extractor (`W02`, M5).
//!
//! Supported formats (pure safe Rust, `flate2` `miniz_oxide` backend already in `Cargo.lock`):
//! - `.txt`, `.md`, `.markdown`: UTF-8 text with heading extraction & offsets.
//! - `.csv`, `.tsv`: deterministic Markdown pipe tables.
//! - `.html`, `.htm`: strips `<script>`/`<style>`/`<noscript>`/`<nav>`/`<header>`/`<footer>`,
//!   preserves `h1`–`h6` headings & `<table>` rows as Markdown pipe tables.
//! - `.pdf`: extracts uncompressed literal text streams (`BT ... ET`) and bounded
//!   `/FlateDecode` compressed streams (`zlib` / raw deflate); rejects encrypted or
//!   corrupt/bomb PDFs explicitly (never publishes garbled or fake output).
//! - `.docx`: bounded pure-Rust ZIP reader extracting `word/document.xml` headings & paragraphs.
//! - `.xlsx`: bounded pure-Rust ZIP reader extracting `xl/sharedStrings.xml` and
//!   `xl/worksheets/sheet*.xml` as Markdown pipe tables.
//! - `.epub`: bounded pure-Rust ZIP reader extracting `.xhtml`/`.html`/`.htm` chapters
//!   (respecting OPF spine order when present).

use std::collections::BTreeMap;
use std::io::Read;

use flate2::read::{DeflateDecoder, ZlibDecoder};
use hbllm_hcir_codec::lower_to_meaning_ir;
use serde::{Deserialize, Serialize};

pub const MAX_UPLOAD_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_TABLE_ROWS: usize = 2000;
pub const MAX_ZIP_ENTRIES: usize = 512;
pub const MAX_DECOMPRESSED_ENTRY_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_TOTAL_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_COMPRESSION_RATIO: usize = 100;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HeadingSpan {
    pub level: u8,
    pub text: String,
    pub byte_offset: usize,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExtractedDoc {
    pub doc_id: String,
    pub source_format: String,
    pub source_filename: String,
    pub source_digest: String,
    pub language_tag: String,
    pub markdown_text: String,
    pub spans: Vec<String>,
    pub headings: Vec<HeadingSpan>,
    pub page_count: usize,
    pub byte_len: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DocExtractError {
    InvalidInput(String),
    UnavailableProvider(String),
}

impl DocExtractError {
    pub fn http_status(&self) -> (u16, &'static str) {
        match self {
            Self::InvalidInput(_) => (400, "Bad Request"),
            Self::UnavailableProvider(_) => (501, "Not Implemented"),
        }
    }

    pub fn message(&self) -> &str {
        match self {
            Self::InvalidInput(m) | Self::UnavailableProvider(m) => m,
        }
    }
}

/// Minimal bounded `multipart/form-data` parser returning text fields & uploaded file bytes.
pub struct MultipartPayload {
    pub fields: BTreeMap<String, String>,
    pub file_name: Option<String>,
    pub file_content_type: Option<String>,
    pub file_bytes: Option<Vec<u8>>,
}

pub fn parse_multipart(
    content_type: &str,
    body: &[u8],
) -> Result<MultipartPayload, DocExtractError> {
    if body.len() > MAX_UPLOAD_BYTES {
        return Err(DocExtractError::InvalidInput(format!(
            "upload exceeds {MAX_UPLOAD_BYTES} byte limit"
        )));
    }
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|p| p.strip_prefix("boundary="))
        .map(|b| b.trim_matches('"'))
        .filter(|b| !b.is_empty())
        .ok_or_else(|| DocExtractError::InvalidInput("missing multipart boundary".into()))?;
    let delim = format!("--{boundary}").into_bytes();

    let mut fields = BTreeMap::new();
    let mut file_name = None;
    let mut file_content_type = None;
    let mut file_bytes = None;

    let mut cursor = 0usize;
    while let Some(pos) = find_subslice(&body[cursor..], &delim) {
        let part_start = cursor + pos + delim.len();
        if body[part_start..].starts_with(b"--") {
            break;
        }
        let part_start = if body[part_start..].starts_with(b"\r\n") {
            part_start + 2
        } else if body[part_start..].starts_with(b"\n") {
            part_start + 1
        } else {
            return Err(DocExtractError::InvalidInput(
                "malformed multipart delimiter".into(),
            ));
        };
        let next_pos = find_subslice(&body[part_start..], &delim)
            .ok_or_else(|| DocExtractError::InvalidInput("unterminated multipart body".into()))?;
        let mut part = &body[part_start..part_start + next_pos];
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        } else if part.ends_with(b"\n") {
            part = &part[..part.len() - 1];
        }
        let hdr_end = find_subslice(part, b"\r\n\r\n")
            .map(|i| (i, 4))
            .or_else(|| find_subslice(part, b"\n\n").map(|i| (i, 2)))
            .ok_or_else(|| DocExtractError::InvalidInput("missing multipart part header".into()))?;
        let hdr_txt = std::str::from_utf8(&part[..hdr_end.0])
            .map_err(|_| DocExtractError::InvalidInput("invalid UTF-8 multipart headers".into()))?;
        let content = &part[hdr_end.0 + hdr_end.1..];

        let mut name = None;
        let mut fname = None;
        let mut ctype = None;
        for line in hdr_txt.lines() {
            let lower = line.to_ascii_lowercase();
            if lower.starts_with("content-disposition:") {
                for seg in line.split(';').map(str::trim) {
                    if let Some(v) = seg.strip_prefix("name=") {
                        name = Some(v.trim_matches('"').to_string());
                    } else if let Some(v) = seg.strip_prefix("filename=") {
                        fname = Some(v.trim_matches('"').to_string());
                    }
                }
            } else if lower.starts_with("content-type:") {
                ctype = line.split_once(':').map(|(_, v)| v.trim().to_string());
            }
        }
        if let Some(fn_str) = fname {
            file_name = Some(fn_str);
            file_content_type = ctype;
            file_bytes = Some(content.to_vec());
        } else if let Some(field_name) = name {
            let val = std::str::from_utf8(content)
                .map_err(|_| DocExtractError::InvalidInput("invalid UTF-8 form field".into()))?;
            fields.insert(field_name, val.to_string());
        }
        cursor = part_start + next_pos;
    }

    Ok(MultipartPayload {
        fields,
        file_name,
        file_content_type,
        file_bytes,
    })
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn detect_format(filename: &str, content_type: &str) -> String {
    let lower_name = filename.to_ascii_lowercase();
    for ext in [
        ".markdown",
        ".md",
        ".txt",
        ".html",
        ".htm",
        ".csv",
        ".tsv",
        ".docx",
        ".xlsx",
        ".epub",
        ".pdf",
    ] {
        if lower_name.ends_with(ext) {
            return ext.to_string();
        }
    }
    let ct = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match ct.as_str() {
        "text/markdown" | "text/x-markdown" => ".md".into(),
        "text/html" | "application/xhtml+xml" => ".html".into(),
        "text/csv" => ".csv".into(),
        "text/tab-separated-values" => ".tsv".into(),
        "application/pdf" => ".pdf".into(),
        "application/epub+zip" => ".epub".into(),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => ".docx".into(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => ".xlsx".into(),
        _ => ".txt".into(),
    }
}

/// Extract normalized structured text, headings, language tag, and BLAKE3 digest.
pub fn extract_document_bytes(
    doc_id: &str,
    raw: &[u8],
    filename: &str,
    content_type: &str,
) -> Result<ExtractedDoc, DocExtractError> {
    if doc_id.trim().is_empty() {
        return Err(DocExtractError::InvalidInput("doc_id required".into()));
    }
    if raw.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "empty document payload".into(),
        ));
    }
    if raw.len() > MAX_UPLOAD_BYTES {
        return Err(DocExtractError::InvalidInput(format!(
            "document exceeds {MAX_UPLOAD_BYTES} byte limit"
        )));
    }
    let source_digest = blake3::hash(raw).to_hex().to_string();
    let fmt = detect_format(filename, content_type);

    let (markdown_text, page_count) = match fmt.as_str() {
        ".docx" => extract_docx(raw)?,
        ".xlsx" => extract_xlsx(raw)?,
        ".epub" => extract_epub(raw)?,
        ".pdf" => extract_pdf(raw)?,
        ".html" | ".htm" => {
            let txt = std::str::from_utf8(raw)
                .map_err(|_| DocExtractError::InvalidInput("HTML must be valid UTF-8".into()))?;
            (extract_html_to_markdown(txt), 1)
        }
        ".csv" => {
            let txt = std::str::from_utf8(raw)
                .map_err(|_| DocExtractError::InvalidInput("CSV must be valid UTF-8".into()))?;
            (delimited_to_pipe_table(txt, ',')?, 1)
        }
        ".tsv" => {
            let txt = std::str::from_utf8(raw)
                .map_err(|_| DocExtractError::InvalidInput("TSV must be valid UTF-8".into()))?;
            (delimited_to_pipe_table(txt, '\t')?, 1)
        }
        _ => {
            let txt = std::str::from_utf8(raw).map_err(|_| {
                DocExtractError::InvalidInput("text document must be valid UTF-8".into())
            })?;
            (txt.to_string(), 1)
        }
    };

    if markdown_text.trim().is_empty() {
        return Err(DocExtractError::InvalidInput(
            "document contained no extractable text".into(),
        ));
    }

    let mut headings = Vec::new();
    let mut offset = 0usize;
    for line in markdown_text.split('\n') {
        let trimmed = line.trim();
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            headings.push(HeadingSpan {
                level: hashes as u8,
                text: trimmed[hashes + 1..].trim().to_string(),
                byte_offset: offset,
            });
        }
        offset += line.len() + 1;
    }

    let ir = lower_to_meaning_ir(&markdown_text, None);
    let spans: Vec<String> = markdown_text
        .split("\n\n")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let spans = if spans.is_empty() {
        vec![markdown_text.clone()]
    } else {
        spans
    };

    Ok(ExtractedDoc {
        doc_id: doc_id.to_string(),
        source_format: fmt,
        source_filename: filename.to_string(),
        source_digest,
        language_tag: ir.language_tag,
        markdown_text,
        spans,
        headings,
        page_count,
        byte_len: raw.len(),
    })
}

fn delimited_to_pipe_table(input: &str, delim: char) -> Result<String, DocExtractError> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in input.lines() {
        if rows.len() >= MAX_TABLE_ROWS {
            return Err(DocExtractError::InvalidInput(format!(
                "table exceeds {MAX_TABLE_ROWS} row limit"
            )));
        }
        if line.trim().is_empty() {
            continue;
        }
        let cells: Vec<String> = line
            .split(delim)
            .map(|c| c.trim().trim_matches('"').replace('|', "/"))
            .collect();
        if cells.iter().any(|c| !c.is_empty()) {
            rows.push(cells);
        }
    }
    if rows.is_empty() {
        return Ok(String::new());
    }
    let width = rows.iter().map(Vec::len).max().unwrap_or(1);
    let mut out = Vec::with_capacity(rows.len() + 1);
    for (i, mut row) in rows.into_iter().enumerate() {
        row.resize(width, String::new());
        out.push(format!("| {} |", row.join(" | ")));
        if i == 0 {
            let sep = vec!["---"; width].join(" | ");
            out.push(format!("| {sep} |"));
        }
    }
    Ok(out.join("\n"))
}

fn extract_html_to_markdown(html: &str) -> String {
    let mut out = String::new();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let mut skip_depth = 0usize;
    let mut table_row: Vec<String> = Vec::new();
    let mut in_cell = false;
    let mut cell_buf = String::new();
    let mut table_rows: Vec<Vec<String>> = Vec::new();

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(rel_end) = bytes[i..].iter().position(|&b| b == b'>') else {
                break;
            };
            let raw_tag = &html[i + 1..i + rel_end];
            i += rel_end + 1;
            let trimmed = raw_tag.trim();
            if trimmed.starts_with('!') || trimmed.starts_with('?') {
                continue;
            }
            let closing = trimmed.starts_with('/');
            let name_part = trimmed
                .trim_start_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or("");
            let tag = name_part.trim_end_matches('/').to_ascii_lowercase();
            match tag.as_str() {
                "script" | "style" | "noscript" | "nav" | "header" | "footer" | "svg" => {
                    if closing {
                        skip_depth = skip_depth.saturating_sub(1);
                    } else if !trimmed.ends_with('/') {
                        skip_depth += 1;
                    }
                }
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" if skip_depth == 0 => {
                    let lvl = tag[1..].parse::<usize>().unwrap_or(1);
                    if !closing {
                        if !out.is_empty() && !out.ends_with("\n\n") {
                            out.push_str("\n\n");
                        }
                        out.push_str(&"#".repeat(lvl));
                        out.push(' ');
                    } else {
                        out.push_str("\n\n");
                    }
                }
                "p" | "div" | "br" | "li" if skip_depth == 0 => {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push_str("\n\n");
                    }
                }
                "tr" if skip_depth == 0 => {
                    if closing && !table_row.is_empty() {
                        table_rows.push(std::mem::take(&mut table_row));
                    } else {
                        table_row.clear();
                    }
                }
                "td" | "th" if skip_depth == 0 => {
                    if closing && in_cell {
                        table_row.push(cell_buf.trim().replace('|', "/"));
                        cell_buf.clear();
                        in_cell = false;
                    } else if !closing {
                        cell_buf.clear();
                        in_cell = true;
                    }
                }
                "table" if skip_depth == 0 && closing && !table_rows.is_empty() => {
                    let width = table_rows.iter().map(Vec::len).max().unwrap_or(1);
                    if !out.is_empty() && !out.ends_with("\n\n") {
                        out.push_str("\n\n");
                    }
                    for (r_idx, mut r) in std::mem::take(&mut table_rows).into_iter().enumerate() {
                        r.resize(width, String::new());
                        out.push_str(&format!("| {} |\n", r.join(" | ")));
                        if r_idx == 0 {
                            let sep = vec!["---"; width].join(" | ");
                            out.push_str(&format!("| {sep} |\n"));
                        }
                    }
                    out.push('\n');
                }
                _ => {}
            }
        } else {
            let next_lt = bytes[i..]
                .iter()
                .position(|&b| b == b'<')
                .unwrap_or(bytes.len() - i);
            if skip_depth == 0 {
                let decoded = decode_html_entities(&html[i..i + next_lt]);
                let collapsed = collapse_ws(&decoded);
                if !collapsed.is_empty() {
                    if in_cell {
                        if !cell_buf.is_empty() {
                            cell_buf.push(' ');
                        }
                        cell_buf.push_str(&collapsed);
                    } else {
                        if !out.is_empty() && !out.ends_with(['\n', ' ']) {
                            out.push(' ');
                        }
                        out.push_str(&collapsed);
                    }
                }
            }
            i += next_lt;
        }
    }
    out.trim().to_string()
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn read_bounded_deflate(
    input: &[u8],
    use_zlib: bool,
    max_out: usize,
    label: &str,
) -> Result<Vec<u8>, DocExtractError> {
    let cap = max_out.saturating_add(1) as u64;
    let mut out = Vec::new();
    let res = if use_zlib {
        ZlibDecoder::new(input).take(cap).read_to_end(&mut out)
    } else {
        DeflateDecoder::new(input).take(cap).read_to_end(&mut out)
    };
    res.map_err(|e| DocExtractError::InvalidInput(format!("corrupt {label} deflate stream: {e}")))?;
    if out.len() > max_out {
        return Err(DocExtractError::InvalidInput(format!(
            "{label} decompressed size exceeds {max_out} byte bomb limit"
        )));
    }
    let ratio_limit = input.len().max(1).saturating_mul(MAX_COMPRESSION_RATIO);
    if out.len() > 64 * 1024 && out.len() > ratio_limit {
        return Err(DocExtractError::InvalidInput(format!(
            "{label} compression ratio exceeds {MAX_COMPRESSION_RATIO}x bomb limit"
        )));
    }
    Ok(out)
}

fn extract_pdf_text_blocks(chunk: &[u8], blocks: &mut Vec<String>) {
    let mut pos = 0usize;
    while let Some(bt_rel) = find_subslice(&chunk[pos..], b"BT") {
        let bt_start = pos + bt_rel + 2;
        let Some(et_rel) = find_subslice(&chunk[bt_start..], b"ET") else {
            break;
        };
        let seg = &chunk[bt_start..bt_start + et_rel];
        let mut i = 0usize;
        while i < seg.len() {
            if seg[i] == b'(' {
                i += 1;
                let mut text = Vec::new();
                while i < seg.len() {
                    if seg[i] == b'\\' && i + 1 < seg.len() {
                        i += 1;
                        match seg[i] {
                            b'n' => text.push(b'\n'),
                            b'r' => text.push(b'\r'),
                            b't' => text.push(b'\t'),
                            other => text.push(other),
                        }
                    } else if seg[i] == b')' {
                        i += 1;
                        break;
                    } else {
                        text.push(seg[i]);
                    }
                    i += 1;
                }
                if !text.is_empty() {
                    blocks.push(String::from_utf8_lossy(&text).to_string());
                }
            } else {
                i += 1;
            }
        }
        pos = bt_start + et_rel + 2;
    }
}

fn extract_pdf(raw: &[u8]) -> Result<(String, usize), DocExtractError> {
    if !raw.starts_with(b"%PDF-") {
        return Err(DocExtractError::InvalidInput("malformed PDF header".into()));
    }
    if find_subslice(raw, b"/Encrypt").is_some() {
        return Err(DocExtractError::UnavailableProvider(
            "encrypted PDF extraction unavailable in pure-Rust --locked profile".into(),
        ));
    }
    let mut blocks = Vec::new();
    // 1. Collect uncompressed literal text blocks directly present in PDF content.
    extract_pdf_text_blocks(raw, &mut blocks);

    // 2. Bounded decompression of `/FlateDecode` streams (rejects bombs & corrupt streams).
    let mut total_decompressed = 0usize;
    let mut cursor = 0usize;
    while let Some(st_rel) = find_subslice(&raw[cursor..], b"stream") {
        let st_kw = cursor + st_rel;
        let dict_start = st_kw.saturating_sub(512);
        let dict_slice = &raw[dict_start..st_kw];
        let after_kw = st_kw + 6;
        let data_start = if raw[after_kw..].starts_with(b"\r\n") {
            after_kw + 2
        } else if raw[after_kw..].starts_with(b"\n") {
            after_kw + 1
        } else {
            cursor = after_kw;
            continue;
        };
        let Some(end_rel) = find_subslice(&raw[data_start..], b"endstream") else {
            return Err(DocExtractError::InvalidInput(
                "unterminated PDF stream object".into(),
            ));
        };
        let mut stream_data = &raw[data_start..data_start + end_rel];
        if stream_data.ends_with(b"\r\n") {
            stream_data = &stream_data[..stream_data.len() - 2];
        } else if stream_data.ends_with(b"\n") || stream_data.ends_with(b"\r") {
            stream_data = &stream_data[..stream_data.len() - 1];
        }
        let is_flate = find_subslice(dict_slice, b"/FlateDecode").is_some()
            || dict_slice.windows(4).any(|w| {
                w.starts_with(b"/Fl") && matches!(w[3], b' ' | b'/' | b']' | b'>' | b'\r' | b'\n')
            });
        let has_other_filter = find_subslice(dict_slice, b"/DCTDecode").is_some()
            || find_subslice(dict_slice, b"/JPXDecode").is_some()
            || find_subslice(dict_slice, b"/CCITTFaxDecode").is_some()
            || find_subslice(dict_slice, b"/JBIG2Decode").is_some()
            || find_subslice(dict_slice, b"/LZWDecode").is_some();
        if is_flate && !has_other_filter {
            let remaining = MAX_TOTAL_DECOMPRESSED_BYTES.saturating_sub(total_decompressed);
            if remaining == 0 {
                return Err(DocExtractError::InvalidInput(format!(
                    "PDF total decompressed size exceeds {MAX_TOTAL_DECOMPRESSED_BYTES} byte limit"
                )));
            }
            let max_this = remaining.min(MAX_DECOMPRESSED_ENTRY_BYTES);
            let decoded = read_bounded_deflate(stream_data, true, max_this, "PDF FlateDecode")?;
            total_decompressed = total_decompressed.saturating_add(decoded.len());
            extract_pdf_text_blocks(&decoded, &mut blocks);
        }
        cursor = data_start + end_rel + 9;
    }

    if blocks.is_empty() {
        return Err(DocExtractError::UnavailableProvider(
            "PDF contains no extractable text blocks (image-only/OCR or unsupported filter)".into(),
        ));
    }
    let page_count = raw.windows(5).filter(|w| *w == b"/Page").count().max(1);
    Ok((blocks.join("\n"), page_count))
}

// ── Bounded Pure-Rust ZIP Central-Directory Reader (`.docx`, `.xlsx`, `.epub`) ──

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, DocExtractError> {
    let s = buf
        .get(off..off + 2)
        .ok_or_else(|| DocExtractError::InvalidInput("truncated ZIP u16 field".into()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, DocExtractError> {
    let s = buf
        .get(off..off + 4)
        .ok_or_else(|| DocExtractError::InvalidInput("truncated ZIP u32 field".into()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn is_safe_zip_path(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    name.split('/').all(|seg| seg != ".." && !seg.is_empty())
}

fn read_zip_entries(raw: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, DocExtractError> {
    if raw.len() < 22 || !raw.starts_with(b"PK\x03\x04") {
        return Err(DocExtractError::InvalidInput(
            "malformed ZIP archive header".into(),
        ));
    }
    let eocd_search_start = raw.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    for i in (eocd_search_start..=raw.len() - 22).rev() {
        if raw[i..i + 4] == *b"PK\x05\x06" {
            eocd_off = Some(i);
            break;
        }
    }
    let eocd = eocd_off.ok_or_else(|| {
        DocExtractError::InvalidInput("missing ZIP end-of-central-directory record".into())
    })?;
    let entry_count = usize::from(read_u16_le(raw, eocd + 10)?);
    if entry_count == 0 {
        return Err(DocExtractError::InvalidInput("empty ZIP archive".into()));
    }
    if entry_count > MAX_ZIP_ENTRIES {
        return Err(DocExtractError::InvalidInput(format!(
            "ZIP entry count {entry_count} exceeds limit {MAX_ZIP_ENTRIES}"
        )));
    }
    let cd_size = read_u32_le(raw, eocd + 12)? as usize;
    let cd_offset = read_u32_le(raw, eocd + 16)? as usize;
    if cd_offset == 0xFFFF_FFFF || cd_size == 0xFFFF_FFFF {
        return Err(DocExtractError::UnavailableProvider(
            "ZIP64 archives unsupported in bounded pure-Rust extractor".into(),
        ));
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&e| e <= eocd)
        .ok_or_else(|| DocExtractError::InvalidInput("corrupt ZIP central directory".into()))?;

    let mut out = BTreeMap::new();
    let mut pos = cd_offset;
    let mut total_bytes = 0usize;
    for _ in 0..entry_count {
        if pos + 46 > cd_end || raw.get(pos..pos + 4) != Some(b"PK\x01\x02") {
            return Err(DocExtractError::InvalidInput(
                "corrupt ZIP central directory entry".into(),
            ));
        }
        let flags = read_u16_le(raw, pos + 8)?;
        if (flags & 1) != 0 {
            return Err(DocExtractError::UnavailableProvider(
                "encrypted ZIP archive unsupported in pure-Rust extractor".into(),
            ));
        }
        let method = read_u16_le(raw, pos + 10)?;
        let expected_crc = read_u32_le(raw, pos + 16)?;
        let comp_size = read_u32_le(raw, pos + 20)? as usize;
        let uncomp_size = read_u32_le(raw, pos + 24)? as usize;
        let name_len = usize::from(read_u16_le(raw, pos + 28)?);
        let extra_len = usize::from(read_u16_le(raw, pos + 30)?);
        let comment_len = usize::from(read_u16_le(raw, pos + 32)?);
        let local_off = read_u32_le(raw, pos + 42)? as usize;
        let name_start = pos + 46;
        let name_end = name_start + name_len;
        if name_end > cd_end {
            return Err(DocExtractError::InvalidInput(
                "truncated ZIP entry filename".into(),
            ));
        }
        let name = std::str::from_utf8(&raw[name_start..name_end])
            .map_err(|_| DocExtractError::InvalidInput("non-UTF-8 ZIP entry filename".into()))?
            .to_string();
        pos = name_end + extra_len + comment_len;
        if name.ends_with('/') {
            continue;
        }
        if !is_safe_zip_path(&name) {
            return Err(DocExtractError::InvalidInput(format!(
                "unsafe ZIP entry path {name:?}"
            )));
        }
        if uncomp_size > MAX_DECOMPRESSED_ENTRY_BYTES {
            return Err(DocExtractError::InvalidInput(format!(
                "ZIP entry {name:?} declares {uncomp_size} bytes > {MAX_DECOMPRESSED_ENTRY_BYTES} limit"
            )));
        }
        if local_off + 30 > raw.len() || raw.get(local_off..local_off + 4) != Some(b"PK\x03\x04") {
            return Err(DocExtractError::InvalidInput(format!(
                "corrupt ZIP local header for {name:?}"
            )));
        }
        let lh_name_len = usize::from(read_u16_le(raw, local_off + 26)?);
        let lh_extra_len = usize::from(read_u16_le(raw, local_off + 28)?);
        let data_start = local_off + 30 + lh_name_len + lh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| {
                DocExtractError::InvalidInput(format!("truncated ZIP payload for {name:?}"))
            })?;
        let comp = &raw[data_start..data_end];
        let remaining = MAX_TOTAL_DECOMPRESSED_BYTES.saturating_sub(total_bytes);
        if remaining == 0 {
            return Err(DocExtractError::InvalidInput(format!(
                "ZIP total decompressed size exceeds {MAX_TOTAL_DECOMPRESSED_BYTES} byte limit"
            )));
        }
        let decoded = match method {
            0 => {
                if comp.len() > remaining.min(MAX_DECOMPRESSED_ENTRY_BYTES) {
                    return Err(DocExtractError::InvalidInput(format!(
                        "ZIP entry {name:?} exceeds bomb limit"
                    )));
                }
                comp.to_vec()
            }
            8 => read_bounded_deflate(
                comp,
                false,
                remaining.min(MAX_DECOMPRESSED_ENTRY_BYTES),
                &format!("ZIP entry {name}"),
            )?,
            other => {
                return Err(DocExtractError::UnavailableProvider(format!(
                    "unsupported ZIP compression method {other} for {name:?}"
                )));
            }
        };
        if crc32_ieee(&decoded) != expected_crc {
            return Err(DocExtractError::InvalidInput(format!(
                "ZIP CRC32 mismatch for {name:?}"
            )));
        }
        total_bytes = total_bytes.saturating_add(decoded.len());
        out.insert(name, decoded);
    }
    Ok(out)
}

fn decode_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
}

fn extract_docx(raw: &[u8]) -> Result<(String, usize), DocExtractError> {
    let entries = read_zip_entries(raw)?;
    let xml_bytes = entries
        .get("word/document.xml")
        .ok_or_else(|| DocExtractError::InvalidInput("DOCX missing word/document.xml".into()))?;
    let xml = std::str::from_utf8(xml_bytes)
        .map_err(|_| DocExtractError::InvalidInput("DOCX XML is not valid UTF-8".into()))?;
    let mut paragraphs = Vec::new();
    let mut pos = 0usize;
    while let Some(p_rel) = find_subslice(&xml.as_bytes()[pos..], b"<w:p") {
        let p_open = pos + p_rel;
        let Some(next_ch) = xml.as_bytes().get(p_open + 4).copied() else {
            break;
        };
        if !matches!(next_ch, b'>' | b' ' | b'\t' | b'\n' | b'\r') {
            pos = p_open + 4;
            continue;
        }
        let Some(end_rel) = find_subslice(&xml.as_bytes()[p_open..], b"</w:p>") else {
            break;
        };
        let p_chunk = &xml[p_open..p_open + end_rel];
        let mut heading_level = 0usize;
        for lvl in 1..=6 {
            let needle = format!("Heading{lvl}");
            if p_chunk.contains(&needle) {
                heading_level = lvl;
                break;
            }
        }
        let mut p_text = String::new();
        let mut ti = 0usize;
        let p_bytes = p_chunk.as_bytes();
        while let Some(t_rel) = find_subslice(&p_bytes[ti..], b"<w:t") {
            let t_open = ti + t_rel;
            let Some(gt_rel) = p_bytes[t_open..].iter().position(|&b| b == b'>') else {
                break;
            };
            let content_start = t_open + gt_rel + 1;
            let Some(t_end_rel) = find_subslice(&p_bytes[content_start..], b"</w:t>") else {
                break;
            };
            let val = &p_chunk[content_start..content_start + t_end_rel];
            p_text.push_str(&decode_xml_entities(val));
            ti = content_start + t_end_rel + 6;
        }
        let trimmed = p_text.trim();
        if !trimmed.is_empty() {
            if heading_level > 0 {
                paragraphs.push(format!("{} {}", "#".repeat(heading_level), trimmed));
            } else {
                paragraphs.push(trimmed.to_string());
            }
        }
        pos = p_open + end_rel + 6;
    }
    if paragraphs.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "DOCX contained no extractable text paragraphs".into(),
        ));
    }
    Ok((paragraphs.join("\n\n"), 1))
}

fn extract_xlsx_shared_strings(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while let Some(si_rel) = find_subslice(&bytes[pos..], b"<si") {
        let si_open = pos + si_rel;
        let Some(end_rel) = find_subslice(&bytes[si_open..], b"</si>") else {
            break;
        };
        let seg = &xml[si_open..si_open + end_rel];
        let sbytes = seg.as_bytes();
        let mut buf = String::new();
        let mut ti = 0usize;
        while let Some(t_rel) = find_subslice(&sbytes[ti..], b"<t") {
            let t_open = ti + t_rel;
            let Some(gt_rel) = sbytes[t_open..].iter().position(|&b| b == b'>') else {
                break;
            };
            let cs = t_open + gt_rel + 1;
            let Some(te) = find_subslice(&sbytes[cs..], b"</t>") else {
                break;
            };
            buf.push_str(&decode_xml_entities(&seg[cs..cs + te]));
            ti = cs + te + 4;
        }
        out.push(buf);
        pos = si_open + end_rel + 5;
    }
    out
}

fn extract_xlsx(raw: &[u8]) -> Result<(String, usize), DocExtractError> {
    let entries = read_zip_entries(raw)?;
    let shared = match entries.get("xl/sharedStrings.xml") {
        Some(bytes) => {
            let s = std::str::from_utf8(bytes).map_err(|_| {
                DocExtractError::InvalidInput("XLSX sharedStrings.xml is not valid UTF-8".into())
            })?;
            extract_xlsx_shared_strings(s)
        }
        None => Vec::new(),
    };
    let sheet_keys: Vec<&String> = entries
        .keys()
        .filter(|k| k.starts_with("xl/worksheets/sheet") && k.ends_with(".xml"))
        .collect();
    if sheet_keys.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "XLSX archive missing xl/worksheets/sheet*.xml".into(),
        ));
    }
    let mut rendered_sheets = Vec::new();
    for key in &sheet_keys {
        let xml = std::str::from_utf8(&entries[*key]).map_err(|_| {
            DocExtractError::InvalidInput(format!("XLSX worksheet {key} is not valid UTF-8"))
        })?;
        let mut rows: Vec<Vec<String>> = Vec::new();
        let bytes = xml.as_bytes();
        let mut pos = 0usize;
        while let Some(r_rel) = find_subslice(&bytes[pos..], b"<row") {
            let r_open = pos + r_rel;
            let Some(r_end_rel) = find_subslice(&bytes[r_open..], b"</row>") else {
                break;
            };
            if rows.len() >= MAX_TABLE_ROWS {
                return Err(DocExtractError::InvalidInput(format!(
                    "XLSX sheet {key} exceeds {MAX_TABLE_ROWS} row limit"
                )));
            }
            let r_seg = &xml[r_open..r_open + r_end_rel];
            let r_bytes = r_seg.as_bytes();
            let mut cells = Vec::new();
            let mut ci = 0usize;
            while let Some(c_rel) = find_subslice(&r_bytes[ci..], b"<c ") {
                let c_open = ci + c_rel;
                let Some(gt_rel) = r_bytes[c_open..].iter().position(|&b| b == b'>') else {
                    break;
                };
                let attrs = &r_seg[c_open..c_open + gt_rel];
                let Some(c_end_rel) = find_subslice(&r_bytes[c_open..], b"</c>") else {
                    ci = c_open + gt_rel + 1;
                    continue;
                };
                let c_seg = &r_seg[c_open + gt_rel + 1..c_open + c_end_rel];
                let is_shared = attrs.contains("t=\"s\"");
                let is_inline = attrs.contains("t=\"inlineStr\"");
                let mut cell_val = String::new();
                if is_inline {
                    if let Some(ts) = find_subslice(c_seg.as_bytes(), b"<t>") {
                        let cs = ts + 3;
                        if let Some(te) = find_subslice(&c_seg.as_bytes()[cs..], b"</t>") {
                            cell_val = decode_xml_entities(&c_seg[cs..cs + te]);
                        }
                    }
                } else if let Some(vs) = find_subslice(c_seg.as_bytes(), b"<v>") {
                    let cs = vs + 3;
                    if let Some(ve) = find_subslice(&c_seg.as_bytes()[cs..], b"</v>") {
                        let raw_v = &c_seg[cs..cs + ve];
                        if is_shared {
                            if let Ok(idx) = raw_v.trim().parse::<usize>() {
                                cell_val = shared.get(idx).cloned().unwrap_or_default();
                            }
                        } else {
                            cell_val = decode_xml_entities(raw_v);
                        }
                    }
                }
                cells.push(cell_val.trim().replace('|', "/"));
                ci = c_open + c_end_rel + 4;
            }
            if cells.iter().any(|c| !c.is_empty()) {
                rows.push(cells);
            }
            pos = r_open + r_end_rel + 6;
        }
        if !rows.is_empty() {
            let width = rows.iter().map(Vec::len).max().unwrap_or(1);
            let mut md = format!("## {}\n\n", key.trim_start_matches("xl/worksheets/"));
            for (ri, mut row) in rows.into_iter().enumerate() {
                row.resize(width, String::new());
                md.push_str(&format!("| {} |\n", row.join(" | ")));
                if ri == 0 {
                    let sep = vec!["---"; width].join(" | ");
                    md.push_str(&format!("| {sep} |\n"));
                }
            }
            rendered_sheets.push(md.trim().to_string());
        }
    }
    if rendered_sheets.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "XLSX contained no extractable cells".into(),
        ));
    }
    Ok((rendered_sheets.join("\n\n"), sheet_keys.len()))
}

fn extract_epub(raw: &[u8]) -> Result<(String, usize), DocExtractError> {
    let entries = read_zip_entries(raw)?;
    let mut chapter_keys: Vec<String> = entries
        .keys()
        .filter(|k| {
            let lk = k.to_ascii_lowercase();
            lk.ends_with(".xhtml") || lk.ends_with(".html") || lk.ends_with(".htm")
        })
        .cloned()
        .collect();
    if chapter_keys.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "EPUB archive contains no XHTML/HTML chapter documents".into(),
        ));
    }
    // Prefer OPF manifest/spine order when an .opf package document exists.
    if let Some((opf_path, opf_bytes)) = entries.iter().find(|(k, _)| k.ends_with(".opf")) {
        if let Ok(opf_xml) = std::str::from_utf8(opf_bytes) {
            let opf_dir = opf_path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
            let mut id_to_href = BTreeMap::new();
            let mut pos = 0usize;
            while let Some(ir) = find_subslice(&opf_xml.as_bytes()[pos..], b"<item ") {
                let start = pos + ir;
                let Some(end) = opf_xml.as_bytes()[start..].iter().position(|&b| b == b'>') else {
                    break;
                };
                let tag = &opf_xml[start..start + end];
                let id = extract_xml_attr(tag, "id");
                let href = extract_xml_attr(tag, "href");
                if let (Some(i), Some(h)) = (id, href) {
                    let full = if opf_dir.is_empty() {
                        h
                    } else {
                        format!("{opf_dir}/{h}")
                    };
                    id_to_href.insert(i, full);
                }
                pos = start + end + 1;
            }
            let mut ordered = Vec::new();
            let mut spos = 0usize;
            while let Some(sr) = find_subslice(&opf_xml.as_bytes()[spos..], b"<itemref ") {
                let start = spos + sr;
                let Some(end) = opf_xml.as_bytes()[start..].iter().position(|&b| b == b'>') else {
                    break;
                };
                let tag = &opf_xml[start..start + end];
                if let Some(idref) = extract_xml_attr(tag, "idref") {
                    if let Some(path) = id_to_href.get(&idref) {
                        if entries.contains_key(path) && !ordered.contains(path) {
                            ordered.push(path.clone());
                        }
                    }
                }
                spos = start + end + 1;
            }
            if !ordered.is_empty() {
                chapter_keys = ordered;
            }
        }
    }
    let mut parts = Vec::new();
    for ck in &chapter_keys {
        if let Some(bytes) = entries.get(ck) {
            let html = std::str::from_utf8(bytes).map_err(|_| {
                DocExtractError::InvalidInput(format!("EPUB chapter {ck} is not valid UTF-8"))
            })?;
            let md = extract_html_to_markdown(html);
            if !md.trim().is_empty() {
                parts.push(md);
            }
        }
    }
    if parts.is_empty() {
        return Err(DocExtractError::InvalidInput(
            "EPUB contained no extractable chapter text".into(),
        ));
    }
    Ok((parts.join("\n\n"), parts.len()))
}

fn extract_xml_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let start = tag.find(&needle)? + needle.len();
    let end = tag[start..].find('"')?;
    Some(tag[start..start + end].to_string())
}
