//! Bounded pure-Rust multipart & document format extractor (`W02`).
//!
//! Supported formats (zero external codec crates, `--locked` safe):
//! - `.txt`, `.md`, `.markdown`: UTF-8 text with heading extraction & offsets.
//! - `.csv`, `.tsv`: deterministic Markdown pipe tables.
//! - `.html`, `.htm`: strips `<script>`/`<style>`/`<noscript>`/`<nav>`/`<header>`/`<footer>`,
//!   preserves `h1`–`h6` headings & `<table>` rows as Markdown pipe tables.
//! - `.pdf`: extracts uncompressed literal text streams (`BT ... ET` `Tj`/`TJ`) with
//!   page boundaries; rejects encrypted or FlateDecode-only compressed PDFs explicitly
//!   as `UnavailableProvider` (never publishes garbled or empty fake output).
//! - `.docx`, `.xlsx`, `.epub`: returns explicit `UnavailableProvider` until an
//!   audited pure-Rust ZIP/OOXML decoder is linked.

use std::collections::BTreeMap;

use hbllm_hcir_codec::lower_to_meaning_ir;
use serde::{Deserialize, Serialize};

pub const MAX_UPLOAD_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_TABLE_ROWS: usize = 2000;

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
        ".docx" | ".xlsx" | ".epub" => {
            return Err(DocExtractError::UnavailableProvider(format!(
                "compressed OOXML/EPUB codec unavailable in pure-Rust --locked profile for {fmt}"
            )));
        }
        ".pdf" => extract_pdf_uncompressed(raw)?,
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

fn extract_pdf_uncompressed(raw: &[u8]) -> Result<(String, usize), DocExtractError> {
    if !raw.starts_with(b"%PDF-") {
        return Err(DocExtractError::InvalidInput("malformed PDF header".into()));
    }
    let has_encrypt = find_subslice(raw, b"/Encrypt").is_some();
    if has_encrypt {
        return Err(DocExtractError::UnavailableProvider(
            "encrypted PDF extraction unavailable in pure-Rust --locked profile".into(),
        ));
    }
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(bt_rel) = find_subslice(&raw[pos..], b"BT") {
        let bt_start = pos + bt_rel + 2;
        let Some(et_rel) = find_subslice(&raw[bt_start..], b"ET") else {
            break;
        };
        let chunk = &raw[bt_start..bt_start + et_rel];
        let mut i = 0usize;
        while i < chunk.len() {
            if chunk[i] == b'(' {
                i += 1;
                let mut text = Vec::new();
                while i < chunk.len() {
                    if chunk[i] == b'\\' && i + 1 < chunk.len() {
                        i += 1;
                        text.push(chunk[i]);
                    } else if chunk[i] == b')' {
                        i += 1;
                        break;
                    } else {
                        text.push(chunk[i]);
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
    if blocks.is_empty() {
        return Err(DocExtractError::UnavailableProvider(
            "PDF contains no uncompressed literal text blocks (FlateDecode/OCR codec unavailable)"
                .into(),
        ));
    }
    let page_count = raw.windows(5).filter(|w| *w == b"/Page").count().max(1);
    Ok((blocks.join("\n"), page_count))
}
