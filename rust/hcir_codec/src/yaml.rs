//! Pure-Rust safe-subset YAML-to-HCIR adapter (`#![forbid(unsafe_code)]`, zero new deps).
//!
//! Covers the exact YAML subset used across `hbllm/hcir/seed/`, `benchmarks/suites/`,
//! phonetic priors, and governance policies:
//! - Block mappings & sequences (including inline mapping after `- `, e.g. `- id: x`)
//! - Flow sequences (`[a, b]`) and flow mappings (`{k: v}`) with arbitrary nesting
//! - Double-quoted (JSON/YAML escapes), single-quoted (`''` escape), and block scalars (`|`, `>`)
//! - `null`/`~`, booleans, `i64` / arbitrary-precision `BigInt`, finite floats (plus `.nan`/`.inf`
//!   surfaced so `HcirValue::to_snode` enforces canonical `.hcir` NaN rejection identically to Python)
//! - Full Unicode UTF-8 (`en`, `si`, `ta`, CJK, Arabic, combining marks)
//!
//! Fails closed on tab indentation, duplicate mapping keys, anchors/aliases (`&`/`*`),
//! custom tags (`!`), malformed quotes/brackets, depth/node/byte limits, and unknown schema keys.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{format_canonical, format_float, normalize_bigint_str, ParseError};
use crate::value::HcirValue;

pub const MAX_YAML_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_YAML_DEPTH: usize = 64;
pub const MAX_YAML_NODES: usize = 50_000;

/// Strict limits for safe-subset YAML parsing.
#[derive(Clone, Copy, Debug)]
pub struct YamlLimits {
    pub max_bytes: usize,
    pub max_depth: usize,
    pub max_nodes: usize,
}

impl Default for YamlLimits {
    fn default() -> Self {
        Self {
            max_bytes: MAX_YAML_BYTES,
            max_depth: MAX_YAML_DEPTH,
            max_nodes: MAX_YAML_NODES,
        }
    }
}

/// Parse a YAML document using safe defaults directly into a typed [`HcirValue`].
pub fn parse_yaml_to_hcir(input: &str) -> Result<HcirValue, ParseError> {
    parse_yaml_to_hcir_with_limits(input, YamlLimits::default())
}

/// Parse a YAML document with explicit resource bounds into a typed [`HcirValue`].
pub fn parse_yaml_to_hcir_with_limits(
    input: &str,
    limits: YamlLimits,
) -> Result<HcirValue, ParseError> {
    if input.len() > limits.max_bytes {
        return Err(ParseError::new(
            format!("YAML input exceeds {} bytes", limits.max_bytes),
            1,
            1,
        ));
    }
    let src = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut lines: Vec<(usize, usize, &str)> = Vec::new();
    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed_start = line.trim_start_matches(' ');
        if trimmed_start.starts_with('\t') {
            return Err(ParseError::new(
                "tab indentation is forbidden in YAML",
                line_no,
                line.len() - trimmed_start.len() + 1,
            ));
        }
        let stripped = strip_inline_comment(trimmed_start, line_no)?;
        let content = stripped.trim_end();
        if content.is_empty() {
            continue;
        }
        if content == "---" || content == "..." {
            if !lines.is_empty() && content == "---" {
                return Err(ParseError::new(
                    "multi-document YAML streams are not supported",
                    line_no,
                    1,
                ));
            }
            continue;
        }
        let indent = line.len() - trimmed_start.len();
        lines.push((line_no, indent, content));
    }
    if lines.is_empty() {
        return Ok(HcirValue::Nil);
    }
    let mut parser = BlockParser {
        lines: &lines,
        pos: 0,
        nodes: 0,
        limits,
    };
    let val = parser.parse_block(lines[0].1, 0)?;
    if parser.pos < parser.lines.len() {
        let (ln, ind, txt) = parser.lines[parser.pos];
        return Err(ParseError::new(
            format!("unexpected trailing YAML content at indent {ind}: {txt:?}"),
            ln,
            ind + 1,
        ));
    }
    Ok(val)
}

/// Parse YAML and render Python-compatible canonical single-line `.hcir` text.
pub fn yaml_to_hcir_canonical(input: &str) -> Result<String, ParseError> {
    let val = parse_yaml_to_hcir(input)?;
    let snode = val.to_snode()?;
    format_canonical(&snode)
}

/// Enforce an explicit key allowlist on a parsed YAML mapping (rejects unknown fields fail-closed).
pub fn validate_allowed_keys(
    val: &HcirValue,
    allowed: &[&str],
    context: &str,
) -> Result<(), ParseError> {
    let HcirValue::Map(map) = val else {
        return Err(ParseError::new(
            format!("{context}: expected YAML mapping"),
            1,
            1,
        ));
    };
    let allow_set: BTreeSet<&str> = allowed.iter().copied().collect();
    for k in map.keys() {
        if !allow_set.contains(k.as_str()) {
            return Err(ParseError::new(
                format!("{context}: unknown field {k:?}"),
                1,
                1,
            ));
        }
    }
    Ok(())
}

/// Deterministically emit a typed [`HcirValue`] as canonical YAML (sorted map keys, UTF-8 preserved).
pub fn emit_yaml_canonical(val: &HcirValue) -> Result<String, ParseError> {
    let mut out = String::new();
    emit_yaml_inner(val, 0, &mut out)?;
    if !out.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

fn emit_yaml_inner(val: &HcirValue, indent: usize, out: &mut String) -> Result<(), ParseError> {
    let pad = " ".repeat(indent);
    match val {
        HcirValue::Nil => out.push_str("null"),
        HcirValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        HcirValue::Int(i) => out.push_str(&i.to_string()),
        HcirValue::BigInt(s) => out.push_str(&normalize_bigint_str(s)?),
        HcirValue::Float(f) => {
            if f.is_nan() {
                return Err(ParseError::new(
                    "NaN is not permitted in canonical YAML",
                    0,
                    0,
                ));
            }
            if *f == f64::INFINITY {
                out.push_str(".inf");
            } else if *f == f64::NEG_INFINITY {
                out.push_str("-.inf");
            } else {
                out.push_str(&format_float(if *f == 0.0 { 0.0 } else { *f })?);
            }
        }
        HcirValue::Str(s) | HcirValue::Reg(s) | HcirValue::Var(s) | HcirValue::Sym(s) => {
            out.push_str(&quote_yaml_str(s));
        }
        HcirValue::List(items) | HcirValue::Tuple(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                    out.push_str(&pad);
                }
                match item {
                    HcirValue::Map(m) if !m.is_empty() => {
                        out.push_str("- ");
                        let mut first = true;
                        for (k, v) in m {
                            if !first {
                                out.push('\n');
                                out.push_str(&pad);
                                out.push_str("  ");
                            }
                            first = false;
                            out.push_str(&format_yaml_key(k));
                            emit_map_value(v, indent + 4, out)?;
                        }
                    }
                    HcirValue::List(sub) | HcirValue::Tuple(sub) if !sub.is_empty() => {
                        out.push_str("-\n");
                        out.push_str(&" ".repeat(indent + 2));
                        emit_yaml_inner(item, indent + 2, out)?;
                    }
                    _ => {
                        out.push_str("- ");
                        emit_yaml_inner(item, indent + 2, out)?;
                    }
                }
            }
        }
        HcirValue::Map(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                    out.push_str(&pad);
                }
                out.push_str(&format_yaml_key(k));
                emit_map_value(v, indent + 2, out)?;
            }
        }
    }
    Ok(())
}

fn emit_map_value(v: &HcirValue, child_indent: usize, out: &mut String) -> Result<(), ParseError> {
    match v {
        HcirValue::Map(m) if !m.is_empty() => {
            out.push_str(":\n");
            out.push_str(&" ".repeat(child_indent));
            emit_yaml_inner(v, child_indent, out)
        }
        HcirValue::List(l) | HcirValue::Tuple(l) if !l.is_empty() => {
            out.push_str(":\n");
            out.push_str(&" ".repeat(child_indent));
            emit_yaml_inner(v, child_indent, out)
        }
        _ => {
            out.push_str(": ");
            emit_yaml_inner(v, child_indent, out)
        }
    }
}

fn format_yaml_key(k: &str) -> String {
    if !k.is_empty()
        && k.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && !matches!(
            k,
            "true" | "false" | "null" | "True" | "False" | "Null" | "TRUE" | "FALSE" | "NULL" | "~"
        )
    {
        k.to_string()
    } else {
        quote_yaml_str(k)
    }
}

fn quote_yaml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn strip_inline_comment(s: &str, line_no: usize) -> Result<&str, ParseError> {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else if b == b'"' {
            in_double = true;
        } else if b == b'\'' {
            in_single = true;
        } else if b == b'#' && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') {
            return Ok(&s[..i]);
        }
        i += 1;
    }
    if in_double || in_single {
        return Err(ParseError::new(
            "unterminated quoted YAML string",
            line_no,
            1,
        ));
    }
    Ok(s)
}

fn reject_disallowed_yaml_features(s: &str, line_no: usize) -> Result<(), ParseError> {
    if s.starts_with('&') || s.starts_with('*') || s.starts_with('!') {
        return Err(ParseError::new(
            format!("YAML anchors, aliases, and tags are forbidden: {s:?}"),
            line_no,
            1,
        ));
    }
    Ok(())
}

/// Find a mapping colon (`:` followed by end-of-line or space) outside quotes & flow brackets.
fn split_mapping_kv(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
        } else if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 1;
                } else {
                    in_single = false;
                }
            }
        } else {
            match b {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'{' => brace_depth += 1,
                b'}' => brace_depth = brace_depth.saturating_sub(1),
                b':' if bracket_depth == 0
                    && brace_depth == 0
                    && (i + 1 == bytes.len() || bytes[i + 1] == b' ') =>
                {
                    let key = s[..i].trim_end();
                    let val = if i + 1 == bytes.len() {
                        ""
                    } else {
                        s[i + 1..].trim_start()
                    };
                    if !key.is_empty() {
                        return Some((key, val));
                    }
                    return None;
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

struct BlockParser<'a> {
    lines: &'a [(usize, usize, &'a str)],
    pos: usize,
    nodes: usize,
    limits: YamlLimits,
}

impl<'a> BlockParser<'a> {
    fn bump(&mut self, line_no: usize) -> Result<(), ParseError> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > self.limits.max_nodes {
            return Err(ParseError::new(
                format!("YAML exceeds MAX_YAML_NODES ({})", self.limits.max_nodes),
                line_no,
                1,
            ));
        }
        Ok(())
    }

    fn check_depth(&self, depth: usize, line_no: usize) -> Result<(), ParseError> {
        if depth > self.limits.max_depth {
            return Err(ParseError::new(
                format!("YAML exceeds MAX_YAML_DEPTH ({})", self.limits.max_depth),
                line_no,
                1,
            ));
        }
        Ok(())
    }

    fn parse_block(&mut self, indent: usize, depth: usize) -> Result<HcirValue, ParseError> {
        if self.pos >= self.lines.len() {
            return Ok(HcirValue::Nil);
        }
        let (ln, cur_ind, txt) = self.lines[self.pos];
        self.check_depth(depth, ln)?;
        if cur_ind < indent {
            return Ok(HcirValue::Nil);
        }
        if cur_ind > indent {
            return Err(ParseError::new(
                format!("unexpected YAML indentation {cur_ind} (expected {indent})"),
                ln,
                cur_ind + 1,
            ));
        }
        if txt == "-" || txt.starts_with("- ") {
            self.parse_sequence(indent, depth)
        } else if split_mapping_kv(txt).is_some() {
            self.parse_mapping(indent, depth)
        } else {
            self.pos += 1;
            self.parse_scalar_or_flow(txt, ln, depth)
        }
    }

    fn parse_sequence_item(
        &mut self,
        rest: &str,
        item_indent: usize,
        ln: usize,
        depth: usize,
    ) -> Result<HcirValue, ParseError> {
        if depth > self.limits.max_depth {
            return Err(ParseError::new(
                format!("YAML depth exceeds max_depth={}", self.limits.max_depth),
                ln,
                item_indent + 1,
            ));
        }
        if rest.is_empty() {
            if self.pos < self.lines.len() && self.lines[self.pos].1 > item_indent {
                let child_ind = self.lines[self.pos].1;
                self.parse_block(child_ind, depth)
            } else {
                Ok(HcirValue::Nil)
            }
        } else if rest == "-" || rest.starts_with("- ") {
            // Nested compact block sequence (`- - a\n    - b`).
            self.bump(ln)?;
            let inner_rest = if rest == "-" {
                ""
            } else {
                rest[2..].trim_start()
            };
            let inner_indent = item_indent + (rest.len() - inner_rest.len());
            let mut inner =
                vec![self.parse_sequence_item(inner_rest, inner_indent, ln, depth + 1)?];
            if self.pos < self.lines.len() && self.lines[self.pos].1 == item_indent {
                if let HcirValue::List(more) = self.parse_sequence(item_indent, depth)? {
                    inner.extend(more);
                }
            }
            Ok(HcirValue::List(inner))
        } else if let Some((k_raw, v_raw)) = split_mapping_kv(rest) {
            // Inline mapping entry starting on the sequence dash line (`- id: sp_1`).
            let mut map = BTreeMap::new();
            let key = parse_key_string(k_raw, ln)?;
            let val = self.parse_kv_value(v_raw, item_indent, ln, depth)?;
            map.insert(key, val);
            while self.pos < self.lines.len() && self.lines[self.pos].1 == item_indent {
                let (mln, _, mtxt) = self.lines[self.pos];
                if mtxt == "-" || mtxt.starts_with("- ") {
                    break;
                }
                let Some((mk_raw, mv_raw)) = split_mapping_kv(mtxt) else {
                    return Err(ParseError::new(
                        format!("expected mapping entry in sequence item: {mtxt:?}"),
                        mln,
                        item_indent + 1,
                    ));
                };
                self.pos += 1;
                let mk = parse_key_string(mk_raw, mln)?;
                if map.contains_key(&mk) {
                    return Err(ParseError::new(
                        format!("duplicate YAML mapping key: {mk:?}"),
                        mln,
                        item_indent + 1,
                    ));
                }
                let mv = self.parse_kv_value(mv_raw, item_indent, mln, depth)?;
                map.insert(mk, mv);
            }
            Ok(HcirValue::Map(map))
        } else {
            self.parse_scalar_or_flow(rest, ln, depth)
        }
    }

    fn parse_sequence(&mut self, indent: usize, depth: usize) -> Result<HcirValue, ParseError> {
        let mut items = Vec::new();
        while self.pos < self.lines.len() {
            let (ln, cur_ind, txt) = self.lines[self.pos];
            if cur_ind < indent {
                break;
            }
            if cur_ind > indent {
                return Err(ParseError::new(
                    format!("unexpected indent {cur_ind} inside YAML sequence (expected {indent})"),
                    ln,
                    cur_ind + 1,
                ));
            }
            if txt != "-" && !txt.starts_with("- ") {
                break;
            }
            self.bump(ln)?;
            self.pos += 1;
            let rest = if txt == "-" {
                ""
            } else {
                txt[2..].trim_start()
            };
            let item_indent = indent + (txt.len() - rest.len());
            items.push(self.parse_sequence_item(rest, item_indent, ln, depth + 1)?);
        }
        Ok(HcirValue::List(items))
    }

    fn parse_mapping(&mut self, indent: usize, depth: usize) -> Result<HcirValue, ParseError> {
        let mut map = BTreeMap::new();
        while self.pos < self.lines.len() {
            let (ln, cur_ind, txt) = self.lines[self.pos];
            if cur_ind < indent {
                break;
            }
            if cur_ind > indent {
                return Err(ParseError::new(
                    format!("unexpected indent {cur_ind} inside YAML mapping (expected {indent})"),
                    ln,
                    cur_ind + 1,
                ));
            }
            if txt == "-" || txt.starts_with("- ") {
                break;
            }
            let Some((k_raw, v_raw)) = split_mapping_kv(txt) else {
                return Err(ParseError::new(
                    format!("expected key: value YAML mapping entry, got {txt:?}"),
                    ln,
                    cur_ind + 1,
                ));
            };
            self.bump(ln)?;
            self.pos += 1;
            let key = parse_key_string(k_raw, ln)?;
            if map.contains_key(&key) {
                return Err(ParseError::new(
                    format!("duplicate YAML mapping key: {key:?}"),
                    ln,
                    cur_ind + 1,
                ));
            }
            let val = self.parse_kv_value(v_raw, indent, ln, depth + 1)?;
            map.insert(key, val);
        }
        Ok(HcirValue::Map(map))
    }

    fn parse_kv_value(
        &mut self,
        v_raw: &str,
        owner_indent: usize,
        ln: usize,
        depth: usize,
    ) -> Result<HcirValue, ParseError> {
        self.check_depth(depth, ln)?;
        if matches!(v_raw, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
            return self.parse_block_scalar(v_raw, owner_indent, ln);
        }
        if v_raw.is_empty() {
            if self.pos < self.lines.len() {
                let next_ind = self.lines[self.pos].1;
                let next_txt = self.lines[self.pos].2;
                if next_ind > owner_indent
                    || (next_ind == owner_indent && (next_txt == "-" || next_txt.starts_with("- ")))
                {
                    return self.parse_block(next_ind, depth);
                }
            }
            return Ok(HcirValue::Nil);
        }
        self.parse_scalar_or_flow(v_raw, ln, depth)
    }

    fn parse_block_scalar(
        &mut self,
        style: &str,
        owner_indent: usize,
        ln: usize,
    ) -> Result<HcirValue, ParseError> {
        let folded = style.starts_with('>');
        let mut parts: Vec<&str> = Vec::new();
        let mut base_indent: Option<usize> = None;
        while self.pos < self.lines.len() {
            let (_cln, cind, ctxt) = self.lines[self.pos];
            if cind <= owner_indent {
                break;
            }
            let bi = *base_indent.get_or_insert(cind);
            if cind < bi {
                break;
            }
            parts.push(ctxt);
            self.pos += 1;
        }
        if parts.is_empty() {
            return Err(ParseError::new(
                "block scalar header without indented body",
                ln,
                owner_indent + 1,
            ));
        }
        let sep = if folded { " " } else { "\n" };
        let mut text = parts.join(sep);
        if !style.ends_with('-') {
            text.push('\n');
        }
        Ok(HcirValue::Str(text))
    }

    fn parse_scalar_or_flow(
        &mut self,
        raw: &str,
        ln: usize,
        depth: usize,
    ) -> Result<HcirValue, ParseError> {
        self.check_depth(depth, ln)?;
        let s = raw.trim();
        reject_disallowed_yaml_features(s, ln)?;
        if s.starts_with('[') || s.starts_with('{') {
            let mut fp = FlowParser {
                src: s,
                pos: 0,
                line_no: ln,
                nodes: &mut self.nodes,
                limits: self.limits,
            };
            let val = fp.parse_value(depth)?;
            fp.skip_ws();
            if fp.pos != fp.src.len() {
                return Err(ParseError::new(
                    format!(
                        "unexpected trailing characters in flow value: {:?}",
                        &fp.src[fp.pos..]
                    ),
                    ln,
                    fp.pos + 1,
                ));
            }
            return Ok(val);
        }
        parse_scalar(s, ln)
    }
}

struct FlowParser<'a, 'b> {
    src: &'a str,
    pos: usize,
    line_no: usize,
    nodes: &'b mut usize,
    limits: YamlLimits,
}

impl<'a, 'b> FlowParser<'a, 'b> {
    fn bump(&mut self) -> Result<(), ParseError> {
        *self.nodes = self.nodes.saturating_add(1);
        if *self.nodes > self.limits.max_nodes {
            return Err(ParseError::new(
                format!("YAML exceeds MAX_YAML_NODES ({})", self.limits.max_nodes),
                self.line_no,
                self.pos + 1,
            ));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src.as_bytes()[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn parse_value(&mut self, depth: usize) -> Result<HcirValue, ParseError> {
        if depth > self.limits.max_depth {
            return Err(ParseError::new(
                format!("YAML exceeds MAX_YAML_DEPTH ({})", self.limits.max_depth),
                self.line_no,
                self.pos + 1,
            ));
        }
        self.skip_ws();
        self.bump()?;
        match self.peek() {
            Some('[') => self.parse_flow_seq(depth + 1),
            Some('{') => self.parse_flow_map(depth + 1),
            Some('"') => Ok(HcirValue::Str(self.parse_double_quoted()?)),
            Some('\'') => Ok(HcirValue::Str(self.parse_single_quoted()?)),
            Some(_) => {
                let start = self.pos;
                while let Some(c) = self.peek() {
                    if matches!(c, ',' | ']' | '}' | ':') {
                        break;
                    }
                    self.pos += c.len_utf8();
                }
                let tok = self.src[start..self.pos].trim();
                reject_disallowed_yaml_features(tok, self.line_no)?;
                parse_scalar(tok, self.line_no)
            }
            None => Err(ParseError::new(
                "unexpected end of YAML flow value",
                self.line_no,
                self.pos + 1,
            )),
        }
    }

    fn parse_flow_seq(&mut self, depth: usize) -> Result<HcirValue, ParseError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(']') => {
                    self.pos += 1;
                    return Ok(HcirValue::List(items));
                }
                None => {
                    return Err(ParseError::new(
                        "unclosed YAML flow sequence '['",
                        self.line_no,
                        self.pos + 1,
                    ));
                }
                _ => {
                    items.push(self.parse_value(depth)?);
                    self.skip_ws();
                    match self.peek() {
                        Some(',') => {
                            self.pos += 1;
                        }
                        Some(']') => {
                            self.pos += 1;
                            return Ok(HcirValue::List(items));
                        }
                        other => {
                            return Err(ParseError::new(
                                format!("expected ',' or ']' in YAML flow sequence, got {other:?}"),
                                self.line_no,
                                self.pos + 1,
                            ));
                        }
                    }
                }
            }
        }
    }

    fn parse_flow_map(&mut self, depth: usize) -> Result<HcirValue, ParseError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some('}') => {
                    self.pos += 1;
                    return Ok(HcirValue::Map(map));
                }
                None => {
                    return Err(ParseError::new(
                        "unclosed YAML flow mapping '{'",
                        self.line_no,
                        self.pos + 1,
                    ));
                }
                _ => {
                    let key_val = match self.peek() {
                        Some('"') => self.parse_double_quoted()?,
                        Some('\'') => self.parse_single_quoted()?,
                        _ => {
                            let start = self.pos;
                            while let Some(c) = self.peek() {
                                if matches!(c, ':' | ',' | '}') {
                                    break;
                                }
                                self.pos += c.len_utf8();
                            }
                            self.src[start..self.pos].trim().to_string()
                        }
                    };
                    if key_val.is_empty() {
                        return Err(ParseError::new(
                            "empty key in YAML flow mapping",
                            self.line_no,
                            self.pos + 1,
                        ));
                    }
                    self.skip_ws();
                    if self.peek() != Some(':') {
                        return Err(ParseError::new(
                            "expected ':' after key in YAML flow mapping",
                            self.line_no,
                            self.pos + 1,
                        ));
                    }
                    self.pos += 1;
                    let val = self.parse_value(depth)?;
                    if map.contains_key(&key_val) {
                        return Err(ParseError::new(
                            format!("duplicate YAML flow mapping key: {key_val:?}"),
                            self.line_no,
                            self.pos + 1,
                        ));
                    }
                    map.insert(key_val, val);
                    self.skip_ws();
                    match self.peek() {
                        Some(',') => {
                            self.pos += 1;
                        }
                        Some('}') => {
                            self.pos += 1;
                            return Ok(HcirValue::Map(map));
                        }
                        other => {
                            return Err(ParseError::new(
                                format!("expected ',' or '}}' in YAML flow mapping, got {other:?}"),
                                self.line_no,
                                self.pos + 1,
                            ));
                        }
                    }
                }
            }
        }
    }

    fn parse_double_quoted(&mut self) -> Result<String, ParseError> {
        let rest = &self.src[self.pos..];
        let (parsed, consumed) = parse_double_quoted_str(rest, self.line_no)?;
        self.pos += consumed;
        Ok(parsed)
    }

    fn parse_single_quoted(&mut self) -> Result<String, ParseError> {
        let rest = &self.src[self.pos..];
        let (parsed, consumed) = parse_single_quoted_str(rest, self.line_no)?;
        self.pos += consumed;
        Ok(parsed)
    }
}

fn parse_key_string(raw: &str, line_no: usize) -> Result<String, ParseError> {
    let s = raw.trim();
    reject_disallowed_yaml_features(s, line_no)?;
    if s.starts_with('"') {
        let (v, used) = parse_double_quoted_str(s, line_no)?;
        if used != s.len() {
            return Err(ParseError::new(
                "trailing chars after quoted YAML key",
                line_no,
                1,
            ));
        }
        Ok(v)
    } else if s.starts_with('\'') {
        let (v, used) = parse_single_quoted_str(s, line_no)?;
        if used != s.len() {
            return Err(ParseError::new(
                "trailing chars after single-quoted YAML key",
                line_no,
                1,
            ));
        }
        Ok(v)
    } else {
        Ok(s.to_string())
    }
}

fn parse_double_quoted_str(s: &str, line_no: usize) -> Result<(String, usize), ParseError> {
    let mut chars = s.char_indices();
    if chars.next().map(|(_, c)| c) != Some('"') {
        return Err(ParseError::new("expected '\"'", line_no, 1));
    }
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        match ch {
            '"' => return Ok((out, idx + 1)),
            '\\' => match chars.next() {
                Some((_, 'n')) => out.push('\n'),
                Some((_, 'r')) => out.push('\r'),
                Some((_, 't')) => out.push('\t'),
                Some((_, '\\')) => out.push('\\'),
                Some((_, '"')) => out.push('"'),
                Some((_, '/')) => out.push('/'),
                Some((_, '0')) => out.push('\0'),
                Some((_, 'u')) => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let (_, hc) = chars.next().ok_or_else(|| {
                            ParseError::new("truncated \\u escape in YAML string", line_no, idx + 1)
                        })?;
                        hex.push(hc);
                    }
                    let cp = u32::from_str_radix(&hex, 16).map_err(|_| {
                        ParseError::new("invalid \\u escape in YAML string", line_no, idx + 1)
                    })?;
                    let uc = char::from_u32(cp).ok_or_else(|| {
                        ParseError::new("invalid Unicode scalar in YAML string", line_no, idx + 1)
                    })?;
                    out.push(uc);
                }
                Some((_, other)) => {
                    return Err(ParseError::new(
                        format!("unsupported YAML escape '\\{other}'"),
                        line_no,
                        idx + 1,
                    ));
                }
                None => {
                    return Err(ParseError::new(
                        "unterminated escape in YAML string",
                        line_no,
                        idx + 1,
                    ));
                }
            },
            c => out.push(c),
        }
    }
    Err(ParseError::new(
        "unterminated double-quoted YAML string",
        line_no,
        1,
    ))
}

fn parse_single_quoted_str(s: &str, line_no: usize) -> Result<(String, usize), ParseError> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return Err(ParseError::new("expected '\''", line_no, 1));
    }
    let mut out = String::new();
    let mut i = 1;
    while i < bytes.len() {
        let ch = s[i..].chars().next().unwrap();
        if ch == '\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            return Ok((out, i + 1));
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(ParseError::new(
        "unterminated single-quoted YAML string",
        line_no,
        1,
    ))
}

fn parse_scalar(s: &str, line_no: usize) -> Result<HcirValue, ParseError> {
    if s.is_empty() {
        return Ok(HcirValue::Nil);
    }
    if s.starts_with('"') {
        let (v, used) = parse_double_quoted_str(s, line_no)?;
        if used != s.len() {
            return Err(ParseError::new(
                "trailing chars after double-quoted YAML scalar",
                line_no,
                1,
            ));
        }
        return Ok(HcirValue::Str(v));
    }
    if s.starts_with('\'') {
        let (v, used) = parse_single_quoted_str(s, line_no)?;
        if used != s.len() {
            return Err(ParseError::new(
                "trailing chars after single-quoted YAML scalar",
                line_no,
                1,
            ));
        }
        return Ok(HcirValue::Str(v));
    }
    match s {
        "null" | "Null" | "NULL" | "~" => return Ok(HcirValue::Nil),
        "true" | "True" | "TRUE" => return Ok(HcirValue::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(HcirValue::Bool(false)),
        ".nan" | ".NaN" | ".NAN" => return Ok(HcirValue::Float(f64::NAN)),
        ".inf" | ".Inf" | ".INF" | "+.inf" => return Ok(HcirValue::Float(f64::INFINITY)),
        "-.inf" | "-.Inf" | "-.INF" => return Ok(HcirValue::Float(f64::NEG_INFINITY)),
        _ => {}
    }
    // Base-10 integer (supports arbitrary precision via BigInt).
    let digits = s
        .strip_prefix('-')
        .or_else(|| s.strip_prefix('+'))
        .unwrap_or(s);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && !s.starts_with("0x") {
        if let Ok(i) = s.parse::<i64>() {
            return Ok(HcirValue::Int(i));
        }
        let norm = normalize_bigint_str(s)?;
        return Ok(HcirValue::BigInt(norm));
    }
    // Decimal / scientific float.
    if (s.contains('.') || s.contains('e') || s.contains('E'))
        && s.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E'))
    {
        if let Ok(f) = s.parse::<f64>() {
            return Ok(HcirValue::Float(f));
        }
    }
    Ok(HcirValue::Str(s.to_string()))
}
