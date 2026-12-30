//! Concrete `.hcir` S-expression AST, lexer, bounded recursive-descent parser,
//! and canonical formatter matching `hbllm/hcir/sexpr_ast.py` (ADR 007 Rule 0).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Canonical working-memory registers (`$r0`..`$r7`).
pub const REGISTER_NAMES: [&str; 8] = ["$r0", "$r1", "$r2", "$r3", "$r4", "$r5", "$r6", "$r7"];

/// Forbidden Lisp evaluation forms (ADR 007 Rule 0).
pub const FORBIDDEN_LISP_HEADS: [&str; 5] = ["defmacro", "eval", "lambda", "quote", "if"];

/// Hard parsing bounds to prevent unbounded nesting or allocation DoS.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ParseLimits {
    pub max_bytes: usize,
    pub max_tokens: usize,
    pub max_depth: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_bytes: 16 * 1024 * 1024,
            max_tokens: 250_000,
            max_depth: 256,
        }
    }
}

/// Source location span (1-indexed line & column, plus UTF-8 byte offset).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub byte_offset: usize,
}

/// Error returned when `.hcir` input fails lexical, syntactic, or Rule-0 checks.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ParseError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl ParseError {
    pub fn new(message: impl Into<String>, line: usize, col: usize) -> Self {
        Self {
            message: message.into(),
            line,
            col,
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}, col {}: {}", self.line, self.col, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Maximum decimal digits permitted in an arbitrary-precision `.hcir` integer literal.
pub const MAX_BIGINT_DIGITS: usize = 4096;

/// Normalize an arbitrary-precision base-10 integer string without clamping or wrapping.
///
/// Rejects empty strings, non-digit characters, and magnitudes exceeding `MAX_BIGINT_DIGITS`.
/// Strips leading `+` and leading zeros, and normalizes `-0` to `"0"`.
pub fn normalize_bigint_str(raw: &str) -> Result<String, ParseError> {
    if raw.is_empty() {
        return Err(ParseError::new("Empty integer literal", 0, 0));
    }
    let (neg, rest) = if let Some(r) = raw.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = raw.strip_prefix('+') {
        (false, r)
    } else {
        (false, raw)
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ParseError::new(
            format!("Invalid integer literal {raw:?}"),
            0,
            0,
        ));
    }
    let trimmed = rest.trim_start_matches('0');
    if trimmed.is_empty() {
        return Ok("0".to_string());
    }
    if trimmed.len() > MAX_BIGINT_DIGITS {
        return Err(ParseError::new(
            format!(
                "Integer literal length {} exceeds max_bigint_digits {MAX_BIGINT_DIGITS}",
                trimmed.len()
            ),
            0,
            0,
        ));
    }
    if neg {
        Ok(format!("-{trimmed}"))
    } else {
        Ok(trimmed.to_string())
    }
}

/// Concrete `.hcir` S-expression node.
#[derive(Clone, Debug, PartialEq)]
pub enum SNode {
    Nil(Span),
    Bool(bool, Span),
    Int(i64, Span),
    /// Exact normalized base-10 arbitrary-precision integer outside `i64::MIN..=i64::MAX`.
    BigInt(String, Span),
    Float(f64, Span),
    Str(String, Span),
    Reg(String, Span),
    Var(String, Span),
    Kw(String, Span),
    Sym(String, Span),
    List(Vec<SNode>, Span),
}

impl SNode {
    pub fn span(&self) -> Span {
        match self {
            SNode::Nil(s)
            | SNode::Bool(_, s)
            | SNode::Int(_, s)
            | SNode::BigInt(_, s)
            | SNode::Float(_, s)
            | SNode::Str(_, s)
            | SNode::Reg(_, s)
            | SNode::Var(_, s)
            | SNode::Kw(_, s)
            | SNode::Sym(_, s)
            | SNode::List(_, s) => *s,
        }
    }

    pub fn head_sym(&self) -> Result<&str, ParseError> {
        let SNode::List(items, sp) = self else {
            return Err(ParseError::new(
                "Expected list with symbolic head",
                self.span().line,
                self.span().col,
            ));
        };
        let Some(SNode::Sym(head, hsp)) = items.first() else {
            return Err(ParseError::new(
                "Expected list with symbolic head",
                sp.line,
                sp.col,
            ));
        };
        if FORBIDDEN_LISP_HEADS.contains(&head.as_str()) {
            return Err(ParseError::new(
                format!("Form '({head} ...)' is forbidden in .hcir v1 (ADR 007 Rule 0)"),
                hsp.line,
                hsp.col,
            ));
        }
        Ok(head.as_str())
    }
}

#[derive(Clone, Debug)]
enum TokenKind {
    LParen,
    RParen,
    Str(String),
    Atom(String),
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokenKind,
    span: Span,
}

fn is_var_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')
}

fn is_kw_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_kw_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-')
}

fn is_sym_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '/' | '*' | '+' | '-' | '?')
}

pub fn is_valid_var(s: &str) -> bool {
    let Some(rest) = s.strip_prefix('?') else {
        return false;
    };
    !rest.is_empty() && rest.chars().all(is_var_char)
}

pub fn is_valid_kw_body(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    is_kw_start(first) && chars.all(is_kw_char)
}

pub fn is_bare_ident(s: &str) -> bool {
    if matches!(s, "nil" | "true" | "false" | "") {
        return false;
    }
    if s.starts_with(['?', ':', '$']) {
        return false;
    }
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    is_kw_start(first) && chars.all(is_sym_char)
}

fn is_int_literal(s: &str) -> bool {
    let rest = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

fn is_float_literal(s: &str) -> bool {
    let rest = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    if rest.is_empty() {
        return false;
    }
    let (mantissa, exp) = match rest.find(['e', 'E']) {
        Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
        None => (rest, None),
    };
    let (has_dot, valid_mantissa) = match mantissa.find('.') {
        Some(dot) => {
            let int_p = &mantissa[..dot];
            let frac_p = &mantissa[dot + 1..];
            (
                true,
                !int_p.is_empty()
                    && !frac_p.is_empty()
                    && int_p.bytes().all(|b| b.is_ascii_digit())
                    && frac_p.bytes().all(|b| b.is_ascii_digit()),
            )
        }
        None => (false, mantissa.bytes().all(|b| b.is_ascii_digit())),
    };
    if !valid_mantissa {
        return false;
    }
    match exp {
        None => has_dot,
        Some(e) => {
            let e_digits = e
                .strip_prefix('+')
                .or_else(|| e.strip_prefix('-'))
                .unwrap_or(e);
            !e_digits.is_empty() && e_digits.bytes().all(|b| b.is_ascii_digit())
        }
    }
}

fn parse_hex4(bytes: &[u8], start: usize, line: usize, col: usize) -> Result<u16, ParseError> {
    let end = start + 4;
    if end > bytes.len() {
        return Err(ParseError::new("Truncated \\u escape", line, col));
    }
    let slice = std::str::from_utf8(&bytes[start..end])
        .map_err(|_| ParseError::new("Invalid UTF-8 in \\u escape", line, col))?;
    u16::from_str_radix(slice, 16)
        .map_err(|_| ParseError::new(format!("Invalid \\u escape: {slice:?}"), line, col))
}

fn tokenize(src: &str, limits: ParseLimits) -> Result<Vec<Token>, ParseError> {
    if src.len() > limits.max_bytes {
        return Err(ParseError::new(
            format!(
                "Input byte length {} exceeds max_bytes {}",
                src.len(),
                limits.max_bytes
            ),
            1,
            1,
        ));
    }
    let mut tokens = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    let push_tok = |toks: &mut Vec<Token>, tok: Token| -> Result<(), ParseError> {
        if toks.len() >= limits.max_tokens {
            return Err(ParseError::new(
                format!("Token count exceeded max_tokens {}", limits.max_tokens),
                tok.span.line,
                tok.span.col,
            ));
        }
        toks.push(tok);
        Ok(())
    };

    while i < bytes.len() {
        let ch = src[i..].chars().next().expect("valid utf-8 boundary");
        let ch_len = ch.len_utf8();
        match ch {
            ' ' | '\t' | '\r' => {
                i += ch_len;
                col += 1;
            }
            '\n' => {
                i += ch_len;
                line += 1;
                col = 1;
            }
            ';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    let c = src[i..].chars().next().expect("valid utf-8");
                    i += c.len_utf8();
                    col += 1;
                }
            }
            '(' => {
                push_tok(
                    &mut tokens,
                    Token {
                        kind: TokenKind::LParen,
                        span: Span {
                            line,
                            col,
                            byte_offset: i,
                        },
                    },
                )?;
                i += 1;
                col += 1;
            }
            ')' => {
                push_tok(
                    &mut tokens,
                    Token {
                        kind: TokenKind::RParen,
                        span: Span {
                            line,
                            col,
                            byte_offset: i,
                        },
                    },
                )?;
                i += 1;
                col += 1;
            }
            '"' => {
                let start = Span {
                    line,
                    col,
                    byte_offset: i,
                };
                i += 1;
                col += 1;
                let mut buf = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let c = src[i..].chars().next().expect("valid utf-8");
                    let cl = c.len_utf8();
                    if c == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if c == '\\' {
                        i += 1;
                        col += 1;
                        if i >= bytes.len() {
                            return Err(ParseError::new(
                                "Unterminated escape in string",
                                line,
                                col,
                            ));
                        }
                        let esc = src[i..].chars().next().expect("valid utf-8");
                        let el = esc.len_utf8();
                        match esc {
                            '"' | '\\' | '/' => {
                                buf.push(esc);
                                i += el;
                                col += 1;
                            }
                            'n' => {
                                buf.push('\n');
                                i += el;
                                col += 1;
                            }
                            'r' => {
                                buf.push('\r');
                                i += el;
                                col += 1;
                            }
                            'b' => {
                                buf.push('\u{0008}');
                                i += el;
                                col += 1;
                            }
                            'f' => {
                                buf.push('\u{000C}');
                                i += el;
                                col += 1;
                            }
                            't' => {
                                buf.push('\t');
                                i += el;
                                col += 1;
                            }
                            'u' => {
                                let cp = parse_hex4(bytes, i + 1, line, col)?;
                                if (0xD800..=0xDBFF).contains(&cp) {
                                    if i + 7 <= bytes.len() && &bytes[i + 5..i + 7] == b"\\u" {
                                        let lo = parse_hex4(bytes, i + 7, line, col)?;
                                        if (0xDC00..=0xDFFF).contains(&lo) {
                                            let combined = 0x10000u32
                                                + ((u32::from(cp) - 0xD800) << 10)
                                                + (u32::from(lo) - 0xDC00);
                                            let ch = char::from_u32(combined).ok_or_else(|| {
                                                ParseError::new("Invalid surrogate pair", line, col)
                                            })?;
                                            buf.push(ch);
                                            i += 11;
                                            col += 11;
                                            continue;
                                        }
                                    }
                                    return Err(ParseError::new(
                                        format!("Unpaired high UTF-16 surrogate \\u{cp:04x}"),
                                        line,
                                        col,
                                    ));
                                }
                                if (0xDC00..=0xDFFF).contains(&cp) {
                                    return Err(ParseError::new(
                                        format!("Unpaired low UTF-16 surrogate \\u{cp:04x}"),
                                        line,
                                        col,
                                    ));
                                }
                                let ch = char::from_u32(u32::from(cp)).ok_or_else(|| {
                                    ParseError::new("Invalid Unicode scalar value", line, col)
                                })?;
                                buf.push(ch);
                                i += 5;
                                col += 5;
                            }
                            other => {
                                return Err(ParseError::new(
                                    format!("Unsupported string escape \\{other}"),
                                    line,
                                    col,
                                ));
                            }
                        }
                    } else if c == '\n' {
                        buf.push('\n');
                        i += 1;
                        line += 1;
                        col = 1;
                    } else {
                        buf.push(c);
                        i += cl;
                        col += 1;
                    }
                }
                if !closed {
                    return Err(ParseError::new(
                        "Unterminated string literal",
                        start.line,
                        start.col,
                    ));
                }
                push_tok(
                    &mut tokens,
                    Token {
                        kind: TokenKind::Str(buf),
                        span: start,
                    },
                )?;
            }
            _ => {
                let start = Span {
                    line,
                    col,
                    byte_offset: i,
                };
                let start_i = i;
                while i < bytes.len() {
                    let c = src[i..].chars().next().expect("valid utf-8");
                    if matches!(c, ' ' | '\t' | '\r' | '\n' | '(' | ')' | '"' | ';') {
                        break;
                    }
                    i += c.len_utf8();
                    col += 1;
                }
                push_tok(
                    &mut tokens,
                    Token {
                        kind: TokenKind::Atom(src[start_i..i].to_string()),
                        span: start,
                    },
                )?;
            }
        }
    }

    Ok(tokens)
}

fn classify_atom(txt: String, span: Span) -> Result<SNode, ParseError> {
    if txt == "nil" {
        return Ok(SNode::Nil(span));
    }
    if txt == "true" {
        return Ok(SNode::Bool(true, span));
    }
    if txt == "false" {
        return Ok(SNode::Bool(false, span));
    }
    let lower = txt.to_ascii_lowercase();
    if matches!(lower.as_str(), "nan" | "+nan" | "-nan") {
        return Err(ParseError::new(
            "NaN float literal is not allowed in .hcir",
            span.line,
            span.col,
        ));
    }
    if txt == "+inf" {
        return Ok(SNode::Float(f64::INFINITY, span));
    }
    if txt == "-inf" {
        return Ok(SNode::Float(f64::NEG_INFINITY, span));
    }
    if is_int_literal(&txt) {
        if let Ok(v) = txt.parse::<i64>() {
            return Ok(SNode::Int(v, span));
        }
        let norm = normalize_bigint_str(&txt)
            .map_err(|e| ParseError::new(e.message, span.line, span.col))?;
        return Ok(SNode::BigInt(norm, span));
    }
    if is_float_literal(&txt) {
        let mut v = txt.parse::<f64>().map_err(|_| {
            ParseError::new(
                format!("Invalid float literal {txt:?}"),
                span.line,
                span.col,
            )
        })?;
        if v.is_nan() {
            return Err(ParseError::new(
                "NaN float literal is not allowed in .hcir",
                span.line,
                span.col,
            ));
        }
        if v == 0.0 {
            v = 0.0;
        }
        return Ok(SNode::Float(v, span));
    }
    if txt.starts_with('$') {
        if REGISTER_NAMES.contains(&txt.as_str()) {
            return Ok(SNode::Reg(txt, span));
        }
        return Err(ParseError::new(
            format!("Invalid register {txt:?}; expected one of $r0..$r7"),
            span.line,
            span.col,
        ));
    }
    if txt.starts_with('?') {
        if !is_valid_var(&txt) {
            return Err(ParseError::new(
                format!("Invalid symbolic variable {txt:?}"),
                span.line,
                span.col,
            ));
        }
        return Ok(SNode::Var(txt, span));
    }
    if let Some(body) = txt.strip_prefix(':') {
        if !is_valid_kw_body(body) {
            return Err(ParseError::new(
                format!("Invalid keyword {txt:?}"),
                span.line,
                span.col,
            ));
        }
        return Ok(SNode::Kw(body.to_string(), span));
    }
    if txt == "->" || is_bare_ident(&txt) {
        return Ok(SNode::Sym(txt, span));
    }
    Err(ParseError::new(
        format!("Invalid atom token {txt:?}"),
        span.line,
        span.col,
    ))
}

/// Parse one or more top-level `.hcir` S-expression forms under bounded limits.
pub fn parse_sexprs(src: &str, limits: ParseLimits) -> Result<Vec<SNode>, ParseError> {
    let tokens = tokenize(src, limits)?;
    let mut pos = 0usize;

    fn parse_one(
        tokens: &[Token],
        pos: &mut usize,
        depth: usize,
        max_depth: usize,
    ) -> Result<SNode, ParseError> {
        if depth > max_depth {
            let sp = tokens
                .get(*pos)
                .or_else(|| tokens.last())
                .map(|t| t.span)
                .unwrap_or_default();
            return Err(ParseError::new(
                format!("Maximum S-expression nesting depth ({max_depth}) exceeded"),
                sp.line,
                sp.col,
            ));
        }
        let tok = tokens[*pos].clone();
        match tok.kind {
            TokenKind::LParen => {
                *pos += 1;
                let mut items = Vec::new();
                while *pos < tokens.len() && !matches!(tokens[*pos].kind, TokenKind::RParen) {
                    items.push(parse_one(tokens, pos, depth + 1, max_depth)?);
                }
                if *pos >= tokens.len() {
                    return Err(ParseError::new("Unclosed '('", tok.span.line, tok.span.col));
                }
                *pos += 1;
                Ok(SNode::List(items, tok.span))
            }
            TokenKind::RParen => Err(ParseError::new(
                "Unexpected ')'",
                tok.span.line,
                tok.span.col,
            )),
            TokenKind::Str(s) => {
                *pos += 1;
                Ok(SNode::Str(s, tok.span))
            }
            TokenKind::Atom(a) => {
                *pos += 1;
                classify_atom(a, tok.span)
            }
        }
    }

    let mut forms = Vec::new();
    while pos < tokens.len() {
        forms.push(parse_one(&tokens, &mut pos, 0, limits.max_depth)?);
    }
    Ok(forms)
}

/// Format float canonically matching `sexpr_ast._format_float` (`-0.0` -> `0.0`, NaN rejected).
pub fn format_float(val: f64) -> Result<String, ParseError> {
    if val.is_nan() {
        return Err(ParseError::new(
            "NaN is not permitted in canonical .hcir",
            0,
            0,
        ));
    }
    if val.is_infinite() {
        return Ok(if val.is_sign_positive() {
            "+inf".to_string()
        } else {
            "-inf".to_string()
        });
    }
    let fv = if val == 0.0 { 0.0 } else { val };
    let mut s = format!("{fv}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        s.push_str(".0");
    }
    Ok(s)
}

/// Quote a string preserving valid UTF-8 characters (Sinhala, Tamil, etc.) verbatim.
pub fn quote_str(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format an `SNode` canonically (compact single-line form, deterministic).
pub fn format_canonical(node: &SNode) -> Result<String, ParseError> {
    let mut out = String::new();
    write_canonical(node, &mut out)?;
    Ok(out)
}

fn write_canonical(node: &SNode, out: &mut String) -> Result<(), ParseError> {
    match node {
        SNode::Nil(_) => out.push_str("nil"),
        SNode::Bool(true, _) => out.push_str("true"),
        SNode::Bool(false, _) => out.push_str("false"),
        SNode::Int(v, _) => out.push_str(&v.to_string()),
        SNode::BigInt(s, _) => out.push_str(s),
        SNode::Float(v, _) => out.push_str(&format_float(*v)?),
        SNode::Str(s, _) => out.push_str(&quote_str(s)),
        SNode::Reg(r, _) | SNode::Var(r, _) | SNode::Sym(r, _) => out.push_str(r),
        SNode::Kw(k, _) => {
            out.push(':');
            out.push_str(k);
        }
        SNode::List(items, _) => {
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                write_canonical(item, out)?;
            }
            out.push(')');
        }
    }
    Ok(())
}
