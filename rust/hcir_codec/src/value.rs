//! Lossless typed `.hcir` value bijection and canonical BLAKE3 semantic/exact digests
//! matching `hbllm/hcir/sexpr_digest.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ast::{
    format_float, is_valid_var, normalize_bigint_str, ParseError, SNode, Span,
    FORBIDDEN_LISP_HEADS, REGISTER_NAMES,
};

/// Lossless typed value corresponding to untyped `.hcir` payloads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HcirValue {
    Nil,
    Bool(bool),
    Int(i64),
    /// Exact arbitrary-precision base-10 integer string (canonicalized on encode/digest).
    BigInt(String),
    Float(f64),
    Str(String),
    Reg(String),
    Var(String),
    Sym(String),
    List(Vec<HcirValue>),
    Tuple(Vec<HcirValue>),
    Map(BTreeMap<String, HcirValue>),
}

impl HcirValue {
    /// Encode into a canonical S-expression AST node (rejecting NaN, normalizing `-0.0` -> `0.0`).
    pub fn to_snode(&self) -> Result<SNode, ParseError> {
        let sp = Span::default();
        match self {
            HcirValue::Nil => Ok(SNode::Nil(sp)),
            HcirValue::Bool(b) => Ok(SNode::Bool(*b, sp)),
            HcirValue::Int(i) => Ok(SNode::Int(*i, sp)),
            HcirValue::BigInt(s) => {
                let norm = normalize_bigint_str(s)?;
                if let Ok(i) = norm.parse::<i64>() {
                    Ok(SNode::Int(i, sp))
                } else {
                    Ok(SNode::BigInt(norm, sp))
                }
            }
            HcirValue::Float(f) => {
                if f.is_nan() {
                    return Err(ParseError::new("NaN is not permitted in .hcir", 0, 0));
                }
                Ok(SNode::Float(if *f == 0.0 { 0.0 } else { *f }, sp))
            }
            HcirValue::Str(s) => {
                if REGISTER_NAMES.contains(&s.as_str()) {
                    Ok(SNode::Reg(s.clone(), sp))
                } else if is_valid_var(s) {
                    Ok(SNode::Var(s.clone(), sp))
                } else {
                    Ok(SNode::Str(s.clone(), sp))
                }
            }
            HcirValue::Reg(r) => Ok(SNode::Reg(r.clone(), sp)),
            HcirValue::Var(v) => Ok(SNode::Var(v.clone(), sp)),
            HcirValue::Sym(s) => Ok(SNode::Sym(s.clone(), sp)),
            HcirValue::List(items) => {
                let mut v = Vec::with_capacity(items.len() + 1);
                v.push(SNode::Sym("list".to_string(), sp));
                for item in items {
                    v.push(item.to_snode()?);
                }
                Ok(SNode::List(v, sp))
            }
            HcirValue::Tuple(items) => {
                let mut v = Vec::with_capacity(items.len() + 1);
                v.push(SNode::Sym("tuple".to_string(), sp));
                for item in items {
                    v.push(item.to_snode()?);
                }
                Ok(SNode::List(v, sp))
            }
            HcirValue::Map(map) => {
                let mut v = Vec::with_capacity(map.len() + 1);
                v.push(SNode::Sym("map".to_string(), sp));
                for (k, val) in map {
                    v.push(SNode::List(
                        vec![SNode::Str(k.clone(), sp), val.to_snode()?],
                        sp,
                    ));
                }
                Ok(SNode::List(v, sp))
            }
        }
    }

    /// Decode an untyped `.hcir` S-expression node into `HcirValue`.
    pub fn from_snode(node: &SNode) -> Result<Self, ParseError> {
        match node {
            SNode::Nil(_) => Ok(HcirValue::Nil),
            SNode::Bool(b, _) => Ok(HcirValue::Bool(*b)),
            SNode::Int(i, _) => Ok(HcirValue::Int(*i)),
            SNode::BigInt(s, sp) => {
                let norm = normalize_bigint_str(s)
                    .map_err(|e| ParseError::new(e.message, sp.line, sp.col))?;
                if let Ok(i) = norm.parse::<i64>() {
                    Ok(HcirValue::Int(i))
                } else {
                    Ok(HcirValue::BigInt(norm))
                }
            }
            SNode::Float(f, sp) => {
                if f.is_nan() {
                    return Err(ParseError::new(
                        "NaN is not permitted in .hcir",
                        sp.line,
                        sp.col,
                    ));
                }
                Ok(HcirValue::Float(if *f == 0.0 { 0.0 } else { *f }))
            }
            SNode::Str(s, _) => Ok(HcirValue::Str(s.clone())),
            SNode::Reg(r, _) => Ok(HcirValue::Reg(r.clone())),
            SNode::Var(v, _) => Ok(HcirValue::Var(v.clone())),
            SNode::Sym(s, _) => Ok(HcirValue::Sym(s.clone())),
            SNode::Kw(k, sp) => Err(ParseError::new(
                format!("Unexpected keyword :{k} in value position"),
                sp.line,
                sp.col,
            )),
            SNode::List(items, sp) => {
                let Some(first) = items.first() else {
                    return Err(ParseError::new(
                        "Empty '()' is not valid in untyped value position",
                        sp.line,
                        sp.col,
                    ));
                };
                let SNode::Sym(head, hsp) = first else {
                    return Err(ParseError::new(
                        "Expected symbolic head in value container",
                        first.span().line,
                        first.span().col,
                    ));
                };
                if FORBIDDEN_LISP_HEADS.contains(&head.as_str()) {
                    return Err(ParseError::new(
                        format!("Lisp form '{head}' is forbidden by ADR 007 Rule 0"),
                        hsp.line,
                        hsp.col,
                    ));
                }
                match head.as_str() {
                    "list" => {
                        let mut out = Vec::with_capacity(items.len() - 1);
                        for item in &items[1..] {
                            out.push(Self::from_snode(item)?);
                        }
                        Ok(HcirValue::List(out))
                    }
                    "tuple" => {
                        let mut out = Vec::with_capacity(items.len() - 1);
                        for item in &items[1..] {
                            out.push(Self::from_snode(item)?);
                        }
                        Ok(HcirValue::Tuple(out))
                    }
                    "map" | "pattern-map" => {
                        let mut out = BTreeMap::new();
                        for pair in &items[1..] {
                            let SNode::List(kv, psp) = pair else {
                                return Err(ParseError::new(
                                    "Expected (key value) pair in map",
                                    pair.span().line,
                                    pair.span().col,
                                ));
                            };
                            if kv.len() != 2 {
                                return Err(ParseError::new(
                                    "Expected (key value) pair in map",
                                    psp.line,
                                    psp.col,
                                ));
                            }
                            let key = match &kv[0] {
                                SNode::Str(s, _) | SNode::Sym(s, _) => s.clone(),
                                other => {
                                    return Err(ParseError::new(
                                        "Map key must be string or symbol",
                                        other.span().line,
                                        other.span().col,
                                    ));
                                }
                            };
                            out.insert(key, Self::from_snode(&kv[1])?);
                        }
                        Ok(HcirValue::Map(out))
                    }
                    other => Err(ParseError::new(
                        format!("Unsupported form '{other}' in untyped value position"),
                        hsp.line,
                        hsp.col,
                    )),
                }
            }
        }
    }

    /// Convert to canonical tagged JSON matching `sexpr_digest._norm_digest_val`.
    pub fn to_digest_json(&self) -> Result<serde_json::Value, ParseError> {
        use serde_json::json;
        match self {
            HcirValue::Nil => Ok(json!(["nil"])),
            HcirValue::Bool(b) => Ok(json!(["bool", b])),
            HcirValue::Int(i) => Ok(json!(["int", i])),
            HcirValue::BigInt(s) => {
                let norm = normalize_bigint_str(s)?;
                if let Ok(i) = norm.parse::<i64>() {
                    Ok(json!(["int", i]))
                } else {
                    Ok(json!(["bigint", norm]))
                }
            }
            HcirValue::Float(f) => {
                if f.is_nan() {
                    return Err(ParseError::new("NaN cannot be digested", 0, 0));
                }
                Ok(json!(["float", format_float(*f)?]))
            }
            HcirValue::Str(s) | HcirValue::Reg(s) | HcirValue::Var(s) | HcirValue::Sym(s) => {
                Ok(json!(["str", s]))
            }
            HcirValue::List(items) => {
                let mut arr = Vec::with_capacity(items.len());
                for item in items {
                    arr.push(item.to_digest_json()?);
                }
                Ok(json!(["list", arr]))
            }
            HcirValue::Tuple(items) => {
                let mut arr = Vec::with_capacity(items.len());
                for item in items {
                    arr.push(item.to_digest_json()?);
                }
                Ok(json!(["tuple", arr]))
            }
            HcirValue::Map(map) => {
                let mut entries = Vec::with_capacity(map.len());
                for (k, v) in map {
                    entries.push(json!([k, v.to_digest_json()?]));
                }
                Ok(json!(["map", entries]))
            }
        }
    }

    /// Canonical 64-hex BLAKE3 digest of this value (matches Python `sexpr_digest` for arbitrary-precision ints).
    pub fn semantic_digest(&self) -> Result<String, ParseError> {
        let mut bytes = Vec::new();
        self.write_digest_bytes(&mut bytes)?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }

    fn write_digest_bytes(&self, out: &mut Vec<u8>) -> Result<(), ParseError> {
        match self {
            HcirValue::Nil => out.extend_from_slice(br#"["nil"]"#),
            HcirValue::Bool(true) => out.extend_from_slice(br#"["bool",true]"#),
            HcirValue::Bool(false) => out.extend_from_slice(br#"["bool",false]"#),
            HcirValue::Int(i) => {
                out.extend_from_slice(br#"["int","#);
                out.extend_from_slice(i.to_string().as_bytes());
                out.push(b']');
            }
            HcirValue::BigInt(s) => {
                let norm = normalize_bigint_str(s)?;
                out.extend_from_slice(br#"["int","#);
                out.extend_from_slice(norm.as_bytes());
                out.push(b']');
            }
            HcirValue::Float(f) => {
                if f.is_nan() {
                    return Err(ParseError::new("NaN cannot be digested", 0, 0));
                }
                let fs = serde_json::to_string(&format_float(*f)?)
                    .map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
                out.extend_from_slice(br#"["float","#);
                out.extend_from_slice(fs.as_bytes());
                out.push(b']');
            }
            HcirValue::Str(s) | HcirValue::Reg(s) | HcirValue::Var(s) | HcirValue::Sym(s) => {
                let es =
                    serde_json::to_string(s).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
                out.extend_from_slice(br#"["str","#);
                out.extend_from_slice(es.as_bytes());
                out.push(b']');
            }
            HcirValue::List(items) => {
                out.extend_from_slice(br#"["list",["#);
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    item.write_digest_bytes(out)?;
                }
                out.extend_from_slice(b"]]");
            }
            HcirValue::Tuple(items) => {
                out.extend_from_slice(br#"["tuple",["#);
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    item.write_digest_bytes(out)?;
                }
                out.extend_from_slice(b"]]");
            }
            HcirValue::Map(map) => {
                out.extend_from_slice(br#"["map",["#);
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(b',');
                    }
                    let ek = serde_json::to_string(k)
                        .map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
                    out.push(b'[');
                    out.extend_from_slice(ek.as_bytes());
                    out.push(b',');
                    v.write_digest_bytes(out)?;
                    out.push(b']');
                }
                out.extend_from_slice(b"]]");
            }
        }
        Ok(())
    }
}

/// Canonical 64-hex BLAKE3 digest of an S-expression AST node (ignores source spans!).
pub fn snode_semantic_digest(node: &SNode) -> Result<String, ParseError> {
    let mut bytes = Vec::new();
    write_snode_digest_bytes(node, &mut bytes)?;
    Ok(blake3::hash(&bytes).to_hex().to_string())
}

fn write_snode_digest_bytes(node: &SNode, out: &mut Vec<u8>) -> Result<(), ParseError> {
    let push_tagged_str = |tag: &str, s: &str, buf: &mut Vec<u8>| -> Result<(), ParseError> {
        let es = serde_json::to_string(s).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
        buf.extend_from_slice(b"[\"");
        buf.extend_from_slice(tag.as_bytes());
        buf.extend_from_slice(b"\",");
        buf.extend_from_slice(es.as_bytes());
        buf.push(b']');
        Ok(())
    };
    match node {
        SNode::Nil(_) => out.extend_from_slice(br#"["nil"]"#),
        SNode::Bool(true, _) => out.extend_from_slice(br#"["bool",true]"#),
        SNode::Bool(false, _) => out.extend_from_slice(br#"["bool",false]"#),
        SNode::Int(i, _) => {
            out.extend_from_slice(br#"["int","#);
            out.extend_from_slice(i.to_string().as_bytes());
            out.push(b']');
        }
        SNode::BigInt(s, sp) => {
            let norm =
                normalize_bigint_str(s).map_err(|e| ParseError::new(e.message, sp.line, sp.col))?;
            out.extend_from_slice(br#"["int","#);
            out.extend_from_slice(norm.as_bytes());
            out.push(b']');
        }
        SNode::Float(f, _) => push_tagged_str("float", &format_float(*f)?, out)?,
        SNode::Str(s, _) => push_tagged_str("str", s, out)?,
        SNode::Reg(r, _) => push_tagged_str("reg", r, out)?,
        SNode::Var(v, _) => push_tagged_str("var", v, out)?,
        SNode::Kw(k, _) => push_tagged_str("kw", k, out)?,
        SNode::Sym(s, _) => push_tagged_str("sym", s, out)?,
        SNode::List(items, _) => {
            out.extend_from_slice(br#"["list",["#);
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_snode_digest_bytes(item, out)?;
            }
            out.extend_from_slice(b"]]");
        }
    }
    Ok(())
}

/// Exact 64-hex BLAKE3 digest of raw UTF-8 `.hcir` bytes.
pub fn exact_bytes_digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}
