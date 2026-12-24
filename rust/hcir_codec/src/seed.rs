//! Pure-Rust `.hcir` seed-bundle validator & inspector supporting `core-priors`
//! and multilingual `constructions` (`en`, `si`, `ta`, and arbitrary languages).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::ast::{parse_sexprs, ParseError, ParseLimits, SNode};
use crate::value::snode_semantic_digest;

/// Validated metadata summary of a `.hcir` seed bundle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SeedSummary {
    pub version: i64,
    pub bundle_kind: String,
    pub language: Option<String>,
    pub seed_version: Option<String>,
    pub concept_count: usize,
    pub rule_count: usize,
    pub construction_count: usize,
    pub lexical_rule_count: usize,
    pub semantic_digest: String,
    pub unknown_keywords: Vec<String>,
}

fn find_kw<'a>(items: &'a [SNode], name: &str) -> Option<&'a SNode> {
    let mut i = 0;
    while i + 1 < items.len() {
        if let SNode::Kw(k, _) = &items[i] {
            if k == name {
                return Some(&items[i + 1]);
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    None
}

fn collect_all_kws(items: &[SNode], known: &[&str], out: &mut BTreeSet<String>) {
    let mut i = 0;
    while i + 1 < items.len() {
        if let SNode::Kw(k, _) = &items[i] {
            if !known.contains(&k.as_str()) {
                out.insert(k.clone());
            }
            i += 2;
        } else {
            i += 1;
        }
    }
}

/// Parse and strictly validate a `.hcir` seed bundle without mutating any store.
pub fn validate_seed_bundle(src: &str, limits: ParseLimits) -> Result<SeedSummary, ParseError> {
    let forms = parse_sexprs(src, limits)?;
    if forms.len() != 1 {
        return Err(ParseError::new(
            format!(
                "Expected exactly 1 top-level (hcir ...) form, got {}",
                forms.len()
            ),
            1,
            1,
        ));
    }
    let root = &forms[0];
    let head = root.head_sym()?;
    if head != "hcir" {
        return Err(ParseError::new(
            format!("Expected top-level form 'hcir', got '{head}'"),
            root.span().line,
            root.span().col,
        ));
    }
    let SNode::List(root_items, _) = root else {
        unreachable!()
    };

    let version = match find_kw(&root_items[1..], "version") {
        Some(SNode::Int(v, _)) if *v == 1 => *v,
        Some(other) => {
            return Err(ParseError::new(
                format!("Unsupported .hcir header version: {other:?}"),
                other.span().line,
                other.span().col,
            ));
        }
        None => return Err(ParseError::new("Missing :version header", 1, 1)),
    };

    match find_kw(&root_items[1..], "type") {
        Some(SNode::Sym(t, _)) if t == "seed-bundle" => {}
        Some(other) => {
            return Err(ParseError::new(
                format!("Expected :type seed-bundle, got {other:?}"),
                other.span().line,
                other.span().col,
            ));
        }
        None => return Err(ParseError::new("Missing :type header", 1, 1)),
    }

    let mut unknown_kws = BTreeSet::new();
    collect_all_kws(&root_items[1..], &["version", "type"], &mut unknown_kws);

    let bundle = root_items
        .iter()
        .skip(1)
        .find(|n| matches!(n, SNode::List(_, _)) && n.head_sym().ok() == Some("seed-bundle"))
        .ok_or_else(|| ParseError::new("Missing (seed-bundle ...) body", 1, 1))?;
    let SNode::List(bundle_items, _) = bundle else {
        unreachable!()
    };

    let bundle_kind = match find_kw(&bundle_items[1..], "kind") {
        Some(SNode::Sym(k, _)) | Some(SNode::Str(k, _)) => k.clone(),
        _ => {
            return Err(ParseError::new(
                "seed-bundle missing required :kind",
                bundle.span().line,
                bundle.span().col,
            ));
        }
    };
    let language = find_kw(&bundle_items[1..], "language").and_then(|n| match n {
        SNode::Str(s, _) | SNode::Sym(s, _) => Some(s.clone()),
        _ => None,
    });
    let seed_version = find_kw(&bundle_items[1..], "seed-version").and_then(|n| match n {
        SNode::Str(s, _) | SNode::Sym(s, _) => Some(s.clone()),
        _ => None,
    });
    collect_all_kws(
        &bundle_items[1..],
        &[
            "kind",
            "language",
            "seed-version",
            "authority",
            "description",
        ],
        &mut unknown_kws,
    );

    let mut ids = BTreeSet::new();
    let mut concept_count = 0usize;
    let mut rule_count = 0usize;
    let mut construction_count = 0usize;
    let mut lexical_rule_count = 0usize;

    for child in &bundle_items[1..] {
        let SNode::List(c_items, _) = child else {
            continue;
        };
        let c_head = child.head_sym()?;
        match c_head {
            "concepts" => {
                for item in &c_items[1..] {
                    if item.head_sym()? != "concept" {
                        return Err(ParseError::new(
                            "Expected (concept ...) inside (concepts ...)",
                            item.span().line,
                            item.span().col,
                        ));
                    }
                    let SNode::List(ci, _) = item else {
                        unreachable!()
                    };
                    let Some(SNode::Str(id, id_sp)) = ci.get(1) else {
                        return Err(ParseError::new(
                            "concept missing string id",
                            item.span().line,
                            item.span().col,
                        ));
                    };
                    if !ids.insert(format!("concept:{id}")) {
                        return Err(ParseError::new(
                            format!("Duplicate concept id {id:?}"),
                            id_sp.line,
                            id_sp.col,
                        ));
                    }
                    concept_count += 1;
                }
            }
            "rules" => {
                for item in &c_items[1..] {
                    if item.head_sym()? != "rule" {
                        return Err(ParseError::new(
                            "Expected (rule ...) inside (rules ...)",
                            item.span().line,
                            item.span().col,
                        ));
                    }
                    let SNode::List(ri, _) = item else {
                        unreachable!()
                    };
                    let Some(SNode::Str(id, id_sp)) = ri.get(1) else {
                        return Err(ParseError::new(
                            "rule missing string id",
                            item.span().line,
                            item.span().col,
                        ));
                    };
                    if !ids.insert(format!("rule:{id}")) {
                        return Err(ParseError::new(
                            format!("Duplicate rule id {id:?}"),
                            id_sp.line,
                            id_sp.col,
                        ));
                    }
                    rule_count += 1;
                }
            }
            "constructions" => {
                for item in &c_items[1..] {
                    if item.head_sym()? != "construction" {
                        return Err(ParseError::new(
                            "Expected (construction ...) inside (constructions ...)",
                            item.span().line,
                            item.span().col,
                        ));
                    }
                    let SNode::List(ci, _) = item else {
                        unreachable!()
                    };
                    let Some(SNode::Str(name, n_sp)) = ci.get(1) else {
                        return Err(ParseError::new(
                            "construction missing string name",
                            item.span().line,
                            item.span().col,
                        ));
                    };
                    if !ids.insert(format!("construction:{name}")) {
                        return Err(ParseError::new(
                            format!("Duplicate construction name {name:?}"),
                            n_sp.line,
                            n_sp.col,
                        ));
                    }
                    construction_count += 1;
                }
            }
            "lexical-rules" => {
                lexical_rule_count += c_items.len().saturating_sub(1);
            }
            _ => {
                // Unknown optional sections are preserved as forward-compatible extensions!
            }
        }
    }

    let semantic_digest = snode_semantic_digest(root)?;
    Ok(SeedSummary {
        version,
        bundle_kind,
        language,
        seed_version,
        concept_count,
        rule_count,
        construction_count,
        lexical_rule_count,
        semantic_digest,
        unknown_keywords: unknown_kws.into_iter().collect(),
    })
}
