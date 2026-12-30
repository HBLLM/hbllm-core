//! Typed `.hcir` S-expression IR bijection, version/feature validation,
//! optional extension preservation, exact/semantic BLAKE3 digests, and
//! bounded-width multiline pretty formatter (`G01`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ast::{
    format_canonical, format_float, parse_sexprs, quote_str, ParseError, ParseLimits, SNode, Span,
};
use crate::bytecode::{Instruction, InstructionStream, Opcode};
use crate::value::{exact_bytes_digest, snode_semantic_digest, HcirValue};

/// Supported `.hcir` typed document schema version.
pub const HCIR_DOCUMENT_VERSION: u64 = 1;

/// Default multiline formatting target column width matching Python's `_render_snode`.
pub const DEFAULT_MAX_WIDTH: usize = 88;

/// Multiline S-expression heads formatted across indented lines.
///
/// Includes the full Python `_MULTILINE_HEADS` set from `hbllm/hcir/sexpr.py` plus
/// Rust typed-IR heads so pretty-printing matches Python layout semantics without
/// changing canonical single-line digests.
pub const MULTILINE_HEADS: &[&str] = &[
    // Python `hbllm/hcir/sexpr.py::_MULTILINE_HEADS`
    "hcir",
    "seed-bundle",
    "stream",
    "pattern",
    "nodes",
    "edges",
    "any-of",
    "none-of",
    "skill",
    "procedure",
    "rule",
    "construction",
    "concept",
    "adaptive-membership",
    "node-record",
    "composition-policy",
    "edge-def",
    "meta",
    "params",
    "body",
    "compiled-template",
    "concepts",
    "rules",
    "skills",
    "constructions",
    "lexical-rules",
    "slot-constraints",
    "semantic-mapping",
    // Rust typed-IR heads
    "hcir-doc",
    "concept-node",
    "procedure-node",
    "skill-node",
    "rule-node",
    "construction-node",
    "adaptive-membership-node",
    "edge-record",
    "graph-pattern",
    "fuzzy-expr",
    "node-pat",
    "edge-pat",
    "instruction-stream",
    "instructions",
    "ins",
    "extensions",
];

/// Graph pattern node matcher.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodePattern {
    pub var: String,
    #[serde(default)]
    pub node_type: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub attributes: BTreeMap<String, HcirValue>,
    #[serde(default)]
    pub fuzzy_memberships: BTreeMap<String, f64>,
}

/// Graph pattern edge matcher.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgePattern {
    pub source: String,
    #[serde(default)]
    pub edge_type: Option<String>,
    pub target: String,
    #[serde(default)]
    pub min_weight: Option<f64>,
    #[serde(default)]
    pub min_semantic_degree: Option<f64>,
}

/// Typed `GraphPattern` matching `hbllm.hcir.unification.GraphPattern`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphPattern {
    #[serde(default)]
    pub nodes: Vec<NodePattern>,
    #[serde(default)]
    pub edges: Vec<EdgePattern>,
}

/// Declarative fuzzy expression AST (zero Python/skfuzzy).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FuzzyExpr {
    Literal { degree: f64 },
    Atom { name: String },
    Not { arg: Box<FuzzyExpr> },
    And { args: Vec<FuzzyExpr> },
    Or { args: Vec<FuzzyExpr> },
    Hedge { hedge: String, arg: Box<FuzzyExpr> },
}

impl FuzzyExpr {
    pub fn validate(&self) -> Result<(), ParseError> {
        match self {
            FuzzyExpr::Literal { degree } => {
                if !degree.is_finite() || !(0.0..=1.0).contains(degree) {
                    return Err(ParseError::new(
                        "FuzzyExpr::Literal degree must be finite in [0.0, 1.0]",
                        0,
                        0,
                    ));
                }
                Ok(())
            }
            FuzzyExpr::Atom { name } => {
                if name.is_empty() {
                    return Err(ParseError::new(
                        "FuzzyExpr::Atom requires non-empty name",
                        0,
                        0,
                    ));
                }
                Ok(())
            }
            FuzzyExpr::Not { arg } | FuzzyExpr::Hedge { arg, .. } => arg.validate(),
            FuzzyExpr::And { args } | FuzzyExpr::Or { args } => {
                for a in args {
                    a.validate()?;
                }
                Ok(())
            }
        }
    }
}

/// Supported typed HCIR node discriminants.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcirNodeKind {
    Concept,
    Procedure,
    Skill,
    LearnedRule,
    Construction,
    AdaptiveMembership,
    Generic,
}

impl HcirNodeKind {
    fn head(self) -> &'static str {
        match self {
            Self::Concept => "concept-node",
            Self::Procedure => "procedure-node",
            Self::Skill => "skill-node",
            Self::LearnedRule => "rule-node",
            Self::Construction => "construction-node",
            Self::AdaptiveMembership => "adaptive-membership-node",
            Self::Generic => "generic-node",
        }
    }

    fn from_head(head: &str) -> Option<Self> {
        match head {
            "concept-node" => Some(Self::Concept),
            "procedure-node" => Some(Self::Procedure),
            "skill-node" => Some(Self::Skill),
            "rule-node" => Some(Self::LearnedRule),
            "construction-node" => Some(Self::Construction),
            "adaptive-membership-node" => Some(Self::AdaptiveMembership),
            "generic-node" => Some(Self::Generic),
            _ => None,
        }
    }
}

/// Typed HCIR node record with metadata and unknown-field preservation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HcirNodeRecord {
    pub id: String,
    pub kind: HcirNodeKind,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub properties: BTreeMap<String, HcirValue>,
    #[serde(default)]
    pub extra_fields: BTreeMap<String, serde_json::Value>,
}

/// Typed HCIR directed/hyperedge record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HcirEdgeRecord {
    pub id: String,
    pub edge_type: String,
    pub sources: Vec<String>,
    pub targets: Vec<String>,
    #[serde(default = "default_edge_weight")]
    pub weight: f64,
    #[serde(default)]
    pub properties: BTreeMap<String, HcirValue>,
}

fn default_edge_weight() -> f64 {
    1.0
}

/// Discriminated body inside a versioned `HcirDocument`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "body_kind", rename_all = "snake_case")]
pub enum HcirBody {
    Node(HcirNodeRecord),
    Edge(HcirEdgeRecord),
    Pattern(GraphPattern),
    Fuzzy(FuzzyExpr),
    Stream(InstructionStream),
    Value(HcirValue),
}

/// Versioned `.hcir` document carrying `required_features` and unknown `optional_extensions`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HcirDocument {
    pub version: u64,
    #[serde(default)]
    pub required_features: Vec<String>,
    #[serde(default)]
    pub optional_extensions: BTreeMap<String, serde_json::Value>,
    pub body: HcirBody,
}

impl HcirDocument {
    pub fn new(body: HcirBody) -> Self {
        Self {
            version: HCIR_DOCUMENT_VERSION,
            required_features: Vec::new(),
            optional_extensions: BTreeMap::new(),
            body,
        }
    }

    pub fn to_snode(&self) -> Result<SNode, ParseError> {
        let sp = Span::default();
        let mut items = vec![
            SNode::Sym("hcir-doc".to_string(), sp),
            SNode::Kw("version".to_string(), sp),
            SNode::Int(self.version as i64, sp),
        ];
        if !self.required_features.is_empty() {
            items.push(SNode::Kw("required-features".to_string(), sp));
            items.push(SNode::List(
                self.required_features
                    .iter()
                    .map(|f| SNode::Str(f.clone(), sp))
                    .collect(),
                sp,
            ));
        }
        if !self.optional_extensions.is_empty() {
            let mut ext_items = vec![SNode::Sym("extensions".to_string(), sp)];
            for (k, v) in &self.optional_extensions {
                let raw =
                    serde_json::to_string(v).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
                ext_items.push(SNode::List(
                    vec![SNode::Str(k.clone(), sp), SNode::Str(raw, sp)],
                    sp,
                ));
            }
            items.push(SNode::List(ext_items, sp));
        }
        items.push(encode_body(&self.body)?);
        Ok(SNode::List(items, sp))
    }

    pub fn from_snode(node: &SNode, supported_features: &[&str]) -> Result<Self, ParseError> {
        let SNode::List(items, sp) = node else {
            return Err(ParseError::new(
                "Expected (hcir-doc ...) list",
                node.span().line,
                node.span().col,
            ));
        };
        let Some(SNode::Sym(head, _)) = items.first() else {
            return Err(ParseError::new(
                "Expected symbolic head 'hcir-doc'",
                sp.line,
                sp.col,
            ));
        };
        if head != "hcir-doc" {
            return Err(ParseError::new(
                format!("Expected 'hcir-doc' head, got {head:?}"),
                sp.line,
                sp.col,
            ));
        }
        let mut version: Option<u64> = None;
        let mut required_features: Vec<String> = Vec::new();
        let mut optional_extensions: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let mut body: Option<HcirBody> = None;

        let mut i = 1;
        while i < items.len() {
            match &items[i] {
                SNode::Kw(k, ksp) if k == "version" => {
                    i += 1;
                    let Some(SNode::Int(v, _)) = items.get(i) else {
                        return Err(ParseError::new(
                            ":version requires an integer",
                            ksp.line,
                            ksp.col,
                        ));
                    };
                    if *v < 0 {
                        return Err(ParseError::new(
                            format!("Invalid negative version {v}"),
                            ksp.line,
                            ksp.col,
                        ));
                    }
                    version = Some(*v as u64);
                }
                SNode::Kw(k, ksp) if k == "required-features" => {
                    i += 1;
                    let Some(SNode::List(feats, _)) = items.get(i) else {
                        return Err(ParseError::new(
                            ":required-features requires a list of strings",
                            ksp.line,
                            ksp.col,
                        ));
                    };
                    for f in feats {
                        match f {
                            SNode::Str(s, _) => required_features.push(s.clone()),
                            other => {
                                return Err(ParseError::new(
                                    "required-features entry must be string",
                                    other.span().line,
                                    other.span().col,
                                ));
                            }
                        }
                    }
                }
                SNode::List(sub, _) if matches!(sub.first(), Some(SNode::Sym(h, _)) if h == "extensions") => {
                    for pair in &sub[1..] {
                        let SNode::List(kv, psp) = pair else {
                            return Err(ParseError::new(
                                "Expected (key json-str) in (extensions ...)",
                                pair.span().line,
                                pair.span().col,
                            ));
                        };
                        if kv.len() != 2 {
                            return Err(ParseError::new(
                                "Expected (key json-str) in (extensions ...)",
                                psp.line,
                                psp.col,
                            ));
                        }
                        let (SNode::Str(ek, _), SNode::Str(ev, _)) = (&kv[0], &kv[1]) else {
                            return Err(ParseError::new(
                                "Extension key and payload must be strings",
                                psp.line,
                                psp.col,
                            ));
                        };
                        let parsed_v: serde_json::Value = serde_json::from_str(ev)
                            .map_err(|e| ParseError::new(e.to_string(), psp.line, psp.col))?;
                        optional_extensions.insert(ek.clone(), parsed_v);
                    }
                }
                other => {
                    if body.is_some() {
                        return Err(ParseError::new(
                            "Multiple bodies in (hcir-doc ...)",
                            other.span().line,
                            other.span().col,
                        ));
                    }
                    body = Some(decode_body(other)?);
                }
            }
            i += 1;
        }

        let ver = version.ok_or_else(|| {
            ParseError::new("Missing :version in (hcir-doc ...)", sp.line, sp.col)
        })?;
        if ver != HCIR_DOCUMENT_VERSION {
            return Err(ParseError::new(
                format!("Unsupported hcir-doc version {ver}; expected {HCIR_DOCUMENT_VERSION}"),
                sp.line,
                sp.col,
            ));
        }
        for feat in &required_features {
            if !supported_features.contains(&feat.as_str()) {
                return Err(ParseError::new(
                    format!("Unsupported required feature {feat:?}"),
                    sp.line,
                    sp.col,
                ));
            }
        }
        let body =
            body.ok_or_else(|| ParseError::new("Missing body in (hcir-doc ...)", sp.line, sp.col))?;
        Ok(Self {
            version: ver,
            required_features,
            optional_extensions,
            body,
        })
    }
}

fn encode_kv_hcir_map(head: &str, map: &BTreeMap<String, HcirValue>) -> Result<SNode, ParseError> {
    let sp = Span::default();
    let mut items = vec![SNode::Sym(head.to_string(), sp)];
    for (k, v) in map {
        items.push(SNode::List(
            vec![SNode::Str(k.clone(), sp), v.to_snode()?],
            sp,
        ));
    }
    Ok(SNode::List(items, sp))
}

fn decode_kv_hcir_map(items: &[SNode]) -> Result<BTreeMap<String, HcirValue>, ParseError> {
    let mut out = BTreeMap::new();
    for pair in items {
        let SNode::List(kv, psp) = pair else {
            return Err(ParseError::new(
                "Expected (key value) pair",
                pair.span().line,
                pair.span().col,
            ));
        };
        if kv.len() != 2 {
            return Err(ParseError::new(
                "Expected (key value) pair",
                psp.line,
                psp.col,
            ));
        }
        let SNode::Str(k, _) = &kv[0] else {
            return Err(ParseError::new("Map key must be string", psp.line, psp.col));
        };
        out.insert(k.clone(), HcirValue::from_snode(&kv[1])?);
    }
    Ok(out)
}

fn encode_body(body: &HcirBody) -> Result<SNode, ParseError> {
    let sp = Span::default();
    match body {
        HcirBody::Node(n) => {
            let mut items = vec![
                SNode::Sym(n.kind.head().to_string(), sp),
                SNode::Str(n.id.clone(), sp),
            ];
            if !n.label.is_empty() {
                items.push(SNode::Kw("label".to_string(), sp));
                items.push(SNode::Str(n.label.clone(), sp));
            }
            if let Some(conf) = n.confidence {
                if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
                    return Err(ParseError::new(
                        "Node confidence must be finite in [0.0, 1.0]",
                        0,
                        0,
                    ));
                }
                items.push(SNode::Kw("confidence".to_string(), sp));
                items.push(SNode::Float(conf, sp));
            }
            if !n.tags.is_empty() {
                items.push(SNode::Kw("tags".to_string(), sp));
                items.push(SNode::List(
                    n.tags.iter().map(|t| SNode::Str(t.clone(), sp)).collect(),
                    sp,
                ));
            }
            if !n.properties.is_empty() {
                items.push(encode_kv_hcir_map("props", &n.properties)?);
            }
            if !n.extra_fields.is_empty() {
                let raw = serde_json::to_string(&n.extra_fields)
                    .map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
                items.push(SNode::List(
                    vec![
                        SNode::Sym("extra-fields".to_string(), sp),
                        SNode::Str(raw, sp),
                    ],
                    sp,
                ));
            }
            Ok(SNode::List(items, sp))
        }
        HcirBody::Edge(e) => {
            if !e.weight.is_finite() {
                return Err(ParseError::new("Edge weight must be finite", 0, 0));
            }
            let mut items = vec![
                SNode::Sym("edge-record".to_string(), sp),
                SNode::Str(e.id.clone(), sp),
                SNode::Kw("type".to_string(), sp),
                SNode::Str(e.edge_type.clone(), sp),
                SNode::Kw("sources".to_string(), sp),
                SNode::List(
                    e.sources
                        .iter()
                        .map(|s| SNode::Str(s.clone(), sp))
                        .collect(),
                    sp,
                ),
                SNode::Kw("targets".to_string(), sp),
                SNode::List(
                    e.targets
                        .iter()
                        .map(|t| SNode::Str(t.clone(), sp))
                        .collect(),
                    sp,
                ),
                SNode::Kw("weight".to_string(), sp),
                SNode::Float(e.weight, sp),
            ];
            if !e.properties.is_empty() {
                items.push(encode_kv_hcir_map("props", &e.properties)?);
            }
            Ok(SNode::List(items, sp))
        }
        HcirBody::Pattern(p) => encode_graph_pattern(p),
        HcirBody::Fuzzy(f) => {
            f.validate()?;
            Ok(SNode::List(
                vec![
                    SNode::Sym("fuzzy-expr".to_string(), sp),
                    encode_fuzzy_expr(f)?,
                ],
                sp,
            ))
        }
        HcirBody::Stream(s) => encode_instruction_stream(s),
        HcirBody::Value(v) => Ok(SNode::List(
            vec![SNode::Sym("value".to_string(), sp), v.to_snode()?],
            sp,
        )),
    }
}

fn decode_body(node: &SNode) -> Result<HcirBody, ParseError> {
    let SNode::List(items, sp) = node else {
        return Err(ParseError::new(
            "Expected typed body list in (hcir-doc ...)",
            node.span().line,
            node.span().col,
        ));
    };
    let Some(SNode::Sym(head, _)) = items.first() else {
        return Err(ParseError::new(
            "Expected symbolic body head",
            sp.line,
            sp.col,
        ));
    };
    if let Some(kind) = HcirNodeKind::from_head(head) {
        let Some(SNode::Str(id, _)) = items.get(1) else {
            return Err(ParseError::new(
                format!("{head} requires string id"),
                sp.line,
                sp.col,
            ));
        };
        let mut label = String::new();
        let mut tags = Vec::new();
        let mut confidence = None;
        let mut properties = BTreeMap::new();
        let mut extra_fields = BTreeMap::new();
        let mut i = 2;
        while i < items.len() {
            match &items[i] {
                SNode::Kw(k, ksp) if k == "label" => {
                    i += 1;
                    let Some(SNode::Str(s, _)) = items.get(i) else {
                        return Err(ParseError::new(":label expects string", ksp.line, ksp.col));
                    };
                    label = s.clone();
                }
                SNode::Kw(k, ksp) if k == "confidence" => {
                    i += 1;
                    let Some(SNode::Float(f, _)) = items.get(i) else {
                        return Err(ParseError::new(
                            ":confidence expects float",
                            ksp.line,
                            ksp.col,
                        ));
                    };
                    if !f.is_finite() || !(0.0..=1.0).contains(f) {
                        return Err(ParseError::new(
                            "Node confidence must be finite in [0.0, 1.0]",
                            ksp.line,
                            ksp.col,
                        ));
                    }
                    confidence = Some(*f);
                }
                SNode::Kw(k, ksp) if k == "tags" => {
                    i += 1;
                    let Some(SNode::List(ts, _)) = items.get(i) else {
                        return Err(ParseError::new(":tags expects list", ksp.line, ksp.col));
                    };
                    for t in ts {
                        match t {
                            SNode::Str(s, _) => tags.push(s.clone()),
                            other => {
                                return Err(ParseError::new(
                                    "tag must be string",
                                    other.span().line,
                                    other.span().col,
                                ));
                            }
                        }
                    }
                }
                SNode::List(sub, _) if matches!(sub.first(), Some(SNode::Sym(h, _)) if h == "props") =>
                {
                    properties = decode_kv_hcir_map(&sub[1..])?;
                }
                SNode::List(sub, psp) if matches!(sub.first(), Some(SNode::Sym(h, _)) if h == "extra-fields") =>
                {
                    let Some(SNode::Str(raw, _)) = sub.get(1) else {
                        return Err(ParseError::new(
                            "extra-fields expects JSON string",
                            psp.line,
                            psp.col,
                        ));
                    };
                    extra_fields = serde_json::from_str(raw)
                        .map_err(|e| ParseError::new(e.to_string(), psp.line, psp.col))?;
                }
                other => {
                    return Err(ParseError::new(
                        format!("Unexpected node clause {other:?}"),
                        other.span().line,
                        other.span().col,
                    ));
                }
            }
            i += 1;
        }
        return Ok(HcirBody::Node(HcirNodeRecord {
            id: id.clone(),
            kind,
            label,
            tags,
            confidence,
            properties,
            extra_fields,
        }));
    }

    match head.as_str() {
        "edge-record" => {
            let Some(SNode::Str(id, _)) = items.get(1) else {
                return Err(ParseError::new(
                    "edge-record requires string id",
                    sp.line,
                    sp.col,
                ));
            };
            let mut edge_type = None;
            let mut sources = Vec::new();
            let mut targets = Vec::new();
            let mut weight = 1.0;
            let mut properties = BTreeMap::new();
            let mut i = 2;
            while i < items.len() {
                match &items[i] {
                    SNode::Kw(k, ksp) if k == "type" => {
                        i += 1;
                        let Some(SNode::Str(s, _)) = items.get(i) else {
                            return Err(ParseError::new(":type expects string", ksp.line, ksp.col));
                        };
                        edge_type = Some(s.clone());
                    }
                    SNode::Kw(k, ksp) if k == "sources" => {
                        i += 1;
                        let Some(SNode::List(ls, _)) = items.get(i) else {
                            return Err(ParseError::new(
                                ":sources expects list",
                                ksp.line,
                                ksp.col,
                            ));
                        };
                        for item in ls {
                            match item {
                                SNode::Str(s, _) => sources.push(s.clone()),
                                other => {
                                    return Err(ParseError::new(
                                        "source id must be string",
                                        other.span().line,
                                        other.span().col,
                                    ));
                                }
                            }
                        }
                    }
                    SNode::Kw(k, ksp) if k == "targets" => {
                        i += 1;
                        let Some(SNode::List(ls, _)) = items.get(i) else {
                            return Err(ParseError::new(
                                ":targets expects list",
                                ksp.line,
                                ksp.col,
                            ));
                        };
                        for item in ls {
                            match item {
                                SNode::Str(s, _) => targets.push(s.clone()),
                                other => {
                                    return Err(ParseError::new(
                                        "target id must be string",
                                        other.span().line,
                                        other.span().col,
                                    ));
                                }
                            }
                        }
                    }
                    SNode::Kw(k, ksp) if k == "weight" => {
                        i += 1;
                        let Some(SNode::Float(f, _)) = items.get(i) else {
                            return Err(ParseError::new(
                                ":weight expects float",
                                ksp.line,
                                ksp.col,
                            ));
                        };
                        if !f.is_finite() {
                            return Err(ParseError::new(
                                "Edge weight must be finite",
                                ksp.line,
                                ksp.col,
                            ));
                        }
                        weight = *f;
                    }
                    SNode::List(sub, _) if matches!(sub.first(), Some(SNode::Sym(h, _)) if h == "props") =>
                    {
                        properties = decode_kv_hcir_map(&sub[1..])?;
                    }
                    other => {
                        return Err(ParseError::new(
                            format!("Unexpected edge-record clause {other:?}"),
                            other.span().line,
                            other.span().col,
                        ));
                    }
                }
                i += 1;
            }
            let edge_type = edge_type
                .ok_or_else(|| ParseError::new("edge-record requires :type", sp.line, sp.col))?;
            Ok(HcirBody::Edge(HcirEdgeRecord {
                id: id.clone(),
                edge_type,
                sources,
                targets,
                weight,
                properties,
            }))
        }
        "graph-pattern" => {
            if items.len() == 2 {
                if let SNode::Str(raw, _) = &items[1] {
                    let p: GraphPattern = serde_json::from_str(raw)
                        .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?;
                    return Ok(HcirBody::Pattern(p));
                }
            }
            Ok(HcirBody::Pattern(decode_graph_pattern(&items[1..], *sp)?))
        }
        "fuzzy-expr" => {
            let Some(arg) = items.get(1) else {
                return Err(ParseError::new(
                    "fuzzy-expr expects expression or legacy JSON string",
                    sp.line,
                    sp.col,
                ));
            };
            let f = if items.len() == 2 {
                if let SNode::Str(raw, _) = arg {
                    serde_json::from_str(raw)
                        .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?
                } else {
                    decode_fuzzy_expr(arg)?
                }
            } else {
                return Err(ParseError::new(
                    "fuzzy-expr expects exactly one operand",
                    sp.line,
                    sp.col,
                ));
            };
            f.validate()?;
            Ok(HcirBody::Fuzzy(f))
        }
        "instruction-stream" => {
            if items.len() == 2 {
                if let SNode::Str(raw, _) = &items[1] {
                    let s: InstructionStream = serde_json::from_str(raw)
                        .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?;
                    return Ok(HcirBody::Stream(s));
                }
            }
            Ok(HcirBody::Stream(decode_instruction_stream(
                &items[1..],
                *sp,
            )?))
        }
        "value" => {
            let Some(vnode) = items.get(1) else {
                return Err(ParseError::new("value requires payload", sp.line, sp.col));
            };
            Ok(HcirBody::Value(HcirValue::from_snode(vnode)?))
        }
        other => Err(ParseError::new(
            format!("Unknown hcir-doc body head {other:?}"),
            sp.line,
            sp.col,
        )),
    }
}

/// Encode a typed `HcirDocument` into canonical `.hcir` S-expression text.
pub fn encode_hcir_document(doc: &HcirDocument, multiline: bool) -> Result<String, ParseError> {
    let snode = doc.to_snode()?;
    if multiline {
        format_hcir_multiline(&snode, DEFAULT_MAX_WIDTH)
    } else {
        format_canonical(&snode)
    }
}

/// Parse and validate a typed `HcirDocument` from `.hcir` text.
pub fn decode_hcir_document(
    src: &str,
    limits: ParseLimits,
    supported_features: &[&str],
) -> Result<HcirDocument, ParseError> {
    let forms = parse_sexprs(src, limits)?;
    if forms.len() != 1 {
        return Err(ParseError::new(
            format!("Expected exactly 1 hcir-doc form, got {}", forms.len()),
            0,
            0,
        ));
    }
    HcirDocument::from_snode(&forms[0], supported_features)
}

/// Bounded-width multiline pretty printer for `.hcir` S-expressions.
/// Preserves semantic digest identically to `format_canonical`.
pub fn format_hcir_multiline(node: &SNode, max_width: usize) -> Result<String, ParseError> {
    render_node(node, 0, max_width)
}

fn can_render_inline(node: &SNode) -> bool {
    let SNode::List(items, _) = node else {
        return true;
    };
    if matches!(items.first(), Some(SNode::Sym(h, _)) if MULTILINE_HEADS.contains(&h.as_str())) {
        return false;
    }
    items.iter().all(|c| match c {
        SNode::List(sub, _) => {
            !matches!(sub.first(), Some(SNode::Sym(h, _)) if MULTILINE_HEADS.contains(&h.as_str()))
        }
        _ => true,
    })
}

fn render_node(node: &SNode, indent: usize, max_width: usize) -> Result<String, ParseError> {
    let SNode::List(items, _) = node else {
        return render_atom_or_compact(node);
    };
    if items.is_empty() {
        return Ok("()".to_string());
    }
    if can_render_inline(node) {
        let single = format_canonical(node)?;
        if indent + single.len() <= max_width {
            return Ok(single);
        }
    }
    let pad = " ".repeat(indent + 2);
    let mut out = String::new();
    out.push('(');
    let mut idx = 0usize;
    if matches!(items[0], SNode::Sym(_, _)) {
        out.push_str(&render_atom_or_compact(&items[0])?);
        idx = 1;
        // Keep short inline label/name right after head on line 0 (matches Python `_group_list_entries`).
        if idx < items.len() && !matches!(items[idx], SNode::Kw(_, _) | SNode::List(_, _)) {
            out.push(' ');
            out.push_str(&render_atom_or_compact(&items[idx])?);
            idx += 1;
        }
    }
    while idx < items.len() {
        out.push('\n');
        out.push_str(&pad);
        let is_flag_kw = matches!(
            &items[idx],
            SNode::Kw(k, _) if matches!(k.as_str(), "no-capability" | "no-pattern" | "empty")
        );
        if matches!(items[idx], SNode::Kw(_, _)) && !is_flag_kw && idx + 1 < items.len() {
            out.push_str(&render_atom_or_compact(&items[idx])?);
            out.push(' ');
            out.push_str(&render_node(&items[idx + 1], indent + 2, max_width)?);
            idx += 2;
        } else {
            out.push_str(&render_node(&items[idx], indent + 2, max_width)?);
            idx += 1;
        }
    }
    out.push(')');
    Ok(out)
}

fn render_atom_or_compact(node: &SNode) -> Result<String, ParseError> {
    match node {
        SNode::Nil(_) => Ok("nil".to_string()),
        SNode::Bool(true, _) => Ok("true".to_string()),
        SNode::Bool(false, _) => Ok("false".to_string()),
        SNode::Int(v, _) => Ok(v.to_string()),
        SNode::BigInt(s, _) => Ok(s.clone()),
        SNode::Float(v, _) => format_float(*v),
        SNode::Str(s, _) => Ok(quote_str(s)),
        SNode::Reg(r, _) | SNode::Var(r, _) | SNode::Sym(r, _) => Ok(r.clone()),
        SNode::Kw(k, _) => Ok(format!(":{k}")),
        other => format_canonical(other),
    }
}

/// Exact BLAKE3 digest of raw UTF-8 `.hcir` document bytes (whitespace/comment sensitive).
pub fn document_exact_digest(raw: &str) -> String {
    exact_bytes_digest(raw.as_bytes())
}

/// Semantic BLAKE3 digest of a typed `HcirDocument` (whitespace/formatting invariant).
pub fn document_semantic_digest(doc: &HcirDocument) -> Result<String, ParseError> {
    let snode = doc.to_snode()?;
    snode_semantic_digest(&snode)
}

// ── Pure S-expression encoders & decoders for Pattern, Fuzzy, and Stream ────

fn encode_u64_snode(v: u64, sp: Span) -> SNode {
    if v <= i64::MAX as u64 {
        SNode::Int(v as i64, sp)
    } else {
        SNode::List(
            vec![
                SNode::Sym("u64".to_string(), sp),
                SNode::Str(v.to_string(), sp),
            ],
            sp,
        )
    }
}

fn decode_u64_snode(node: &SNode) -> Result<u64, ParseError> {
    match node {
        SNode::Int(v, sp) => {
            if *v < 0 {
                return Err(ParseError::new(
                    "expected non-negative integer",
                    sp.line,
                    sp.col,
                ));
            }
            Ok(*v as u64)
        }
        SNode::List(items, sp)
            if items.len() == 2 && matches!(&items[0], SNode::Sym(h, _) if h == "u64") =>
        {
            let SNode::Str(raw, _) = &items[1] else {
                return Err(ParseError::new(
                    "(u64 ...) requires decimal string",
                    sp.line,
                    sp.col,
                ));
            };
            raw.parse::<u64>()
                .map_err(|e| ParseError::new(format!("invalid u64 {raw:?}: {e}"), sp.line, sp.col))
        }
        other => Err(ParseError::new(
            "expected integer or (u64 \"...\")",
            other.span().line,
            other.span().col,
        )),
    }
}

fn encode_json_snode(val: &serde_json::Value, sp: Span) -> Result<SNode, ParseError> {
    match val {
        serde_json::Value::Null => Ok(SNode::Nil(sp)),
        serde_json::Value::Bool(b) => Ok(SNode::Bool(*b, sp)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(SNode::Int(i, sp))
            } else if let Some(u) = n.as_u64() {
                Ok(encode_u64_snode(u, sp))
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(ParseError::new(
                        "non-finite float in JSON param",
                        sp.line,
                        sp.col,
                    ));
                }
                Ok(SNode::Float(f, sp))
            } else {
                Err(ParseError::new(
                    "unrepresentable JSON number",
                    sp.line,
                    sp.col,
                ))
            }
        }
        serde_json::Value::String(s) => Ok(SNode::Str(s.clone(), sp)),
        serde_json::Value::Array(arr) => {
            let mut items = Vec::with_capacity(arr.len() + 1);
            items.push(SNode::Sym("arr".to_string(), sp));
            for elem in arr {
                items.push(encode_json_snode(elem, sp)?);
            }
            Ok(SNode::List(items, sp))
        }
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<&str, &serde_json::Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let mut items = Vec::with_capacity(sorted.len() + 1);
            items.push(SNode::Sym("obj".to_string(), sp));
            for (k, v) in sorted {
                items.push(SNode::List(
                    vec![SNode::Str(k.to_string(), sp), encode_json_snode(v, sp)?],
                    sp,
                ));
            }
            Ok(SNode::List(items, sp))
        }
    }
}

fn decode_json_snode(node: &SNode) -> Result<serde_json::Value, ParseError> {
    match node {
        SNode::Nil(_) => Ok(serde_json::Value::Null),
        SNode::Bool(b, _) => Ok(serde_json::Value::Bool(*b)),
        SNode::Int(i, _) => Ok(serde_json::json!(*i)),
        SNode::BigInt(s, sp) => Err(ParseError::new(
            format!("integer {s} exceeds JSON i64/u64 param range"),
            sp.line,
            sp.col,
        )),
        SNode::Float(f, sp) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .ok_or_else(|| ParseError::new("non-finite float in S-expression", sp.line, sp.col)),
        SNode::Str(s, _) => Ok(serde_json::Value::String(s.clone())),
        SNode::Sym(s, _) | SNode::Reg(s, _) | SNode::Var(s, _) => {
            Ok(serde_json::Value::String(s.clone()))
        }
        SNode::Kw(k, _) => Ok(serde_json::Value::String(format!(":{k}"))),
        SNode::List(items, sp) => {
            let Some(SNode::Sym(head, _)) = items.first() else {
                return Err(ParseError::new(
                    "expected symbolic tag (arr|obj|u64) in param value",
                    sp.line,
                    sp.col,
                ));
            };
            match head.as_str() {
                "u64" => Ok(serde_json::json!(decode_u64_snode(node)?)),
                "arr" => {
                    let mut out = Vec::with_capacity(items.len().saturating_sub(1));
                    for elem in &items[1..] {
                        out.push(decode_json_snode(elem)?);
                    }
                    Ok(serde_json::Value::Array(out))
                }
                "obj" => {
                    let mut out = serde_json::Map::new();
                    for pair in &items[1..] {
                        let SNode::List(kv, psp) = pair else {
                            return Err(ParseError::new(
                                "expected (key val) pair inside (obj ...)",
                                pair.span().line,
                                pair.span().col,
                            ));
                        };
                        if kv.len() != 2 {
                            return Err(ParseError::new(
                                "expected (key val) pair inside (obj ...)",
                                psp.line,
                                psp.col,
                            ));
                        }
                        let SNode::Str(k, _) = &kv[0] else {
                            return Err(ParseError::new(
                                "object key must be string",
                                psp.line,
                                psp.col,
                            ));
                        };
                        out.insert(k.clone(), decode_json_snode(&kv[1])?);
                    }
                    Ok(serde_json::Value::Object(out))
                }
                other => Err(ParseError::new(
                    format!("unexpected param value head {other:?}"),
                    sp.line,
                    sp.col,
                )),
            }
        }
    }
}

fn encode_fuzzy_expr(expr: &FuzzyExpr) -> Result<SNode, ParseError> {
    let sp = Span::default();
    match expr {
        FuzzyExpr::Literal { degree } => {
            if !degree.is_finite() || !(0.0..=1.0).contains(degree) {
                return Err(ParseError::new(
                    "FuzzyExpr::Literal degree must be finite in [0.0, 1.0]",
                    0,
                    0,
                ));
            }
            Ok(SNode::List(
                vec![SNode::Sym("lit".to_string(), sp), SNode::Float(*degree, sp)],
                sp,
            ))
        }
        FuzzyExpr::Atom { name } => Ok(SNode::List(
            vec![
                SNode::Sym("atom".to_string(), sp),
                SNode::Str(name.clone(), sp),
            ],
            sp,
        )),
        FuzzyExpr::Not { arg } => Ok(SNode::List(
            vec![SNode::Sym("not".to_string(), sp), encode_fuzzy_expr(arg)?],
            sp,
        )),
        FuzzyExpr::And { args } => {
            let mut items = vec![SNode::Sym("and".to_string(), sp)];
            for a in args {
                items.push(encode_fuzzy_expr(a)?);
            }
            Ok(SNode::List(items, sp))
        }
        FuzzyExpr::Or { args } => {
            let mut items = vec![SNode::Sym("or".to_string(), sp)];
            for a in args {
                items.push(encode_fuzzy_expr(a)?);
            }
            Ok(SNode::List(items, sp))
        }
        FuzzyExpr::Hedge { hedge, arg } => Ok(SNode::List(
            vec![
                SNode::Sym("hedge".to_string(), sp),
                SNode::Str(hedge.clone(), sp),
                encode_fuzzy_expr(arg)?,
            ],
            sp,
        )),
    }
}

fn decode_fuzzy_expr(node: &SNode) -> Result<FuzzyExpr, ParseError> {
    let SNode::List(items, sp) = node else {
        return Err(ParseError::new(
            "expected fuzzy expression list",
            node.span().line,
            node.span().col,
        ));
    };
    let Some(SNode::Sym(head, _)) = items.first() else {
        return Err(ParseError::new(
            "expected fuzzy expression head",
            sp.line,
            sp.col,
        ));
    };
    match head.as_str() {
        "lit" => {
            if items.len() != 2 {
                return Err(ParseError::new("lit expects 1 float", sp.line, sp.col));
            }
            let degree = match &items[1] {
                SNode::Float(f, _) => *f,
                SNode::Int(i, _) => *i as f64,
                _ => {
                    return Err(ParseError::new(
                        "lit expects numeric degree",
                        sp.line,
                        sp.col,
                    ))
                }
            };
            Ok(FuzzyExpr::Literal { degree })
        }
        "atom" => {
            let Some(SNode::Str(name, _)) = items.get(1) else {
                return Err(ParseError::new("atom expects string name", sp.line, sp.col));
            };
            if items.len() != 2 {
                return Err(ParseError::new("atom expects 1 operand", sp.line, sp.col));
            }
            Ok(FuzzyExpr::Atom { name: name.clone() })
        }
        "not" => {
            if items.len() != 2 {
                return Err(ParseError::new("not expects 1 operand", sp.line, sp.col));
            }
            Ok(FuzzyExpr::Not {
                arg: Box::new(decode_fuzzy_expr(&items[1])?),
            })
        }
        "and" => {
            let mut args = Vec::with_capacity(items.len().saturating_sub(1));
            for a in &items[1..] {
                args.push(decode_fuzzy_expr(a)?);
            }
            Ok(FuzzyExpr::And { args })
        }
        "or" => {
            let mut args = Vec::with_capacity(items.len().saturating_sub(1));
            for a in &items[1..] {
                args.push(decode_fuzzy_expr(a)?);
            }
            Ok(FuzzyExpr::Or { args })
        }
        "hedge" => {
            if items.len() != 3 {
                return Err(ParseError::new(
                    "hedge expects (hedge name expr)",
                    sp.line,
                    sp.col,
                ));
            }
            let SNode::Str(hedge, _) = &items[1] else {
                return Err(ParseError::new(
                    "hedge name must be string",
                    sp.line,
                    sp.col,
                ));
            };
            Ok(FuzzyExpr::Hedge {
                hedge: hedge.clone(),
                arg: Box::new(decode_fuzzy_expr(&items[2])?),
            })
        }
        other => Err(ParseError::new(
            format!("unknown fuzzy-expr operator {other:?}"),
            sp.line,
            sp.col,
        )),
    }
}

fn encode_graph_pattern(pat: &GraphPattern) -> Result<SNode, ParseError> {
    let sp = Span::default();
    let mut items = vec![SNode::Sym("graph-pattern".to_string(), sp)];
    if !pat.nodes.is_empty() {
        let mut nlist = vec![SNode::Sym("nodes".to_string(), sp)];
        for n in &pat.nodes {
            let mut np = vec![
                SNode::Sym("node-pat".to_string(), sp),
                SNode::Str(n.var.clone(), sp),
            ];
            if let Some(nt) = &n.node_type {
                np.push(SNode::Kw("type".to_string(), sp));
                np.push(SNode::Str(nt.clone(), sp));
            }
            if let Some(id) = &n.id {
                np.push(SNode::Kw("id".to_string(), sp));
                np.push(SNode::Str(id.clone(), sp));
            }
            if let Some(mc) = n.min_confidence {
                if !mc.is_finite() {
                    return Err(ParseError::new("min_confidence must be finite", 0, 0));
                }
                np.push(SNode::Kw("min-confidence".to_string(), sp));
                np.push(SNode::Float(mc, sp));
            }
            if !n.tags.is_empty() {
                np.push(SNode::Kw("tags".to_string(), sp));
                np.push(SNode::List(
                    n.tags.iter().map(|t| SNode::Str(t.clone(), sp)).collect(),
                    sp,
                ));
            }
            if !n.attributes.is_empty() {
                np.push(encode_kv_hcir_map("props", &n.attributes)?);
            }
            if !n.fuzzy_memberships.is_empty() {
                let mut fl = vec![SNode::Sym("fuzzy".to_string(), sp)];
                for (k, v) in &n.fuzzy_memberships {
                    if !v.is_finite() {
                        return Err(ParseError::new("fuzzy membership must be finite", 0, 0));
                    }
                    fl.push(SNode::List(
                        vec![SNode::Str(k.clone(), sp), SNode::Float(*v, sp)],
                        sp,
                    ));
                }
                np.push(SNode::List(fl, sp));
            }
            nlist.push(SNode::List(np, sp));
        }
        items.push(SNode::List(nlist, sp));
    }
    if !pat.edges.is_empty() {
        let mut elist = vec![SNode::Sym("edges".to_string(), sp)];
        for e in &pat.edges {
            let mut ep = vec![
                SNode::Sym("edge-pat".to_string(), sp),
                SNode::Str(e.source.clone(), sp),
                SNode::Str(e.target.clone(), sp),
            ];
            if let Some(et) = &e.edge_type {
                ep.push(SNode::Kw("type".to_string(), sp));
                ep.push(SNode::Str(et.clone(), sp));
            }
            if let Some(mw) = e.min_weight {
                if !mw.is_finite() {
                    return Err(ParseError::new("min_weight must be finite", 0, 0));
                }
                ep.push(SNode::Kw("min-weight".to_string(), sp));
                ep.push(SNode::Float(mw, sp));
            }
            if let Some(ms) = e.min_semantic_degree {
                if !ms.is_finite() {
                    return Err(ParseError::new("min_semantic_degree must be finite", 0, 0));
                }
                ep.push(SNode::Kw("min-semantic-degree".to_string(), sp));
                ep.push(SNode::Float(ms, sp));
            }
            elist.push(SNode::List(ep, sp));
        }
        items.push(SNode::List(elist, sp));
    }
    Ok(SNode::List(items, sp))
}

fn decode_graph_pattern(clauses: &[SNode], sp: Span) -> Result<GraphPattern, ParseError> {
    let mut pat = GraphPattern::default();
    for clause in clauses {
        let SNode::List(sub, csp) = clause else {
            return Err(ParseError::new(
                "expected (nodes ...) or (edges ...) clause in graph-pattern",
                clause.span().line,
                clause.span().col,
            ));
        };
        let Some(SNode::Sym(chead, _)) = sub.first() else {
            return Err(ParseError::new(
                "expected clause head in graph-pattern",
                csp.line,
                csp.col,
            ));
        };
        match chead.as_str() {
            "nodes" => {
                for raw_np in &sub[1..] {
                    let SNode::List(np, nsp) = raw_np else {
                        return Err(ParseError::new(
                            "expected (node-pat ...)",
                            csp.line,
                            csp.col,
                        ));
                    };
                    if !matches!(np.first(), Some(SNode::Sym(h, _)) if h == "node-pat") {
                        return Err(ParseError::new("expected node-pat head", nsp.line, nsp.col));
                    }
                    let Some(SNode::Str(var, _)) = np.get(1) else {
                        return Err(ParseError::new(
                            "node-pat requires string var",
                            nsp.line,
                            nsp.col,
                        ));
                    };
                    let mut node_pat = NodePattern {
                        var: var.clone(),
                        node_type: None,
                        id: None,
                        min_confidence: None,
                        tags: Vec::new(),
                        attributes: BTreeMap::new(),
                        fuzzy_memberships: BTreeMap::new(),
                    };
                    let mut i = 2;
                    while i < np.len() {
                        match &np[i] {
                            SNode::Kw(k, ksp) if k == "type" => {
                                i += 1;
                                let Some(SNode::Str(s, _)) = np.get(i) else {
                                    return Err(ParseError::new(
                                        ":type expects string",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                node_pat.node_type = Some(s.clone());
                            }
                            SNode::Kw(k, ksp) if k == "id" => {
                                i += 1;
                                let Some(SNode::Str(s, _)) = np.get(i) else {
                                    return Err(ParseError::new(
                                        ":id expects string",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                node_pat.id = Some(s.clone());
                            }
                            SNode::Kw(k, ksp) if k == "min-confidence" => {
                                i += 1;
                                let f = match np.get(i) {
                                    Some(SNode::Float(f, _)) => *f,
                                    Some(SNode::Int(n, _)) => *n as f64,
                                    _ => {
                                        return Err(ParseError::new(
                                            ":min-confidence expects float",
                                            ksp.line,
                                            ksp.col,
                                        ))
                                    }
                                };
                                node_pat.min_confidence = Some(f);
                            }
                            SNode::Kw(k, ksp) if k == "tags" => {
                                i += 1;
                                let Some(SNode::List(ts, _)) = np.get(i) else {
                                    return Err(ParseError::new(
                                        ":tags expects list",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                for t in ts {
                                    match t {
                                        SNode::Str(s, _) => node_pat.tags.push(s.clone()),
                                        other => {
                                            return Err(ParseError::new(
                                                "tag must be string",
                                                other.span().line,
                                                other.span().col,
                                            ))
                                        }
                                    }
                                }
                            }
                            SNode::List(ps, _) if matches!(ps.first(), Some(SNode::Sym(h, _)) if h == "props") =>
                            {
                                node_pat.attributes = decode_kv_hcir_map(&ps[1..])?;
                            }
                            SNode::List(fs, _) if matches!(fs.first(), Some(SNode::Sym(h, _)) if h == "fuzzy") => {
                                for pair in &fs[1..] {
                                    let SNode::List(kv, psp) = pair else {
                                        return Err(ParseError::new(
                                            "expected (k degree) in fuzzy",
                                            pair.span().line,
                                            pair.span().col,
                                        ));
                                    };
                                    if kv.len() != 2 {
                                        return Err(ParseError::new(
                                            "expected (k degree) in fuzzy",
                                            psp.line,
                                            psp.col,
                                        ));
                                    }
                                    let SNode::Str(k, _) = &kv[0] else {
                                        return Err(ParseError::new(
                                            "fuzzy key must be string",
                                            psp.line,
                                            psp.col,
                                        ));
                                    };
                                    let deg = match &kv[1] {
                                        SNode::Float(f, _) => *f,
                                        SNode::Int(n, _) => *n as f64,
                                        _ => {
                                            return Err(ParseError::new(
                                                "fuzzy degree must be float",
                                                psp.line,
                                                psp.col,
                                            ))
                                        }
                                    };
                                    node_pat.fuzzy_memberships.insert(k.clone(), deg);
                                }
                            }
                            other => {
                                return Err(ParseError::new(
                                    format!("unexpected node-pat clause {other:?}"),
                                    other.span().line,
                                    other.span().col,
                                ));
                            }
                        }
                        i += 1;
                    }
                    pat.nodes.push(node_pat);
                }
            }
            "edges" => {
                for raw_ep in &sub[1..] {
                    let SNode::List(ep, esp) = raw_ep else {
                        return Err(ParseError::new(
                            "expected (edge-pat ...)",
                            csp.line,
                            csp.col,
                        ));
                    };
                    if !matches!(ep.first(), Some(SNode::Sym(h, _)) if h == "edge-pat") {
                        return Err(ParseError::new("expected edge-pat head", esp.line, esp.col));
                    }
                    let (Some(SNode::Str(source, _)), Some(SNode::Str(target, _))) =
                        (ep.get(1), ep.get(2))
                    else {
                        return Err(ParseError::new(
                            "edge-pat requires source and target strings",
                            esp.line,
                            esp.col,
                        ));
                    };
                    let mut edge_pat = EdgePattern {
                        source: source.clone(),
                        edge_type: None,
                        target: target.clone(),
                        min_weight: None,
                        min_semantic_degree: None,
                    };
                    let mut i = 3;
                    while i < ep.len() {
                        match &ep[i] {
                            SNode::Kw(k, ksp) if k == "type" => {
                                i += 1;
                                let Some(SNode::Str(s, _)) = ep.get(i) else {
                                    return Err(ParseError::new(
                                        ":type expects string",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                edge_pat.edge_type = Some(s.clone());
                            }
                            SNode::Kw(k, ksp) if k == "min-weight" => {
                                i += 1;
                                let f = match ep.get(i) {
                                    Some(SNode::Float(f, _)) => *f,
                                    Some(SNode::Int(n, _)) => *n as f64,
                                    _ => {
                                        return Err(ParseError::new(
                                            ":min-weight expects float",
                                            ksp.line,
                                            ksp.col,
                                        ))
                                    }
                                };
                                edge_pat.min_weight = Some(f);
                            }
                            SNode::Kw(k, ksp) if k == "min-semantic-degree" => {
                                i += 1;
                                let f = match ep.get(i) {
                                    Some(SNode::Float(f, _)) => *f,
                                    Some(SNode::Int(n, _)) => *n as f64,
                                    _ => {
                                        return Err(ParseError::new(
                                            ":min-semantic-degree expects float",
                                            ksp.line,
                                            ksp.col,
                                        ))
                                    }
                                };
                                edge_pat.min_semantic_degree = Some(f);
                            }
                            other => {
                                return Err(ParseError::new(
                                    format!("unexpected edge-pat clause {other:?}"),
                                    other.span().line,
                                    other.span().col,
                                ));
                            }
                        }
                        i += 1;
                    }
                    pat.edges.push(edge_pat);
                }
            }
            other => {
                return Err(ParseError::new(
                    format!("unexpected graph-pattern clause {other:?}"),
                    sp.line,
                    sp.col,
                ));
            }
        }
    }
    Ok(pat)
}

fn encode_instruction_stream(stream: &InstructionStream) -> Result<SNode, ParseError> {
    let sp = Span::default();
    let mut items = vec![
        SNode::Sym("instruction-stream".to_string(), sp),
        SNode::Str(stream.id.clone(), sp),
    ];
    if !stream.author.is_empty() {
        items.push(SNode::Kw("author".to_string(), sp));
        items.push(SNode::Str(stream.author.clone(), sp));
    }
    if !stream.description.is_empty() {
        items.push(SNode::Kw("description".to_string(), sp));
        items.push(SNode::Str(stream.description.clone(), sp));
    }
    let mut ins_list = vec![SNode::Sym("instructions".to_string(), sp)];
    for ins in &stream.instructions {
        let mut node = vec![
            SNode::Sym("ins".to_string(), sp),
            SNode::Str(ins.id.clone(), sp),
            SNode::Sym(ins.opcode.as_str().to_string(), sp),
        ];
        if let Some(lbl) = &ins.label {
            node.push(SNode::Kw("label".to_string(), sp));
            node.push(SNode::Str(lbl.clone(), sp));
        }
        if ins.cost_estimate != 0 {
            node.push(SNode::Kw("cost".to_string(), sp));
            node.push(encode_u64_snode(ins.cost_estimate, sp));
        }
        if !ins.params.is_empty() {
            let mut pl = vec![SNode::Sym("params".to_string(), sp)];
            for (k, v) in &ins.params {
                pl.push(SNode::List(
                    vec![SNode::Str(k.clone(), sp), encode_json_snode(v, sp)?],
                    sp,
                ));
            }
            node.push(SNode::List(pl, sp));
        }
        ins_list.push(SNode::List(node, sp));
    }
    items.push(SNode::List(ins_list, sp));
    Ok(SNode::List(items, sp))
}

fn decode_instruction_stream(clauses: &[SNode], sp: Span) -> Result<InstructionStream, ParseError> {
    let Some(SNode::Str(id, _)) = clauses.first() else {
        return Err(ParseError::new(
            "instruction-stream requires string id",
            sp.line,
            sp.col,
        ));
    };
    let mut author = String::new();
    let mut description = String::new();
    let mut instructions = Vec::new();
    let mut i = 1;
    while i < clauses.len() {
        match &clauses[i] {
            SNode::Kw(k, ksp) if k == "author" => {
                i += 1;
                let Some(SNode::Str(s, _)) = clauses.get(i) else {
                    return Err(ParseError::new(":author expects string", ksp.line, ksp.col));
                };
                author = s.clone();
            }
            SNode::Kw(k, ksp) if k == "description" => {
                i += 1;
                let Some(SNode::Str(s, _)) = clauses.get(i) else {
                    return Err(ParseError::new(
                        ":description expects string",
                        ksp.line,
                        ksp.col,
                    ));
                };
                description = s.clone();
            }
            SNode::List(sub, isp) if matches!(sub.first(), Some(SNode::Sym(h, _)) if h == "instructions") => {
                for raw_ins in &sub[1..] {
                    let SNode::List(node, nsp) = raw_ins else {
                        return Err(ParseError::new("expected (ins ...)", isp.line, isp.col));
                    };
                    if !matches!(node.first(), Some(SNode::Sym(h, _)) if h == "ins") {
                        return Err(ParseError::new("expected ins head", nsp.line, nsp.col));
                    }
                    let (Some(SNode::Str(ins_id, _)), Some(SNode::Sym(op_s, _))) =
                        (node.get(1), node.get(2))
                    else {
                        return Err(ParseError::new(
                            "ins requires string id and opcode symbol",
                            nsp.line,
                            nsp.col,
                        ));
                    };
                    let opcode = Opcode::parse(op_s).ok_or_else(|| {
                        ParseError::new(format!("unknown opcode {op_s:?}"), nsp.line, nsp.col)
                    })?;
                    let mut label = None;
                    let mut cost_estimate = 0u64;
                    let mut params = BTreeMap::new();
                    let mut j = 3;
                    while j < node.len() {
                        match &node[j] {
                            SNode::Kw(k, ksp) if k == "label" => {
                                j += 1;
                                let Some(SNode::Str(s, _)) = node.get(j) else {
                                    return Err(ParseError::new(
                                        ":label expects string",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                label = Some(s.clone());
                            }
                            SNode::Kw(k, ksp) if k == "cost" => {
                                j += 1;
                                let Some(cnode) = node.get(j) else {
                                    return Err(ParseError::new(
                                        ":cost expects integer",
                                        ksp.line,
                                        ksp.col,
                                    ));
                                };
                                cost_estimate = decode_u64_snode(cnode)?;
                            }
                            SNode::List(pl, _) if matches!(pl.first(), Some(SNode::Sym(h, _)) if h == "params") => {
                                for pair in &pl[1..] {
                                    let SNode::List(kv, psp) = pair else {
                                        return Err(ParseError::new(
                                            "expected (key val) inside (params ...)",
                                            pair.span().line,
                                            pair.span().col,
                                        ));
                                    };
                                    if kv.len() != 2 {
                                        return Err(ParseError::new(
                                            "expected (key val) inside (params ...)",
                                            psp.line,
                                            psp.col,
                                        ));
                                    }
                                    let SNode::Str(k, _) = &kv[0] else {
                                        return Err(ParseError::new(
                                            "param key must be string",
                                            psp.line,
                                            psp.col,
                                        ));
                                    };
                                    params.insert(k.clone(), decode_json_snode(&kv[1])?);
                                }
                            }
                            other => {
                                return Err(ParseError::new(
                                    format!("unexpected ins clause {other:?}"),
                                    other.span().line,
                                    other.span().col,
                                ));
                            }
                        }
                        j += 1;
                    }
                    instructions.push(Instruction {
                        id: ins_id.clone(),
                        opcode,
                        params,
                        label,
                        cost_estimate,
                    });
                }
            }
            other => {
                return Err(ParseError::new(
                    format!("unexpected instruction-stream clause {other:?}"),
                    other.span().line,
                    other.span().col,
                ));
            }
        }
        i += 1;
    }
    Ok(InstructionStream {
        id: id.clone(),
        instructions,
        author,
        description,
    })
}
