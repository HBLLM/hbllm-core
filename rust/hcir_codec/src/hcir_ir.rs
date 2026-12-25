//! Typed `.hcir` S-expression IR bijection, version/feature validation,
//! optional extension preservation, exact/semantic BLAKE3 digests, and
//! bounded-width multiline pretty formatter (`G01`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ast::{
    format_canonical, format_float, parse_sexprs, quote_str, ParseError, ParseLimits, SNode, Span,
};
use crate::bytecode::InstructionStream;
use crate::value::{exact_bytes_digest, snode_semantic_digest, HcirValue};

/// Supported `.hcir` typed document schema version.
pub const HCIR_DOCUMENT_VERSION: u64 = 1;

/// Default multiline formatting target column width matching Python's `_render_snode`.
pub const DEFAULT_MAX_WIDTH: usize = 88;

/// Multiline S-expression heads formatted across indented lines when exceeding `max_width`.
const MULTILINE_HEADS: &[&str] = &[
    "hcir-doc",
    "concept-node",
    "procedure-node",
    "skill-node",
    "rule-node",
    "construction-node",
    "adaptive-membership-node",
    "edge-record",
    "graph-pattern",
    "instruction-stream",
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
        HcirBody::Pattern(p) => {
            let raw = serde_json::to_string(p).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
            Ok(SNode::List(
                vec![
                    SNode::Sym("graph-pattern".to_string(), sp),
                    SNode::Str(raw, sp),
                ],
                sp,
            ))
        }
        HcirBody::Fuzzy(f) => {
            f.validate()?;
            let raw = serde_json::to_string(f).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
            Ok(SNode::List(
                vec![
                    SNode::Sym("fuzzy-expr".to_string(), sp),
                    SNode::Str(raw, sp),
                ],
                sp,
            ))
        }
        HcirBody::Stream(s) => {
            let raw = serde_json::to_string(s).map_err(|e| ParseError::new(e.to_string(), 0, 0))?;
            Ok(SNode::List(
                vec![
                    SNode::Sym("instruction-stream".to_string(), sp),
                    SNode::Str(raw, sp),
                ],
                sp,
            ))
        }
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
            let Some(SNode::Str(raw, _)) = items.get(1) else {
                return Err(ParseError::new(
                    "graph-pattern expects JSON string",
                    sp.line,
                    sp.col,
                ));
            };
            let p: GraphPattern = serde_json::from_str(raw)
                .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?;
            Ok(HcirBody::Pattern(p))
        }
        "fuzzy-expr" => {
            let Some(SNode::Str(raw, _)) = items.get(1) else {
                return Err(ParseError::new(
                    "fuzzy-expr expects JSON string",
                    sp.line,
                    sp.col,
                ));
            };
            let f: FuzzyExpr = serde_json::from_str(raw)
                .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?;
            f.validate()?;
            Ok(HcirBody::Fuzzy(f))
        }
        "instruction-stream" => {
            let Some(SNode::Str(raw, _)) = items.get(1) else {
                return Err(ParseError::new(
                    "instruction-stream expects JSON string",
                    sp.line,
                    sp.col,
                ));
            };
            let s: InstructionStream = serde_json::from_str(raw)
                .map_err(|e| ParseError::new(e.to_string(), sp.line, sp.col))?;
            Ok(HcirBody::Stream(s))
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

fn render_node(node: &SNode, indent: usize, max_width: usize) -> Result<String, ParseError> {
    let single = format_canonical(node)?;
    if single.len() <= max_width {
        return Ok(single);
    }
    let SNode::List(items, _) = node else {
        return Ok(single);
    };
    if items.len() <= 1 {
        return Ok(single);
    }
    let is_multiline_head =
        matches!(items.first(), Some(SNode::Sym(h, _)) if MULTILINE_HEADS.contains(&h.as_str()));
    if !is_multiline_head && items.len() <= 3 {
        return Ok(single);
    }
    let pad = " ".repeat(indent + 2);
    let mut out = String::new();
    out.push('(');
    out.push_str(&render_atom_or_compact(&items[0])?);
    let mut idx = 1;
    while idx < items.len() {
        out.push('\n');
        out.push_str(&pad);
        if matches!(items[idx], SNode::Kw(_, _)) && idx + 1 < items.len() {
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
