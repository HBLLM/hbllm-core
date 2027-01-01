//! Pure-Rust M2/R1 codec, digest, ISA v2 bytecode verifier, multilingual span
//! tokenizer, USCR canonical records, typed `.hcir` IR bijection, seed-bundle
//! validator, and `.hbpkg` manifest/quarantine codec (zero Python/PyO3).

#![forbid(unsafe_code)]

pub mod ast;
pub mod bytecode;
pub mod hcir_ir;
pub mod package;
pub mod profile_doc;
pub mod seed;
pub mod skill_installer;
pub mod skill_md;
pub mod text;
pub mod uscr;
pub mod value;
pub mod yaml;

pub use ast::{
    format_canonical, format_float, is_bare_ident, is_valid_kw_body, is_valid_var,
    normalize_bigint_str, parse_sexprs, quote_str, ParseError, ParseLimits, SNode, Span,
    FORBIDDEN_LISP_HEADS, MAX_BIGINT_DIGITS, REGISTER_NAMES,
};
pub use bytecode::{
    verify_stream, Instruction, InstructionStream, Opcode, StreamLimits, VerifyError,
};
pub use hcir_ir::{
    decode_hcir_document, document_exact_digest, document_semantic_digest, encode_hcir_document,
    format_hcir_multiline, EdgePattern, FuzzyExpr, GraphPattern, HcirBody, HcirDocument,
    HcirEdgeRecord, HcirNodeKind, HcirNodeRecord, NodePattern, DEFAULT_MAX_WIDTH,
    HCIR_DOCUMENT_VERSION, MULTILINE_HEADS,
};
pub use package::{
    is_safe_package_name, is_safe_relative_subpath, is_safe_version, CapabilityDeclaration,
    DryRunReport, HBPkgBundle, HBPkgManifest, ImportConflict, PackageStore, PermissionScope,
    QuarantineLimits, SemVer, UndoManifest,
};
pub use profile_doc::{
    assert_core_priors_domain_purity, validate_core_priors_pure, ClosedClassLexicon,
    LanguageProfileDoc, MorphologyConfig, RealizationTemplates, TypologyConfig,
    ALLOWED_TEMPLATE_PLACEHOLDERS, MAX_PROFILE_JSON_BYTES,
};
pub use seed::{validate_seed_bundle, SeedSummary};
pub use skill_installer::{
    is_valid_skill_name, BatchInstallResult, CapabilityRegistrationPort, InMemorySkillRegistry,
    InstallResult, SkillInstaller, SkillRegistryPort,
};
pub use skill_md::{ParsedSkill, SkillParser};
pub use text::{
    detect_unicode_script_name, is_allowed_direct_transition, is_combining_mark,
    lower_to_meaning_ir, lower_with_lexicon, normalize_language_tag,
    normalize_token_preserve_unicode, tokenize_with_spans, LanguageProfile, LexicalAuditEntry,
    LexicalIndex, LexicalSenseEntry, MeaningIr, MeaningWithSenses, ScriptTag, SenseStatus,
    TextSpanToken,
};
pub use uscr::{
    uscr_canonical_digest, validate_proposition_against_relation, ContinuousValue, EpisodeRecord,
    EvidenceDerivation, GoalAndPlan, Polarity, Proposition, RelationDef, RoleSpec, RuleOrProcedure,
    SurfaceForm, UscrSense, UscrSymbol,
};
pub use value::{exact_bytes_digest, snode_semantic_digest, HcirValue};
pub use yaml::{
    emit_yaml_canonical, parse_yaml_to_hcir, parse_yaml_to_hcir_with_limits, validate_allowed_keys,
    yaml_to_hcir_canonical, YamlLimits, MAX_YAML_BYTES, MAX_YAML_DEPTH, MAX_YAML_NODES,
};
