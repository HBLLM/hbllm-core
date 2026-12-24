//! Pure-Rust M2/R1 codec, digest, ISA v2 bytecode verifier, multilingual span
//! tokenizer, seed-bundle validator, and `.hbpkg` manifest codec (zero Python/PyO3).

pub mod ast;
pub mod bytecode;
pub mod package;
pub mod seed;
pub mod text;
pub mod value;

pub use ast::{
    format_canonical, format_float, is_bare_ident, is_valid_kw_body, is_valid_var, parse_sexprs,
    quote_str, ParseError, ParseLimits, SNode, Span, FORBIDDEN_LISP_HEADS, REGISTER_NAMES,
};
pub use bytecode::{
    verify_stream, Instruction, InstructionStream, Opcode, StreamLimits, VerifyError,
};
pub use package::{
    is_safe_package_name, is_safe_relative_subpath, is_safe_version, CapabilityDeclaration,
    HBPkgManifest, PermissionScope, SemVer,
};
pub use seed::{validate_seed_bundle, SeedSummary};
pub use text::{
    lower_to_meaning_ir, normalize_token_preserve_unicode, tokenize_with_spans, MeaningIr,
    ScriptTag, TextSpanToken,
};
pub use value::{exact_bytes_digest, snode_semantic_digest, HcirValue};
