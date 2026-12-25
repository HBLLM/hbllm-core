//! Standalone pure-Rust M2/R1 CLI: `parse`, `inspect`, `round-trip`, `digest`,
//! `validate-seed`, and `validate-package` (zero Python dependency).

use std::env;
use std::fs;
use std::process::ExitCode;

use hbllm_hcir_codec::{
    decode_hcir_document, document_exact_digest, document_semantic_digest, exact_bytes_digest,
    format_canonical, lower_to_meaning_ir, parse_sexprs, snode_semantic_digest,
    validate_seed_bundle, HBPkgBundle, HBPkgManifest, PackageStore, ParseLimits, QuarantineLimits,
    SemVer,
};

fn usage() -> &'static str {
    "Usage:
  hcir-codec parse <file.hcir>
  hcir-codec inspect <file.hcir>
  hcir-codec round-trip <file.hcir>
  hcir-codec digest <file.hcir>
  hcir-codec validate-seed <seed.hcir>
  hcir-codec validate-package <manifest.json> [host_abi]
  hcir-codec quarantine-check <bundle.json> [host_abi]
  hcir-codec tokenize <text> [lang_tag]"
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("{}", usage());
        return ExitCode::from(2);
    }
    let cmd = args[1].as_str();
    let target = &args[2];
    let limits = ParseLimits::default();

    let res: Result<String, String> = match cmd {
        "parse" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|src| {
                let forms = parse_sexprs(&src, limits).map_err(|e| e.to_string())?;
                Ok(format!("OK: parsed {} top-level form(s)", forms.len()))
            }),
        "inspect" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|src| {
                let doc = decode_hcir_document(&src, limits, &[]).map_err(|e| e.to_string())?;
                let sem = document_semantic_digest(&doc).map_err(|e| e.to_string())?;
                let exact = document_exact_digest(&src);
                serde_json::to_string_pretty(&serde_json::json!({
                    "version": doc.version,
                    "required_features": doc.required_features,
                    "optional_extension_keys": doc.optional_extensions.keys().collect::<Vec<_>>(),
                    "exact_digest": exact,
                    "semantic_digest": sem,
                    "body": doc.body,
                }))
                .map_err(|e| e.to_string())
            }),
        "round-trip" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|src| {
                let forms = parse_sexprs(&src, limits).map_err(|e| e.to_string())?;
                let mut out = Vec::with_capacity(forms.len());
                for f in &forms {
                    let canon = format_canonical(f).map_err(|e| e.to_string())?;
                    let reparsed = parse_sexprs(&canon, limits).map_err(|e| e.to_string())?;
                    if reparsed.len() != 1 {
                        return Err("Round-trip produced unexpected form count".to_string());
                    }
                    let d1 = snode_semantic_digest(f).map_err(|e| e.to_string())?;
                    let d2 = snode_semantic_digest(&reparsed[0]).map_err(|e| e.to_string())?;
                    if d1 != d2 {
                        return Err(format!("Round-trip semantic digest drift: {d1} != {d2}"));
                    }
                    out.push(d1);
                }
                Ok(format!("OK: {} form(s) round-tripped identically: {}", out.len(), out.join(",")))
            }),
        "digest" => fs::read(target)
            .map_err(|e| e.to_string())
            .and_then(|bytes| {
                let src = String::from_utf8(bytes.clone()).map_err(|e| e.to_string())?;
                let forms = parse_sexprs(&src, limits).map_err(|e| e.to_string())?;
                let mut sem = Vec::with_capacity(forms.len());
                for f in &forms {
                    sem.push(snode_semantic_digest(f).map_err(|e| e.to_string())?);
                }
                serde_json::to_string_pretty(&serde_json::json!({
                    "exact_digest": exact_bytes_digest(&bytes),
                    "semantic_digests": sem,
                }))
                .map_err(|e| e.to_string())
            }),
        "validate-seed" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|src| {
                let summary = validate_seed_bundle(&src, limits).map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())
            }),
        "validate-package" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|raw| {
                let abi_s = args.get(3).map(String::as_str).unwrap_or("1.0.0");
                let abi = SemVer::parse(abi_s).map_err(|e| e.to_string())?;
                let manifest =
                    HBPkgManifest::parse_json_validated(&raw, abi, &[]).map_err(|e| e.to_string())?;
                let digest = manifest.canonical_digest().map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&serde_json::json!({
                    "name": manifest.name,
                    "version": manifest.version,
                    "canonical_digest": digest,
                    "optional_extension_keys": manifest.optional_extensions.keys().collect::<Vec<_>>(),
                }))
                .map_err(|e| e.to_string())
            }),
        "quarantine-check" => fs::read_to_string(target)
            .map_err(|e| e.to_string())
            .and_then(|raw| {
                let abi_s = args.get(3).map(String::as_str).unwrap_or("1.0.0");
                let abi = SemVer::parse(abi_s).map_err(|e| e.to_string())?;
                let bundle: HBPkgBundle =
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                let store = PackageStore::new();
                let limits = QuarantineLimits::default();
                let digest = store
                    .verify_in_quarantine(&bundle, abi, &[], &limits)
                    .map_err(|e| e.to_string())?;
                serde_json::to_string_pretty(&serde_json::json!({
                    "package": bundle.manifest.name,
                    "version": bundle.manifest.version,
                    "bundle_digest": digest,
                    "quarantine_passed": true,
                    "file_count": bundle.files.len(),
                    "symbol_count": bundle.symbol_map.len(),
                }))
                .map_err(|e| e.to_string())
            }),
        "tokenize" => {
            let lang = args.get(3).map(String::as_str);
            let ir = lower_to_meaning_ir(target, lang);
            serde_json::to_string_pretty(&ir).map_err(|e| e.to_string())
        }
        other => Err(format!("Unknown command {other:?}\n{}", usage())),
    };

    match res {
        Ok(out) => {
            println!("{out}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::from(1)
        }
    }
}
