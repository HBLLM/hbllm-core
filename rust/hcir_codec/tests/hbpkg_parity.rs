//! Wave 2 parity tests for `hbllm/hbpkg/{manifest,packager,installer,parser}.py`.

use std::collections::BTreeMap;

use hbllm_hcir_codec::{
    is_safe_package_name, is_safe_relative_subpath, is_safe_version, CapabilityDeclaration,
    HBPkgBundle, HBPkgManifest, PackageStore, PermissionScope, QuarantineLimits, SemVer,
    SkillParser,
};

fn host() -> SemVer {
    SemVer {
        major: 1,
        minor: 2,
        patch: 0,
    }
}

fn sample_bundle(name: &str, perms: Vec<PermissionScope>, file_path: &str) -> HBPkgBundle {
    let mut files = BTreeMap::new();
    files.insert(file_path.to_string(), "skill: hello\n".to_string());
    let mut symbol_map = BTreeMap::new();
    symbol_map.insert("local_greet".to_string(), "greet".to_string());
    HBPkgBundle {
        manifest: HBPkgManifest {
            name: name.to_string(),
            version: "1.0.0".to_string(),
            min_abi_version: "1.0.0".to_string(),
            description: "sample skill package".to_string(),
            capabilities: vec![CapabilityDeclaration {
                name: "text.greet".to_string(),
                purpose: "greeting".to_string(),
                domains: vec!["language".to_string()],
                estimated_latency_ms: 10.0,
                confidence: 0.9,
                side_effects: vec![],
            }],
            permissions: perms,
            dependencies: BTreeMap::new(),
            asset_dirs: vec!["assets".to_string()],
            optional_extensions: BTreeMap::from([(
                "x-custom".to_string(),
                serde_json::json!({"nested": true}),
            )]),
            required_features: vec!["hcir_v2".to_string()],
            extra_fields: BTreeMap::new(),
        },
        files,
        symbol_map,
        optional_extensions: BTreeMap::from([("x-bundle".to_string(), serde_json::json!(42))]),
    }
}

#[test]
fn hb101_manifest_and_path_traversal_confinement() {
    for good in ["safe-agent", "pkg_1.0", "a"] {
        assert!(is_safe_package_name(good), "expected safe: {good}");
    }
    for bad in ["", "../evil", "a/b", ".hidden", "a..b", "a\\b", "-bad"] {
        assert!(!is_safe_package_name(bad), "expected unsafe: {bad}");
    }
    assert!(is_safe_relative_subpath("assets/data.yaml"));
    for bad_path in [
        "",
        "/etc/passwd",
        "../escape",
        "assets/../../escape",
        "C:/Windows/sys",
        "a\\b",
        "bad\0name",
    ] {
        assert!(
            !is_safe_relative_subpath(bad_path),
            "expected unsafe subpath: {bad_path}"
        );
    }
    assert!(is_safe_version("1.2.3-alpha+1"));
    assert!(!is_safe_version("../1.0"));
}

#[test]
fn manifest_semver_features_and_unknown_extension_preservation() {
    let raw = serde_json::json!({
        "name": "safe-agent",
        "version": "1.0.0",
        "min_abi_version": "1.1.0",
        "required_features": ["hcir_v2"],
        "x_future_field": {"keep": [1, 2, 3]}
    })
    .to_string();
    let parsed = HBPkgManifest::parse_json_validated(&raw, host(), &["hcir_v2"]).unwrap();
    assert_eq!(
        parsed.extra_fields["x_future_field"],
        serde_json::json!({"keep": [1, 2, 3]})
    );
    assert!(HBPkgManifest::parse_json_validated(&raw, host(), &[]).is_err());
    assert!(HBPkgManifest::parse_json_validated(
        &raw,
        SemVer {
            major: 2,
            minor: 0,
            patch: 0
        },
        &["hcir_v2"]
    )
    .is_err());
}

#[test]
fn quarantine_dry_run_commit_owner_undo_and_isolated_export() {
    let mut store = PackageStore::new();
    let limits = QuarantineLimits::default();

    // Privileged permission rejected in learned_skills_only quarantine.
    let evil = sample_bundle("evil-pkg", vec![PermissionScope::Shell], "skills/run.hcir");
    assert!(store
        .verify_in_quarantine(&evil, host(), &["hcir_v2"], &limits)
        .is_err());

    // Traversal file rejected.
    let trav = sample_bundle("trav-pkg", vec![PermissionScope::ReadMemory], "../bad.hcir");
    assert!(store
        .verify_in_quarantine(&trav, host(), &["hcir_v2"], &limits)
        .is_err());

    let pkg_a = sample_bundle("pkg-a", vec![PermissionScope::ReadMemory], "a.hcir");
    let pkg_b = sample_bundle("pkg-b", vec![PermissionScope::ReadMemory], "b.hcir");

    let dry = store
        .dry_run_import(&pkg_a, "", host(), &["hcir_v2"], &limits)
        .unwrap();
    assert!(dry.quarantine_passed);
    assert!(store.files().is_empty());

    let undo_a = store
        .commit_import(&pkg_a, "", host(), &["hcir_v2"], &limits)
        .unwrap();
    let _undo_b = store
        .commit_import(&pkg_b, "", host(), &["hcir_v2"], &limits)
        .unwrap();

    // Export of pkg-a must never leak pkg-b even with empty namespace prefix.
    let exported_a = store.export_bundle("pkg-a", "").unwrap();
    assert_eq!(
        exported_a.files.keys().cloned().collect::<Vec<_>>(),
        vec!["a.hcir"]
    );
    assert_eq!(
        exported_a.optional_extensions["x-bundle"],
        serde_json::json!(42)
    );

    // Duplicate commit fails closed with conflict.
    assert!(store
        .commit_import(&pkg_a, "", host(), &["hcir_v2"], &limits)
        .is_err());

    // Undo pkg-a leaves pkg-b untouched; double-undo fails closed.
    store.undo_import(&undo_a).unwrap();
    assert!(!store.installed_packages().contains_key("pkg-a"));
    assert!(store.installed_packages().contains_key("pkg-b"));
    assert!(store.undo_import(&undo_a).is_err());
}

#[test]
fn skill_md_parser_extracts_frontmatter_and_body_sections() {
    let md = "\
---
name: deploy-to-staging
description: Deploy current branch
category: devops
trigger: deploy staging|push to staging|release staging
tools:
  - shell
  - git
tags:
  - deployment
  - ci-cd
version: 2
author: dumith
---

# Steps

1. Pull latest changes
2. Run the test suite
3. Verify health endpoint

# Success Criteria

Staging responds HTTP 200.

# Examples

User: \"Deploy my branch to staging\"
Assistant: \"Running deployment pipeline...\"

# Notes

Abort if tests fail.
";
    let parser = SkillParser::new();
    let skill = parser.parse_string(md).expect("valid SKILL.md");
    assert_eq!(skill.name, "deploy-to-staging");
    assert_eq!(skill.category, "devops");
    assert_eq!(skill.version, 2);
    assert_eq!(
        skill.trigger_patterns,
        vec!["deploy staging", "push to staging", "release staging"]
    );
    assert_eq!(skill.tools_used, vec!["shell", "git"]);
    assert_eq!(skill.tags, vec!["deployment", "ci-cd"]);
    assert_eq!(skill.steps.len(), 3);
    assert_eq!(skill.success_criteria, "Staging responds HTTP 200.");
    assert_eq!(skill.examples.len(), 1);
    assert_eq!(skill.examples[0]["user"], "Deploy my branch to staging");
    assert_eq!(skill.notes, "Abort if tests fail.");
    assert_eq!(skill.to_skill_json()["source"], "skill-md");

    // Missing name or frontmatter returns None (fail closed).
    assert!(parser.parse_string("# Steps\n1. Do nothing\n").is_none());
    assert!(parser.parse_string("---\ncategory: x\n---\n").is_none());
}
