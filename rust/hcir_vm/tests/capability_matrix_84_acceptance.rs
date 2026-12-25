//! Native acceptance test verifying all 84 exact capability contracts from
//! `capability_contract_matrix.tsv`.

use std::collections::BTreeSet;

use hbllm_hcir_vm::{
    BranchMode, CapabilityClass, CognitiveMode, CognitiveStatus, NativeCapabilityRegistry,
    ALL_84_CAPABILITY_NAMES,
};

fn all_scopes() -> BTreeSet<String> {
    [
        "code.read",
        "math.propose",
        "math.read",
        "motor.actuate",
        "learning.write",
        "state.write",
        "io.read",
        "planning.read",
        "kb.read",
    ]
    .into_iter()
    .map(str::to_string)
    .collect()
}

#[test]
fn all_84_capabilities_match_matrix_and_enforce_modes_and_zero_effects_on_deny() {
    let reg = NativeCapabilityRegistry::with_all_84();
    assert_eq!(reg.len(), 84);
    assert_eq!(ALL_84_CAPABILITY_NAMES.len(), 84);

    // Cross-check exact names against reports/migration-progress/capability_contract_matrix.tsv
    let matrix_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/migration-progress/capability_contract_matrix.tsv");
    let raw = std::fs::read_to_string(matrix_path).expect("read capability_contract_matrix.tsv");
    let matrix_names: BTreeSet<String> = raw
        .lines()
        .skip(1)
        .filter_map(|l| l.split('\t').next().map(str::to_string))
        .collect();
    let reg_names: BTreeSet<String> = reg.names().into_iter().map(str::to_string).collect();
    assert_eq!(reg_names, matrix_names);

    let scopes = all_scopes();
    let empty_args = serde_json::json!({});

    for name in ALL_84_CAPABILITY_NAMES {
        let m = reg.get(name).expect("manifest exists");
        // 1. Missing principal must ALWAYS deny with zero effects.
        let no_principal = reg.dispatch(
            name,
            BranchMode::Live,
            CognitiveMode::Execute,
            None,
            &scopes,
            &empty_args,
        );
        assert_eq!(no_principal.effects_committed, 0, "{name} leaked effects");
        assert!(matches!(
            no_principal.status,
            CognitiveStatus::Denied | CognitiveStatus::UnsupportedMode
        ));

        // 2. Effectful classes must deny in ReadOnly with zero effects.
        if m.class.is_effectful() {
            let ro = reg.dispatch(
                name,
                BranchMode::Live,
                CognitiveMode::ReadOnly,
                Some("alice"),
                &scopes,
                &empty_args,
            );
            assert_eq!(ro.effects_committed, 0, "{name} wrote in ReadOnly");
            assert_eq!(ro.status, CognitiveStatus::UnsupportedMode);
        }

        // 3. External actions must deny in Simulation with zero effects.
        if m.class == CapabilityClass::ExternalAction {
            let sim = reg.dispatch(
                name,
                BranchMode::Simulation,
                CognitiveMode::Execute,
                Some("alice"),
                &scopes,
                &empty_args,
            );
            assert_eq!(sim.effects_committed, 0);
            assert_eq!(sim.status, CognitiveStatus::UnsupportedMode);
        }
    }

    // 4. Specific finding probes: code.python_ast unavailable, math.discover proposal-only,
    // CU-007/CU-008 fail-closed!
    assert_eq!(
        reg.dispatch(
            "code.python_ast",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &empty_args
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    let disc = reg.dispatch(
        "math.discover",
        BranchMode::Live,
        CognitiveMode::Propose,
        Some("alice"),
        &scopes,
        &empty_args,
    );
    assert_eq!(disc.status, CognitiveStatus::ProposalOnly);
    assert_eq!(disc.effects_committed, 0);

    let err_eval = reg.dispatch(
        "world.evaluate_error",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        Some("alice"),
        &scopes,
        &serde_json::json!({"predicted": 20.0, "observed": 23.0}),
    );
    assert_eq!(err_eval.status, CognitiveStatus::Ok);
    assert_eq!(err_eval.payload["abs_error"], 3.0);

    assert_eq!(
        reg.dispatch(
            "world.evaluate_error",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &empty_args
        )
        .status,
        CognitiveStatus::InvalidInput
    );
    assert_eq!(
        reg.dispatch(
            "world.predict",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            Some("alice"),
            &scopes,
            &serde_json::json!({"kernel_present": false})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    assert_eq!(
        reg.dispatch(
            "planning.generate_candidates",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({"fail_closed_missing_solver": true})
        )
        .status,
        CognitiveStatus::UnavailableProvider
    );
    assert_eq!(
        reg.dispatch(
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            Some("alice"),
            &scopes,
            &serde_json::json!({"cost": 50, "budget_limit": 10})
        )
        .status,
        CognitiveStatus::BudgetExhausted
    );
}
