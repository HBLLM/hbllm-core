//! Native contract tests for V4 gates G25–G30.

use hbllm_hcir_kernel::{
    select_metacognitive_action, validate_bootstrap_asset, validate_promotion, BootstrapProfile,
    CandidatePromotion, ComputeProvider, CpuReferenceProvider, EpistemicCondition, ErasureFence,
    ExecutionBudget, KernelError, MetacognitiveAction, OriginTag, ProviderError, RetentionClass,
};

#[test]
fn g25_erasure_fence_blocks_backup_reinstatement() {
    let _ = (RetentionClass::DurableClaim, RetentionClass::AuditRecord);
    let mut fence = ErasureFence::new();
    fence.forget("rec-secret-1");
    assert!(fence.is_erased("rec-secret-1"));
    assert!(!fence.allow_restore("rec-secret-1"));
    assert!(fence.allow_restore("rec-public-2"));
}

#[test]
fn g26_bootstrap_profile_rejects_disallowed_origins() {
    assert_eq!(
        validate_bootstrap_asset(BootstrapProfile::Developmental, OriginTag::Mechanism),
        Ok(())
    );
    assert_eq!(
        validate_bootstrap_asset(BootstrapProfile::Developmental, OriginTag::Imported),
        Err(KernelError::Denied)
    );
    assert_eq!(
        validate_bootstrap_asset(BootstrapProfile::Developmental, OriginTag::Learned),
        Err(KernelError::Denied)
    );
    assert_eq!(
        validate_bootstrap_asset(BootstrapProfile::Educated, OriginTag::Imported),
        Ok(())
    );
    assert_eq!(
        validate_bootstrap_asset(BootstrapProfile::Experienced, OriginTag::Learned),
        Ok(())
    );
}

#[test]
fn g27_provider_contract_matches_reference_and_fails_explicitly() {
    struct UnavailableProvider;
    impl ComputeProvider for UnavailableProvider {
        fn id(&self) -> &'static str {
            "test-unavailable/1.0"
        }
        fn dot_f64(&self, _a: &[f64], _b: &[f64]) -> Result<f64, ProviderError> {
            Err(ProviderError::DeviceUnavailable)
        }
    }

    let cpu = CpuReferenceProvider;
    assert_eq!(cpu.dot_f64(&[1.0, 2.0], &[3.0, 4.0]), Ok(11.0));
    assert_eq!(
        cpu.dot_f64(&[1.0], &[1.0, 2.0]),
        Err(ProviderError::UnsupportedOperation)
    );
    assert_eq!(
        UnavailableProvider.dot_f64(&[1.0], &[1.0]),
        Err(ProviderError::DeviceUnavailable)
    );
}

#[test]
fn g28_execution_budget_is_bounded_and_inherited() {
    let mut parent = ExecutionBudget::new(2, 5, 1024);
    assert_eq!(parent.consume_step(), Ok(()));
    let child = parent.derive_child(10, 10);
    assert_eq!(child.remaining_steps, 1);
    assert_eq!(child.remaining_expansions, 5);
    assert_eq!(parent.consume_step(), Ok(()));
    assert_eq!(parent.consume_step(), Err(KernelError::Exhausted));
    assert_eq!(parent.consume_expansion(6), Err(KernelError::Exhausted));
}

#[test]
fn g29_learning_promotion_rejects_stale_unapproved_and_synthetic() {
    let ok = CandidatePromotion {
        candidate_id: "c1".into(),
        base_generation: 7,
        synthetic_only: false,
        approved: true,
    };
    assert_eq!(validate_promotion(&ok, 7), Ok(()));
    assert_eq!(validate_promotion(&ok, 8), Err(KernelError::StaleRevision));

    let synthetic = CandidatePromotion {
        synthetic_only: true,
        ..ok.clone()
    };
    assert_eq!(
        validate_promotion(&synthetic, 7),
        Err(KernelError::Conflict)
    );

    let unapproved = CandidatePromotion {
        approved: false,
        ..ok
    };
    assert_eq!(validate_promotion(&unapproved, 7), Err(KernelError::Denied));
}

#[test]
fn g30_metacognitive_actions_stay_distinct() {
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::Sufficient),
        MetacognitiveAction::Answer
    );
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::Unknown),
        MetacognitiveAction::Abstain
    );
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::Conflict),
        MetacognitiveAction::RequestVerification
    );
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::Unavailable),
        MetacognitiveAction::Abstain
    );
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::MissingModality),
        MetacognitiveAction::ObserveAgain
    );
    assert_eq!(
        select_metacognitive_action(EpistemicCondition::LowConfidence),
        MetacognitiveAction::Clarify
    );
}
