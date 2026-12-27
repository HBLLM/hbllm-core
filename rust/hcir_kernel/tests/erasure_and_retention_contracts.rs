//! Native contract tests for V4 gates G25–G30.

use hbllm_hcir_kernel::{
    scan_bootstrap_manifest, select_metacognitive_action, validate_bootstrap_asset,
    validate_promotion, BootstrapAsset, BootstrapManifest, BootstrapProfile, CandidatePromotion,
    ComputeProvider, CpuReferenceProvider, EpistemicCondition, ErasureFence, ExecutionBudget,
    ExpirationAction, KernelError, MetacognitiveAction, OriginTag, ProviderError, RetentionClass,
    RetentionPolicy, RetentionRegistry,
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

#[test]
fn g25_g26_wired_retention_quarantine_and_bootstrap_negative_scan() {
    let mut reg = RetentionRegistry::new();
    reg.register_policy(RetentionPolicy {
        class: RetentionClass::DerivedCache,
        max_age_ms: Some(60_000),
        expiration_action: ExpirationAction::EvictCache,
        allow_backup_restore_after_forget: true,
    });
    reg.register_policy(RetentionPolicy {
        class: RetentionClass::DurableClaim,
        max_age_ms: None,
        expiration_action: ExpirationAction::ForgetErase,
        allow_backup_restore_after_forget: false,
    });
    assert_eq!(
        reg.policy_for(RetentionClass::DerivedCache)
            .unwrap()
            .expiration_action,
        ExpirationAction::EvictCache
    );

    // Cache eviction MUST NOT forget record or block backup restore.
    reg.evict_cache("rec-cache-only");
    assert!(reg.is_cache_evicted("rec-cache-only"));
    assert!(!reg.is_forgotten("rec-cache-only"));
    assert!(reg.can_restore_from_backup("rec-cache-only"));

    // Forgetting quarantines dependent models and blocks backup resurrection.
    reg.forget_record("rec-forgotten", &["model:index-v1", "model:rerank-v2"]);
    assert!(reg.is_forgotten("rec-forgotten"));
    assert!(!reg.can_restore_from_backup("rec-forgotten"));
    assert!(reg.is_model_quarantined("model:index-v1"));
    assert!(reg.is_model_quarantined("model:rerank-v2"));
    assert!(!reg.is_model_quarantined("model:clean"));

    // G26 bootstrap negative scan: Developmental rejects target leaks and non-Mechanism origins.
    let dev_ok = BootstrapManifest {
        profile: BootstrapProfile::Developmental,
        assets: vec![BootstrapAsset {
            asset_id: "seed:spelke".into(),
            origin: OriginTag::Mechanism,
            target_mapping_leak: false,
            prior_checkpoint_lineage: None,
        }],
        prior_checkpoint_lineage: None,
    };
    assert_eq!(scan_bootstrap_manifest(&dev_ok), Ok(()));

    let dev_leak = BootstrapManifest {
        assets: vec![BootstrapAsset {
            asset_id: "seed:leak".into(),
            origin: OriginTag::Mechanism,
            target_mapping_leak: true,
            prior_checkpoint_lineage: None,
        }],
        ..dev_ok.clone()
    };
    assert_eq!(scan_bootstrap_manifest(&dev_leak), Err(KernelError::Denied));

    let dev_imported = BootstrapManifest {
        assets: vec![BootstrapAsset {
            asset_id: "seed:dict".into(),
            origin: OriginTag::Imported,
            target_mapping_leak: false,
            prior_checkpoint_lineage: None,
        }],
        ..dev_ok
    };
    assert_eq!(
        scan_bootstrap_manifest(&dev_imported),
        Err(KernelError::Denied)
    );

    // Educated permits Mechanism + Imported, rejects Observed/Learned.
    let edu_ok = BootstrapManifest {
        profile: BootstrapProfile::Educated,
        assets: vec![
            BootstrapAsset {
                asset_id: "seed:core".into(),
                origin: OriginTag::Mechanism,
                target_mapping_leak: false,
                prior_checkpoint_lineage: None,
            },
            BootstrapAsset {
                asset_id: "pkg:lex".into(),
                origin: OriginTag::Imported,
                target_mapping_leak: false,
                prior_checkpoint_lineage: None,
            },
        ],
        prior_checkpoint_lineage: None,
    };
    assert_eq!(scan_bootstrap_manifest(&edu_ok), Ok(()));
    let edu_bad = BootstrapManifest {
        assets: vec![BootstrapAsset {
            asset_id: "ep:obs".into(),
            origin: OriginTag::Observed,
            target_mapping_leak: false,
            prior_checkpoint_lineage: None,
        }],
        ..edu_ok
    };
    assert_eq!(scan_bootstrap_manifest(&edu_bad), Err(KernelError::Denied));

    // Experienced requires non-empty prior_checkpoint_lineage.
    let exp_missing = BootstrapManifest {
        profile: BootstrapProfile::Experienced,
        assets: vec![BootstrapAsset {
            asset_id: "skill:learned".into(),
            origin: OriginTag::Learned,
            target_mapping_leak: false,
            prior_checkpoint_lineage: None,
        }],
        prior_checkpoint_lineage: None,
    };
    assert_eq!(
        scan_bootstrap_manifest(&exp_missing),
        Err(KernelError::Denied)
    );
    let exp_ok = BootstrapManifest {
        prior_checkpoint_lineage: Some("blake3:0123456789abcdef".into()),
        ..exp_missing
    };
    assert_eq!(scan_bootstrap_manifest(&exp_ok), Ok(()));
}
