//! Wave 4 parity tests for `hbllm/hbpkg/installer.py` (`SkillInstaller`).

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{
    is_valid_skill_name, CapabilityRegistrationPort, InMemorySkillRegistry, ParsedSkill,
    SkillInstaller, SkillRegistryPort,
};

struct MockCapRegistry {
    fail_on: Option<String>,
    registered: BTreeSet<String>,
}

impl CapabilityRegistrationPort for MockCapRegistry {
    fn register_skill_capability(&mut self, skill: &ParsedSkill) -> Result<(), String> {
        if self.fail_on.as_deref() == Some(skill.name.as_str()) {
            return Err("simulated cap registration failure".to_string());
        }
        self.registered.insert(skill.name.clone());
        Ok(())
    }

    fn unregister_skill_capability(&mut self, skill_name: &str) -> bool {
        self.registered.remove(skill_name)
    }
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w4_installer_{tag}_{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn w4_skill_installer_validates_rolls_back_and_blocks_symlinks_and_traversal() {
    assert!(is_valid_skill_name("deploy-app_1"));
    assert!(!is_valid_skill_name("../escape"));
    assert!(!is_valid_skill_name("a..b"));

    let dir = temp_dir("main");
    let good_file = dir.join("deploy.md");
    std::fs::write(
        &good_file,
        "---\nname: deploy-app\ndescription: demo\ntools:\n  - shell\n---\n\n# Steps\n\n1. Run check\n",
    )
    .unwrap();
    let rollback_file = dir.join("rollback.md");
    std::fs::write(
        &rollback_file,
        "---\nname: bad-cap\ndescription: fail cap\n---\n\n# Steps\n\n1. Fail step\n",
    )
    .unwrap();
    let no_steps = dir.join("empty.md");
    std::fs::write(&no_steps, "---\nname: no-steps\n---\n\n# Notes\nnone\n").unwrap();

    let installer = SkillInstaller::new();
    let mut skills = InMemorySkillRegistry::new();
    let mut caps = MockCapRegistry {
        fail_on: Some("bad-cap".to_string()),
        registered: BTreeSet::new(),
    };

    // Valid directory install: deploy-app succeeds, bad-cap rolls back atomically, no-steps fails.
    let batch = installer.install_directory(&dir, Some(&mut skills), Some(&mut caps));
    assert_eq!(batch.success_count(), 1);
    assert_eq!(batch.error_count(), 2);
    assert!(skills.get_skill("deploy-app").is_some());
    assert!(caps.registered.contains("deploy-app"));
    assert!(
        skills.get_skill("bad-cap").is_none(),
        "rollback must remove bad-cap from SkillRegistry"
    );

    // Path traversal rejected.
    let trav = dir.join("../deploy.md");
    assert!(installer
        .install_file(&trav, Some(&dir), Some(&mut skills), Some(&mut caps))
        .is_error());

    // Symlink rejected (Unix).
    #[cfg(unix)]
    {
        let link = dir.join("link.md");
        std::os::unix::fs::symlink(&good_file, &link).unwrap();
        let res = installer.install_file(&link, Some(&dir), Some(&mut skills), Some(&mut caps));
        assert!(res.is_error() && res.message.contains("symlink"));
    }

    // Atomic uninstall removes from both registries.
    assert!(installer.uninstall("deploy-app", Some(&mut skills), Some(&mut caps)));
    assert!(skills.get_skill("deploy-app").is_none());
    assert!(!caps.registered.contains("deploy-app"));

    let _ = std::fs::remove_dir_all(&dir);
}
