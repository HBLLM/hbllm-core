use hbllm_contract_probe::*;
use std::collections::{BTreeMap, BTreeSet};
fn id(n: u8) -> Id { Id([n;16]) }
fn support(version: u64, weight_millionths: u32) -> Support {
    Support { version, weight_millionths }
}
#[test]
fn rejects_without_mutating_independent_support() {
    let prior = Snapshot {
        generation: 10,
        whole: Some(support(8,200_000)),
        sources: BTreeMap::from([(id(1),support(8,0)),(id(2),support(8,700_000))]),
    };
    for weight in [0,100_000] {
        assert_eq!(plan_override(&prior,support(8,weight)),Err(Failure::Conflict));
    }
    assert_eq!(plan_override(&prior,support(8,200_000)),Ok(None));
    assert_eq!(plan_override(&prior,support(7,0)),Err(Failure::Stale));
    let after = plan_override(&prior,support(9,150_000)).unwrap().unwrap();
    assert_eq!(prior.sources[&id(2)],support(8,700_000));
    assert_eq!(after.generation,11);
    assert!(after.sources.values().all(|s| *s == support(9,0)));
}
#[test]
fn label_free_roles() {
    let mut claim = Claim { relation:id(4),roles:BTreeMap::from([(id(5),id(6)),(id(7),id(8))]),
        positive:true,evidence:id(9),revision:11 };
    let registry = BTreeMap::from([(id(4),BTreeSet::from([id(5),id(7)]))]);
    assert_eq!(validate(&claim,&registry,11),Ok(()));
    assert_eq!(validate(&claim,&registry,12),Err(Failure::Stale));
    assert_eq!(validate(&claim,&BTreeMap::new(),11),Err(Failure::Unsupported));
    claim.roles.remove(&id(7));
    assert_eq!(validate(&claim,&registry,11),Err(Failure::InvalidRoles));
}

use hbllm_contract_probe::workspace::{Host, Recall};
fn retrieve(port: &dyn Recall, key: Id) -> Result<Option<Id>, Failure> {
    port.recall(key)
}
#[test]
fn identical_local_keys_are_private() {
    let h = Host::default();
    assert!(matches!(h.open(id(1),id(2),id(3)), Err(Failure::Denied)));
    for (t,w,p) in [(1,2,3),(4,2,3),(1,5,3),(1,2,6)] {
        h.set_access(id(t),id(w),id(p),true).unwrap();
        let ws = h.open(id(t),id(w),id(p)).unwrap();
        assert_eq!(retrieve(ws.memory(),id(7)), Ok(None));
        ws.memory().remember(id(7),id(t+w+p)).unwrap();
    }
    let a = h.open(id(1),id(2),id(3)).unwrap();
    assert_eq!(retrieve(a.memory(),id(7)), Ok(Some(id(6))));
}
#[test]
fn regrant_does_not_revive_old_handles() {
    let h = Host::default();
    h.set_access(id(1),id(2),id(3),true).unwrap();
    let old = h.open(id(1),id(2),id(3)).unwrap();
    h.set_access(id(1),id(2),id(3),false).unwrap();
    assert_eq!(old.memory().recall(id(7)),Err(Failure::Denied));
    h.set_access(id(1),id(2),id(3),true).unwrap();
    assert_eq!(old.memory().remember(id(7),id(8)),Err(Failure::Denied));
    let new = h.open(id(1),id(2),id(3)).unwrap();
    assert_eq!(new.memory().recall(id(7)),Ok(None));
}
