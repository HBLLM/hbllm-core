//! Isolated conformance example only. In-memory fixture only. No persistent storage, network, Python or live execution.
#![forbid(unsafe_code)]
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Id(pub [u8; 16]);


#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Claim {
    pub relation: Id,
    pub roles: BTreeMap<Id, Id>,
    pub positive: bool,
    pub evidence: Id,
    pub revision: u64,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Failure {
    Unsupported,
    Denied,
    InvalidRoles,
    Stale,
    Conflict,
    Exhausted,
}

/// Pure structural validation only. The workspace resolves evidence and authorizes writes.
pub fn validate(
    claim: &Claim,
    schemas: &BTreeMap<Id, BTreeSet<Id>>,
    current_revision: u64,
) -> Result<(), Failure> {
    let expected = schemas.get(&claim.relation).ok_or(Failure::Unsupported)?;
    if expected.is_empty() || !claim.roles.keys().eq(expected.iter()) {
        return Err(Failure::InvalidRoles);
    }
    if claim.revision != current_revision { return Err(Failure::Stale); }
    Ok(())
}

/// Pure decision before persistence. Requires a single comparable version domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Support {
    pub version: u64,
    pub weight_millionths: u32, // zero is a tombstone in this fixture
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Snapshot {
    pub generation: u64,
    pub whole: Option<Support>,
    pub sources: BTreeMap<Id, Support>,
}
pub fn plan_override(old: &Snapshot, proposed: Support) -> Result<Option<Snapshot>, Failure> {
    if proposed.weight_millionths > 1_000_000 { return Err(Failure::Conflict); }
    if old.sources.values().chain(old.whole.iter()).any(|x| x.version > proposed.version) {
        return Err(Failure::Stale);
    }
    if let Some(prior) = &old.whole {
        if prior.version == proposed.version {
            return if prior == &proposed { Ok(None) } else { Err(Failure::Conflict) };
        }
    }
    let mut next = old.clone();
    next.generation = old.generation.checked_add(1).ok_or(Failure::Exhausted)?;
    for source in next.sources.values_mut() {
        *source = Support { version: proposed.version, weight_millionths: 0 };
    }
    next.whole = Some(proposed);
    Ok(Some(next))
}

pub mod workspace {
    use super::{Failure, Id};
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    // Private namespace for this fixture. Production derives it from verified membership.
    #[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
    struct Partition { tenant: Id, workspace: Id, principal: Id }

    #[derive(Default)]
    struct State {
        grants: BTreeMap<Partition, (u64, bool)>,
        values: BTreeMap<(Partition, Id), Id>,
    }

    #[derive(Default)]
    pub struct Host(Arc<Mutex<State>>);
    pub struct Workspace { memory: Memory }
    pub struct Memory { state: Arc<Mutex<State>>, partition: Partition, epoch: u64 }

    impl Host {
        // Test host owns the administrative boundary. Never expose this to plugins.
        pub fn set_access(&self, tenant: Id, workspace: Id, principal: Id, allow: bool)
            -> Result<(), Failure> {
            let key = Partition { tenant, workspace, principal };
            let mut state = self.0.lock().map_err(|_| Failure::Denied)?;
            let entry = state.grants.entry(key).or_insert((0, false));
            *entry = (entry.0.checked_add(1).ok_or(Failure::Exhausted)?, allow);
            Ok(())
        }
        // Assumes caller authentication already happened at trusted ingress.
        pub fn open(&self, tenant: Id, workspace: Id, principal: Id)
            -> Result<Workspace, Failure> {
            let partition = Partition { tenant, workspace, principal };
            let state = self.0.lock().map_err(|_| Failure::Denied)?;
            let epoch = match state.grants.get(&partition).copied() {
                Some((e, true)) => e,
                _ => return Err(Failure::Denied),
            };
            Ok(Workspace { memory: Memory { state: Arc::clone(&self.0), partition, epoch } })
        }
    }
    impl Workspace {
        pub fn memory(&self) -> &Memory { &self.memory }
    }
    pub trait Recall {
        fn recall(&self, key: Id) -> Result<Option<Id>, Failure>;
    }
    impl Memory {
        fn checked(&self) -> Result<std::sync::MutexGuard<'_, State>, Failure> {
            let state = self.state.lock().map_err(|_| Failure::Denied)?;
            if state.grants.get(&self.partition).copied() != Some((self.epoch, true)) {
                return Err(Failure::Denied);
            }
            Ok(state)
        }
        pub fn remember(&self, key: Id, value: Id) -> Result<(), Failure> {
            self.checked()?.values.insert((self.partition, key), value);
            Ok(())
        }
    }
    impl Recall for Memory {
        fn recall(&self, key: Id) -> Result<Option<Id>, Failure> {
            Ok(self.checked()?.values.get(&(self.partition, key)).copied())
        }
    }
}
