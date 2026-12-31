//! M5/R4 federation, Lamport clocks, bounded queues, late-event deduplication,
//! hop-by-hop delegation narrowing, and WebRTC signaling state machine (zero Python).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use hbllm_hcir_kernel::{DelegatedScope, DelegationAuthority, DelegationToken};
use serde::{Deserialize, Serialize};

/// Monotonic Lamport logical clock for causal event ordering across peers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub struct LamportClock(pub u64);

impl LamportClock {
    pub fn tick(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }

    pub fn observe(&mut self, remote_ts: u64) -> u64 {
        self.0 = self.0.max(remote_ts) + 1;
        self.0
    }
}

/// Authenticated federation message envelope carrying narrowed delegated scope.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FederationEnvelope {
    pub event_id: String,
    pub from_peer: String,
    pub to_peer: String,
    pub lamport_ts: u64,
    pub token: DelegationToken,
    pub payload: serde_json::Value,
}

/// Minimal WebRTC signaling session state machine.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalingState {
    Idle,
    OfferSent,
    AnswerReceived,
    Connected,
    Closed,
}

/// Bounded ceiling on live WebRTC signaling sessions tracked per `FederationNode`.
pub const MAX_SIGNALING_SESSIONS: usize = 1024;

/// Bounded, deduplicating federation router enforcing scope narrowing on every hop.
pub struct FederationNode {
    peer_id: String,
    clock: LamportClock,
    max_queue_len: usize,
    seen_events: BTreeSet<String>,
    inbox: VecDeque<FederationEnvelope>,
    signaling: BTreeMap<String, SignalingState>,
    pub dropped_overflow_count: u64,
}

impl FederationNode {
    pub fn new(peer_id: impl Into<String>, max_queue_len: usize) -> Self {
        Self {
            peer_id: peer_id.into(),
            clock: LamportClock::default(),
            max_queue_len: max_queue_len.max(1),
            seen_events: BTreeSet::new(),
            inbox: VecDeque::new(),
            signaling: BTreeMap::new(),
            dropped_overflow_count: 0,
        }
    }

    pub fn clock(&self) -> u64 {
        self.clock.0
    }

    /// Receive a federated envelope, verifying delegated token scope & deduplicating late events.
    pub fn receive(
        &mut self,
        delegation: &DelegationAuthority,
        env: FederationEnvelope,
        expected_purpose: &str,
        required_scope: DelegatedScope,
        now_ms: u64,
    ) -> Result<bool, String> {
        if env.to_peer != self.peer_id {
            return Err(format!("wrong recipient peer {:?}", env.to_peer));
        }
        if env.token.scope < required_scope {
            return Err("insufficient delegated scope".to_string());
        }
        delegation
            .verify_and_consume(&env.token, &self.peer_id, expected_purpose, now_ms)
            .map_err(|e| format!("delegation rejected: {e:?}"))?;
        if !self.seen_events.insert(env.event_id.clone()) {
            return Ok(false); // late/duplicate event deduplicated safely
        }
        self.clock.observe(env.lamport_ts);
        if self.inbox.len() >= self.max_queue_len {
            self.inbox.pop_front();
            self.dropped_overflow_count = self.dropped_overflow_count.saturating_add(1);
        }
        self.inbox.push_back(env);
        Ok(true)
    }

    pub fn drain_inbox(&mut self) -> Vec<FederationEnvelope> {
        self.inbox.drain(..).collect()
    }

    pub fn signaling_transition(
        &mut self,
        session_id: &str,
        next: SignalingState,
    ) -> Result<SignalingState, String> {
        if !self.signaling.contains_key(session_id)
            && self.signaling.len() >= MAX_SIGNALING_SESSIONS
        {
            if let Some(evict) = self
                .signaling
                .iter()
                .find_map(|(k, v)| (*v == SignalingState::Closed).then(|| k.clone()))
            {
                self.signaling.remove(&evict);
            } else {
                return Err("signaling session limit reached".to_string());
            }
        }
        let cur = self
            .signaling
            .get(session_id)
            .copied()
            .unwrap_or(SignalingState::Idle);
        let allowed = matches!(
            (cur, next),
            (SignalingState::Idle, SignalingState::OfferSent)
                | (SignalingState::OfferSent, SignalingState::AnswerReceived)
                | (SignalingState::AnswerReceived, SignalingState::Connected)
                | (SignalingState::Closed, SignalingState::OfferSent)
                | (_, SignalingState::Closed)
        );
        if !allowed {
            return Err(format!("invalid signaling transition {cur:?} -> {next:?}"));
        }
        self.signaling.insert(session_id.to_string(), next);
        Ok(next)
    }

    pub fn signaling_state(&self, session_id: &str) -> SignalingState {
        self.signaling
            .get(session_id)
            .copied()
            .unwrap_or(SignalingState::Idle)
    }

    /// Controlled loopback offer/answer + bounded payload transfer (`W03`).
    /// Never pretends an external ICE/TURN peer transport is connected.
    pub fn negotiate_loopback(
        &mut self,
        session_id: &str,
        offer_sdp: &str,
        answer_sdp: &str,
        payload: &[u8],
    ) -> Result<serde_json::Value, String> {
        if session_id.trim().is_empty()
            || offer_sdp.trim().is_empty()
            || answer_sdp.trim().is_empty()
        {
            return Err("session_id, offer_sdp, and answer_sdp required".into());
        }
        if payload.len() > 64 * 1024 {
            self.dropped_overflow_count = self.dropped_overflow_count.saturating_add(1);
            return Err("loopback transfer exceeds 64 KiB backpressure limit".into());
        }
        self.signaling_transition(session_id, SignalingState::OfferSent)?;
        self.signaling_transition(session_id, SignalingState::AnswerReceived)?;
        self.signaling_transition(session_id, SignalingState::Connected)?;
        let digest = blake3::hash(payload).to_hex().to_string();
        Ok(serde_json::json!({
            "session_id": session_id,
            "state": "connected",
            "transport_mode": "loopback_controlled",
            "offer_digest": blake3::hash(offer_sdp.as_bytes()).to_hex().to_string(),
            "answer_digest": blake3::hash(answer_sdp.as_bytes()).to_hex().to_string(),
            "bytes_transferred": payload.len(),
            "payload_digest": digest,
        }))
    }
}
