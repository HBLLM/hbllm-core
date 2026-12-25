//! Pure-Rust M5/R4 standalone composition root, server, auth, LargeIO,
//! federation, plugin host, and migration engine (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod auth;
pub mod config;
pub mod large_io;
pub mod migration;
pub mod network;
pub mod plugins;
pub mod server;

pub use auth::{AuthClaims, AuthError, AuthService, OidcClaims, SessionEntry, SessionKey};
pub use config::NodeConfig;
pub use large_io::{AtomicDocumentStore, PinnedRead, PublishFaultPoint, StagedDocument};
pub use migration::{
    DataMigrationEngine, LegacySourceRecord, MigratedRecord, MigrationReport, MigrationTargetState,
};
pub use network::{FederationEnvelope, FederationNode, LamportClock, SignalingState};
pub use plugins::{
    adapter_disposition_manifest, AdapterDisposition, AdapterEntry, DriverHost, PluginHost,
};
pub use server::{
    route_catalog, ws_decode_text_frame, ws_encode_text_frame, EmotionEntry, NodeServer,
    NodeServerState, RouteDescriptor, ScopedEmotionState,
};
