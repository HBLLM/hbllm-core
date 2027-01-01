//! Pure-Rust M5/R4 standalone composition root, server, auth, LargeIO,
//! federation, plugin host, and migration engine (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod auth;
pub mod capability_port;
pub mod cognition_api;
pub mod collection_handlers;
pub mod config;
pub mod doc_extract;
pub mod entrypoints;
pub mod federation_security;
pub mod ffi_bridge;
pub mod hcir_handlers;
pub mod language_pack;
pub mod large_io;
pub mod learning_api;
pub mod mcp_handler;
pub mod migration;
pub mod network;
pub mod network_core;
pub mod plugins;
pub mod presence_registry;
pub mod server;
pub mod sqlite_reader;
pub mod state_persist;

pub use auth::{
    require_permission, route_permission, AuthClaims, AuthError, AuthService, OidcClaims,
    OperationPermission, SessionEntry, SessionKey, VerifiedGrant,
};
pub use collection_handlers::CollectionRecoveryReport;
#[cfg(feature = "failpoints")]
pub use collection_handlers::CollectionUploadStop;
pub use config::{parse_deployment_profile, resolve_auth_secret, NodeConfig};
pub use entrypoints::{
    all_211_entrypoints, base64_encode, compute_ws_accept_key, entrypoint_audit_summary,
    find_entrypoint, match_route_template, sha1_digest, EntrypointAuditSummary,
    EntrypointDescriptor, EntrypointDisposition, ALL_211_ENTRYPOINTS,
};
pub use ffi_bridge::MobileRuntimeBridge;
pub use hcir_handlers::{
    dispatch_catalog_http_real, dispatch_catalog_http_real_with_content_type, HttpReply,
    InterventionRecord,
};
pub use large_io::{
    compute_canonical_span_digest, scoped_doc_key, AtomicDocumentStore, MigrationOwnershipMap,
    PinnedRead, PublishFaultPoint, ScopedDocumentPort, ScopedDocumentReader, SpanSearchHit,
    StagedDocument, UpgradeReport,
};
pub use migration::{
    classify_sql_table, DataMigrationEngine, LegacySourceRecord, MigratedRecord, MigrationReport,
    MigrationTargetState, SqlTableDisposition, SqliteMigrationReport, SqliteTableInventory,
    ALL_63_SQL_TABLES,
};
pub use network::{FederationEnvelope, FederationNode, LamportClock, SignalingState};
#[cfg(feature = "failpoints")]
pub use plugins::PluginPersistFault;
pub use plugins::{
    adapter_disposition_manifest, all_41_plugin_groups, AdapterDisposition, AdapterEntry,
    DeviceWireAck, DeviceWireFrame, DriverHost, InstalledPluginRecord, InstalledPluginSummary,
    PluginHost, PluginHostError, PluginPersistError, PluginPersistStage, PluginUninstallError,
};
pub use server::{
    route_catalog, workspace_snapshot_path, ws_decode_text_frame, ws_encode_text_frame,
    DeviceTransportFn, EmotionEntry, NodeServer, NodeServerState, RouteDescriptor,
    ScopedEmotionState,
};
pub use sqlite_reader::{
    parse_create_table_columns, SqliteDatabaseSnapshot, SqliteReader, SqliteRow, SqliteTableDump,
    SqliteValue,
};
pub use state_persist::{
    canonical_upload_digest, partition_snapshot_path, AdminDirectory, CollectionMembershipEntry,
    CollectionPinPolicy, CollectionUploadPhase, ConsolidationSummary, PendingCollectionUpload,
    ScopedWorkspacePort, VerifiedOutcomeRecord, WorkspaceOperationalState, WORKSPACE_STATE_EXT_KEY,
};
