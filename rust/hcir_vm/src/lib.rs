//! Pure-Rust M3/R2 ISA v2 register-unification VM, bounded `CallStack`,
//! allowlisted syscall router, and durable workspace-scoped `TurnEngine`
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod registers;
pub mod turn;
pub mod vm;

pub use registers::{CallFrame, CallStack, RegisterFile};
pub use turn::{
    build_turn_response, compute_combined_digest, map_kernel_error, stage_turn_nodes, ActionStatus,
    MemoryUpdate, SensorObservation, TurnEngine, TurnError, TurnRequest, TurnResponse,
    TurnStageHook, SENSOR_NODE_PREFIX, VM_TURN_RECEIPT_KIND,
};
pub use vm::{DenyAllSyscalls, HcirVm, SyscallRouter, TraceStep, VmConfig, VmError, VmResult};
