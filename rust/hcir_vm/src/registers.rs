//! Bounded ISA v2 working-memory register file (`$r0`..`$r7`) and cycle-checked `CallStack`
//! matching `hbllm/hcir/registers.py`.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::REGISTER_NAMES;

use crate::VmError;

/// Bounded 8-slot working-memory register file per call frame.
/// Explicitly tracks bound vs unbound slots so falsy values (`null`, `false`, `0`, `""`)
/// are preserved faithfully.
#[derive(Clone, Debug, Default)]
pub struct RegisterFile {
    slots: BTreeMap<String, serde_json::Value>,
}

impl RegisterFile {
    pub fn new() -> Self {
        Self::default()
    }

    fn check_slot(slot: &str) -> Result<(), VmError> {
        if REGISTER_NAMES.contains(&slot) {
            Ok(())
        } else {
            Err(VmError::InvalidRegister(slot.to_string()))
        }
    }

    pub fn is_bound(&self, slot: &str) -> Result<bool, VmError> {
        Self::check_slot(slot)?;
        Ok(self.slots.contains_key(slot))
    }

    pub fn get(&self, slot: &str) -> Result<Option<&serde_json::Value>, VmError> {
        Self::check_slot(slot)?;
        Ok(self.slots.get(slot))
    }

    pub fn set(&mut self, slot: &str, value: serde_json::Value) -> Result<(), VmError> {
        Self::check_slot(slot)?;
        self.slots.insert(slot.to_string(), value);
        Ok(())
    }

    pub fn snapshot(&self) -> BTreeMap<String, serde_json::Value> {
        self.slots.clone()
    }
}

/// Active call frame pushed by `Opcode::Call`.
#[derive(Clone, Debug)]
pub struct CallFrame {
    pub callee_id: String,
    pub args_digest: String,
    pub graph_revision: u64,
    pub return_pc: usize,
    pub registers: RegisterFile,
}

impl CallFrame {
    pub fn cycle_key(&self) -> (String, String, u64) {
        (
            self.callee_id.clone(),
            self.args_digest.clone(),
            self.graph_revision,
        )
    }
}

/// Bounded call stack with depth enforcement and exact cycle detection.
#[derive(Clone, Debug)]
pub struct CallStack {
    max_depth: usize,
    frames: Vec<CallFrame>,
    active_keys: BTreeSet<(String, String, u64)>,
}

impl CallStack {
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth,
            frames: Vec::new(),
            active_keys: BTreeSet::new(),
        }
    }

    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    pub fn push(&mut self, frame: CallFrame) -> Result<(), VmError> {
        if self.frames.len() >= self.max_depth {
            return Err(VmError::CallDepthExceeded(self.max_depth));
        }
        let key = frame.cycle_key();
        if self.active_keys.contains(&key) {
            return Err(VmError::CallCycle(frame.callee_id));
        }
        self.active_keys.insert(key);
        self.frames.push(frame);
        Ok(())
    }

    pub fn pop(&mut self) -> Option<CallFrame> {
        let frame = self.frames.pop()?;
        self.active_keys.remove(&frame.cycle_key());
        Some(frame)
    }
}
