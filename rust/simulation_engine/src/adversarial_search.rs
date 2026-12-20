//! Domain-blind compiled tree search ALU for turn-based lattice planning.
//!
//! Executes iterative-deepening Negamax + Alpha-Beta + Quiescence search with
//! Zobrist hashing, fixed-size transposition tables, killer move ordering, and
//! zero-allocation make/unmake state transitions over arbitrary `H x W` grids.

use std::collections::HashSet;
use std::time::{Duration, Instant};

const RAYS: [(i32, i32); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

const JUMPS: [(i32, i32); 8] = [
    (-2, -1),
    (-2, 1),
    (-1, -2),
    (-1, 2),
    (1, -2),
    (1, 2),
    (2, -1),
    (2, 1),
];

const TT_SIZE: usize = 65_536; // power of 2
const TT_MASK: usize = TT_SIZE - 1;
const MAX_PLIES: usize = 64;

#[derive(Clone, Copy)]
struct MoveCand {
    fr: usize,
    fc: usize,
    tr: usize,
    tc: usize,
    prio: f64,
}

#[derive(Clone)]
pub struct MoveSpec {
    pub ufdr: i32,
    pub udc: i32,
    pub sdr: i32,
    pub sdc: i32,
    pub max_s: i32,
    pub req_clear: bool,
    pub rej_steps: Vec<i32>,
    pub acc_ranks: Vec<i32>,
    pub rej_ranks: Vec<i32>,
    pub rej_exact: Vec<(i32, i32, bool, i32)>,
}

#[derive(Clone)]
pub struct UnitClassMeta {
    pub cid: i32,
    pub value: f64,
    pub is_crit: bool,
    pub promo_cid: i32,
}

#[derive(Clone)]
pub struct RootMoveInput {
    pub fr: usize,
    pub fc: usize,
    pub tr: usize,
    pub tc: usize,
    pub tag_prio: f64,
    pub is_probe: bool,
}

#[derive(Clone, Copy, Default)]
struct TTEntry {
    key: u64,
    score: f64,
    depth: i32,
    flag: u8, // 0 = EXACT, 1 = LOWER, 2 = UPPER
    best_fr: u8,
    best_fc: u8,
    best_tr: u8,
    best_tc: u8,
    valid: bool,
}

/// Persistent native TT + quiet history cache across consecutive search turns.
#[derive(Default)]
pub struct AdversarialSearchCache {
    h: usize,
    w: usize,
    rules_sig: u64,
    tt: Vec<TTEntry>,
    history: Vec<i32>,
}

impl AdversarialSearchCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.rules_sig = 0;
        self.tt.fill(TTEntry::default());
        self.history.fill(0);
    }
}

fn compute_rules_signature(
    classes: &[UnitClassMeta],
    spec_items: &[(i32, i32, bool, MoveSpec)],
) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64;
    for cm in classes {
        h = splitmix64(h ^ (cm.cid as u64) ^ cm.value.to_bits() ^ ((cm.is_crit as u64) << 1));
        h = splitmix64(h ^ (cm.promo_cid as u64));
    }
    h = splitmix64(h ^ (spec_items.len() as u64));
    for (cid, t, cap, sp) in spec_items {
        let mut x = ((cid & 0xffff) as u64)
            | (((*t as i64) & 0xff) as u64) << 16
            | ((*cap as u64) << 24)
            | (((sp.sdr as i64) & 0xff) as u64) << 32
            | (((sp.sdc as i64) & 0xff) as u64) << 40
            | (((sp.max_s as i64) & 0xff) as u64) << 48
            | ((sp.req_clear as u64) << 56);
        x ^= (((sp.ufdr as i64) & 0xffff) as u64) | ((((sp.udc as i64) & 0xffff) as u64) << 16);
        h = splitmix64(h ^ x);
        for &v in &sp.rej_steps {
            h = splitmix64(h ^ (v as u64));
        }
        for &v in &sp.acc_ranks {
            h = splitmix64(h ^ 0x1111_0000_0000_0000u64 ^ (v as u64));
        }
        for &v in &sp.rej_ranks {
            h = splitmix64(h ^ 0x2222_0000_0000_0000u64 ^ (v as u64));
        }
        for &(a, b, flg, c) in &sp.rej_exact {
            let ex = (a as u64) ^ ((b as u64) << 16) ^ ((flg as u64) << 32) ^ ((c as u64) << 40);
            h = splitmix64(h ^ ex);
        }
    }
    h
}

#[derive(Clone, Default)]
struct CapTable {
    ray_max: [i32; 8],
    jump_mask: u8,
    extras: Vec<(i32, i32, i32)>,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn ray_index(dr: i32, dc: i32) -> Option<usize> {
    match (dr, dc) {
        (-1, 0) => Some(0),
        (1, 0) => Some(1),
        (0, -1) => Some(2),
        (0, 1) => Some(3),
        (-1, -1) => Some(4),
        (-1, 1) => Some(5),
        (1, -1) => Some(6),
        (1, 1) => Some(7),
        _ => None,
    }
}

#[inline]
fn jump_index(dr: i32, dc: i32) -> Option<usize> {
    match (dr, dc) {
        (-2, -1) => Some(0),
        (-2, 1) => Some(1),
        (-1, -2) => Some(2),
        (-1, 2) => Some(3),
        (1, -2) => Some(4),
        (1, 2) => Some(5),
        (2, -1) => Some(6),
        (2, 1) => Some(7),
        _ => None,
    }
}

struct SearchState {
    fb: Vec<i16>,
    h: usize,
    w: usize,
    fs_pos: i32,
    fs_neg: i32,
    center_r: f64,
    center_c: f64,
    center_bonus: Vec<f64>,

    // Compact class lookup by `abs(tok)` -> slot
    cid_to_slot: Vec<usize>,
    slot_val: Vec<f64>,
    slot_crit: Vec<bool>,
    slot_promo: Vec<i16>,
    has_any_crit: bool,
    max_non_crit_val: f64,

    // Indexed as `(slot * 2 + team_idx) * 2 + is_cap_idx` (`team_idx`: 0 for +1, 1 for -1; `is_cap_idx`: 0 quiet, 1 cap)
    specs: Vec<Vec<MoveSpec>>,
    // Indexed as `slot * 2 + team_idx`
    caps: Vec<CapTable>,

    // Incremental board tracking
    crit_sq_pos: i32,
    crit_sq_neg: i32,
    crit_cnt_pos: i32,
    crit_cnt_neg: i32,
    non_empty_cnt: i32,
    zobrist_table: Vec<u64>, // `(sq * 129 + (tok + 64))` when `-64 <= tok <= 64`
    zobrist_side_neg: u64,
    cur_hash: u64,

    // Search infrastructure
    tt: Vec<TTEntry>,
    killers: Vec<Vec<(usize, usize, usize, usize)>>,
    history: Vec<i32>,
    move_scratch: Vec<Vec<MoveCand>>,
    nodes: u64,
    allow_deep_pruning: bool,
    timed_out: bool,
    deadline: Instant,
}

impl SearchState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        board: Vec<i16>,
        h: usize,
        w: usize,
        fs_pos: i32,
        fs_neg: i32,
        classes: &[UnitClassMeta],
        spec_items: Vec<(i32, i32, bool, MoveSpec)>,
        allow_deep_pruning: bool,
        deadline: Instant,
    ) -> Self {
        let n_sq = h * w;
        let max_cid = classes
            .iter()
            .map(|c| c.cid.max(0) as usize)
            .chain(board.iter().map(|&t| t.unsigned_abs() as usize))
            .chain(spec_items.iter().map(|s| s.0.max(0) as usize))
            .max()
            .unwrap_or(0)
            .clamp(16, 4096);

        let mut cid_to_slot = vec![usize::MAX; max_cid + 1];
        let mut slot_val = Vec::with_capacity(classes.len() + 1);
        let mut slot_crit = Vec::with_capacity(classes.len() + 1);
        let mut slot_promo = Vec::with_capacity(classes.len() + 1);

        // Slot 0 = fallback default for unknown class IDs
        slot_val.push(1.0);
        slot_crit.push(false);
        slot_promo.push(0);

        let mut has_any_crit = false;
        let mut max_non_crit_val = 1.0f64;
        for cm in classes {
            let cid_u = cm.cid.max(0) as usize;
            if cid_u < cid_to_slot.len() && cid_to_slot[cid_u] == usize::MAX {
                let slot = slot_val.len();
                cid_to_slot[cid_u] = slot;
                slot_val.push(cm.value);
                slot_crit.push(cm.is_crit);
                slot_promo.push(cm.promo_cid as i16);
                if cm.is_crit {
                    has_any_crit = true;
                } else if cm.value > max_non_crit_val {
                    max_non_crit_val = cm.value;
                }
            }
        }
        let n_slots = slot_val.len();

        let mut specs = vec![Vec::new(); n_slots * 4];
        let mut caps = vec![CapTable::default(); n_slots * 2];

        for (cid, t, is_cap, spec) in spec_items {
            let cid_u = cid.max(0) as usize;
            if cid_u >= cid_to_slot.len() {
                continue;
            }
            let slot = cid_to_slot[cid_u];
            if slot == usize::MAX {
                continue;
            }
            let t_idx = if t > 0 { 0 } else { 1 };
            let c_idx = if is_cap { 1 } else { 0 };
            if is_cap {
                let cap_tab = &mut caps[slot * 2 + t_idx];
                // Attacker moves `(sdr, sdc)` -> looking from target inward uses `(-sdr, -sdc)`
                let out_dr = -spec.sdr;
                let out_dc = -spec.sdc;
                if let Some(ri) = ray_index(out_dr, out_dc) {
                    if spec.max_s > cap_tab.ray_max[ri] {
                        cap_tab.ray_max[ri] = spec.max_s;
                    }
                } else if let Some(ji) = jump_index(out_dr, out_dc) {
                    if spec.max_s >= 1 {
                        cap_tab.jump_mask |= 1u8 << ji;
                    }
                } else {
                    cap_tab.extras.push((out_dr, out_dc, spec.max_s));
                }
            }
            specs[(slot * 2 + t_idx) * 2 + c_idx].push(spec);
        }

        let center_r = (h.saturating_sub(1)) as f64 * 0.5;
        let center_c = (w.saturating_sub(1)) as f64 * 0.5;
        let denom = center_r.max(1.0);
        let mut center_bonus = Vec::with_capacity(n_sq);
        for sq in 0..n_sq {
            let r = (sq / w) as f64;
            let c = (sq % w) as f64;
            center_bonus.push(0.04 * (2.0 - ((r - center_r).abs() + (c - center_c).abs()) / denom));
        }

        // Deterministic Zobrist keys for `-64..=64` token range per square
        let mut zobrist_table = vec![0u64; n_sq * 129];
        for sq in 0..n_sq {
            for off in 0..129usize {
                zobrist_table[sq * 129 + off] =
                    splitmix64(((sq as u64) << 8) | (off as u64) | 0xA5A5_0000_0000_0000);
            }
        }
        let zobrist_side_neg = splitmix64(0xDEAD_BEEF_CAFE_BABEu64);

        let mut crit_sq_pos = -1i32;
        let mut crit_sq_neg = -1i32;
        let mut crit_cnt_pos = 0i32;
        let mut crit_cnt_neg = 0i32;
        let mut non_empty_cnt = 0i32;
        let mut cur_hash = 0u64;

        for (sq, &tok) in board.iter().enumerate() {
            if tok == 0 {
                continue;
            }
            non_empty_cnt += 1;
            let t_off = ((tok as i32) + 64).clamp(0, 128) as usize;
            cur_hash ^= zobrist_table[sq * 129 + t_off];
            let cid_u = tok.unsigned_abs() as usize;
            let slot = if cid_u < cid_to_slot.len() {
                cid_to_slot[cid_u]
            } else {
                usize::MAX
            };
            if slot != usize::MAX && slot_crit[slot] {
                if tok > 0 {
                    crit_sq_pos = sq as i32;
                    crit_cnt_pos += 1;
                } else {
                    crit_sq_neg = sq as i32;
                    crit_cnt_neg += 1;
                }
            }
        }

        let move_scratch = (0..MAX_PLIES).map(|_| Vec::with_capacity(64)).collect();
        let killers = (0..MAX_PLIES)
            .map(|_| Vec::with_capacity(2))
            .collect::<Vec<_>>();
        let hist_len = if n_sq <= 256 { 2 * n_sq * n_sq } else { 0 };

        Self {
            fb: board,
            h,
            w,
            fs_pos,
            fs_neg,
            center_r,
            center_c,
            center_bonus,
            cid_to_slot,
            slot_val,
            slot_crit,
            slot_promo,
            has_any_crit,
            max_non_crit_val,
            specs,
            caps,
            crit_sq_pos,
            crit_sq_neg,
            crit_cnt_pos,
            crit_cnt_neg,
            non_empty_cnt,
            zobrist_table,
            zobrist_side_neg,
            cur_hash,
            tt: vec![TTEntry::default(); TT_SIZE],
            killers,
            history: vec![0; hist_len],
            move_scratch,
            nodes: 0,
            allow_deep_pruning,
            timed_out: false,
            deadline,
        }
    }

    #[inline]
    fn slot_of(&self, tok: i16) -> usize {
        let cid_u = tok.unsigned_abs() as usize;
        if cid_u < self.cid_to_slot.len() {
            let s = self.cid_to_slot[cid_u];
            if s != usize::MAX {
                return s;
            }
        }
        0
    }

    #[inline]
    fn own_rank(&self, r: usize, team: i32) -> i32 {
        let fs = if team > 0 { self.fs_pos } else { self.fs_neg };
        if fs < 0 {
            (self.h - 1 - r) as i32
        } else {
            r as i32
        }
    }

    #[inline]
    fn zobrist_tok(&self, sq: usize, tok: i16) -> u64 {
        if tok == 0 {
            0
        } else {
            let off = ((tok as i32) + 64).clamp(0, 128) as usize;
            self.zobrist_table[sq * 129 + off]
        }
    }

    fn board_zobrist(&self, board: &[i16]) -> u64 {
        let mut h = 0u64;
        for (sq, &tok) in board.iter().enumerate() {
            if tok != 0 {
                h ^= self.zobrist_tok(sq, tok);
            }
        }
        h
    }

    fn is_square_attacked(&self, kr: i32, kc: i32, by_team: i32) -> bool {
        let opp_idx = if by_team > 0 { 0 } else { 1 };
        let h_i = self.h as i32;
        let w_i = self.w as i32;
        let w_u = self.w;

        // 1. Axial & diagonal rays
        for (ri, &(dr, dc)) in RAYS.iter().enumerate() {
            let mut r = kr + dr;
            let mut c = kc + dc;
            let mut step = 1i32;
            while r >= 0 && r < h_i && c >= 0 && c < w_i {
                let otok = self.fb[(r as usize) * w_u + (c as usize)];
                if otok != 0 {
                    if (if otok > 0 { 1 } else { -1 }) == by_team {
                        let slot = self.slot_of(otok);
                        if slot != 0 {
                            let cap_tab = &self.caps[slot * 2 + opp_idx];
                            if cap_tab.ray_max[ri] >= step {
                                return true;
                            }
                            if !cap_tab.extras.is_empty() {
                                let tgt_dr = dr * step;
                                let tgt_dc = dc * step;
                                for &(edr, edc, emax) in &cap_tab.extras {
                                    if emax >= 1 && edr == tgt_dr && edc == tgt_dc {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
                r += dr;
                c += dc;
                step += 1;
            }
        }

        // 2. L-step (2, 1) jumps
        for (ji, &(dr, dc)) in JUMPS.iter().enumerate() {
            let r = kr + dr;
            let c = kc + dc;
            if r >= 0 && r < h_i && c >= 0 && c < w_i {
                let otok = self.fb[(r as usize) * w_u + (c as usize)];
                if otok != 0 && (if otok > 0 { 1 } else { -1 }) == by_team {
                    let slot = self.slot_of(otok);
                    if slot != 0 {
                        let cap_tab = &self.caps[slot * 2 + opp_idx];
                        if (cap_tab.jump_mask & (1u8 << ji)) != 0 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn is_crit_attacked(&self, team: i32) -> bool {
        if !self.has_any_crit {
            return false;
        }
        let opp = -team;
        let (cnt, c_sq) = if team > 0 {
            (self.crit_cnt_pos, self.crit_sq_pos)
        } else {
            (self.crit_cnt_neg, self.crit_sq_neg)
        };
        if cnt == 0 {
            return false;
        }
        if cnt == 1 && c_sq >= 0 {
            let kr = (c_sq as usize / self.w) as i32;
            let kc = (c_sq as usize % self.w) as i32;
            return self.is_square_attacked(kr, kc, opp);
        }
        for (sq, &tok) in self.fb.iter().enumerate() {
            if tok != 0
                && (if tok > 0 { 1 } else { -1 }) == team
                && self.slot_crit[self.slot_of(tok)]
            {
                let kr = (sq / self.w) as i32;
                let kc = (sq % self.w) as i32;
                if self.is_square_attacked(kr, kc, opp) {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn make_move(
        &mut self,
        fr: usize,
        fc: usize,
        tr: usize,
        tc: usize,
    ) -> (i16, i16, i32, i32, i32, i32) {
        let f_sq = fr * self.w + fc;
        let t_sq = tr * self.w + tc;
        let orig_tok = self.fb[f_sq];
        let cap_tok = self.fb[t_sq];
        let prev_state = (
            orig_tok,
            cap_tok,
            self.crit_sq_pos,
            self.crit_sq_neg,
            self.crit_cnt_pos,
            self.crit_cnt_neg,
        );

        let slot = self.slot_of(orig_tok);
        let t = if orig_tok > 0 { 1 } else { -1 };
        let promo = self.slot_promo[slot];
        let new_tok = if promo != 0 && self.own_rank(tr, t) == (self.h - 1) as i32 {
            if t > 0 {
                promo
            } else {
                -promo
            }
        } else {
            orig_tok
        };

        self.cur_hash ^= self.zobrist_tok(f_sq, orig_tok);
        if cap_tok != 0 {
            self.cur_hash ^= self.zobrist_tok(t_sq, cap_tok);
            self.non_empty_cnt -= 1;
            let cap_slot = self.slot_of(cap_tok);
            if self.slot_crit[cap_slot] {
                if cap_tok > 0 {
                    self.crit_cnt_pos -= 1;
                } else {
                    self.crit_cnt_neg -= 1;
                }
            }
        }
        self.cur_hash ^= self.zobrist_tok(t_sq, new_tok);

        if self.slot_crit[slot] {
            if new_tok > 0 {
                self.crit_sq_pos = t_sq as i32;
            } else {
                self.crit_sq_neg = t_sq as i32;
            }
        }

        self.fb[f_sq] = 0;
        self.fb[t_sq] = new_tok;
        prev_state
    }

    #[inline]
    fn unmake_move(
        &mut self,
        fr: usize,
        fc: usize,
        tr: usize,
        tc: usize,
        prev: (i16, i16, i32, i32, i32, i32),
    ) {
        let f_sq = fr * self.w + fc;
        let t_sq = tr * self.w + tc;
        let (orig_tok, cap_tok, cp, cn, ccp, ccn) = prev;
        let cur_t_tok = self.fb[t_sq];

        self.cur_hash ^= self.zobrist_tok(t_sq, cur_t_tok);
        self.cur_hash ^= self.zobrist_tok(f_sq, orig_tok);
        if cap_tok != 0 {
            self.cur_hash ^= self.zobrist_tok(t_sq, cap_tok);
            self.non_empty_cnt += 1;
        }

        self.fb[f_sq] = orig_tok;
        self.fb[t_sq] = cap_tok;
        self.crit_sq_pos = cp;
        self.crit_sq_neg = cn;
        self.crit_cnt_pos = ccp;
        self.crit_cnt_neg = ccn;
    }

    fn gen_moves(&mut self, ply: usize, team: i32, caps_only: bool) {
        let buf_idx = ply.min(MAX_PLIES - 1);
        let t_idx = if team > 0 { 0 } else { 1 };
        let h_i = self.h as i32;
        let w_i = self.w as i32;
        let w_u = self.w;
        let mut local_moves: Vec<MoveCand> = std::mem::take(&mut self.move_scratch[buf_idx]);
        local_moves.clear();

        for sq in 0..self.fb.len() {
            let tok = self.fb[sq];
            if tok == 0 || (if tok > 0 { 1 } else { -1 }) != team {
                continue;
            }
            let slot = self.slot_of(tok);
            if slot == 0 {
                continue;
            }
            let fr = sq / w_u;
            let fc = sq % w_u;
            let own_r = self.own_rank(fr, team);
            let c_val = self.slot_val[slot];
            let is_crit = self.slot_crit[slot];
            let promo = self.slot_promo[slot];
            let cb_before = self.center_bonus[sq];

            let modes: &[usize] = if caps_only { &[1] } else { &[1, 0] };
            for &c_idx in modes {
                let is_cap = c_idx == 1;
                let spec_list = &self.specs[(slot * 2 + t_idx) * 2 + c_idx];
                for sp in spec_list {
                    let mut tr_i = (fr as i32) + sp.sdr;
                    let mut tc_i = (fc as i32) + sp.sdc;
                    for step in 1..=sp.max_s {
                        if tr_i < 0 || tr_i >= h_i || tc_i < 0 || tc_i >= w_i {
                            break;
                        }
                        let tr = tr_i as usize;
                        let tc = tc_i as usize;
                        let dst_tok = self.fb[tr * w_u + tc];
                        if dst_tok != 0 {
                            if (if dst_tok > 0 { 1 } else { -1 }) == team {
                                break;
                            }
                            if !is_cap {
                                break;
                            }
                        } else if is_cap {
                            if sp.req_clear {
                                tr_i += sp.sdr;
                                tc_i += sp.sdc;
                                continue;
                            }
                            break;
                        }

                        if sp.rej_steps.contains(&step) {
                            if dst_tok != 0 {
                                break;
                            }
                            tr_i += sp.sdr;
                            tc_i += sp.sdc;
                            continue;
                        }
                        if step == 2
                            && !sp.acc_ranks.is_empty()
                            && !sp.acc_ranks.contains(&own_r)
                            && (sp.rej_ranks.contains(&own_r) || sp.max_s == 2)
                        {
                            if dst_tok != 0 {
                                break;
                            }
                            tr_i += sp.sdr;
                            tc_i += sp.sdc;
                            continue;
                        }
                        let ex_key = (sp.ufdr * step, sp.udc * step, is_cap, own_r);
                        if sp.rej_exact.contains(&ex_key) {
                            if dst_tok != 0 {
                                break;
                            }
                            tr_i += sp.sdr;
                            tc_i += sp.sdc;
                            continue;
                        }

                        let prio = if is_cap {
                            let d_slot = self.slot_of(dst_tok);
                            let d_val = self.slot_val[d_slot];
                            if self.allow_deep_pruning
                                && d_val < c_val - 0.35
                                && self.is_square_attacked(tr as i32, tc as i32, -team)
                            {
                                1.0 + d_val - 0.25 * c_val
                            } else if self.allow_deep_pruning {
                                100.0 + 10.0 * d_val - 0.1 * c_val
                            } else {
                                10.0 * d_val - 0.1 * c_val
                            }
                        } else if promo != 0 && own_r + sp.ufdr * step >= h_i - 1 {
                            8.0
                        } else {
                            (self.center_bonus[tr * w_u + tc] - cb_before) * 4.0
                                + if !is_crit && sp.ufdr > 0 { 0.05 } else { 0.0 }
                        };

                        local_moves.push(MoveCand {
                            fr,
                            fc,
                            tr,
                            tc,
                            prio,
                        });
                        if dst_tok != 0 {
                            break;
                        }
                        tr_i += sp.sdr;
                        tc_i += sp.sdc;
                    }
                }
            }
        }

        local_moves.sort_by(|a, b| b.prio.total_cmp(&a.prio));
        self.move_scratch[buf_idx] = local_moves;
    }

    fn eval_flat(&self, perspective: i32) -> f64 {
        let mut score = 0.0f64;
        let mut non_crit = 0i32;
        let mut has_pos_crit = false;
        let mut has_neg_crit = false;
        let mut pos_crit_rc = (0usize, 0usize);
        let mut neg_crit_rc = (0usize, 0usize);
        let mut units_sum_pos = 0i32;
        let mut units_sum_neg = 0i32;
        let w_u = self.w;
        let h_u = self.h;

        // First collect units / scores; defer sparse pursuit pass cleanly
        for sq in 0..self.fb.len() {
            let tok = self.fb[sq];
            if tok == 0 {
                continue;
            }
            let t = if tok > 0 { 1 } else { -1 };
            let slot = self.slot_of(tok);
            let val = self.slot_val[slot];
            let is_crit = self.slot_crit[slot];
            let r = sq / w_u;
            let c = sq % w_u;
            let own_r = self.own_rank(r, t);
            let cb = if is_crit {
                if t > 0 {
                    has_pos_crit = true;
                    pos_crit_rc = (r, c);
                } else {
                    has_neg_crit = true;
                    neg_crit_rc = (r, c);
                }
                0.0
            } else {
                non_crit += 1;
                let cb_val = self.center_bonus[sq];
                if val < 2.0 {
                    let central_file = c >= 1 && c <= w_u.saturating_sub(2);
                    let mut b = if central_file {
                        0.6 * cb_val + 0.018 * (own_r as f64)
                    } else {
                        0.0
                    };
                    if own_r >= (h_u as i32) - 3 {
                        b += 0.14 * ((own_r - ((h_u as i32) - 4)) as f64);
                    }
                    b
                } else if val <= 4.2 {
                    2.0 * cb_val + if own_r >= 1 { 0.14 } else { -0.10 }
                } else if val < 8.0 {
                    0.7 * cb_val + if own_r >= (h_u as i32) - 3 { 0.06 } else { 0.0 }
                } else {
                    0.5 * cb_val
                }
            };
            let tot = val + cb;
            if t == perspective {
                score += tot;
            } else {
                score -= tot;
            }
        }

        if self.has_any_crit && has_pos_crit && has_neg_crit {
            if non_crit >= 10 {
                for &(kt, (kr, kc)) in &[(1i32, pos_crit_rc), (-1i32, neg_crit_rc)] {
                    let k_own_r = self.own_rank(kr, kt);
                    let mut shield = 0i32;
                    let kr_i = kr as i32;
                    let kc_i = kc as i32;
                    for dr in -1..=1 {
                        let nr = kr_i + dr;
                        if nr >= 0 && nr < (h_u as i32) {
                            for dc in -1..=1 {
                                let nc = kc_i + dc;
                                if (dr != 0 || dc != 0) && nc >= 0 && nc < (w_u as i32) {
                                    let ntok = self.fb[(nr as usize) * w_u + (nc as usize)];
                                    if ntok != 0 && (if ntok > 0 { 1 } else { -1 }) == kt {
                                        shield += 1;
                                    }
                                }
                            }
                        }
                    }
                    let k_safety = 0.06 * (shield.min(4) as f64)
                        - if k_own_r >= 2 {
                            0.18 * (k_own_r as f64)
                        } else {
                            0.0
                        };
                    if kt == perspective {
                        score += k_safety;
                    } else {
                        score -= k_safety;
                    }
                }
            } else if non_crit <= 6 && score.abs() >= 2.2 {
                let win_t = if score > 0.0 {
                    perspective
                } else {
                    -perspective
                };
                let (lc_r, lc_c) = if win_t > 0 { neg_crit_rc } else { pos_crit_rc };
                let (wc_r, wc_c) = if win_t > 0 { pos_crit_rc } else { neg_crit_rc };
                let edge_d = ((lc_r as f64) - self.center_r)
                    .abs()
                    .max(((lc_c as f64) - self.center_c).abs());
                let corner_d =
                    ((lc_r as f64) - self.center_r).abs() + ((lc_c as f64) - self.center_c).abs();
                let k_dist =
                    ((wc_r as i32) - (lc_r as i32)).abs() + ((wc_c as i32) - (lc_c as i32)).abs();
                for sq in 0..self.fb.len() {
                    let tok = self.fb[sq];
                    if tok == 0 {
                        continue;
                    }
                    let t = if tok > 0 { 1 } else { -1 };
                    if t == win_t && !self.slot_crit[self.slot_of(tok)] {
                        let ur = (sq / w_u) as i32;
                        let uc = (sq % w_u) as i32;
                        let d = (ur - (lc_r as i32)).abs() + (uc - (lc_c as i32)).abs();
                        if win_t > 0 {
                            units_sum_pos += d;
                        } else {
                            units_sum_neg += d;
                        }
                    }
                }
                let u_dist = if win_t > 0 {
                    units_sum_pos
                } else {
                    units_sum_neg
                };
                let endgame_term = 0.30 * edge_d + 0.15 * corner_d
                    - 0.14 * (k_dist as f64)
                    - 0.05 * (u_dist as f64);
                if win_t == perspective {
                    score += endgame_term;
                } else {
                    score -= endgame_term;
                }
            }
        }
        score
    }

    #[inline]
    fn has_non_minimal_unit(&self, team: i32) -> bool {
        for &tok in &self.fb {
            if tok == 0 || (if tok > 0 { 1 } else { -1 }) != team {
                continue;
            }
            let slot = self.slot_of(tok);
            if !self.slot_crit[slot] && self.slot_val[slot] > 1.5 {
                return true;
            }
        }
        false
    }

    fn has_any_safe_move(&mut self, ply: usize, side: i32) -> bool {
        if !self.has_any_crit {
            return true;
        }
        self.gen_moves(ply, side, false);
        let n = self.move_scratch[ply.min(MAX_PLIES - 1)].len();
        for i in 0..n {
            let mv = self.move_scratch[ply.min(MAX_PLIES - 1)][i];
            let cap_tok = self.fb[mv.tr * self.w + mv.tc];
            if cap_tok != 0 && self.slot_crit[self.slot_of(cap_tok)] {
                return true;
            }
            let prev = self.make_move(mv.fr, mv.fc, mv.tr, mv.tc);
            let bad = self.is_crit_attacked(side);
            self.unmake_move(mv.fr, mv.fc, mv.tr, mv.tc, prev);
            if !bad {
                return true;
            }
        }
        false
    }

    #[inline]
    fn history_score(&self, team: i32, fr: usize, fc: usize, tr: usize, tc: usize) -> i32 {
        if self.history.is_empty() {
            return 0;
        }
        let n_sq = self.h * self.w;
        let t_idx = if team > 0 { 0 } else { 1 };
        let f_sq = fr * self.w + fc;
        let t_sq = tr * self.w + tc;
        self.history[(t_idx * n_sq + f_sq) * n_sq + t_sq]
    }

    #[inline]
    fn bump_history(&mut self, team: i32, fr: usize, fc: usize, tr: usize, tc: usize, depth: i32) {
        if self.history.is_empty() {
            return;
        }
        let n_sq = self.h * self.w;
        let t_idx = if team > 0 { 0 } else { 1 };
        let f_sq = fr * self.w + fc;
        let t_sq = tr * self.w + tc;
        let idx = (t_idx * n_sq + f_sq) * n_sq + t_sq;
        let bonus = depth * depth;
        self.history[idx] = (self.history[idx] + bonus).min(16_384);
    }

    fn quiesce(
        &mut self,
        ply: usize,
        cur_team: i32,
        mut alpha: f64,
        beta: f64,
        qdepth: i32,
        allow_timeout: bool,
    ) -> f64 {
        self.nodes += 1;
        if allow_timeout && (self.nodes & 1023) == 0 && Instant::now() >= self.deadline {
            self.timed_out = true;
            return alpha;
        }
        let stand_pat = self.eval_flat(cur_team);
        if stand_pat >= beta {
            return stand_pat;
        }
        let mut best_q = stand_pat;
        if alpha < stand_pat {
            alpha = stand_pat;
        }
        if qdepth <= 0 {
            return best_q;
        }
        if self.allow_deep_pruning
            && stand_pat.abs() < 150.0
            && stand_pat + self.max_non_crit_val + 0.75 < alpha
            && !self.is_crit_attacked(cur_team)
        {
            return best_q;
        }
        self.gen_moves(ply, cur_team, true);
        let buf_idx = ply.min(MAX_PLIES - 1);
        let n = self.move_scratch[buf_idx].len().min(10);
        for i in 0..n {
            let mv = self.move_scratch[buf_idx][i];
            let cap_tok = self.fb[mv.tr * self.w + mv.tc];
            if cap_tok != 0 && self.slot_crit[self.slot_of(cap_tok)] {
                return 250.0 + (qdepth as f64);
            }
            if self.allow_deep_pruning && cap_tok != 0 && stand_pat.abs() < 150.0 {
                let cap_v = self.slot_val[self.slot_of(cap_tok)];
                if stand_pat + cap_v + 1.25 < alpha {
                    continue;
                }
            }
            let prev = self.make_move(mv.fr, mv.fc, mv.tr, mv.tc);
            let sc = -self.quiesce(ply + 1, -cur_team, -beta, -alpha, qdepth - 1, allow_timeout);
            self.unmake_move(mv.fr, mv.fc, mv.tr, mv.tc, prev);
            if self.timed_out {
                return best_q;
            }
            if sc > best_q {
                best_q = sc;
                if sc >= beta {
                    return sc;
                }
                if sc > alpha {
                    alpha = sc;
                }
            }
        }
        best_q
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        ply: usize,
        cur_team: i32,
        depth: i32,
        mut alpha: f64,
        mut beta: f64,
        allow_timeout: bool,
        allow_null: bool,
    ) -> f64 {
        self.nodes += 1;
        if depth <= 0 {
            let in_check = self.is_crit_attacked(cur_team);
            if in_check && !self.has_any_safe_move(ply, cur_team) {
                return -250.0;
            }
            if self.has_any_crit
                && self.non_empty_cnt <= 10
                && !in_check
                && !self.has_any_safe_move(ply, cur_team)
            {
                return 0.0;
            }
            let qd = if self.allow_deep_pruning { 3 } else { 2 };
            return self.quiesce(ply, cur_team, alpha, beta, qd, allow_timeout);
        }

        if allow_timeout && (self.nodes & 1023) == 0 && Instant::now() >= self.deadline {
            self.timed_out = true;
            return self.eval_flat(cur_team);
        }

        let tt_key = self.cur_hash
            ^ if cur_team < 0 {
                self.zobrist_side_neg
            } else {
                0
            };
        let tt_idx = (tt_key as usize) & TT_MASK;
        let entry = self.tt[tt_idx];
        let mut tt_mv: Option<(usize, usize, usize, usize)> = None;
        if entry.valid && entry.key == tt_key {
            tt_mv = Some((
                entry.best_fr as usize,
                entry.best_fc as usize,
                entry.best_tr as usize,
                entry.best_tc as usize,
            ));
            if entry.depth >= depth {
                if entry.flag == 0 {
                    return entry.score;
                }
                if entry.flag == 1 && entry.score > alpha {
                    alpha = entry.score;
                } else if entry.flag == 2 && entry.score < beta {
                    beta = entry.score;
                }
                if alpha >= beta {
                    return entry.score;
                }
            }
        }
        let alpha_orig = alpha;

        let in_check = self.is_crit_attacked(cur_team);

        // Null-move pruning (strictly guarded against Zugzwang & critical threats)
        if self.allow_deep_pruning
            && allow_null
            && depth >= 3
            && !in_check
            && beta.abs() < 200.0
            && self.has_non_minimal_unit(cur_team)
        {
            let r = if depth >= 6 { 3 } else { 2 };
            let null_depth = (depth - 1 - r).max(0);
            let null_sc = -self.negamax(
                ply + 1,
                -cur_team,
                null_depth,
                -beta,
                -beta + 1e-6,
                allow_timeout,
                false,
            );
            if self.timed_out {
                return self.eval_flat(cur_team);
            }
            if null_sc >= beta {
                return beta;
            }
        }

        self.gen_moves(ply, cur_team, false);
        let buf_idx = ply.min(MAX_PLIES - 1);
        let total_cand = self.move_scratch[buf_idx].len();
        if total_cand == 0 {
            return if in_check {
                -250.0 - (depth as f64)
            } else if self.has_any_crit {
                0.0
            } else {
                self.eval_flat(cur_team)
            };
        }

        // Order TT move, killers, and quiet history scores before recursive search
        let d_idx = (depth as usize).min(MAX_PLIES - 1);
        let k0 = self.killers[d_idx].first().copied();
        let k1 = self.killers[d_idx].get(1).copied();
        if tt_mv.is_some() || k0.is_some() || (depth >= 2 && !self.history.is_empty()) {
            let mut slice = std::mem::take(&mut self.move_scratch[buf_idx]);
            for mv in &mut slice {
                if self.fb[mv.tr * self.w + mv.tc] == 0 {
                    mv.prio +=
                        (self.history_score(cur_team, mv.fr, mv.fc, mv.tr, mv.tc) as f64) * 1e-4;
                }
            }
            slice.sort_by(|a, b| {
                let amv = (a.fr, a.fc, a.tr, a.tc);
                let bmv = (b.fr, b.fc, b.tr, b.tc);
                let arank = if tt_mv == Some(amv) {
                    0u8
                } else if k0 == Some(amv) || k1 == Some(amv) {
                    1u8
                } else {
                    2u8
                };
                let brank = if tt_mv == Some(bmv) {
                    0u8
                } else if k0 == Some(bmv) || k1 == Some(bmv) {
                    1u8
                } else {
                    2u8
                };
                arank.cmp(&brank).then_with(|| b.prio.total_cmp(&a.prio))
            });
            self.move_scratch[buf_idx] = slice;
        }

        let try_limit = total_cand.min(56);
        let mut best_v = f64::NEG_INFINITY;
        let mut best_local: Option<(usize, usize, usize, usize)> = None;
        let mut safe_tried = 0usize;
        let check_ext = if self.allow_deep_pruning && in_check && depth <= 2 && ply < 10 {
            1
        } else {
            0
        };

        for i in 0..try_limit {
            let mv = self.move_scratch[buf_idx][i];
            let cap_tok = self.fb[mv.tr * self.w + mv.tc];
            if cap_tok != 0 && self.slot_crit[self.slot_of(cap_tok)] {
                return 250.0 + (depth as f64);
            }
            let prev = self.make_move(mv.fr, mv.fc, mv.tr, mv.tc);
            let bad = self.is_crit_attacked(cur_team);
            if bad {
                self.unmake_move(mv.fr, mv.fc, mv.tr, mv.tc, prev);
                continue;
            }
            safe_tried += 1;
            let next_depth = depth - 1 + check_ext;
            let mv_key = (mv.fr, mv.fc, mv.tr, mv.tc);
            let mut val: f64;
            if safe_tried == 1 {
                val = -self.negamax(
                    ply + 1,
                    -cur_team,
                    next_depth,
                    -beta,
                    -alpha,
                    allow_timeout,
                    true,
                );
            } else {
                let mut reduction = 0;
                if self.allow_deep_pruning
                    && depth >= 4
                    && safe_tried >= 5
                    && cap_tok == 0
                    && !in_check
                    && k0 != Some(mv_key)
                    && k1 != Some(mv_key)
                    && !self.is_crit_attacked(-cur_team)
                {
                    reduction = if depth >= 6 && safe_tried >= 10 { 2 } else { 1 };
                }
                let probe_d = (next_depth - reduction).max(0);
                val = -self.negamax(
                    ply + 1,
                    -cur_team,
                    probe_d,
                    -alpha - 1e-6,
                    -alpha,
                    allow_timeout,
                    true,
                );
                if !self.timed_out && reduction > 0 && val > alpha {
                    val = -self.negamax(
                        ply + 1,
                        -cur_team,
                        next_depth,
                        -alpha - 1e-6,
                        -alpha,
                        allow_timeout,
                        true,
                    );
                }
                if !self.timed_out && val > alpha && val < beta {
                    val = -self.negamax(
                        ply + 1,
                        -cur_team,
                        next_depth,
                        -beta,
                        -alpha,
                        allow_timeout,
                        true,
                    );
                }
            }
            self.unmake_move(mv.fr, mv.fc, mv.tr, mv.tc, prev);

            if self.timed_out {
                return if best_v > -1e8 {
                    best_v
                } else {
                    self.eval_flat(cur_team)
                };
            }
            if val > best_v {
                best_v = val;
                best_local = Some(mv_key);
            }
            if val > alpha {
                alpha = val;
            }
            if alpha >= beta {
                if cap_tok == 0 {
                    let km = &mut self.killers[d_idx];
                    if !km.contains(&mv_key) {
                        km.insert(0, mv_key);
                        if km.len() > 2 {
                            km.pop();
                        }
                    }
                    self.bump_history(cur_team, mv.fr, mv.fc, mv.tr, mv.tc, depth);
                }
                break;
            }
        }

        if safe_tried == 0 {
            return if in_check {
                -250.0 - (depth as f64)
            } else {
                0.0
            };
        }

        let flag = if best_v <= alpha_orig {
            2u8
        } else if best_v >= beta {
            1u8
        } else {
            0u8
        };
        let (bfr, bfc, btr, btc) = best_local.unwrap_or((0, 0, 0, 0));
        self.tt[tt_idx] = TTEntry {
            key: tt_key,
            score: best_v,
            depth,
            flag,
            best_fr: bfr as u8,
            best_fc: bfc as u8,
            best_tr: btr as u8,
            best_tc: btc as u8,
            valid: true,
        };
        best_v
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_adversarial_search(
    board: Vec<i16>,
    height: usize,
    width: usize,
    team: i32,
    fs_pos: i32,
    fs_neg: i32,
    classes: &[UnitClassMeta],
    spec_items: Vec<(i32, i32, bool, MoveSpec)>,
    root_moves: Vec<RootMoveInput>,
    history_boards: &[Vec<i16>],
    stand_pat_root: f64,
    max_depth: i32,
    time_budget_ms: f64,
) -> (usize, usize, usize, usize, f64, i32) {
    let mut cache = AdversarialSearchCache::new();
    run_adversarial_search_cached(
        board,
        height,
        width,
        team,
        fs_pos,
        fs_neg,
        classes,
        spec_items,
        root_moves,
        history_boards,
        stand_pat_root,
        max_depth,
        time_budget_ms,
        &mut cache,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_adversarial_search_cached(
    board: Vec<i16>,
    height: usize,
    width: usize,
    team: i32,
    fs_pos: i32,
    fs_neg: i32,
    classes: &[UnitClassMeta],
    spec_items: Vec<(i32, i32, bool, MoveSpec)>,
    root_moves: Vec<RootMoveInput>,
    history_boards: &[Vec<i16>],
    stand_pat_root: f64,
    max_depth: i32,
    time_budget_ms: f64,
    cache: &mut AdversarialSearchCache,
) -> (usize, usize, usize, usize, f64, i32) {
    let budget_secs = if time_budget_ms.is_finite() && time_budget_ms > 0.0 {
        (time_budget_ms / 1000.0).clamp(0.001, 3600.0)
    } else {
        0.001
    };
    let budget = Duration::from_secs_f64(budget_secs);
    let deadline = Instant::now() + budget;
    let effective_max_depth = max_depth.clamp(1, (MAX_PLIES - 1) as i32);
    let allow_deep = effective_max_depth >= 4;
    let sig = compute_rules_signature(classes, &spec_items)
        ^ if allow_deep { 0x9e37_79b9_7f4a_7c15 } else { 0 };
    let mut st = SearchState::new(
        board, height, width, fs_pos, fs_neg, classes, spec_items, allow_deep, deadline,
    );

    if allow_deep && cache.h == height && cache.w == width && cache.rules_sig == sig {
        if cache.tt.len() == TT_SIZE {
            st.tt = std::mem::take(&mut cache.tt);
        }
        if !cache.history.is_empty() && cache.history.len() == st.history.len() {
            let mut prev_hist = std::mem::take(&mut cache.history);
            for h in &mut prev_hist {
                *h >>= 1;
            }
            st.history = prev_hist;
        }
    }

    let mut hist_hashes: HashSet<u64> = HashSet::with_capacity(history_boards.len() * 2 + 4);
    for hb in history_boards {
        if hb.len() == st.fb.len() {
            hist_hashes.insert(st.board_zobrist(hb));
        }
    }

    if root_moves.is_empty() {
        return (0, 0, 0, 0, stand_pat_root, 0);
    }

    let mut best_mv = (
        root_moves[0].fr,
        root_moves[0].fc,
        root_moves[0].tr,
        root_moves[0].tc,
    );
    let mut best_score = -1e9f64;
    let mut best_raw_score = -1e9f64;
    let mut completed_depth = 0i32;
    let mut ordered = root_moves;

    for d in 1..=effective_max_depth {
        let allow_to = d > 1;
        st.timed_out = false;
        if allow_to && Instant::now() >= st.deadline {
            break;
        }
        ordered.sort_by(|a, b| {
            let a_best = (a.fr, a.fc, a.tr, a.tc) == best_mv;
            let b_best = (b.fr, b.fc, b.tr, b.tc) == best_mv;
            match (a_best, b_best) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => b.tag_prio.total_cmp(&a.tag_prio),
            }
        });

        let use_asp = d >= 3 && best_raw_score.abs() < 150.0;
        let (mut alpha, mut beta) = if use_asp {
            (best_raw_score - 1.25, best_raw_score + 1.25)
        } else {
            (-1e9f64, 1e9f64)
        };

        let mut cur_best_mv;
        let mut cur_best_sc;
        let mut cur_best_raw;
        let mut completed;

        'asp: loop {
            let alpha_orig = alpha;
            let beta_orig = beta;
            cur_best_mv = best_mv;
            cur_best_sc = f64::NEG_INFINITY;
            cur_best_raw = f64::NEG_INFINITY;
            completed = true;

            for (r_idx, rm) in ordered.iter().enumerate() {
                if allow_to && Instant::now() >= st.deadline {
                    completed = false;
                    break;
                }
                let adj_max = if rm.is_probe { 0.55 } else { 0.0 };
                let eff_alpha = if r_idx == 0 || cur_best_sc <= -1e8 {
                    alpha_orig
                } else {
                    (cur_best_sc - adj_max).max(alpha_orig)
                };
                let prev = st.make_move(rm.fr, rm.fc, rm.tr, rm.tc);
                let raw_val = if r_idx == 0 {
                    -st.negamax(1, -team, d - 1, -beta, -alpha_orig, allow_to, true)
                } else {
                    let probe = -st.negamax(
                        1,
                        -team,
                        d - 1,
                        -eff_alpha - 1e-6,
                        -eff_alpha,
                        allow_to,
                        true,
                    );
                    if !st.timed_out && probe > eff_alpha && probe < beta {
                        -st.negamax(1, -team, d - 1, -beta, -eff_alpha, allow_to, true)
                    } else {
                        probe
                    }
                };
                let nxt_hash = st.cur_hash;
                st.unmake_move(rm.fr, rm.fc, rm.tr, rm.tc, prev);

                if st.timed_out {
                    completed = false;
                    break;
                }
                let mut val = raw_val;
                if rm.is_probe && raw_val >= stand_pat_root - 0.5 && raw_val.abs() < 150.0 {
                    val += 0.55;
                }
                if !hist_hashes.is_empty()
                    && hist_hashes.contains(&nxt_hash)
                    && val > 0.4
                    && val < 150.0
                {
                    val -= 4.5;
                }
                if val > cur_best_sc {
                    cur_best_sc = val;
                    cur_best_raw = raw_val;
                    cur_best_mv = (rm.fr, rm.fc, rm.tr, rm.tc);
                }
            }
            if !completed || st.timed_out {
                break 'asp;
            }
            if use_asp
                && (cur_best_raw <= alpha_orig
                    || cur_best_raw >= beta_orig
                    || (!hist_hashes.is_empty() && cur_best_sc < alpha_orig))
            {
                alpha = -1e9f64;
                beta = 1e9f64;
                continue 'asp;
            }
            break 'asp;
        }
        if (completed && !st.timed_out) || d == 1 {
            best_mv = cur_best_mv;
            best_score = cur_best_sc;
            best_raw_score = cur_best_raw;
            completed_depth = d;
        }
    }

    if allow_deep {
        cache.h = height;
        cache.w = width;
        cache.rules_sig = sig;
        cache.tt = st.tt;
        cache.history = st.history;
    }

    (
        best_mv.0,
        best_mv.1,
        best_mv.2,
        best_mv.3,
        best_score,
        completed_depth,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adversarial_search_empty_root_moves_returns_sentinel() {
        let mut cache = AdversarialSearchCache::default();
        let res = run_adversarial_search_cached(
            vec![0; 4],
            2,
            2,
            1,
            0,
            0,
            &[],
            Vec::new(),
            Vec::new(),
            &[],
            1.25,
            2,
            10.0,
            &mut cache,
        );
        assert_eq!(res, (0, 0, 0, 0, 1.25, 0));
    }
}
