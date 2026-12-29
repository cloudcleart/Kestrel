//! Worker-local batching policy. The queue provides O(1) FIFO admission and
//! cancellation, and optional stateful decode slots avoid per-step snapshot
//! marshaling across PyO3.

use std::collections::{HashMap, VecDeque};

pub struct Scheduler<T> {
    order: VecDeque<(u64, String)>,
    entries: HashMap<String, (u64, T)>,
    next_seq: u64,
    max_seq_len: usize,
    prefill_step: usize,
    slots: Vec<Option<DecodeRow>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeRow {
    pub offset: usize,
    pub token: i32,
    pub completed: usize,
    pub max_tokens: Option<usize>,
    pub reserved: usize,
    pub unacked: usize,
    pub window: Option<usize>,
    pub terminal: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub slots: Vec<usize>,
    pub tokens: Vec<i32>,
    pub offsets: Vec<usize>,
}

impl<T> Scheduler<T> {
    pub fn new(max_seq_len: usize, prefill_step: usize) -> Result<Self, &'static str> {
        Self::with_slots(max_seq_len, prefill_step, 0)
    }

    pub fn with_slots(
        max_seq_len: usize,
        prefill_step: usize,
        max_batch_size: usize,
    ) -> Result<Self, &'static str> {
        if max_seq_len == 0 || prefill_step == 0 {
            return Err("max_seq_len and prefill_step must be positive");
        }
        Ok(Self {
            order: VecDeque::new(),
            entries: HashMap::new(),
            next_seq: 1,
            max_seq_len,
            prefill_step,
            slots: vec![None; max_batch_size],
        })
    }

    pub fn queued(&self) -> usize {
        self.entries.len()
    }

    /// The engine enforces uniqueness across queued, prefilling and active IDs.
    pub fn enqueue(&mut self, id: String, payload: T) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.order.push_back((seq, id.clone()));
        self.entries.insert(id, (seq, payload));
        self.maybe_compact_queue();
    }

    pub fn cancel(&mut self, id: &str) -> bool {
        let removed = self.entries.remove(id).is_some();
        if removed {
            self.maybe_compact_queue();
        }
        removed
    }

    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }

    fn maybe_compact_queue(&mut self) {
        // Bound tombstone overhead while keeping enqueue/cancel amortized O(1).
        if self.order.len() > self.entries.len().saturating_mul(2).saturating_add(64) {
            let entries = &self.entries;
            self.order.retain(|(seq, id)| {
                entries.get(id).is_some_and(|(live_seq, _)| *live_seq == *seq)
            });
        }
    }

    /// A full decode batch still allows one independent prefill in progress.
    pub fn admit(&mut self, prefill_busy: bool) -> Option<T> {
        if prefill_busy {
            return None;
        }
        while let Some((seq, id)) = self.order.pop_front() {
            let is_live = self
                .entries
                .get(&id)
                .is_some_and(|(live_seq, _)| *live_seq == seq);
            if is_live {
                return self.entries.remove(&id).map(|(_, payload)| payload);
            }
        }
        None
    }

    /// Use the actual committed offset, including any shared prefix.
    pub fn chunk_end(&self, offset: usize, prompt_len: usize) -> Result<usize, &'static str> {
        if offset >= prompt_len || prompt_len > self.max_seq_len {
            return Err("expected offset < prompt length <= max_seq_len");
        }
        Ok(offset.saturating_add(self.prefill_step).min(prompt_len))
    }

    pub fn free_slot(&self, occupied: &[bool]) -> Option<usize> {
        occupied.iter().position(|&busy| !busy)
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn admit_slot(&mut self, row: DecodeRow) -> Option<usize> {
        let slot = self.slots.iter().position(Option::is_none)?;
        self.slots[slot] = Some(row);
        Some(slot)
    }

    pub fn release_slot(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            *entry = None;
        }
    }

    pub fn clear_slots(&mut self) {
        self.slots.fill(None);
    }

    pub fn reserve_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if let Some(Some(row)) = self.slots.get_mut(slot) {
                row.reserved = row.reserved.saturating_add(1);
            }
        }
    }

    pub fn unreserve_slots(&mut self, slots: &[usize]) {
        for &slot in slots {
            if let Some(Some(row)) = self.slots.get_mut(slot) {
                row.reserved = row.reserved.saturating_sub(1);
            }
        }
    }

    pub fn ack_slot(&mut self, slot: usize, count: usize) {
        if let Some(Some(row)) = self.slots.get_mut(slot) {
            row.unacked = row.unacked.saturating_sub(count);
        }
    }

    pub fn update_slot(
        &mut self,
        slot: usize,
        offset: usize,
        token: i32,
        completed: usize,
        unacked: usize,
        terminal: bool,
    ) {
        if let Some(Some(row)) = self.slots.get_mut(slot) {
            row.offset = offset;
            row.token = token;
            row.completed = completed;
            row.unacked = unacked;
            row.terminal = terminal;
        }
    }

    pub fn has_runnable_decode(&self) -> bool {
        self.slots
            .iter()
            .any(|row| row.as_ref().is_some_and(|r| self.can_reserve(r)))
    }

    pub fn plan_decode_slots(&self) -> DecodePlan {
        self.plan_decode(&self.slots)
    }

    fn can_reserve(&self, row: &DecodeRow) -> bool {
        !row.terminal
            && row.offset < self.max_seq_len - 1
            && row
                .max_tokens
                .is_none_or(|limit| row.completed.saturating_add(row.reserved) < limit)
            && row
                .window
                .is_none_or(|limit| row.unacked.saturating_add(row.reserved) < limit)
    }

    /// Preserve fixed slot positions. Paused rows receive zero input and
    /// are excluded from the sampler and the executor's KV write mask.
    pub fn plan_decode(&self, rows: &[Option<DecodeRow>]) -> DecodePlan {
        let mut plan = DecodePlan {
            slots: Vec::with_capacity(rows.len()),
            tokens: vec![0; rows.len()],
            offsets: vec![0; rows.len()],
        };
        for (slot, row) in rows.iter().enumerate() {
            if let Some(row) = row.as_ref().filter(|r| self.can_reserve(r)) {
                plan.slots.push(slot);
                plan.tokens[slot] = row.token;
                plan.offsets[slot] = row.offset;
            }
        }
        plan
    }
}
