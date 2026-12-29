//! Python payloads in the FIFO are opaque. Scalar decode-slot metadata is
//! tracked in Rust so steady-state steps avoid per-slot tuple marshaling.

use crate::scheduler::{DecodeRow, Scheduler};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "Scheduler", module = "kestrel_core")]
pub struct PyScheduler {
    inner: Scheduler<Py<PyAny>>,
}

// One tuple per occupied slot, matching serving.scheduler.DecodeRow.
type Row = (
    usize,
    i32,
    usize,
    Option<usize>,
    usize,
    usize,
    Option<usize>,
    bool,
);

impl<'py> FromPyObject<'py> for DecodeRow {
    fn extract_bound(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        let (offset, token, completed, max_tokens, reserved, unacked, window, terminal): Row =
            obj.extract()?;
        Ok(Self {
            offset,
            token,
            completed,
            max_tokens,
            reserved,
            unacked,
            window,
            terminal,
        })
    }
}

#[pymethods]
impl PyScheduler {
    #[new]
    #[pyo3(signature = (max_seq_len, prefill_step, max_batch_size=0))]
    fn new(max_seq_len: usize, prefill_step: usize, max_batch_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Scheduler::with_slots(max_seq_len, prefill_step, max_batch_size)
                .map_err(PyValueError::new_err)?,
        })
    }

    fn __len__(&self) -> usize {
        self.inner.queued()
    }

    fn enqueue(&mut self, id: String, payload: Py<PyAny>) {
        self.inner.enqueue(id, payload);
    }

    fn cancel(&mut self, id: &str) -> bool {
        self.inner.cancel(id)
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    fn admit(&mut self, prefill_busy: bool) -> Option<Py<PyAny>> {
        self.inner.admit(prefill_busy)
    }

    fn chunk_end(&self, offset: usize, prompt_len: usize) -> PyResult<usize> {
        self.inner
            .chunk_end(offset, prompt_len)
            .map_err(PyValueError::new_err)
    }

    fn free_slot(&self, occupied: Vec<bool>) -> Option<usize> {
        self.inner.free_slot(&occupied)
    }

    #[pyo3(signature = (offset, token, completed=0, max_tokens=None, reserved=0, unacked=0, window=None, terminal=false))]
    #[allow(clippy::too_many_arguments)]
    fn admit_slot(
        &mut self,
        offset: usize,
        token: i32,
        completed: usize,
        max_tokens: Option<usize>,
        reserved: usize,
        unacked: usize,
        window: Option<usize>,
        terminal: bool,
    ) -> Option<usize> {
        self.inner.admit_slot(DecodeRow {
            offset,
            token,
            completed,
            max_tokens,
            reserved,
            unacked,
            window,
            terminal,
        })
    }

    fn release_slot(&mut self, slot: usize) {
        self.inner.release_slot(slot);
    }

    fn clear_slots(&mut self) {
        self.inner.clear_slots();
    }

    fn reserve_slots(&mut self, slots: Vec<usize>) {
        self.inner.reserve_slots(&slots);
    }

    fn unreserve_slots(&mut self, slots: Vec<usize>) {
        self.inner.unreserve_slots(&slots);
    }

    fn ack_slot(&mut self, slot: usize, count: usize) {
        self.inner.ack_slot(slot, count);
    }

    fn update_slot(
        &mut self,
        slot: usize,
        offset: usize,
        token: i32,
        completed: usize,
        unacked: usize,
        terminal: bool,
    ) {
        self.inner
            .update_slot(slot, offset, token, completed, unacked, terminal);
    }

    fn has_runnable_decode(&self) -> bool {
        self.inner.has_runnable_decode()
    }

    fn plan_decode_slots(&self) -> (Vec<usize>, Vec<i32>, Vec<usize>) {
        let plan = self.inner.plan_decode_slots();
        (plan.slots, plan.tokens, plan.offsets)
    }

    fn plan_decode(&self, rows: Vec<Option<DecodeRow>>) -> (Vec<usize>, Vec<i32>, Vec<usize>) {
        let plan = self.inner.plan_decode(&rows);
        (plan.slots, plan.tokens, plan.offsets)
    }
}
