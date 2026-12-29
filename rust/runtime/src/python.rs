//! Optional PyO3 extension exposing `kestrel_core` scheduler, allocator and prefix trie to Python.

use std::collections::{BTreeSet, HashMap};

use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::allocator::PageAllocator;
use crate::prefix_trie::PrefixTrie;

create_exception!(kestrel_core, OutOfPagesError, PyRuntimeError);

#[pyclass(name = "PageAllocator")]
pub struct PyPageAllocator {
    inner: PageAllocator,
}

#[pymethods]
impl PyPageAllocator {
    #[new]
    #[pyo3(signature = (page_size=128, max_pages=None))]
    fn new(page_size: usize, max_pages: Option<usize>) -> PyResult<Self> {
        let inner = PageAllocator::new(page_size, max_pages).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity
    }

    #[setter]
    fn set_capacity(&mut self, value: usize) {
        self.inner.capacity = value;
    }

    #[getter]
    fn num_pages(&self) -> usize {
        self.inner.num_allocated_pages
    }

    #[getter]
    fn used_count(&self) -> usize {
        self.inner.used_page_ids.len()
    }

    #[getter]
    fn live_span(&self) -> usize {
        self.inner.used_page_ids.last().map_or(0, |page| page + 1)
    }

    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    #[getter]
    fn reused_page_allocations(&self) -> usize {
        self.inner.reused_page_allocations
    }

    #[getter]
    fn used_page_ids(&self) -> BTreeSet<usize> {
        self.inner.used_page_ids.clone()
    }

    #[getter]
    fn free_page_ids(&self) -> Vec<usize> {
        self.inner.free_page_ids.clone()
    }

    fn is_used(&self, page_id: usize) -> bool {
        self.inner.used_page_ids.contains(&page_id)
    }

    fn all_used(&self, page_ids: Vec<usize>) -> bool {
        page_ids
            .iter()
            .all(|page_id| self.inner.used_page_ids.contains(page_id))
    }

    #[getter]
    fn generations(&self) -> HashMap<usize, u64> {
        self.inner.generations.clone()
    }

    #[pyo3(signature = (rows, length, prefix_target, limit))]
    fn stage_append(
        &self,
        rows: Vec<(usize, Option<usize>)>,
        length: usize,
        prefix_target: usize,
        limit: Option<usize>,
    ) -> PyResult<(Self, Vec<(usize, u64)>)> {
        let mut staged = self.clone();
        staged.inner.max_pages = limit;
        let leases = staged
            .inner
            .stage_append(&rows, length, prefix_target)
            .map_err(|e| OutOfPagesError::new_err(e.message))?;
        Ok((staged, leases))
    }

    fn allocate_page(&mut self) -> PyResult<(usize, u64)> {
        self.inner
            .allocate_page()
            .map_err(|e| OutOfPagesError::new_err(e.message))
    }

    fn drop_lease(&mut self, page_id: usize, generation: u64) -> bool {
        self.inner.drop_lease(page_id, generation)
    }

    fn pin_in_flight(&mut self, pages: Vec<usize>) {
        self.inner.pin_in_flight(&pages);
    }

    fn unpin_in_flight(&mut self, pages: Vec<usize>) -> Vec<usize> {
        self.inner.unpin_in_flight(&pages)
    }

    fn set_prefix_readers(&mut self, page_id: usize, readers: usize) {
        self.inner.set_prefix_readers(page_id, readers);
    }

    fn clear_prefix_page(&mut self, page_id: usize) {
        self.inner.clear_prefix_page(page_id);
    }

    fn plan_capacity(
        &self,
        required_pages: usize,
        prefix_target: usize,
        has_explicit_budget: bool,
    ) -> PyResult<usize> {
        self.inner
            .plan_capacity(required_pages, prefix_target, has_explicit_budget)
            .map_err(|e| OutOfPagesError::new_err(e.message))
    }

    fn page_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.inner.page_stats();
        let d = PyDict::new(py);
        d.set_item("total_pages", st.total_pages)?;
        d.set_item("active_pages", st.active_pages)?;
        d.set_item("pending_pages", st.pending_pages)?;
        d.set_item("cached_pages", st.cached_pages)?;
        d.set_item("free_pages", st.free_pages)?;
        d.set_item("in_flight_refs", st.in_flight_refs)?;
        Ok(d)
    }
}

#[pyclass(name = "PrefixTrie")]
pub struct PyPrefixTrie {
    inner: PrefixTrie,
}

#[pymethods]
impl PyPrefixTrie {
    #[new]
    fn new(page_size: usize, max_pages: usize) -> PyResult<Self> {
        let inner = PrefixTrie::new(page_size, max_pages).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    // Online operations keep the index and physical allocator in sync under
    // the coordinator lock, without copying in-flight maps across the FFI.
    fn attach_pages(
        &mut self,
        allocator: &mut PyPageAllocator,
        tokens: Vec<u32>,
    ) -> Vec<(u64, usize)> {
        let hits = self.inner.attach(&tokens);
        for &(node, page) in &hits {
            allocator
                .inner
                .set_prefix_readers(page, self.inner.readers(node).unwrap());
        }
        hits
    }

    fn release_reader(&mut self, allocator: &mut PyPageAllocator, node: u64) {
        if let Some((page, readers)) = self.inner.unpin(node) {
            allocator.inner.set_prefix_readers(page, readers);
        }
    }

    #[pyo3(signature = (allocator, parent, tokens, page, generation))]
    fn publish_page(
        &mut self,
        allocator: &mut PyPageAllocator,
        parent: Option<u64>,
        tokens: Vec<u32>,
        page: usize,
        generation: u64,
    ) -> Option<u64> {
        let pool = &mut allocator.inner;
        if !pool.used_page_ids.contains(&page)
            || pool.generations.get(&page) != Some(&generation)
            || pool.pending_drops.contains(&page)
            || pool.prefix_readers.contains_key(&page)
        {
            return None;
        }
        let (node, victims) =
            self.inner
                .publish_block(parent, tokens, page, generation, &pool.in_flight_refs);
        for (id, gen) in victims {
            pool.drop_lease(id, gen);
        }
        if node.is_some() {
            pool.set_prefix_readers(page, 1);
        }
        node
    }

    fn evict_page(&mut self, allocator: &mut PyPageAllocator) -> bool {
        let pool = &mut allocator.inner;
        if let Some((id, generation)) = self.inner.evict_one(&pool.in_flight_refs) {
            return pool.drop_lease(id, generation);
        }
        false
    }

    fn attach(&mut self, tokens: Vec<u32>) -> Vec<(u64, usize)> {
        self.inner.attach(&tokens)
    }

    fn unpin(&mut self, node_id: u64) -> Option<(usize, usize)> {
        self.inner.unpin(node_id)
    }

    #[pyo3(signature = (parent, tokens, page_id, generation, in_flight=None))]
    fn publish_block(
        &mut self,
        parent: Option<u64>,
        tokens: Vec<u32>,
        page_id: usize,
        generation: u64,
        in_flight: Option<HashMap<usize, usize>>,
    ) -> (Option<u64>, Vec<(usize, u64)>) {
        let refs = in_flight.unwrap_or_default();
        self.inner
            .publish_block(parent, tokens, page_id, generation, &refs)
    }

    #[pyo3(signature = (in_flight=None))]
    fn evict_one(&mut self, in_flight: Option<HashMap<usize, usize>>) -> Option<(usize, u64)> {
        let refs = in_flight.unwrap_or_default();
        self.inner.evict_one(&refs)
    }

    #[pyo3(signature = (in_flight=None))]
    fn clear(&mut self, in_flight: Option<HashMap<usize, usize>>) -> Vec<(usize, u64)> {
        let refs = in_flight.unwrap_or_default();
        self.inner.clear(&refs)
    }
}

#[pymodule]
pub fn kestrel_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OutOfPagesError", m.py().get_type::<OutOfPagesError>())?;
    m.add_class::<PyPageAllocator>()?;
    m.add_class::<PyPrefixTrie>()?;
    m.add_class::<crate::python_scheduler::PyScheduler>()?;
    Ok(())
}
