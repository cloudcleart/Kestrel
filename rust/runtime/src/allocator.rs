//! Physical KV page allocator with generation-checked leases and deferred GPU reclamation.

use std::collections::{BTreeSet, HashMap, HashSet};

/// Error returned when a layer's physical page budget is exhausted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutOfPages {
    pub message: String,
}

impl std::fmt::Display for OutOfPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for OutOfPages {}

/// Logical page accounting matching `total = active + pending + cached + free`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PageStats {
    pub total_pages: usize,
    pub active_pages: usize,
    pub pending_pages: usize,
    pub cached_pages: usize,
    pub free_pages: usize,
    pub in_flight_refs: usize,
}

/// Manages physical page IDs, lease generations, GPU in-flight pins, and capacity growth.
#[derive(Debug, Clone)]
pub struct PageAllocator {
    pub page_size: usize,
    pub max_pages: Option<usize>,
    pub capacity: usize,
    pub free_page_ids: Vec<usize>,
    pub used_page_ids: BTreeSet<usize>,
    pub num_allocated_pages: usize,
    pub reused_page_allocations: usize,
    pub generations: HashMap<usize, u64>,
    pub in_flight_refs: HashMap<usize, usize>,
    pub pending_drops: HashSet<usize>,
    /// Tracks prefix-cached physical pages and their current live reader count.
    pub prefix_readers: HashMap<usize, usize>,
}

impl PageAllocator {
    pub fn new(page_size: usize, max_pages: Option<usize>) -> Result<Self, String> {
        if page_size == 0 {
            return Err("page_size must be positive".into());
        }
        if let Some(limit) = max_pages {
            if limit == 0 {
                return Err("max_pages must be positive".into());
            }
        }
        Ok(Self {
            page_size,
            max_pages,
            capacity: 0,
            free_page_ids: Vec::new(),
            used_page_ids: BTreeSet::new(),
            num_allocated_pages: 0,
            reused_page_allocations: 0,
            generations: HashMap::new(),
            in_flight_refs: HashMap::new(),
            pending_drops: HashSet::new(),
            prefix_readers: HashMap::new(),
        })
    }

    /// Allocate one physical page ID and increment its lease generation.
    pub fn allocate_page(&mut self) -> Result<(usize, u64), OutOfPages> {
        let page_id = if let Some(reused) = self.free_page_ids.pop() {
            self.reused_page_allocations += 1;
            reused
        } else {
            if let Some(limit) = self.max_pages {
                if self.num_allocated_pages >= limit {
                    return Err(OutOfPages {
                        message: format!("KV pool is full ({limit} pages)"),
                    });
                }
            }
            let id = self.num_allocated_pages;
            self.num_allocated_pages += 1;
            id
        };
        self.used_page_ids.insert(page_id);
        let gen = self.generations.get(&page_id).copied().unwrap_or(0) + 1;
        self.generations.insert(page_id, gen);
        Ok((page_id, gen))
    }

    /// Drop a generation-checked lease; defers physical return while GPU work is in flight.
    pub fn drop_lease(&mut self, page_id: usize, generation: u64) -> bool {
        if self.generations.get(&page_id).copied() != Some(generation) {
            return false;
        }
        if !self.used_page_ids.contains(&page_id) {
            return false;
        }
        self.prefix_readers.remove(&page_id);
        if self.in_flight_refs.get(&page_id).copied().unwrap_or(0) > 0 {
            self.pending_drops.insert(page_id);
            return false;
        }
        self.free_page_now(page_id);
        true
    }

    fn free_page_now(&mut self, page_id: usize) {
        if self.used_page_ids.remove(&page_id) {
            self.pending_drops.remove(&page_id);
            self.free_page_ids.push(page_id);
        }
    }

    /// Increment GPU in-flight reference counts for each page touched by a step.
    pub fn pin_in_flight(&mut self, pages: &[usize]) {
        for &p in pages {
            *self.in_flight_refs.entry(p).or_insert(0) += 1;
        }
    }

    /// Decrement GPU in-flight reference counts and reclaim any pending drops at zero.
    pub fn unpin_in_flight(&mut self, pages: &[usize]) -> Vec<usize> {
        let mut reclaimed = Vec::new();
        for &p in pages {
            let remaining = self.in_flight_refs.get(&p).copied().unwrap_or(0);
            if remaining > 1 {
                self.in_flight_refs.insert(p, remaining - 1);
            } else {
                self.in_flight_refs.remove(&p);
                if self.pending_drops.remove(&p) {
                    self.free_page_now(p);
                    reclaimed.push(p);
                }
            }
        }
        reclaimed
    }

    /// Record or update a prefix-cached page's live reader count.
    pub fn set_prefix_readers(&mut self, page_id: usize, readers: usize) {
        self.prefix_readers.insert(page_id, readers);
    }

    /// Remove prefix tracking for a page (e.g. upon eviction).
    pub fn clear_prefix_page(&mut self, page_id: usize) {
        self.prefix_readers.remove(&page_id);
    }

    /// Compute the target physical storage capacity using geometric growth with
    /// optional on-demand prefix-budget clamping (matching Items 06 & 07).
    pub fn plan_capacity(
        &self,
        required_pages: usize,
        prefix_target: usize,
        has_explicit_budget: bool,
    ) -> Result<usize, OutOfPages> {
        self.plan_growth(
            required_pages,
            prefix_target,
            has_explicit_budget,
            self.capacity,
        )
    }

    fn plan_growth(
        &self,
        required_pages: usize,
        prefix_target: usize,
        has_explicit_budget: bool,
        mut cap: usize,
    ) -> Result<usize, OutOfPages> {
        if let Some(limit) = self.max_pages {
            if required_pages > limit {
                return Err(OutOfPages {
                    message: format!("Need {required_pages} pages, pool limit is {limit}"),
                });
            }
        }
        if required_pages > cap {
            cap = geometric_capacity(required_pages)?;
        }
        let effective_target = match self.max_pages {
            Some(limit) => prefix_target.min(limit),
            None => prefix_target,
        };
        if effective_target > self.capacity
            && required_pages <= effective_target
            && !has_explicit_budget
        {
            cap = cap.min(effective_target);
        }
        if let Some(limit) = self.max_pages {
            cap = cap.min(limit);
        }
        Ok(cap)
    }

    /// Plan a full batch on a private copy. The caller publishes it only
    /// after all layers succeed, so failed steps never consume generations.
    /// Each row supplies its committed offset and optional prefill budget.
    pub fn stage_append(
        &mut self,
        rows: &[(usize, Option<usize>)],
        length: usize,
        prefix_target: usize,
    ) -> Result<Vec<(usize, u64)>, OutOfPages> {
        let mut leases = Vec::new();
        let mut capacity = self.capacity;
        let mut explicit = false;
        for &(offset, budget) in rows {
            if offset == 0 {
                explicit |= budget.is_some();
                let pages = length.max(budget.unwrap_or(0)).div_ceil(self.page_size);
                let used = self.used_page_ids.len();
                let mut required = used.checked_add(pages).ok_or_else(overflow)?;
                if let Some(limit) = self.max_pages {
                    if required > limit {
                        return Err(OutOfPages {
                            message: format!("Need {required} pages, pool limit is {limit}"),
                        });
                    }
                }
                if budget.is_none() {
                    // Leave room for the first decode on a full, cold prompt.
                    let spare = usize::from(used == 0 && length.is_multiple_of(self.page_size));
                    let rounded = if required > self.capacity {
                        geometric_capacity(required)?
                    } else {
                        required
                    };
                    required = rounded.max(required.checked_add(spare).ok_or_else(overflow)?);
                }
                capacity = capacity.max(required);
            }
            let end = offset.checked_add(length).ok_or_else(overflow)?;
            for _ in offset.div_ceil(self.page_size)..end.div_ceil(self.page_size) {
                leases.push(self.allocate_page()?);
            }
        }
        self.capacity =
            self.plan_growth(self.num_allocated_pages, prefix_target, explicit, capacity)?;
        Ok(leases)
    }

    /// Return partitioned page counts satisfying `total = active + pending + cached + free`.
    pub fn page_stats(&self) -> PageStats {
        let total_pages = self.capacity.max(self.num_allocated_pages);
        let mut active_pages = 0;
        let mut pending_pages = 0;
        let mut cached_pages = 0;
        for &page in &self.used_page_ids {
            if self.pending_drops.contains(&page) {
                pending_pages += 1;
            } else if self.prefix_readers.get(&page).copied() == Some(0) {
                if self.in_flight_refs.get(&page).copied().unwrap_or(0) > 0 {
                    pending_pages += 1;
                } else {
                    cached_pages += 1;
                }
            } else {
                active_pages += 1;
            }
        }
        let free_pages = total_pages.saturating_sub(self.used_page_ids.len());
        let in_flight_refs = self.in_flight_refs.values().sum();
        PageStats {
            total_pages,
            active_pages,
            pending_pages,
            cached_pages,
            free_pages,
            in_flight_refs,
        }
    }
}

fn overflow() -> OutOfPages {
    OutOfPages {
        message: "KV page capacity overflow".into(),
    }
}

fn geometric_capacity(required: usize) -> Result<usize, OutOfPages> {
    required
        .checked_next_power_of_two()
        .map(|n| n.max(4))
        .ok_or_else(overflow)
}
