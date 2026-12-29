//! Exact token-block prefix tree with leaf-only LRU eviction and in-flight guard.

use std::collections::{HashMap, VecDeque};

/// Metadata for one indexed full prompt page in [`PrefixTrie`].
#[derive(Debug, Clone)]
pub struct PrefixNode {
    pub id: u64,
    pub parent: Option<u64>,
    pub tokens: Vec<u32>,
    pub page_id: usize,
    pub generation: u64,
    pub readers: usize,
    pub children: usize,
}

/// Indexes committed full prompt pages by `(parent_node_id, exact_tokens)` and
/// maintains a leaf-only LRU queue for eviction.
#[derive(Debug)]
pub struct PrefixTrie {
    pub page_size: usize,
    pub max_pages: usize,
    next_id: u64,
    nodes: HashMap<u64, PrefixNode>,
    index: HashMap<(Option<u64>, Vec<u32>), u64>,
    /// Ordered LRU queue of idle leaf node IDs (oldest at front).
    idle_lru: VecDeque<u64>,
}

impl PrefixTrie {
    pub fn new(page_size: usize, max_pages: usize) -> Result<Self, String> {
        if page_size == 0 || max_pages == 0 {
            return Err("page_size and max_pages must be positive".into());
        }
        Ok(Self {
            page_size,
            max_pages,
            next_id: 1,
            nodes: HashMap::new(),
            index: HashMap::new(),
            idle_lru: VecDeque::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the current pin count for allocator accounting after a lookup.
    pub fn readers(&self, node_id: u64) -> Option<usize> {
        self.nodes.get(&node_id).map(|node| node.readers)
    }

    /// Pin the longest cached prefix, leaving at least one token for fresh logits.
    /// Returns `(node_id, page_id)` pairs for every matched full page.
    pub fn attach(&mut self, tokens: &[u32]) -> Vec<(u64, usize)> {
        if tokens.len() <= self.page_size {
            return Vec::new();
        }
        let max_full = (tokens.len() - 1) / self.page_size;
        let mut matched = Vec::with_capacity(max_full);
        let mut parent: Option<u64> = None;

        for block_idx in 0..max_full {
            let start = block_idx * self.page_size;
            let block = tokens[start..start + self.page_size].to_vec();
            let Some(&node_id) = self.index.get(&(parent, block)) else {
                break;
            };
            self.remove_from_lru(node_id);
            let node = self.nodes.get_mut(&node_id).unwrap();
            node.readers += 1;
            matched.push((node_id, node.page_id));
            parent = Some(node_id);
        }
        matched
    }

    /// Release one request reader pin on `node_id`; offers idle leaves to LRU.
    pub fn unpin(&mut self, node_id: u64) -> Option<(usize, usize)> {
        let (page_id, readers, children) = {
            let node = self.nodes.get_mut(&node_id)?;
            node.readers = node.readers.saturating_sub(1);
            (node.page_id, node.readers, node.children)
        };
        if readers == 0 && children == 0 {
            self.push_lru(node_id);
        }
        Some((page_id, readers))
    }

    /// Insert one committed full prompt page under `parent`, evicting an idle leaf
    /// if the index is already at `max_pages`. Returns `(Some(node_id), evicted)`
    /// or `(None, [])` if the block already exists or capacity cannot be freed.
    pub fn publish_block(
        &mut self,
        parent: Option<u64>,
        tokens: Vec<u32>,
        page_id: usize,
        generation: u64,
        in_flight_refs: &HashMap<usize, usize>,
    ) -> (Option<u64>, Vec<(usize, u64)>) {
        if tokens.len() != self.page_size {
            return (None, Vec::new());
        }
        if let Some(pid) = parent {
            if !self.nodes.contains_key(&pid) {
                return (None, Vec::new());
            }
        }
        let key = (parent, tokens.clone());
        if self.index.contains_key(&key) {
            return (None, Vec::new());
        }

        let mut evicted = Vec::new();
        if self.nodes.len() >= self.max_pages {
            match self.evict_one_excluding(in_flight_refs, parent) {
                Some(pair) => evicted.push(pair),
                None => return (None, evicted),
            }
        }

        let id = self.next_id;
        self.next_id += 1;
        if let Some(pid) = parent {
            self.remove_from_lru(pid);
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children += 1;
            }
        }
        let node = PrefixNode {
            id,
            parent,
            tokens,
            page_id,
            generation,
            readers: 1, // Publisher holds an active reader pin until request release.
            children: 0,
        };
        self.nodes.insert(id, node);
        self.index.insert(key, id);
        (Some(id), evicted)
    }

    /// Evict the oldest idle leaf whose physical page has zero GPU in-flight refs.
    pub fn evict_one(&mut self, in_flight_refs: &HashMap<usize, usize>) -> Option<(usize, u64)> {
        self.evict_one_excluding(in_flight_refs, None)
    }

    fn evict_one_excluding(
        &mut self,
        in_flight_refs: &HashMap<usize, usize>,
        exclude_node: Option<u64>,
    ) -> Option<(usize, u64)> {
        let pos = self.idle_lru.iter().position(|&node_id| {
            if Some(node_id) == exclude_node {
                return false;
            }
            self.nodes
                .get(&node_id)
                .map(|n| in_flight_refs.get(&n.page_id).copied().unwrap_or(0) == 0)
                .unwrap_or(false)
        })?;
        let node_id = self.idle_lru.remove(pos)?;
        let node = self.nodes.remove(&node_id)?;
        self.index.remove(&(node.parent, node.tokens));
        if let Some(pid) = node.parent {
            if let Some(pnode) = self.nodes.get_mut(&pid) {
                pnode.children = pnode.children.saturating_sub(1);
                if pnode.readers == 0 && pnode.children == 0 {
                    self.push_lru(pid);
                }
            }
        }
        Some((node.page_id, node.generation))
    }

    /// Evict all idle non-in-flight pages in leaf-to-root order.
    pub fn clear(&mut self, in_flight_refs: &HashMap<usize, usize>) -> Vec<(usize, u64)> {
        let mut evicted = Vec::new();
        while let Some(pair) = self.evict_one(in_flight_refs) {
            evicted.push(pair);
        }
        evicted
    }

    fn remove_from_lru(&mut self, node_id: u64) {
        if let Some(pos) = self.idle_lru.iter().position(|&id| id == node_id) {
            self.idle_lru.remove(pos);
        }
    }

    fn push_lru(&mut self, node_id: u64) {
        self.remove_from_lru(node_id);
        self.idle_lru.push_back(node_id);
    }
}
