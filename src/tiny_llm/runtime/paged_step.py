"""One serialized KV append transaction across all paged transformer layers."""

from copy import copy
from itertools import count
from threading import RLock

import mlx.core as mx

from ..kernels.attention import StepPageTable
from ..kernels.paged_cache import paged_cache_update
from .native import load_core
from .paged_kv_cache import OutOfPages, PagedKvMetadata, TinyKvPagedCache


def uses_unified_pages(model):
    """Return whether the model evaluates outputs before publishing KV updates."""
    return isinstance(getattr(model, "page_coordinator", None), PageCoordinator)


class PageCoordinator:
    """Serialize model writes and page returns until device completion."""

    def __init__(self, pools, *, backend="python"):
        """Bind one allocator to a set of distinct layer tensors.

        Args:
            pools: One physical pool per transformer layer.
            backend: Page manager implementation, either "python" or "rust".

        Raises:
            ValueError: If pools are incompatible or the backend is unknown.
            ImportError: If the requested Rust extension is unavailable.
        """
        if backend not in ("python", "rust"):
            raise ValueError("Page backend must be 'python' or 'rust'")
        if not pools or len(set(pools)) != len(pools):
            raise ValueError("Expected distinct physical storage for each layer")
        if any(pool.used_page_ids for pool in pools):
            raise ValueError("Cannot attach a coordinator to live pages")
        self.backend = backend
        self.core = load_core() if backend == "rust" else None
        self.tries = []
        if self.core is not None:
            if not hasattr(getattr(self.core, "PageAllocator", None), "stage_append"):
                raise ImportError(
                    "Rebuild the kestrel_core extension for online page management"
                )
            if any(pool.num_pages or pool.capacity for pool in pools):
                raise ValueError("Rust page management requires fresh pools")
            allocator = self.core.PageAllocator(pools[0].page_size)
            for pool in pools:
                pool._allocator = allocator
        self.pools = pools
        self.lock = RLock()
        self.steps = count(1)
        self._generations = {}
        self.active = None
        self.failed = False
        self.idle_prefixes = {}
        self.prefix_pages = set()
        self.in_flight_refs = {}
        self.pending_drops = {}
        self.batch_key = None
        self.batch_table = None

    @property
    def allocator(self):
        """Return the current allocator, including any newly published batch."""
        return self.pools[0]._allocator

    @property
    def generations(self):
        """Return the most recent generation for each physical page."""
        return (
            self.allocator.generations if self.core is not None else self._generations
        )

    def _pin_pages(self, pages):
        """Increment GPU in-flight references for each physical page."""
        if self.core is not None:
            self.allocator.pin_in_flight(pages)
            return
        for page in pages:
            self.in_flight_refs[page] = self.in_flight_refs.get(page, 0) + 1

    def _unpin_pages(self, pages):
        """Decrement GPU in-flight references and reclaim pending drops at zero."""
        if self.core is not None:
            self.allocator.unpin_in_flight(pages)
            return
        for page in pages:
            remaining = self.in_flight_refs.get(page, 0) - 1
            if remaining > 0:
                self.in_flight_refs[page] = remaining
            else:
                self.in_flight_refs.pop(page, None)
                pending = self.pending_drops.pop(page, None)
                if pending is not None:
                    _, pool = pending
                    pool.free_page(page)

    def page_stats(self) -> dict[str, int]:
        """Return logical page accounting across active, pending, cached, and free."""
        with self.lock:
            if self.core is not None:
                return self.allocator.page_stats()
            primary = self.pools[0]
            total_pages = max(primary.capacity, primary.num_pages)
            used = primary.used_page_ids
            prefix_by_page = {
                p.lease.page: p for p in self.prefix_pages if p.lease.page in used
            }
            active = pending = cached = 0
            for page in used:
                if page in self.pending_drops:
                    pending += 1
                elif page in prefix_by_page and prefix_by_page[page].readers == 0:
                    if self.in_flight_refs.get(page, 0) > 0:
                        pending += 1
                    else:
                        cached += 1
                else:
                    active += 1
            free_pages = total_pages - len(used)
            return {
                "total_pages": total_pages,
                "active_pages": active,
                "pending_pages": pending,
                "cached_pages": cached,
                "free_pages": free_pages,
                "in_flight_refs": sum(self.in_flight_refs.values()),
            }

    def create_cache(self):
        """Return layer views of a single logical request."""
        request = _Request(self)
        return [_View(request, pool) for pool in self.pools]

    def run(
        self, forward, inputs, offset, caches, logits_to_keep, output_transform=None
    ):
        """Evaluate the requested result and KV writes together before publication."""
        with self.lock:
            if self.failed:
                raise RuntimeError("KV device failure: rebuild the model's page pools")
            if self.active is not None:
                raise RuntimeError("Nested KV transaction")
            self.active = next(self.steps)
            step = None
            try:
                step = _Step(self, caches, inputs.shape, offset)
                logits = forward(inputs, offset, step.layers, logits_to_keep)
                if not all(layer.written for layer in step.layers):
                    raise RuntimeError("Missing KV layer update")
                # Keep sampling lazy until the same barrier that protects KV writes.
                result = (
                    logits if output_transform is None else output_transform(logits)
                )
                try:
                    # A host completion barrier protects aliased tail writes and
                    # both versions of growing buffers, even across streams.
                    mx.eval(
                        result,
                        *[x for layer in step.layers for x in layer.buffers()],
                    )
                except BaseException:
                    self.failed = True
                    raise
                step.commit()
            except BaseException:
                if step is not None:
                    try:
                        mx.synchronize()
                    except BaseException:
                        self.failed = True
                        raise
                raise
            else:
                return result
            finally:
                if step is not None:
                    step.layers.clear()
                self.active = None

    def submit_async(
        self, forward, inputs, offset, caches, logits_to_keep, output_transform=None
    ):
        """Build and asynchronously schedule one KV step, deferring commit."""
        with self.lock:
            if self.failed:
                raise RuntimeError("KV device failure: rebuild the model's page pools")
            if self.active is not None:
                raise RuntimeError("Nested KV transaction")
            self.active = next(self.steps)
            step = None
            pinned = []
            reserved = False
            try:
                step = _Step(self, caches, inputs.shape, offset)
                logits = forward(inputs, offset, step.layers, logits_to_keep)
                if not all(layer.written for layer in step.layers):
                    raise RuntimeError("Missing KV layer update")
                result = (
                    logits if output_transform is None else output_transform(logits)
                )
                buffers = [x for layer in step.layers for x in layer.buffers()]
                pinned_set = set()
                for _, request in step.active:
                    pinned_set.update(request.page_ids)
                if not step.tail:
                    pinned_set.update(step.leases.keys())
                pinned = list(pinned_set)
                step.publish_storage()
                reserved = True
                self._pin_pages(pinned)
                mx.async_eval(result, *buffers)
            except BaseException:
                if step is not None:
                    try:
                        mx.synchronize()
                    except BaseException:
                        self.failed = True
                        raise
                    if reserved and not step.tail:
                        for lease in step.leases.values():
                            lease.drop(self, self.pools[0])
                    if pinned:
                        self._unpin_pages(pinned)
                raise
            finally:
                if step is not None:
                    step.layers.clear()
                self.active = None
            return AsyncStepHandle(self, step, result, buffers, pinned)


class _Request(TinyKvPagedCache):
    """Canonical logical metadata. Only the views expose layer-specific K/V."""

    def __init__(self, owner):
        super().__init__(owner.pools[0])
        self._owner = owner
        self.shared_len = 0
        self.prefix_pool_target = 0
        self.pending = set()
        self.operation = None

    def retire(self, pool, count):
        """Coalesce the existing per-layer release/rewind loop into one edit."""
        with self._owner.lock:
            if self._owner.active is not None:
                raise RuntimeError("Cannot release or rewind an in-flight KV request")
            if count is not None and not 0 <= count <= self.offset:
                raise ValueError("Invalid KV rewind")
            if count is not None and self.offset - count < self.shared_len:
                raise ValueError("Cannot rewind a shared prefix; start a fresh request")
            if count == 0:
                return
            if not self.offset:
                self.prefill_token_budget = None
                self.prefix_pool_target = 0
                return
            if self.pending and self.operation != count:
                if count is not None:
                    raise ValueError("Inconsistent layer rewind")
                self.pending.clear()
            self.operation = count
            self.pending.add(pool)
            if len(self.pending) == len(self._owner.pools):
                self.pending.clear()
                if count is None:
                    self._release()
                    self.shared_len = 0
                    self.prefix_pool_target = 0
                else:
                    self._rewind(count)


class _View(TinyKvPagedCache):
    """A physical layer with read-through access to request metadata."""

    def __init__(self, request, pool):
        self.pool = pool
        self.page_size = pool.page_size
        self._request = request
        self._owner = request._owner

    @property
    def page_ids(self):
        return self._request.page_ids

    @property
    def page_lens(self):
        return self._request.page_lens

    @property
    def offset(self):
        return self._request.offset

    @property
    def shared_len(self):
        return self._request.shared_len

    @property
    def _leases(self):
        return self._request._leases

    @property
    def prefill_token_budget(self):
        return self._request.prefill_token_budget

    @prefill_token_budget.setter
    def prefill_token_budget(self, value):
        self._request.prefill_token_budget = value

    def block_table(self, max_pages=None):
        return self._request.block_table(max_pages)

    def rewind(self, n):
        self._request.retire(self.pool, n)

    def release(self):
        self._request.retire(self.pool, None)


class _Lease:
    """One generation-checked lease per logical page."""

    def __init__(self, owner, page, generation):
        """Record the generation issued by the selected allocator."""
        self.page = page
        self.generation = generation
        self.lease_id = (owner.active, page)
        self.live = True

    def drop(self, owner, pool):
        """Return the lease once, deferring reuse until GPU completion."""
        if self.live and owner.core is not None:
            self.live = False
            owner.allocator.drop_lease(self.page, self.generation)
        elif self.live and owner.generations.get(self.page) == self.generation:
            self.live = False
            if owner.in_flight_refs.get(self.page, 0) > 0:
                owner.pending_drops[self.page] = (self, pool)
            else:
                pool.free_page(self.page)


class AsyncStepHandle:
    """Handle for one asynchronously submitted paged KV step."""

    def __init__(self, owner, step, result, buffers, pinned_pages):
        self.owner = owner
        self.step = step
        self.result = result
        self.buffers = buffers
        self.pinned_pages = pinned_pages
        self.invalidated = set()
        self.completed = False

    def mark_invalid(self, request) -> None:
        """Invalidate one row while GPU work is still in flight."""
        with self.owner.lock:
            if self.completed:
                return
            self.invalidated.add(request)
            if not self.step.tail:
                for row_req, ids, _, _ in self.step.rows:
                    if row_req is request:
                        for page in ids[len(row_req.page_ids) :]:
                            lease = self.step.leases.get(page)
                            if lease is not None:
                                lease.drop(self.owner, self.owner.pools[0])

    def complete(self, valid_requests=None):
        """Wait for GPU completion, commit valid rows, and reclaim pending pages."""
        with self.owner.lock:
            if self.completed:
                return self.result
        try:
            mx.eval(self.result, *self.buffers)
        except BaseException:
            with self.owner.lock:
                self.owner.failed = True
                if not self.step.tail:
                    for lease in self.step.leases.values():
                        lease.drop(self.owner, self.owner.pools[0])
                self.owner._unpin_pages(self.pinned_pages)
                self.buffers = []
                self.completed = True
            raise
        with self.owner.lock:
            if not self.completed:
                self.step.commit_selected(self.invalidated, valid_requests)
                self.owner._unpin_pages(self.pinned_pages)
                self.buffers = []
                self.completed = True
            return self.result


class _Step:
    """Private allocator, table and per-layer storage until atomic publication."""

    def __init__(self, owner, caches, shape, offset):
        self.owner = owner
        self.caches = caches
        batch, length = shape
        if not caches or not length:
            raise ValueError("Expected non-empty cache and input")
        if isinstance(offset, mx.array):
            offset = offset.reshape(-1).tolist()
        offsets = [offset] * batch if isinstance(offset, int) else offset
        if len(offsets) != batch:
            raise ValueError("Expected one KV offset per slot")
        self.length = length
        self.batched = hasattr(caches[0], "kv_caches")
        if any(hasattr(c, "kv_caches") != self.batched for c in caches):
            raise ValueError("Mixed single and batched KV handles")
        slots = [c.kv_caches if self.batched else [c] for c in caches]
        pools = owner.pools
        if len(slots) != len(pools) or any(len(row) != batch for row in slots):
            raise ValueError("Inconsistent KV batch dimensions")
        self.active = self._active_requests(slots, offsets)
        self.tail = length == 1 and all(
            request.offset % request.page_size for _, request in self.active
        )
        self.writes = []
        lengths = [0] * batch
        for slot, request in self.active:
            lengths[slot] = request.offset + length
        self.lengths = mx.array(lengths, dtype=mx.int32)
        if self.tail:
            self._plan_tail(batch)
        else:
            self._plan_append(batch)
        self.validation = StepPageTable(
            self.table, self.lengths, pools[0].page_size, length
        )

    def _active_requests(self, slots, offsets):
        """Check layer bindings once even for a batch containing empty slots."""
        owner, caches, length = self.owner, self.caches, self.length
        pools = owner.pools
        active = []
        seen = set()
        for slot, views in enumerate(zip(*slots, strict=True)):
            if all(c is None for c in views):
                continue
            request = getattr(views[0], "_request", None)
            if (
                not isinstance(request, _Request)
                or request._owner is not owner
                or request.pending
            ):
                raise ValueError("Mismatched request or incomplete layer operation")
            if request in seen:
                raise ValueError("Duplicate request in KV batch")
            seen.add(request)
            for i, c in enumerate(views):
                if (
                    not isinstance(c, _View)
                    or c.pool is not pools[i]
                    or c._request is not request
                ):
                    raise ValueError("Mismatched request or layer in KV step")
                if self.batched:
                    limit = caches[i].max_seq_len
                    if limit is not None and request.offset + length > limit:
                        raise ValueError("Paged batch append exceeds max_seq_len")
            if request.offset != offsets[slot]:
                raise ValueError("KV offset does not match committed length")
            active.append((slot, request))
        if not active:
            raise ValueError("No active KV requests")
        return active

    def _plan_tail(self, batch):
        """Reuse the existing page IDs and only stage the next positions."""
        pools = self.owner.pools
        primary = pools[0]
        tail_pages = []
        for slot, request in self.active:
            page = request.page_ids[-1]
            tail_pages.append(page)
            self.writes.append((slot, page, request.offset % request.page_size))
        self.shared_allocator = all(
            pool._allocator is primary._allocator for pool in pools
        )
        if self.shared_allocator:
            if not primary._allocator.all_used(tail_pages):
                raise ValueError("Invalid tail page")
            self.num_pages = primary.num_pages
        if self.batched:
            self.table = self._batch_table(
                batch, [(slot, r.page_ids) for slot, r in self.active]
            )
        else:
            self.table = self.active[0][1].block_table()
        self.layers = [_TailLayer(pool, self) for pool in pools]

    def _plan_append(self, batch):
        """Stage allocations and storage growth independently of live pools."""
        owner, active, length = self.owner, self.active, self.length
        pools = owner.pools
        primary = pools[0]
        limits = [pool.max_pages for pool in pools if pool.max_pages is not None]
        limit = min(limits, default=None)
        target = max(request.prefix_pool_target for _, request in active)
        if limit is not None:
            target = min(target, limit)
        # Keep idle history while growth fits the request's pool budget. Once
        # exhausted, reclaim leaves before extending storage for active work.
        threshold = max(primary.capacity, target)
        if owner.idle_prefixes or owner.tries:
            size = primary.page_size
            needed = 0
            for _, request in active:
                end = request.offset + length
                if not request.offset and request.prefill_token_budget:
                    end = max(end, request.prefill_token_budget)
                needed += (end + size - 1) // size - len(request.page_ids)
            excess = owner.allocator.used_count + needed - threshold
            for _ in range(excess):
                if owner.core is not None:
                    if not any(
                        trie.evict_page(owner.allocator) for trie in owner.tries
                    ):
                        break
                    continue
                victim = next(
                    (
                        p
                        for p in owner.idle_prefixes
                        if not owner.in_flight_refs.get(p.lease.page, 0)
                    ),
                    None,
                )
                if victim is None:
                    break
                victim.evict()
        for pool in pools:
            if pool.page_size != primary.page_size or (
                pool._allocator is not primary._allocator
                and pool._allocator != primary._allocator
            ):
                raise ValueError("Inconsistent layer page pools")
        if owner.core is None:
            staged_ids, self.capacity, leases = self._plan_python(limit, target)
        else:
            try:
                staged_ids, leases = owner.allocator.stage_append(
                    [(r.offset, r.prefill_token_budget) for _, r in active],
                    length,
                    target,
                    limit,
                )
            except owner.core.OutOfPagesError as exc:
                raise OutOfPages(str(exc)) from exc
            self.capacity = staged_ids.capacity
        self.rows = []
        self.leases = {page: _Lease(owner, page, gen) for page, gen in leases}
        new_ids = iter(self.leases)
        for slot, first in active:
            ids = first.page_ids.copy()
            start = first.offset
            end = start + length
            while start < end:
                index, pos = divmod(start, primary.page_size)
                if index == len(ids):
                    ids.append(next(new_ids))
                take = min(end - start, primary.page_size - pos)
                self.writes.append((slot, ids[index], pos, start - first.offset, take))
                start += take
            lens = [primary.page_size] * (len(ids) - 1) + [
                (end - 1) % primary.page_size + 1
            ]
            self.rows.append((first, ids, lens, end))
        if self.batched:
            self.table = self._batch_table(
                batch,
                [
                    (slot, row[1])
                    for (slot, _), row in zip(active, self.rows, strict=True)
                ],
            )
        else:
            self.table = mx.array([self.rows[0][1]], dtype=mx.int32)
        self.previous_span = (
            owner.allocator.live_span if self.capacity > primary.capacity else None
        )
        self.layers = []
        for pool in pools:
            staged = copy(pool)
            staged._allocator = staged_ids
            self.layers.append(_Layer(staged, self))

    def _plan_python(self, limit, target):
        """Stage the baseline allocator with the same batch order as the writes."""
        primary = self.owner.pools[0]
        allocator = copy(primary)
        allocator.max_pages = limit
        allocator._allocator = primary._allocator.clone()
        capacity = primary.capacity
        leases = []
        active = self.active
        for _, request in active:
            if not request.page_ids:
                capacity = max(
                    capacity,
                    allocator.prefill_capacity(
                        self.length, request.prefill_token_budget
                    ),
                )
            end = request.offset + self.length
            count = (end + primary.page_size - 1) // primary.page_size
            for _ in range(len(request.page_ids), count):
                page = allocator.allocate_page()
                leases.append((page, self.owner.generations.get(page, 0) + 1))
        if allocator.num_pages > capacity:
            capacity = max(4, 1 << (allocator.num_pages - 1).bit_length())
        # Clamp geometric rounding (e.g. 9 -> 12 instead of 16) only when
        # all required storage fits. Longer active sequences may grow further.
        if (
            target > primary.capacity
            and allocator.num_pages <= target
            and all(r.offset or r.prefill_token_budget is None for _, r in active)
        ):
            capacity = min(capacity, target)
        if allocator.max_pages is not None:
            if allocator.num_pages > allocator.max_pages:
                raise OutOfPages("Layer capacity exhausted")
            capacity = min(capacity, allocator.max_pages)
        return allocator._allocator, capacity, leases

    def _batch_table(self, batch, rows):
        """Reuse a padded device table while slot order and page IDs match."""
        key = (batch, tuple((slot, tuple(ids)) for slot, ids in rows))
        self.batch_key = key
        if key != self.owner.batch_key:
            width = max(len(ids) for _, ids in rows)
            table = [[-1] * width for _ in range(batch)]
            for slot, ids in rows:
                table[slot][: len(ids)] = ids
            return mx.array(table, dtype=mx.int32)
        return self.owner.batch_table

    def publish_storage(self):
        """Publish the layer tensors and their shared allocation plan together."""
        if self.batched:
            self.owner.batch_key = self.batch_key
            self.owner.batch_table = self.table
            for cache, layer in zip(self.caches, self.layers, strict=True):
                cache.HD = layer.hd
                cache.last_batch_bytes = 0
        if self.tail:
            for layer in self.layers:
                layer.pool._key_pages, layer.pool._value_pages = layer.buffers()
            return
        if self.owner.core is None:
            for page, lease in self.leases.items():
                self.owner.generations[page] = lease.generation
        for i, layer in enumerate(self.layers):
            self.owner.pools[i]._restore_state(
                layer.pool._snapshot_state(share_allocator=True)
            )

    def commit_selected(self, invalidated, valid_requests=None):
        """Commit logical metadata only for valid rows; drop leases for invalid rows."""
        any_invalid = False
        if self.tail:
            for _, request in self.active:
                if request in invalidated or (
                    valid_requests is not None and request not in valid_requests
                ):
                    any_invalid = True
                    continue
                request.page_lens[-1] += 1
                request.offset += 1
            if any_invalid and self.batched:
                self.owner.batch_key = None
            return
        for request, ids, lens, end in self.rows:
            if request in invalidated or (
                valid_requests is not None and request not in valid_requests
            ):
                any_invalid = True
                for page in ids[len(request.page_ids) :]:
                    lease = self.leases.get(page)
                    if lease is not None:
                        lease.drop(self.owner, self.owner.pools[0])
                continue
            for page in ids[len(request.page_ids) :]:
                request._leases[page] = self.leases[page]
            request.page_ids = ids
            request.page_lens = lens
            request.offset = end
            if not self.batched:
                request._cached_block_table = self.table
                request._cached_block_table_key = (tuple(ids), len(ids))
        if any_invalid and self.batched:
            self.owner.batch_key = None

    def commit(self):
        """Publish staged writes and logical positions after device completion."""
        self.publish_storage()
        self.commit_selected(set())


class _TailLayer:
    """Stage one token per live row without cloning or editing the allocator."""

    def __init__(self, pool, step):
        self.pool = pool
        self.step = step
        self.written = False

    def buffers(self):
        return self.keys, self.values

    def update_and_fetch_paged(self, key, value, mask_length=None, mask=None):
        step = self.step
        if (
            self.written
            or key.shape != value.shape
            or key.shape[0] != step.lengths.size
            or key.shape[2] != 1
        ):
            raise ValueError("Unexpected tail write")
        pool = self.pool
        self.hd = key.shape[1], key.shape[3]
        keys, values = pool._key_pages, pool._value_pages
        check_each = not step.shared_allocator
        for slot, page, pos in step.writes:
            k, v = (
                (key[slot : slot + 1], value[slot : slot + 1])
                if step.batched
                else (key, value)
            )
            pool.validate_page_chunk(k, v)
            if check_each and not pool._allocator.is_used(page):
                raise ValueError("Invalid tail page")
            keys = paged_cache_update(keys, k, page, pos)
            values = paged_cache_update(values, v, page, pos)
        self.keys, self.values = keys, values
        self.written = True
        num_pages = step.num_pages if step.shared_allocator else pool.num_pages
        return PagedKvMetadata(
            keys[:num_pages],
            values[:num_pages],
            step.table,
            step.lengths,
            pool.page_size,
            mask,
            step.validation,
        )


class _Layer(TinyKvPagedCache):
    """Apply a planned suffix to one layer without allocating page IDs."""

    def __init__(self, pool, step):
        super().__init__(pool)
        self.step = step
        self.written = False
        if not step.batched:
            _, self.page_ids, self.page_lens, self.offset = step.rows[0]

    def buffers(self):
        return self.pool._key_pages, self.pool._value_pages

    def _append_chunk(self, key, value):
        step = self.step
        if (
            self.written
            or key.shape != value.shape
            or key.shape[0] != step.lengths.size
            or key.shape[2] != step.length
        ):
            raise ValueError("Unexpected KV write shape or duplicate layer")
        self.hd = key.shape[1], key.shape[3]
        self.pool.validate_page_chunk(key[:1], value[:1])
        if self.pool.capacity < step.capacity:
            self.pool._ensure_page_storage(
                key[:1],
                value[:1],
                minimum_pages=step.capacity,
                previous_span=step.previous_span,
            )
        for slot, page, pos, start, size in step.writes:
            src = (slice(slot, slot + 1), slice(None), slice(start, start + size))
            self.pool.write_page_slice(page, pos, key[src], value[src])
        self.written = True

    def paged_metadata(self, max_pages=None, mask=None):
        return PagedKvMetadata(
            self.pool.key_pages,
            self.pool.value_pages,
            self.step.table,
            self.step.lengths,
            self.page_size,
            mask,
            self.step.validation,
        )
