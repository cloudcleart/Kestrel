"""Read-only prompt pages scoped to one serving engine and its model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .paged_step import PageCoordinator, _Lease


@dataclass(eq=False)
class _Page:
    """An indexed page owns its original generation-checked allocation."""

    cache: PrefixCache
    parent: _Page | None
    tokens: tuple[int, ...]
    lease: _Lease
    readers: int = 0
    children: int = 0

    def pin(self):
        """Give a request its own reference without transferring ownership."""
        self.cache.owner.idle_prefixes.pop(self, None)
        self.readers += 1
        return _Pin(self)

    def offer(self):
        """Only idle leaves may be reclaimed, preserving every prefix chain."""
        if not self.readers and not self.children:
            self.cache.owner.idle_prefixes[self] = None

    def evict(self):
        """Invalidate the index before returning the page to the allocator."""
        owner = self.cache.owner
        del owner.idle_prefixes[self]
        del self.cache.pages[self.parent, self.tokens]
        owner.prefix_pages.discard(self)
        self.lease.drop(owner, owner.pools[0])
        if self.parent is not None:
            self.parent.children -= 1
            self.parent.offer()


class _Pin:
    """One idempotent request reference to a shared read-only page."""

    def __init__(self, page):
        self.page = page

    def drop(self, owner, pool):
        if self.page is not None:
            self.page.readers -= 1
            self.page.offer()
            self.page = None


@dataclass
class _RustPin:
    """A request's single reader reference to a native prefix node."""

    cache: PrefixCache
    node: int | None

    def drop(self, owner, pool):
        """Release the reader against the current committed allocator."""
        if self.node is not None:
            self.cache.pages.release_reader(owner.allocator, self.node)
            self.node = None


class PrefixCache:
    """Index committed prompt blocks by exact tokens and parent identity.

    Each instance is a separate trust domain with fixed weights and prefill
    geometry. The coordinator lock serializes lookups, publication and reuse.
    """

    def __init__(
        self, owner: PageCoordinator, max_pages: int, *, max_batch_size: int = 1
    ):
        if max_pages <= 0:
            raise ValueError("Expected a positive prefix cache size")
        self.owner = owner
        self.max_pages = max_pages
        # One private tail per decode slot, without reserving physical IDs.
        self.pool_target = max_pages + max_batch_size
        self.size = owner.pools[0].page_size
        if owner.core is not None:
            self.pages = owner.core.PrefixTrie(self.size, max_pages)
            owner.tries.append(self.pages)
        else:
            self.pages = {}

    def attach(self, caches, tokens: list[int]) -> int:
        """Pin the longest cached prefix, leaving one token for fresh logits."""
        request = caches[0]._request
        with self.owner.lock:
            if (
                request._owner is not self.owner
                or request.offset
                or self.owner.active is not None
                or self.owner.failed
            ):
                raise ValueError("Expected a fresh request from this coordinator")
            request.prefix_pool_target = self.pool_target
            if self.owner.core is not None:
                for node, index in self.pages.attach_pages(
                    self.owner.allocator, tokens
                ):
                    request._leases[index] = _RustPin(self, node)
                    request.page_ids.append(index)
                    request.page_lens.append(self.size)
                request.offset = request.shared_len = len(request.page_ids) * self.size
                return request.offset
            parent = None
            for start in range(0, len(tokens) - self.size, self.size):
                block = tuple(tokens[start : start + self.size])
                page = self.pages.get((parent, block))
                if page is None:
                    break
                index = page.lease.page
                request._leases[index] = page.pin()
                request.page_ids.append(index)
                request.page_lens.append(self.size)
                request.offset += self.size
                parent = page
            request.shared_len = request.offset
            return request.offset

    def publish(self, caches, tokens: list[int]):
        """Publish full prompt pages only after the final prefill committed."""
        request = caches[0]._request
        with self.owner.lock:
            if (
                request._owner is not self.owner
                or request.offset != len(tokens)
                or self.owner.active is not None
                or request.pending
                or self.owner.failed
            ):
                raise ValueError("Expected a fully committed prompt")
            parent = None
            if request.shared_len:
                last = request.page_ids[request.shared_len // self.size - 1]
                pin = request._leases[last]
                parent = pin.node if self.owner.core is not None else pin.page
                cache = pin.cache if self.owner.core is not None else parent.cache
                if cache is not self:
                    raise ValueError("Cannot publish across prefix cache domains")
            for start in range(
                request.shared_len, len(tokens) - self.size + 1, self.size
            ):
                block = tuple(tokens[start : start + self.size])
                index = request.page_ids[start // self.size]
                if self.owner.core is not None:
                    lease = request._leases[index]
                    node = self.pages.publish_page(
                        self.owner.allocator, parent, block, index, lease.generation
                    )
                    if node is None:
                        break
                    lease.live = False  # Ownership transferred to the trie.
                    request._leases[index] = _RustPin(self, node)
                    request.shared_len += self.size
                    parent = node
                    continue
                key = (parent, block)
                # A full final page may already exist because lookup deliberately
                # left the last token uncached. Keep this duplicate private.
                if key in self.pages:
                    break
                if len(self.pages) >= self.max_pages and not self._evict_one():
                    break
                page = _Page(self, parent, block, request._leases[index])
                self.pages[key] = page
                self.owner.prefix_pages.add(page)
                if parent is not None:
                    parent.children += 1
                request._leases[index] = page.pin()
                request.shared_len += self.size
                parent = page

    def _evict_one(self):
        """Reclaim one idle leaf outside the device's in-flight set."""
        if self.owner.core is not None:
            return self.pages.evict_page(self.owner.allocator)
        for page in list(self.owner.idle_prefixes):
            if page.cache is self and not self.owner.in_flight_refs.get(
                page.lease.page, 0
            ):
                page.evict()
                return True
        return False

    def clear(self):
        """Release this engine's idle pages when its requests have stopped."""
        with self.owner.lock:
            while self._evict_one():
                pass
