from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class CacheTier(Enum):
    GPU = "gpu"
    CPU = "cpu"
    DISK = "disk"


@dataclass
class CacheEntry:
    tokens: tuple[int, ...]
    instance_id: int
    tier: CacheTier = CacheTier.GPU
    ref_count: int = 0
    created_at: float = field(default_factory=time.monotonic)
    last_access: float = field(default_factory=time.monotonic)
    access_count: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    def touch(self) -> None:
        self.last_access = time.monotonic()
        self.access_count += 1


class RadixTreeNode:
    __slots__ = ("children", "entry", "token_segment")

    def __init__(self, token_segment: tuple[int, ...] = ()):
        self.token_segment: tuple[int, ...] = token_segment
        self.children: dict[int, RadixTreeNode] = {}
        self.entry: Optional[CacheEntry] = None


class PrefixTree:
    """Radix tree that maps token sequences to cache entries.

    Supports longest-prefix matching to find which instance already
    caches the best prefix for an incoming request.
    """

    def __init__(self):
        self._root = RadixTreeNode()
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def insert(self, tokens: tuple[int, ...], instance_id: int,
               tier: CacheTier = CacheTier.GPU) -> CacheEntry:
        node = self._root
        pos = 0

        while pos < len(tokens):
            key = tokens[pos]
            if key not in node.children:
                child = RadixTreeNode(token_segment=tokens[pos:])
                entry = CacheEntry(tokens=tokens, instance_id=instance_id, tier=tier)
                child.entry = entry
                node.children[key] = child
                self._size += 1
                return entry

            child = node.children[key]
            seg = child.token_segment
            match_len = 0
            while match_len < len(seg) and pos + match_len < len(tokens) and seg[match_len] == tokens[pos + match_len]:
                match_len += 1

            if match_len == len(seg):
                pos += match_len
                node = child
                continue

            # partial match — split the node
            split = RadixTreeNode(token_segment=seg[:match_len])
            child.token_segment = seg[match_len:]
            split.children[seg[match_len]] = child
            node.children[key] = split

            if pos + match_len == len(tokens):
                entry = CacheEntry(tokens=tokens, instance_id=instance_id, tier=tier)
                split.entry = entry
                self._size += 1
                return entry
            else:
                # The original child's instance also caches the common
                # prefix, so register it at the split point for future
                # prefix-match lookups.
                if child.entry is not None:
                    split.entry = CacheEntry(
                        tokens=child.entry.tokens[:pos + match_len],
                        instance_id=child.entry.instance_id,
                        tier=child.entry.tier,
                    )
                    self._size += 1

                remaining = tokens[pos + match_len:]
                new_child = RadixTreeNode(token_segment=remaining)
                entry = CacheEntry(tokens=tokens, instance_id=instance_id, tier=tier)
                new_child.entry = entry
                split.children[remaining[0]] = new_child
                self._size += 1
                return entry

        # exact match at existing node
        if node.entry is None:
            entry = CacheEntry(tokens=tokens, instance_id=instance_id, tier=tier)
            node.entry = entry
            self._size += 1
            return entry
        node.entry.touch()
        return node.entry

    def match(self, tokens: tuple[int, ...]) -> list[tuple[int, CacheEntry]]:
        """Find all cached prefixes that match a prefix of `tokens`.

        Returns list of (match_length, CacheEntry) sorted by match_length descending.
        Useful for finding the best instance to route to.
        """
        results: list[tuple[int, CacheEntry]] = []
        node = self._root
        pos = 0

        if node.entry is not None:
            results.append((0, node.entry))

        while pos < len(tokens):
            key = tokens[pos]
            if key not in node.children:
                break

            child = node.children[key]
            seg = child.token_segment
            match_len = 0
            while match_len < len(seg) and pos + match_len < len(tokens) and seg[match_len] == tokens[pos + match_len]:
                match_len += 1

            if match_len < len(seg):
                # Partial segment match: we matched match_len tokens into
                # this edge but diverged. The child (or its subtree) has an
                # entry whose instance cached the full segment — so the
                # matched portion is also cached on that instance.
                if match_len > 0 and child.entry is not None:
                    results.append((pos + match_len, child.entry))
                break

            pos += match_len
            node = child

            if node.entry is not None:
                results.append((pos, node.entry))

        results.sort(key=lambda x: x[0], reverse=True)
        return results

    def match_best(self, tokens: tuple[int, ...]) -> Optional[tuple[int, CacheEntry]]:
        """Return the longest matching prefix entry, or None."""
        results = self.match(tokens)
        return results[0] if results else None

    def find_by_instance(self, instance_id: int) -> list[CacheEntry]:
        """Return all cache entries for a given instance."""
        entries: list[CacheEntry] = []
        self._collect_entries(self._root, instance_id, entries)
        return entries

    def _collect_entries(self, node: RadixTreeNode, instance_id: int,
                         out: list[CacheEntry]) -> None:
        if node.entry is not None and node.entry.instance_id == instance_id:
            out.append(node.entry)
        for child in node.children.values():
            self._collect_entries(child, instance_id, out)

    def remove(self, tokens: tuple[int, ...]) -> bool:
        """Remove the exact entry for `tokens`. Returns True if removed."""
        node = self._root
        pos = 0
        path: list[tuple[RadixTreeNode, int]] = []

        while pos < len(tokens):
            key = tokens[pos]
            if key not in node.children:
                return False

            child = node.children[key]
            seg = child.token_segment
            if tokens[pos:pos + len(seg)] != seg:
                return False

            path.append((node, key))
            pos += len(seg)
            node = child

        if node.entry is None:
            return False

        node.entry = None
        self._size -= 1

        # clean up childless nodes bottom-up
        if not node.children:
            for parent, key in reversed(path):
                del parent.children[key]
                if parent.children or parent.entry is not None or parent is self._root:
                    break

        return True

    def evict_by_instance(self, instance_id: int) -> int:
        """Remove all entries for a given instance. Returns count removed."""
        entries = self.find_by_instance(instance_id)
        count = 0
        for entry in entries:
            if self.remove(entry.tokens):
                count += 1
        return count

    def all_entries(self) -> list[CacheEntry]:
        entries: list[CacheEntry] = []
        self._collect_all(self._root, entries)
        return entries

    def _collect_all(self, node: RadixTreeNode, out: list[CacheEntry]) -> None:
        if node.entry is not None:
            out.append(node.entry)
        for child in node.children.values():
            self._collect_all(child, out)
