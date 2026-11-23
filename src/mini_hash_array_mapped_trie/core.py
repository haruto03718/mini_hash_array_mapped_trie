"""Core implementation of a Hash Array Mapped Trie (HAMT).

The structure is a persistent (immutable) associative array. Every mutation
returns a new map that shares untouched subtrees with the original, so old
versions remain valid forever. This is the property that makes HAMTs useful
for functional data structures and for snapshot-heavy workloads.

Branching is done on a 5-bit chunk of the key's hash. A 32-bit bitmap at each
node records which of the 32 possible child slots are populated, so a sparse
node stores only its occupied children. That is the "array mapped" part: the
bitmap replaces a 32-element array of mostly-null pointers.

Design choices worth calling out:

* ``hash(key)`` is used directly. Python's hash is already well distributed
  for the built-in types, and re-hashing would only add cost. The consequence
  is that this map is only as collision-resistant as the keys' own hashes.
* Collisions are resolved with a leaf-level bucket list rather than a second
  hash. Two distinct keys with the same hash live in the same bucket; lookup
  falls back to ``==``. This keeps the invariants simple and makes the
  behaviour with pathological hashes predictable (O(n) within one bucket).
* The empty map is a singleton (``EMPTY``). It is safe to share because it is
  immutable and carries no per-instance state.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple

__all__ = ["HashMap", "EMPTY"]

# Number of bits consumed per trie level. 5 bits -> 32-way branching, which
# matches the width of the bitmap used at each node.
_BITS = 5
_MASK = (1 << _BITS) - 1


def _popcount(x: int) -> int:
    """Count set bits. ``int.bit_count`` exists on 3.10+, but we support older."""
    return bin(x).count("1")


class _Leaf:
    """A bucket of (key, value) pairs that share a full hash.

    Most buckets hold exactly one pair. The list form is only exercised by
    genuine hash collisions, which keeps the common path cheap.
    """

    __slots__ = ("hash", "entries")

    def __init__(self, hash_value: int, entries: List[Tuple[Any, Any]]) -> None:
        self.hash = hash_value
        self.entries = entries

    def get(self, key: Any) -> Tuple[bool, Any]:
        for k, v in self.entries:
            if k == key:
                return True, v
        return False, None

    def assoc(self, key: Any, value: Any) -> "_Leaf":
        new_entries = []
        replaced = False
        for k, v in self.entries:
            if k == key:
                new_entries.append((k, value))
                replaced = True
            else:
                new_entries.append((k, v))
        if not replaced:
            new_entries.append((key, value))
        return _Leaf(self.hash, new_entries)

    def dissoc(self, key: Any) -> Optional["_Leaf"]:
        new_entries = [(k, v) for k, v in self.entries if k != key]
        if len(new_entries) == len(self.entries):
            return self
        if not new_entries:
            return None
        return _Leaf(self.hash, new_entries)

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        return iter(self.entries)


class _Branch:
    """An internal node: a bitmap plus a packed list of children.

    ``bitmap`` has bit ``i`` set when child slot ``i`` is present. The child
    for slot ``i`` is at ``children[popcount(bitmap & ((1 << i) - 1))]``.
    """

    __slots__ = ("bitmap", "children")

    def __init__(self, bitmap: int, children: List[Any]) -> None:
        self.bitmap = bitmap
        self.children = children

    def _index(self, bit: int) -> int:
        return _popcount(self.bitmap & (bit - 1))

    def get(self, shift: int, hash_value: int, key: Any) -> Tuple[bool, Any]:
        bit = 1 << ((hash_value >> shift) & _MASK)
        if not (self.bitmap & bit):
            return False, None
        child = self.children[self._index(bit)]
        if isinstance(child, _Branch):
            return child.get(shift + _BITS, hash_value, key)
        return child.get(key)

    def assoc(self, shift: int, hash_value: int, key: Any, value: Any) -> "_Branch":
        bit = 1 << ((hash_value >> shift) & _MASK)
        idx = self._index(bit)
        if not (self.bitmap & bit):
            child = _Leaf(hash_value, [(key, value)])
            new_children = self.children[:idx] + [child] + self.children[idx:]
            return _Branch(self.bitmap | bit, new_children)
        child = self.children[idx]
        if isinstance(child, _Branch):
            new_child = child.assoc(shift + _BITS, hash_value, key, value)
        else:
            if child.hash == hash_value:
                new_child = child.assoc(key, value)
            else:
                # Different hash reached the same slot: split into a branch.
                new_child = _merge_leaves(shift + _BITS, child, _Leaf(hash_value, [(key, value)]))
        if new_child is child:
            return self
        new_children = self.children[:idx] + [new_child] + self.children[idx + 1:]
        return _Branch(self.bitmap, new_children)

    def dissoc(self, shift: int, hash_value: int, key: Any) -> Optional[Any]:
        bit = 1 << ((hash_value >> shift) & _MASK)
        if not (self.bitmap & bit):
            return self
        idx = self._index(bit)
        child = self.children[idx]
        if isinstance(child, _Branch):
            new_child = child.dissoc(shift + _BITS, hash_value, key)
        else:
            new_child = child.dissoc(key)
        if new_child is child:
            return self
        new_children = self.children[:idx] + ([new_child] if new_child is not None else []) + self.children[idx + 1:]
        if not new_children:
            return None
        if len(new_children) == 1 and isinstance(new_children[0], _Leaf):
            # Collapse a branch holding a single leaf. This keeps the tree
            # shallow after deletions, which is the whole point of the trie.
            return new_children[0]
        new_bitmap = self.bitmap
        if new_child is None:
            new_bitmap &= ~bit
        return _Branch(new_bitmap, new_children)

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        for child in self.children:
            yield from child


def _merge_leaves(shift: int, a: _Leaf, b: _Leaf) -> Any:
    """Combine two leaves whose hashes diverged below ``shift``."""
    if a.hash == b.hash:
        # Same hash: merge the buckets rather than recursing forever.
        merged = list(a.entries)
        for k, v in b.entries:
            merged.append((k, v))
        return _Leaf(a.hash, merged)
    bit_a = 1 << ((a.hash >> shift) & _MASK)
    bit_b = 1 << ((b.hash >> shift) & _MASK)
    if bit_a == bit_b:
        return _Branch(bit_a, [_merge_leaves(shift + _BITS, a, b)])
    if bit_a < bit_b:
        return _Branch(bit_a | bit_b, [a, b])
    return _Branch(bit_a | bit_b, [b, a])


class HashMap:
    """A persistent map from hashable keys to arbitrary values.

    Instances are immutable. ``assoc`` and ``dissoc`` return new maps and
    leave the receiver untouched. ``EMPTY`` is the canonical empty map.
    """

    __slots__ = ("_root", "_size")

    def __init__(self, root: Any = None, size: int = 0) -> None:
        self._root = root
        self._size = size

    # -- construction -----------------------------------------------------

    @classmethod
    def from_items(cls, items: Iterable[Tuple[Any, Any]]) -> "HashMap":
        """Build a map from an iterable of (key, value) pairs.

        Later pairs win, matching ``dict`` semantics.
        """
        result: HashMap = EMPTY
        for key, value in items:
            result = result.assoc(key, value)
        return result

    @classmethod
    def from_dict(cls, mapping: Any) -> "HashMap":
        """Build a map from any mapping (e.g. ``dict``)."""
        return cls.from_items(mapping.items())

    # -- queries ----------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    def __contains__(self, key: Any) -> bool:
        found, _ = self._lookup(key)
        return found

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the value for ``key``, or ``default`` if absent."""
        found, value = self._lookup(key)
        return value if found else default

    def __getitem__(self, key: Any) -> Any:
        found, value = self._lookup(key)
        if not found:
            raise KeyError(key)
        return value

    def _lookup(self, key: Any) -> Tuple[bool, Any]:
        if self._root is None:
            return False, None
        h = hash(key)
        if isinstance(self._root, _Branch):
            return self._root.get(0, h, key)
        return self._root.get(key)

    # -- updates ----------------------------------------------------------

    def assoc(self, key: Any, value: Any) -> "HashMap":
        """Return a new map with ``key`` bound to ``value``."""
        h = hash(key)
        if self._root is None:
            return HashMap(_Leaf(h, [(key, value)]), 1)
        if isinstance(self._root, _Branch):
            new_root = self._root.assoc(0, h, key, value)
        elif self._root.hash == h:
            new_root = self._root.assoc(key, value)
        else:
            new_root = _merge_leaves(0, self._root, _Leaf(h, [(key, value)]))
        added = key not in self
        return HashMap(new_root, self._size + (1 if added else 0))

    def dissoc(self, key: Any) -> "HashMap":
        """Return a new map with ``key`` removed. Missing keys are a no-op."""
        if self._root is None or key not in self:
            return self
        h = hash(key)
        if isinstance(self._root, _Branch):
            new_root = self._root.dissoc(0, h, key)
        else:
            new_root = self._root.dissoc(key)
        return HashMap(new_root, self._size - 1)

    # -- iteration --------------------------------------------------------

    def __iter__(self) -> Iterator[Any]:
        for key, _ in self.items():
            yield key

    def keys(self) -> List[Any]:
        return [k for k, _ in self.items()]

    def values(self) -> List[Any]:
        return [v for _, v in self.items()]

    def items(self) -> List[Tuple[Any, Any]]:
        if self._root is None:
            return []
        return list(self._root)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, HashMap):
            return NotImplemented
        if self._size != other._size:
            return False
        for key, value in self.items():
            found, other_value = other._lookup(key)
            if not found or other_value != value:
                return False
        return True

    def __ne__(self, other: Any) -> bool:
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __repr__(self) -> str:
        return "HashMap({!r})".format(dict(self.items()))


EMPTY = HashMap()
