"""mini_hash_array_mapped_trie: a persistent associative array using bitwise trie branching.

Public API:
    HashMap: immutable map from hashable keys to values.
    EMPTY: the canonical empty HashMap instance.
"""

from .core import HashMap, EMPTY

__all__ = ["HashMap", "EMPTY"]
