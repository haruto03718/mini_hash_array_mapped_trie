# mini_hash_array_mapped_trie

A persistent associative array that branches on chunks of a key's hash, sharing
untouched subtrees between versions.

```python
from mini_hash_array_mapped_trie import EMPTY

m0 = EMPTY
m1 = m0.assoc("alpha", 1).assoc("beta", 2)
m2 = m1.assoc("alpha", 100)

m1["alpha"]   # 1
m2["alpha"]   # 100
len(m1)       # 2
len(m2)       # 2

m3 = m2.dissoc("beta")
"beta" in m3   # False
"beta" in m2   # True
```

The exported names are `HashMap` and `EMPTY`. `HashMap` supports `assoc`,
`dissoc`, `get`, `from_items`, `from_dict`, `keys`, `values`, `items`,
`__getitem__`, `__contains__`, `__len__`, `__iter__`, and `__eq__`.

## Why this exists

Updating a plain `dict` in place destroys the previous contents. If you need to
keep an old version around — for undo, for a snapshot, for a value captured by a
callback — you have to copy the whole mapping, which is O(n) per edit. This
library makes each edit O(log n) in the number of keys by copying only the path
from the root to the changed leaf. The price is that every read pays a few hash
chunk extractions and bitmap lookups, and the in-memory representation is a tree
of small nodes rather than one flat table.

## The edge you will hit

Keys are bucketed by `hash(key)`, and Python's `hash` is not collision-free. Two
distinct keys with the same hash end up in the same leaf bucket and are compared
with `==`. That is correct but linear in the bucket size, so an adversarial set
of keys with identical hashes degrades lookup to O(n). The library does not
re-hash keys to hide this; it reports the behaviour honestly instead.

Deletion is also not the exact inverse of insertion for the tree's shape. When a
branch drops to a single leaf it is collapsed, so two maps that are `==` may
have different internal shapes. Equality compares contents, not structure.

## Design notes

The window stores values eagerly rather than keeping running aggregates. Running
sums drift with floating point over long streams, and recomputing from a small
buffer is cheap enough that the drift is not worth the speed.

