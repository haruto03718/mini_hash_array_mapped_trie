import unittest

from mini_hash_array_mapped_trie import HashMap, EMPTY


class _FakeHashKey:
    """A key whose hash is forced, so collision paths are reachable."""

    def __init__(self, name, forced_hash):
        self.name = name
        self._hash = forced_hash

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return isinstance(other, _FakeHashKey) and self.name == other.name

    def __repr__(self):
        return "_FakeHashKey({!r})".format(self.name)


class EmptyMapTests(unittest.TestCase):
    def test_empty_singleton_is_falsy_and_zero_length(self):
        self.assertEqual(len(EMPTY), 0)
        self.assertFalse(EMPTY)
        self.assertEqual(EMPTY.items(), [])

    def test_missing_key_lookup(self):
        self.assertNotIn("nope", EMPTY)
        self.assertIsNone(EMPTY.get("nope"))
        self.assertEqual(EMPTY.get("nope", 42), 42)
        with self.assertRaises(KeyError):
            EMPTY["nope"]

    def test_dissoc_on_empty_returns_same_object(self):
        self.assertIs(EMPTY.dissoc("anything"), EMPTY)


class AssocTests(unittest.TestCase):
    def test_single_assoc(self):
        m = EMPTY.assoc("a", 1)
        self.assertEqual(len(m), 1)
        self.assertTrue(m)
        self.assertEqual(m["a"], 1)
        self.assertIn("a", m)

    def test_original_unchanged_after_assoc(self):
        m1 = EMPTY.assoc("a", 1)
        m2 = m1.assoc("b", 2)
        self.assertNotIn("b", m1)
        self.assertEqual(len(m1), 1)
        self.assertEqual(len(m2), 2)
        self.assertEqual(m2["b"], 2)

    def test_overwrite_does_not_grow_size(self):
        m = EMPTY.assoc("a", 1).assoc("a", 2)
        self.assertEqual(len(m), 1)
        self.assertEqual(m["a"], 2)

    def test_many_keys(self):
        m = EMPTY
        for i in range(200):
            m = m.assoc(i, i * i)
        self.assertEqual(len(m), 200)
        for i in range(200):
            self.assertEqual(m[i], i * i)

    def test_hash_collision_bucket(self):
        k1 = _FakeHashKey("one", 7)
        k2 = _FakeHashKey("two", 7)
        k3 = _FakeHashKey("three", 7)
        m = EMPTY.assoc(k1, 1).assoc(k2, 2).assoc(k3, 3)
        self.assertEqual(len(m), 3)
        self.assertEqual(m[k1], 1)
        self.assertEqual(m[k2], 2)
        self.assertEqual(m[k3], 3)

    def test_collision_overwrite(self):
        k1 = _FakeHashKey("one", 7)
        k2 = _FakeHashKey("two", 7)
        m = EMPTY.assoc(k1, 1).assoc(k2, 2).assoc(k1, 99)
        self.assertEqual(len(m), 2)
        self.assertEqual(m[k1], 99)
        self.assertEqual(m[k2], 2)


class DissocTests(unittest.TestCase):
    def test_dissoc_missing_is_noop(self):
        m = EMPTY.assoc("a", 1)
        self.assertIs(m.dissoc("b"), m)

    def test_dissoc_existing(self):
        m = EMPTY.assoc("a", 1).assoc("b", 2).dissoc("a")
        self.assertEqual(len(m), 1)
        self.assertNotIn("a", m)
        self.assertEqual(m["b"], 2)

    def test_dissoc_all_leaves_empty(self):
        m = EMPTY.assoc("a", 1).dissoc("a")
        self.assertEqual(len(m), 0)
        self.assertFalse(m)
        self.assertEqual(m.items(), [])

    def test_dissoc_from_collision_bucket(self):
        k1 = _FakeHashKey("one", 7)
        k2 = _FakeHashKey("two", 7)
        m = EMPTY.assoc(k1, 1).assoc(k2, 2).dissoc(k1)
        self.assertEqual(len(m), 1)
        self.assertNotIn(k1, m)
        self.assertEqual(m[k2], 2)

    def test_dissoc_collapses_branch(self):
        # Force two distinct hashes into the same low bits so a branch forms.
        k1 = _FakeHashKey("a", 0)
        k2 = _FakeHashKey("b", 32)
        m = EMPTY.assoc(k1, 1).assoc(k2, 2)
        self.assertEqual(len(m), 2)
        m2 = m.dissoc(k2)
        self.assertEqual(len(m2), 1)
        self.assertEqual(m2[k1], 1)
        self.assertNotIn(k2, m2)


class EqualityTests(unittest.TestCase):
    def test_equal_maps(self):
        a = EMPTY.assoc("x", 1).assoc("y", 2)
        b = EMPTY.assoc("y", 2).assoc("x", 1)
        self.assertEqual(a, b)

    def test_unequal_values(self):
        a = EMPTY.assoc("x", 1)
        b = EMPTY.assoc("x", 2)
        self.assertNotEqual(a, b)

    def test_unequal_keys(self):
        a = EMPTY.assoc("x", 1)
        b = EMPTY.assoc("y", 1)
        self.assertNotEqual(a, b)

    def test_equality_with_other_type(self):
        self.assertNotEqual(EMPTY, {"a": 1})


class ConstructionTests(unittest.TestCase):
    def test_from_items_later_wins(self):
        m = HashMap.from_items([("a", 1), ("b", 2), ("a", 3)])
        self.assertEqual(len(m), 2)
        self.assertEqual(m["a"], 3)

    def test_from_dict(self):
        m = HashMap.from_dict({"a": 1, "b": 2})
        self.assertEqual(len(m), 2)
        self.assertEqual(m["a"], 1)
        self.assertEqual(m["b"], 2)


class IterationTests(unittest.TestCase):
    def test_items_roundtrip(self):
        m = EMPTY
        expected = {}
        for i in range(50):
            m = m.assoc(i, i + 100)
            expected[i] = i + 100
        self.assertEqual(sorted(m.keys()), sorted(expected.keys()))
        self.assertEqual(sorted(m.values()), sorted(expected.values()))
        self.assertEqual(sorted(m.items()), sorted(expected.items()))

    def test_iter_yields_keys(self):
        m = EMPTY.assoc("a", 1).assoc("b", 2)
        self.assertEqual(sorted(iter(m)), ["a", "b"])


class PersistenceTests(unittest.TestCase):
    def test_snapshots_are_independent(self):
        v1 = EMPTY.assoc("k", 1)
        v2 = v1.assoc("k", 2)
        v3 = v2.dissoc("k")
        self.assertEqual(v1["k"], 1)
        self.assertEqual(v2["k"], 2)
        self.assertNotIn("k", v3)


if __name__ == "__main__":
    unittest.main()
