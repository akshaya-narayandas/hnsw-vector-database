import unittest

from hnsw_db import BruteForceIndex


class TestBruteForceIndex(unittest.TestCase):
    def setUp(self):
        self.index = BruteForceIndex(dim=2, metric="cosine")
        self.index.insert("east", [1, 0])
        self.index.insert("north", [0, 1])
        self.index.insert("west", [-1, 0])
        self.index.insert("north-east", [1, 1])

    def test_empty_index_returns_empty(self):
        self.assertEqual(BruteForceIndex(dim=3).search([1, 0, 0], k=5), [])

    def test_cosine_nearest_ordering(self):
        results = self.index.search([1, 0], k=4)
        self.assertEqual(
            [i for i, _ in results], ["east", "north-east", "north", "west"]
        )
        self.assertAlmostEqual(results[0][1], 0.0)
        self.assertAlmostEqual(results[-1][1], 2.0)

    def test_euclidean_nearest_ordering(self):
        index = BruteForceIndex(dim=2, metric="euclidean")
        index.insert("far", [10, 0])
        index.insert("near", [1, 0])
        index.insert("mid", [3, 0])
        results = index.search([0, 0], k=3)
        self.assertEqual([i for i, _ in results], ["near", "mid", "far"])
        self.assertAlmostEqual(results[0][1], 1.0)

    def test_k_larger_than_size_returns_all(self):
        self.assertEqual(len(self.index.search([1, 0], k=100)), 4)

    def test_duplicate_id_rejected(self):
        with self.assertRaises(ValueError):
            self.index.insert("east", [0, 1])

    def test_insert_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.index.insert("bad", [1, 0, 0])

    def test_query_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.index.search([1, 0, 0], k=1)

    def test_invalid_k_rejected(self):
        for bad_k in (0, -1, 1.5, "2"):
            with self.assertRaises(ValueError):
                self.index.search([1, 0], k=bad_k)

    def test_invalid_constructor_arguments(self):
        with self.assertRaises(ValueError):
            BruteForceIndex(dim=0)
        with self.assertRaises(ValueError):
            BruteForceIndex(dim=2, metric="manhattan")

    def test_zero_vector_rejected_for_cosine(self):
        with self.assertRaises(ValueError):
            self.index.insert("zero", [0, 0])
        with self.assertRaises(ValueError):
            self.index.search([0, 0], k=1)

    def test_len_contains_and_ids(self):
        self.assertEqual(len(self.index), 4)
        self.assertIn("east", self.index)
        self.assertNotIn("south", self.index)
        self.assertEqual(
            sorted(self.index.ids), ["east", "north", "north-east", "west"]
        )


if __name__ == "__main__":
    unittest.main()
