import random
import unittest

from hnsw_db import BruteForceIndex, HNSWIndex


def synthetic_vectors(n, dim, seed):
    """SYNTHETIC test data: seeded Gaussian random vectors."""
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]


def build(n=200, dim=16, seed=7, **kwargs):
    index = HNSWIndex(dim=dim, seed=seed, **kwargs)
    for item_id, vector in enumerate(synthetic_vectors(n, dim, seed)):
        index.insert(item_id, vector)
    return index


class TestHNSWBasics(unittest.TestCase):
    def test_empty_index_returns_empty(self):
        index = HNSWIndex(dim=4)
        self.assertEqual(index.search([1, 0, 0, 0], k=5), [])
        self.assertEqual(len(index), 0)
        self.assertEqual(index.max_level, -1)
        self.assertIsNone(index.entry_point)

    def test_single_vector_found(self):
        index = HNSWIndex(dim=2)
        index.insert("only", [3, 4])
        results = index.search([3, 4], k=1)
        self.assertEqual(results[0][0], "only")
        self.assertAlmostEqual(results[0][1], 0.0)

    def test_querying_a_stored_vector_returns_it_first(self):
        vectors = synthetic_vectors(100, 16, seed=11)
        index = HNSWIndex(dim=16, M=12, ef_construction=40, seed=11)
        for item_id, vector in enumerate(vectors):
            index.insert(item_id, vector)
        self.assertEqual(index.search(vectors[42], k=5)[0][0], 42)

    def test_results_sorted_by_distance_and_sized_k(self):
        index = build()
        results = index.search(synthetic_vectors(1, 16, seed=99)[0], k=10)
        self.assertEqual(len(results), 10)
        distances = [d for _, d in results]
        self.assertEqual(distances, sorted(distances))

    def test_k_larger_than_size_returns_all_sorted(self):
        index = build(n=30)
        results = index.search(synthetic_vectors(1, 16, seed=5)[0], k=1000)
        self.assertEqual(len(results), 30)
        self.assertEqual({i for i, _ in results}, set(range(30)))

    def test_string_ids_supported(self):
        index = HNSWIndex(dim=2)
        index.insert("cat", [1, 0])
        index.insert("dog", [0.9, 0.1])
        index.insert("car", [0, 1])
        self.assertEqual(index.search([1, 0], k=1)[0][0], "cat")
        self.assertIn("dog", index)

    def test_euclidean_metric(self):
        index = HNSWIndex(dim=2, metric="euclidean")
        index.insert("far", [10, 0])
        index.insert("near", [1, 0])
        index.insert("mid", [3, 0])
        results = index.search([0, 0], k=3)
        self.assertEqual([i for i, _ in results], ["near", "mid", "far"])
        self.assertAlmostEqual(results[0][1], 1.0)

    def test_ef_search_override_accepted(self):
        index = build()
        results = index.search(
            synthetic_vectors(1, 16, seed=3)[0], k=5, ef_search=200
        )
        self.assertEqual(len(results), 5)


class TestHNSWValidation(unittest.TestCase):
    def test_duplicate_id_rejected(self):
        index = HNSWIndex(dim=2)
        index.insert("a", [1, 0])
        with self.assertRaises(ValueError):
            index.insert("a", [0, 1])
        self.assertEqual(len(index), 1)

    def test_insert_dimension_mismatch_rejected(self):
        index = HNSWIndex(dim=3)
        with self.assertRaises(ValueError):
            index.insert("a", [1, 0])

    def test_query_dimension_mismatch_rejected(self):
        index = build(n=20)
        with self.assertRaises(ValueError):
            index.search([1, 0], k=1)

    def test_invalid_dim_rejected(self):
        for bad in (0, -4, 2.5, "8"):
            with self.assertRaises(ValueError):
                HNSWIndex(dim=bad)

    def test_invalid_m_rejected(self):
        for bad in (0, 1, -2, 2.5):
            with self.assertRaises(ValueError):
                HNSWIndex(dim=4, M=bad)

    def test_invalid_ef_construction_rejected(self):
        for bad in (0, -10, 1.5):
            with self.assertRaises(ValueError):
                HNSWIndex(dim=4, ef_construction=bad)

    def test_invalid_ef_search_rejected(self):
        with self.assertRaises(ValueError):
            HNSWIndex(dim=4, ef_search=0)
        index = build(n=20)
        with self.assertRaises(ValueError):
            index.search(synthetic_vectors(1, 16, seed=1)[0], k=1, ef_search=0)

    def test_invalid_metric_rejected(self):
        with self.assertRaises(ValueError):
            HNSWIndex(dim=4, metric="dot-product")

    def test_invalid_k_rejected(self):
        index = build(n=20)
        query = synthetic_vectors(1, 16, seed=1)[0]
        for bad_k in (0, -3, 2.5):
            with self.assertRaises(ValueError):
                index.search(query, k=bad_k)

    def test_zero_vector_rejected_for_cosine(self):
        index = HNSWIndex(dim=2)
        with self.assertRaises(ValueError):
            index.insert("zero", [0, 0])
        index.insert("a", [1, 0])
        with self.assertRaises(ValueError):
            index.search([0, 0], k=1)

    def test_non_finite_vector_rejected(self):
        index = HNSWIndex(dim=2)
        with self.assertRaises(ValueError):
            index.insert("bad", [float("inf"), 0])
        with self.assertRaises(ValueError):
            index.insert("bad2", [float("nan"), 0])


class TestHNSWStructure(unittest.TestCase):
    def test_layer_zero_contains_every_node(self):
        index = build(n=300)
        stats = index.stats()
        self.assertEqual(stats["size"], 300)
        self.assertEqual(stats["nodes_per_layer"][0], 300)
        # Upper layers are sparser than layer 0.
        for layer, count in stats["nodes_per_layer"].items():
            if layer > 0:
                self.assertLess(count, 300)

    def test_link_counts_bounded_by_m(self):
        index = build(n=300, M=8, ef_construction=40)
        for item_id in index.ids:
            self.assertLessEqual(len(index.neighbours(item_id, 0)), 16)
            for layer in range(1, index.level_of(item_id) + 1):
                self.assertLessEqual(len(index.neighbours(item_id, layer)), 8)

    def test_entry_point_is_at_max_level(self):
        index = build(n=300)
        self.assertEqual(index.level_of(index.entry_point), index.max_level)

    def test_neighbours_unknown_id_raises(self):
        index = build(n=10)
        with self.assertRaises(KeyError):
            index.neighbours("missing", 0)
        with self.assertRaises(KeyError):
            index.level_of("missing")

    def test_same_seed_reproducible(self):
        first = build(n=150, seed=123)
        second = build(n=150, seed=123)
        query = synthetic_vectors(1, 16, seed=8)[0]
        self.assertEqual(first.search(query, k=10), second.search(query, k=10))
        self.assertEqual(
            [first.level_of(i) for i in first.ids],
            [second.level_of(i) for i in second.ids],
        )


class TestHNSWRecall(unittest.TestCase):
    """Recall sanity on SYNTHETIC data vs the exact baseline."""

    def test_recall_at_10_on_synthetic_data(self):
        n, dim, k = 500, 16, 10
        vectors = synthetic_vectors(n, dim, seed=2024)
        queries = synthetic_vectors(30, dim, seed=2025)
        hnsw = HNSWIndex(dim=dim, M=12, ef_construction=60, ef_search=60, seed=2024)
        exact = BruteForceIndex(dim=dim)
        for item_id, vector in enumerate(vectors):
            hnsw.insert(item_id, vector)
            exact.insert(item_id, vector)
        recall = sum(
            len({i for i, _ in hnsw.search(q, k=k)}
                & {i for i, _ in exact.search(q, k=k)}) / k
            for q in queries
        ) / len(queries)
        self.assertGreaterEqual(recall, 0.85)

    def test_wide_beam_recall_near_exact_on_synthetic_data(self):
        n, dim, k = 300, 16, 10
        vectors = synthetic_vectors(n, dim, seed=77)
        queries = synthetic_vectors(20, dim, seed=78)
        hnsw = HNSWIndex(dim=dim, M=16, ef_construction=100, seed=77)
        exact = BruteForceIndex(dim=dim)
        for item_id, vector in enumerate(vectors):
            hnsw.insert(item_id, vector)
            exact.insert(item_id, vector)
        recall = sum(
            len({i for i, _ in hnsw.search(q, k=k, ef_search=300)}
                & {i for i, _ in exact.search(q, k=k)}) / k
            for q in queries
        ) / len(queries)
        self.assertGreaterEqual(recall, 0.95)


if __name__ == "__main__":
    unittest.main()
