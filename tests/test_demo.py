import unittest

from hnsw_db.demo import make_synthetic_vectors, run_benchmark


class TestSyntheticData(unittest.TestCase):
    def test_shape(self):
        vectors = make_synthetic_vectors(5, 8, seed=1)
        self.assertEqual(len(vectors), 5)
        self.assertTrue(all(len(v) == 8 for v in vectors))

    def test_reproducible_for_same_seed(self):
        self.assertEqual(
            make_synthetic_vectors(4, 6, seed=42),
            make_synthetic_vectors(4, 6, seed=42),
        )

    def test_different_seed_differs(self):
        self.assertNotEqual(
            make_synthetic_vectors(4, 6, seed=42),
            make_synthetic_vectors(4, 6, seed=43),
        )


class TestBenchmark(unittest.TestCase):
    def test_small_synthetic_benchmark(self):
        result = run_benchmark(
            n=200, dim=16, queries=10, k=5,
            M=8, ef_construction=40, ef_search=40, seed=9,
        )
        self.assertEqual(result["n"], 200)
        self.assertEqual(result["dim"], 16)
        self.assertGreaterEqual(result["recall_at_k"], 0.0)
        self.assertLessEqual(result["recall_at_k"], 1.0)
        self.assertGreater(result["speedup"], 0.0)
        self.assertEqual(len(result["example_query_top5"]), 5)

    def test_invalid_benchmark_arguments(self):
        with self.assertRaises(ValueError):
            run_benchmark(n=0)
        with self.assertRaises(ValueError):
            run_benchmark(n=10, k=11)
        with self.assertRaises(ValueError):
            run_benchmark(queries=0)


if __name__ == "__main__":
    unittest.main()
