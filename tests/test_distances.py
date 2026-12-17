import math
import unittest

from hnsw_db.distances import cosine_similarity, euclidean_distance


class TestCosineSimilarity(unittest.TestCase):
    def test_identical_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2, 3], [1, 2, 3]), 1.0)

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [-1, 0]), -1.0)

    def test_scale_invariance(self):
        self.assertAlmostEqual(
            cosine_similarity([1, 2], [10, 20]), 1.0
        )

    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([0, 0], [1, 0])

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1, 2, 3])


class TestEuclideanDistance(unittest.TestCase):
    def test_known_distance(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_identical_vectors_zero(self):
        self.assertEqual(euclidean_distance([1.5, -2], [1.5, -2]), 0.0)

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            euclidean_distance([1], [1, 2])

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            euclidean_distance([math.inf, 0], [0, 0])
        with self.assertRaises(ValueError):
            cosine_similarity([math.nan, 0], [1, 0])


if __name__ == "__main__":
    unittest.main()
