import math
import unittest

import _common  # noqa: F401
from src.similarity import (cosine_similarity, dice_similarity, dot_product,
                            jaccard_similarity, vector_norm)

A = {"machine", "learning", "data"}
B = {"machine", "retrieval", "data"}


class TestSimilarity(unittest.TestCase):
    def test_jaccard_dice_example(self):
        self.assertAlmostEqual(jaccard_similarity(A, B), 2 / 4)
        self.assertAlmostEqual(dice_similarity(A, B), 4 / 6)

    def test_identical_and_disjoint(self):
        self.assertEqual(jaccard_similarity(A, A), 1.0)
        self.assertEqual(dice_similarity(A, {"x"}), 0.0)

    def test_both_empty_convention(self):
        self.assertEqual(jaccard_similarity(set(), set()), 1.0)
        self.assertEqual(dice_similarity(set(), set()), 1.0)

    def test_one_empty(self):
        self.assertEqual(jaccard_similarity(A, set()), 0.0)
        self.assertEqual(dice_similarity(A, set()), 0.0)

    def test_dot_norm(self):
        self.assertEqual(dot_product([1, 2, 3], [4, 5, 6]), 32)
        self.assertAlmostEqual(vector_norm([3, 4]), 5.0)

    def test_cosine_example(self):
        self.assertAlmostEqual(cosine_similarity([1, 1, 0], [1, 0, 1]), 0.5)

    def test_cosine_zero_vectors(self):
        self.assertEqual(cosine_similarity([0, 0], [1, 2]), 0.0)
        self.assertEqual(cosine_similarity([0, 0], [0, 0]), 0.0)

    def test_cosine_scale_invariance(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [10, 20]), 1.0)
        self.assertNotEqual(dot_product([1, 2], [1, 2]), dot_product([1, 2], [10, 20]))

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            dot_product([1], [1, 2])


if __name__ == "__main__":
    unittest.main()
