import math
import unittest

import _common  # noqa: F401
from _common import DOCS
from src.bm25 import bm25_idf, bm25_rank_scores, bm25_score, corpus_statistics
from src.preprocessing import preprocess
from src.ranking import rank_documents

STATS = corpus_statistics(DOCS)
Q = preprocess("machine learning retrieval")


class TestBM25(unittest.TestCase):
    def test_stats(self):
        self.assertEqual(STATS["N"], 8)
        self.assertAlmostEqual(STATS["avgdl"], 41 / 8)
        self.assertEqual(STATS["df"]["retrieval"], 3)

    def test_idf_positive_and_formula(self):
        self.assertAlmostEqual(bm25_idf("machine", STATS),
                               math.log(1 + (8 - 3 + 0.5) / (3 + 0.5)))
        self.assertGreater(bm25_idf("unseenterm", STATS), 0)

    def test_manual_score_d1(self):
        # D1 : |d|=5 ; 'machine' (f=1) + 'learning' (f=1)
        k1, b = 1.5, 0.75
        norm = k1 * (1 - b + b * 5 / STATS["avgdl"])
        expected = sum(bm25_idf(t, STATS) * 2.5 / (1 + norm) for t in ("machine", "learning"))
        self.assertAlmostEqual(bm25_score(Q, DOCS["D1"], STATS, k1, b), expected)

    def test_top_ranking_default(self):
        r = rank_documents(bm25_rank_scores(Q, DOCS, STATS, 1.5, 0.75), top_k=3)
        self.assertEqual(r[0][0], "D3")

    def test_b_zero_ignores_length(self):
        # b=0 : D1 (5 mots) et D4 (5 mots) vs D6 (6 mots) -> pas de pénalité de longueur
        s0 = bm25_score(["machine"], DOCS["D6"], STATS, 1.5, 0.0)
        s1 = bm25_score(["machine"], DOCS["D1"], STATS, 1.5, 0.0)
        self.assertAlmostEqual(s0, s1)
        self.assertLess(bm25_score(["machine"], DOCS["D6"], STATS, 1.5, 1.0),
                        bm25_score(["machine"], DOCS["D1"], STATS, 1.5, 1.0))

    def test_k1_saturation(self):
        doc = ["a"] * 10
        stats = corpus_statistics({"X": doc, "Y": ["b"]})
        small = bm25_score(["a"], doc, stats, k1=0.5, b=0.0)
        big = bm25_score(["a"], doc, stats, k1=2.0, b=0.0)
        idf = bm25_idf("a", stats)
        self.assertLess(small, idf * 1.5)   # borne asymptotique idf*(k1+1)
        self.assertLess(big, idf * 3.0)

    def test_repeated_query_terms_counted(self):
        one = bm25_score(["machine"], DOCS["D1"], STATS)
        two = bm25_score(["machine", "machine"], DOCS["D1"], STATS)
        self.assertAlmostEqual(two, 2 * one)

    def test_unseen_term_contributes_zero(self):
        self.assertEqual(bm25_score(["blockchain"], DOCS["D1"], STATS), 0.0)

    def test_empty_document(self):
        self.assertEqual(bm25_score(Q, [], STATS), 0.0)


if __name__ == "__main__":
    unittest.main()
