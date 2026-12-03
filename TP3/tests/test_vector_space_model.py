import math
import unittest

import _common  # noqa: F401
from _common import DOCS
from src.preprocessing import preprocess
from src.ranking import rank_documents
from src.vector_space_model import (build_vocabulary, compute_idf,
                                    document_frequencies, score_query, tf_vector,
                                    tfidf_vector)


class TestTfidf(unittest.TestCase):
    def test_vocabulary_sorted_unique(self):
        v = build_vocabulary(DOCS)
        self.assertEqual(v, sorted(set(v)))
        self.assertEqual(len(v), 23)

    def test_df_idf(self):
        v = build_vocabulary(DOCS)
        df = document_frequencies(v, DOCS)
        idf = compute_idf(df, len(DOCS))
        self.assertEqual(df["machine"], 3)
        self.assertAlmostEqual(idf["machine"], math.log(8 / 3))
        self.assertAlmostEqual(idf["web"], math.log(8))

    def test_repeated_terms_tf(self):
        self.assertEqual(tf_vector(["a", "a", "b"], ["a", "b", "c"]), [2, 1, 0])

    def test_unseen_term_ignored(self):
        v = ["a", "b"]
        idf = {"a": 1.0, "b": 2.0}
        self.assertEqual(tfidf_vector(["a", "zzz"], v, idf), [1.0, 0.0])

    def test_query_ranking(self):
        *_, scores = score_query(preprocess("machine learning retrieval"), DOCS)
        ranking = rank_documents(scores, top_k=3)
        self.assertEqual([d for d, _ in ranking], ["D3", "D1", "D6"])
        self.assertTrue(all(0 <= s <= 1 for _, s in ranking))

    def test_query_only_unseen_terms(self):
        *_, scores = score_query(["blockchain"], DOCS)
        self.assertTrue(all(s == 0.0 for s in scores.values()))

    def test_empty_document(self):
        docs = {"D1": ["a", "b"], "D2": []}
        *_, scores = score_query(["a"], docs)
        self.assertEqual(scores["D2"], 0.0)

    def test_tie_break(self):
        r = rank_documents({"D10": 1.0, "D2": 1.0, "D1": 0.5})
        self.assertEqual([d for d, _ in r], ["D2", "D10", "D1"])


if __name__ == "__main__":
    unittest.main()
