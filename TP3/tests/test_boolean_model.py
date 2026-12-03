import unittest

import _common  # noqa: F401
from _common import DOCS
from src.boolean_model import (bool_and, bool_not, bool_or, build_inverted_index,
                               evaluate_query)

INDEX = build_inverted_index(DOCS)
UNIVERSE = set(DOCS)


class TestBoolean(unittest.TestCase):
    def test_index(self):
        self.assertEqual(INDEX["machine"], {"D1", "D3", "D6"})

    def test_set_ops(self):
        self.assertEqual(bool_and({1, 2}, {2, 3}), {2})
        self.assertEqual(bool_or({1}, {2}), {1, 2})
        self.assertEqual(bool_not({"D1"}, UNIVERSE), UNIVERSE - {"D1"})

    def test_queries(self):
        q = lambda s: evaluate_query(s, INDEX, UNIVERSE)  # noqa: E731
        self.assertEqual(q("machine AND learning"), {"D1", "D3", "D6"})
        self.assertEqual(q("retrieval AND systems"), {"D2", "D5"})
        self.assertEqual(q("machine OR retrieval"), {"D1", "D2", "D3", "D5", "D6"})
        self.assertEqual(q("search AND NOT learning"), {"D2", "D4", "D7"})
        self.assertEqual(q("(machine OR information) AND retrieval"), {"D2", "D3"})

    def test_precedence_and_parentheses(self):
        # AND prioritaire sur OR : machine OR (information AND retrieval)
        self.assertEqual(evaluate_query("machine OR information AND retrieval",
                                        INDEX, UNIVERSE), {"D1", "D2", "D3", "D6"})

    def test_unseen_term(self):
        self.assertEqual(evaluate_query("blockchain", INDEX, UNIVERSE), set())
        self.assertEqual(evaluate_query("machine AND blockchain", INDEX, UNIVERSE), set())
        self.assertEqual(evaluate_query("NOT blockchain", INDEX, UNIVERSE), UNIVERSE)

    def test_case_insensitive_terms_and_operators(self):
        self.assertEqual(evaluate_query("Machine and LEARNING", INDEX, UNIVERSE),
                         {"D1", "D3", "D6"})

    def test_trace(self):
        res, trace = evaluate_query("(machine OR information) AND retrieval",
                                    INDEX, UNIVERSE, return_trace=True)
        self.assertEqual(trace[-1], ("AND", {"D2", "D3"}))
        self.assertEqual(res, {"D2", "D3"})

    def test_malformed(self):
        for bad in ("", "machine AND", "(machine OR", "AND machine", "machine learning)"):
            with self.assertRaises(ValueError):
                evaluate_query(bad, INDEX, UNIVERSE)

    def test_empty_collection(self):
        self.assertEqual(evaluate_query("NOT a", {}, set()), set())


if __name__ == "__main__":
    unittest.main()
