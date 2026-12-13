import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from conceptnet import fact_to_sentence, fetch_facts, rank_sbert


class FakeEmbeddingModel:
    """Return controlled unit vectors so the ranking result is predictable."""

    def __init__(self):
        self.input_texts = []

    def encode(self, texts, **kwargs):
        self.input_texts = list(texts)
        self.kwargs = kwargs
        # Query is [1,0], first fact [0,1], second fact [1,0].
        vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        return np.asarray(vectors[:len(texts)], dtype="float32")


class TestSemanticRanking(unittest.TestCase):
    def test_fact_sentences(self):
        self.assertEqual(
            fact_to_sentence({"start": "cigarette", "relation": "UsedFor", "end": "smoking"}),
            "cigarette is used for smoking",
        )

    def test_ranks_by_cosine_and_query_contains_visual_concepts(self):
        low = {"start": "car", "relation": "CapableOf", "end": "crash", "weight": 9.0}
        high = {"start": "cigarette", "relation": "UsedFor", "end": "smoking", "weight": 2.0}
        model = FakeEmbeddingModel()
        ranked = rank_sbert([low, high], "What is in the mouth?", ["mouth", "helmet"], model)

        self.assertEqual(ranked[0]["start"], "cigarette")
        self.assertAlmostEqual(ranked[0]["score"], 1.0)
        self.assertAlmostEqual(ranked[1]["score"], 0.0)
        self.assertEqual(model.input_texts[0], "What is in the mouth? mouth helmet")
        self.assertEqual(model.input_texts[2], "cigarette is used for smoking")
        self.assertTrue(model.kwargs["normalize_embeddings"])

    def test_exact_sql_candidates_then_semantic_ranking(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "test.sqlite"
            with sqlite3.connect(db) as conn:
                conn.execute("CREATE TABLE facts(start TEXT, relation TEXT, end TEXT, weight REAL)")
                conn.executemany("INSERT INTO facts VALUES (?, ?, ?, ?)", [
                    ("mouth", "AtLocation", "head", 7.0),
                    ("smoking", "UsedFor", "cigarette", 1.0),
                    ("unrelated", "Causes", "none", 10.0),
                ])
            model = FakeEmbeddingModel()
            ranked = fetch_facts(db, ["mouth", "smoking"], "What is in the mouth?", 2,
                                ranker="sbert", embedding_model=model)
            self.assertEqual(len(ranked), 2)
            self.assertEqual(ranked[0]["start"], "smoking")
            self.assertNotIn("unrelated", [fact["start"] for fact in ranked])

            old = fetch_facts(db, ["mouth", "smoking"], "What is in the mouth?", 2,
                              ranker="heuristic")
            self.assertEqual(len(old), 2)
            self.assertIn("score", old[0])


if __name__ == "__main__":
    unittest.main()
