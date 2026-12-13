import unittest
from pathlib import Path
from vlm_reranker import diverse_shortlist, rerank_with_vlm


def make_fact(name, concept, score):
    return {
        "start": name, "relation": "UsedFor", "end": "something",
        "weight": 2.0, "score": score, "matched_concepts": [concept],
    }


class FakeVLM:
    def _image_json(self, image_path, prompt, system, schema):
        assert "Answer choices:" in prompt
        assert "Candidate ConceptNet assertions" in prompt
        return {"selected_ids": [2, 1, 1, 500, -1, 0]}


class RerankerTests(unittest.TestCase):
    def test_diversity(self):
        ranked = [make_fact(f"car_{i}", "car", 1 - i / 10) for i in range(6)]
        ranked += [make_fact("cigarette", "cigarette", 0.05)]
        shortlist = diverse_shortlist(ranked, ["car", "cigarette"], limit=4, per_concept=2)
        self.assertEqual(len(shortlist), 4)
        self.assertIn("cigarette", [x["start"] for x in shortlist])

    def test_vlm_selection_valid_ids_only(self):
        facts = [make_fact(x, "x", .2) for x in ["a", "b", "c"]]
        chosen = rerank_with_vlm(FakeVLM(), Path("mock.jpg"), "Question?",
                                 ["a", "b", "c", "d"], facts, 2)
        self.assertEqual([x["start"] for x in chosen], ["c", "b"])
        self.assertEqual([x["vlm_rank"] for x in chosen], [1, 2])
        self.assertEqual(chosen[0]["score"], 0.2)


if __name__ == "__main__":
    unittest.main()
