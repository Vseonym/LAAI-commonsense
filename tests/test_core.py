import gzip
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data_loader
from conceptnet import fetch_facts, format_facts, lookup_forms
from prepare_conceptnet import build_database, english_label


class TestConceptNet(unittest.TestCase):
    def test_english_label(self):
        self.assertEqual(english_label("/c/en/ice_cube/n"), "ice cube")
        self.assertIsNone(english_label("/c/fr/glace/n"))

    def test_plural_fallback(self):
        self.assertIn("ice cube", lookup_forms("ice cubes"))

    def test_import_and_retrieve(self):
        def row(relation, start, end, weight=1.0):
            return "\t".join([
                "assertion-uri", f"/r/{relation}", f"/c/en/{start}",
                f"/c/en/{end}", json.dumps({"weight": weight}),
            ]) + "\n"

        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            source = folder / "conceptnet.csv.gz"
            database = folder / "conceptnet_en.sqlite"
            with gzip.open(source, "wt", encoding="utf-8") as file:
                file.write(row("UsedFor", "umbrella", "protection_from_rain", 3.0))
                file.write(row("IsA", "ice_cube", "frozen_water", 2.0))
                file.write(row("RelatedTo", "umbrella", "sky"))  # excluded relation
                file.write("x\t/r/IsA\t/c/fr/chat\t/c/en/animal\t{}\n")

            count = build_database(source, database)
            self.assertEqual(count, 2)
            with sqlite3.connect(database) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0], 2)

            facts = fetch_facts(database, ["umbrella", "ice cubes"], "Why use an umbrella in rain?", 5)
            self.assertEqual(len(facts), 2)
            readable = format_facts(facts)
            self.assertIn("umbrella --UsedFor--> protection from rain", readable)
            self.assertIn("ice cube --IsA--> frozen water", readable)


class TestDataset(unittest.TestCase):
    def test_load_validation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            annotations = folder / "data" / "aokvqa" / "nested"
            images = folder / "data" / "coco" / "val2017"
            annotations.mkdir(parents=True)
            images.mkdir(parents=True)
            (images / "000000000042.jpg").write_bytes(b"test")
            examples_json = [{
                "question_id": "example42", "image_id": 42,
                "question": "What is the object for?",
                "choices": ["A", "B", "C", "D"],
                "correct_choice_idx": 2,
                "rationales": ["Never send this to the model"],
            }]
            (annotations / "aokvqa_v1p0_val.json").write_text(
                json.dumps(examples_json), encoding="utf-8"
            )
            with patch.object(data_loader, "AOKVQA_DIR", annotations.parent), \
                    patch.object(data_loader, "COCO_IMAGES_DIR", images):
                records = data_loader.load_validation()

            self.assertEqual(records[0].correct_letter, "C")
            self.assertTrue(records[0].image_path.exists())
            self.assertNotIn("rationales", vars(records[0]))


if __name__ == "__main__":
    unittest.main()
