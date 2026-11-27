import tempfile
import unittest
from pathlib import Path
from smart_city_agentic_tree_rag.tools.point_sources import load_point_records


class PointSourceTests(unittest.TestCase):
    def test_arbitrary_csv_and_tsv_names_preserve_record_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "places.csv"
            tsv = Path(directory) / "other.tsv"
            csv.write_text("Title,Latitude,Longitude\nExample,40,-88\n", encoding="utf-8")
            tsv.write_text("Label\tLat\tLng\nOther\t41\t-87\n", encoding="utf-8")
            records = load_point_records([{"path": str(csv)}, {"path": str(tsv)}])
            self.assertEqual([r["name"] for r in records], ["Example", "Other"])
            self.assertTrue(all(len(r["source_sha256"]) == 64 for r in records))

    def test_category_vocabulary_is_not_a_point_layer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "categories.csv"
            path.write_text("amenity\ncafe\n", encoding="utf-8")
            self.assertEqual(load_point_records([{"path": str(path)}]), [])
