import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from smart_city_agentic_tree_rag.tools.source_point_history import SourcePointHistory, point_key


class SourcePointHistoryTests(unittest.TestCase):
    def record(self, name="Original Place"):
        return {"name": name, "lat": 40, "lon": -88, "source_sha256": "a"*64, "source_file": "any_points.csv"}

    def test_deleted_source_identity_retains_last_observed_tag_with_explicit_time_basis(self):
        row = self.record()
        history = [
            {"version": 1, "timestamp": "2020-01-01T00:00:00Z", "visible": True,
             "lat": 40, "lon": -88, "tags": {"name": row["name"], "amenity": "post_box"}},
            {"version": 2, "timestamp": "2021-01-01T00:00:00Z", "visible": False}]
        with tempfile.TemporaryDirectory() as directory:
            index = {"schema": "source_osm_identity_v1", "entries": {point_key(row): {
                "source_record": row, "objects": [{"id": 123, "history": history}]}}}
            (Path(directory)/"point_identity_index.json").write_text(json.dumps(index), encoding="utf-8")
            result = SourcePointHistory(directory).radius([(40,-88)], 100, [row], "2022-01-01T00:00:00Z")
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["categories"], ["post_box"])
        self.assertFalse(result["features"][0]["object_visible_at_cutoff"])
        self.assertEqual(result["features"][0]["version"], 1)
        self.assertIsNone(result["snapshot_timestamp"])

    def test_incomplete_identity_coverage_cannot_be_a_verified_set(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(SourcePointHistory, "_recover", return_value=[]):
            result = SourcePointHistory(directory).radius([(40,-88)], 100, [self.record()], "2022-01-01T00:00:00Z")
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["identified_source_count"], 0)
        self.assertEqual(len(result["unresolved_source_records"]), 1)

    def test_source_fingerprint_and_name_coordinates_are_required(self):
        row = self.record()
        other = {**row, "source_sha256": "b"*64}
        with tempfile.TemporaryDirectory() as directory, patch.object(SourcePointHistory, "_recover", return_value=[]):
            index = {"schema": "source_osm_identity_v1", "entries": {point_key(other): {
                "source_record": other, "objects": []}}}
            (Path(directory)/"point_identity_index.json").write_text(json.dumps(index), encoding="utf-8")
            result = SourcePointHistory(directory).radius([(40,-88)], 100, [row], "2022-01-01T00:00:00Z")
        self.assertEqual(result["status"], "incomplete")

    def test_future_or_other_named_versions_do_not_supply_a_category(self):
        row = self.record()
        history = [{"version": 1, "timestamp": "2024-01-01T00:00:00Z", "lat": 40, "lon": -88,
                    "tags": {"name": row["name"], "amenity": "cinema"}},
                   {"version": 2, "timestamp": "2020-01-01T00:00:00Z", "lat": 40, "lon": -88,
                    "tags": {"name": "Other Entity", "amenity": "cafe"}}]
        with tempfile.TemporaryDirectory() as directory:
            index = {"schema": "source_osm_identity_v1", "entries": {point_key(row): {
                "source_record": row, "objects": [{"id": 321, "history": history}]}}}
            (Path(directory)/"point_identity_index.json").write_text(json.dumps(index), encoding="utf-8")
            result = SourcePointHistory(directory).radius([(40,-88)], 100, [row], "2022-01-01T00:00:00Z")
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["categories"], [])
