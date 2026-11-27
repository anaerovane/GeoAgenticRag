import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from smart_city_agentic_tree_rag.tools.osm_category_evidence import _request_json


class MapRequestRetryTests(unittest.TestCase):
    def error(self, code, headers=None):
        return HTTPError("https://example.test/map", code, "test", headers or {}, io.BytesIO(b""))

    def test_502_then_success_preserves_post_and_reports_attempts(self):
        with patch("urllib.request.urlopen", side_effect=[
                self.error(502), self.error(503), io.BytesIO(b'{"elements": []}')]) as send, patch(
                "smart_city_agentic_tree_rag.tools.osm_category_evidence.time.sleep") as sleep:
            result = _request_json("https://example.test/map", b"data=same-query")
        self.assertEqual(send.call_count, 3)
        self.assertTrue(all(call.args[0].data == b"data=same-query" for call in send.call_args_list))
        self.assertEqual(result["_request_metadata"]["attempt_count"], 3)
        self.assertEqual(sleep.call_count, 2)

    def test_permanent_400_is_not_retried(self):
        with patch("urllib.request.urlopen", side_effect=self.error(400)) as send, patch(
                "smart_city_agentic_tree_rag.tools.osm_category_evidence.time.sleep") as sleep:
            with self.assertRaises(HTTPError):
                _request_json("https://example.test/map")
        self.assertEqual(send.call_count, 1)
        sleep.assert_not_called()

    def test_retries_stop_after_three_and_preserve_failure(self):
        with patch("urllib.request.urlopen", side_effect=[self.error(504) for _ in range(4)]) as send, patch(
                "smart_city_agentic_tree_rag.tools.osm_category_evidence.time.sleep"):
            with self.assertRaises(HTTPError) as caught:
                _request_json("https://example.test/map")
        self.assertEqual(send.call_count, 4)
        self.assertEqual(len(caught.exception.request_attempts), 4)

    def test_429_respects_retry_after(self):
        with patch("urllib.request.urlopen", side_effect=[
                self.error(429, {"Retry-After": "5"}), io.BytesIO(b'{"elements": []}')]), patch(
                "smart_city_agentic_tree_rag.tools.osm_category_evidence.time.sleep") as sleep:
            _request_json("https://example.test/map")
        sleep.assert_called_once_with(5.0)

    def test_timeout_is_retried_but_invalid_json_is_not(self):
        with patch("urllib.request.urlopen", side_effect=[
                TimeoutError("timed out"), io.BytesIO(b'{"elements": []}')]) as send, patch(
                "smart_city_agentic_tree_rag.tools.osm_category_evidence.time.sleep"):
            _request_json("https://example.test/map")
        self.assertEqual(send.call_count, 2)
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"invalid")) as send:
            with self.assertRaises(json.JSONDecodeError):
                _request_json("https://example.test/map")
        self.assertEqual(send.call_count, 1)
