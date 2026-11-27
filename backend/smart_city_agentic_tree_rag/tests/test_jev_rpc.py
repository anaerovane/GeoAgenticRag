import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from smart_city_agentic_tree_rag.agent.jev_rpc import (
    RemoteJEVModel, VLLMJEVModel, _safe_output_budget,
)


def response(value):
    return io.BytesIO(json.dumps(value).encode())


class JEVRemoteContractTests(unittest.TestCase):
    def test_same_prompt_schema_and_output_reach_the_decider(self):
        health = {'status': 'ok', 'protocol': 'jev-json-v1', 'model_id': 'frozen-qwen'}
        generated = '{"action":"COMPLETE"}'
        schema = {'type': 'object', 'properties': {'action': {'const': 'COMPLETE'}}}
        with patch('smart_city_agentic_tree_rag.agent.jev_rpc.urlopen',
                   side_effect=[response(health), response({'model_id': 'frozen-qwen', 'result': generated})]) as request:
            model = RemoteJEVModel('http://model-task:1234', 'private-token')
            self.assertEqual(model.generate_json('evidence', schema=schema, max_new_tokens=192), generated)
            wire = request.call_args.args[0]
            self.assertEqual(json.loads(wire.data), {'prompt': 'evidence', 'schema': schema, 'max_new_tokens': 192})
            self.assertEqual(wire.get_header('Authorization'), 'Bearer private-token')

    def test_model_identity_cannot_change_after_startup(self):
        with patch('smart_city_agentic_tree_rag.agent.jev_rpc.urlopen', side_effect=[
            response({'status': 'ok', 'protocol': 'jev-json-v1', 'model_id': 'A'}),
            response({'model_id': 'B', 'result': '{}'})]):
            model = RemoteJEVModel('http://model-task', 'secret')
            with self.assertRaisesRegex(RuntimeError, 'identity changed'):
                model.generate_json('evidence', schema={'type': 'object'})

    def test_remote_failure_propagates_without_local_substitution(self):
        with patch('smart_city_agentic_tree_rag.agent.jev_rpc.urlopen', side_effect=HTTPError('url', 500, 'model failure', {}, None)):
            with self.assertRaises(HTTPError):
                RemoteJEVModel('http://model-task', 'secret')

    def test_missing_auth_is_rejected_before_network_access(self):
        with patch('smart_city_agentic_tree_rag.agent.jev_rpc.urlopen') as request:
            with self.assertRaises(ValueError):
                RemoteJEVModel('http://model-task', '')
            request.assert_not_called()

    def test_vllm_preserves_requested_json_decision_budget(self):
        schema = {'type': 'object', 'properties': {'action': {'const': 'COMPLETE'}}}
        generated = '{"action":"COMPLETE"}'
        with patch('smart_city_agentic_tree_rag.agent.jev_rpc.urlopen', side_effect=[
            response({'data': [{'id': 'qwen-local'}]}),
            response({'model': 'qwen-local', 'choices': [{'text': generated}]}),
        ]) as request:
            model = VLLMJEVModel('vllm+http://vllm-task:8130')
            self.assertEqual(model.generate_json('branch evidence', schema=schema, max_new_tokens=192), generated)
            wire = request.call_args.args[0]
            self.assertEqual(wire.full_url, 'http://vllm-task:8130/v1/completions')
            self.assertEqual(json.loads(wire.data), {
                'model': 'qwen-local', 'prompt': 'branch evidence', 'max_tokens': 192,
                'temperature': 0, 'structured_outputs': {'json': schema},
            })

    def test_vllm_output_budget_stays_within_context_window(self):
        self.assertEqual(_safe_output_budget(7681, 192, 8192), 192)
        self.assertEqual(_safe_output_budget(8000, 192, 8192), 160)
        with self.assertRaisesRegex(ValueError, 'fewer than 64 tokens'):
            _safe_output_budget(8100, 192, 8192)


if __name__ == '__main__':
    unittest.main()
