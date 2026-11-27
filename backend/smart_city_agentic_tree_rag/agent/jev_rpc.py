"""Explicit remote transport for the same constrained JEV generation method."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen
import threading
import time


@lru_cache(maxsize=4)
def _load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, local_files_only=True, trust_remote_code=True)


def _safe_output_budget(prompt_tokens: int, requested: int, context_limit: int = 8192) -> int:
    # Leave room for tokenizer/template differences between this client and
    # the vLLM server. Never send a request whose input plus output exceeds
    # the configured model context.
    available = context_limit - prompt_tokens - 32
    if available < 64:
        raise ValueError(
            f"JEV prompt uses {prompt_tokens} tokens and leaves fewer than 64 tokens "
            f"for a decision in the {context_limit}-token context."
        )
    return min(requested, available)


class RemoteJEVModel:
    def __init__(self, endpoint: str, token: str, timeout: float = 1800):
        if not token:
            raise ValueError('Remote JEV requires CITY_JEV_RPC_TOKEN.')
        self.endpoint = endpoint.rstrip('/')
        self.token = token
        self.timeout = timeout
        health = self._request('/health')
        if health.get('status') != 'ok' or health.get('protocol') != 'jev-json-v1':
            raise RuntimeError('Remote JEV returned an incompatible health contract.')
        self.model_id = health['model_id']

    def _request(self, path, payload=None):
        request = Request(self.endpoint + path,
                          data=json.dumps(payload).encode('utf-8') if payload is not None else None,
                          headers={'Authorization': 'Bearer ' + self.token,
                                   'Content-Type': 'application/json'})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def generate_json(self, prompt, *, schema, max_new_tokens=192):
        response = self._request('/generate', {'prompt': prompt, 'schema': schema,
                                              'max_new_tokens': max_new_tokens})
        if response.get('model_id') != self.model_id:
            raise RuntimeError('Remote JEV model identity changed during an experiment.')
        return response['result']


class VLLMJEVModel:
    """JEV client for a vLLM OpenAI-compatible server with JSON-schema output."""
    def __init__(self, endpoint: str, timeout: float = 1800):
        from urllib.error import HTTPError
        self.endpoint = endpoint.removeprefix('vllm+').rstrip('/')
        self.timeout = timeout
        request = Request(self.endpoint + '/v1/models')
        try:
            with urlopen(request, timeout=timeout) as response:
                models = json.load(response).get('data', [])
        except (HTTPError, OSError, ValueError) as exc:
            raise RuntimeError(f'Cannot inspect vLLM JEV endpoint {self.endpoint}: {exc}') from exc
        if not models or not models[0].get('id'):
            raise RuntimeError('vLLM JEV endpoint returned no served model identity.')
        self.model_id = str(models[0]['id'])

    def generate_json(self, prompt, *, schema, max_new_tokens=192):
        output_budget = max_new_tokens
        if Path(self.model_id).exists():
            tokenizer = _load_tokenizer(self.model_id)
            prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            context_limit = int(os.getenv("CITY_JEV_RPC_MAX_CONTEXT_TOKENS", "8192"))
            output_budget = _safe_output_budget(prompt_tokens, max_new_tokens, context_limit)
        payload = {
            'model': self.model_id,
            'prompt': prompt,
            # Keep the requested decision budget, reduced when necessary to
            # fit the exact local tokenizer count inside vLLM's context window.
            'max_tokens': output_budget,
            'temperature': 0,
            'structured_outputs': {'json': schema},
        }
        request = Request(self.endpoint + '/v1/completions',
                          data=json.dumps(payload).encode('utf-8'),
                          headers={'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
        except Exception as exc:
            raise RuntimeError(f'vLLM structured JEV generation failed: {exc}') from exc
        if body.get('model') != self.model_id:
            raise RuntimeError('vLLM JEV model identity changed during an experiment.')
        choices = body.get('choices') or []
        if not choices or not isinstance(choices[0].get('text'), str):
            raise RuntimeError('vLLM JEV returned no completion text.')
        return choices[0]['text']


class TypeSafeJEVModel:
    """Adapt explicit constrained actions to TypeSafe Jev's typed Choice API."""
    _request_lock = threading.Lock()
    _last_request = 0.0
    _usage_lock = threading.Lock()
    usage = {'input_tokens': 0, 'output_tokens': 0, 'calls': 0}

    def __init__(self, endpoint: str, api_key: str, timeout: float = 1800):
        if not api_key:
            raise ValueError('TypeSafe Jev requires CITY_JEV_TYPESAFE_API_KEY.')
        self.endpoint = endpoint.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.model_id = os.getenv('CITY_JEV_TYPESAFE_MODEL', 'jev-latest')

    @staticmethod
    def _options(schema):
        if (isinstance(schema, dict) and schema.get('type') == 'object'
                and isinstance(schema.get('properties'), dict) and len(schema['properties']) == 1):
            key, prop = next(iter(schema['properties'].items()))
            if prop.get('type') == 'string' and isinstance(prop.get('enum'), list) and prop['enum']:
                return [({key: value}, f'{key}={value}') for value in prop['enum']]
        variants = schema.get('oneOf') if isinstance(schema, dict) else None
        if not isinstance(variants, list) or not variants:
            raise ValueError('TypeSafe adapter supports only explicit oneOf decision schemas.')
        options = []
        for variant in variants:
            props = variant.get('properties', {})
            action = props.get('action', {}).get('const')
            route = props.get('selected_route_id', {})
            routes = [route['const']] if 'const' in route else route.get('enum', [])
            child = props.get('children', {})
            child_values = ([[]] if child.get('maxItems') == 0 else
                            [[int(value)] for value in child.get('items', {}).get('enum', [])])
            for route_id in routes:
                for children in child_values:
                    decision = {'action': action, 'selected_route_id': route_id,
                                'children': children, 'node_patch': {},
                                'reason': 'Selected by Jev from the schema-permitted actions.'}
                    options.append((decision, f'Action={action}; route={route_id}; child_candidates={children}'))
        if not options:
            raise ValueError('Decision schema produced no permitted JEV choices.')
        if len(options) > 255:
            raise ValueError(f'TypeSafe Choice supports at most 255 options; schema yielded {len(options)}.')
        return options

    def generate_json(self, prompt, *, schema, max_new_tokens=192):
        options = self._options(schema)
        labels = [f'option_{i:03d}' for i in range(len(options))]
        payload = {'model': self.model_id, 'state': str(prompt), 'questions': {'decision': {
            'type': 'choice',
            'instructions': 'Choose the single action and route that best follows the supplied JEV decision policy and evidence. Select only a listed option.',
            'criteria': {label: options[i][1] for i, label in enumerate(labels)}}}}
        request = Request(self.endpoint + '/v1/systemone', data=json.dumps(payload).encode('utf-8'),
                          headers={'Authorization': 'Bearer ' + self.api_key,
                                   'Content-Type': 'application/json'})
        from urllib.error import HTTPError
        body = None
        for attempt in range(6):
            with self._request_lock:
                delay = max(0.0, 0.25 - (time.monotonic() - self._last_request))
                if delay:
                    time.sleep(delay)
                self._last_request = time.monotonic()
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = json.load(response)
                break
            except HTTPError as exc:
                if exc.code != 429 or attempt == 5:
                    raise RuntimeError(f'TypeSafe Jev request failed with HTTP {exc.code}.') from exc
                retry_after = exc.headers.get('Retry-After') if exc.headers else None
                try:
                    wait = float(retry_after) if retry_after else min(2 ** attempt, 30)
                except ValueError:
                    wait = min(2 ** attempt, 30)
                time.sleep(wait)
        if not isinstance(body, dict) or not isinstance(body.get('answers'), dict):
            raise RuntimeError('TypeSafe Jev returned an invalid typed-answer response.')
        selected = body['answers'].get('decision', {}).get('choice')
        if selected not in labels:
            raise RuntimeError('TypeSafe Jev selected an option outside the supplied criteria.')
        with self._usage_lock:
            usage = body.get('usage', {})
            self.usage['input_tokens'] += int(usage.get('input_tokens', 0) or 0)
            self.usage['output_tokens'] += int(usage.get('output_tokens', 0) or 0)
            self.usage['calls'] += 1
            usage_path = os.getenv('CITY_JEV_TYPESAFE_USAGE_PATH')
            if usage_path:
                target = Path(usage_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + '.partial')
                temporary.write_text(json.dumps(self.usage, indent=2) + '\n', encoding='utf-8')
                temporary.replace(target)
        return json.dumps(options[labels.index(selected)][0], ensure_ascii=False)


def remote_decider(endpoints: str):
    from .jev_tree_decider import JEVTreeDecider
    token = os.getenv('CITY_JEV_RPC_TOKEN', '')
    timeout = float(os.getenv('CITY_JEV_RPC_TIMEOUT_SECONDS', '1800'))
    models = [
        (TypeSafeJEVModel(endpoint.strip().removeprefix('typesafe+'),
                          os.getenv('CITY_JEV_TYPESAFE_API_KEY', ''), timeout)
         if endpoint.strip().startswith('typesafe+') else
         VLLMJEVModel(endpoint.strip(), timeout)
         if endpoint.strip().startswith('vllm+')
         else RemoteJEVModel(endpoint.strip(), token, timeout))
        for endpoint in endpoints.split(',') if endpoint.strip()
    ]
    if not models:
        raise ValueError('CITY_JEV_ENDPOINTS contains no endpoints.')
    identities = {model.model_id for model in models}
    if len(identities) != 1:
        raise ValueError('All distributed JEV replicas must use the same model.')
    return JEVTreeDecider(models)
