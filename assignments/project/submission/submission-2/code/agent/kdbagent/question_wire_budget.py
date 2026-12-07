"""Request-local complete HTTP-body accounting, not a tokenizer/retention proof.

Only explicitly bound, exact OpenAI Chat serializers use this accounting path.
No request content, headers, credentials or provider error bodies are retained.
"""
from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json

import httpx2
from pydantic_ai.models import create_async_httpx2_client
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


class WireAccountingError(RuntimeError):
    """Application-owned failure; deliberately contains no transport payload."""


@asynccontextmanager
async def owned_model(model):
    """Preserve the factory model via public SDK cloning; close on this loop.

    The installed config factory has no injection parameter. Its exact Chat
    model/provider can be cloned using public fields and client.with_options,
    preserving credentials, URL, headers, retries, profile and model defaults.
    Entering the original model also closes its unused factory-owned client.
    SDK's public default client factory preserves proxies/TLS/environment and
    connect/pool timeout caps. Unsupported models are returned untouched.
    """
    if type(model) is not OpenAIChatModel or type(model.provider) is not OpenAIProvider:
        yield model
        return
    async with model:
        async with create_async_httpx2_client() as client:
            sdk = model.provider.client.with_options(http_client=client)
            bound = OpenAIChatModel(model.model_name,
                provider=OpenAIProvider(openai_client=sdk),
                profile=model.profile, settings=model.settings)
            with capture_model(bound, client):
                yield bound


@dataclass
class _Binding:
    capture: object
    run_id: str | None
    context_tokens: int = 32768
    attempts: list = field(default_factory=list)
    failure: str | None = None


_ACTIVE = ContextVar('question_wire_request', default=None)
_MODELS = {}  # Only live, explicitly owned registrations; never a last payload.


class _Capture:
    def __init__(self, model):
        self.model = model

    async def request(self, request):
        binding = _ACTIVE.get()
        if binding is None or binding.capture is not self:
            raise WireAccountingError('Unbound question HTTP request')
        raw = request.content
        estimate = (len(raw) + 2) // 3
        if estimate > binding.context_tokens * 3 // 4:
            from .ask import QuestionRunError
            raise QuestionRunError(
                f'Question request budget exceeded: estimated {estimate} tokens for {binding.context_tokens}-token context',
                reason='pre_context_budget', estimated_tokens=estimate,
                context_tokens=binding.context_tokens,
                threshold_tokens=binding.context_tokens * 3 // 4)
        attempt = {'length': len(raw), 'digest': hashlib.sha256(raw).hexdigest(),
                   'method': request.method, 'path': request.url.path,
                   'model': json.loads(raw).get('model'), 'status': None,
                   'identity': len(binding.attempts)}
        binding.attempts.append(attempt)
        request.extensions['question_wire_attempt'] = (binding, attempt)

    async def response(self, response):
        binding, attempt = response.request.extensions['question_wire_attempt']
        if binding is not _ACTIVE.get() or binding.capture is not self:
            raise WireAccountingError('Mismatched question HTTP response')
        attempt['status'] = response.status_code
        if response.status_code == 200:
            try:
                data = json.loads(await response.aread())
                usage = data['usage']
                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    value = usage[key]
                    if type(value) is not int or value < 0:
                        raise ValueError
                details = usage.get('prompt_tokens_details') or {}
                cached = details.get('cached_tokens', 0)
                if type(cached) is not int or not 0 <= cached <= usage['prompt_tokens']:
                    raise ValueError
                attempt['input_tokens'] = usage['prompt_tokens']
            except (ValueError, KeyError, TypeError, AttributeError):
                binding.failure = 'Invalid question provider usage'
                raise WireAccountingError(binding.failure) from None


@contextmanager
def capture_model(model, client):
    """Bind an explicitly owned public client to one exact supported model.

    Caller owns client closure on its request loop. Other models use full internal
    accounting; this never unwraps or monkeypatches third-party models/clients.
    """
    if type(model) is not OpenAIChatModel or type(model.provider) is not OpenAIProvider:
        yield None
        return
    capture = _Capture(model)
    _MODELS[id(model)] = capture
    client.event_hooks['request'].append(capture.request)
    client.event_hooks['response'].append(capture.response)
    try:
        yield capture
    finally:
        _MODELS.pop(id(model), None)
        client.event_hooks['request'].remove(capture.request)
        client.event_hooks['response'].remove(capture.response)


def has_bound_preflight(model, run_id):
    """True only inside the exact request whose installed hook enforces PRE."""
    binding = _ACTIVE.get()
    return (binding is not None and binding.capture.model is model
            and binding.run_id == run_id)


@contextmanager
def bind_request(model, run_id, *, context_tokens=32768):
    capture = _MODELS.get(id(model))
    binding = _Binding(capture, run_id, context_tokens) if capture else None
    token = _ACTIVE.set(binding)
    try:
        yield binding
    finally:
        _ACTIVE.reset(token)


def wire_estimate(model, run_id, response):
    binding = _ACTIVE.get()
    if binding is None or binding.capture.model is not model:
        return None
    if binding.run_id != run_id:
        raise WireAccountingError('Mismatched question run')
    successes = [a for a in binding.attempts if a['status'] == 200]
    if not binding.attempts:
        return None
    if len(successes) != 1 or len({a['digest'] for a in binding.attempts}) != 1:
        raise WireAccountingError('Ambiguous question wire attempts')
    expected_path = httpx2.URL(model.provider.base_url).path.rstrip('/') + '/chat/completions'
    if any(a['method'] != 'POST' or a['path'] != expected_path or a['model'] != model.model_name
           for a in binding.attempts):
        raise WireAccountingError('Mismatched question wire provenance')
    if binding.failure or successes[0].get('input_tokens') != response.usage.input_tokens:
        raise WireAccountingError('Mismatched question provider usage')
    return (successes[0]['length'] + 2) // 3
