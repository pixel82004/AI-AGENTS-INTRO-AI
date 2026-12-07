"""Complete-wire regressions. All HTTP responses/usage are SCRIPTED, never live evidence."""
import asyncio
import hashlib
import json
import socket
from types import SimpleNamespace

import httpx2
import pytest
from kdb_tools import config
from pydantic_ai import models
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from kdbagent import ask


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', True)
    def blocked(*a, **kw):
        raise AssertionError('No sockets/DNS allowed in scripted wire tests')
    # Windows event-loop self-pipe uses socketpair/connect internally.
    # Provider paths are MockTransport-only; forbid DNS and network helpers.
    for obj, name in [(socket, 'create_connection'), (socket, 'getaddrinfo')]: 
        monkeypatch.setattr(obj, name, blocked)


def completion(body, name='final_result', args=None, usage=1745, identity='SCRIPTED-response'):
    return {'id': identity, 'object': 'chat.completion', 'created': 1767225600,
            'model': body['model'], 'choices': [{'index': 0, 'finish_reason': 'tool_calls',
            'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'SCRIPTED-call', 'type': 'function', 'function': {'name': name,
                'arguments': json.dumps(args if args is not None else {'answerable': False, 'note': 'SCRIPTED missing evidence.'})}}]}}],
            'usage': {'prompt_tokens': usage, 'completion_tokens': 41, 'total_tokens': usage + 41,
                      'prompt_tokens_details': {'cached_tokens': min(1624, max(0, usage))}}}


def test_scripted_1745_complete_wire_continuation_not_internal_false_alarm():
    """Tracer 1: real Agent/SDK + full bodies; 1745 is deliberately scripted usage."""
    bodies = []
    async def transport(request):
        body = json.loads(request.content)
        bodies.append(request.content)
        return httpx2.Response(200, json=completion(body, **(
            {'name': 'search_rows', 'args': {'text': 'VioletBot'}} if len(bodies) == 1 else {})))
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(transport), trust_env=False) as client:
            model = OpenAIChatModel('SCRIPTED-fixture', provider=OpenAIProvider(
                base_url='https://offline.invalid/v1', api_key='SCRIPTED-not-a-secret', http_client=client))
            from kdbagent.question_wire_budget import capture_model
            with capture_model(model, client):
                return await ask.make_agent(model, {'timeout': 30, 'openai_reasoning_effort': 'none'}).run(
                    "What color is VioletBot's shell according to the database?",
                    deps=SimpleNamespace(question_context=32768), model_settings={'max_tokens': 512})
    result = asyncio.run(run())
    assert result.output.answerable is False
    assert len(bodies) == 2 and result.usage.requests == 2
    assert (len(bodies[1]) + 2) // 3 < 4096
    body = json.loads(bodies[1])
    assert {t['function']['name'] for t in body['tools']} == {
        'list_classes', 'query_objects', 'get_object', 'search_rows', 'final_result'}
    assert 'table' in str(body['messages'][-1])  # real validation feedback


def run_scripted(handler, *, capture=True, question='FICTIONAL?', context=32768, settings=None, model_type=OpenAIChatModel):
    from kdbagent.question_wire_budget import capture_model
    from contextlib import nullcontext
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), trust_env=False) as client:
            model = model_type('SCRIPTED-fixture', provider=OpenAIProvider(
                base_url='https://offline.invalid/v1', api_key='SCRIPTED-not-a-secret', http_client=client))
            with capture_model(model, client) if capture else nullcontext():
                return await ask.make_agent(model, settings).run(question,
                    deps=SimpleNamespace(question_context=context))
    return asyncio.run(run())


@pytest.mark.parametrize('invalid', [None, -1, True, '1745', 1.5])
def test_invalid_raw_usage_cannot_be_coerced_or_treated_as_short_wire(invalid):
    async def handler(request):
        response = completion(json.loads(request.content))
        response['usage']['prompt_tokens'] = invalid
        return httpx2.Response(200, json=response)
    with pytest.raises(ask.QuestionRunError, match='usage'):
        run_scripted(handler)


def test_missing_usage_cannot_be_treated_as_zero_on_short_wire():
    async def handler(request):
        response = completion(json.loads(request.content))
        response.pop('usage')
        return httpx2.Response(200, json=response)
    with pytest.raises(ask.QuestionRunError, match='usage'):
        run_scripted(handler)


@pytest.mark.parametrize('capture,model_type', [(False, OpenAIChatModel), (True, type('UnknownChat', (OpenAIChatModel,), {}))])
def test_unbound_or_unknown_model_keeps_full_internal_guard(capture, model_type):
    count = 0
    async def handler(request):
        nonlocal count
        count += 1
        return httpx2.Response(200, json=completion(json.loads(request.content), **(
            {'name': 'search_rows', 'args': {'text': 'VioletBot'}} if count == 1 else {})))
    with pytest.raises(ask.QuestionRunError, match='truncation'):
        run_scripted(handler, capture=capture, model_type=model_type)
    assert count == 2


def test_original_preflight_still_blocks_large_input_before_http():
    async def handler(request):
        pytest.fail('PRE guard must reject before HTTP')
    with pytest.raises(ask.QuestionRunError, match='request budget'):
        run_scripted(handler, question='FICTIONAL ' * 10000, context=8192)


def test_post_low_usage_large_wire_still_fails_and_short_wire_minimum_is_explicit():
    async def handler(request):
        return httpx2.Response(200, json=completion(json.loads(request.content), usage=1))
    with pytest.raises(ask.QuestionRunError, match='truncation'):
        run_scripted(handler, question='FICTIONAL ' * 1600)
    # Existing >=4096 limitation is intentionally NOT "fixed" by this change.
    assert not run_scripted(handler).output.answerable
