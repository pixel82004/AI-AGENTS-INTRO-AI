"""Bounded ingestion options, exercised only on generated fictional PDFs."""
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import ingest
from test_starter import ctx, initialized, paper, project


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from pydantic_ai import models
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def test_explicit_extraction_budgets_reach_the_real_agent(paper, monkeypatch):
    seen = []
    def respond(messages, info):
        seen.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    agent = ingest.make_agent(FunctionModel(respond), settings={'max_tokens': 256, 'timeout': 60})
    from pydantic_ai import Agent
    original = Agent.run_sync
    calls = []
    def observed(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Agent, 'run_sync', observed)
    output = ingest.extract(agent, paper, [1], 'Fictional fixture', context=65536,
                            request_output_tokens=8192, cumulative_output_tokens=24576,
                            timeout_seconds=180)
    assert output.facts == []
    assert seen[0]['max_tokens'] == 8192
    assert seen[0]['timeout'] == 180
    assert calls[0]['timeout'] == 180
    limits = calls[0]['usage_limits']
    assert (limits.request_limit, limits.tool_calls_limit, limits.output_tokens_limit) == (12, 24, 24576)
    assert len(calls[0]['capabilities']) == 1
    # Per-run overrides must not mutate the reusable agent configuration.
    assert agent.model_settings == {'max_tokens': 256, 'timeout': 60}


@pytest.mark.parametrize('option, maximum', [
    ('request_output_tokens', 32768), ('cumulative_output_tokens', 262144),
    ('timeout_seconds', 600),
])
@pytest.mark.parametrize('bad', [0, -1, True, 1.5, '180', 'above_maximum'])
def test_extract_rejects_invalid_options_before_model_request(paper, option, maximum, bad):
    from kdbagent.ingest_budget import IngestBudgetError
    calls = []
    def respond(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    value = maximum + 1 if bad == 'above_maximum' else bad
    with pytest.raises(IngestBudgetError, match=option):
        ingest.extract(ingest.make_agent(FunctionModel(respond)), paper, [1], 'Fictional fixture',
                       **{option: value})
    assert not calls


def test_extract_rejects_inconsistent_output_budgets(paper):
    from kdbagent.ingest_budget import IngestBudgetError
    from test_starter import scripted
    agent = ingest.make_agent(scripted({'facts': []})[0])
    with pytest.raises(IngestBudgetError, match='cumulative_output_tokens'):
        ingest.extract(agent, paper, [1], 'Fictional fixture',
                       request_output_tokens=8192, cumulative_output_tokens=4096)
    with pytest.raises(IngestBudgetError, match='context'):
        ingest.extract(agent, paper, [1], 'Fictional fixture', context=32768,
                       request_output_tokens=16384, cumulative_output_tokens=24576)


@pytest.mark.parametrize('pages, expected', [(1, [[1], [2], [3], [4]]), (3, [[1, 2, 3], [4]])])
def test_ingest_public_options_drive_real_chunk_extraction(ctx, monkeypatch, pages, expected):
    from fpdf import FPDF
    pdf = ctx.root / 'papers/9901.00009.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional options study')
    doc.set_subject('arXiv:9901.00009v1')
    for number in range(1, 5):
        doc.add_page()
        doc.set_font('Helvetica', size=10)
        doc.text(60, 90, f'Fictional page {number}.')
    doc.output(str(pdf))
    original_bytes = pdf.read_bytes()
    batches = []
    sent = []
    original = ingest.extract
    def observed(agent, pdf, chunk_pages, prompt, **kwargs):
        batches.append(chunk_pages)
        assert kwargs == {'context': 65536, 'request_output_tokens': 8192,
                          'cumulative_output_tokens': 24576, 'timeout_seconds': 180}
        return original(agent, pdf, chunk_pages, prompt, **kwargs)
    monkeypatch.setattr(ingest, 'extract', observed)
    def respond(messages, info):
        sent.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    agent = ingest.make_agent(FunctionModel(respond),
                              settings={'extra_body': {'reasoning': {'enabled': False}}})
    done = ingest.ingest(ctx, pdf, agent, 65536, pages_per_chunk=pages,
                         request_output_tokens=8192, cumulative_output_tokens=24576,
                         timeout_seconds=180)
    assert batches == expected
    assert len(sent) == len(expected)
    assert all(settings['max_tokens'] == 8192 for settings in sent)
    assert all(settings['extra_body'] == {'reasoning': {'enabled': False}} for settings in sent)
    assert len(done.rows) == 1 and not done.checked.errors
    assert pdf.read_bytes() == original_bytes


@pytest.mark.parametrize('option, value', [
    ('pages_per_chunk', 0), ('pages_per_chunk', True), ('pages_per_chunk', 1.5),
    ('pages_per_chunk', '1'), ('pages_per_chunk', 101), ('pages_per_chunk', None),
    ('request_output_tokens', 0), ('cumulative_output_tokens', 262145),
    ('timeout_seconds', 601), ('context', False),
])
def test_ingest_rejects_bad_options_before_registering_media(option, value):
    from kdbagent.ingest_budget import IngestBudgetError
    options = {'context': 65536, option: value}
    with pytest.raises(IngestBudgetError, match=option):
        ingest.ingest(None, Path('nonexistent-fictional.pdf'), None, **options)


@pytest.mark.parametrize('mode', ['requests', 'tool_calls', 'output'])
def test_explicit_budgets_still_enforce_usage_limits(paper, mode):
    from pydantic_ai.usage import RequestUsage
    from kdbagent.ingest_budget import IngestBudgetError
    calls = []
    def respond(messages, info):
        calls.append(messages)
        if mode == 'output':
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})],
                                 usage=RequestUsage(input_tokens=10, output_tokens=25000))
        return ModelResponse(parts=[ToolCallPart('ping', {}) for _ in range(25 if mode == 'tool_calls' else 1)])
    agent = ingest.make_agent(FunctionModel(respond))
    @agent.tool_plain
    def ping() -> str:
        """Return a fictional tool result."""
        return 'ok'
    with pytest.raises(IngestBudgetError, match='budget|limit'):
        ingest.extract(agent, paper, [1], 'Fictional fixture', context=65536,
                       request_output_tokens=8192, cumulative_output_tokens=24576, timeout_seconds=180)
    assert 1 <= len(calls) <= 12


def test_output_tokens_accumulate_across_requests(paper):
    from pydantic_ai.usage import RequestUsage
    from kdbagent.ingest_budget import IngestBudgetError
    calls = []
    def respond(messages, info):
        calls.append(messages)
        parts = [ToolCallPart('ping', {})] if len(calls) == 1 else [
            ToolCallPart(info.output_tools[0].name, {'facts': []})]
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=10, output_tokens=100))
    agent = ingest.make_agent(FunctionModel(respond))
    @agent.tool_plain
    def ping() -> str:
        """Return a fictional tool result."""
        return 'ok'
    with pytest.raises(IngestBudgetError, match='output_tokens_limit'):
        ingest.extract(agent, paper, [1], 'Fictional fixture', request_output_tokens=128,
                       cumulative_output_tokens=150)
    assert len(calls) == 2


def test_explicit_timeout_cancels_a_real_scripted_run(paper):
    import asyncio
    from kdbagent.ingest_budget import IngestBudgetError
    async def respond(messages, info):
        await asyncio.sleep(2)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    with pytest.raises(IngestBudgetError, match='timeout'):
        ingest.extract(ingest.make_agent(FunctionModel(function=respond)), paper, [1],
                       'Fictional fixture', timeout_seconds=1)


@pytest.mark.parametrize('settings, expected', [({}, 2048), ({'max_tokens': 256}, 256),
                                                 ({'max_tokens': 99999}, 2048)])
def test_omitted_options_preserve_legacy_limits(paper, monkeypatch, settings, expected):
    from pydantic_ai import Agent
    from test_starter import scripted
    original = Agent.run_sync
    calls = []
    def observed(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Agent, 'run_sync', observed)
    output = ingest.extract(ingest.make_agent(scripted({'facts': []})[0], settings=settings),
                            paper, [1], 'Fictional fixture')
    assert output.facts == []
    assert calls[0]['model_settings']['max_tokens'] == expected
    assert 'timeout' not in calls[0]['model_settings']
    assert calls[0]['timeout'] == 120
    limits = calls[0]['usage_limits']
    assert (limits.request_limit, limits.tool_calls_limit, limits.output_tokens_limit) == (12, 24, 8192)


def test_maximum_explicit_budgets_are_accepted(paper):
    sent = []
    def respond(messages, info):
        sent.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    ingest.extract(ingest.make_agent(FunctionModel(respond)), paper, [1], 'Fictional fixture',
                   context=131072, request_output_tokens=32768,
                   cumulative_output_tokens=262144, timeout_seconds=600)
    assert sent[0]['max_tokens'] == 32768 and sent[0]['timeout'] == 600


def test_explicit_budgets_do_not_disable_full_request_guard(paper):
    from kdbagent.ingest_budget import IngestBudgetError
    calls = []
    def respond(messages, info):
        calls.append(messages)
        raise AssertionError('oversized request must never reach the model')
    with pytest.raises(IngestBudgetError, match='request budget'):
        ingest.extract(ingest.make_agent(FunctionModel(respond)), paper, [1], 'fictional ' * 20000,
                       context=65536, request_output_tokens=8192,
                       cumulative_output_tokens=24576, timeout_seconds=180)
    assert not calls


def test_explicit_budgets_do_not_disable_evidence_validation(paper):
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from test_starter import scripted
    agent = ingest.make_agent(scripted({'facts': [{'entity': 'InventedBot', 'kind': 'model',
        'sentence': 'Unsupported.', 'quote': 'This sentence does not exist.', 'page': 1}]})[0])
    with pytest.raises(UnexpectedModelBehavior, match='retries'):
        ingest.extract(agent, paper, [1], 'Fictional fixture', context=65536,
                       request_output_tokens=8192, cumulative_output_tokens=24576, timeout_seconds=180)
