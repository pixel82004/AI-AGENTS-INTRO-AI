"""Fictional exposure regressions; no network, semantic entailment or real papers."""
import asyncio
import json
import sqlite3

import pytest
from pydantic_ai import models
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from kdb_tools.tools import ToolInputError

from kdbagent import ask
from test_starter import ctx, initialized, project, paper, MODEL
from test_question_agent import Lookup, retrieved_script


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def payload(index=0, supports=None):
    return {'answerable': True, 'claims': [{'text': 'Fictional device is blue.',
            'object': 'urn:one', 'evidence': [index], 'supports': supports or []}]}


def scripted_steps(steps, output):
    def respond(messages, info):
        n = sum(isinstance(p, ToolReturnPart) for m in messages for p in m.parts)
        if n < len(steps):
            name, args = steps[n]
            return ModelResponse(parts=[ToolCallPart(name, args)])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])
    return FunctionModel(respond)


@pytest.mark.parametrize('history', [False, True])
def test_reused_agent_and_deps_cannot_reuse_previous_invocation_exposure(history):
    deps = Lookup()
    agent = ask.make_agent(retrieved_script(payload()), retries=0)
    first = agent.run_sync('First fictional question', deps=deps)
    assert first.output.answerable
    # Same agent/model/deps; scripted model emits directly on subsequent requests.
    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync('Second fictional question', deps=deps,
                       message_history=first.all_messages() if history else None)


def test_parallel_requested_lookups_do_not_overlap_one_connection():
    import threading
    import time
    class SingleConnection(Lookup):
        lock = threading.Lock()
        def get_object(self, iri):
            if not self.lock.acquire(blocking=False):
                raise RuntimeError('Fictional connection is already busy')
            try:
                time.sleep(0.03)
                return super().get_object(iri)
            finally:
                self.lock.release()
    out = payload(supports=[{'object': 'urn:two', 'evidence': [0]}])
    run = ask.make_agent(retrieved_script(out), retries=0).run_sync('Fictional parallel lookups?', deps=SingleConnection())
    assert run.output.claims[0].supports


def test_concurrent_invocations_share_no_exposure():
    def respond(messages, info):
        user = [p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)][-1]
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        if user == 'retrieve' and not returns:
            return ModelResponse(parts=[ToolCallPart('get_object', {'iri': 'urn:one'})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload())])
    agent = ask.make_agent(FunctionModel(respond), retries=0)
    deps = Lookup()
    async def run():
        return await asyncio.gather(agent.run('retrieve', deps=deps), agent.run('guess', deps=deps),
                                    return_exceptions=True)
    first, second = asyncio.run(run())
    assert first.output.answerable
    assert isinstance(second, UnexpectedModelBehavior)


@pytest.mark.parametrize('index,accepted', [(0, False), (5, True), (6, True)])
def test_original_paginated_indexes_not_page_positions(index, accepted):
    class Seven(Lookup):
        def get_object(self, iri):
            return {'iri': iri, 'evidence': [{'quote': f'Fictional {i}'} for i in range(7)]}
    model = scripted_steps([('get_object', {'iri': 'urn:one', 'evidence_cursor': 5})], payload(index))
    agent = ask.make_agent(model, retries=0)
    if accepted:
        assert agent.run_sync('Fictional page?', deps=Seven()).output.claims[0].evidence == [index]
    else:
        with pytest.raises(UnexpectedModelBehavior):
            agent.run_sync('Fictional page?', deps=Seven())


@pytest.mark.parametrize('retrieve_support', [False, True])
def test_every_support_requires_its_own_exposed_iri_index(retrieve_support):
    out = payload(supports=[{'object': 'urn:two', 'evidence': [0]}])
    steps = [('get_object', {'iri': 'urn:one'})]
    if retrieve_support:
        steps.append(('get_object', {'iri': 'urn:two'}))
    agent = ask.make_agent(scripted_steps(steps, out), retries=0)
    if retrieve_support:
        assert agent.run_sync('Fictional synthesis?', deps=Lookup()).output.claims[0].supports
    else:
        with pytest.raises(UnexpectedModelBehavior):
            agent.run_sync('Fictional synthesis?', deps=Lookup())


@pytest.mark.parametrize('tool', ['search_rows', 'query_objects'])
@pytest.mark.parametrize('include_evidence', [False, True])
def test_page_tools_authorize_only_returned_evidence(ctx, tool, include_evidence):
    ctx.lake.con.execute('INSERT INTO models (iri,type,title,evidence) VALUES (?,?,?,?)',
                         ['urn:one', MODEL, 'Fictional', json.dumps([{'quote': 'Fictional blue.'}])])
    args = {'table': 'models'} if tool == 'search_rows' else {'class_iri': MODEL}
    args['include_evidence'] = include_evidence
    agent = ask.make_agent(scripted_steps([(tool, args)], payload()), retries=0)
    if include_evidence:
        assert ask.answer_run(agent, ctx, 'Fictional?').output.answerable
    else:
        with pytest.raises(UnexpectedModelBehavior):
            ask.answer_run(agent, ctx, 'Fictional?')


def test_unreturned_row_cannot_be_cited_from_an_evidence_page(ctx):
    for iri in ['urn:one', 'urn:two']:
        ctx.lake.con.execute('INSERT INTO models (iri,type,title,evidence) VALUES (?,?,?,?)',
                             [iri, MODEL, 'Fictional', json.dumps([{'quote': 'Fictional blue.'}])])
    out = payload()
    out['claims'][0]['object'] = 'urn:two'
    model = scripted_steps([('search_rows', {'table': 'models', 'include_evidence': True, 'limit': 1})], out)
    with pytest.raises(UnexpectedModelBehavior):
        ask.answer_run(ask.make_agent(model, retries=0), ctx, 'Fictional next page not fetched?')


def test_failed_tool_cannot_authorize_later_citation():
    class Failing(Lookup):
        calls = 0
        def get_object(self, iri):
            self.calls += 1
            if self.calls == 1:
                raise ToolInputError('Fictional lookup failure')
            return super().get_object(iri)
    # RetryPromptPart, rather than a tool return, is delivered to the second request.
    count = 0
    def respond(messages, info):
        nonlocal count
        count += 1
        if count == 1:
            return ModelResponse(parts=[ToolCallPart('get_object', {'iri': 'urn:one'})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload())])
    with pytest.raises(UnexpectedModelBehavior):
        ask.make_agent(FunctionModel(respond), retries=1).run_sync('Fictional failed lookup?', deps=Failing())
    assert count == 3


def test_retrieval_after_validation_retry_can_recover():
    count = 0
    def respond(messages, info):
        nonlocal count
        count += 1
        if count == 2:
            return ModelResponse(parts=[ToolCallPart('get_object', {'iri': 'urn:one'})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload())])
    run = ask.make_agent(FunctionModel(respond), retries=1).run_sync('Fictional recovery?', deps=Lookup())
    assert run.output.answerable and count == 3


def test_same_response_retrieval_is_not_yet_supplied_to_model():
    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart('get_object', {'iri': 'urn:one'}),
                                    ToolCallPart(info.output_tools[0].name, payload())])
    with pytest.raises(UnexpectedModelBehavior):
        ask.make_agent(FunctionModel(respond), retries=0).run_sync('Fictional simultaneous output?', deps=Lookup())


def test_failed_invocation_does_not_leak_exposure_to_next_run():
    count = 0
    def respond(messages, info):
        nonlocal count
        count += 1
        if count == 1:
            return ModelResponse(parts=[ToolCallPart('get_object', {'iri': 'urn:one'})])
        if count == 2:
            raise OSError('Fictional transport failure after evidence')
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload())])
    deps = Lookup()
    agent = ask.make_agent(FunctionModel(respond), retries=0)
    with pytest.raises(OSError):
        agent.run_sync('First fictional request', deps=deps)
    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync('Second fictional request', deps=deps)


def test_refusal_needs_no_retrieval():
    from test_starter import scripted
    run = ask.make_agent(scripted({'answerable': False})[0]).run_sync('Missing fictional information?', deps=Lookup())
    assert not run.output.answerable and run.output.note and run.usage.requests == 1


def test_history_legacy_schema_and_entries_remain_readable(tmp_path):
    from kdbagent.history import History, SCHEMA
    path = tmp_path / 'history.sqlite'
    with sqlite3.connect(path) as con:
        con.executescript(SCHEMA.split('CREATE TABLE IF NOT EXISTS run_operations')[0])
        con.execute('INSERT INTO question_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                    ['old', '2026-01-01', 'Fictional?', '{}', 'scripted', '{}', '[]', 'fixture-commit', 7, None, 1])
    history = History(path)
    assert history.entries()[0]['operations'] == {}
    history.update_operations('old', {'show': {'status': 'failed', 'error': 'DisplayError: show failed'}},
                               error='DisplayError: show failed')
    row = history.entries()[0]
    assert row['operations']['show']['status'] == 'failed'
    assert row['snapshot'] == 7 and row['commit'] == 'fixture-commit' and row['dirty']


@pytest.mark.parametrize('mode', ['readonly', 'failed_grounding'])
def test_actual_scripted_cli_preserves_lake_without_successful_save(ctx, paper, initialized, monkeypatch, capsys, mode):
    from kdb_tools import config
    from kdb_tools.actions.objects import UpsertObjects
    from kdb_tools.tools import KdbTools
    from kdbagent import cli, lake as KL
    from kdbagent.history import History
    from test_cli_features import cited_answer
    answer = cited_answer(ctx, paper)
    if mode == 'failed_grounding':
        row = KdbTools(ctx.root, ctx=ctx).get_object(answer.claims[0].object)
        row['evidence'][0]['bbox'] = [1, 1, 10, 10]
        UpsertObjects().submit(ctx, {'class_iri': MODEL, 'rows': [{'iri': row['iri'], 'evidence': row['evidence']}]})
    def state(context):
        tables = ['papers', 'models', 'datasets', 'trained_on', 'results', 'contested', 'computations', 'analyses', 'kdb.action_log']
        return (context.lake.snapshot(), {t: context.lake.con.execute('SELECT * FROM ' + t + ' ORDER BY ALL').fetchall() for t in tables},
                {str(p.relative_to(context.root)): p.read_bytes() for p in context.root.rglob('*') if p.is_file()})
    before = state(ctx)
    ctx.lake.close()
    monkeypatch.setattr(config, 'model_from', lambda cfg: retrieved_script(answer.model_dump()))
    args = ['--config', str(initialized / 'kdb.toml'), 'ask', 'Fictional CLI grounding?', '--json']
    if mode == 'failed_grounding':
        args.append('--save')
    assert cli.main(args) == (1 if mode == 'failed_grounding' else 0)
    capsys.readouterr()
    check = KL.open_context(initialized / 'kdb.toml', initialized / 'kdb')
    try:
        assert state(check) == before
    finally:
        check.lake.close()
    row = History(initialized / 'history.sqlite').entries()[0]
    assert row['answer'] == answer.model_dump() and row['usage']['requests'] == 2
    assert row['citations'] and row['conversation'] and row['snapshot'] == before[0]
    if mode == 'failed_grounding':
        assert row['operations']['save']['status'] == 'failed' and row['error'].startswith('AnalysisError:')
    else:
        assert row['operations'] == {} and row['error'] is None
