"""Configured ask CLI tracer: fictional HTTP only; no model/server/lake access.

The real config factory, Agent, request budgets, output validation, answer_run,
CLI error handling and SQLite history run unchanged. Only the external lake and
HTTP transport boundaries are isolated. 1745 is SCRIPTED usage, not telemetry.
"""
import asyncio
import hashlib
import json
import socket
from types import SimpleNamespace

import httpx2
import pytest
from pydantic_ai import models

from kdbagent import cli
from kdbagent.history import History
from kdbagent import question_wire_budget as wire


def test_configured_ask_owns_bound_complete_wire_client(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'fictional-kdb'
    root.mkdir()
    toml = tmp_path / 'kdb.toml'
    toml.write_text('base_url = "https://offline.invalid/v1"\n'
                    'model = "SCRIPTED-fixture"\ncontext = 32768\n'
                    'reasoning_effort = "none"\n', encoding='utf-8')
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', True)
    clients, attempts, closures, guard_errors = [], [], [], []
    original_post = cli.ask._RequestBudget.after_model_request

    async def observe_post(self, ctx, *, request_context, response):
        try:
            return await original_post(self, ctx, request_context=request_context, response=response)
        except cli.ask.QuestionRunError as error:
            # Only this application's fictional-fixture guard message, not an
            # arbitrary SDK/provider error body. Do not change its return/raise.
            guard_errors.append(str(error))
            raise

    monkeypatch.setattr(cli.ask._RequestBudget, 'after_model_request', observe_post)

    def blocked(*args, **kwargs):
        raise AssertionError('No network/DNS permitted in configured CLI tracer')

    monkeypatch.setattr(socket, 'getaddrinfo', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, 'handle_async_request', blocked)

    async def handle(request):
        assert len(attempts) < 2, 'Unexpected extra HTTP attempt'
        assert request.url.host == 'offline.invalid'
        assert request.url.path == '/v1/chat/completions'
        body = json.loads(request.content)
        assert body['model'] == 'SCRIPTED-fixture'
        assert body['reasoning_effort'] == 'none'
        assert body['max_completion_tokens'] == 2048
        assert {t['function']['name'] for t in body['tools']} == {
            'list_classes', 'query_objects', 'get_object', 'search_rows', 'final_result'}
        binding = wire._ACTIVE.get()
        pair = request.extensions.get('question_wire_attempt')
        bound = (binding is not None and pair is not None and pair[0] is binding
                 and pair[1]['digest'] == hashlib.sha256(request.content).hexdigest()
                 and pair[1]['length'] == len(request.content))
        attempts.append({'bound': bound, 'loop': id(asyncio.get_running_loop()),
                         'estimate': (len(request.content) + 2) // 3})
        if len(attempts) == 1:
            # Missing required table creates genuine SDK validation feedback,
            # without executing a lake tool or authorizing any evidence.
            name, arguments = 'search_rows', {'text': 'VioletBot'}
        else:
            assert 'table' in str(body['messages'][-1])
            name, arguments = 'final_result', {
                'answerable': False, 'claims': [], 'note': 'SCRIPTED missing evidence.'}
        return httpx2.Response(200, json={
            'id': 'SCRIPTED-response', 'object': 'chat.completion', 'created': 1767225600,
            'model': body['model'], 'choices': [{'index': 0, 'finish_reason': 'tool_calls',
            'message': {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'SCRIPTED-call', 'type': 'function', 'function': {
                    'name': name, 'arguments': json.dumps(arguments)}}]}}],
            'usage': {'prompt_tokens': 1745, 'completion_tokens': 41, 'total_tokens': 1786,
                      'prompt_tokens_details': {'cached_tokens': 1624}}})

    original_init = httpx2.AsyncClient.__init__
    original_close = httpx2.AsyncClient.aclose
    original_exit = httpx2.AsyncClient.__aexit__

    def offline_init(self, *args, **kwargs):
        # Preserve the real configured factory and public-client construction;
        # replace only transport/environment networking for this fixture.
        kwargs.update(transport=httpx2.MockTransport(handle), trust_env=False,
                      proxy=None, mounts={})
        original_init(self, *args, **kwargs)
        clients.append(self)

    async def observed_close(self):
        closures.append((self, id(asyncio.get_running_loop())))
        await original_close(self)

    async def observed_exit(self, *args):
        closures.append((self, id(asyncio.get_running_loop())))
        return await original_exit(self, *args)

    monkeypatch.setattr(httpx2.AsyncClient, '__init__', offline_init)
    monkeypatch.setattr(httpx2.AsyncClient, 'aclose', observed_close)
    monkeypatch.setattr(httpx2.AsyncClient, '__aexit__', observed_exit)
    lake_closed = []
    ctx = SimpleNamespace(root=root, lake=SimpleNamespace(
        snapshot=lambda: 18, close=lambda: lake_closed.append(True)))
    monkeypatch.setattr(cli.KL, 'open_context', lambda *args, **kwargs: ctx)
    monkeypatch.setattr(cli, 'git_state', lambda root: (None, False))

    code = cli.main(['--config', str(toml), '--kdb', str(root), 'ask',
                     "What color is VioletBot's shell according to the database?", '--json'])
    captured = capsys.readouterr()
    rows = History(tmp_path / 'history.sqlite').entries()
    # Evaluate the whole seam so RED distinguishes missing registration, leaked
    # client, and operational failure; no assertion or production guard is waived.
    observed = {
        'exit': code,
        'guard_errors': guard_errors,
        'two_complete_requests': len(attempts) == 2 and all(a['estimate'] < 4096 for a in attempts),
        'bound_on_every_request': len(attempts) == 2 and all(a['bound'] for a in attempts),
        'owned_clients_closed': 1 <= len(clients) <= 2 and all(c.is_closed for c in clients),
        'closed_on_request_loop': len(closures) == len(clients) and len(attempts) == 2
            and all(a['loop'] == loop for a in attempts for _, loop in closures),
        'lake_closed': lake_closed == [True],
    }
    assert observed == dict(exit=0, guard_errors=[], two_complete_requests=True, bound_on_every_request=True,
                           owned_clients_closed=True, closed_on_request_loop=True, lake_closed=True), {
                               'clients': [id(c) for c in clients],
                               'closures': [(id(c), loop) for c, loop in closures], 'attempts': attempts}
    output = json.loads(captured.out)
    assert not captured.err
    assert output['answer'] == {'answerable': False, 'claims': [], 'note': 'SCRIPTED missing evidence.'}
    assert output['citations'] == [] and output['saved_analysis'] is None
    assert len(rows) == 1 and rows[0]['id'] == output['history_id']
    assert rows[0]['error'] is None and rows[0]['usage']['requests'] == 2
    assert rows[0]['usage']['input_tokens'] == 3490
    assert rows[0]['answer'] == output['answer'] and rows[0]['citations'] == []
    assert wire._ACTIVE.get() is None and not wire._MODELS
    assert all(not isinstance(getattr(hook, '__self__', None), wire._Capture)
               for client in clients for hooks in client.event_hooks.values() for hook in hooks)


@pytest.mark.parametrize('field,value', [('method', 'GET'), ('path', '/v1/embeddings'), ('model', 'OTHER')])
def test_capture_rejects_mismatched_request_provenance(field, value, monkeypatch):
    from test_wire_budget import completion, run_scripted
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', True)

    async def handler(request):
        request.extensions['question_wire_attempt'][1][field] = value
        return httpx2.Response(200, json=completion(json.loads(request.content)))

    with pytest.raises(cli.ask.QuestionRunError, match='wire provenance'):
        run_scripted(handler)


@pytest.mark.parametrize('native_output', [False, True])
def test_configured_http_answer_retrieves_cites_shows_saves_and_reopens(tmp_path, monkeypatch, capsys, native_output):
    from fpdf import FPDF
    from kdbagent import ingest
    from kdb_tools import ground, validate
    from test_wire_budget import completion
    from PIL import Image
    root = tmp_path / 'kdb'
    toml = tmp_path / 'kdb.toml'
    toml.write_text('base_url="https://offline.invalid/v1"\nmodel="SCRIPTED-fixture"\ncontext=32768\n')
    cli.KL.init(toml, root, 'wire-fiction')
    pdf = root / 'papers/9901.00009v1.pdf'
    pdf.parent.mkdir(exist_ok=True)
    quote = 'VioletBot is a fictional robot model with a violet shell.'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Violet Robot Study')
    doc.set_subject('arXiv:9901.00009v1')
    doc.add_page(); doc.set_font('Helvetica', size=12)
    for i, text in enumerate(('Fictional Violet Robot Study', 'arXiv:9901.00009v1', quote)):
        doc.text(50, 80 + 30*i, text)
    doc.output(str(pdf))
    ctx = cli.KL.open_context(toml, root)
    try:
        paper = ingest.register(ctx, pdf, origin='generated fiction')
        ingest.write_rows(ctx, paper, [ingest.Fact(kind='model', entity='VioletBot', sentence=quote, quote=quote, page=1)])
        iri = ctx.lake.con.execute('SELECT iri FROM models').fetchone()[0]
    finally:
        ctx.lake.close()
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', True)
    calls = []
    async def handler(request):
        assert request.extensions.get('question_wire_attempt'), 'CLI must bind actual HTTP hooks'
        body = json.loads(request.content)
        tools = {t['function']['name'] for t in body['tools']}
        assert body['max_completion_tokens'] == 2048
        if native_output:
            assert tools == {'list_classes', 'query_objects', 'get_object', 'search_rows'}
            assert body['response_format']['type'] == 'json_schema'
            schema = body['response_format']['json_schema']['schema']
            assert {'answerable', 'claims', 'note'} <= schema['properties'].keys()
            assert {'object', 'evidence', 'supports', 'text'} <= schema['$defs']['Claim']['properties'].keys()
        else:
            assert tools == {'list_classes', 'query_objects', 'get_object', 'search_rows', 'final_result'}
            assert 'response_format' not in body
        calls.append(True)
        if len(calls) == 1:
            name, args = 'search_rows', {'table': 'models', 'text': 'VioletBot', 'include_evidence': True}
        else:
            assert len(calls) == 2
            # The full, actual successful retrieval return must reach the next
            # model request before the scripted citation can be accepted.
            results = [m for m in body['messages'] if m['role'] == 'tool']
            assert len(results) == 1 and quote in results[0]['content'] and iri in results[0]['content']
            name, args = 'final_result', {'answerable': True, 'claims': [
                {'text': 'VioletBot has a violet shell.', 'object': iri, 'evidence': [0]}], 'note': ''}
        response = completion(body, name=name, args=args)
        if native_output and len(calls) == 2:
            response['choices'][0].update(finish_reason='stop', message={
                'role': 'assistant', 'content': json.dumps(args)})
        return httpx2.Response(200, json=response)
    original = httpx2.AsyncClient.__init__
    clients = []
    def offline_init(self, *args, **kwargs):
        kwargs.update(transport=httpx2.MockTransport(handler), trust_env=False, proxy=None, mounts={})
        original(self, *args, **kwargs); clients.append(self)
    monkeypatch.setattr(httpx2.AsyncClient, '__init__', offline_init)
    capsys.readouterr()
    assert cli.main(['--config', str(toml), '--kdb', str(root), 'ask',
                     "What color is VioletBot's shell?", '--show', '--save', '--json']
                    + (['--native-output'] if native_output else [])) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(calls) == 2 and all(c.is_closed for c in clients)
    assert out['answer']['answerable'] is True
    assert out['citations'][0]['object'] == iri and out['citations'][0]['evidence_index'] == 0
    assert out['citations'][0]['quote'] == quote and out['citations'][0]['page'] == 1
    assert out['images'] and all(Image.open(p).format == 'PNG' for p in out['images'])
    rows = History(tmp_path / 'history.sqlite').entries()
    assert len(rows) == 1 and rows[0]['error'] is None and rows[0]['usage']['requests'] == 2
    assert rows[0]['answer'] == out['answer'] and rows[0]['citations'] == out['citations']
    assert rows[0]['operations'] == {k: {'status': 'succeeded', 'error': None} for k in ('show', 'save')}
    ctx = cli.KL.open_context(toml, root)
    try:
        assert ctx.lake.con.execute('SELECT iri FROM analyses').fetchall() == [(out['saved_analysis'],)]
        assert not validate.validate(root, lake=ctx.lake).findings
        assert not ground.ground(root, lake=ctx.lake, store=ctx.store).findings
    finally:
        ctx.lake.close()
