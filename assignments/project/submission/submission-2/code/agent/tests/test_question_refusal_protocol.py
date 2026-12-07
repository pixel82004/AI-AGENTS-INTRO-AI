"""Fictional, configured HTTP CLI reproducer for the missing-info output seam.

The six-response failure is a deterministic trace-shape replay, not a recorded
research answer or a simulation of how a model obeys a prompt. The protocol test
checks emitted instructions independently of the scripted provider's answer.
"""
import json
import socket
from types import SimpleNamespace

import httpx2
import pytest
from pydantic_ai import models

from kdbagent import cli
from kdbagent.history import History
from kdbagent.retrieval import RowPage
from test_wire_budget import completion


@pytest.mark.parametrize('malformed', [True, False], ids=['six-request-json-invalid', 'explicit-refusal-protocol'])
def test_configured_missing_information_output_boundary(tmp_path, monkeypatch, capsys, malformed):
    root = tmp_path / 'kdb'
    root.mkdir()
    toml = tmp_path / 'kdb.toml'
    toml.write_text('base_url="https://offline.invalid/v1"\nmodel="SCRIPTED-fixture"\ncontext=32768\n')
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', True)
    def blocked(*args, **kwargs):
        raise AssertionError('No network allowed in refusal protocol tests')
    monkeypatch.setattr(socket, 'getaddrinfo', blocked)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, 'handle_async_request', blocked)
    closed, searches, bodies, feedback = [], [], [], []
    ctx = SimpleNamespace(root=root, lake=SimpleNamespace(snapshot=lambda: 49, close=lambda: closed.append(True)))
    monkeypatch.setattr(cli.KL, 'open_context', lambda *args, **kwargs: ctx)
    monkeypatch.setattr(cli, 'git_state', lambda root: (None, False))
    def empty_search(context, table, **kwargs):
        assert context is ctx and table == 'results'
        searches.append(kwargs)
        return RowPage(rows=[], has_more=False)
    monkeypatch.setattr(cli.ask, 'search', empty_search)
    async def handle(request):
        body = json.loads(request.content)
        bodies.append(body)
        assert len(bodies) <= (6 if malformed else 2)
        assert 'response_format' not in body  # unchanged default tool-output mode
        assert body['max_completion_tokens'] == 2048
        assert {t['function']['name'] for t in body['tools']} == {
            'list_classes', 'query_objects', 'get_object', 'search_rows', 'final_result'}
        if len(bodies) % 2:
            if len(bodies) > 1:
                feedback.extend(m for m in body['messages'] if m['role'] == 'user' and 'json_invalid' in str(m))
            response = completion(body, name='search_rows', args={'table': 'results', 'model': 'urn:fiction:VioletBot', 'limit': 20})
        else:
            returns = [m for m in body['messages'] if m['role'] == 'tool']
            assert returns and json.loads(returns[-1]['content'])['rows'] == []
            assert json.loads(returns[-1]['content'])['has_more'] is False
            if malformed:
                response = completion(body)
                response['choices'][0].update(finish_reason='stop', message={
                    'role': 'assistant', 'content': 'The retrieved fictional results do not contain the requested value.'})
            else:
                instructions = '\n'.join(str(m.get('content', '')) for m in body['messages'] if m['role'] in {'system', 'developer'})
                # Test the actual configured wire contract, not a replacement model
                # that conditionally manufactures success when a substring appears.
                assert 'final_result' in instructions
                assert 'including refusals' in instructions
                assert 'not plain text' in instructions
                assert 'retrieved corpus' in instructions
                response = completion(body, args={'answerable': False, 'claims': [],
                    'note': 'The retrieved corpus has no supporting result rows for this fictional query; broader coverage is unknown.'})
        return httpx2.Response(200, json=response)
    original_init = httpx2.AsyncClient.__init__
    clients = []
    def offline_init(self, *args, **kwargs):
        kwargs.update(transport=httpx2.MockTransport(handle), trust_env=False, proxy=None, mounts={})
        original_init(self, *args, **kwargs)
        clients.append(self)
    monkeypatch.setattr(httpx2.AsyncClient, '__init__', offline_init)
    code = cli.main(['--config', str(toml), '--kdb', str(root), 'ask',
        'What numerical results are stored for fictional VioletBot?', '--json'])
    captured = capsys.readouterr()
    rows = History(tmp_path / 'history.sqlite').entries()
    assert closed == [True] and all(c.is_closed for c in clients)
    assert len(rows) == 1
    if malformed:
        assert code == 1 and len(bodies) == 6 and len(searches) == 3
        assert feedback  # original SDK JSON validation feedback is retained
        assert rows[0]['answer'] == {'status': 'error'}
        assert rows[0]['error'].startswith('UnexpectedModelBehavior:')
        diagnostic = json.loads(rows[0]['error'].split(' diagnostics=', 1)[1])
        assert diagnostic['reason'] == 'run_failed'
        assert diagnostic['frames'] and all(set(frame) == {'module', 'function', 'line'} for frame in diagnostic['frames'])
        assert 'fictional results' not in rows[0]['error']
        assert rows[0]['usage'] == {'unavailable': True}
        assert rows[0]['citations'] == []
        assert not captured.out  # no fabricated fallback refusal or JSON repair
    else:
        instructions = '\n'.join(str(m.get('content', '')) for m in bodies[-1]['messages'] if m['role'] in {'system', 'developer'})
        assert all(term in instructions for term in ('final_result', 'including refusals', 'not plain text', 'retrieved corpus')), 'Missing explicit refusal output-channel/corpus-scope contract on actual CLI wire'
        assert code == 0, captured.err
        assert len(bodies) == 2 and len(searches) == 1
        output = json.loads(captured.out)
        assert rows[0]['error'] is None
        assert rows[0]['answer'] == output['answer']
        assert rows[0]['answer']['answerable'] is False and rows[0]['answer']['claims'] == []
        assert rows[0]['citations'] == output['citations'] == []
        assert rows[0]['usage']['requests'] == 2
        assert rows[0]['usage']['tool_calls'] == 1
