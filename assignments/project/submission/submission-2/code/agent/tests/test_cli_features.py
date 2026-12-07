"""Offline feature tests. All PDFs/claims here come from generated starter fixtures."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.tools import KdbTools
from kdbagent import ask, ingest

from test_starter import ctx, initialized, paper, project, QUOTE


def cited_answer(ctx, paper):
    registered = ingest.register(ctx, paper)
    boxes = KdbTools(ctx.root).find_quote(paper.stem, 1, QUOTE).boxes
    assert len(boxes) == 1
    marked = ctx.root / 'annotated' / paper.name
    highlight(paper, marked, [(1, QUOTE, 'fixture-quote', boxes[0])])
    RegisterMedia().submit(ctx, {'path': str(marked), 'origin': 'generated fixture highlight',
                                 'annotates': registered.sha256})
    iri = ctx.iri_base + 'models/fixture-openvla'
    UpsertObjects().submit(ctx, {'class_iri': 'https://kdb.aegean.ai/vla/classes/model', 'rows': [{
        'iri': iri, 'title': 'OpenVLA', 'evidence': [{'sha256': registered.sha256, 'page': 1,
                                                   'bbox': boxes[0], 'quote': QUOTE}]}]})
    UpsertObjects().submit(ctx, {'class_iri': 'https://kdb.aegean.ai/vla/classes/paper', 'rows': [{
        'iri': ctx.iri_base + 'papers/' + paper.stem, 'title': 'Synthetic test paper',
        'arxiv_id': paper.stem, 'version': 'v1', 'media': registered.sha256}]})
    return ask.Answer(answerable=True, claims=[ask.Claim(text=QUOTE, object=iri, evidence=[0])])


def test_resolves_stored_citation_text_and_paper(ctx, paper):
    from kdbagent.citations import resolve, render
    answer = cited_answer(ctx, paper)
    refs = resolve(ctx, answer)
    assert len(refs) == 1
    assert refs[0].quote == QUOTE
    assert refs[0].arxiv_id == paper.stem
    assert refs[0].page == 1
    text = render(answer, refs)
    assert '[1]' in text and QUOTE in text and 'Synthetic test paper' in text


def test_history_persists_citations_and_paper_filter(tmp_path):
    from kdbagent.history import History
    path = tmp_path / 'history.sqlite'
    h = History(path)
    key = h.record(question='fixture question', answer={'answerable': False, 'claims': [], 'note': 'missing'},
                   citations=[{'number': 1, 'arxiv_id': '9999.00001', 'quote': 'fictional'}],
                   model='scripted', usage={'input_tokens': 12, 'output_tokens': 8},
                   conversation=[{'kind': 'request', 'content': 'fictional'}],
                   commit='fixture-commit', snapshot=18)
    found = History(path).entries(paper='9999.00001')
    assert found[0]['id'] == key and found[0]['snapshot'] == 18
    assert found[0]['usage']['input_tokens'] == 12
    assert found[0]['conversation'][0]['content'] == 'fictional'
    assert History(path).entries(paper='not-cited') == []


def test_show_renders_highlighted_region_to_png(ctx, paper, tmp_path):
    from kdbagent.citations import resolve
    from kdbagent.display import render_regions
    from PIL import Image
    answer = cited_answer(ctx, paper)
    paths = render_regions(ctx, resolve(ctx, answer), tmp_path / 'regions')
    assert len(paths) == 1 and paths[0].suffix == '.png'
    with Image.open(paths[0]) as image:
        assert image.width > 10 and image.height > 10
        assert any(r > 180 and g > 150 and b < 180 for r, g, b in image.convert('RGB').get_flattened_data())


def test_save_validated_analysis_and_refusal_no_write(ctx, paper):
    from kdbagent.analyses import save_answer, AnalysisError
    from kdb_tools.tools import KdbTools
    answer = cited_answer(ctx, paper)
    iri = save_answer(ctx, 'What does the fixture state?', answer)
    row = KdbTools(ctx.root, ctx=ctx).get_object(iri)
    assert row['drew_on'] == [answer.claims[0].object]
    assert row['evidence'][0]['quote'] == QUOTE
    assert KdbTools(ctx.root, ctx=ctx).check_pages(['analyses/' + iri]).errors == []
    count = ctx.lake.con.execute('SELECT count(*) FROM analyses').fetchone()[0]
    snapshot = ctx.lake.snapshot()
    with pytest.raises(AnalysisError):
        save_answer(ctx, 'Unanswerable?', ask.Answer(answerable=False, note='No evidence.'))
    assert ctx.lake.con.execute('SELECT count(*) FROM analyses').fetchone()[0] == count
    assert ctx.lake.snapshot() == snapshot


def test_invalid_grounding_saves_no_analysis(ctx, paper):
    from kdbagent.analyses import save_answer, AnalysisError
    answer = cited_answer(ctx, paper)
    # The modified existing evidence is structurally valid but not at this PDF location.
    row = KdbTools(ctx.root, ctx=ctx).get_object(answer.claims[0].object)
    row['evidence'][0]['bbox'] = [1, 1, 10, 10]
    UpsertObjects().submit(ctx, {'class_iri': 'https://kdb.aegean.ai/vla/classes/model',
                                'rows': [{'iri': row['iri'], 'evidence': row['evidence']}]})
    before = ctx.lake.snapshot()
    with pytest.raises(AnalysisError):
        save_answer(ctx, 'What does it say?', answer)
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0


def test_history_cli_does_not_need_a_model_key(initialized, capsys):
    from kdbagent import cli
    code = cli.main(['--config', str(initialized / 'kdb.toml'), 'history'])
    assert code == 0
    assert 'No question history' in capsys.readouterr().out


def test_ask_cli_connects_citations_show_save_and_history(ctx, paper, initialized, monkeypatch, capsys):
    from types import SimpleNamespace
    from kdbagent import cli, history
    answer = cited_answer(ctx, paper)
    ctx.lake.close()
    result = SimpleNamespace(output=answer,
                             usage=lambda: SimpleNamespace(input_tokens=25, output_tokens=10, requests=1),
                             all_messages_json=lambda: b'[{"kind":"request","content":"fictional fixture"}]')
    monkeypatch.setattr(ask, 'answer_run', lambda *a, **kw: result, raising=False)
    args = ['--config', str(initialized / 'kdb.toml'), 'ask', 'What does the fixture state?', '--show', '--save']
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert 'Synthetic test paper' in output and 'Saved analysis:' in output and '.png' in output
    rows = history.History(initialized / 'history.sqlite').entries(paper=paper.stem)
    assert len(rows) == 1 and rows[0]['usage']['input_tokens'] == 25
    assert rows[0]['operations'] == {name: {'status': 'succeeded', 'error': None} for name in ('show', 'save')}
    assert rows[0]['conversation'][0]['content'] == 'fictional fixture'
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'history', '--paper', paper.stem]) == 0
    assert 'What does the fixture state?' in capsys.readouterr().out


@pytest.mark.parametrize('operation', ['show', 'save'])
def test_failed_requested_operation_retains_answer_and_records_safe_failure(ctx, paper, initialized, monkeypatch, capsys, operation):
    from types import SimpleNamespace
    from kdbagent import cli, lake as KL
    from kdbagent.history import History
    from kdbagent.display import DisplayError
    from kdbagent.analyses import AnalysisError
    answer = cited_answer(ctx, paper)
    before = ctx.lake.snapshot()
    ctx.lake.close()
    result = SimpleNamespace(output=answer, usage=SimpleNamespace(input_tokens=25, output_tokens=10, requests=1),
                             all_messages_json=lambda: b'[]')
    monkeypatch.setattr(ask, 'answer_run', lambda *a, **kw: result)
    def fail(*a, **kw):
        raise (DisplayError if operation == 'show' else AnalysisError)('raw provider body SECRET not for history')
    monkeypatch.setattr(cli, 'render_regions' if operation == 'show' else 'save_answer', fail)
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'ask', 'Fixture?', '--show', '--save']) == 1
    captured = capsys.readouterr()
    assert 'SECRET' not in captured.err and 'provider body' not in captured.err
    row = History(initialized / 'history.sqlite').entries()[0]
    assert row['answer'] == answer.model_dump() and row['citations']
    assert row['usage']['input_tokens'] == 25 and row['snapshot'] == before
    assert row['operations'][operation]['status'] == 'failed'
    other = 'save' if operation == 'show' else 'show'
    assert row['operations'][other]['status'] == ('not_started' if operation == 'show' else 'succeeded')
    assert row['operations'][operation]['error'] == row['error']
    assert row['error'] and 'SECRET' not in json.dumps(row) and 'provider body' not in json.dumps(row)
    check = KL.open_context(initialized / 'kdb.toml', initialized / 'kdb')
    try:
        assert check.lake.snapshot() == before
        assert check.lake.con.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0
    finally:
        check.lake.close()


def test_usage_property_matches_installed_pydantic_api():
    from types import SimpleNamespace
    from kdbagent.cli import _usage
    run = SimpleNamespace(usage=SimpleNamespace(input_tokens=7, output_tokens=4, requests=1))
    assert _usage(run)['input_tokens'] == 7


def test_support_citations_survive_render_and_save(ctx, paper):
    from kdbagent.citations import resolve, render
    from kdbagent.analyses import save_answer
    answer = cited_answer(ctx, paper)
    primary = KdbTools(ctx.root, ctx=ctx).get_object(answer.claims[0].object)
    support_iri = ctx.iri_base + 'models/extra-fixture-support'
    UpsertObjects().submit(ctx, {'class_iri': 'https://kdb.aegean.ai/vla/classes/model',
                                'rows': [{'iri': support_iri, 'title': 'Extra fixture support',
                                          'evidence': primary['evidence']}]})
    answer.claims[0].supports = [ask.Citation(object=support_iri, evidence=[0])]
    answer.claims[0].kind = 'synthesis'
    refs = resolve(ctx, answer)
    assert len(refs) == 2
    assert '[1] [2]' in render(answer, refs)
    saved = save_answer(ctx, 'Fixture with two supporting records?', answer)
    row = KdbTools(ctx.root, ctx=ctx).get_object(saved)
    assert row['drew_on'] == [answer.claims[0].object, support_iri]


def test_budget_failure_is_error_not_refusal(ctx, paper, initialized, monkeypatch, capsys):
    from kdbagent import cli
    from kdbagent.history import History
    ctx.lake.close()
    def fail(*a, **kw):
        raise ask.QuestionRunError('Synthetic request budget exceeded')
    monkeypatch.setattr(ask, 'answer_run', fail)
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'ask', 'Fixture?']) == 1
    assert 'budget exceeded' in capsys.readouterr().err
    row = History(initialized / 'history.sqlite').entries()[0]
    assert row['answer']['status'] == 'error'
    assert row['error'].startswith('QuestionRunError:')
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'history']) == 0
    history_text = capsys.readouterr().out
    assert 'Operational error:' in history_text and 'Cannot answer:' not in history_text


def test_cli_uses_real_scripted_agent_run_for_show_save_history(ctx, paper, initialized, monkeypatch, capsys):
    from kdbagent import cli
    from kdbagent.history import History
    from kdb_tools import config
    from test_question_agent import retrieved_script
    answer = cited_answer(ctx, paper)
    ctx.lake.close()
    monkeypatch.setattr(config, 'model_from', lambda cfg: retrieved_script(answer.model_dump()))
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'ask', 'Real scripted fixture?',
                     '--show', '--save', '--json']) == 0
    output = json.loads(capsys.readouterr().out)
    assert output['saved_analysis'].startswith('https://data.aegean.ai/vla/team-7/analyses/')
    assert all(Path(p).is_file() for p in output['images'])
    history = History(initialized / 'history.sqlite').entries()
    assert history[0]['usage']['requests'] == 2
    assert history[0]['usage']['input_tokens'] > 0
    assert len(history[0]['conversation']) >= 2
    assert history[0]['snapshot'] == output['snapshot']
    assert history[0]['citations'][0]['quote'] == QUOTE
    from kdbagent import lake as KL
    check = KL.open_context(initialized / 'kdb.toml', initialized / 'kdb')
    try:
        assert check.lake.snapshot() > history[0]['snapshot']
        assert KdbTools(check.root, ctx=check).get_object(output['saved_analysis']) is not None
        from kdbagent.retrieval import search
        found = search(check, 'analyses', text='Real scripted fixture')
        assert any(row['iri'] == output['saved_analysis'] for row in found.rows)
    finally:
        check.lake.close()
