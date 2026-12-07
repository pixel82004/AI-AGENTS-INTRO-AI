"""Normal configured CLI, scripted models only, M2 publication and failures."""
import json
import pytest
from pydantic_ai import models
from test_starter import initialized, project, paper, action_count
from test_ingest_candidates import make_pdf, scripted
from test_ingest_candidates_cli import configure, args
from kdbagent import cli, ingest, candidate_reports as reports


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def test_roles_option_requires_candidate_mode(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(['ingest', str(tmp_path/'missing.pdf'), '--entity-roles'])
    assert error.value.code == 2


def test_configured_roles_cli_publishes_aliases_and_no_writes(initialized, tmp_path, monkeypatch, capsys):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot (CB, ours) is a fictional model.', 'CopperData is a dataset.']])
    cfg = configure(initialized)
    out = tmp_path/'reports'
    calls = []
    def choose(prompt, info, n):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        bot = next(r for r in records if r['quote'] == 'CopperBot (CB, ours) is a fictional model.')
        data = next(r for r in records if r['quote'] == 'CopperData is a dataset.')
        return {'items': [dict(entity='CopperBot', source_id=bot['id'], role='model', aliases=[dict(alias='CB', source_id=bot['id']), dict(alias='ours', source_id=bot['id'])]), dict(entity='CopperData', source_id=data['id'], role='dataset', aliases=[])]}
    model, seen = scripted(choose)
    def factory(config):
        calls.append((config.model, config.base_url)); return model
    monkeypatch.setattr(cli.config, 'model_from', factory)
    monkeypatch.setattr(ingest, 'ingest', lambda *a,**k:pytest.fail('no factual writer'))
    before = action_count(initialized)
    argv = args(cfg, initialized/'kdb', pdf, out) + ['--entity-roles']
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    artifact, summary, manifest = reports.load_latest(out, expected_run=printed['run_id'])
    assert calls == [('fixture-configured-model', 'http://fictional.invalid/v1')]
    assert artifact['entity_mentions'][0]['aliases'][1]['alias'] == 'ours'
    assert summary['role_counts']['dataset'] == 1
    assert summary['incomplete'] and not manifest['eligible_for_ingestion']
    assert action_count(initialized) == before
    assert all(s[1].model_settings['temperature'] == 0 for s in seen)
    # A failed new entity batch invalidates the linked old diagnostic.
    def fail(prompt,*_):
        if 'TITLE_SELECTION' in prompt:return {'selected_id': 1}
        raise ValueError('fictional entity failure')
    bad, _ = scripted(fail)
    monkeypatch.setattr(cli.config, 'model_from', lambda _:bad)
    assert cli.main(argv) == 1
    latest = json.loads((out/'latest.json').read_text())
    assert latest['status'] == 'failed'
    assert latest['coverage_failure']['failed_batch_count'] == 1
    with pytest.raises(ValueError, match='did not succeed'): reports.load_latest(out)


def test_untrusted_model_exception_cannot_inject_failure_report(initialized, tmp_path, monkeypatch):
    cfg = configure(initialized)
    pdf = make_pdf(tmp_path/'fiction.pdf')
    out = tmp_path/'reports'
    def fail(_):
        error = ValueError('fictional constructor failure')
        error.candidate_coverage = {'leak': 'fictional-secret-marker'}
        raise error
    monkeypatch.setattr(cli.config, 'model_from', fail)
    assert cli.main(args(cfg, initialized/'kdb', pdf, out) + ['--entity-roles']) == 1
    assert all('fictional-secret-marker' not in p.read_text() for p in out.rglob('*.json'))


def test_collision_after_batches_publishes_failed_status_and_coverage(initialized, tmp_path, monkeypatch, capsys):
    cfg = configure(initialized)
    pdf = make_pdf(tmp_path/'fiction.pdf', [['Copper-Bot and Copper Bot are distinct fictional models.']])
    out = tmp_path/'reports'
    argv = args(cfg, initialized/'kdb', pdf, out) + ['--entity-roles']
    empty, _ = scripted(lambda p,*_: {'selected_id': 1} if 'TITLE_SELECTION' in p else {'items': []})
    monkeypatch.setattr(cli.config, 'model_from', lambda _:empty)
    assert cli.main(argv) == 0
    capsys.readouterr()
    _, _, prior = reports.load_latest(out)
    def choose(prompt,*_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity=n, source_id=records[0]['id'], role='model', aliases=[])
                          for n in ['Copper-Bot', 'Copper Bot']]}
    model, seen = scripted(choose)
    monkeypatch.setattr(cli.config, 'model_from', lambda _:model)
    before = action_count(initialized)
    assert cli.main(argv) == 1
    assert len(seen) == 2
    latest = json.loads((out/'latest.json').read_text())
    assert latest['status'] == 'failed' and latest['run_id'] != prior['run_id']
    assert latest['eligible_for_ingestion'] is False
    progress = latest.get('coverage_failure', {})
    assert progress.get('processed_batch_count') == 1
    assert progress['scanned_page_count'] == progress['processed_page_count'] == 1
    assert progress['failed_batch_count'] == progress['unattempted_batch_count'] == 0
    assert progress['incomplete'] is True
    assert not (out/'runs'/latest['run_id']/'artifact.json').exists()
    with pytest.raises(ValueError, match='did not succeed'): reports.load_latest(out)
    assert action_count(initialized) == before


def test_empty_model_aliases_are_preserved_with_honest_coverage(initialized, tmp_path, monkeypatch, capsys):
    cfg = configure(initialized)
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot (CB, ours) is a fictional model.']])
    out = tmp_path/'reports'
    def choose(prompt,*_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity='CopperBot', source_id=r['id'], role='model', aliases=[])
                          for r in records]}
    model, _ = scripted(choose)
    monkeypatch.setattr(cli.config, 'model_from', lambda _:model)
    assert cli.main(args(cfg, initialized/'kdb', pdf, out) + ['--entity-roles']) == 0
    printed = json.loads(capsys.readouterr().out)
    artifact, summary, manifest = reports.load_latest(out, expected_run=printed['run_id'])
    definition = ('Role-response/source-selection coverage only: responded sources have a validated non-generic '
                  'role proposal; unresolved sources have no classified proposal, an explicit deferral, or '
                  'multiple proposed roles for the same exact entity/source. Role conflicts are not adjudicated; '
                  'source-selection coverage is not an alias audit. Omitted alias relationships are not individually tracked.')
    for report in (artifact, summary, printed):
        assert report.get('alias_coverage_complete') is False
        assert report['coverage_definition'] == definition
        assert report['aliases_verified'] is False
        assert all(i['aliases'] == [] for i in report['entity_mentions'])
        assert report['responded_source_count'] == len(artifact['sources'])
        assert report['unresolved_source_count'] == 0  # Not evidence that CB/ours was audited.
        assert report['semantic_review_pending'] is True
    assert not manifest['eligible_for_ingestion']
    assert all(f.get('aliases', []) == [] for f in artifact['facts'])
