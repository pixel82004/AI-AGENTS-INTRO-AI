"""Configured M3 CLI diagnostics stay read-only and fail closed."""
import json
import pytest
from kdbagent import cli, ingest, candidate_reports as reports, lake as KL
from test_starter import ctx, initialized, project, paper, action_count
from test_ingest_candidates import scripted
from test_ingest_candidates_cli import configure, args
from test_training_links import training_pdf, choose, offline


@pytest.mark.parametrize('flags', [[], ['--candidates-only'], ['--entity-roles']])
def test_training_flag_requires_both_diagnostic_prerequisites(tmp_path, flags):
    with pytest.raises(SystemExit) as error:
        cli.main(['ingest', str(tmp_path/'missing.pdf'), '--training-links'] + flags)
    assert error.value.code == 2


def test_configured_training_cli_publishes_no_writes_invalidates_failed_new_phase(ctx, training_pdf, initialized, tmp_path, monkeypatch, capsys):
    ctx.lake.close()
    cfg = configure(initialized)
    out = tmp_path/'reports'
    model, seen = scripted(choose)
    factories = []
    def factory(config):
        factories.append((config.model, config.base_url, config.context))
        return model
    monkeypatch.setattr(cli.config, 'model_from', factory)
    monkeypatch.setattr(ingest, 'write_rows', lambda *a, **k: pytest.fail('diagnostic cannot write'))
    argv = args(cfg, initialized/'kdb', training_pdf, out) + ['--entity-roles', '--training-links',
        '--request-limit', '8', '--request-output-tokens', '1200',
        '--cumulative-output-tokens', '8000', '--timeout-seconds', '60']
    before = action_count(initialized)
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    artifact, summary, manifest = reports.load_latest(out, expected_run=printed['run_id'])
    assert factories == [('fixture-configured-model', 'http://fictional.invalid/v1', 32768)]
    assert summary['planned_rows']['trained_on'] == 1
    assert summary['planned_rows']['datasets'] == 2
    assert all(s[1].model_settings['max_tokens'] == 1200 for s in seen)
    assert all(s[1].model_settings['openai_reasoning_effort'] == 'none' for s in seen)
    assert summary['budgets']['request_limit'] == 8
    assert summary['budgets']['timeout_seconds'] == 60
    assert artifact['training_links'] and not manifest['eligible_for_ingestion']
    assert not artifact['complete'] and artifact['semantic_review_pending']
    assert action_count(initialized) == before
    reopened = KL.open_context(cfg, initialized/'kdb')
    try:
        for table in ['papers', 'models', 'datasets', 'trained_on']:
            assert reopened.lake.con.execute('select count(*) from ' + table).fetchone() == (0,)
    finally: reopened.lake.close()
    def fail(prompt, *a):
        if 'TRAINING_LINK_SELECTION:' in prompt: raise ValueError('fictional training failure')
        return choose(prompt, *a)
    bad, called = scripted(fail)
    monkeypatch.setattr(cli.config, 'model_from', lambda _: bad)
    assert cli.main(argv) == 1
    assert len(called) == 6
    latest = json.loads((out/'latest.json').read_text())
    assert latest['status'] == 'failed' and latest['run_id'] != manifest['run_id']
    assert latest['eligible_for_ingestion'] is False
    assert latest['coverage_failure']['processed_page_count'] == 3
    assert not (out/'runs'/latest['run_id']/'artifact.json').exists()
    with pytest.raises(ValueError, match='did not succeed'): reports.load_latest(out)
    assert action_count(initialized) == before
