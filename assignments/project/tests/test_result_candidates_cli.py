"""M4 same configured CLI and fail-closed reports, scripted fiction only."""
import json
import pytest
from kdbagent import cli, ingest, candidate_reports as reports
from test_starter import ctx, initialized, project, paper, action_count
from test_ingest_candidates import scripted
from test_ingest_candidates_cli import configure, args
from test_result_candidates import result_pdf, result_choice, offline


def test_results_help_describes_supported_ruled_tables(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(['ingest','--help'])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert 'ruled tables' in text and 'tables deferred' not in text


@pytest.mark.parametrize('flags', [[], ['--candidates-only'], ['--entity-roles', '--candidates-only']])
def test_results_flag_requires_all_prerequisites(tmp_path, flags):
    with pytest.raises(SystemExit) as exc:
        cli.main(['ingest', str(tmp_path/'missing.pdf'), '--results'] + flags)
    assert exc.value.code == 2


def test_results_same_config_budget_no_write_and_later_failure_invalidates(ctx, result_pdf, initialized, tmp_path, monkeypatch, capsys):
    ctx.lake.close()
    cfg = configure(initialized)
    out = tmp_path/'reports'
    model, seen = scripted(result_choice)
    monkeypatch.setattr(cli.config, 'model_from', lambda config: model)
    monkeypatch.setattr(ingest, 'write_rows', lambda *a, **k: pytest.fail('diagnostic writes forbidden'))
    argv = args(cfg, initialized/'kdb', result_pdf, out) + ['--entity-roles', '--training-links', '--results',
        '--request-limit', '8', '--request-output-tokens', '1200', '--cumulative-output-tokens', '8000']
    before = action_count(initialized)
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    artifact, summary, manifest = reports.load_latest(out, expected_run=printed['run_id'])
    assert summary['planned_rows']['results'] == 1
    assert summary['result_requested_stage_count'] == summary['result_processed_stage_count'] == 1
    assert len(seen) == 7
    assert all(s[1].model_settings['max_tokens'] == 1200 for s in seen)
    assert all(s[1].model_settings['openai_reasoning_effort'] == 'none' for s in seen)
    assert not manifest['eligible_for_ingestion']
    assert action_count(initialized) == before
    def failing(prompt, *args):
        if 'RESULT_SELECTION:' in prompt: raise ValueError('fictional last-stage failure')
        return result_choice(prompt, *args)
    bad, _ = scripted(failing)
    monkeypatch.setattr(cli.config, 'model_from', lambda _: bad)
    assert cli.main(argv) == 1
    latest = json.loads((out/'latest.json').read_text())
    assert latest['status'] == 'failed' and latest['run_id'] != manifest['run_id']
    assert latest['coverage_failure']['result_requested_stage_count'] == 1
    assert latest['coverage_failure']['result_processed_stage_count'] == 0
    with pytest.raises(ValueError, match='did not succeed'): reports.load_latest(out)
    assert action_count(initialized) == before
