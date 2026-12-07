"""Normal configured CLI staged opt-in; no live model requests."""
import json
import pytest
from kdbagent import cli, ingest, candidate_reports as reports
from test_starter import ctx, initialized, project, paper, action_count
from test_ingest_candidates import scripted
from test_ingest_candidates_cli import configure, args
from test_result_candidates import result_pdf
from test_result_stages import staged_choice, offline


@pytest.mark.parametrize('flags', [[], ['--candidates-only'],
    ['--candidates-only','--entity-roles','--training-links']])
def test_result_stages_flag_requires_results_and_prerequisites(tmp_path, flags):
    with pytest.raises(SystemExit) as exc:
        cli.main(['ingest',str(tmp_path/'missing.pdf'),'--result-stages'] + flags)
    assert exc.value.code == 2


def test_result_stages_help_is_explicit_prose_only(capsys):
    with pytest.raises(SystemExit): cli.main(['ingest','--help'])
    text = capsys.readouterr().out
    assert '--result-stages' in text and 'prose-only' in text


def test_configured_cli_stages_share_settings_and_failclosed_publication(ctx, result_pdf, initialized, tmp_path, monkeypatch, capsys):
    ctx.lake.close()
    cfg = configure(initialized)
    out = tmp_path/'reports'
    model, seen = scripted(staged_choice)
    configured = []
    def factory(config):
        configured.append(config)
        return model
    monkeypatch.setattr(cli.config,'model_from',factory)
    monkeypatch.setattr(ingest,'write_rows',lambda *a, **k: pytest.fail('read-only candidates'))
    argv = args(cfg,initialized/'kdb',result_pdf,out) + ['--entity-roles','--training-links',
        '--results','--result-stages','--request-limit','9','--request-output-tokens','1200',
        '--cumulative-output-tokens','8000']
    before = action_count(initialized)
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    artifact, summary, manifest = reports.load_latest(out,expected_run=printed['run_id'])
    assert len(configured) == 1
    assert summary['planned_rows']['results'] == 1
    assert summary['result_requested_stage_count'] == summary['result_processed_stage_count'] == 2
    assert summary['result_model_request_count'] == 2
    assert summary['requests'] == len(seen) == 8
    assert all(info.model_settings['max_tokens'] == 1200 for _,info in seen)
    assert all(info.model_settings['openai_reasoning_effort'] == 'none' for _,info in seen)
    assert not manifest['eligible_for_ingestion'] and not artifact['complete']
    assert action_count(initialized) == before
    def fail(prompt, *a):
        if 'RESULT_ITEM_CONDITIONS:' in prompt: raise ValueError('late private provider body must not publish')
        return staged_choice(prompt,*a)
    bad, _ = scripted(fail)
    monkeypatch.setattr(cli.config,'model_from',lambda _:bad)
    assert cli.main(argv) == 1
    capsys.readouterr()
    latest = json.loads((out/'latest.json').read_text())
    assert latest['status'] == 'failed' and latest['run_id'] != manifest['run_id']
    assert latest['coverage_failure']['result_requested_stage_count'] == 2
    assert latest['coverage_failure']['result_processed_stage_count'] == 1
    assert 'private provider body' not in json.dumps(latest)
    assert all(type(v) is int for k,v in latest['coverage_failure'].items() if k != 'incomplete')
    assert action_count(initialized) == before
    # An error after every result request also invalidates the prior success;
    # successful inference is not permission to bypass whole-run preflight.
    from kdbagent import ingest_candidates as backend
    monkeypatch.setattr(cli.config,'model_from',lambda _:model)
    def preflight_failure(*a,**k): raise ValueError('private planner details')
    monkeypatch.setattr(backend,'preflight_rows',preflight_failure)
    assert cli.main(argv) == 1
    capsys.readouterr()
    failed = json.loads((out/'latest.json').read_text())
    assert failed['status'] == 'failed'
    assert failed['coverage_failure']['result_requested_stage_count'] == 2
    assert failed['coverage_failure']['result_processed_stage_count'] == 2
    assert failed['coverage_failure']['result_model_request_count'] == 2
    assert 'private planner details' not in json.dumps(failed)
    with pytest.raises(ValueError,match='did not succeed'): reports.load_latest(out)
    assert action_count(initialized) == before
