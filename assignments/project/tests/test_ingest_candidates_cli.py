"""CLI/publisher contract tests: fictional PDFs, scripted models, no network."""
import json
import re
from pathlib import Path
import pytest
from pydantic_ai import models
from kdbagent import cli, ingest, candidate_reports as reports
from kdbagent import ingest_candidates as backend
from kdbagent import lake as KL
from test_starter import initialized,project,paper,action_count
from test_ingest_candidates import fictional,scripted


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models,'ALLOW_MODEL_REQUESTS',False)


def configure(initialized,extra=''):
    path=initialized/'kdb.toml';text=path.read_text()
    table=re.search(r'(?m)^\[lake\]\s*$',text)
    assert table is not None
    path.write_text('base_url = "http://fictional.invalid/v1"\nmodel = "fixture-configured-model"\ncontext = 32768\nreasoning_effort = "none"\n'+extra+'\n'+text[table.start():])
    return path


def args(config,root,pdf,out):
    return ['--config',str(config),'--kdb',str(root),'ingest',str(pdf),
            '--candidates-only','--candidate-dir',str(out)]


def test_actual_cli_uses_configuration_and_publishes_read_only(initialized,fictional,tmp_path,monkeypatch,capsys):
    cfg=configure(initialized);out=tmp_path/'reports';seen=[]
    model,_=scripted()
    def factory(config):
        seen.append((config.model,config.base_url,config.context));return model
    monkeypatch.setattr(cli.config,'model_from',factory)
    monkeypatch.setattr(ingest,'ingest',lambda *a,**k:pytest.fail('candidate mode must not run factual writer'))
    before=action_count(initialized)
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==0
    summary=json.loads(capsys.readouterr().out)
    assert seen==[('fixture-configured-model','http://fictional.invalid/v1',32768)]
    assert summary['completed_paper'] is False and summary['candidate_only'] is True
    assert summary['model_facts']==1
    a,s,m=reports.load_latest(out,expected_run=summary['run_id'])
    assert a['facts'][0]['entity']=='CopperBot'
    assert a['eligible_for_ingestion'] is False and m['eligible_for_ingestion'] is False
    assert s['model']=='fixture-configured-model'
    assert action_count(initialized)==before
    ctx=KL.open_context(cfg,initialized/'kdb')
    try:
        assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone()==(0,)
        assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone()==(0,)
    finally:ctx.lake.close()
    assert not list((initialized/'kdb/annotated').glob('*.pdf'))


@pytest.mark.parametrize('failure',['model','credentials'])
def test_failed_current_cli_attempt_cannot_reuse_success(initialized,fictional,tmp_path,monkeypatch,capsys,failure):
    cfg=configure(initialized);out=tmp_path/'reports';model,_=scripted()
    monkeypatch.setattr(cli.config,'model_from',lambda _:model)
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==0
    capsys.readouterr();a,s,m=reports.load_latest(out)
    old=out/'runs'/m['run_id']/'artifact.json';before=old.read_bytes()
    if failure=='credentials':
        configure(initialized,'api_key_env = "M1_TEST_MISSING_KEY"\n')
        monkeypatch.delenv('M1_TEST_MISSING_KEY',raising=False)
    else:
        def bad(_):raise ValueError('fixture model construction failure')
        monkeypatch.setattr(cli.config,'model_from',bad)
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==1
    latest=json.loads((out/'latest.json').read_text())
    assert latest['status']=='failed' and latest['run_id']!=m['run_id']
    with pytest.raises(ValueError,match='did not succeed'):reports.load_latest(out)
    assert old.read_bytes()==before


def test_custom_key_never_appears_in_error_or_report(initialized,fictional,tmp_path,monkeypatch,capsys):
    cfg=configure(initialized,'api_key_env = "M1_FAKE_KEY"\n')
    monkeypatch.setenv('M1_FAKE_KEY','fictional-test-secret')
    def bad(config):raise ValueError('failure with '+config.api_key)
    monkeypatch.setattr(cli.config,'model_from',bad)
    out=tmp_path/'reports'
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==1
    assert 'fictional-test-secret' not in capsys.readouterr().err
    assert all('fictional-test-secret' not in p.read_text() for p in out.rglob('*.json'))


def test_report_cannot_be_written_into_bundle(initialized,fictional,monkeypatch,tmp_path):
    cfg=configure(initialized)
    monkeypatch.setattr(cli.config,'model_from',lambda _:pytest.fail('must reject before model setup'))
    out=initialized/'kdb'/'reports'
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==1
    assert not out.exists()


def test_candidate_flags_do_not_change_default_ingestion(initialized,paper,tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(['--config',str(initialized/'kdb.toml'),'ingest',str(paper),'--start-page','2'])
    assert error.value.code==2


def test_report_digest_tampering_is_rejected(initialized,fictional,tmp_path,monkeypatch,capsys):
    cfg=configure(initialized);out=tmp_path/'reports';model,_=scripted()
    monkeypatch.setattr(cli.config,'model_from',lambda _:model)
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==0
    summary=json.loads(capsys.readouterr().out)
    (out/'runs'/summary['run_id']/'summary.json').write_text('{}')
    with pytest.raises(ValueError,match='summary digest mismatch'):reports.load_latest(out)


def test_failed_latest_write_leaves_fail_closed_lock(tmp_path,monkeypatch):
    original=reports.write_json
    def bad(path,value):
        if Path(path).name=='latest.json':raise PermissionError('fixture status write failure')
        return original(path,value)
    monkeypatch.setattr(reports,'write_json',bad)
    out=tmp_path/'reports'
    with pytest.raises(PermissionError):reports.begin(out,tmp_path/'missing.pdf')
    assert (out/'publish.lock').exists()
    with pytest.raises(ValueError,match='lock'):reports.load_latest(out)


@pytest.mark.parametrize('destination', ['fresh', 'preexisting'])
def test_invalid_config_never_creates_untrusted_lake_reports(tmp_path, destination):
    root=tmp_path/'kdb';root.mkdir()
    cfg=tmp_path/'kdb.toml';cfg.write_text('not valid toml [')
    out=tmp_path/'lake'/'data'
    if destination=='preexisting':
        out.mkdir(parents=True)
        (out/'sentinel').write_bytes(b'preserve')
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert cli.main(args(cfg,root,tmp_path/'fictional.pdf',out))==1
    assert {p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}==before
    if destination=='fresh':assert not out.exists()


@pytest.mark.parametrize('input_kind,name', [('config','latest.json'),('config','publish.lock'),('pdf','latest.json')])
def test_report_input_collisions_preserve_bytes(tmp_path, input_kind, name, monkeypatch):
    root=tmp_path/'kdb';root.mkdir()
    cfg=tmp_path/(name if input_kind=='config' else 'kdb.toml')
    cfg.write_text('base_url="http://fictional.invalid/v1"\nmodel="fictional"\n[lake]\ncatalog="lake/catalog.ducklake"\ndata_path="lake/data/"\nteam="fictional"\niri_base="https://fictional.invalid/"\n')
    pdf=tmp_path/(name if input_kind=='pdf' else 'fictional.pdf')
    pdf.write_bytes(b'fictional input; must not be overwritten')
    before={cfg:cfg.read_bytes(),pdf:pdf.read_bytes()}
    def no_credentials(*_):raise ValueError('synthetic stop before model setup')
    monkeypatch.setattr(cli.config,'load',no_credentials)
    assert cli.main(args(cfg,root,pdf,tmp_path))==1
    assert {p:p.read_bytes() for p in before}==before
    assert not (tmp_path/'runs').exists()


def test_invalid_config_invalidates_prior_success(initialized,fictional,tmp_path,monkeypatch,capsys):
    cfg=configure(initialized);out=tmp_path/'reports';model,_=scripted()
    monkeypatch.setattr(cli.config,'model_from',lambda _:model)
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==0
    capsys.readouterr()
    old=json.loads((out/'latest.json').read_text())['run_id']
    cfg.write_text('not valid toml [')
    assert cli.main(args(cfg,initialized/'kdb',fictional,out))==1
    latest=json.loads((out/'latest.json').read_text())
    assert latest['run_id']!=old and latest['status']=='failed'
    with pytest.raises(ValueError,match='did not succeed'):reports.load_latest(out)
