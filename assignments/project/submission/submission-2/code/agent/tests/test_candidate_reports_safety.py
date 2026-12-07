"""Synthetic publisher safety regressions; no assigned inputs or network."""
import json
from pathlib import Path
import subprocess
import pytest
from kdbagent import candidate_reports as reports


def success(base, pdf):
    run = reports.begin(base, pdf)
    run['pdf_sha256'] = reports.digest(pdf)
    reports.finish(base, run, artifact=dict(run), summary=dict(run))
    return run


def test_latest_reader_serializes_publication(tmp_path, monkeypatch):
    pdf = tmp_path / 'fictional.pdf'
    pdf.write_bytes(b'fictional')
    base = tmp_path / 'reports'
    old = success(base, pdf)
    original = reports.digest
    attempted = []

    def interleave(path):
        if Path(path).name == 'manifest.json' and not attempted:
            attempted.append(True)
            # A concurrent writer must not invalidate status during validation.
            with pytest.raises((FileExistsError, ValueError)):
                reports.begin(base, pdf)
        return original(path)

    monkeypatch.setattr(reports, 'digest', interleave)
    assert reports.load_latest(base)[2]['run_id'] == old['run_id']
    assert attempted
    newer = reports.begin(base, pdf)
    reports.finish(base, newer, error_type='ValueError')
    with pytest.raises(ValueError, match='did not succeed'):
        reports.load_latest(base)


@pytest.mark.parametrize('payload', [b'not a report', b'{}'])
def test_non_report_latest_preserved(tmp_path, payload):
    base=tmp_path/'reports';base.mkdir()
    latest=base/'latest.json';latest.write_bytes(payload)
    with pytest.raises(ValueError):reports.begin(base,tmp_path/'fictional.pdf')
    assert latest.read_bytes()==payload
    assert sorted(p.name for p in base.iterdir())==['latest.json']


def test_pdf_in_reserved_runs_preserved(tmp_path):
    base=tmp_path/'reports';(base/'runs').mkdir(parents=True)
    pdf=base/'runs'/'fictional.pdf';pdf.write_bytes(b'fictional')
    with pytest.raises(ValueError):reports.begin(base,pdf)
    assert pdf.read_bytes()==b'fictional'
    assert not (base/'latest.json').exists()


def test_legacy_success_without_protection_provenance_is_fail_closed(tmp_path):
    pdf=tmp_path/'fictional.pdf';pdf.write_bytes(b'fictional')
    base=tmp_path/'reports';run=success(base,pdf)
    path=base/'runs'/run['run_id']/'manifest.json'
    manifest=json.loads(path.read_text())
    manifest.pop('report_format',None)
    reports.write_json(path,manifest)
    reports.write_json(base/'latest.json',{**manifest,'manifest_sha256':reports.digest(path)})
    with pytest.raises(ValueError,match='format'):
        reports.load_latest(base)


def test_reserved_runs_cannot_contain_protected_data(tmp_path):
    base=tmp_path/'reports'
    protected=base/'runs'/'lake'
    protected.mkdir(parents=True)
    with pytest.raises(ValueError):
        reports.begin(base,tmp_path/'fictional.pdf',protected=[protected])
    assert list(protected.iterdir())==[]
    assert not (base/'latest.json').exists()


@pytest.mark.parametrize('mismatch',['config','root','directory','digest'])
def test_malformed_config_recovery_requires_bound_prior_report(tmp_path,mismatch):
    pdf=tmp_path/'fictional.pdf';pdf.write_bytes(b'fictional')
    cfg=tmp_path/'kdb.toml';root=tmp_path/'kdb';protected=tmp_path/'lake'
    base=tmp_path/'reports'
    run=reports.begin(base,pdf,protected=[root,protected],config_path=cfg,root=root)
    run['pdf_sha256']=reports.digest(pdf)
    reports.finish(base,run,artifact=dict(run),summary=dict(run))
    assert reports.previous_protection(base,cfg,root)==[str(root.resolve()),str(protected.resolve())]
    if mismatch=='config':cfg=tmp_path/'other.toml'
    if mismatch=='root':root=tmp_path/'other-kdb'
    if mismatch=='directory':
        moved=tmp_path/'moved-reports';base.rename(moved);base=moved
    if mismatch=='digest':
        path=base/'runs'/run['run_id']/'manifest.json';path.write_text('{}')
    before={p:p.read_bytes() for p in base.rglob('*') if p.is_file()}
    with pytest.raises(ValueError):reports.previous_protection(base,cfg,root)
    assert {p:p.read_bytes() for p in base.rglob('*') if p.is_file()}==before


def junction(link, target):
    result = subprocess.run(['cmd.exe', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_redirected_runs_rejected_before_any_write(tmp_path):
    protected = tmp_path / 'protected'
    protected.mkdir()
    base = tmp_path / 'reports'
    base.mkdir()
    junction(base / 'runs', protected)
    with pytest.raises(ValueError):
        reports.begin(base, tmp_path / 'fictional.pdf', protected=[protected])
    assert list(protected.iterdir()) == []
    assert sorted(p.name for p in base.iterdir()) == ['runs']


def test_redirected_run_rejected_on_finish(tmp_path):
    base = tmp_path / 'reports'
    run = reports.begin(base, tmp_path / 'fictional.pdf')
    folder = base / 'runs' / run['run_id']
    (folder / 'manifest.json').unlink()
    folder.rmdir()
    protected = tmp_path / 'protected'
    protected.mkdir()
    junction(folder, protected)
    with pytest.raises(ValueError):
        reports.finish(base, run, error_type='ValueError')
    assert list(protected.iterdir()) == []
    assert json.loads((base / 'latest.json').read_text())['status'] == 'running'
