"""Real DuckLake, generated fictional PDF, unchanged course restore/check tools."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from kdb_tools import validate as V, ground as G
from kdb_tools.export import restore, RestoreError, ExportError
from kdb_tools.lake import Lake, store_for, load_config
from kdbagent import ingest, cli, lake as KL
from test_starter import (ctx, initialized, paper, project, seed_robotics_terms,
                          scripted, FACT, write_rows)


@pytest.fixture
def populated(ctx, paper, monkeypatch):
    seed_robotics_terms(ctx)
    monkeypatch.setattr(ingest,'write_rows',write_rows)
    done=ingest.ingest(ctx,paper,ingest.make_agent(scripted({'facts':[FACT]})[0]),context=32768)
    assert not done.checked.errors
    return ctx


def adapter():
    return importlib.import_module('kdbagent.exporting')


def test_export_while_source_catalog_is_open_roundtrips(populated, initialized, tmp_path, monkeypatch):
    mod=adapter();cfg=KL.lake_config(initialized/'kdb.toml')
    before=populated.lake.snapshot()
    populated.lake.close()  # The CLI opens its own connection; DuckLake forbids duplicate attachments.
    # Reproduce the Windows sharing restriction deterministically on every OS.
    original=Path.read_bytes
    def protected(path):
        if path.resolve()==Path(cfg.catalog).resolve():
            raise PermissionError('source catalog is already open')
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',protected)
    destination=mod.export(cfg,initialized/'kdb',tmp_path/'drive')
    manifest=json.loads((destination/'manifest.json').read_text())
    assert manifest['snapshot']==before
    assert manifest['team']==cfg.team
    source=Lake.open(cfg)
    try:
        assert source.snapshot()==before
        assert source.con.execute('SELECT value FROM results').fetchall()==[(53.7,)]
    finally: source.close()
    restore(destination,tmp_path/'restored')
    # Use the generated public config, as the grader/check commands do. The
    # upstream Python return value has a Windows mixed-separator path defect.
    restored=load_config(tmp_path/'restored/kdb.toml')
    lake=Lake.open(restored)
    try:
        assert lake.snapshot()==before
        assert lake.con.execute('SELECT value FROM results').fetchall()==[(53.7,)]
        assert lake.con.execute('SELECT count(*) FROM kdb.media').fetchone()[0]==2
        assert all(store_for(restored).exists(k) for (k,) in lake.con.execute('SELECT object_key FROM kdb.media').fetchall())
        assert not V.validate(initialized/'kdb',lake=lake).findings
        assert not G.ground(initialized/'kdb',lake=lake,store=store_for(restored)).findings
    finally: lake.close()


def test_tampered_export_rejected_before_restore_writes(populated, initialized, tmp_path):
    populated.lake.close()
    destination=adapter().export(KL.lake_config(initialized/'kdb.toml'),initialized/'kdb',tmp_path/'drive')
    manifest=json.loads((destination/'manifest.json').read_text())
    relative=next(k for k in manifest['files'] if k.startswith('media/'))
    (destination/relative).write_bytes(b'tampered fixture')
    target=tmp_path/'restored'
    with pytest.raises(RestoreError,match='hash'):
        restore(destination,target)
    assert not target.exists()


def test_media_hash_failure_does_not_publish(populated, initialized, tmp_path, monkeypatch):
    populated.lake.close()
    mod=adapter()
    monkeypatch.setattr(mod,'store_for',lambda _:SimpleNamespace(get=lambda key:b'incorrect fixture'))
    out=tmp_path/'drive'
    with pytest.raises(ExportError,match='sha256'):
        mod.export(KL.lake_config(initialized/'kdb.toml'),initialized/'kdb',out)
    assert not out.exists() or not any(out.iterdir())


def test_nonlatest_snapshot_rejected_without_publish(populated, initialized, tmp_path):
    populated.lake.close()
    with pytest.raises(ExportError,match='latest'):
        adapter().export(KL.lake_config(initialized/'kdb.toml'),initialized/'kdb',tmp_path/'drive',snapshot=0)
    assert not (tmp_path/'drive').exists()


def test_existing_export_not_overwritten(populated, initialized, tmp_path):
    populated.lake.close()
    mod=adapter();cfg=KL.lake_config(initialized/'kdb.toml')
    destination=mod.export(cfg,initialized/'kdb',tmp_path/'drive')
    before=(destination/'manifest.json').read_bytes()
    with pytest.raises(ExportError,match='not empty'):
        mod.export(cfg,initialized/'kdb',tmp_path/'drive')
    assert (destination/'manifest.json').read_bytes()==before


def test_external_parquet_and_deletes_roundtrip(populated, initialized, tmp_path):
    # Auxiliary fictional table exercises non-inlined storage and delete files.
    populated.lake.con.execute('CREATE TABLE fixture_bulk AS SELECT range AS n FROM range(10000)')
    populated.lake.con.execute('DELETE FROM fixture_bulk WHERE n < 25')
    expected=populated.lake.con.execute('SELECT count(*),min(n),max(n),sum(n) FROM fixture_bulk').fetchall()
    snapshot=populated.lake.snapshot()
    populated.lake.close()
    destination=adapter().export(KL.lake_config(initialized/'kdb.toml'),initialized/'kdb',tmp_path/'drive')
    manifest=json.loads((destination/'manifest.json').read_text())
    assert any(k.startswith('data/') for k in manifest['files'])
    restore(destination,tmp_path/'restored')
    restored=Lake.open(load_config(tmp_path/'restored/kdb.toml'))
    try:
        assert restored.snapshot()==snapshot
        assert restored.con.execute('SELECT count(*),min(n),max(n),sum(n) FROM fixture_bulk').fetchall()==expected
    finally: restored.close()


def test_publication_failure_leaves_no_partial_export(populated, initialized, tmp_path, monkeypatch):
    mod=adapter();populated.lake.close()
    def fail_replace(*args): raise PermissionError('simulated publication failure')
    monkeypatch.setattr(mod.os,'replace',fail_replace)
    with pytest.raises(PermissionError,match='publication'):
        mod.export(KL.lake_config(initialized/'kdb.toml'),initialized/'kdb',tmp_path/'drive')
    assert not list((tmp_path/'drive').glob('*/manifest.json'))
    assert not list(tmp_path.glob('.kdb-export-*'))


def test_cli_reports_export_permission_error(initialized, tmp_path, monkeypatch, capsys):
    def fail(*a,**k): raise PermissionError('fixture export permission denied')
    monkeypatch.setattr(cli,'export',fail)
    status=cli.main(['--config',str(initialized/'kdb.toml'),'--kdb',str(initialized/'kdb'),
                     'export',str(tmp_path/'drive')])
    assert status==1
    assert 'fixture export permission denied' in capsys.readouterr().err
