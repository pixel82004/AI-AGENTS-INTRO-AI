"""Course-compatible lake export without raw-reading an open DuckDB catalog.

The pinned kdb-tools exporter checkpoints then read_bytes()s its own still-open
catalog. Windows denies that second file handle. Copy the logical catalog with
DuckDB's supported COPY FROM DATABASE instead, retaining the official manifest
format, snapshot/data/media checks and the unmodified course restore tool.
No installed dependency is patched. S3 reads retain upstream behavior (untested).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import duckdb
import kdb_tools.export as upstream
from kdb_tools.export import ExportError
from kdb_tools.lake import Lake, LakeConfig, store_for


def _relative(value: str) -> str:
    """Reject paths that could escape a portable export, including Windows forms."""
    value=value.replace('\\','/')
    p=PurePosixPath(value)
    if not value or p.is_absolute() or '..' in p.parts or ':' in value:
        raise ExportError('file path escapes export')
    return str(p)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _data_relative(cfg: LakeConfig, path: str) -> str:
    if cfg.data_path.startswith('s3://'):
        prefix=cfg.data_path.rstrip('/')+'/'
        if not path.startswith(prefix):
            raise ExportError(f'data file {path} is outside the data path {cfg.data_path}')
        relative=path[len(prefix):]
    else:
        try:
            relative=Path(path).resolve().relative_to(Path(cfg.data_path).resolve()).as_posix()
        except ValueError as exc:
            raise ExportError(f'data file {path} is outside the data path {cfg.data_path}') from exc
    return _relative('data/'+relative)


def _empty_destination(dest: Path) -> None:
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ExportError(f'{dest} is not empty; export into a fresh folder')


def export(cfg: LakeConfig, bundle: Path, out: Path, snapshot: int | None=None) -> Path:
    """Export latest logical state into an atomically published official-format folder.

    COPY preserves the DuckLake metadata tables and inlined values while the source
    stays open. The copy's latest snapshot must match the gathered data/media set.
    The catalog's binary layout can differ; hashes describe the actual exported bytes.
    ``bundle`` is intentionally not exported, matching the course API.
    """
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',cfg.team):
        raise ExportError('invalid team identifier for export folder')
    if snapshot is not None and type(snapshot) is not int:
        raise ExportError('snapshot must be an integer')
    out=Path(out).resolve()
    # Stage next to the output root: same volume for atomic directory publication.
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.kdb-export-',dir=out.parent) as temporary:
        work=Path(temporary)
        catalog=work/'catalog.ducklake'
        lake=Lake.open(cfg)
        try:
            lake.con.execute('ATTACH ? AS export_catalog',[str(catalog)])
            lake.con.execute('BEGIN')
            latest=lake.snapshot()
            chosen=latest if snapshot is None else snapshot
            if chosen not in upstream.snapshot_ids(lake):
                raise ExportError(f'snapshot {chosen} does not exist; latest is {latest}')
            if chosen!=latest:
                raise ExportError(f'snapshot {chosen} is not the latest; latest is {latest}')
            dest=out/f'{cfg.team}-{chosen}'
            _empty_destination(dest)
            files={}
            for path in upstream.data_files(lake,chosen):
                relative=_data_relative(cfg,path)
                try:
                    files[relative]=upstream._read(cfg,path)
                except OSError as exc:
                    raise ExportError(f'cannot read data file {path}: {exc}') from exc
            store=store_for(cfg)
            for sha,key in lake.con.execute(
                    f'SELECT sha256,object_key FROM kdb.media AT (VERSION => {chosen})').fetchall():
                relative=_relative('media/'+key.removeprefix('media/'))
                try:
                    data=store.get(key)
                except Exception as exc:
                    raise ExportError(f'cannot read media object {key}: {exc}') from exc
                if _sha(data)!=sha:
                    raise ExportError(f'media object {key} does not match its sha256 {sha}')
                if relative in files and files[relative]!=data:
                    raise ExportError('conflicting file paths in export')
                files[relative]=data
            lake.con.execute('COPY FROM DATABASE __ducklake_metadata_lake TO export_catalog')
            copied=lake.con.execute('SELECT max(snapshot_id) FROM export_catalog.ducklake_snapshot').fetchone()[0]
            if copied!=chosen:
                raise ExportError('catalog changed during export; retry without concurrent writers')
            lake.con.execute('COMMIT')
            lake.con.execute('DETACH export_catalog')
        except BaseException:
            try:
                lake.con.execute('ROLLBACK')
            except duckdb.Error:
                pass
            raise
        finally:
            lake.close()
        files['catalog/'+_relative(Path(cfg.catalog).name)]=catalog.read_bytes()
        package=work/'package'
        package.mkdir()
        for relative,data in files.items():
            target=package/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
        manifest={'team':cfg.team,'snapshot':chosen,'iri_base':cfg.iri_base,
                  'created_at':datetime.now(timezone.utc).isoformat(),
                  'files':{relative:_sha(data) for relative,data in sorted(files.items())}}
        (package/upstream.MANIFEST).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        out.mkdir(parents=True,exist_ok=True)
        _empty_destination(dest)
        if dest.exists():
            dest.rmdir()  # Only empty directories; never remove an existing export.
        os.replace(package,dest)
        return dest
