"""Atomic, fail-closed reports for read-only candidate diagnostics, not ingest caches."""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition,message):
    if not condition: raise ValueError(message)


def write_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,indent=2),encoding='utf-8')
        os.replace(temporary,path)
    finally: temporary.unlink(missing_ok=True)


def _scope(obj):
    require(obj.get('candidate_only') is True and obj.get('completed_paper') is False
            and obj.get('semantic_review_pending') is True
            and obj.get('types_verified') is False and obj.get('aliases_verified') is False,
            'candidate-only incomplete scope required')


@contextmanager
def _lock(base,fail_closed=False):
    path=base/'publish.lock';handle=path.open('x',encoding='utf-8');completed=False
    try:
        yield
        completed=True
    finally:
        handle.close()
        if completed or not fail_closed: path.unlink()


def _paths(base, identifier=None):
    """Reject pre-existing redirected output ancestors before touching status."""
    paths=[base/'runs',base/'latest.json',base/'publish.lock']
    if identifier is not None:
        require(isinstance(identifier,str) and re.fullmatch('[a-f0-9]{32}',identifier),
                'invalid run ID')
        folder=base/'runs'/identifier
        paths.extend([folder]+[folder/name for name in
                     ('manifest.json','artifact.json','summary.json')])
    for path in paths:
        require(path.resolve()==path,'candidate output path is redirected')


def previous_protection(base,config_path,root):
    """Read-only recovery: only a bound, linked prior CLI publication is trusted.

    A malformed config is not permission to initialize an arbitrary directory.
    This record is local provenance, not authentication against a hostile writer.
    """
    base=Path(base).resolve()
    _paths(base)
    require(not (base/'publish.lock').exists(),'candidate publisher lock exists')
    latest=json.loads((base/'latest.json').read_text(encoding='utf-8'))
    identifier=latest.get('run_id');_paths(base,identifier)
    path=base/'runs'/identifier/'manifest.json'
    require(digest(path)==latest.get('manifest_sha256'),'manifest digest mismatch')
    manifest=json.loads(path.read_text(encoding='utf-8'))
    require(manifest=={k:v for k,v in latest.items() if k!='manifest_sha256'},'latest manifest mismatch')
    _scope(manifest)
    require(manifest.get('report_format')==2,'unsupported candidate report format')
    require(manifest.get('report_directory')==str(base)
            and manifest.get('config_path')==str(Path(config_path).resolve())
            and manifest.get('kdb_root')==str(Path(root).resolve()),'untrusted report directory')
    protected=manifest.get('protected_directories')
    require(isinstance(protected,list) and protected and all(isinstance(p,str) for p in protected),
            'missing trusted protected directories')
    return protected


def _inputs(base,inputs):
    for source in inputs:
        if source is None:continue
        source=Path(source).resolve()
        require(source not in (base/'latest.json',base/'publish.lock')
                and not source.is_relative_to(base/'runs'),
                'candidate report output collides with input')


def _existing_report(base):
    path=base/'latest.json'
    if not path.exists():return
    latest=json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(latest,dict),'existing latest is not a candidate report')
    identifier=latest.get('run_id');_paths(base,identifier)
    require(identifier is not None,'existing latest is not a candidate report')
    _scope(latest)
    require(latest.get('status') in ('running','success','failed')
            and latest.get('eligible_for_ingestion') is False,'invalid existing report status')
    manifest=base/'runs'/identifier/'manifest.json'
    require(json.loads(manifest.read_text(encoding='utf-8'))==
            {k:v for k,v in latest.items() if k!='manifest_sha256'},'existing report manifest mismatch')
    if 'manifest_sha256' in latest:
        require(digest(manifest)==latest['manifest_sha256'],'manifest digest mismatch')


def begin(base,pdf,*,protected=(),config_path=None,root=None):
    base=Path(base).resolve();pdf=Path(pdf).resolve()
    for directory in protected:
        directory=Path(directory).resolve()
        require(not base.is_relative_to(directory)
                and not directory.is_relative_to(base/'runs')
                and not any(path.resolve().is_relative_to(directory) for path in
                            (base/'runs',base/'latest.json',base/'publish.lock')),
                'candidate report directory overlaps protected data')
    _paths(base)
    _inputs(base,(pdf,config_path))
    _existing_report(base)
    base.mkdir(parents=True,exist_ok=True)
    run={'report_format':2,'run_id':uuid.uuid4().hex,'pdf_path':str(pdf),'pdf_sha256':None,'status':'running',
         'candidate_only':True,'completed_paper':False,'semantic_review_pending':True,
         'types_verified':False,'aliases_verified':False,'eligible_for_ingestion':False}
    if config_path is not None and root is not None:
        run.update(config_path=str(Path(config_path).resolve()),kdb_root=str(Path(root).resolve()),
                   report_directory=str(base),
                   protected_directories=[str(Path(p).resolve()) for p in protected])
    with _lock(base,fail_closed=True):
        _paths(base,run['run_id'])
        _inputs(base,(pdf,config_path))
        _existing_report(base)
        # Invalidate old success before PDF bytes, credentials or model construction.
        write_json(base/'latest.json',run)
        folder=base/'runs'/run['run_id'];folder.mkdir(parents=True)
        write_json(folder/'manifest.json',run)
    return run


def finish(base,run,*,artifact=None,summary=None,error_type=None):
    base=Path(base).resolve()
    _paths(base,run['run_id'])
    _inputs(base,(run['pdf_path'],run.get('config_path')))
    with _lock(base):
        _paths(base,run['run_id'])
        latest=json.loads((base/'latest.json').read_text(encoding='utf-8'))
        require(latest.get('run_id')==run['run_id'] and latest.get('status')=='running',
                'attempt is no longer current or has already finished')
        folder=base/'runs'/run['run_id']
        manifest={**run,'status':'failed' if error_type is not None else 'success'}
        if error_type is not None:
            # Never persist exception messages/HTTP bodies/credentials.
            manifest['error_type']=str(error_type)
        else:
            if not isinstance(artifact,dict) or not isinstance(summary,dict):
                raise ValueError('missing candidate report')
            current=digest(run['pdf_path'])
            require(run.get('pdf_sha256')==current,'PDF changed before publication')
            for obj in (artifact,summary):
                _scope(obj)
                require(obj.get('run_id')==run['run_id'] and obj.get('pdf_sha256')==current
                        and obj.get('pdf_path')==run['pdf_path'],'candidate run/PDF linkage mismatch')
            artifact={**artifact,'eligible_for_ingestion':False}
            summary={**summary,'eligible_for_ingestion':False}
            write_json(folder/'artifact.json',artifact)
            write_json(folder/'summary.json',summary)
            manifest['artifact_sha256']=digest(folder/'artifact.json')
            manifest['summary_sha256']=digest(folder/'summary.json')
        write_json(folder/'manifest.json',manifest)
        write_json(base/'latest.json',{**manifest,'manifest_sha256':digest(folder/'manifest.json')})
    return folder


def load_latest(base,*,expected_run=None):
    """Read verified diagnostic output only; never authorize ingestion/cache reuse."""
    base=Path(base).resolve()
    _paths(base)
    require(not (base/'publish.lock').exists(),'candidate publisher lock exists')
    with _lock(base):
        return _load_latest_locked(base,expected_run=expected_run)


def _load_latest_locked(base,*,expected_run=None):
    latest=json.loads((base/'latest.json').read_text(encoding='utf-8'))
    require(latest.get('report_format')==2,'unsupported candidate report format')
    identifier=latest.get('run_id')
    require(isinstance(identifier,str) and re.fullmatch('[a-f0-9]{32}',identifier),'invalid run ID')
    require(expected_run is None or identifier==expected_run,'requested run is not latest')
    require(latest.get('status')=='success','latest candidate attempt did not succeed')
    folder=base/'runs'/identifier
    require(digest(folder/'manifest.json')==latest.get('manifest_sha256'),'manifest digest mismatch')
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    require(manifest=={k:v for k,v in latest.items() if k!='manifest_sha256'},'latest manifest mismatch')
    _scope(manifest)
    require(manifest.get('eligible_for_ingestion') is False,'diagnostic is not an ingest authorization')
    require(digest(manifest['pdf_path'])==manifest['pdf_sha256'],'PDF digest mismatch')
    objects=[]
    for name in ('artifact','summary'):
        path=folder/(name+'.json')
        require(digest(path)==manifest.get(name+'_sha256'),name+' digest mismatch')
        obj=json.loads(path.read_text(encoding='utf-8'));_scope(obj)
        require(obj.get('run_id')==identifier and obj.get('pdf_sha256')==manifest['pdf_sha256']
                and obj.get('pdf_path')==manifest['pdf_path'] and obj.get('eligible_for_ingestion') is False,
                name+' linkage mismatch')
        objects.append(obj)
    return objects[0],objects[1],manifest
