"""No-model first-ten partial export, official restore, and metadata-only proof.

Assigned rows/PDFs are consumed only inside this program and supplied checks.
Reports contain counts, hashes, status and operational paths, never row payloads.
Uses the existing fail-closed ingestion lock for every source-lake connection.
"""
from __future__ import annotations

import collections
import contextlib
import datetime
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

SETUP = Path(__file__).resolve().parent
ROOT = SETUP.parent
AGENT = ROOT / 'agent'
BUILD = SETUP / 'local-library-20261206'
OUT = SETUP / 'submission-first-ten-20261206'
sys.path.insert(0, str(AGENT))
from run_local_library import exclusive
from kdb_tools.lake import Lake, load_config, store_for
from kdb_tools.export import restore
from kdb_tools import validate as V, ground as G

TABLES = ('papers', 'models', 'datasets', 'trained_on', 'results', 'contested', 'analyses', 'computations')
EXPECTED = dict(zip(TABLES, (7, 17, 0, 0, 0, 0, 0, 0)))


def require(ok, status):
    if not ok:
        raise RuntimeError(status)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encoded(value):
    def special(x):
        if isinstance(x, bytes):
            return {'type': 'bytes', 'hex': x.hex()}
        return {'type': type(x).__qualname__, 'value': str(x)}
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=special).encode('utf-8')


def inventory(directory):
    """Hash filenames too: entity-bearing bundle paths never enter reports."""
    result = {}
    for path in sorted(directory.rglob('*')):
        require(not path.is_symlink(), 'redirected_source_file')
        if path.is_file():
            require(path.resolve().is_relative_to(directory.resolve()), 'source_path_escape')
            key = sha(path.relative_to(directory).as_posix().encode())
            result[key] = {'sha256': file_sha(path), 'bytes': path.stat().st_size}
    return result


def baseline():
    path = SETUP / 'local-ollama/paper-trial/source-before.json'
    source = json.loads(path.read_text())['source_hashes']
    require(len(source) == 157, 'original_baseline_count_mismatch')
    bad = sum(not (AGENT / p).is_file() or file_sha(AGENT / p) != h for p, h in source.items())
    require(bad == 0, 'original_baseline_changed')
    return {'files': len(source), 'changed': bad, 'baseline_sha256': file_sha(path),
            'file_hash_manifest_sha256': sha(encoded(source))}


def disk_state():
    # Exclude live database catalog bytes: the supported logical state is audited below.
    return {'bundle': inventory(BUILD / 'kdb'), 'data': inventory(BUILD / 'lake/data'),
            'config_sha256': file_sha(BUILD / 'kdb.toml'),
            'operational_files': {sha(p.name.encode()): file_sha(p)
                                  for p in sorted(BUILD.glob('*.json'))}}


def table_digest(lake, schema, table):
    # Fetch inside the user's program only. Canonicalize every field and duplicate row.
    cursor = lake.con.execute(f'SELECT * FROM "{schema}"."{table}"')
    structure = [(d[0], str(d[1])) for d in cursor.description]
    rows = sorted(encoded(row) for row in cursor.fetchall())
    h = hashlib.sha256(encoded(structure) + b'\n')
    for row in rows:
        h.update(len(row).to_bytes(8, 'big'))
        h.update(row)
    return {'rows': len(rows), 'sha256': h.hexdigest(), 'schema_sha256': sha(encoded(structure))}


def holdout_check(lake, bundle):
    held = file_sha(bundle / 'papers/2510.13626.pdf')
    matches = 0
    checked = 0
    ontology = G.O.load_ontology(G.B.load(bundle))
    for table, columns in G.evidence_columns(ontology):
        require(table in TABLES, 'unexpected_instance_evidence_table')
        have = G.lake_columns(lake, table)
        for col in columns:
            if col not in have:
                continue
            # Names originate in the supplied ontology, not user input.
            for (value,) in lake.con.execute(f'SELECT "{col}" FROM "{table}"').fetchall():
                if value is None:
                    continue
                refs = json.loads(value) if isinstance(value, str) else value
                require(isinstance(refs, list), 'invalid_evidence_list')
                for ref in refs:
                    checked += 1
                    matches += ref.get('sha256') == held
    require(matches == 0, 'instance_evidence_cites_holdout')
    return {'instance_refs_checked': checked, 'holdout_matches': matches,
            'holdout_sha256': held, 'seed_ontology_citations_allowed': True}


def inspect_lake(config, bundle, checks=False):
    cfg = load_config(config)
    require(cfg is not None, 'missing_lake_config')
    lake = Lake.open(cfg)
    try:
        discovered = lake.con.execute("SELECT table_name FROM information_schema.tables WHERE table_catalog='lake' AND table_schema='main' ORDER BY table_name").fetchall()
        require({r[0] for r in discovered} == set(TABLES), 'unexpected_instance_tables')
        tables = {table: table_digest(lake, 'main', table) for table in TABLES}
        require({t: v['rows'] for t, v in tables.items()} == EXPECTED, 'unexpected_partial_corpus_counts')
        system = {table: table_digest(lake, 'kdb', table) for table in ('action_log', 'media')}
        media = []
        store = store_for(cfg)
        for expected, key, length in lake.con.execute('SELECT sha256,object_key,bytes FROM kdb.media').fetchall():
            data = store.get(key)
            actual = sha(data)
            require(actual == expected and len(data) == length, 'media_bytes_mismatch')
            media.append({'key_sha256': sha(key.encode()), 'sha256': actual, 'bytes': len(data)})
        result = {'snapshot': lake.snapshot(), 'instance_tables': tables, 'system_tables': system,
                  'media_objects': sorted(media, key=lambda x: (x['key_sha256'], x['sha256'])),
                  'holdout': holdout_check(lake, bundle)}
        if checks:
            for name, report in (('validation', V.validate(bundle, lake=lake)),
                                 ('grounding', G.ground(bundle, lake=lake, store=store))):
                result[name] = {'errors': report.errors, 'warnings': report.warnings,
                                'findings': len(report.findings), 'checked': report.extra.get('checked')}
                require(not report.findings, 'supplied_' + name + '_findings')
        return result
    finally:
        lake.close()


def write_report(report):
    path = OUT / 'verification.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=False)
    start = time.monotonic()
    report = {'status': 'running', 'scope': 'real_first_ten_partial_library', 'model_calls': 0,
              'complete_papers': 0, 'first_ten_status': {'saved_partial': 7, 'failed': 3},
              'initial_eligible_papers': 30, 'registered_original_pdfs_allowed': 31,
              'legacy_paper10_state_preserved': True,
              'paper10_actual_result': 'first-ten-ten-continuation-result.json',
              'python': sys.version, 'packages': {n: importlib.metadata.version(n) for n in ('duckdb', 'kdb-tools', 'physical-ai-kdb')},
              'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    phase = 'preflight'
    try:
        # No inference/network permitted in this process. DuckDB may load installed extensions.
        def deny_network(*args, **kwargs):
            raise RuntimeError('python_network_disabled')
        socket.create_connection = deny_network
        socket.socket.connect = deny_network
        report['main_before'] = baseline()
        phase = 'source_exclusive'
        with exclusive(BUILD):
            report['source_disk_before'] = disk_state()
            cfg = load_config(BUILD / 'kdb.toml')
            require(Path(cfg.catalog).resolve().is_relative_to(BUILD.resolve()), 'source_catalog_escape')
            require(Path(cfg.data_path).resolve().is_relative_to(BUILD.resolve()), 'source_store_escape')
            phase = 'source_before'
            report['source_before'] = inspect_lake(BUILD / 'kdb.toml', BUILD / 'kdb', checks=True)
            bundle = OUT / 'kdb'
            shutil.copytree(BUILD / 'kdb', bundle)
            report['matching_bundle_manifest'] = inventory(bundle)
            require(report['matching_bundle_manifest'] == report['source_disk_before']['bundle'], 'bundle_copy_mismatch')
            # The source connection has CLOSED before the CLI opens its own connection.
            phase = 'actual_cli_export'
            command = [str(AGENT / '.venv/Scripts/python.exe'), '-m', 'kdbagent.cli', '--config',
                       str(BUILD / 'kdb.toml'), '--kdb', str(BUILD / 'kdb'), 'export', str(OUT / 'export')]
            env = os.environ.copy()
            for key in list(env):
                if any(token in key.upper() for token in ('API_KEY', 'API_TOKEN', 'OPENROUTER', 'OPENAI')):
                    env.pop(key, None)
            scratch = Path('C:/Users/clane/AppData/Local/hermes/cache/scratch/first-ten-export')
            scratch.mkdir(exist_ok=True)
            env.update(TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
            done = subprocess.run(command, cwd=AGENT, env=env, capture_output=True, timeout=300)
            report['export_cli'] = {'command': command, 'exit_code': done.returncode,
                                    'stdout_sha256': sha(done.stdout), 'stderr_sha256': sha(done.stderr)}
            require(done.returncode == 0, 'export_cli_failed')
            destinations = list((OUT / 'export').glob('*/manifest.json'))
            require(len(destinations) == 1, 'export_manifest_count')
            exported = destinations[0].parent
            manifest = json.loads(destinations[0].read_text())
            report['export_path'] = str(exported)
            report['official_manifest_sha256'] = file_sha(destinations[0])
            report['export_manifest_files'] = len(manifest['files'])
            for relative, expected in manifest['files'].items():
                path = (exported / relative).resolve()
                require(path.is_relative_to(exported.resolve()), 'export_path_escape')
                require(file_sha(path) == expected, 'export_file_hash_mismatch')
            require(manifest['snapshot'] == report['source_before']['snapshot'], 'export_snapshot_mismatch')
            phase = 'official_restore'
            restored = OUT / 'restored'
            require(not restored.exists(), 'restore_target_not_fresh')
            # Ignore the upstream mixed-separator return object; use its generated public config.
            restore(exported, restored)
            report['restore'] = {'api': 'kdb_tools.export.restore', 'fresh_target': True,
                                 'config': str(restored / 'kdb.toml'), 'opened_via': 'kdb_tools.lake.load_config'}
            phase = 'restored_populated_checks'
            report['restored'] = inspect_lake(restored / 'kdb.toml', bundle, checks=True)
            phase = 'source_after'
            report['source_after'] = inspect_lake(BUILD / 'kdb.toml', BUILD / 'kdb', checks=True)
            report['source_disk_after'] = disk_state()
            require(report['source_before'] == report['source_after'], 'source_logical_state_changed')
            require(report['source_disk_before'] == report['source_disk_after'], 'source_files_changed')
            require(report['source_before'] == report['restored'], 'restore_logical_or_media_mismatch')
            require(inventory(bundle) == report['matching_bundle_manifest'], 'matching_bundle_changed')
            report['main_after'] = baseline()
            require(report['main_before'] == report['main_after'], 'original_main_changed')
            report['comparisons'] = {name: True for name in (
                'all_eight_instance_table_rows_and_schemas', 'action_log_rows_and_schema', 'media_registry_rows_and_schema',
                'actual_store_media_bytes_and_lengths', 'snapshot', 'matching_bundle_file_hashes',
                'source_logical_unchanged', 'source_bundle_and_data_unchanged', 'source_operational_files_unchanged',
                'original_157_baseline_files_unchanged', 'official_export_manifest_hashes', 'instance_evidence_excludes_holdout')}
        report['status'] = 'verified_partial_export_restore'
        report['seconds'] = round(time.monotonic() - start, 3)
        report['finished_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_report(report)
        print(json.dumps({'status': report['status'], 'snapshot': report['restored']['snapshot'],
                          'counts': EXPECTED, 'media_objects': len(report['restored']['media_objects']),
                          'export_path': report['export_path'], 'restored_config': report['restore']['config'],
                          'matching_bundle': str(OUT / 'kdb'), 'proof': str(OUT / 'verification.json')}))
        return 0
    except BaseException as exc:
        report.update(status='failed', phase=phase, error_type=type(exc).__name__,
                      traceback=[{'file': Path(f.filename).name, 'line': f.lineno, 'function': f.name}
                                 for f in traceback.extract_tb(exc.__traceback__)],
                      seconds=round(time.monotonic() - start, 3))
        write_report(report)
        print(json.dumps({'status': 'failed', 'phase': phase, 'error_type': type(exc).__name__, 'proof': str(OUT / 'verification.json')}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
