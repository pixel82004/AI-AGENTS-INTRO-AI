"""Save grounded answers only after action/checker validation in a disposable lake."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from kdb_tools.actions import Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.lake import Lake, LakeConfig
from kdb_tools.tools import KdbTools

from .citations import CitationError, resolve

ANALYSIS = 'https://kdb.aegean.ai/vla/classes/analysis'


class AnalysisError(ValueError):
    pass


def _ident(value):
    return '"' + value.replace('"', '""') + '"'


@contextmanager
def _staging_context(ctx):
    """Clone table values via SQL, not a locked catalog-file copy.

    Baseline rows/logs are copied only into the disposable verification lake.
    The candidate itself is written with the normal UpsertObjects action. The
    original media store is shared read-only: an analysis writes no new media.
    """
    with tempfile.TemporaryDirectory(prefix='kdb-analysis-stage-') as directory:
        tmp = Path(directory)
        root = tmp / 'kdb'
        root.mkdir()
        for path in ctx.root.rglob('*.md'):
            rel = path.relative_to(ctx.root)
            if '.git' in rel.parts:
                continue
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        cfg = LakeConfig(catalog=tmp / 'stage.ducklake', data_path=str(tmp / 'data'),
                         team=ctx.team, iri_base=ctx.iri_base)
        staged = Lake.open(cfg)
        try:
            tables = ctx.lake.con.execute(
                "SELECT table_schema, table_name FROM information_schema.tables "
                "WHERE table_catalog='lake' AND table_schema IN ('main','kdb') ORDER BY table_schema, table_name"
            ).fetchall()
            with staged.transaction():
                for schema, table in tables:
                    name = _ident(schema) + '.' + _ident(table)
                    columns = ctx.lake.con.execute(f'DESCRIBE {name}').fetchall()
                    staged.con.execute(f'CREATE SCHEMA IF NOT EXISTS {_ident(schema)}')
                    definition = ', '.join(f'{_ident(c[0])} {c[1]}' for c in columns)
                    staged.con.execute(f'CREATE TABLE {name} ({definition})')
                    cursor = ctx.lake.con.execute(f'SELECT * FROM {name}')
                    insert = f'INSERT INTO {name} VALUES ({", ".join("?" for _ in columns)})'
                    while rows := cursor.fetchmany(1000):
                        staged.con.executemany(insert, rows)
            yield replace(ctx, root=root, lake=staged, now=None)
        finally:
            staged.close()


def _preflight(ctx, params, target):
    with _staging_context(ctx) as staged:
        action = UpsertObjects()
        plan = action.dry_run(staged, params)
        action.submit(staged, params, plan)
        checked = KdbTools(staged.root, ctx=staged).check_pages([target])
        if checked.errors or checked.warnings:
            problems = checked.errors + checked.warnings
            raise AnalysisError('Analysis was not saved: ' + '; '.join(
                f'{p.rule}: {p.message}' for p in problems))


def save_answer(ctx, question: str, answer) -> str:
    """A refusal/invalid source leaves rows and snapshots untouched in the real lake."""
    if not question.strip():
        raise AnalysisError('A saved analysis needs a nonempty question.')
    if not answer.answerable or not answer.claims:
        raise AnalysisError('A refusal or unsupported answer cannot be saved as a grounded analysis.')
    try:
        refs = resolve(ctx, answer)
        tools = KdbTools(ctx.root, ctx=ctx)
        evidence, seen = [], set()
        for ref in refs:
            row = tools.get_object(ref.object)
            raw = row['evidence'][ref.evidence_index]
            key = json.dumps(raw, sort_keys=True, ensure_ascii=False)
            if key not in seen:
                evidence.append(raw)
                seen.add(key)
        drew_on = list(dict.fromkeys(ref.object for ref in refs))
        body = '\n'.join(c.text for c in answer.claims)
        identity = json.dumps({'question': question, 'answer': body, 'drew_on': drew_on,
                               'evidence': evidence}, sort_keys=True, ensure_ascii=False)
        iri = ctx.iri_base + 'analyses/' + hashlib.sha256(identity.encode('utf-8')).hexdigest()[:24]
        params = {'class_iri': ANALYSIS, 'rows': [{'iri': iri, 'title': question.strip()[:160],
                  'question': question, 'answer': body, 'drew_on': drew_on, 'evidence': evidence}]}
        action = UpsertObjects()
        original_plan = action.dry_run(ctx, params)
        _preflight(ctx, params, 'analyses/' + iri)
        # The action rejects a stale original plan if another writer changed any
        # relevant state during the isolated checks. Never use a fresh unchecked plan.
        action.submit(ctx, params, original_plan)
        return iri
    except (CitationError, Failed, ValueError) as exc:
        if isinstance(exc, AnalysisError):
            raise
        raise AnalysisError('Analysis was not saved: ' + str(exc)) from exc
