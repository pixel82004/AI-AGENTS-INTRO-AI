"""Durable local question history, separate from grounded analyses in the lake."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import subprocess
import uuid

SCHEMA = '''
CREATE TABLE IF NOT EXISTS question_runs (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, question TEXT NOT NULL,
    answer_json TEXT NOT NULL, model TEXT NOT NULL, usage_json TEXT NOT NULL,
    conversation_json TEXT NOT NULL, git_commit TEXT, lake_snapshot INTEGER,
    error TEXT, git_dirty INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS run_citations (
    run_id TEXT NOT NULL REFERENCES question_runs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL, arxiv_id TEXT, citation_json TEXT NOT NULL,
    PRIMARY KEY(run_id, position)
);
CREATE INDEX IF NOT EXISTS cited_paper ON run_citations(arxiv_id, run_id);
CREATE TABLE IF NOT EXISTS run_operations (
    run_id TEXT PRIMARY KEY REFERENCES question_runs(id) ON DELETE CASCADE,
    operations_json TEXT NOT NULL
);
'''


def git_state(bundle: Path) -> tuple[str | None, bool]:
    """Record provenance without inventing a commit for an untracked project."""
    try:
        commit = subprocess.check_output(['git', '-C', str(bundle), 'rev-parse', 'HEAD'],
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(['git', '-C', str(bundle), 'status', '--porcelain'],
                                             stderr=subprocess.DEVNULL, text=True).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, True


class History:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute('PRAGMA foreign_keys=ON')
        con.executescript(SCHEMA)
        return con

    def record(self, *, question: str, answer: dict, citations: list[dict], model: str,
               usage: dict, conversation: list, commit: str | None, snapshot: int,
               error: str | None = None, dirty: bool = False, operations: dict | None = None) -> str:
        ident = uuid.uuid4().hex
        encode = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False)
        con = self._connect()
        try:
            with con:
                con.execute('INSERT INTO question_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                            [ident, datetime.now(timezone.utc).isoformat(), question, encode(answer),
                             model, encode(usage), encode(conversation), commit, snapshot, error, int(dirty)])
                con.executemany('INSERT INTO run_citations VALUES (?, ?, ?, ?)',
                                [(ident, i, c.get('arxiv_id'), encode(c)) for i, c in enumerate(citations)])
                if operations is not None:
                    con.execute('INSERT INTO run_operations VALUES (?, ?)', [ident, encode(operations)])
        finally:
            con.close()
        return ident

    def update_operations(self, ident: str, operations: dict, error: str | None = None):
        """Keep the accepted answer/provenance while recording requested action outcomes."""
        con = self._connect()
        try:
            with con:
                con.execute('INSERT OR REPLACE INTO run_operations VALUES (?, ?)',
                            [ident, json.dumps(operations, ensure_ascii=False, allow_nan=False)])
                con.execute('UPDATE question_runs SET error=? WHERE id=?', [error, ident])
        finally:
            con.close()

    def entries(self, *, paper: str | None = None, limit: int = 50, offset: int = 0) -> list[dict]:
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError('History limit must be 1..1000 and offset must be nonnegative.')
        # Reading an unused history does not create a new file.
        if not self.path.exists():
            return []
        con = self._connect()
        try:
            where = ('WHERE EXISTS (SELECT 1 FROM run_citations c WHERE c.run_id=q.id AND c.arxiv_id=?)'
                     if paper is not None else '')
            args = ([paper] if paper is not None else []) + [limit, offset]
            rows = con.execute(f'SELECT q.* FROM question_runs q {where} '
                               'ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?', args).fetchall()
            out = []
            for row in rows:
                refs = [json.loads(r[0]) for r in con.execute(
                    'SELECT citation_json FROM run_citations WHERE run_id=? ORDER BY position', [row['id']])]
                out.append({'id': row['id'], 'created_at': row['created_at'], 'question': row['question'],
                            'answer': json.loads(row['answer_json']), 'citations': refs, 'model': row['model'],
                            'usage': json.loads(row['usage_json']),
                            'conversation': json.loads(row['conversation_json']), 'commit': row['git_commit'],
                            'snapshot': row['lake_snapshot'], 'dirty': bool(row['git_dirty']), 'error': row['error']})
                operation = con.execute('SELECT operations_json FROM run_operations WHERE run_id=?', [row['id']]).fetchone()
                out[-1]['operations'] = json.loads(operation[0]) if operation else {}
            return out
        finally:
            con.close()
