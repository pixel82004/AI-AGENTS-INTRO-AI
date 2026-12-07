"""Incremental tests use only generated fictional PDFs and temporary lakes."""
import json

from fpdf import FPDF
from kdb_tools import ground as G, validate as V
from kdbagent import ingest
from test_starter import ctx, initialized, project, scripted
from test_ingest_pipeline import paper, seed_terms, typed_facts, model_fact


def test_conflicting_claims_preserved_only_equal_conditions_contested(ctx, paper):
    seed_terms(ctx, paper)
    facts = typed_facts()
    facts += [dict(facts[-1], value=43.5, quote=facts[-1]['quote'].replace('42.5', '43.5')),
              dict(facts[-1], suite='OtherSuite', quote=facts[-1]['quote'].replace('CopperSuite', 'OtherSuite'))]
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': facts})[0]), context=32768)
    assert not done.checked.errors
    rows = ctx.lake.con.execute('SELECT iri, value, suite, evidence FROM results').fetchall()
    assert len(rows) == 3
    contested = ctx.lake.con.execute('SELECT claim, disputed_by FROM contested').fetchall()
    assert len(contested) == 1
    equal = {r[0] for r in rows if r[2].endswith('copper-suite')}
    refs = {contested[0][0].split('#')[0], *[x.split('#')[0] for x in contested[0][1]]}
    assert refs == equal
    assert not V.validate(ctx.root, lake=ctx.lake).findings
    assert not G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings
    count = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': facts})[0]), context=32768)
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == count


def test_repeated_numeric_cell_with_enclosing_context_is_grounded(ctx, paper):
    import pdfplumber
    from kdb_tools.locate import find_quote
    seed_terms(ctx, paper)
    with pdfplumber.open(paper) as doc:
        cell = find_quote(doc.pages[0], '42.5')[0]
    original = typed_facts()[-1]
    fact = dict(original, quote='42.5', bbox=cell,
                support=[{'quote': original['quote'], 'page': 1}])
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': [fact]})[0]), context=32768)
    assert not done.checked.errors
    assert ctx.lake.con.execute('SELECT value FROM results').fetchall() == [(42.5,)]


def test_reported_trial_count_requires_and_uses_exact_support(ctx, paper):
    seed_terms(ctx, paper)
    fact = dict(typed_facts()[-1], trials=12, trials_reported=True,
                support=[{'quote': 'CopperBot is evaluated over 12 trials.', 'page': 1}])
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': [fact]})[0]), context=32768)
    assert not done.checked.errors
    assert ctx.lake.con.execute('SELECT trials, trials_reported FROM results').fetchall() == [(12, True)]


def test_positive_trials_require_trial_count_context(ctx, paper):
    seed_terms(ctx, paper)
    fact = dict(typed_facts()[-1], value=42.5, trials=42, trials_reported=True,
                support=[{'quote': '42.5', 'page': 1}])
    with __import__('pytest').raises(ValueError, match='trials|ambiguous'):
        ingest.write_rows(ctx, ingest.register(ctx, paper), [ingest.Fact(**fact)])


def test_structured_claim_keys_do_not_lose_decimal_punctuation(ctx):
    from kdbagent.ingest_evidence import stable_id
    assert stable_id(ctx, 'results', '[42.5]') != stable_id(ctx, 'results', '[425]')


def test_second_paper_leaves_unrelated_rows_and_pages_unchanged(ctx, paper, tmp_path):
    seed_terms(ctx, paper)
    ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': typed_facts()})[0]), context=32768)
    before = {t: ctx.lake.con.execute('SELECT * FROM ' + t + ' ORDER BY iri').fetchall()
              for t in ['models', 'datasets', 'trained_on', 'results', 'contested']}
    pages = {p: p.read_bytes() for p in ctx.root.rglob('*.md') if p.name != 'log.md'}
    first_marked = {p: p.read_bytes() for p in (ctx.root / 'annotated').glob('*.pdf')}
    snap = ctx.lake.snapshot()
    out = tmp_path / '9901.00002.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Silver Study')
    doc.set_subject('arXiv:9901.00002')
    doc.add_page(); doc.set_font('Helvetica', size=10)
    doc.text(60, 90, 'SilverBot is a fictional model.')
    doc.output(str(out))
    second = dict(entity='SilverBot', kind='model', sentence='A second fictional model.',
                  quote='SilverBot is a fictional model.', page=1)
    ingest.ingest(ctx, out, ingest.make_agent(scripted({'facts': [second]})[0]), context=32768)
    for table, rows in before.items():
        after = ctx.lake.con.execute('SELECT * FROM ' + table + ' ORDER BY iri').fetchall()
        assert all(row in after for row in rows)
        if table != 'models':
            assert after == rows
    assert all(p.read_bytes() == content for p, content in pages.items())
    assert all(p.read_bytes() == content for p, content in first_marked.items())
    # Course snapshot diff checks that every changed row has a logged action.
    from kdb_tools.diff import lake_diff
    from kdb_tools.lake import Lake
    cfg = ctx.lake.config
    end = ctx.lake.snapshot()
    ctx.lake.close()
    try:
        report = lake_diff(cfg, ctx.root, snap, end)
    finally:
        ctx.lake = Lake.open(cfg)
    assert not [f for f in report.findings if f.level == 'error']
    for table, changes in report.extra['tables'].items():
        assert not changes['removed'] and not changes['changed']
        if table not in ('papers', 'models', 'kdb.media'):
            assert not changes['added']
        for row in changes['added']:
            assert row['actions']
    assert not V.validate(ctx.root, lake=ctx.lake).findings
    assert not G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings
