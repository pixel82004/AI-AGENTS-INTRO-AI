"""Fictional RED/GREEN extraction-to-original-writer boundary."""
import pytest
from kdbagent import ingest
from kdbagent.lake import open_context
from test_starter import ctx, initialized, project, scripted
from test_ingest_pipeline import paper, model_fact


def test_writer_entity_mismatch_retries_before_persistence(ctx, paper, initialized):
    bad = model_fact(entity_override=True)
    bad.pop('entity_override')
    bad['entity'] = 'CopperBot Expanded'
    good = model_fact()
    model, seen = scripted({'facts': [bad]}, {'facts': [good]})
    result = ingest.ingest(ctx, paper, ingest.make_agent(model, retries=1), context=32768)
    assert seen and any('entity/alias' in str(s) for s in seen)
    assert len(result.rows) == 2
    ctx.lake.close()
    reopened = open_context(initialized / 'kdb.toml', initialized / 'kdb')
    try:
        assert reopened.lake.con.execute('SELECT title FROM models').fetchall() == [('CopperBot',)]
        assert not ingest.check(reopened, result.rows).errors
    finally:
        reopened.lake.close()


def test_unsupported_entity_never_reaches_writer(ctx, paper):
    bad = dict(model_fact(), entity='CopperBot Expanded')
    model, seen = scripted({'facts': [bad]})
    with pytest.raises(Exception, match='retries|entity/alias'):
        ingest.ingest(ctx, paper, ingest.make_agent(model, retries=1), context=32768)
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone()[0] == 0
    assert seen


def test_configured_cli_retries_missing_collection_then_writes(ctx, paper, initialized, monkeypatch):
    from kdb_tools import config, validate, ground
    from kdbagent import cli
    from test_ingest_pipeline import seed_terms, typed_facts
    seed_terms(ctx, paper)
    ctx.lake.close()
    dataset = typed_facts()[1]
    bad = dict(dataset, collection=[])
    model, seen = scripted({'facts': [bad]}, {'facts': [model_fact(), dataset]})
    monkeypatch.setattr(config, 'model_from', lambda cfg: model)
    assert cli.main(['--config', str(initialized / 'kdb.toml'), '--kdb', str(initialized / 'kdb'),
                     'ingest', str(paper), '--pages-per-chunk', '1']) == 0
    assert seen and any('collection' in str(s) for s in seen)
    reopened = open_context(initialized / 'kdb.toml', initialized / 'kdb')
    try:
        assert reopened.lake.con.execute('SELECT title FROM models').fetchall() == [('CopperBot',)]
        assert reopened.lake.con.execute('SELECT title FROM datasets').fetchall() == [('CopperData',)]
        assert not validate.validate(reopened.root, lake=reopened.lake).errors
        assert not ground.ground(reopened.root, lake=reopened.lake, store=reopened.store).errors
    finally:
        reopened.lake.close()
