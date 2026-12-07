"""Semantic checks use fictional PDFs/terms only; never call a real model."""
import pytest
from kdbagent import ingest
from kdbagent.ingest_rows import Planner
from test_ingest_pipeline import (ctx, initialized, project, paper, seed_terms,
                                  typed_facts, model_fact)


def test_robot_term_is_not_a_benchmark(ctx, paper):
    seed_terms(ctx, paper)
    planner = Planner(ctx, ingest.Paper(paper, 'synthetic'))
    refs = [{'quote': 'CopperArm CopperBench'}]
    with pytest.raises(ValueError, match='benchmark.*embodiment|benchmark.*slot'):
        planner.term('CopperArm', 'robotics', refs, slot='benchmark')
    assert planner.term('CopperBench', 'robotics', refs, slot='benchmark').endswith('/copper-bench')


@pytest.mark.parametrize('index,change,slot', [
    (-1, {'benchmark': 'CopperArm'}, 'benchmark'),
    (-1, {'embodiment': 'CopperBench'}, 'embodiment'),
    (-1, {'task': 'CopperSuite'}, 'task'),
    (-1, {'suite': 'CopperTask'}, 'suite'),
    (1, {'collection': ['pretraining'], 'quote': 'CopperBot uses CopperData for pretraining.'}, 'collection'),
    (2, {'role': 'synthetic simulation', 'support': [{'quote': 'CopperData is collected by synthetic simulation.', 'page': 1}]}, 'role'),
])
def test_writer_rejects_wrong_slot_before_any_rows(ctx, paper, index, change, slot):
    seed_terms(ctx, paper)
    registered = ingest.register(ctx, paper)
    data = dict(typed_facts()[index], **change)
    with pytest.raises(ValueError, match=slot + ' slot'):
        ingest.write_rows(ctx, registered, [ingest.Fact(**data), ingest.Fact(**typed_facts()[1])])
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone() == (0,)
    assert ctx.lake.con.execute('SELECT count(*) FROM datasets').fetchone() == (0,)


@pytest.mark.parametrize('index,change,field', [
    (1, {'collection': []}, 'collection'),
    (2, {'dataset': None}, 'dataset'),
    (2, {'role': ' '}, 'role'),
    (-1, {'value': None}, 'value'),
    (-1, {'metric': ' '}, 'metric'),
    *[(-1, {field: None}, field) for field in ('task', 'benchmark', 'suite', 'embodiment')],
    (-1, {'trials_reported': None}, 'trials_reported'),
    (-1, {'trials': 12, 'trials_reported': False}, 'trials'),
    (-1, {'trials': None, 'trials_reported': True}, 'trials'),
])
def test_generic_schema_accepts_but_contract_rejects_required_fields(index, change, field):
    from kdbagent import ingest_preflight
    fact = ingest.Fact(**dict(typed_facts()[index], **change))
    with pytest.raises(ValueError, match=field) as caught:
        ingest_preflight.check_fact_contract(fact)
    assert caught.value.kind == fact.kind
    assert field in caught.value.errors


def test_contract_accepts_valid_definitions_and_links_without_cross_chunk_lookup():
    from kdbagent import ingest_preflight
    for data in typed_facts():
        assert ingest_preflight.check_fact_contract(ingest.Fact(**data)) is None


def state(ctx):
    import hashlib
    from kdbagent.ingest_rows import CLASSES, read_table
    return {'files': {str(p.relative_to(ctx.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in ctx.root.rglob('*') if p.is_file()},
            'rows': {table: read_table(ctx, table) for table in CLASSES},
            'snapshot': ctx.lake.snapshot(),
            'actions': ctx.lake.con.execute('SELECT * FROM kdb.action_log').fetchall()}


def test_preflight_plans_whole_paper_and_contests_without_side_effects(ctx, paper, monkeypatch):
    from kdbagent import ingest_preflight, ingest_rows
    seed_terms(ctx, paper)
    registered = ingest.register(ctx, paper)
    before = state(ctx)
    def forbidden(*args, **kwargs):
        pytest.fail('preflight must not annotate or invoke actions')
    monkeypatch.setattr(ingest_rows, 'annotate_refs', forbidden)
    monkeypatch.setattr(ingest_rows.UpsertObjects, 'dry_run', forbidden)
    monkeypatch.setattr(ingest_rows.UpsertObjects, 'submit', forbidden)
    data = typed_facts()
    conflict = dict(data[-1], value=43.5, quote=data[-1]['quote'].replace('42.5', '43.5'))
    # Relation deliberately precedes definitions, as it can across extraction chunks.
    facts = [ingest.Fact(**f) for f in [data[2], data[-1], conflict, data[1], data[0]]]
    report = ingest_preflight.preflight_rows(ctx, registered, facts)
    assert report['counts'] == {'papers': 1, 'models': 1, 'datasets': 1,
                                'trained_on': 1, 'results': 2, 'contested': 1}
    assert len(report['pending']) == 7
    assert state(ctx) == before


@pytest.mark.parametrize('change,message', [({'bbox': [0, 0, 1, 1]}, 'evidence'),
                                            ({'benchmark': 'CopperArm'}, 'benchmark slot'),
                                            ({'collection': []}, 'collection')])
def test_preflight_rejection_has_no_side_effects(ctx, paper, change, message):
    from kdbagent import ingest_preflight
    seed_terms(ctx, paper)
    registered = ingest.register(ctx, paper)
    before = state(ctx)
    index = 1 if 'collection' in change else -1
    with pytest.raises(ValueError, match=message):
        ingest_preflight.preflight_rows(ctx, registered, [ingest.Fact(**dict(typed_facts()[index], **change))])
    assert state(ctx) == before


def metadata_page(ctx, rel, **metadata):
    import yaml
    target = ctx.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('---\n' + yaml.safe_dump(metadata) + '---\nSynthetic metadata fixture.\n', encoding='utf-8')


@pytest.mark.parametrize('edge', ['broader_path', 'broader_relative', 'broader_iri', 'in_scheme'])
def test_custom_extension_inherits_slot_from_real_metadata(ctx, paper, edge):
    seed_terms(ctx, paper)
    metadata_page(ctx, 'ontology/copper/ontology.md', type='Ontology',
                  base_iri='https://example.invalid/copper/', extends=['/ontology/robotics/ontology.md'])
    references = {'broader_path': ('broader', ['/ontology/robotics/benchmarks/copper-bench.md']),
                  'broader_relative': ('broader', ['../../robotics/benchmarks/copper-bench.md']),
                  'broader_iri': ('broader', ['https://kdb.aegean.ai/robotics/benchmarks/copper-bench']),
                  'in_scheme': ('in_scheme', 'https://kdb.aegean.ai/robotics/benchmarks/copper-bench')}
    key, value = references[edge]
    metadata_page(ctx, 'ontology/copper/concepts/unlisted.md', type='Term',
                  iri='https://example.invalid/copper/concepts/unlisted', pref_label='UnlistedCopper',
                  **{key: value})
    planner = Planner(ctx, ingest.Paper(paper, 'synthetic'))
    assert planner.term('UnlistedCopper', 'robotics', [{'quote': 'UnlistedCopper'}],
                        slot='benchmark').endswith('/unlisted')


@pytest.mark.parametrize('metadata,message', [
    ({}, 'deferred benchmark slot'),
    ({'broader': ['/ontology/robotics/benchmarks/missing.md']}, 'unresolved'),
    ({'broader': ['/ontology/robotics/concepts/unlisted.md']}, 'cyclic'),
    ({'in_scheme': 'https://example.invalid/no-such-scheme'}, 'unresolved'),
    ({'broader': ['/ontology/robotics/embodiments/copper-arm.md']}, 'benchmark slot rejects'),
])
def test_unclassified_or_wrong_ancestry_is_not_invented(ctx, paper, metadata, message):
    seed_terms(ctx, paper)
    metadata_page(ctx, 'ontology/robotics/concepts/unlisted.md', type='Term',
                  iri='https://kdb.aegean.ai/robotics/concepts/unlisted', pref_label='UnlistedCopper',
                  **metadata)
    planner = Planner(ctx, ingest.Paper(paper, 'synthetic'))
    with pytest.raises(ValueError, match=message):
        planner.term('UnlistedCopper', 'robotics', [{'quote': 'UnlistedCopper'}], slot='benchmark')


def test_preflight_preserves_pending_alias_collision_check(ctx, paper):
    from kdbagent.ingest_preflight import preflight_rows
    registered = ingest.register(ctx, paper)
    before = state(ctx)
    # The second definition uses a model alias as a dataset title. A real quote
    # proves spelling, not that two incompatible entity identities may share it.
    model = ingest.Fact(**dict(model_fact(), quote='CopperBot also goes by CB.', aliases=['CB']))
    seed_terms(ctx, paper)
    dataset = ingest.Fact(**dict(typed_facts()[1], entity='CB',
                                support=[{'quote': 'CopperBot also goes by CB.', 'page': 1}]))
    before = state(ctx)
    with pytest.raises(ValueError, match='already belongs to models'):
        preflight_rows(ctx, registered, [model, dataset])
    assert state(ctx) == before


def test_preflight_does_not_bypass_immutable_paper_mapping(ctx, paper):
    from dataclasses import replace
    from kdbagent.ingest_preflight import preflight_rows
    registered = ingest.register(ctx, paper)
    ingest.write_rows(ctx, registered, [ingest.Fact(**model_fact())])
    before = state(ctx)
    with pytest.raises(ValueError, match='immutable media mapping'):
        preflight_rows(ctx, replace(registered, sha256='different'), [])
    assert state(ctx) == before


def test_preflight_links_pending_model_alias_and_later_dataset(ctx, paper):
    from kdbagent.ingest_preflight import preflight_rows
    seed_terms(ctx, paper)
    registered = ingest.register(ctx, paper)
    before = state(ctx)
    model = ingest.Fact(**dict(model_fact(), quote='CopperBot also goes by CB.', aliases=['CB']))
    link = ingest.Fact(**dict(typed_facts()[2], entity='CB',
                             support=[{'quote': 'CopperBot also goes by CB.', 'page': 1}]))
    report = preflight_rows(ctx, registered, [link, model, ingest.Fact(**typed_facts()[1])])
    rows = report['pending']
    model_iri = next(iri for table, iri in rows if table == 'models')
    link_row = next(row for (table, _), row in rows.items() if table == 'trained_on')
    assert link_row['model'] == model_iri
    assert report['counts']['datasets'] == report['counts']['models'] == report['counts']['trained_on'] == 1
    assert state(ctx) == before
