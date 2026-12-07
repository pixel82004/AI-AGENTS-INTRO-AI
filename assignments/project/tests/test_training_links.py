"""M3 generated fiction only: diagnostic then explicit isolated writer acceptance."""
import json
import pytest
from pydantic_ai import models
from kdb_tools import ground as G, validate as V
from kdbagent import ingest, lake as KL
from kdbagent import ingest_candidates as backend
from test_starter import ctx, initialized, project, paper
from test_ingest_candidates import make_pdf, scripted
from test_ingest_pipeline import seed_terms


@pytest.mark.parametrize('missing', ['collection', 'role', 'association', 'dataset_response', 'link_response'])
def test_missing_required_support_is_deferred_not_invented(ctx, training_pdf, missing):
    def incomplete(prompt, *args):
        out = choose(prompt, *args)
        if 'DATASET_METADATA:' in prompt:
            if missing == 'collection':
                out['items'][0]['collection'] = []
            if missing == 'dataset_response':
                out['items'] = [i for i in out['items'] if i['entity'] != 'CopperData']
        if 'TRAINING_LINK_SELECTION:' in prompt:
            if missing == 'role': out['items'][0]['role'] = None
            if missing == 'association': out['items'][0]['association'] = None
            if missing == 'link_response': out['items'] = []
        return out
    result, _ = run(ctx, training_pdf, incomplete)
    assert not [f for f in result.facts if f.kind == 'trained_on']
    reasons = [d['reason'] for d in result.artifact['training_deferred']]
    expected = {'collection': 'missing_collection', 'role': 'missing_role',
                'association': 'missing_association', 'dataset_response': 'dataset_not_selected',
                'link_response': 'association_not_selected'}[missing]
    assert expected in reasons
    if missing in ('collection', 'dataset_response'):
        assert not [f for f in result.facts if f.kind == 'dataset' and f.entity == 'CopperData']
    assert result.summary['incomplete'] and result.semantic_review_pending
    assert ctx.lake.con.execute('select count(*) from trained_on').fetchone() == (0,)


def test_training_scan_supplies_nonkeyword_collection_evidence(ctx, tmp_path):
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.', 'CopperData is a fictional dataset.'],
        ['Acquired with synthetic simulation.'],
        ['CopperBot uses CopperData for pretraining.']])
    seed_terms(ctx, pdf)
    def callback(prompt, *_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        if 'ENTITY_ROLE_SELECTION' in prompt:
            sources = json.loads(prompt.split('SOURCES:\n')[1])
            return {'items': [dict(entity=n, role=role, source_id=r['id'], aliases=[])
                for n, role in [('CopperBot', 'model'), ('CopperData', 'dataset')]
                for r in sources if r['quote'] == n + ' is a fictional ' + ('robot model.' if role == 'model' else 'dataset.')]}
        context = json.loads(prompt.split('CONTEXT:\n')[1])
        def source(quote): return next(r['id'] for r in context['sources'] if r['quote'] == quote)
        if 'DATASET_METADATA:' in prompt:
            method = source('Acquired with synthetic simulation.')
            return {'items': [dict(entity='CopperData', source_ids=[source('CopperData is a fictional dataset.')],
                collection=[{'term': 'synthetic simulation', 'source_ids': [method]}], embodiments=[], tasks=[], modalities=[])]}
        assert context['source_pages'][1]['text'] == 'Acquired with synthetic simulation.'
        data = context['dataset_facts'][0]
        assert data['page'] == 1 and data['support'][0]['page'] == 2
        relation = source('CopperBot uses CopperData for pretraining.')
        return {'items': [dict(entity='CopperBot', dataset='CopperData', source_ids=[relation],
            association='training', role={'term': 'pretraining', 'source_ids': [relation]})]}
    result, _ = run(ctx, pdf, callback)
    assert result.summary['planned_rows']['trained_on'] == 1
    data = next(f for f in result.facts if f.kind == 'dataset')
    assert [data.page] + [s.page for s in data.support] == [1, 2]


def test_distinct_dataset_names_must_not_merge_under_normalization(ctx, training_pdf):
    def callback(prompt, *args):
        out = choose(prompt, *args)
        if 'DATASET_METADATA:' in prompt:
            # Both names occur literally in these generated source bytes.
            out['items'].append(dict(out['items'][0], entity='Copper-Data'))
        if 'ENTITY_ROLE_SELECTION' in prompt:
            sources = json.loads(prompt.split('SOURCES:\n')[1])
            source = next((r for r in sources if 'Copper-Data' in r['quote']), None)
            if source:
                out['items'].append(dict(entity='Copper-Data', source_id=source['id'], role='dataset', aliases=[]))
        return out
    # Keep title/header fixed while adding a truly distinct printed dataset name.
    make_pdf(training_pdf, [
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',
         'Copper-Data is a distinct dataset; CopperData is not Copper-Data.'],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.']])
    # Use the existing literal source spanning both names, never invented quotes.
    def bound(prompt, *args):
        out = callback(prompt, *args)
        if 'DATASET_METADATA:' in prompt:
            context = json.loads(prompt.split('CONTEXT:\n')[1])
            out['items'][-1]['source_ids'] = [next(r['id'] for r in context['sources'] if 'Copper-Data' in r['quote'])]
        return out
    with pytest.raises(ValueError, match='normalized-name collision'):
        run(ctx, training_pdf, bound)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


@pytest.fixture
def training_pdf(ctx):
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.'],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.']])
    seed_terms(ctx, pdf)
    return pdf


def choose(prompt, *_):
    if 'TITLE_SELECTION' in prompt:
        return {'selected_id': 1}
    if 'ENTITY_ROLE_SELECTION' in prompt:
        sources = json.loads(prompt.split('SOURCES:\n')[1])
        items = []
        for name, role in [('CopperBot', 'model'), ('CopperData', 'dataset'), ('EvalData', 'dataset')]:
            source = next((r for r in sources if name in r['quote']), None)
            if source:
                items.append(dict(entity=name, role=role, source_id=source['id'], aliases=[]))
        return {'items': items}
    context = json.loads(prompt.split('CONTEXT:\n')[1])
    sources = context['sources']
    def ref(quote):
        return next(r['id'] for r in sources if r['quote'] == quote)
    def term(label, source):
        iri = next(t['iri'] for t in context['terms'] if label in t['labels'])
        return {'term': iri, 'source_ids': [source]}
    if 'DATASET_METADATA' in prompt:
        return {'items': [dict(entity=name, source_ids=[source], collection=[term('synthetic simulation', source)],
                              embodiments=[], tasks=[], modalities=[])
                         for name in ['CopperData', 'EvalData']
                         for source in [ref(name + ' is a dataset collected by synthetic simulation.')]]}
    assert 'TRAINING_LINK_SELECTION' in prompt
    # Prior phase evidence AND actual full original page text must be present.
    assert {p['page'] for p in context['source_pages']} == {1, 2, 3}
    assert 'CopperData is a dataset collected by synthetic simulation.' in context['source_pages'][1]['text']
    assert isinstance(context['dataset_facts'], list)
    return {'items': [dict(entity='CopperBot', dataset=name, source_ids=[source], association=association,
                          role=term('pretraining', source) if association == 'training' else None)
                     for name, association, source in [
                         ('CopperData', 'training', ref('CopperBot uses the CopperData dataset for pretraining.')),
                         ('EvalData', 'evaluation_only', ref('CopperBot uses the EvalData dataset for evaluation only.'))]]}


def run(ctx, pdf, callback=choose, **options):
    model, seen = scripted(callback)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True, training_links=True, **options)
    return result, seen


def test_source_backed_training_diagnostic_then_explicit_writer_reopen(ctx, training_pdf, initialized):
    before = ctx.lake.snapshot()
    actions = ctx.lake.con.execute('select count(*) from kdb.action_log').fetchone()
    result, seen = run(ctx, training_pdf)
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute('select count(*) from kdb.action_log').fetchone() == actions
    assert ctx.lake.con.execute('select count(*) from datasets').fetchone() == (0,)
    assert {f.kind for f in result.facts} == {'model', 'dataset', 'trained_on'}
    links = [f for f in result.facts if f.kind == 'trained_on']
    assert len(links) == 1 and links[0].dataset == 'CopperData'
    assert links[0].role.endswith('/roles/pretraining')
    assert result.summary['planned_rows']['datasets'] == 2
    assert result.summary['planned_rows']['trained_on'] == 1
    assert result.summary['training_links'] is True
    assert result.summary['training_coverage_complete'] is False
    assert result.artifact['training_deferred'] == []
    assert result.artifact['training_evaluation_only'][0]['dataset'] == 'EvalData'
    assert result.semantic_review_pending and not result.complete
    assert len(seen) == 6  # title + 3 role pages + dataset + training
    # Only this synthetic acceptance test explicitly invokes the existing writer.
    registered = ingest.register(ctx, training_pdf)
    rows = ingest.write_rows(ctx, registered, result.facts)
    assert rows
    # Repeat all mentions/definitions/links: existing writer must link/dedup.
    ingest.write_rows(ctx, registered, result.facts + result.facts)
    # A second fictional paper repeats the same exact entities and relation.
    # Existing writer identity linkage must reuse the original model/dataset IRIs.
    from fpdf import FPDF

    second_path = ctx.root/'papers'/'9901.00002v1.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Cobalt Study'); doc.set_subject('arXiv:9901.00002v1')
    for n, lines in enumerate([
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.'],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.']]):
        doc.add_page()
        if n == 0:
            doc.set_font('Helvetica', size=18); doc.text(50, 60, 'Fictional Cobalt Study')
            doc.set_font('Helvetica', size=10); doc.text(50, 90, 'arXiv:9901.00002v1')
        doc.set_font('Helvetica', size=10)
        for i, line in enumerate(lines): doc.text(50, 130 + i*16, line)
    doc.output(str(second_path))
    second, _ = run(ctx, second_path)
    ingest.write_rows(ctx, ingest.register(ctx, second_path), second.facts)
    ctx.lake.close()
    reopened = KL.open_context(initialized/'kdb.toml', initialized/'kdb')
    try:
        con = reopened.lake.con
        assert con.execute('select count(*) from models').fetchone() == (1,)
        assert con.execute('select count(*) from papers').fetchone() == (2,)
        assert con.execute('select title from datasets order by title').fetchall() == [('CopperData',), ('EvalData',)]
        assert con.execute('select m.title, d.title, t.role from trained_on t join models m on t.model=m.iri join datasets d on t.dataset=d.iri').fetchall() == [('CopperBot', 'CopperData', links[0].role)]
        stored = json.loads(con.execute("select evidence from datasets where title='CopperData'").fetchone()[0])
        assert any(r['page'] == 2 and 'synthetic simulation' in r['quote'] for r in stored)
        assert len({r['sha256'] for r in stored}) == 2
        assert not V.validate(reopened.root, lake=reopened.lake).findings
        assert not G.ground(reopened.root, lake=reopened.lake, store=reopened.store).findings
    finally:
        reopened.lake.close()
