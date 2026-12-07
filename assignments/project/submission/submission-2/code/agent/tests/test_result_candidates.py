"""M4 generated fiction; no real models or assigned papers."""
import json
from typing import Any
import pytest
from kdb_tools import ground as G, validate as V
from kdbagent import ingest, lake as KL
from kdbagent import ingest_candidates as backend
from test_starter import ctx, initialized, project, paper
from test_training_links import choose, offline
from test_ingest_candidates import make_pdf, scripted
from test_ingest_pipeline import seed_terms

RESULT = 'CopperBot success rate is 42.5 percent.'
CONDITIONS = 'CopperBot uses CopperTask CopperBench CopperSuite CopperArm over 12 trials.'

@pytest.fixture
def result_pdf(ctx):
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.', CONDITIONS],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.', RESULT]])
    seed_terms(ctx, pdf)
    return pdf


def result_choice(prompt, *args) -> dict[str, Any]:
    if 'RESULT_SELECTION:' not in prompt:
        return choose(prompt, *args)
    context = json.loads(prompt.split('CONTEXT:\n')[1])
    assert context['allowed_pages'] == [1, 2, 3]
    assert CONDITIONS in context['source_pages'][1]['text']
    def source(quote): return next(r['id'] for r in context['sources'] if r['quote'] == quote)
    sid = source(CONDITIONS)
    return {'items': [dict(entity='CopperBot', source_id=source(RESULT), format='prose',
        value=42.5, metric='success rate',
        **{slot: {'term': label, 'source_ids': [sid]} for slot, label in
           [('task', 'CopperTask'), ('benchmark', 'CopperBench'), ('suite', 'CopperSuite'), ('embodiment', 'CopperArm')]},
        perturbation=None, trials={'count': 12, 'source_ids': [sid]})]}


def run(ctx, pdf, callback=result_choice, **options):
    model, seen = scripted(callback)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True, training_links=True,
                                        results=True, **options)
    return result, seen


@pytest.fixture
def table_pdf(ctx, request):
    from fpdf import FPDF
    pdf = ctx.root/'papers'/'9901.00001v2.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Copper Study'); doc.set_subject('arXiv:9901.00001v2')
    doc.add_page(); doc.set_font('Helvetica', size=18)
    doc.text(40, 45, 'Fictional Copper Study'); doc.set_font('Helvetica', size=10)
    doc.text(40, 70, 'arXiv:9901.00001v2')
    doc.text(40, 90, 'CopperBot is a fictional robot model.')
    doc.text(40, 105, 'SilverBot is a fictional robot model.')
    for i, name in enumerate(['CopperBot', 'SilverBot']):
        bench = 'OtherSuite' if name == 'SilverBot' and getattr(request,'param','same') == 'different' else 'CopperBench'
        doc.text(40, 125 + i*15, f'{name} uses CopperTask {bench} CopperSuite CopperArm over 12 trials.')
    for left, name in [(40, 'CopperBot'), (330, 'SilverBot')]:
        for y in [190, 220, 250, 280]: doc.line(left, y, left+240, y)
        for x in [left, left+125, left+240]: doc.line(x, 190, x, 280)
        for x, y, text in [(left+8,210,'Model'),(left+133,210,'success rate'),
                           (left+8,240,name),(left+133,240,'42.5'),
                           (left+8,270,'OtherBot'),(left+133,270,'42.5')]:
            doc.text(x, y, text)
    doc.output(str(pdf)); seed_terms(ctx, pdf)
    return pdf


def table_choice(prompt, *args) -> dict[str, Any]:
    if 'RESULT_SELECTION:' not in prompt:
        if 'DATASET_METADATA:' in prompt or 'TRAINING_LINK_SELECTION:' in prompt: return {'items': []}
        out: dict[str, Any] = choose(prompt, *args)
        if 'ENTITY_ROLE_SELECTION:' in prompt:
            sources = json.loads(prompt.split('SOURCES:\n')[1])
            r = next((r for r in sources if r['quote'] == 'SilverBot is a fictional robot model.'), None)
            if r: out['items'].append(dict(entity='SilverBot', role='model', source_id=r['id'], aliases=[]))
        return out
    c = json.loads(prompt.split('CONTEXT:\n')[1]); items = []
    for name, table in zip(['CopperBot', 'SilverBot'], c['detected_tables']):
        def cell(text): return next(r['id'] for r in c['sources'] if r.get('table_id') == table['id'] and r['quote'] == text)
        condition_ref = next(r for r in c['sources'] if r['quote'].startswith(f'{name} uses CopperTask ') and r['quote'].endswith('over 12 trials.'))
        condition = condition_ref['id']
        benchmark = 'OtherSuite' if 'OtherSuite' in condition_ref['quote'] else 'CopperBench'
        items.append(dict(entity=name, source_id=cell('42.5'), format='table', value=42.5, metric='success rate',
            table={'table_id': table['id'], 'row_source_id': cell(name), 'column_source_id': cell('success rate')},
            **{slot: {'term': label, 'source_ids': [condition]} for slot, label in
               [('task','CopperTask'),('benchmark',benchmark),('suite','CopperSuite'),('embodiment','CopperArm')]},
            perturbation=None, trials={'count':12,'source_ids':[condition]}))
    return {'items': items}


@pytest.mark.parametrize('table_pdf',['same','different'],indirect=True)
def test_table_candidates_use_real_cell_geometry_and_populated_writer(ctx, table_pdf, initialized, request):
    result, _ = run(ctx, table_pdf, table_choice)
    facts = [f for f in result.facts if f.kind == 'result']
    assert [(f.entity, f.value) for f in facts] == [('CopperBot',42.5),('SilverBot',42.5)]
    expected_benchmarks = ['copper-bench', 'other-suite' if request.node.callspec.params['table_pdf'] == 'different' else 'copper-bench']
    assert [f.benchmark.rsplit('/',1)[1] for f in facts] == expected_benchmarks
    assert all(f.table_cell is not None and f.quote == '42.5' for f in facts)
    assert result.summary['result_deferred_count'] == 0
    ingest.write_rows(ctx, ingest.register(ctx,table_pdf),result.facts)
    ctx.lake.close(); reopened = KL.open_context(initialized/'kdb.toml', initialized/'kdb')
    try:
        assert reopened.lake.con.execute('select m.title,r.value,r.benchmark from results r join models m on r.model=m.iri order by m.title').fetchall() == [(f.entity,f.value,f.benchmark) for f in facts]
        evidence = [json.loads(r[0]) for r in reopened.lake.con.execute('select evidence from results').fetchall()]
        assert all([r['quote'] for r in refs[:3]] == ['42.5',f.entity,'success rate']
                   for f in facts for refs in evidence if refs[1]['quote'] == f.entity)
        assert all(ref['sha256'] == result.paper.sha256 for refs in evidence for ref in refs)
        assert not V.validate(reopened.root,lake=reopened.lake).findings
        assert not G.ground(reopened.root,lake=reopened.lake,store=reopened.store).findings
    finally: reopened.lake.close()


@pytest.mark.parametrize('line', [
    'CopperBot success rate is 42.5 percent; SilverBot success rate is 17.5 percent.',
    'CopperBot success rate is 42.5 percent and accuracy is 17.5 percent.',
])
def test_ambiguous_prose_numeric_join_is_unresolved(ctx, result_pdf, line):
    make_pdf(result_pdf, [
        ['CopperBot is a fictional robot model.', 'SilverBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.', CONDITIONS],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.', line]])
    def callback(prompt, *args):
        if 'RESULT_SELECTION:' not in prompt: return choose(prompt, *args)
        # Keep the real complete source but deliberately join CopperBot to 17.5.
        surrogate = prompt.replace(line, RESULT)
        out = result_choice(surrogate, *args)
        out['items'][0]['value'] = 17.5
        return out
    result, _ = run(ctx,result_pdf,callback)
    assert not [f for f in result.facts if f.kind == 'result']
    assert 'ambiguous_numeric_binding' in result.summary['result_deferred'][0]['reasons']


@pytest.mark.parametrize('wrong', [False, True, 'single_wrong'])
def test_multiple_benchmarks_conditions_do_not_cross_join(ctx, initialized, wrong):
    conditions = [CONDITIONS, CONDITIONS.replace('CopperBench','OtherSuite').replace('12 trials','24 trials')]
    lines = [f'CopperBot success rate is {v} percent on {bench}.' for v, bench in [(42.5,'CopperBench'),(17.5,'OtherSuite')]]
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'], [conditions[0],lines[0]], [conditions[1],lines[1]]])
    seed_terms(ctx,pdf)
    def callback(prompt, *args):
        if 'RESULT_SELECTION:' not in prompt:
            if 'DATASET_METADATA:' in prompt or 'TRAINING_LINK_SELECTION:' in prompt: return {'items': []}
            return choose(prompt,*args)
        c = json.loads(prompt.split('CONTEXT:\n')[1]); items = []
        def sid(text): return next(r['id'] for r in c['sources'] if r['quote'] == text)
        for i in range(2):
            j = 1-i if wrong else i
            items.append(dict(entity='CopperBot',source_id=sid(lines[i]),format='prose',
                value=[42.5,17.5][i],metric='success rate',
                **{slot:{'term':label,'source_ids':[sid(conditions[j])]} for slot,label in
                    [('task','CopperTask'),('benchmark',['CopperBench','OtherSuite'][j]),
                     ('suite','CopperSuite'),('embodiment','CopperArm')]},
                perturbation=None,trials={'count':[12,24][j],'source_ids':[sid(conditions[j])]}))
        return {'items':items[:1] if wrong == 'single_wrong' else items}
    result,_ = run(ctx,pdf,callback)
    facts = [f for f in result.facts if f.kind == 'result']
    if wrong:
        assert not facts
        assert all('ambiguous_benchmark_binding' in d['reasons'] for d in result.summary['result_deferred'])
    else:
        assert [(f.value,f.benchmark.rsplit('/',1)[1],f.trials) for f in facts] == [(42.5,'copper-bench',12),(17.5,'other-suite',24)]
        ingest.write_rows(ctx,ingest.register(ctx,pdf),result.facts)
        ctx.lake.close(); reopened = KL.open_context(initialized/'kdb.toml',initialized/'kdb')
        try:
            rows = reopened.lake.con.execute('select m.title,r.value,r.benchmark,r.suite,r.task,r.embodiment,r.trials,r.trials_reported from results r join models m on r.model=m.iri order by r.value').fetchall()
            assert [(r[0],r[1],r[2].rsplit('/',1)[1],r[6],r[7]) for r in rows] == [('CopperBot',17.5,'other-suite',24,True),('CopperBot',42.5,'copper-bench',12,True)]
            assert all(r[3].endswith('/copper-suite') and r[4].endswith('/copper-task') and r[5].endswith('/copper-arm') for r in rows)
            assert not V.validate(reopened.root,lake=reopened.lake).findings
            assert not G.ground(reopened.root,lake=reopened.lake,store=reopened.store).findings
        finally: reopened.lake.close()


def test_result_proposal_writes_populated_fictional_lake_then_reopens(ctx, result_pdf, initialized):
    before = ctx.lake.snapshot()
    result, seen = run(ctx, result_pdf)
    assert ctx.lake.snapshot() == before
    assert {f.kind for f in result.facts} == {'model', 'dataset', 'trained_on', 'result'}
    fact = next(f for f in result.facts if f.kind == 'result')
    assert fact.value == 42.5 and fact.trials == 12 and fact.trials_reported is True
    assert fact.page == 3 and {s.page for s in fact.support} == {2}
    assert result.summary['planned_rows']['results'] == 1
    assert result.summary['result_raw_count'] == 1
    assert result.summary['result_proposed_count'] == 1
    assert result.summary['result_processed_page_count'] == 3
    assert result.summary['result_deferred_count'] == 0
    assert result.summary['result_semantics_verified'] is False
    assert result.summary['result_coverage_complete'] is False
    assert seen[-1][0].startswith('RESULT_SELECTION:')
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)
    ingest.write_rows(ctx, ingest.register(ctx, result_pdf), result.facts)
    ctx.lake.close()
    reopened = KL.open_context(initialized/'kdb.toml', initialized/'kdb')
    try:
        assert reopened.lake.con.execute('select value, trials, trials_reported, metric from results').fetchall() == [(42.5, 12, True, 'success rate')]
        assert reopened.lake.con.execute('select count(*) from trained_on').fetchone() == (1,)
        assert reopened.lake.con.execute('select count(*) from datasets').fetchone() == (2,)
        assert reopened.lake.con.execute('select count(*) from models').fetchone() == (1,)
        assert not V.validate(reopened.root, lake=reopened.lake).findings
        assert not G.ground(reopened.root, lake=reopened.lake, store=reopened.store).findings
    finally:
        reopened.lake.close()
