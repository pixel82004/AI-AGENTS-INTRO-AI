"""Independent item association through original validator, writer and reopen."""
import json
import pytest
from kdb_tools import ground as G, validate as V
from kdbagent import ingest, lake as KL
from test_starter import ctx, initialized, project, paper
from test_result_stages import run, offline
from test_result_candidates import CONDITIONS
from test_ingest_candidates import make_pdf
from test_ingest_pipeline import seed_terms
from test_training_links import choose


@pytest.mark.parametrize('swapped',[False,True])
def test_two_complete_primaries_get_separate_associated_conditions_and_original_writer(ctx, initialized, swapped):
    conditions = [CONDITIONS, CONDITIONS.replace('CopperBench','OtherSuite').replace('12 trials','24 trials')]
    lines = [f'CopperBot success rate is {v} percent on {bench}.'
             for v,bench in [(42.5,'CopperBench'),(17.5,'OtherSuite')]]
    pdf = make_pdf(ctx.root/'papers'/'9901.00001v2.pdf', [
        ['CopperBot is a fictional robot model.'], [conditions[0],lines[0]], [conditions[1],lines[1]]])
    seed_terms(ctx,pdf)
    contexts, condition_primaries = [], []
    def callback(prompt,*args):
        if not any(label in prompt for label in ('RESULT_PRIMARY_SELECTION:', 'RESULT_ITEM_CONDITIONS:')):
            if 'DATASET_METADATA:' in prompt or 'TRAINING_LINK_SELECTION:' in prompt: return {'items':[]}
            return choose(prompt,*args)
        c = json.loads(prompt.split('CONTEXT:\n')[1])
        contexts.append(c)
        def sid(text): return next(r['id'] for r in c['sources'] if r['quote'] == text)
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            return {'items':[dict(entity='CopperBot',source_id=sid(lines[i]),format='prose',
                value=[42.5,17.5][i],metric='success rate',table=None) for i in range(2)]}
        primary = c['untrusted_primary_proposal']
        condition_primaries.append(primary)
        i = 0 if primary['value'] == 42.5 else 1
        j = 1-i if swapped else i
        ref = sid(conditions[j])
        return dict(**{slot:{'term':label,'source_ids':[ref]} for slot,label in
            [('task','CopperTask'),('benchmark',['CopperBench','OtherSuite'][j]),
             ('suite','CopperSuite'),('embodiment','CopperArm')]},
            perturbation=None,trials={'count':[12,24][j],'source_ids':[ref]})
    result, seen = run(ctx,pdf,callback)
    assert [p['value'] for p in condition_primaries] == [42.5,17.5]
    assert all(c['sources'] == contexts[0]['sources'] and c['source_pages'] == contexts[0]['source_pages']
               and c['allowed_pages'] == [1,2,3] for c in contexts)
    assert len(contexts) == 3
    assert result.summary['result_requested_stage_count'] == result.summary['result_processed_stage_count'] == 3
    facts = [f for f in result.facts if f.kind == 'result']
    if swapped:
        assert not facts
        assert all('ambiguous_benchmark_binding' in d['reasons'] for d in result.summary['result_deferred'])
        return
    assert [(f.value,f.benchmark.rsplit('/',1)[1],f.trials) for f in facts] == [
        (42.5,'copper-bench',12),(17.5,'other-suite',24)]
    assert [(p['value'],p['source_id']) for p in condition_primaries] == [
        (s['value'],s['source_id']) for s in result.summary['result_selections']]
    ingest.write_rows(ctx,ingest.register(ctx,pdf),result.facts)
    ctx.lake.close()
    reopened = KL.open_context(initialized/'kdb.toml',initialized/'kdb')
    try:
        rows = reopened.lake.con.execute('select value,benchmark,trials,trials_reported from results order by value').fetchall()
        assert [(r[0],r[1].rsplit('/',1)[1],r[2],r[3]) for r in rows] == [
            (17.5,'other-suite',24,True),(42.5,'copper-bench',12,True)]
        assert not V.validate(reopened.root,lake=reopened.lake).findings
        assert not G.ground(reopened.root,lake=reopened.lake,store=reopened.store).findings
    finally: reopened.lake.close()
