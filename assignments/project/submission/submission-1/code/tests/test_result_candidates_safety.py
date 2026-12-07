"""M4 regression coverage: existing literal guards, not invented RED evidence."""
import json
import pytest
from kdbagent import ingest_candidates as backend
from test_starter import ctx, initialized, project, paper
from test_result_candidates import (result_pdf, result_choice, table_pdf, table_choice, run, offline)


@pytest.mark.parametrize('missing', ['value','metric','task','benchmark','suite','embodiment','trials'])
def test_missing_result_fields_defer_without_trial_absence_claim(ctx,result_pdf,missing):
    def callback(prompt,*args):
        out = result_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt: out['items'][0][missing] = None
        return out
    result,_ = run(ctx,result_pdf,callback)
    assert not [f for f in result.facts if f.kind == 'result']
    reasons = result.summary['result_deferred'][0]['reasons']
    assert ('missing_trials_without_absence_audit' if missing == 'trials' else 'missing_'+missing) in reasons
    assert result.summary['result_coverage_complete'] is False
    assert result.summary['result_semantics_verified'] is False
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


@pytest.mark.parametrize('change', ['unknown_source','boolean_source','unknown_model','fraction_scale',
    'invented_metric','invented_trials','boolean_trials','unsupported_slot','unknown_condition_source'])
def test_supplied_wrong_result_provenance_hard_fails(ctx,result_pdf,change):
    def callback(prompt,*args):
        out = result_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt:
            item = out['items'][0]
            if change == 'unknown_source': item['source_id'] = 999999
            elif change == 'boolean_source': item['source_id'] = True
            elif change == 'unknown_model': item['entity'] = 'ImaginaryBot'
            elif change == 'fraction_scale': item['value'] = 0.425
            elif change == 'invented_metric': item['metric'] = 'accuracy'
            elif change == 'invented_trials': item['trials']['count'] = 100
            elif change == 'boolean_trials': item['trials']['count'] = True
            elif change == 'unsupported_slot': item['task']['term'] = 'CopperArm'
            elif change == 'unknown_condition_source': item['benchmark']['source_ids'] = [999999]
        return out
    with pytest.raises((ValueError,RuntimeError)):
        run(ctx,result_pdf,callback)
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


@pytest.mark.parametrize('change',['wrong_row','neighbor_header','neighbor_value','fake_table','boolean_anchor','claimed_prose'])
def test_table_wrong_anchors_rejected_not_repaired(ctx,table_pdf,change):
    def callback(prompt,*args):
        out = table_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt:
            item = out['items'][0]
            c = json.loads(prompt.split('CONTEXT:\n')[1])
            if change == 'wrong_row':
                item['table']['row_source_id'] = next(r['id'] for r in c['sources'] if r.get('table_id') == 1 and r['quote'] == 'OtherBot')
            elif change == 'neighbor_header': item['table']['column_source_id'] = out['items'][1]['table']['column_source_id']
            elif change == 'neighbor_value': item['source_id'] = out['items'][1]['source_id']
            elif change == 'fake_table': item['table']['table_id'] = 999999
            elif change == 'boolean_anchor': item['table']['row_source_id'] = True
            elif change == 'claimed_prose': item['format'] = 'prose'; item['table'] = None
        return out
    with pytest.raises((ValueError,RuntimeError)):
        run(ctx,table_pdf,callback)
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


def test_empty_result_selection_is_not_an_absence_audit(ctx,result_pdf):
    def callback(prompt,*args):
        return {'items':[]} if 'RESULT_SELECTION:' in prompt else result_choice(prompt,*args)
    result,_ = run(ctx,result_pdf,callback)
    assert result.summary['result_proposed_count'] == result.summary['result_raw_count'] == 0
    assert result.summary['result_unaddressed_source_ids']
    assert result.summary['result_coverage_complete'] is False


@pytest.mark.parametrize('trial_text', [
    'CopperBot uses CopperTask CopperBench CopperSuite CopperArm over 12 trials and 24 trials.',
    'CopperBot uses CopperTask CopperBench CopperSuite CopperArm over 12 trials; SilverBot uses 24 trials.',
])
def test_ambiguous_trial_count_is_deferred(ctx,result_pdf,trial_text):
    from test_ingest_candidates import make_pdf
    from test_result_candidates import CONDITIONS, RESULT
    make_pdf(result_pdf, [
        ['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',trial_text],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',RESULT]])
    def callback(prompt,*args):
        out = result_choice(prompt.replace(trial_text,CONDITIONS),*args)
        if 'RESULT_SELECTION:' in prompt: out['items'][0]['trials']['count'] = 24
        return out
    result,_ = run(ctx,result_pdf,callback)
    assert result.summary['result_proposed_count'] == 0
    assert 'ambiguous_trials_binding' in result.summary['result_deferred'][0]['reasons']


def test_table_missing_metric_deferred_with_geometry_still_checked(ctx,table_pdf):
    def callback(prompt,*args):
        out = table_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt:
            for item in out['items']: item['metric'] = None
        return out
    result,_ = run(ctx,table_pdf,callback)
    assert result.summary['result_proposed_count'] == 0
    assert all('missing_metric' in d['reasons'] for d in result.summary['result_deferred'])


def test_source_backed_perturbation_preserves_conditions_and_exact_quote(ctx):
    from test_ingest_candidates import make_pdf
    from test_ingest_pipeline import seed_terms
    from test_result_candidates import CONDITIONS, RESULT
    from kdb_tools.seed import seed_action
    from kdb_tools.report import Report
    from kdbagent import ingest
    result_pdf = ctx.root/'papers'/'9901.00001v2.pdf'
    text = CONDITIONS.replace('over 12 trials','under CameraNoise over 12 trials')
    make_pdf(result_pdf,[['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',text],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',RESULT]])
    seed_terms(ctx,result_pdf)
    spec = {'domain':'robotics','base_iri':'https://kdb.aegean.ai/robotics/',
        'title':'robotics','description':'Fictional perturbation.','papers':{'fiction':result_pdf.stem},
        'terms':[{'kind':'perturbations','slug':'camera-noise','pref_label':'CameraNoise',
                  'scope':[{'text':'Fictional definition.','quote':{'paper':'fiction','page':1,
                      'text':'CopperBot is a fictional robot model.'}}]}]}
    report = Report('test',extra={'written':[],'terms':0,'types':0})
    seed_action(ctx,'robotics',spec,report)
    assert not report.findings
    def callback(prompt,*args):
        out = result_choice(prompt.replace(text,CONDITIONS),*args)
        if 'RESULT_SELECTION:' in prompt:
            out['items'][0]['perturbation'] = {'term':'CameraNoise',
                'source_ids':out['items'][0]['task']['source_ids']}
        return out
    result,_ = run(ctx,result_pdf,callback)
    fact = next(f for f in result.facts if f.kind == 'result')
    assert fact.perturbation.endswith('/perturbations/camera-noise')
    assert fact.value == 42.5 and any(s.quote == text for s in fact.support)
    ingest.write_rows(ctx,ingest.register(ctx,result_pdf),result.facts)
    assert ctx.lake.con.execute('select value,perturbation from results').fetchone() == (42.5,fact.perturbation)


@pytest.mark.parametrize('mode',['cumulative_output','deadline','schema'])
def test_result_stage_shares_output_deadline_and_schema_guards(ctx,result_pdf,monkeypatch,mode):
    import asyncio
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
    from pydantic_ai.usage import RequestUsage
    from kdbagent import ingest_candidates as backend
    seen = []
    async def response(messages,info):
        prompt = '\n'.join(p.content for m in messages for p in m.parts if isinstance(p,UserPromptPart))
        seen.append(prompt)
        if 'RESULT_SELECTION:' in prompt:
            if mode == 'deadline': await asyncio.sleep(1)
            if mode == 'schema': return ModelResponse(parts=[TextPart('{"invented":true}')])
        return ModelResponse(parts=[TextPart(json.dumps(result_choice(prompt)))],
            usage=RequestUsage(input_tokens=10,output_tokens=200 if 'RESULT_SELECTION:' in prompt else 150))
    if mode == 'deadline':
        original = backend.Agent.run_sync
        def shortened(self,prompt,*args,**kwargs):
            if prompt.startswith('RESULT_SELECTION:'):
                assert kwargs['timeout'] <= 180
                kwargs['timeout'] = 0.02
            return original(self,prompt,*args,**kwargs)
        monkeypatch.setattr(backend.Agent,'run_sync',shortened)
    with pytest.raises((ValueError,RuntimeError)) as error:
        backend.extract_candidates(ctx,result_pdf,FunctionModel(function=response),
            entity_roles=True,training_links=True,results=True,
            cumulative_output_tokens=1024 if mode == 'cumulative_output' else 8192)
    assert seen[-1].startswith('RESULT_SELECTION:') and len(seen) == 7
    assert error.value.candidate_coverage['result_processed_stage_count'] == 0
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


@pytest.mark.parametrize('kind',['condition','trials'])
def test_condition_cannot_join_unrelated_label_to_model_definition(ctx,result_pdf,kind):
    from test_ingest_candidates import make_pdf
    from test_result_candidates import CONDITIONS, RESULT
    extra = ('CopperTask CopperBench CopperSuite CopperArm describe a separate evaluation.' if kind == 'condition'
             else 'A separate evaluation uses 24 trials.')
    make_pdf(result_pdf,[['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',CONDITIONS,extra],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',RESULT]])
    def callback(prompt,*args):
        out = result_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt:
            c = json.loads(prompt.split('CONTEXT:\n')[1])
            refs = [next(r['id'] for r in c['sources'] if r['quote'] == q)
                    for q in ['CopperBot is a fictional robot model.',extra]]
            if kind == 'condition': out['items'][0]['benchmark']['source_ids'] = refs
            else: out['items'][0]['trials'] = {'count':24,'source_ids':refs}
        return out
    with pytest.raises(ValueError,match='same source|binding'):
        run(ctx,result_pdf,callback)


@pytest.mark.parametrize('kind',['scientific_value_tail','fractional_trial_tail'])
def test_numeric_subtoken_is_not_a_printed_value_or_trial_count(ctx,result_pdf,kind):
    from test_ingest_candidates import make_pdf
    from test_result_candidates import CONDITIONS, RESULT
    condition = CONDITIONS.replace('12 trials','12.5 trials') if kind == 'fractional_trial_tail' else CONDITIONS
    line = RESULT.replace('42.5','4.25e-3') if kind == 'scientific_value_tail' else RESULT
    make_pdf(result_pdf,[['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',condition],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',line]])
    def callback(prompt,*args):
        out = result_choice(prompt.replace(condition,CONDITIONS).replace(line,RESULT),*args)
        if 'RESULT_SELECTION:' in prompt:
            if kind == 'scientific_value_tail': out['items'][0]['value'] = 3.0
            else: out['items'][0]['trials']['count'] = 5
        return out
    with pytest.raises(ValueError,match='scale|trial-count'):
        run(ctx,result_pdf,callback)


def test_result_last_stage_uses_shared_request_budget(ctx,result_pdf):
    seen = []
    def callback(prompt,*args):
        seen.append(prompt)
        return result_choice(prompt,*args)
    with pytest.raises(ValueError,match='budget|limit'):
        run(ctx,result_pdf,callback,request_limit=6)
    assert len(seen) == 6 and not any(p.startswith('RESULT_SELECTION:') for p in seen)


def test_table_missing_anchors_deferred_not_prose(ctx,table_pdf):
    def callback(prompt,*args):
        out = table_choice(prompt,*args)
        if 'RESULT_SELECTION:' in prompt:
            for item in out['items']: item['table'] = None
        return out
    result,_ = run(ctx,table_pdf,callback)
    assert result.summary['result_proposed_count'] == 0
    assert all('missing_table_anchors' in d['reasons'] for d in result.summary['result_deferred'])
