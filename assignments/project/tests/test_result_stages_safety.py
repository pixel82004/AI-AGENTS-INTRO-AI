"""Regression probes of original guards through the opt-in controller."""
import asyncio
import json
import pytest
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.usage import RequestUsage
from kdbagent import ingest_candidates as backend
from kdbagent.ingest_budget import IngestBudgetError
from test_starter import ctx, initialized, project, paper
from test_result_candidates import result_pdf, CONDITIONS, RESULT
from test_result_stages import run, staged_choice, offline
from test_ingest_candidates import make_pdf


@pytest.mark.parametrize('change',['unknown_primary','ineligible_primary','bool_primary','unsupported_slot',
    'unknown_term','unknown_support','invented_trials','bool_trials','alter_primary','indexed_conditions'])
def test_stage_wrong_refs_terms_trials_and_immutable_contracts_hard_fail(ctx,result_pdf,change):
    def callback(prompt,*a):
        out = staged_choice(prompt,*a)
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            c = json.loads(prompt.split('CONTEXT:\n')[1])
            if change == 'unknown_primary': out['items'][0]['source_id'] = 999999
            if change == 'ineligible_primary': out['items'][0]['source_id'] = next(r['id'] for r in c['sources'] if r['quote'] == 'CopperBot is a fictional robot model.')
            if change == 'bool_primary': out['items'][0]['source_id'] = True
        if 'RESULT_ITEM_CONDITIONS:' in prompt:
            if change == 'unsupported_slot': out['task']['term'] = 'CopperArm'
            if change == 'unknown_term': out['task']['term'] = 'ImaginaryTask'
            if change == 'unknown_support': out['benchmark']['source_ids'] = [999999]
            if change == 'invented_trials': out['trials']['count'] = 100
            if change == 'bool_trials': out['trials']['count'] = True
            if change == 'alter_primary': out['value'] = 99
            if change == 'indexed_conditions': out = {'items':[{'result_index':0,**out}]}
        return out
    with pytest.raises((ValueError,RuntimeError)): run(ctx,result_pdf,callback)
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


@pytest.mark.parametrize('mode',['requests','output','deadline','context','schema'])
def test_stages_share_whole_run_budget_and_schema_guards(ctx,result_pdf,monkeypatch,mode):
    seen = []
    async def respond(messages,info):
        prompt = '\n'.join(p.content for m in messages for p in m.parts if isinstance(p,UserPromptPart))
        seen.append(prompt)
        if 'RESULT_ITEM_CONDITIONS:' in prompt:
            if mode == 'deadline': await asyncio.sleep(1)
            if mode == 'schema': return ModelResponse(parts=[TextPart('{"invented":true}')])
        return ModelResponse(parts=[TextPart(json.dumps(staged_choice(prompt)))],
            usage=RequestUsage(input_tokens=10,output_tokens=400 if 'RESULT_ITEM_CONDITIONS:' in prompt else 100))
    if mode == 'deadline':
        original = backend.Agent.run_sync
        def short(self,prompt,*a,**kw):
            if prompt.startswith('RESULT_ITEM_CONDITIONS:'):
                assert kw['timeout'] <= 180
                kw['timeout'] = 0.02
            return original(self,prompt,*a,**kw)
        monkeypatch.setattr(backend.Agent,'run_sync',short)
    if mode == 'context':
        import kdbagent.ingest_budget as budget
        original_estimate = budget.request_estimate
        def estimate(rc):
            if 'RESULT_ITEM_CONDITIONS:' in str(rc.messages): return 999999
            return original_estimate(rc)
        monkeypatch.setattr(budget,'request_estimate',estimate)
    with pytest.raises((ValueError,RuntimeError)) as error:
        backend.extract_candidates(ctx,result_pdf,FunctionModel(function=respond),entity_roles=True,
            training_links=True,results=True,result_stages=True,
            request_limit=7 if mode == 'requests' else 12,
            cumulative_output_tokens=1024 if mode == 'output' else 8192)
    assert len(seen) == (7 if mode in ('requests','context') else 8)
    assert error.value.candidate_coverage['result_requested_stage_count'] == 2
    assert error.value.candidate_coverage['result_processed_stage_count'] == 1
    assert error.value.candidate_coverage['result_model_request_count'] == (1 if mode in ('requests','context') else 2)
    assert ctx.lake.con.execute('select count(*) from results').fetchone() == (0,)


def test_empty_primary_selection_is_explicit_nonabsence(ctx,result_pdf):
    def callback(prompt,*a):
        if 'RESULT_PRIMARY_SELECTION:' in prompt: return {'items':[]}
        return staged_choice(prompt,*a)
    result,seen = run(ctx,result_pdf,callback)
    s = result.summary
    assert s['result_stage_outcome'] == 'no_primary_items_selected'
    assert s['result_requested_stage_count'] == s['result_processed_stage_count'] == 1
    assert s['result_condition_decisions'] == []
    assert s['result_whole_paper_absence_claimed'] is False
    assert s['result_eligible_primary_source_ids']
    assert not s['result_coverage_complete']


@pytest.mark.parametrize('subject',['arXiv:9901.00001v2garbage','arXiv:9901.00002v2'])
def test_stages_preserve_identity_hard_errors(ctx,result_pdf,subject):
    make_pdf(result_pdf,[['CopperBot is a fictional robot model.']],subject=subject)
    with pytest.raises(ValueError,match='malformed|conflict|ambiguous'):
        run(ctx,result_pdf)


def test_staged_geometry_corruption_is_not_repaired(ctx,result_pdf,monkeypatch):
    original = backend.candidates
    def corrupt(*a,**kw):
        headings,sources,count = original(*a,**kw)
        if kw.get('entity_roles'):
            sources[0] = {**sources[0], 'bbox':[1,1,100,20]}
        return headings,sources,count
    monkeypatch.setattr(backend,'candidates',corrupt)
    with pytest.raises(ValueError): run(ctx,result_pdf)


@pytest.mark.parametrize('null_field',['value','metric','both'])
def test_all_incomplete_primaries_skip_conditions_and_keep_nulls(ctx,result_pdf,null_field):
    def callback(prompt,*a):
        if 'RESULT_ITEM_CONDITIONS:' in prompt: pytest.fail('incomplete primary cannot receive conditions')
        out = staged_choice(prompt,*a)
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            for key in (['value','metric'] if null_field == 'both' else [null_field]):
                out['items'][0][key] = None
        return out
    result,_ = run(ctx,result_pdf,callback)
    s = result.summary
    assert s['result_proposed_count'] == 0 and s['result_deferred_count'] == 1
    assert s['result_requested_stage_count'] == s['result_processed_stage_count'] == 1
    assert s['result_model_request_count'] == 1
    assert not s['result_condition_decisions'][0]['condition_stage_requested']
    assert s['result_selections'][0]['trials'] is None
    assert s['result_whole_paper_absence_claimed'] is False


@pytest.mark.parametrize('limit',[8,9])
def test_condition_schema_retry_uses_same_whole_run_limit(ctx,result_pdf,limit):
    requests = []
    def callback(prompt,*a):
        if 'RESULT_ITEM_CONDITIONS:' in prompt:
            requests.append(prompt)
            if len(requests) == 1: return {'invented':True}
        return staged_choice(prompt,*a)
    if limit == 8:
        with pytest.raises(IngestBudgetError) as error:
            run(ctx,result_pdf,callback,retries=1,request_limit=limit)
        assert len(requests) == 1
        assert error.value.candidate_coverage['result_model_request_count'] == 2
        return
    result,seen = run(ctx,result_pdf,callback,retries=1,request_limit=limit)
    assert len(requests) == 2 and len(seen) == 9
    assert result.summary['result_model_request_count'] == 3
    assert result.summary['result_requested_stage_count'] == result.summary['result_processed_stage_count'] == 2
    assert result.summary['result_proposed_count'] == 1


def test_whole_run_deadline_exhaustion_between_primary_and_conditions(ctx,result_pdf,monkeypatch):
    state = {'post_primary_calls':None}
    def clock():
        n = state['post_primary_calls']
        if n is None: return 0
        state['post_primary_calls'] -= 1
        return 179 if n > 0 else 181
    monkeypatch.setattr(backend,'monotonic',clock)
    def callback(prompt,*a):
        out = staged_choice(prompt,*a)
        if 'RESULT_PRIMARY_SELECTION:' in prompt: state['post_primary_calls'] = 2
        if 'RESULT_ITEM_CONDITIONS:' in prompt: pytest.fail('whole-run deadline must prevent condition dispatch')
        return out
    with pytest.raises(IngestBudgetError,match='whole-run') as error:
        run(ctx,result_pdf,callback)
    assert error.value.candidate_coverage['result_requested_stage_count'] == 2
    assert error.value.candidate_coverage['result_processed_stage_count'] == 1
    assert error.value.candidate_coverage['result_model_request_count'] == 1


@pytest.mark.parametrize('value',[1,'true',None])
def test_staged_keyword_is_explicit_bool_before_io(value):
    with pytest.raises(ValueError,match='result_stages'):
        backend.extract_candidates(None,'missing.pdf',None,result_stages=value)


def test_staged_keyword_requires_results_before_io():
    with pytest.raises(ValueError,match='results=True'):
        backend.extract_candidates(None,'missing.pdf',None,result_stages=True)
