"""Opt-in staged results: generated fiction and offline FunctionModel only."""
import json
from typing import Any
import pytest
from kdbagent import ingest_candidates as backend
from test_starter import ctx, initialized, project, paper
from test_result_candidates import result_pdf, table_pdf, RESULT, CONDITIONS, result_choice
from test_ingest_candidates import scripted
from test_training_links import choose, offline


def staged_choice(prompt, *args) -> dict[str, Any]:
    if 'RESULT_PRIMARY_SELECTION:' in prompt:
        c = json.loads(prompt.split('CONTEXT:\n')[1])
        sid = next(r['id'] for r in c['sources'] if r['quote'] == RESULT)
        return {'items': [dict(entity='CopperBot', source_id=sid, format='prose',
                               value=42.5, metric='success rate', table=None)]}
    if 'RESULT_ITEM_CONDITIONS:' in prompt:
        c = json.loads(prompt.split('CONTEXT:\n')[1])
        assert c['untrusted_primary_proposal']['value'] == 42.5
        assert CONDITIONS in c['source_pages'][1]['text']
        sid = next(r['id'] for r in c['sources'] if r['quote'] == CONDITIONS)
        return dict(**{slot: {'term': label, 'source_ids': [sid]} for slot, label in
            [('task','CopperTask'),('benchmark','CopperBench'),('suite','CopperSuite'),('embodiment','CopperArm')]},
            perturbation=None, trials={'count':12,'source_ids':[sid]})
    return choose(prompt, *args)


def run(ctx, pdf, callback=staged_choice, **options):
    model, seen = scripted(callback)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True,
        training_links=True, results=True, result_stages=True, **options)
    return result, seen


def test_primary_enum_never_coerces_boolean_or_float_ids():
    from kdbagent.result_stages import primary_schema
    schema = primary_schema([1,2])
    for value in (True,1.0,'1'):
        with pytest.raises(ValueError):
            schema.model_validate({'items':[dict(entity='AmberBot',source_id=value,
                format='prose',value=None,metric=None,table=None)]})


def test_prospective_eligibility_uses_original_grammar_geometry_and_enum(tmp_path):
    import copy
    from kdbagent import result_stages as controller
    from kdbagent.ingest import Paper
    from test_ingest_candidates import make_pdf
    lines = ['AmberBot scored 7 percent', 'AmberBot scored 9 percent',
        'AmberBot scored 7 and 7 percent', 'AmberBot scored 7/2 percent',
        'AmberBot scored 1,23 percent', 'AmberBot scored 7. percent',
        'AmberBot scored 2e3 percent', 'AmberBotExtra scored 7 percent',
        'AmberBot scored no numerical result']
    pdf = make_pdf(tmp_path/'fiction.pdf', [lines])
    paper = Paper(pdf, backend._sha256(pdf))
    _, raw, _ = backend.candidates(pdf, training_links=True)
    sources = [next(r for r in raw if r['quote'] == q) for q in lines]
    sources += [{**copy.deepcopy(sources[0]), 'id':100, 'table_id':1},
                {**copy.deepcopy(sources[0]), 'id':101, 'bbox':[2,2,1,1]},
                {**copy.deepcopy(sources[0]), 'id':102, 'page':2},
                {**copy.deepcopy(sources[0]), 'id':103, 'bbox':[1,1,100,20]}]
    c = dict(sources=sources, allowed_pages=[1], detected_tables=[],
             entity_mentions=[dict(entity='AmberBot',role='model')])
    annotations, ids = controller.primary_eligibility(c, paper)
    assert ids == [sources[0]['id'],sources[1]['id']]
    assert len(annotations) == len(sources)
    assert all(a['reasons'] for a in annotations[2:])
    schema = controller.primary_schema(ids)
    for r in sources:
        item = dict(entity='AmberBot',source_id=r['id'],format='prose',value=None,metric=None,table=None)
        if r['id'] in ids: schema.model_validate({'items':[item]})
        else:
            with pytest.raises(ValueError): schema.model_validate({'items':[item]})
    assert controller.primary_schema([]) is None
    assert c['sources'] == sources
    overlap = {**c, 'detected_tables':[{'page':1,'bbox':sources[0]['bbox']}]}
    overlapped, allowed_ids = controller.primary_eligibility(overlap,paper)
    assert sources[0]['id'] not in allowed_ids
    assert 'overlaps_detected_table' in overlapped[0]['reasons']
    for invalid_ids in ([sources[0],sources[0]], [{**sources[0],'id':True}]):
        with pytest.raises(ValueError,match='source ID'):
            controller.primary_eligibility({**c,'sources':invalid_ids},paper)


def test_empty_sources_keep_explicit_zero_stage_nonabsence_report():
    from kdbagent.result_stages import select_results
    context = dict(sources=[],entity_mentions=[],allowed_pages=[1],detected_tables=[])
    progress = {}
    def never(*a): pytest.fail('empty sources must not request a model')
    selected, report = select_results(context,None,never,progress)
    assert not selected.items
    assert report['result_requested_stage_count'] == report['result_processed_stage_count'] == 0
    assert report['result_stage_outcome'] == 'no_eligible_primary_sources'
    assert report['result_whole_paper_absence_claimed'] is False


def test_no_eligible_primary_requests_zero_result_stages(ctx, result_pdf):
    from test_ingest_candidates import make_pdf
    make_pdf(result_pdf, [['CopperBot is a fictional robot model.']])
    def callback(prompt, *args):
        if any(label in prompt for label in ('DATASET_METADATA:', 'TRAINING_LINK_SELECTION:', 'RESULT_PRIMARY_SELECTION:')):
            return {'items': []}
        return choose(prompt, *args)
    result, seen = run(ctx, result_pdf, callback)
    s = result.summary
    assert s['result_requested_stage_count'] == s['result_processed_stage_count'] == 0
    assert s['result_stage_outcome'] == 'no_eligible_primary_sources'
    assert s['result_primary_eligibility']
    assert not s['result_coverage_complete']
    assert not any('RESULT_' in p for p, _ in seen)


@pytest.mark.parametrize('field,value', [('entity','UnknownBot'),('entity','Copper'),('value',0.425),('metric','accuracy')])
@pytest.mark.parametrize('incomplete', [False, True])
def test_bad_primary_fails_before_conditions_even_when_incomplete(ctx, result_pdf, field, value, incomplete):
    called = []
    def callback(prompt, *args):
        if 'RESULT_ITEM_CONDITIONS:' in prompt:
            called.append(prompt)
            pytest.fail('invalid primary reached condition inference')
        out = staged_choice(prompt, *args)
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            item = out['items'][0]
            if incomplete:
                item['metric' if field == 'value' else 'value'] = None
            item[field] = value
        return out
    with pytest.raises(ValueError): run(ctx, result_pdf, callback)
    assert not called


def test_incomplete_primary_is_audited_and_never_receives_conditions(ctx, result_pdf):
    def callback(prompt, *args):
        out = staged_choice(prompt, *args)
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            c = json.loads(prompt.split('CONTEXT:\n')[1])
            sid = next(r['id'] for r in c['sources'] if r['quote'] == CONDITIONS)
            out['items'].insert(0, dict(entity='CopperBot',source_id=sid,format='prose',value=None,metric=None,table=None))
        return out
    result, seen = run(ctx, result_pdf, callback)
    s = result.summary
    assert s['result_raw_count'] == 2 and s['result_proposed_count'] == 1
    assert s['result_selections'][0]['value'] is None
    assert s['result_selections'][0]['trials'] is None
    assert {'missing_value','missing_metric','missing_trials_without_absence_audit'} <= set(s['result_deferred'][0]['reasons'])
    decisions = s['result_condition_decisions']
    assert [d['condition_stage_requested'] for d in decisions] == [False,True]
    assert decisions[0]['reasons'] == ['missing_value','missing_metric']
    assert decisions[0]['primary']['value'] is None
    assert len([p for p,_ in seen if 'RESULT_ITEM_CONDITIONS:' in p]) == 1


def test_staged_tables_rejected_before_result_model_calls(ctx, table_pdf):
    from test_result_candidates import table_choice
    called = []
    def callback(prompt, *args):
        if 'RESULT_PRIMARY_SELECTION:' in prompt:
            called.append(prompt)
            return {'items':[]}
        return table_choice(prompt,*args)
    with pytest.raises(ValueError,match='prose-only.*ruled tables'):
        run(ctx,table_pdf,callback)
    assert not called


def test_staged_complete_item_uses_independent_condition_call(ctx, result_pdf):
    result, seen = run(ctx, result_pdf)
    facts = [f for f in result.facts if f.kind == 'result']
    assert [(f.entity,f.value,f.metric,f.trials) for f in facts] == [('CopperBot',42.5,'success rate',12)]
    assert result.summary['planned_rows']['results'] == 1
    assert result.summary['result_stages'] is True
    assert result.summary['result_requested_stage_count'] == result.summary['result_processed_stage_count'] == 2
    assert result.summary['result_model_request_count'] == 2
    prompts = [p for p, _ in seen]
    assert 'RESULT_PRIMARY_SELECTION:' in prompts[-2]
    assert 'mechanical' in prompts[-2] and 'not performance classification' in prompts[-2]
    assert 'RESULT_ITEM_CONDITIONS:' in prompts[-1]
    assert 'printed positive integer' in prompts[-1] and 'never calculate' in prompts[-1]
    assert 'prose-only' in result.summary['result_scope']
    assert not result.complete and not result.summary['result_coverage_complete']
