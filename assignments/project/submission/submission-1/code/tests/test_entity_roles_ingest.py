"""M2 opt-in coverage through real extraction, fictional PDF/scripted model."""
import json
import pytest
from pydantic_ai import models
from test_starter import ctx, initialized, project, paper
from test_ingest_candidates import make_pdf, scripted, fictional
from kdbagent import ingest_candidates as backend
from kdbagent.ingest_budget import IngestBudgetError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def chooser(prompt, *_):
    if 'TITLE_SELECTION' in prompt:
        return {'selected_id': 1}
    records = json.loads(prompt.split('SOURCES:\n')[1])
    items = []
    for name, role in [('CopperBot', 'model'), ('CopperData', 'dataset'), ('NotBot', 'negated'), ('PriorBot', 'cited_only')]:
        ref = next((r for r in records if name in r['quote']), None)
        if ref:
            items.append(dict(entity=name, role=role, source_id=ref['id'], aliases=[]))
    return {'items': items}


def test_opt_in_roles_validate_geometry_without_dataset_facts(ctx, tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot is our fictional robot model.', 'CopperData is an evaluation dataset.', 'NotBot is not a model.', 'PriorBot is a cited model [7].']])
    model, _ = scripted(chooser)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    assert {x['role'] for x in result.artifact['entity_mentions']} == {'model', 'dataset', 'negated', 'cited_only'}
    assert all(f.kind == 'model' and f.entity == 'CopperBot' for f in result.facts)
    assert result.summary['role_counts']['dataset'] == 1
    assert result.artifact['incomplete'] is True
    assert result.artifact['semantic_review_pending'] is True
    assert ctx.lake.con.execute('select count(*) from models').fetchone() == (0,)


def test_all_eligible_sources_batched_across_pages_with_global_ids(ctx, tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [[f'Fiction{i} is an evaluation dataset.' for i in range(22)], ['CopperSuite is an evaluation suite.', 'CopperBench is a benchmark.', 'CopperArm is a robot.'], ['Unrelated final text.']])
    model, seen = scripted(lambda p,*_: {'selected_id': 1} if 'TITLE_SELECTION' in p else {'items': []})
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    sources = result.artifact['sources']
    assert len(sources) > 40
    assert len({r['id'] for r in sources}) == len(sources)
    assert any('CopperSuite' in r['quote'] for r in sources)
    assert any('CopperBench' in r['quote'] for r in sources)
    assert any('CopperArm' in r['quote'] for r in sources)
    assert not result.artifact['candidate_list_clipped']
    assert result.summary['batch_count'] == len(seen)-1 > 2
    assert result.summary['empty_page_count'] == 1
    assert result.summary['requested_page_count'] == 3
    assert result.summary['processed_page_count'] == 3
    assert result.summary['scanned_page_count'] == 3
    assert result.summary['unattempted_batch_count'] == 0
    assert result.summary['failed_batch_count'] == 0
    assert result.summary['unresolved_source_count'] == len(sources)
    for c in result.artifact['coverage']:
        assert c['eligible_count'] == c['supplied_count']
        assert not c['clipped']


@pytest.mark.parametrize('selection', [[], [dict(entity='model', role='model', source_id=1, aliases=[])]])
def test_empty_and_all_generic_are_not_absence(ctx, fictional, selection):
    model, _ = scripted(lambda p,*_: {'selected_id': 1} if 'TITLE_SELECTION' in p else {'items': selection})
    result = backend.extract_candidates(ctx, fictional, model, entity_roles=True)
    assert not result.facts
    assert result.summary['unresolved_source_count'] > 0
    assert result.artifact['coverage'][0]['outcome'] == ('all_selections_filtered' if selection else 'no_entities_selected')


@pytest.mark.parametrize('failure', ['source', 'geometry', 'budget', 'model'])
def test_opt_in_failures_never_return_success(fictional, monkeypatch, failure):
    model, seen = scripted(chooser)
    options = {'entity_roles': True}
    if failure == 'source':
        model, seen = scripted(lambda p,*_: {'selected_id': 1} if 'TITLE_SELECTION' in p else {'items': [dict(entity='CopperBot', role='dataset', source_id=999, aliases=[])]})
    elif failure == 'geometry':
        original = backend.candidates
        def bad(*a, **k):
            h, r, n = original(*a, **k)
            return h, [{**s, 'bbox': [0,0,1,1]} for s in r], n
        monkeypatch.setattr(backend, 'candidates', bad)
    elif failure == 'budget':
        options['request_limit'] = 1
    else:
        def bad_model(p,*_):
            if 'TITLE_SELECTION' in p: return {'selected_id': 1}
            raise RuntimeError('fictional model failure')
        model, seen = scripted(bad_model)
    with pytest.raises((ValueError, IngestBudgetError, RuntimeError)):
        backend.extract_candidates(object(), fictional, model, **options)


def test_batch_overflow_is_explicit_failure_before_entity_requests(tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [[f'Fiction{i} is a dataset.' for i in range(30)] for _ in range(3)])
    model, seen = scripted(lambda p,*_: {'selected_id': 1} if 'TITLE_SELECTION' in p else {'items': []})
    with pytest.raises(IngestBudgetError, match='batch'):
        backend.extract_candidates(object(), pdf, model, entity_roles=True, request_limit=2)
    assert len(seen) == 1


def test_normalized_model_name_collision_never_merges_distinct_entities(ctx, tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['Copper-Bot and Copper Bot are distinct fictional models.']])
    def choose(prompt,*_):
        if 'TITLE_SELECTION' in prompt:return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity=n, role='model', source_id=records[0]['id'], aliases=[]) for n in ['Copper-Bot', 'Copper Bot']]}
    model, _ = scripted(choose)
    with pytest.raises(ValueError, match='normalized-name collision'):
        backend.extract_candidates(ctx, pdf, model, entity_roles=True)


def test_role_stage_uses_full_request_schema_and_settings_guard(fictional):
    model, seen = scripted(chooser)
    with pytest.raises(IngestBudgetError, match='request budget'):
        backend.extract_candidates(object(), fictional, model, entity_roles=True, context=2048,
            request_output_tokens=512, settings={'openai_user': 'x' * 12000})
    assert not seen


def test_opt_in_cumulative_output_guard_is_shared(fictional):
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.usage import RequestUsage
    seen = []
    def respond(messages, info):
        seen.append(1)
        text = '{"selected_id":1}' if len(seen) == 1 else '{"items":[]}'
        return ModelResponse(parts=[TextPart(text)], usage=RequestUsage(input_tokens=50, output_tokens=150))
    with pytest.raises(IngestBudgetError):
        backend.extract_candidates(object(), fictional, FunctionModel(respond), entity_roles=True,
            request_output_tokens=200, cumulative_output_tokens=250)
    assert len(seen) == 2


def test_opt_in_deadline_actually_cancels_entity_batch(fictional):
    import asyncio
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    cancelled = []
    async def respond(messages, info):
        if not cancelled:
            cancelled.append('title')
            return ModelResponse(parts=[TextPart('{"selected_id":1}')])
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append('cancelled')
    with pytest.raises(IngestBudgetError, match='timeout'):
        backend.extract_candidates(object(), fictional, FunctionModel(respond), entity_roles=True, timeout_seconds=1)
    assert cancelled == ['title', 'cancelled']


@pytest.mark.parametrize('different_entity', [False, True, 'generic'])
def test_explicit_deferred_stays_unresolved_despite_classified_source(ctx, tmp_path, different_entity):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot and CopperData are fictional model and dataset names.']])
    def choose(prompt, *_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity=name, source_id=r['id'], role=role, aliases=[])
            for r in records for name, role in
            [('CopperBot', 'model'),
             ('model' if different_entity == 'generic' else
              'CopperData' if different_entity else 'CopperBot', 'deferred')]]}
    model, _ = scripted(choose)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    ids = [r['id'] for r in result.artifact['sources']]
    for report in (result.artifact, result.summary):
        assert report['unresolved_source_ids'] == ids
        assert report['unresolved_source_count'] == len(ids)
        assert report['responded_source_count'] == len(ids)
        assert report['responded_source_ids'] == ids
        assert report['conflicting_role_source_ids'] == ([] if different_entity else ids)
        assert report['role_conflicts_adjudicated'] is False
    assert all(b['unresolved_source_ids'] == b['source_ids'] for b in result.summary['batches'])
    assert result.summary['coverage'][0]['unresolved_source_count'] == len(ids)


def test_conflicting_roles_are_not_adjudicated_by_response_coverage(ctx, tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot is a fictional model.']])
    def choose(prompt, *_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity='CopperBot', source_id=r['id'], role=role, aliases=[])
                          for r in records for role in ['model', 'negated']]}
    model, _ = scripted(choose)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    ids = [r['id'] for r in result.artifact['sources']]
    assert result.summary['conflicting_role_source_ids'] == ids
    assert result.summary['unresolved_source_ids'] == ids
    assert result.summary['responded_source_count'] == len(ids)
    assert result.summary['role_conflicts_adjudicated'] is False
    assert result.summary['semantic_review_pending'] is True


@pytest.mark.parametrize('failure', ['validation', 'preflight', 'snapshot', 'hash', 'deadline'])
def test_post_batch_failure_retains_owned_numeric_progress(ctx, tmp_path, monkeypatch, failure):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot is our fictional robot model.']])
    model, seen = scripted(chooser)
    marker = 'fictional-untrusted-error-body'
    original_validate = backend.validate_candidates
    original_preflight = backend.preflight_rows
    original_clock = backend.monotonic
    finished = []
    def fail():
        exc = ValueError(marker)
        exc.candidate_coverage = {'untrusted_body': marker, 'processed_batch_count': 999}
        raise exc
    if failure == 'validation':
        def validate(pdf, identity, facts):
            if facts: fail()
            return original_validate(pdf, identity, facts)
        monkeypatch.setattr(backend, 'validate_candidates', validate)
    else:
        def preflight(*args):
            if failure == 'preflight': fail()
            result = original_preflight(*args)
            finished.append(True)
            if failure == 'hash':
                pdf.write_bytes(pdf.read_bytes() + b'\n% fictional changed bytes\n')
            return result
        monkeypatch.setattr(backend, 'preflight_rows', preflight)
        if failure == 'snapshot':
            snapshot = ctx.lake.snapshot
            monkeypatch.setattr(ctx.lake, 'snapshot', lambda: snapshot() + bool(finished))
        if failure == 'deadline':
            monkeypatch.setattr(backend, 'monotonic', lambda: original_clock() + (200 if finished else 0))
    with pytest.raises((ValueError, IngestBudgetError)) as error:
        backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    assert len(seen) == 2
    progress = getattr(error.value, 'candidate_coverage', {})
    assert progress.get('processed_batch_count') == 1
    assert progress['requested_page_count'] == progress['scanned_page_count'] == progress['processed_page_count'] == 1
    assert progress['planned_batch_count'] == 1
    assert progress['failed_batch_count'] == progress['unattempted_batch_count'] == 0
    assert progress['eligible_source_count'] > 0
    assert all(type(v) is int and v >= 0 for v in progress.values())
    assert marker not in json.dumps(progress)


def test_alias_prompt_explicitly_inspects_every_canonical_mention(ctx, tmp_path):
    pdf = make_pdf(tmp_path/'fiction.pdf', [['CopperBot (CB, ours) is a fictional model.']])
    def choose(prompt, *_):
        if 'TITLE_SELECTION' in prompt: return {'selected_id': 1}
        instructions = prompt.split('SOURCES:\n')[0]
        assert 'For each selected canonical entity, inspect the supplied sources for explicit alternative-name relationships.' in instructions
        assert 'abbreviation/alternative name' in instructions
        assert 'including literal ours' in instructions
        assert 'in-batch source containing both names' in instructions
        assert 'Do not treat unrelated co-occurrence as equivalence.' in instructions
        assert 'an empty aliases list is not a verified absence' in instructions
        assert 'A robot model is a model; robot means a physical hardware embodiment.' in instructions
        assert 'Alias schema example' in instructions
        assert '"alias": "CP"' in instructions
        records = json.loads(prompt.split('SOURCES:\n')[1])
        return {'items': [dict(entity='CopperBot', role='model', source_id=records[0]['id'], aliases=[])]}
    model, _ = scripted(choose)
    result = backend.extract_candidates(ctx, pdf, model, entity_roles=True)
    assert result.artifact['entity_mentions'][0]['aliases'] == []
