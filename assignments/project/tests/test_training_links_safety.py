"""M3 invalid selections, metadata mapping and shared run limits."""
import asyncio
import json
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai.exceptions import AgentRunError
from kdbagent import ingest_candidates as backend
from kdbagent.ingest_budget import IngestBudgetError
from test_starter import ctx, initialized, project, paper
from test_ingest_candidates import make_pdf, scripted
from test_training_links import training_pdf, choose, run, offline
from test_ingest_preflight import metadata_page


@pytest.mark.parametrize('bad', ['dataset_source', 'collection_source', 'training_source', 'role_source',
    'boolean_source', 'nonliteral_dataset', 'nonliteral_model', 'unknown_collection', 'wrong_collection_slot',
    'unknown_role', 'wrong_role_slot', 'invalid_deferred_term', 'invalid_evaluation_term'])
def test_invalid_training_selections_are_hard_errors(ctx, training_pdf, bad):
    def callback(prompt, *args):
        out = choose(prompt, *args)
        if 'DATASET_METADATA:' in prompt:
            data = out['items'][0]
            if bad == 'dataset_source': data['source_ids'] = [99999]
            if bad == 'collection_source': data['collection'][0]['source_ids'] = [99999]
            if bad == 'boolean_source': data['source_ids'] = [True]
            if bad == 'nonliteral_dataset': data['entity'] = 'Copper'
            if bad == 'unknown_collection': data['collection'][0]['term'] = 'invented collection'
            if bad == 'wrong_collection_slot': data['collection'][0]['term'] = 'pretraining'
            if bad == 'invalid_deferred_term':
                data['collection'] = []
                data['modalities'] = [{'term': 'invented modality', 'source_ids': data['source_ids']}]
        if 'TRAINING_LINK_SELECTION:' in prompt:
            link = out['items'][0]
            if bad == 'training_source': link['source_ids'] = [99999]
            if bad == 'role_source': link['role']['source_ids'] = [99999]
            if bad == 'nonliteral_model': link['entity'] = 'Copper'
            if bad == 'unknown_role': link['role']['term'] = 'invented role'
            if bad == 'wrong_role_slot': link['role']['term'] = 'synthetic simulation'
            if bad == 'invalid_evaluation_term':
                out['items'][1]['role'] = {'term': 'invented role', 'source_ids': out['items'][1]['source_ids']}
        return out
    with pytest.raises((ValueError, AgentRunError)):
        run(ctx, training_pdf, callback)
    assert ctx.lake.con.execute('select count(*) from trained_on').fetchone() == (0,)


def test_collection_label_cannot_match_only_a_word_prefix(ctx, training_pdf):
    make_pdf(training_pdf, [['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulationist.'],
        ['CopperBot uses the CopperData dataset for pretraining.']])
    def callback(prompt, *args):
        if 'DATASET_METADATA:' not in prompt and 'TRAINING_LINK_SELECTION:' not in prompt:
            return choose(prompt, *args)
        if 'TRAINING_LINK_SELECTION:' in prompt: return {'items': []}
        context = json.loads(prompt.split('CONTEXT:\n')[1])
        ref = next(r['id'] for r in context['sources'] if r['quote'] == 'CopperData is a dataset collected by synthetic simulationist.')
        return {'items': [dict(entity='CopperData', source_ids=[ref], collection=[{
            'term': 'synthetic simulation', 'source_ids': [ref]}], embodiments=[], tasks=[], modalities=[])]}
    with pytest.raises(ValueError, match='literal.*term|term.*literal'):
        run(ctx, training_pdf, callback)


def test_source_term_mapping_uses_loaded_custom_ontology_metadata(ctx, training_pdf):
    custom = 'https://kdb.aegean.ai/datasets/methods/glowing-replay'
    metadata_page(ctx, 'ontology/datasets/methods/glowing-replay.md', type='Term', iri=custom,
        pref_label='glowing replay', alt_labels=['luminous replay'])
    make_pdf(training_pdf, [['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by luminous replay.'],
        ['CopperBot uses the CopperData dataset for pretraining.']])
    def callback(prompt, *args):
        if 'DATASET_METADATA:' not in prompt and 'TRAINING_LINK_SELECTION:' not in prompt:
            return choose(prompt, *args)
        context = json.loads(prompt.split('CONTEXT:\n')[1])
        if 'TRAINING_LINK_SELECTION:' in prompt:
            r = next(r for r in context['sources'] if r['quote'] == 'CopperBot uses the CopperData dataset for pretraining.')
            return {'items': [dict(entity='CopperBot', dataset='CopperData', source_ids=[r['id']],
                association='training', role={'term': 'pretraining', 'source_ids': [r['id']]})]}
        term = next(t for t in context['terms'] if t['iri'] == custom)
        assert term['metadata']['alt_labels'] == ['luminous replay']
        assert term['slots'] == ['collection']
        r = next(r for r in context['sources'] if r['quote'] == 'CopperData is a dataset collected by luminous replay.')
        return {'items': [dict(entity='CopperData', source_ids=[r['id']], collection=[{
            'term': custom, 'source_ids': [r['id']]}], embodiments=[], tasks=[], modalities=[])]}
    result, _ = run(ctx, training_pdf, callback)
    assert next(f for f in result.facts if f.kind == 'dataset').collection == [custom]
    assert result.summary['planned_rows']['trained_on'] == 1


@pytest.mark.parametrize('violation', ['geometry', 'header', 'title'])
def test_training_opt_in_retains_original_geometry_and_identity_hard_gates(ctx, training_pdf, monkeypatch, violation):
    if violation == 'geometry':
        original = backend.candidates
        def broken(*a, **k):
            headings, records, total = original(*a, **k)
            return headings, [{**r, 'bbox': [0, 0, 1, 1]} for r in records], total
        monkeypatch.setattr(backend, 'candidates', broken)
    else:
        make_pdf(training_pdf, subject='arXiv:9901.00001v2junk' if violation == 'header' else 'arXiv:9901.00001v2',
                 title='Conflicting metadata title' if violation == 'title' else 'Fictional Copper Study')
    with pytest.raises(ValueError): run(ctx, training_pdf)


def test_training_report_does_not_label_unfiltered_scan_as_keyword_coverage(ctx, training_pdf):
    result, _ = run(ctx, training_pdf)
    assert result.summary['scope'] == 'length/location-filtered dataset/training proposals; not whole-paper semantic coverage'
    assert result.summary['selection_policy'] == 'training_literal_sources_v1'
    source_ids = {r['id'] for r in result.artifact['sources']}
    responded = {i for r in result.artifact['training_link_selections'] for i in r['source_ids']}
    assert result.summary['training_unaddressed_source_ids'] == sorted(source_ids - responded)
    assert result.summary['training_response_source_ids'] == sorted(responded)
    assert result.summary['training_unaddressed_source_ids']
    assert not result.summary['training_coverage_complete']


def test_training_dataset_identity_collision_with_existing_row_is_not_merged(ctx):
    from kdbagent import ingest
    from test_ingest_pipeline import seed_terms
    training_pdf = ctx.root/'papers'/'9901.00001v2.pdf'
    make_pdf(training_pdf, [['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',
         'Copper Data is a distinct dataset collected by synthetic simulation.'],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.']])
    seed_terms(ctx, training_pdf)
    registered = ingest.register(ctx, training_pdf)
    ingest.write_rows(ctx, registered, [ingest.Fact(entity='Copper Data', kind='dataset',
        sentence='Copper Data is a distinct dataset collected by synthetic simulation.',
        quote='Copper Data is a distinct dataset collected by synthetic simulation.', page=2,
        collection=['synthetic simulation'])])
    before = ctx.lake.snapshot()
    with pytest.raises(ValueError, match='normalized-name collision'):
        run(ctx, training_pdf)
    assert ctx.lake.snapshot() == before
    assert ctx.lake.con.execute('select title, aliases from datasets').fetchall() == [('Copper Data', [])]


def test_training_requests_do_not_reset_whole_run_request_limit(ctx, training_pdf):
    model, seen = scripted(choose)
    with pytest.raises(IngestBudgetError, match='request/time'):
        backend.extract_candidates(ctx, training_pdf, model, entity_roles=True, training_links=True, request_limit=5)
    assert len(seen) == 5
    assert 'DATASET_METADATA:' in seen[-1][0]


def test_training_output_tokens_share_previous_phase_usage(ctx, training_pdf):
    seen = []
    def respond(messages, info):
        prompt = '\n'.join(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        seen.append(prompt)
        return ModelResponse(parts=[TextPart(json.dumps(choose(prompt)))], usage=RequestUsage(input_tokens=100, output_tokens=100))
    with pytest.raises(IngestBudgetError, match='budget'):
        backend.extract_candidates(ctx, training_pdf, FunctionModel(respond), entity_roles=True, training_links=True,
            request_output_tokens=100, cumulative_output_tokens=550)
    assert len(seen) == 6 and 'TRAINING_LINK_SELECTION:' in seen[-1]


def test_training_deadline_actually_cancels_last_phase(ctx, training_pdf):
    cancelled, seen = [], []
    async def respond(messages, info):
        prompt = '\n'.join(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        seen.append(prompt)
        if 'TRAINING_LINK_SELECTION:' in prompt:
            try: await asyncio.sleep(10)
            finally: cancelled.append(True)
        return ModelResponse(parts=[TextPart(json.dumps(choose(prompt)))])
    with pytest.raises(IngestBudgetError, match='timeout'):
        backend.extract_candidates(ctx, training_pdf, FunctionModel(respond), entity_roles=True, training_links=True, timeout_seconds=2)
    assert len(seen) == 6 and cancelled == [True]


def test_later_training_request_guard_includes_full_schema_and_pages(ctx, training_pdf):
    # Role batches fit; extra actual page text + carried state + schemas do not.
    metadata_page(ctx, 'ontology/datasets/methods/context-stress.md', type='Term',
        iri='https://kdb.aegean.ai/datasets/methods/context-stress', pref_label='context stress',
        alt_labels=[], description='fictional metadata stress ' * 1000)
    model, seen = scripted(choose)
    with pytest.raises(IngestBudgetError, match='request budget'):
        backend.extract_candidates(ctx, training_pdf, model, context=4096, request_output_tokens=512,
                                   entity_roles=True, training_links=True)
    assert len(seen) == 4
    assert 'ENTITY_ROLE_SELECTION' in seen[-1][0]
