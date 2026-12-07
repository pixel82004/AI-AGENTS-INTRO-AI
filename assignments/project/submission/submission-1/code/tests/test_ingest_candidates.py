"""Candidate diagnostics: generated fiction only; live requests are disabled."""
import importlib
import json
from pathlib import Path
import asyncio

from pydantic_ai.usage import RequestUsage
from kdbagent.ingest_budget import IngestBudgetError

import pytest
from fpdf import FPDF
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from test_starter import ctx, initialized, project, paper


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def backend():
    try:
        return importlib.import_module('kdbagent.ingest_candidates')
    except ModuleNotFoundError as exc:
        if exc.name == 'kdbagent.ingest_candidates':
            pytest.fail('reusable candidate backend not implemented')
        raise


def make_pdf(path, pages=None, *, title='Fictional Copper Study', subject='arXiv:9901.00001v2'):
    doc = FPDF(unit='pt', format='letter')
    doc.set_title(title)
    doc.set_subject(subject)
    for number, lines in enumerate(pages or [['CopperBot is a fictional robot model.']]):
        doc.add_page()
        if number == 0:
            doc.set_font('Helvetica', size=18)
            doc.text(50, 60, 'Fictional Copper Study')
            doc.set_font('Helvetica', size=10)
            doc.text(50, 90, 'arXiv:9901.00001v2')
        doc.set_font('Helvetica', size=10)
        for n, line in enumerate(lines):
            doc.text(50, 130 + n * 16, line)
    doc.output(str(path))
    return path


@pytest.fixture
def fictional(tmp_path):
    return make_pdf(tmp_path / 'not-the-identity.pdf')


def scripted(callback=None):
    seen = []
    def respond(messages, info):
        prompt = '\n'.join(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        seen.append((prompt, info))
        if callback is not None:
            out = callback(prompt, info, len(seen))
        elif 'TITLE_SELECTION' in prompt:
            out = {'selected_id': 1}
        else:
            records = json.loads(prompt.split('SOURCES:\n')[1])
            source = next(r for r in records if r['quote'] == 'CopperBot is a fictional robot model.')
            out = {'items': [{'entity': 'CopperBot', 'source_id': source['id']}]}
        assert not info.output_tools  # NativeOutput, not a synthetic output tool.
        return ModelResponse(parts=[TextPart(json.dumps(out))])
    return FunctionModel(respond), seen


def test_read_only_candidate_artifact_with_real_preflight(ctx, fictional):
    module = backend()
    before = fictional.read_bytes()
    actions = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    model, seen = scripted()
    out = module.extract_candidates(ctx, fictional, model, settings={'temperature': 0.37})
    assert out.complete is False and out.candidate_only and out.semantic_review_pending
    assert out.paper.identity == '9901.00001' and out.paper.version == 'v2'
    assert out.summary['planned_rows']['models'] == 1
    assert out.artifact['processed_pages'] == [1]
    assert out.artifact['identity_source_pages'] == [1]
    assert out.artifact['facts'][0]['entity'] == 'CopperBot'
    assert out.artifact['run_id'] == out.summary['run_id']
    assert out.artifact['pdf_sha256'] == out.paper.sha256
    assert out.usage.requests == 2
    assert len(seen) == 2 and seen[0][1].model_settings['temperature'] == 0.37
    json.dumps(out.artifact); json.dumps(out.summary)
    assert fictional.read_bytes() == before
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == actions
    assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone() == (0,)
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone() == (0,)
    assert not list(ctx.root.glob('annotated/*.pdf'))


@pytest.mark.parametrize('option', [dict(request_output_tokens=None), dict(timeout_seconds=None),
    dict(cumulative_output_tokens=None)])
def test_explicit_operational_budgets_cannot_be_disabled(option):
    with pytest.raises(IngestBudgetError):
        backend().extract_candidates(None, 'missing.pdf', None, **option)


@pytest.mark.parametrize('entity', ['robot', 'policy', 'model', 'robot policy', 'MODEL'])
def test_strict_generic_rejection_is_typed_and_filter_is_audited(entity):
    module = backend()
    records = [{'id': 1, 'page': 7, 'quote': 'CopperBot is a fictional robot model.', 'bbox': [1, 2, 3, 4]}]
    selected = [{'entity': 'CopperBot', 'source_id': 1}, {'entity': entity, 'source_id': 1}]
    with pytest.raises(module.GenericEntityNameError):
        module.model_facts(records, selected)
    facts, rejected = module.filter_model_facts(records, selected)
    assert [f.entity for f in facts] == ['CopperBot']
    assert rejected == [{'selection_index': 1, 'entity': entity, 'source_id': 1,
                         'page': 7, 'reason': 'generic_type_word'}]


@pytest.mark.parametrize('entity,source', [('Copper', 1), ('copperBot', 1), ('CopperBot ', 1),
    ('InventedBot', 1), ('CopperBot', 999), ('model', 999), ('CopperBot', True)])
def test_filter_cannot_hide_non_generic_errors(entity, source):
    records = [{'id': 1, 'page': 1, 'quote': 'CopperBot is a fictional robot model.', 'bbox': [1, 2, 3, 4]}]
    with pytest.raises(ValueError):
        backend().filter_model_facts(records, [{'entity': entity, 'source_id': source}])


@pytest.mark.parametrize('quote', ['CopperBot-X is a fictional model.', 'CopperBot.v2 is a fictional model.'])
def test_partial_compound_name_rejected(quote):
    with pytest.raises(ValueError):
        backend().validate_entity_name('CopperBot', quote)


@pytest.mark.parametrize('subject,match', [('arXiv:9901.00001v2junk', 'malformed'),
    ('arXiv:9901.00001v2 arXiv:9901.00002v2', 'ambiguous paper identity'),
    ('arXiv:9901.00001v3', 'ambiguous paper version'),
    ('arXiv:9901.00001v2 arXiv:9901.00001v2.extra', 'malformed')])
def test_all_header_and_metadata_tokens_are_strict(tmp_path, subject, match):
    pdf = make_pdf(tmp_path / 'fiction.pdf', subject=subject)
    model, seen = scripted()
    with pytest.raises(ValueError, match=match):
        backend().extract_candidates(object(), pdf, model)
    assert seen == []


def test_metadata_title_conflict_is_not_repaired(tmp_path):
    pdf = make_pdf(tmp_path / 'fiction.pdf', title='Another Fictional Title')
    model, seen = scripted()
    with pytest.raises(ValueError, match='title conflicts'):
        backend().extract_candidates(object(), pdf, model)
    assert len(seen) == 1


@pytest.mark.parametrize('selection', [dict(entity='CopperBo', source_id=1),
    dict(entity='CopperBot', source_id=999), dict(entity='CopperBot', source_id='1'),
    dict(entity='CopperBot', source_id=True), dict(entity='CopperBot', source_id=1, invented='field')])
def test_invalid_native_selection_fails_closed(fictional, selection):
    model, seen = scripted(lambda prompt, *_: {'selected_id': 1} if 'TITLE_SELECTION' in prompt else {'items': [selection]})
    with pytest.raises(Exception) as failure:
        backend().extract_candidates(object(), fictional, model)
    assert not isinstance(failure.value, AttributeError)  # Must stop before lake/preflight.
    assert len(seen) == 2


@pytest.mark.parametrize('bounds', [dict(start_page=True), dict(start_page=0), dict(end_page=False),
    dict(end_page=2), dict(start_page=2, end_page=1)])
def test_original_page_bounds_are_strict(fictional, bounds):
    model, seen = scripted()
    with pytest.raises(ValueError, match='page bounds'):
        backend().extract_candidates(object(), fictional, model, **bounds)
    assert not seen


def test_later_page_range_keeps_original_identity_and_empty_filter_audit(ctx, tmp_path):
    pdf = make_pdf(tmp_path / 'fiction.pdf', [['First page has no eligible prose.'],
        ['CopperBot is a fictional robot model.'], ['Unrelated final material.']])
    before = pdf.read_bytes()
    model, seen = scripted()
    out = backend().extract_candidates(ctx, pdf, model, start_page=2)
    assert out.artifact['processed_pages'] == [2, 3]
    assert out.artifact['identity_source_pages'] == [1]
    assert out.facts[0].page == 2
    assert out.artifact['coverage'][1]['outcome'] == 'no_eligible_filtered_excerpt'
    assert out.artifact['coverage'][1]['model_requested'] is False
    assert len(seen) == 2
    assert pdf.read_bytes() == before
    assert not out.complete


@pytest.mark.parametrize('generic', [False, True])
def test_empty_or_all_generic_is_not_absence_or_completion(ctx, fictional, generic):
    def choose(prompt, *_):
        return {'selected_id': 1} if 'TITLE_SELECTION' in prompt else {
            'items': [{'entity': 'model', 'source_id': 1}] if generic else []}
    model, _ = scripted(choose)
    out = backend().extract_candidates(ctx, fictional, model)
    assert not out.facts and not out.complete
    assert out.artifact['coverage'][0]['outcome'] == ('all_selections_filtered' if generic else 'no_models_selected')
    assert len(out.artifact['filtered_selections']) == int(generic)
    assert out.artifact['selected_source_ids'][0]['ids'] == []
    assert out.artifact['raw_selected_source_ids'][0]['ids'] == ([1] if generic else [])


def test_clipping_is_explicit_even_when_model_selects_nothing(ctx, tmp_path):
    pdf = make_pdf(tmp_path / 'fiction.pdf', [[f'CopperBot{i} is a fictional robot model.' for i in range(35)]])
    model, _ = scripted(lambda prompt, *_: {'selected_id': 1} if 'TITLE_SELECTION' in prompt else {'items': []})
    out = backend().extract_candidates(ctx, pdf, model)
    page = out.artifact['coverage'][0]
    assert page['eligible_count'] > page['supplied_count'] == 40
    assert page['clipped'] and out.artifact['candidate_list_clipped']
    assert not out.complete


def test_shared_request_limit_stops_before_second_stage(fictional):
    model, seen = scripted()
    with pytest.raises(IngestBudgetError, match='whole-run'):
        backend().extract_candidates(object(), fictional, model, request_limit=1)
    assert len(seen) == 1


def test_full_request_guard_includes_settings_and_schema(fictional):
    model, seen = scripted()
    with pytest.raises(IngestBudgetError, match='request budget'):
        backend().extract_candidates(object(), fictional, model, context=2048,
            request_output_tokens=512, settings={'openai_user': 'x' * 12000})
    assert not seen


def test_cumulative_output_budget_shared_across_stages(fictional):
    seen = []
    def respond(messages, info):
        seen.append(1)
        out = {'selected_id': 1} if len(seen) == 1 else {'items': []}
        return ModelResponse(parts=[TextPart(json.dumps(out))], usage=RequestUsage(input_tokens=50, output_tokens=150))
    with pytest.raises(IngestBudgetError, match='budget'):
        backend().extract_candidates(object(), fictional, FunctionModel(respond),
            request_output_tokens=200, cumulative_output_tokens=250)
    assert len(seen) == 2


def test_pdf_changed_during_model_call_cannot_produce_artifact(fictional):
    def mutate(prompt, *_):
        with fictional.open('ab') as f:
            f.write(b'\n% fictional mutation\n')
        return {'selected_id': 1}
    model, seen = scripted(mutate)
    with pytest.raises(ValueError, match='PDF changed'):
        backend().extract_candidates(object(), fictional, model)
    assert len(seen) == 1


def test_model_timeout_is_actually_cancelled(fictional):
    cancelled = []
    async def delayed(messages, info):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.append(True)
        return ModelResponse(parts=[TextPart('{"selected_id": 1}')])
    with pytest.raises(IngestBudgetError, match='timeout'):
        backend().extract_candidates(object(), fictional, FunctionModel(delayed), timeout_seconds=1)
    assert cancelled == [True]


def test_effective_budgets_are_reported_without_echoing_settings(ctx, fictional):
    model, _ = scripted()
    settings = {'temperature': 0.1, 'openai_user': 'fictional-private-setting'}
    out = backend().extract_candidates(ctx, fictional, model, context=16000, settings=settings,
        request_output_tokens=300, cumulative_output_tokens=1500, timeout_seconds=90,
        request_limit=4, retries=1)
    assert out.summary['budgets'] == {'context': 16000, 'request_output_tokens': 300,
        'cumulative_output_tokens': 1500, 'timeout_seconds': 90, 'request_limit': 4,
        'retries': 1, 'tool_calls_limit': 0}
    assert settings == {'temperature': 0.1, 'openai_user': 'fictional-private-setting'}
    assert 'fictional-private-setting' not in json.dumps(out.summary)


def test_caller_attempt_id_and_initial_pdf_hash_bind_publication(ctx, fictional):
    module = backend()
    import hashlib
    digest = hashlib.sha256(fictional.read_bytes()).hexdigest()
    model, _ = scripted()
    attempt = 'a' * 32
    out = module.extract_candidates(ctx, fictional, model, run_id=attempt, expected_pdf_sha256=digest)
    assert out.artifact['run_id'] == out.summary['run_id'] == attempt
    model, seen = scripted()
    with pytest.raises(ValueError, match='PDF digest'):
        module.extract_candidates(ctx, fictional, model, run_id=attempt, expected_pdf_sha256='0' * 64)
    assert not seen


@pytest.mark.parametrize('run_id', ['', '../escape', True, 'a' * 31, 'A' * 32])
def test_invalid_attempt_ids_fail_before_any_pdf_access(run_id):
    with pytest.raises(ValueError, match='run ID'):
        backend().extract_candidates(object(), 'missing.pdf', None, run_id=run_id)


def test_validation_retries_consume_same_request_budget_and_guard(fictional, monkeypatch):
    module = backend()
    checked = []
    original = module.RequestBudget.before_model_request
    async def count(self, ctx, request_context):
        checked.append(True)
        return await original(self, ctx, request_context)
    monkeypatch.setattr(module.RequestBudget, 'before_model_request', count)
    model, seen = scripted(lambda prompt, info, n: {'selected_id': 'bad'} if n == 1 else {'selected_id': 1})
    with pytest.raises(IngestBudgetError, match='whole-run'):
        module.extract_candidates(object(), fictional, model, retries=1, request_limit=2)
    assert len(seen) == len(checked) == 2


def test_geometry_failures_are_not_generic_filtered(fictional, monkeypatch):
    module = backend()
    original = module.candidates
    def wrong_geometry(pdf, page_number=1):
        headings, records, eligible = original(pdf, page_number)
        return headings, [{**r, 'bbox': [0, 0, 1, 1]} for r in records], eligible
    monkeypatch.setattr(module, 'candidates', wrong_geometry)
    model, _ = scripted()
    with pytest.raises(ValueError, match='evidence missing'):
        module.extract_candidates(object(), fictional, model)


def test_known_header_version_cannot_be_dropped(fictional):
    from kdbagent.ingest import PaperIdentity, Evidence
    module = backend()
    headings, _, _ = module.candidates(fictional)
    heading = headings[0]
    identity = PaperIdentity(title=heading['quote'], arxiv_id='9901.00001', version=None,
        quote=heading['quote'], page=1, bbox=heading['bbox'],
        support=[Evidence(quote='arXiv:9901.00001v2', page=1)])
    with pytest.raises(ValueError, match='version conflicts'):
        module.validate_candidates(fictional, identity, [])
    identity.version = 'v2'
    identity.support = []
    with pytest.raises(ValueError, match='identifier/version is not explicit'):
        module.validate_candidates(fictional, identity, [])


def test_read_only_preflight_failure_cannot_return_artifact(ctx, fictional, monkeypatch):
    module = backend()
    def reject(*args):
        raise ValueError('fictional immutable mapping conflict')
    monkeypatch.setattr(module, 'preflight_rows', reject)
    model, _ = scripted()
    with pytest.raises(ValueError, match='immutable mapping'):
        module.extract_candidates(ctx, fictional, model)
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone() == (0,)


@pytest.mark.parametrize('selected_id', [0, 999, True])
def test_title_rejection_or_unknown_title_id_fails_closed(fictional, selected_id):
    model, seen = scripted(lambda *_: {'selected_id': selected_id})
    with pytest.raises(Exception) as failure:
        backend().extract_candidates(object(), fictional, model)
    assert not isinstance(failure.value, AttributeError)
    assert len(seen) == 1


def test_whole_run_deadline_includes_deterministic_preflight(ctx, fictional, monkeypatch):
    module = backend()
    original = module.preflight_rows
    clock = [0]
    monkeypatch.setattr(module, 'monotonic', lambda: clock[0])
    def late(*args):
        result = original(*args)
        clock[0] = 181
        return result
    monkeypatch.setattr(module, 'preflight_rows', late)
    model, _ = scripted()
    with pytest.raises(IngestBudgetError, match='whole-run time'):
        module.extract_candidates(ctx, fictional, model)

