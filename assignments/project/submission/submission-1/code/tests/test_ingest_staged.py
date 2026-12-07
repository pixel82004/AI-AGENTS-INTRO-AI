"""Only fictional PDF text and scripted Pydantic-AI models; no live requests."""
import json
import importlib
import pytest
from fpdf import FPDF
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart, TextPart
from test_starter import ctx, initialized, project, paper


@pytest.fixture
def fictional(tmp_path):
    path = tmp_path / 'misleading-1234.56789v9.pdf'
    pdf = FPDF(unit='pt', format='letter')
    for lines in [
        ['arXiv:9901.00001v2', 'Fictional Copper Study',
         'CopperBot is a fictional robot model.',
         'CopperTask CopperBench CopperSuite CopperArm use 12 trials.'],
        ['CopperBot success rate is 42.5 percent.'],
        ['Unrelated third page.'],
    ]:
        pdf.add_page(); pdf.set_font('Helvetica', size=10)
        for n, line in enumerate(lines):
            pdf.text(50, 80 + n * 25, line)
    pdf.output(str(path))
    return path


def scripted(callback):
    seen = []
    def respond(messages, info):
        seen.append(messages)
        out = callback(messages, info)
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])
        return ModelResponse(parts=[TextPart(json.dumps(out))])
    return FunctionModel(respond), seen


def staged():
    try:
        return importlib.import_module('kdbagent.ingest_staged')
    except ModuleNotFoundError:
        pytest.fail('opt-in staged extraction module is not implemented')


def test_empty_all_phases_is_incomplete_and_never_uses_filename(fictional):
    model, seen = scripted(lambda *_: {'items': [], 'deferred': [], 'not_present': True})
    out = staged().extract_paper(None, fictional, model, 32768, {}, pages_per_chunk=3)
    assert out.complete is False
    assert not out.facts
    assert out.paper.identity == '9901.00001'
    assert out.paper.version == 'v2'
    assert out.paper.title is None
    assert {c.kind for c in out.coverage} >= {'bibliography', 'model', 'dataset', 'benchmark', 'trained_on', 'result'}
    assert all(c.processed for c in out.coverage), out.deferred
    assert seen


def prompt_text(messages):
    from pydantic_ai.messages import UserPromptPart
    return '\n'.join(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))


def test_cross_page_conditions_are_supplied_and_validated(fictional, tmp_path):
    from pypdf import PdfReader, PdfWriter
    two = tmp_path / 'two.pdf'
    writer = PdfWriter()
    for page in PdfReader(fictional).pages[:2]:
        writer.add_page(page)
    writer.write(str(two))
    observed = []
    def respond(messages, info):
        prompt = prompt_text(messages)
        phase = prompt.split('PHASE: ')[1].split('\n')[0]
        out = {'items': [], 'deferred': [], 'not_present': True}
        if phase == 'bibliography':
            out.update(items=[{'title': 'Fictional Copper Study', 'quote': 'Fictional Copper Study', 'page': 1}], not_present=False)
        elif phase == 'model' and 'SOURCE PAGES: [1]' in prompt:
            out.update(items=[{'entity': 'CopperBot', 'sentence': 'A fictional model.', 'quote': 'CopperBot is a fictional robot model.', 'page': 1}], not_present=False)
        elif phase == 'benchmark' and 'SOURCE PAGES: [1]' in prompt:
            out['conditions'] = [{'quote': 'CopperTask CopperBench CopperSuite CopperArm use 12 trials.', 'page': 1,
                                  'task': 'CopperTask', 'benchmark': 'CopperBench', 'suite': 'CopperSuite', 'embodiment': 'CopperArm', 'trials': 12}]
        elif phase == 'result' and 'TARGET PAGES: [2]' in prompt:
            observed.append(prompt)
            out.update(items=[{'entity': 'CopperBot', 'sentence': 'Reported fictional result.', 'quote': 'CopperBot success rate is 42.5 percent.',
                'page': 2, 'support': [{'quote': 'CopperTask CopperBench CopperSuite CopperArm use 12 trials.', 'page': 1}],
                'value': 42.5, 'metric': 'success rate', 'task': 'CopperTask', 'benchmark': 'CopperBench', 'suite': 'CopperSuite',
                'embodiment': 'CopperArm', 'trials': 12, 'trials_reported': True}], not_present=False)
        return out
    model, _ = scripted(respond)
    out = staged().extract_paper(None, two, model, 32768, {}, pages_per_chunk=1)
    assert out.paper.title == 'Fictional Copper Study', out.deferred
    assert [f.value for f in out.facts if f.kind == 'result'] == [42.5], out.deferred
    assert observed and 'SOURCE PAGES: [1, 2]' in observed[0]
    assert '=== page 1 ===' in observed[0] and '12 trials' in observed[0]
    assert 'VALIDATED STATE' in observed[0]
    assert not out.complete  # no semantic preflight context was supplied


@pytest.mark.parametrize('mode', ['missing', 'escape', 'geometry', 'absence', 'drop'])
def test_invalid_candidates_repair_or_defer_never_silent(fictional, mode):
    attempts = []
    def respond(messages, info):
        prompt = prompt_text(messages)
        phase = prompt.split('PHASE: ')[1].split('\n')[0]
        out = {'items': [], 'deferred': [], 'not_present': True}
        if phase != 'dataset' or 'SOURCE PAGES: [1]' not in prompt:
            return out
        attempts.append(1)
        if mode == 'drop' and len(attempts) > 1:
            return out
        item = {'entity': 'CopperBot', 'sentence': 'Fictional.', 'quote': 'CopperBot is a fictional robot model.', 'page': 1}
        if mode == 'missing' or mode == 'drop':
            pass  # dataset collection is required, unlike legacy Fact
        elif mode == 'escape':
            item.update(quote='Unrelated third page.', page=3, collection=['simulation'])
        elif mode == 'geometry':
            item.update(collection=['simulation'], bbox=[0, 0, 1, 1])
        elif mode == 'absence':
            item.update(collection=['simulation'])
            # Error cannot be silently replaced by an empty extraction on retry.
            if len(attempts) > 1:
                return dict(out, deferred=['Collection method is unreported.'])
        return dict(out, items=[item], not_present=False)
    model, _ = scripted(respond)
    out = staged().extract_paper(None, fictional, model, 32768, {}, pages_per_chunk=1)
    assert not out.complete
    assert any(d.kind == 'dataset' and d.pages == [1] for d in out.deferred), out.deferred
    assert not [f for f in out.facts if f.kind == 'dataset']
    assert len(attempts) <= 2


def test_native_json_mode_uses_same_evidence_validators(fictional):
    model, _ = scripted(lambda *_: {'items': [], 'deferred': [], 'not_present': True})
    out = staged().extract_paper(None, fictional, model, 32768, {}, native_output=True)
    assert all(c.processed for c in out.coverage), out.deferred
    assert not out.complete


def test_real_read_only_preflight_plans_model_without_writes(ctx, fictional):
    before = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    def respond(messages, info):
        phase = prompt_text(messages).split('PHASE: ')[1].split('\n')[0]
        out = {'items': [], 'deferred': [], 'not_present': True}
        if phase == 'bibliography':
            out.update(items=[{'title': 'Fictional Copper Study', 'quote': 'Fictional Copper Study', 'page': 1}], not_present=False)
        if phase == 'model':
            out.update(items=[{'entity': 'CopperBot', 'sentence': 'A fictional model.', 'quote': 'CopperBot is a fictional robot model.', 'page': 1}], not_present=False)
        return out
    model, _ = scripted(respond)
    out = staged().extract_paper(ctx, fictional, model, 32768, {})
    assert out.preflight is not None, out.deferred
    assert out.preflight['counts']['models'] == 1
    assert not out.complete
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == before
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone() == (0,)
    assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone() == (0,)


def test_full_synthetic_result_can_complete_without_writes(ctx, fictional):
    from test_ingest_pipeline import seed_terms
    import shutil
    copied = ctx.root / 'papers' / fictional.name
    shutil.copyfile(fictional, copied)
    fictional = copied
    seed_terms(ctx, fictional)
    before = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    def respond(messages, info):
        phase = prompt_text(messages).split('PHASE: ')[1].split('\n')[0]
        out = {'items': [], 'deferred': [], 'not_present': True}
        if phase == 'bibliography':
            out.update(items=[{'title': 'Fictional Copper Study', 'quote': 'Fictional Copper Study', 'page': 1}], not_present=False)
        elif phase == 'model':
            out.update(items=[{'entity': 'CopperBot', 'sentence': 'Fictional.', 'quote': 'CopperBot is a fictional robot model.', 'page': 1}], not_present=False)
        elif phase == 'benchmark':
            out['conditions'] = [{'quote': 'CopperTask CopperBench CopperSuite CopperArm use 12 trials.', 'page': 1,
                'task': 'CopperTask', 'benchmark': 'CopperBench', 'suite': 'CopperSuite', 'embodiment': 'CopperArm', 'trials': 12}]
        elif phase == 'result':
            out.update(items=[{'entity': 'CopperBot', 'sentence': 'Fictional result.', 'quote': 'CopperBot success rate is 42.5 percent.',
                'page': 2, 'value': 42.5, 'metric': 'success rate', 'task': 'CopperTask', 'benchmark': 'CopperBench',
                'suite': 'CopperSuite', 'embodiment': 'CopperArm', 'trials': 12, 'trials_reported': True,
                'support': [{'quote': 'CopperTask CopperBench CopperSuite CopperArm use 12 trials.', 'page': 1}]}], not_present=False)
        return out
    model, _ = scripted(respond)
    out = staged().extract_paper(ctx, fictional, model, 32768, {}, native_output=True)
    assert out.complete, out.deferred
    assert out.preflight['counts']['results'] == 1
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == before
    assert ctx.lake.con.execute('SELECT count(*) FROM results').fetchone() == (0,)


@pytest.mark.parametrize('option', [dict(request_limit=13), dict(tool_calls_limit=25),
    dict(timeout_seconds=181), dict(request_output_tokens=8193), dict(cumulative_output_tokens=24577),
    dict(context=2048, request_output_tokens=2048)])
def test_bounds_fail_before_reading_pdf(option):
    from kdbagent.ingest_budget import IngestBudgetError
    with pytest.raises(IngestBudgetError):
        staged().extract_paper(None, 'does-not-exist.pdf', None, **option)
