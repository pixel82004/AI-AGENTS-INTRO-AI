"""Review regressions: generated PDFs/temp lakes only; never provider requests."""
import json

from fpdf import FPDF
from pypdf import PdfWriter
import pytest
from pydantic_ai import models
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import RequestUsage
from kdbagent import ingest
from test_starter import ctx, initialized, project, scripted
from test_ingest_pipeline import paper, model_fact, seed_terms, typed_facts


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def test_large_tool_result_blocked_before_second_request(ctx, paper):
    calls = []
    def respond(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart('huge', {})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    agent = ingest.make_agent(FunctionModel(respond))
    @agent.tool_plain
    def huge() -> str:
        """Return fictional oversized data."""
        return 'x' * 160000
    with pytest.raises(ValueError, match='budget|context'):
        ingest.ingest(ctx, paper, agent, context=32768)
    assert len(calls) == 1
    assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone()[0] == 0


def test_provider_reported_input_gap_is_error(ctx, paper):
    class ReportingModel(FunctionModel):
        @property
        def system(self):
            return 'offline-reporting-provider'
    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})],
                             usage=RequestUsage(input_tokens=1, output_tokens=10))
    agent = ingest.make_agent(ReportingModel(respond))
    with pytest.raises(ValueError, match='truncation|reported'):
        ingest.extract(agent, paper, [1], 'fictional ' * 1800)


def test_reject_changed_media_for_existing_paper_before_registration(ctx, paper, tmp_path):
    agent = ingest.make_agent(scripted({'facts': [model_fact()]})[0])
    first = ingest.ingest(ctx, paper, agent, context=32768)
    writer = PdfWriter(clone_from=paper)
    writer.add_metadata({'/Subject': 'arXiv:9901.00001v3'})
    newer = tmp_path / 'fictional-v3.pdf'
    writer.write(newer)
    before = ctx.lake.con.execute('SELECT * FROM kdb.media ORDER BY sha256').fetchall()
    with pytest.raises(ValueError, match='different|immutable|hash|version'):
        ingest.ingest(ctx, newer, agent, context=32768)
    assert ctx.lake.con.execute('SELECT * FROM kdb.media ORDER BY sha256').fetchall() == before
    assert ctx.lake.con.execute('SELECT media, version FROM papers').fetchone() == (first.paper.sha256, 'v2')
    evidence = json.loads(ctx.lake.con.execute('SELECT evidence FROM models').fetchone()[0])
    assert evidence[0]['sha256'] == first.paper.sha256
    assert ctx.lake.con.execute('SELECT arxiv_id FROM papers WHERE media = ?', [evidence[0]['sha256']]).fetchone() == ('9901.00001',)
    ingest.ingest(ctx, paper, agent, context=32768)
    assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone()[0] == 1


def test_direct_write_rejects_changed_paper_mapping(ctx, paper):
    agent = ingest.make_agent(scripted({'facts': [model_fact()]})[0])
    first = ingest.ingest(ctx, paper, agent, context=32768)
    from dataclasses import replace
    with pytest.raises(ValueError, match='different|immutable|hash|version'):
        ingest.write_rows(ctx, replace(first.paper, sha256='0' * 64, version='v3'), [])
    assert ctx.lake.con.execute('SELECT media FROM papers').fetchone()[0] == first.paper.sha256


@pytest.mark.parametrize('simultaneous', [False, True])
def test_contest_direction_follows_insertion_not_hash_and_rerun_is_noop(ctx, paper, simultaneous):
    from kdbagent.ingest_rows import Planner
    from kdbagent.ingest_evidence import evidence_refs
    seed_terms(ctx, paper)
    registered = ingest.register(ctx, paper)
    candidates = [typed_facts()[-1], dict(typed_facts()[-1], value=43.5,
                  quote=typed_facts()[-1]['quote'].replace('42.5', '43.5'))]
    planner = Planner(ctx, registered)
    for raw in candidates:
        fact = ingest.Fact(**raw)
        planner.fact(fact, evidence_refs(registered, fact))
    keyed = {r['value']: iri for (t, iri), r in planner.pending.items() if t == 'results'}
    older, newer = sorted(candidates, key=lambda f: keyed[f['value']], reverse=True)
    assert keyed[older['value']] > keyed[newer['value']]
    if simultaneous:
        ingest.write_rows(ctx, registered, [ingest.Fact(**older), ingest.Fact(**newer)])
    else:
        ingest.write_rows(ctx, registered, [ingest.Fact(**older)])
        ingest.write_rows(ctx, registered, [ingest.Fact(**newer)])
    expected = [(keyed[older['value']] + '#evidence/0', [keyed[newer['value']] + '#evidence/0'])]
    assert ctx.lake.con.execute('SELECT claim, disputed_by FROM contested').fetchall() == expected
    before = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    ingest.write_rows(ctx, registered, [ingest.Fact(**newer), ingest.Fact(**older)])
    assert ctx.lake.con.execute('SELECT claim, disputed_by FROM contested').fetchall() == expected
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == before
    assert ctx.lake.con.execute('SELECT count(*) FROM results').fetchone()[0] == 2


def table_pdf(path):
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Table Study'); doc.set_subject('arXiv:9901.00001v2')
    doc.add_page(); doc.set_font('Helvetica', size=10)
    doc.text(40, 55, 'CopperBot is a fictional robot model.')
    doc.text(40, 75, 'CopperBench CopperSuite CopperArm CopperTask.')
    # Two neighboring, genuinely spaced tables, including a repeated value.
    for left, model in [(40, 'CopperBot'), (330, 'SilverBot')]:
        for y in [120, 150, 180, 210]:
            doc.line(left, y, left + 240, y)
        for x in [left, left + 125, left + 240]:
            doc.line(x, 120, x, 210)
        doc.text(left + 8, 140, 'Model')
        doc.text(left + 133, 140, 'success rate')
        doc.text(left + 8, 170, model)
        doc.text(left + 133, 170, '42.5')
        doc.text(left + 8, 200, 'OtherBot')
        doc.text(left + 133, 200, '42.5')
    doc.output(str(path))


def table_fact(path, *, neighbor=False) -> dict:
    import pdfplumber
    from kdb_tools.locate import find_quote
    with pdfplumber.open(path) as doc:
        page = doc.pages[0]
        cells = sorted(find_quote(page, '42.5'), key=lambda b: (b[0], -b[1]))
        row = next(b for b in find_quote(page, 'CopperBot') if b[1] < 650)
        header = sorted(find_quote(page, 'success rate'), key=lambda b: b[0])[0]
        return dict(typed_facts()[-1], quote='42.5', bbox=cells[2 if neighbor else 0],
                    table_cell={'row_label': {'quote': 'CopperBot', 'page': 1, 'bbox': row},
                                'column_header': {'quote': 'success rate', 'page': 1, 'bbox': header},
                                'table_bbox': [40, 582, 280, 672]},
                    support=[{'quote': 'CopperBench CopperSuite CopperArm CopperTask.', 'page': 1}])


def test_widely_spaced_table_cell_grounded_with_individual_anchors(ctx, paper):
    import pdfplumber
    from kdb_tools.locate import find_quote
    from kdb_tools import validate as V, ground as G
    table_pdf(paper)
    seed_terms(ctx, paper)
    with pdfplumber.open(paper) as doc:
        assert not find_quote(doc.pages[0], 'CopperBot 42.5')
    raw = table_fact(paper)
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': [raw]})[0]), context=32768)
    assert not done.checked.errors
    evidence = json.loads(ctx.lake.con.execute('SELECT evidence FROM results').fetchone()[0])
    assert [r['quote'] for r in evidence] == ['42.5', 'CopperBot', 'success rate', 'CopperBench CopperSuite CopperArm CopperTask.']
    assert not V.validate(ctx.root, lake=ctx.lake).findings
    assert not G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings
    from pypdf import PdfReader
    marked = next((ctx.root / 'annotated').glob('*-' + done.paper.sha256[:12] + '.pdf'))
    assert len(PdfReader(marked).pages[0]['/Annots']) >= len(evidence)


def test_neighbor_table_cannot_supply_numeric_cell(ctx, paper):
    table_pdf(paper)
    seed_terms(ctx, paper)
    with pytest.raises(ValueError, match='table|row|column'):
        ingest.write_rows(ctx, ingest.register(ctx, paper), [ingest.Fact(**table_fact(paper, neighbor=True))])
    assert ctx.lake.con.execute('SELECT count(*) FROM results').fetchone()[0] == 0


@pytest.mark.parametrize('mode', ['requests', 'tool_calls', 'output'])
def test_chunk_usage_limits_are_safe_errors(ctx, paper, mode):
    calls = []
    def respond(messages, info):
        calls.append(messages)
        if mode == 'output':
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})],
                                 usage=RequestUsage(input_tokens=10, output_tokens=9000))
        return ModelResponse(parts=[ToolCallPart('ping', {}) for _ in range(25 if mode == 'tool_calls' else 1)])
    agent = ingest.make_agent(FunctionModel(respond))
    @agent.tool_plain
    def ping() -> str:
        """Return a fictional tool result."""
        return 'ok'
    with pytest.raises(ValueError, match='budget|limit'):
        ingest.extract(agent, paper, [1], 'fictional fixture')
    assert len(calls) <= 12


def test_chunk_timeout_is_bounded_and_safe(ctx, paper, monkeypatch):
    import asyncio
    async def respond(messages, info):
        await asyncio.sleep(1)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    agent = ingest.make_agent(FunctionModel(function=respond), settings={'max_tokens': 99999})
    original = agent.run_sync
    def shortened(*args, **kwargs):
        assert kwargs['timeout'] == 120
        assert kwargs['model_settings']['max_tokens'] == 2048
        # Exercise actual Pydantic timeout cancellation without waiting two minutes.
        kwargs['timeout'] = 0.01
        return original(*args, **kwargs)
    monkeypatch.setattr(agent, 'run_sync', shortened)
    with pytest.raises(ValueError, match='timeout'):
        ingest.extract(agent, paper, [1], 'fictional fixture')


def test_actual_context_reaches_chunk_and_bounds_second_request(ctx, paper):
    calls, contexts = [], []
    def respond(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[ToolCallPart('data', {})] if len(calls) == 1 else
                             [ToolCallPart(info.output_tools[0].name, {'facts': []})])
    agent = ingest.make_agent(FunctionModel(respond))
    from pydantic_ai import RunContext
    from kdb_tools.agent import Chunk
    @agent.tool
    def data(ctx: RunContext[Chunk]) -> str:
        """Return a fictional moderately sized tool result."""
        contexts.append(ctx.deps.ingest_context)
        return 'x' * 30000
    with pytest.raises(ValueError, match='budget|context'):
        ingest.ingest(ctx, paper, agent, context=16384)
    assert contexts == [16384]
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['wrong_row', 'wrong_header', 'missing_bbox', 'fake_table', 'wide_prose'])
def test_table_requires_trustworthy_anchors(ctx, paper, change):
    import pdfplumber
    from kdb_tools.locate import find_quote
    table_pdf(paper)
    seed_terms(ctx, paper)
    raw = table_fact(paper)
    with pdfplumber.open(paper) as doc:
        if change == 'wrong_row':
            raw['table_cell']['row_label'] = {'quote': 'OtherBot', 'page': 1,
                  'bbox': sorted(find_quote(doc.pages[0], 'OtherBot'), key=lambda b: b[0])[0]}
            raw['entity'] = 'OtherBot'
        elif change == 'wrong_header':
            raw['table_cell']['column_header']['bbox'] = sorted(find_quote(doc.pages[0], 'success rate'), key=lambda b: b[0])[-1]
        elif change == 'missing_bbox':
            raw['bbox'] = None
        elif change == 'fake_table':
            raw['table_cell']['table_bbox'] = [0, 0, 612, 792]
        else:
            raw.pop('table_cell')
            raw['quote'] = 'CopperBot 42.5'
            raw['bbox'] = None
    with pytest.raises(ValueError, match='table|row|column|ambiguous|evidence'):
        ingest.write_rows(ctx, ingest.register(ctx, paper), [ingest.Fact(**raw)])
    assert ctx.lake.con.execute('SELECT count(*) FROM results').fetchone()[0] == 0
