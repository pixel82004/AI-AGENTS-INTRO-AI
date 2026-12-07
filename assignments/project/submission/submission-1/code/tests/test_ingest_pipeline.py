"""Offline ingestion tests: every document and lake here is fictional."""
from pathlib import Path

import pytest
from fpdf import FPDF
from pypdf import PdfReader
from kdb_tools import ground as G, validate as V
from kdbagent import ingest
from test_starter import ctx, initialized, project, scripted

TEXT = 'CopperBot is a fictional robot model.'

@pytest.fixture
def paper(tmp_path):
    p = tmp_path / 'project' / 'kdb' / 'papers' / '9901.00001v2.pdf'
    p.parent.mkdir(parents=True)
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional Copper Study')
    doc.set_subject('arXiv:9901.00001v2')
    doc.add_page()
    doc.set_font('Helvetica', size=10)
    for i, text in enumerate([TEXT, 'CopperBot also goes by CB.',
                             'CopperData is collected by synthetic simulation.',
                             'CopperBot uses CopperData for pretraining.',
                             'CopperBot success rate is 42.5 on CopperBench CopperSuite with CopperArm for CopperTask.',
                             'CopperBot success rate is 43.5 on CopperBench CopperSuite with CopperArm for CopperTask.',
                             'CopperBot success rate is 42.5 on CopperBench OtherSuite with CopperArm for CopperTask.',
                             'CopperBot is evaluated over 12 trials.',
                             '42.5', '42.5']):
        doc.text(60, 90 + 24 * i, text)
    doc.output(str(p))
    return p


def model_fact(**kwargs):
    return dict(entity='CopperBot', kind='model', sentence='A fictional model.', quote=TEXT, page=1, **kwargs)


def test_model_ingest_grounded_immutable_and_noop(ctx, paper):
    before = paper.read_bytes()
    agent = ingest.make_agent(scripted({'facts': [model_fact()]})[0])
    done = ingest.ingest(ctx, paper, agent, context=32768)
    assert len(done.rows) == 2
    assert ctx.lake.con.execute('SELECT title, arxiv_id, version FROM papers').fetchall() == [('Fictional Copper Study', '9901.00001', 'v2')]
    assert ctx.lake.con.execute('SELECT title FROM models').fetchall() == [('CopperBot',)]
    assert not done.checked.errors
    assert not V.validate(ctx.root, lake=ctx.lake).findings
    assert not G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings
    marked = list((ctx.root / 'annotated').glob('*.pdf'))
    assert len(marked) == 1
    assert len(PdfReader(marked[0]).pages[0].get('/Annots', [])) == 1
    counts = ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone()
    snapshot = marked[0].read_bytes()
    again = ingest.ingest(ctx, paper, agent, context=32768)
    assert again.rows == done.rows
    assert ctx.lake.con.execute('SELECT count(*) FROM kdb.action_log').fetchone() == counts
    assert marked[0].read_bytes() == snapshot
    assert paper.read_bytes() == before


def seed_terms(ctx, paper):
    from kdb_tools.seed import seed_action
    from kdb_tools.report import Report
    robotics = [('tasks', 'copper-task', 'CopperTask'),
                ('benchmarks', 'copper-bench', 'CopperBench'),
                ('benchmarks', 'copper-suite', 'CopperSuite'),
                ('benchmarks', 'other-suite', 'OtherSuite'),
                ('embodiments', 'copper-arm', 'CopperArm')]
    for domain, terms in [('robotics', robotics), ('datasets', [
        ('methods', 'simulation', 'synthetic simulation'), ('roles', 'pretraining', 'pretraining')])]:
        spec = {'domain': domain, 'base_iri': f'https://kdb.aegean.ai/{domain}/',
                'title': domain, 'description': 'Fictional test terms.', 'papers': {'fiction': paper.stem},
                'terms': [{'kind': kind, 'slug': slug, 'pref_label': label,
                           'scope': [{'text': 'Fictional definition.', 'quote': {
                               'paper': 'fiction', 'page': 1, 'text': TEXT}}]}
                          for kind, slug, label in terms]}
        report = Report('test', extra={'written': [], 'terms': 0, 'types': 0})
        seed_action(ctx, domain, spec, report)
        assert not report.findings


def typed_facts():
    return [model_fact(),
        dict(entity='CopperData', kind='dataset', sentence='Synthetic data.',
             quote='CopperData is collected by synthetic simulation.', page=1,
             collection=['synthetic simulation']),
        dict(entity='CopperBot', kind='trained_on', sentence='Uses CopperData for pretraining.',
             quote='CopperBot uses CopperData for pretraining.', page=1,
             dataset='CopperData', role='pretraining'),
        dict(entity='CopperBot', kind='result', sentence='Reported fictional result.',
             quote='CopperBot success rate is 42.5 on CopperBench CopperSuite with CopperArm for CopperTask.',
             page=1, value=42.5, metric='success rate', task='CopperTask',
             benchmark='CopperBench', suite='CopperSuite', embodiment='CopperArm', trials_reported=False)]


def test_typed_relations_conditions_and_seed_annotations(ctx, paper):
    seed_terms(ctx, paper)
    seed_comments = {str(a.get_object().get('/Contents')) for a in
                     PdfReader(ctx.root / 'annotated' / paper.name).pages[0].get('/Annots', [])}
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': typed_facts()})[0]), context=32768)
    assert not done.checked.errors
    assert ctx.lake.con.execute('SELECT value, trials, trials_reported FROM results').fetchall() == [(42.5, None, False)]
    assert ctx.lake.con.execute('SELECT count(*) FROM trained_on').fetchone()[0] == 1
    assert ctx.lake.con.execute('SELECT description FROM models').fetchone()[0] == TEXT
    assert not V.validate(ctx.root, lake=ctx.lake).findings
    assert not G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings
    # New evidence copies must retain the highlights written by seed_action.
    marked = next((ctx.root / 'annotated').glob('*-' + done.paper.sha256[:12] + '.pdf'))
    comments = [str(a.get_object().get('/Contents')) for a in PdfReader(marked).pages[0].get('/Annots', [])]
    assert seed_comments and seed_comments <= set(comments)


def test_aliases_merge_same_entity_and_preserve_old_evidence(ctx, paper):
    first = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': [model_fact()]})[0]), context=32768)
    alias = dict(entity='CB', kind='model', sentence='Alias for CopperBot.',
                 quote='CopperBot also goes by CB.', page=1, aliases=['CopperBot'])
    ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': [alias]})[0]), context=32768)
    import json
    rows = ctx.lake.con.execute('SELECT title, aliases, evidence FROM models').fetchall()
    assert len(rows) == 1
    assert rows[0][0] == 'CopperBot'
    assert 'CB' in rows[0][1]
    assert len(json.loads(rows[0][2])) == 2


def test_paper_identity_can_be_extracted_without_metadata(ctx, paper, tmp_path):
    from pypdf import PdfWriter
    out = tmp_path / 'anonymous.pdf'
    writer = PdfWriter(clone_from=paper)
    writer.add_metadata({'/Title': ''})
    with out.open('wb') as f:
        writer.write(f)
    # Identity must itself be anchored; this fixture provides no arXiv text, so
    # a model cannot invent an identifier from an unrelated quote.
    model = scripted({'facts': [], 'paper': {'title': 'Invented', 'arxiv_id': '9911.99999',
                                          'quote': TEXT, 'page': 1}})[0]
    with pytest.raises(Exception, match='retries|identity|title|identifier'):
        ingest.ingest(ctx, out, ingest.make_agent(model), context=32768)


@pytest.mark.parametrize('change, message', [
    ({'value': 999.0}, 'value'),
    ({'suite': 'NonexistentSuite'}, 'term'),
    ({'trials_reported': None}, 'trials'),
    ({'trials': 50, 'trials_reported': True}, 'trials'),
    ({'metric': 'unreported metric'}, 'metric'),
])
def test_invalid_results_are_explicit_errors_before_factual_writes(ctx, paper, change, message):
    seed_terms(ctx, paper)
    fact = dict(typed_facts()[-1], **change)
    with pytest.raises(ValueError, match=message):
        ingest.write_rows(ctx, ingest.register(ctx, paper), [ingest.Fact(**fact)])
    assert ctx.lake.con.execute('SELECT count(*) FROM results').fetchone()[0] == 0
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone()[0] == 0


def test_no_facts_still_registers_known_paper(ctx, paper):
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({'facts': []})[0]), context=32768)
    assert len(done.rows) == 1
    assert ctx.lake.con.execute('SELECT count(*) FROM papers').fetchone()[0] == 1


def test_prompt_contains_geometry_terms_and_existing_entities(ctx, paper):
    seed_terms(ctx, paper)
    captured = []
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, ToolCallPart, UserPromptPart
    def respond(messages, info):
        captured.extend(str(p.content) for m in messages for p in m.parts if isinstance(p, UserPromptPart))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    ingest.ingest(ctx, paper, ingest.make_agent(FunctionModel(respond)), context=32768)
    sent = '\n'.join(captured)
    assert 'bbox' in sent
    assert 'https://kdb.aegean.ai/robotics/benchmarks/copper-suite' in sent


def test_valid_extracted_identity_writes_paper_without_facts(ctx, tmp_path):
    out = tmp_path / 'anonymous.pdf'
    title = 'Fictional Ruby Study'
    line = title + ' arXiv:9901.00003v4'
    doc = FPDF(unit='pt', format='letter')
    doc.add_page(); doc.set_font('Helvetica', size=10); doc.text(60, 90, line)
    doc.output(str(out))
    model = scripted({'facts': [], 'paper': {'title': title, 'arxiv_id': '9901.00003',
                                          'version': 'v4', 'quote': line, 'page': 1}})[0]
    done = ingest.ingest(ctx, out, ingest.make_agent(model), context=32768)
    assert ctx.lake.con.execute('SELECT title, arxiv_id, version FROM papers').fetchall() == [(title, '9901.00003', 'v4')]
    assert len(done.rows) == 1


def test_repeated_value_rejected_even_with_bbox_without_reliable_context(ctx, paper):
    import pdfplumber
    from kdb_tools.locate import find_quote
    seed_terms(ctx, paper)
    with pdfplumber.open(paper) as doc:
        box = find_quote(doc.pages[0], '42.5')[-1]
    fact = dict(typed_facts()[-1], quote='42.5', bbox=box,
                support=[{'quote': typed_facts()[-1]['quote'], 'page': 1}])
    with pytest.raises(ValueError, match='context|cell|ambiguous'):
        ingest.write_rows(ctx, ingest.register(ctx, paper), [ingest.Fact(**fact)])
