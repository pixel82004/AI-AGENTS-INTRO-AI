"""Synthetic-only regression for explicit extraction lookup identity."""
import json
from pathlib import Path

import pytest
from fpdf import FPDF

from kdbagent import ingest
from kdbagent.ingest_prompt import prepare
from test_starter import ctx, initialized, paper, project


def fictional_pdf(ctx):
    path = ctx.root / 'papers' / '9909.00001.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(unit='pt', format='letter')
    pdf.set_title('Fictional Lookup Study')
    pdf.set_subject('arXiv:9909.00001v1')
    pdf.add_page()
    pdf.set_font('Helvetica', size=10)
    pdf.text(60, 90, 'CopperBot is a fictional robot model.')
    pdf.output(str(path))
    return path


def test_prompt_binds_tools_to_actual_document_and_chunk(ctx):
    pdf = fictional_pdf(ctx)
    prepared = prepare(ctx, pdf, [1], '=== page 1 ===\nCopperBot is a fictional robot model.')
    payload = json.loads(prepared.split('EXTRACTION CONTEXT (positions are not semantic associations):\n', 1)[1])
    assert payload['document'] == '9909.00001'
    assert payload['pages'] == [1]
    assert 'bbox=null' in payload['note']
    assert 'Never guess a bbox' in ingest.INSTRUCTIONS


def test_rotated_identifier_is_registered_and_supplied_as_verified_evidence(ctx):
    path = ctx.root / 'papers' / '9909.00002.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(unit='pt', format='letter')
    pdf.set_title('Fictional Rotated Study')
    pdf.add_page()
    pdf.set_font('Helvetica', size=10)
    pdf.text(60, 90, 'Fictional Rotated Study')
    with pdf.rotation(90, x=24, y=500):
        pdf.text(24, 500, 'arXiv:9909.00002v3')
    pdf.output(str(path))
    registered = ingest.register(ctx, path)
    assert registered.identity == '9909.00002'
    assert registered.version == 'v3'
    payload = json.loads(prepare(ctx, path, [1], 'Fictional Rotated Study').split(
        'EXTRACTION CONTEXT (positions are not semantic associations):\n', 1)[1])
    assert len(payload['identifier_evidence']) == 1
    evidence = ingest.Evidence(**payload['identifier_evidence'][0])
    from kdbagent.ingest_evidence import evidence_refs
    refs = evidence_refs(registered, evidence)
    assert refs[0]['page'] == 1
    assert '9909.00002v3' in refs[0]['quote']
    assert payload['identifier_evidence'][0]['bbox'] == refs[0]['bbox']


def test_incorrect_model_bbox_is_still_rejected(ctx):
    pdf = fictional_pdf(ctx)
    paper = ingest.register(ctx, pdf)
    fact = ingest.Fact(entity='CopperBot', kind='model', sentence='A fictional model.',
                       quote='CopperBot is a fictional robot model.', page=1,
                       bbox=[0, 0, 1, 1])
    with pytest.raises(ValueError, match='evidence missing or ambiguous'):
        ingest.write_rows(ctx, paper, [fact])
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone()[0] == 0
