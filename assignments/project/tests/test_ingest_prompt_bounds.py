"""Fictional PDF only: detected table rulings can cross physical page bounds."""
import json
import pdfplumber
from fpdf import FPDF
from kdbagent.ingest_prompt import prepare
from test_starter import ctx, initialized, project, paper


def edge_table(ctx):
    path = ctx.root / 'papers' / '9909.00991.pdf'
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF(unit='pt', format='letter')
    pdf.set_auto_page_break(False)
    pdf.add_page()
    pdf.set_font('Helvetica', size=10)
    pdf.rect(-2, 700, 200, 110)
    pdf.line(100, 700, 100, 810)
    pdf.line(-2, 750, 198, 750)
    pdf.text(10, 730, 'Fictional 42.5')
    pdf.text(110, 730, 'Fictional cell')
    pdf.output(str(path))
    return path


def test_detected_offpage_rulings_use_only_real_page_intersection(ctx):
    path = edge_table(ctx)
    with pdfplumber.open(path) as document:
        page = document.pages[0]
        tables = page.find_tables()
        assert tables and any(t.bbox[0] < page.bbox[0] or t.bbox[3] > page.bbox[3] for t in tables)
        width, height = page.width, page.height
    result = prepare(ctx, path, [1], 'Fictional 42.5 Fictional cell')
    payload = json.loads(result.split('EXTRACTION CONTEXT (positions are not semantic associations):\n', 1)[1])
    assert payload['ruled_tables']
    seen = []
    for table in payload['ruled_tables']:
        x0,y0,x1,y1 = table['table_bbox']
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        assert table['bounds_clipped'] is True
        for row in table['rows']:
            for cell in row:
                if cell is None:
                    continue
                x0,y0,x1,y1 = cell['bbox']
                assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
                seen.append(cell['text'])
    assert any('42.5' in text for text in seen)
