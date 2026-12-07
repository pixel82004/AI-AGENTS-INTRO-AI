"""Bounded extraction context with positioned text and relevant vocabulary only."""
import json
import re
from pathlib import Path

import pdfplumber
from pypdf import PdfReader
from kdb_tools import bundle as B
from kdb_tools.locate import find_quote
from kdb_tools.validate import normalize_name


def prepare(ctx, pdf, pages, text):
    normalized = normalize_name(text)
    vocabulary = []
    for page in B.load(ctx.root).concepts:
        fm = page.frontmatter or {}
        if fm.get('type') != 'Term':
            continue
        labels = [fm.get('pref_label', '')] + fm.get('alt_labels', [])
        if any(normalize_name(s) and normalize_name(s) in normalized for s in labels):
            vocabulary.append({'iri': fm['iri'], 'labels': labels})
    entities = []
    for table in ('models', 'datasets'):
        for iri, title, aliases in ctx.lake.con.execute('SELECT iri, title, aliases FROM ' + table).fetchall():
            if any(normalize_name(s) and normalize_name(s) in normalized for s in [title] + (aliases or [])):
                entities.append({'iri': iri, 'kind': table, 'name': title, 'aliases': aliases or []})
    geometry, tables, identifier_evidence = [], [], []
    with pdfplumber.open(pdf) as doc:
        if 1 in pages:
            # Literal header discovery only: no filename inference or semantic extraction.
            header_text = PdfReader(pdf).pages[0].extract_text() or ''
            for match in re.finditer(r'arXiv\s*:?\s*[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?', header_text, re.I):
                quote = match.group(0)
                boxes = find_quote(doc.pages[0], quote)
                if len(boxes) == 1:
                    evidence = {'quote': quote, 'page': 1, 'bbox': boxes[0]}
                    if evidence not in identifier_evidence:
                        identifier_evidence.append(evidence)
        for p in pages:
            page = doc.pages[p - 1]
            def bottom_box(box):
                return [round(box[0], 2), round(page.height - box[3], 2),
                        round(box[2], 2), round(page.height - box[1], 2)]
            def visible_box(box):
                # Table rulings may extend beyond the physical page. Context uses
                # only their visible intersection; strict crop and all evidence
                # validators remain unchanged.
                bounds = page.bbox
                clipped = (max(box[0], bounds[0]), max(box[1], bounds[1]),
                           min(box[2], bounds[2]), min(box[3], bounds[3]))
                return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None
            for table in page.find_tables():
                table_box = visible_box(table.bbox)
                if table_box is None:
                    continue
                rows = []
                for row in table.rows:
                    cells = []
                    for cell in row.cells:
                        cell_box = visible_box(cell) if cell else None
                        cells.append({'bbox': bottom_box(cell_box),
                                      'text': page.crop(cell_box).extract_text() or '',
                                      'bounds_clipped': cell_box != tuple(cell)}
                                     if cell_box else None)
                    rows.append(cells)
                tables.append({'page': p, 'table_bbox': bottom_box(table_box),
                               'bounds_clipped': table_box != tuple(table.bbox), 'rows': rows})
            # A PDF drawing run's bbox is not a logical table-cell association.
            # Supply word coordinates so side-by-side tables stay spatially distinct.
            words = page.extract_words()
            for word in words:
                if re.search(r'\d', word['text']):
                    nearby = [w for w in words if abs(w['top'] - word['top']) <= 3 and
                              abs(w['x0'] - word['x0']) <= page.width / 2]
                    geometry.append({'page': p, 'text': word['text'],
                                     'bbox': [round(word['x0'], 2), round(page.height - word['bottom'], 2),
                                              round(word['x1'], 2), round(page.height - word['top'], 2)],
                                     'row_words': [{'text': w['text'], 'x0': round(w['x0'], 2),
                                                    'x1': round(w['x1'], 2)} for w in nearby]})
    return text + '\nEXTRACTION CONTEXT (positions are not semantic associations):\n' + json.dumps({
        'document': Path(pdf).stem, 'pages': list(pages),
        'identifier_evidence': identifier_evidence,
        'terms': vocabulary, 'entities': entities, 'positioned_numeric_words': geometry,
        'ruled_tables': tables,
        'note': 'Use this exact document ID in find_quote/find_value; never guess another filename or version. '
                'Evidence must use only the listed pages. For a unique prose quote, use bbox=null. '
                'If a quote repeats, use only an exact bbox returned by a successful find_quote call. '
                'identifier_evidence contains located literal arXiv headers; when returning a paper identity, '
                'use a separate exact title quote and copy the matching identifier evidence into support. '
                'Do not combine a title and a remote header into one quote. '
                'Unknown terms require a cited ontology addition; do not invent IRIs. '
                'Never infer a cell label from another table or column.'}, ensure_ascii=False)
