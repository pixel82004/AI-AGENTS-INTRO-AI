"""Deterministic evidence geometry, stable keys and non-destructive merging."""
import hashlib
import json

import pdfplumber
from pypdf import PdfReader, PdfWriter
from io import BytesIO
from kdb_tools.media import annotated_copies, fetch
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote, inside
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.validate import normalize_name


def ensure_paper_mapping(ctx, identity, sha256, version=None):
    """Paper identity/media mappings are immutable, including direct write callers."""
    if not identity:
        return
    rows = ctx.lake.con.execute('SELECT media, version FROM papers WHERE arxiv_id = ?', [identity]).fetchall()
    for media, old_version in rows:
        if media != sha256 or (old_version and version and old_version != version):
            raise ValueError(f'paper {identity} has an immutable media mapping; different hash/version requires explicit resolution')


def stable_id(ctx, table, value):
    normalized = normalize_name(value) if table in ('models', 'datasets', 'papers') else value
    return ctx.iri_base + table + '/' + hashlib.sha256(normalized.encode()).hexdigest()[:24]


def unique(items):
    out, seen = [], set()
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def merge_row(old, new):
    out = dict(new)
    if not old:
        return out
    for col in ('evidence', 'aliases', 'collection', 'tasks', 'embodiments', 'modalities'):
        if col in new:
            prior = old.get(col) or []
            if isinstance(prior, str):
                prior = json.loads(prior)
            out[col] = unique(prior + new[col])
    # Entity descriptions are accumulated, never silently overwritten by another paper.
    if old.get('description') and new.get('description'):
        out['description'] = '\n'.join(unique(old['description'].split('\n') + [new['description']]))
    return out


def evidence_refs(paper, fact):
    refs = [_one_ref(paper, fact)]
    table = getattr(fact, 'table_cell', None)
    if table is not None:
        refs.extend([_one_ref(paper, table.row_label), _one_ref(paper, table.column_header)])
        _table_cell(paper, fact, refs)
    refs.extend(_one_ref(paper, q) for q in getattr(fact, 'support', []))
    return unique(refs)


def _table_cell(paper, fact, refs):
    """Verify a cell and independent anchors against a real PDF table grid.

    Only ruled tables with unambiguous cells are supported. A supplied rectangle
    alone is not proof of a table; never turn a wide row into a prose quote.
    """
    primary, label, header = refs
    context = fact.table_cell
    if fact.kind != 'result' or fact.bbox is None:
        raise ValueError('table cell requires a result and exact numeric bbox')
    if any(r['page'] != primary['page'] for r in (label, header)):
        raise ValueError('table anchors must be on the numeric cell page')
    if normalize_name(fact.entity) != normalize_name(label['quote']):
        raise ValueError('table row label must exactly identify the model')
    if normalize_name(fact.metric or '') != normalize_name(header['quote']):
        raise ValueError('table column header must exactly identify the metric')
    with pdfplumber.open(paper.pdf) as doc:
        page = doc.pages[primary['page'] - 1]
        def bottom_box(box):
            return [box[0], page.height - box[3], box[2], page.height - box[1]]
        tables = [t for t in page.find_tables() if all(
            abs(a - b) <= 1 for a, b in zip(bottom_box(t.bbox), context.table_bbox))]
        if len(tables) != 1:
            raise ValueError('table bbox must match one detected ruled table')
        table = tables[0]
        def cell_for(ref):
            found = [(i, j, cell) for i, row in enumerate(table.rows)
                     for j, cell in enumerate(row.cells) if cell is not None and
                     inside(ref['bbox'], bottom_box(cell), slack=0.1)]
            if len(found) != 1:
                raise ValueError('table evidence must occupy one unambiguous cell in the same table')
            return found[0]
        numeric, row, col = [cell_for(r) for r in refs]
        if numeric[0] != row[0] or numeric[1] != col[1] or row[1] >= numeric[1] or col[0] >= numeric[0]:
            raise ValueError('table anchors do not establish the same row and column')
        # A cell cannot hide multiple/repeated numeric entries selected by a bbox.
        box = bottom_box(numeric[2])
        matches = [b for b in find_quote(page, primary['quote']) if inside(b, box, slack=0.1)]
        if len(matches) != 1:
            raise ValueError('ambiguous repeated value within table cell')
        text = page.crop(numeric[2]).extract_text() or ''
        if text.strip() != primary['quote'].strip():
            raise ValueError('table primary quote must be the exact numeric cell value')


def _one_ref(paper, fact):
    with pdfplumber.open(paper.pdf) as doc:
        if not 1 <= fact.page <= len(doc.pages):
            raise ValueError(f'invalid evidence page: {fact.page}')
        boxes = find_quote(doc.pages[fact.page - 1], fact.quote)
        if getattr(fact, 'bbox', None) is not None:
            if len(fact.bbox) != 4:
                raise ValueError('bbox requires four coordinates')
            boxes = [b for b in boxes if inside(b, fact.bbox)]
        if len(boxes) != 1:
            raise ValueError(f'evidence missing or ambiguous ({len(boxes)} matches): {fact.quote!r}')
    return {'sha256': paper.sha256, 'page': fact.page, 'bbox': boxes[0], 'quote': fact.quote}


def annotate_refs(ctx, paper, refs):
    if not refs:
        return
    dst = ctx.root / 'annotated' / f'{paper.pdf.stem}-{paper.sha256[:12]}.pdf'
    # Merge all registered copies, not just whichever seed happened to run last.
    # Content-addressed originals and older annotated registrations are never changed.
    reader = PdfReader(dst if dst.exists() else paper.pdf)
    writer = PdfWriter(clone_from=reader)
    known = set()
    def annotation_key(page, annotation):
        return (page, str(annotation.get('/Contents', '')), str(annotation.get('/Subtype', '')),
                tuple(round(float(v), 2) for v in annotation.get('/Rect', [])))
    for p, page in enumerate(reader.pages):
        for a in page.get('/Annots', []):
            known.add(annotation_key(p, a.get_object()))
    changed = False
    copies = []
    seed = ctx.root / 'annotated' / paper.pdf.name
    if seed.exists() and seed != dst:
        candidate = PdfReader(seed)
        if len(candidate.pages) != len(reader.pages) or any(
            a.extract_text() != b.extract_text() for a, b in zip(candidate.pages, reader.pages)
        ):
            raise ValueError('seed annotated copy does not match original page text')
        copies.append(candidate)
    for media in annotated_copies(ctx.lake, paper.sha256):
        data = fetch(ctx.store, media)
        if not isinstance(data, bytes):
            raise ValueError(data)
        copies.append(PdfReader(BytesIO(data)))
    for prior in copies:
        if len(prior.pages) != len(reader.pages):
            raise ValueError('registered annotated copy has different page count')
        for p, page in enumerate(prior.pages):
            for a in page.get('/Annots', []):
                annotation = a.get_object()
                key = annotation_key(p, annotation)
                if key not in known:
                    writer.add_annotation(p, annotation.clone(writer))
                    known.add(key)
                    changed = True
    if changed:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('wb') as stream:
            writer.write(stream)
    existing = set()
    reader = PdfReader(dst if dst.exists() else paper.pdf)
    for p, page in enumerate(reader.pages, 1):
        for ref in page.get('/Annots', []):
            a = ref.get_object()
            existing.add((p, str(a.get('/Contents', '')), tuple(round(float(v), 2) for v in a.get('/Rect', []))))
    marks = []
    for ref in unique(refs):
        comment = 'ingest:' + hashlib.sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest()[:24]
        key = ref['page'], comment, tuple(ref['bbox'])
        if key not in existing:
            marks.append((ref['page'], ref['quote'], comment, ref['bbox']))
    if marks:
        found = highlight(paper.pdf, dst, marks)
        if not all(found):
            raise ValueError('failed to highlight validated evidence')
    if dst.exists():
        RegisterMedia().submit(ctx, {'path': str(dst), 'origin': 'evidence highlights by ingest',
                                     'annotates': paper.sha256})
