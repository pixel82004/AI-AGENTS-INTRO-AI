"""M4 literal numerical proposals on the shared candidate request path.

Not semantic authorization or whole-paper coverage. Only unambiguous ruled-table
cells with independent original row/column anchors may become literal proposals.
The existing TableCellEvidence validator is never bypassed.
"""
import json
import re
from decimal import Decimal
from typing import Literal

import pdfplumber
from pydantic import Field, FiniteFloat

from .training_selection import Selection, TermChoice
from .ingest import Evidence, Fact, TableCellEvidence
from kdb_tools.locate import find_quote, inside
from .ingest_evidence import evidence_refs
from .ingest_preflight import check_fact_contract
from .ingest_rows import Planner


class TrialChoice(Selection):
    count: int = Field(ge=1)
    source_ids: list[int] = Field(min_length=1)


class TableChoice(Selection):
    table_id: int
    row_source_id: int
    column_source_id: int


class ResultChoice(Selection):
    entity: str
    source_id: int
    format: str = Field(pattern='^(prose|table)$')
    value: FiniteFloat | None
    metric: str | None
    task: TermChoice | None
    benchmark: TermChoice | None
    suite: TermChoice | None
    embodiment: TermChoice | None
    perturbation: TermChoice | None
    trials: TrialChoice | None
    table: TableChoice | None = None


class ResultChoices(Selection):
    items: list[ResultChoice]


class ProseResultChoice(Selection):
    entity: str
    source_id: int
    format: Literal['prose']
    value: FiniteFloat | None
    metric: str | None
    task: TermChoice | None
    benchmark: TermChoice | None
    suite: TermChoice | None
    embodiment: TermChoice | None
    perturbation: TermChoice | None
    trials: TrialChoice | None
    table: None = None


class ProseResultChoices(Selection):
    items: list[ProseResultChoice]


# Scan a whole numeric-looking lexeme before validating it. A regex that merely
# finds valid substrings can turn malformed grouping, fractions or exponent tails
# into a different printed value. Only ASCII base-10 notation is supported.
_INTEGER = r'(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)'
_NUMERIC_LEXEME = r'(?<![\w.,+/\-\u2212])[+\-\u2212]?[0-9][\w.,+/\-\u2212]*'


def _numeric_tokens(text, *, trials=False):
    pattern = _NUMERIC_LEXEME
    if trials:
        pattern += r'(?=\s+(?:evaluation\s+)?trials\b)'
    grammar = _INTEGER if trials else r'-?' + _INTEGER + r'(?:\.[0-9]+)?'
    tokens = []
    for match in re.finditer(pattern, text, re.I):
        token = match.group()
        # Do not trim or repair punctuation inside a numeric-looking lexeme.
        # Unsupported/ambiguous notation fails closed, including trailing dots.
        if re.fullmatch(grammar, token) is None:
            raise ValueError('unsupported printed trial-count token' if trials else
                             'unsupported printed result token at original scale')
        tokens.append(token)
    return tokens


def extract_results(ctx, paper, sources, mentions, facts, ask, allowed_pages, *,
                    result_stages=False, stage_progress=None):
    """One guarded request; all original pages are actually supplied, no expansion.

    Validate supplied fields even on a deferred proposal. No trial absence audit
    exists here, so null trials always defer and false is not in this schema.
    """
    from .ingest_candidates import validate_entity_name
    planner = Planner(ctx, paper)
    allowed = sorted(set(allowed_pages))
    pages, tables = [], []
    with pdfplumber.open(paper.pdf) as doc:
        for number in allowed:
            page = doc.pages[number - 1]
            pages.append({'page': number, 'text': page.extract_text() or ''})
            for table in page.find_tables():
                def bottom_box(box):
                    return [box[0], page.height-box[3], box[2], page.height-box[1]]
                tid = len(tables) + 1
                tables.append({'id': tid, 'page': number, 'bbox': bottom_box(table.bbox)})
                for row_index, row in enumerate(table.rows):
                    for col_index, cell in enumerate(row.cells):
                        if cell is None: continue
                        text = (page.crop(cell).extract_text() or '').strip()
                        hits = [b for b in find_quote(page, text) if inside(b, bottom_box(cell), slack=0.1)] if text else []
                        if len(hits) != 1: continue
                        sources.append({'id': max((r['id'] for r in sources), default=0) + 1,
                            'quote': text, 'page': number, 'bbox': hits[0], 'table_id': tid,
                            'row': row_index, 'column': col_index})
    by_id = {r['id']: r for r in sources}
    terms = []
    slots = ('task', 'benchmark', 'suite', 'embodiment', 'perturbation')
    for iri, fm in planner.terms.items():
        valid = []
        for slot in slots:
            try:
                planner.check_slot(iri, slot)
            except ValueError:
                continue
            valid.append(slot)
        if valid:
            terms.append({'iri': iri, 'labels': [fm.get('pref_label', '')] + fm.get('alt_labels', []),
                          'slots': valid, 'metadata': fm})

    def refs(ids):
        if not ids or any(type(i) is not int or i not in by_id for i in ids):
            raise ValueError('unknown result source ID')
        records = [by_id[i] for i in dict.fromkeys(ids)]
        for record in records:
            if record['page'] not in allowed:
                raise ValueError('result evidence outside supplied pages')
            evidence_refs(paper, Evidence(quote=record['quote'], page=record['page'], bbox=record['bbox']))
        return records

    def literal(label, records):
        if not isinstance(label, str) or not label or label != label.strip():
            raise ValueError('result label must be a literal whole source span')
        pattern = r'(?<![\w-])' + re.escape(label) + r'(?![\w-]|\.\w)'
        if not any(re.search(pattern, r['quote']) for r in records):
            raise ValueError('result label must be a literal whole source span')

    context = {'sources': sources, 'source_pages': pages, 'allowed_pages': allowed,
               'entity_mentions': mentions, 'proposed_facts': [f.model_dump(mode='json') for f in facts],
               'terms': terms, 'detected_tables': tables}
    # No detected ruled table means no valid table ID can be supplied. Narrow
    # the provider-facing schema rather than correcting a guessed table response.
    schema = ResultChoices if tables else ProseResultChoices
    stage_report = {}
    if result_stages:
        from .result_stages import select_results
        selected, stage_report = select_results(context, paper, ask,
            stage_progress if stage_progress is not None else {})
    else:
        selected = ask('result_selection', schema,
            'RESULT_SELECTION: Propose every explicitly printed numerical result using immutable source IDs. '
            'Select the exact canonical proposed model name and literal metric; value keeps the PRINTED scale '
            '(42 percent is 42, never 0.42). No calculations or inferred names/conditions. '
            'Primary source_id must contain the result value, metric and exact model for prose. '
            'For each condition choose an existing ontology IRI from its actual metadata/slot and cite literal labels. '
            'Condition and trial sources must explicitly name this same model; mere cooccurrence is not entailment. '
            'Cross-page evidence is allowed ONLY on the full original allowed_pages supplied below. '
            'Return null for every missing required field/count; unknown trials are deferred, never false or inferred. '
            'Set format=table for table cells, and table={table_id,row_source_id,column_source_id} using '
            'the supplied immutable cell IDs. Row label must exactly name the model and column header the metric. '
            'Only detected ruled tables with exact same-row/same-column anchors are supported. '
            'Never reinterpret a table row as prose. Missing/ambiguous group conditions must defer. '
            'No output grants factual write authority; semantic binding remains pending. Empty items is not absence.\nCONTEXT:\n'
            + json.dumps(context), allowed)
    proposed, deferred = [], []
    # Entity-stage snippets include overlapping 1/2/3-line windows. A wider
    # window must not invent cross-entity condition alternatives merely by
    # concatenating two independently available complete lines. Retain ALL
    # original sources in the prompt/report; use minimal prose spans only for
    # this conservative ambiguity scan, never as a semantic truth classifier.
    prose_sources = [r for r in sources if 'table_id' not in r]
    binding_sources = [r for r in prose_sources if not any(
        other['page'] == r['page'] and other['quote'] != r['quote'] and
        other['quote'] in r['quote'] for other in prose_sources)]
    models = {m['entity'] for m in mentions if m['role'] == 'model'}
    for index, item in enumerate(selected.items):
        primary = refs([item.source_id])[0]
        records = [primary]
        if item.entity not in models:
            raise ValueError('result references an unknown proposed model')
        # Validate all supplied provenance before deciding whether to defer.
        fields, missing = {}, []
        for slot in slots:
            choice = getattr(item, slot)
            if choice is None:
                if slot != 'perturbation': missing.append('missing_' + slot)
                continue
            support = refs(choice.source_ids)
            literal(item.entity, support)
            iri = planner.term(choice.term, 'robotics', support, slot=slot)
            fm = planner.terms[iri]
            labels = [fm.get('pref_label', '')] + fm.get('alt_labels', [])
            if not any(label and re.search(r'(?<![\w-])' + re.escape(label) + r'(?![\w-]|\.\w)',
                                           r['quote'], re.I) and re.search(
                                           r'(?<![\w-])' + re.escape(item.entity) + r'(?![\w-]|\.\w)',r['quote'])
                       for label in labels for r in support):
                raise ValueError('result term and model require literal binding in the same source')
            fields[slot] = iri
            records.extend(support)
        # Literal cooccurrence is not a join key. If the model has several
        # printed alternatives, require the selected condition at the primary
        # source (prose), or a unique same-page condition (ruled tables).
        def has_label(iri, record):
            fm = planner.terms[iri]
            return any(label and re.search(r'(?<![\w-])' + re.escape(label) + r'(?![\w-]|\.\w)',
                       record['quote'], re.I) for label in [fm.get('pref_label','')] + fm.get('alt_labels',[]))
        def has_model(record):
            return re.search(r'(?<![\w-])' + re.escape(item.entity) + r'(?![\w-]|\.\w)',record['quote']) is not None
        for slot in slots:
            if slot not in fields: continue
            # Ontology benchmark terms are legal in both benchmark and suite
            # slots. Do not falsely treat the selected suite as a competing
            # benchmark. Compare the explicit alternatives selected for THIS
            # slot; global unselected semantic alternatives remain unverified.
            selected_labels = {getattr(other, slot).term for other in selected.items
                               if getattr(other, slot) is not None}
            eligible_terms = [t['iri'] for t in terms if slot in t['slots'] and
                              selected_labels.intersection([t['iri']] + t['labels'])]
            alternatives = {iri for iri in eligible_terms for r in binding_sources if has_model(r) and has_label(iri,r)}
            # Even one selection must not override a different explicit primary
            # condition by citing the same model under another benchmark/page.
            primary_other = {t['iri'] for t in terms if slot in t['slots'] and
                             t['iri'] not in fields.values() and has_label(t['iri'],primary)}
            if primary_other:
                missing.append('ambiguous_' + slot + '_binding')
            if len(alternatives) > 1:
                if item.format == 'prose':
                    bound = has_label(fields[slot],primary) and not any(
                        has_label(iri,primary) for iri in alternatives - {fields[slot]})
                else:
                    local = {iri for iri in eligible_terms for r in binding_sources
                             if r['page'] == primary['page'] and has_model(r) and has_label(iri,r)}
                    bound = local == {fields[slot]}
                if not bound: missing.append('ambiguous_' + slot + '_binding')
            if item.trials is not None:
                trial_records = refs(item.trials.source_ids)
                if any(has_label(iri,r) for iri in alternatives - {fields[slot]} for r in trial_records):
                    missing.append('ambiguous_trials_binding')
        if item.value is None: missing.append('missing_value')
        else:
            # Bounded legacy-float policy: the exact source decimal must equal
            # the selected finite float's shortest decimal spelling. Never round
            # the source into agreement; unsupported printed precision hard-fails.
            numbers = [Decimal(v.replace(',', '')) for v in _numeric_tokens(primary['quote'])]
            if Decimal(str(item.value)) not in numbers:
                raise ValueError('result value is not explicitly printed at its original scale')
            if len(numbers) != 1:
                # Whole-cell geometry locates text, not a unique numeric entry.
                # Neither prose nor table anchors authorize component selection.
                missing.append('ambiguous_numeric_binding')
        if item.metric is None: missing.append('missing_metric')
        if item.trials is None: missing.append('missing_trials_without_absence_audit')
        else:
            support = refs(item.trials.source_ids)
            literal(item.entity, support)
            counts_by_source = [[int(v.replace(',', '')) for v in
                                 _numeric_tokens(r['quote'], trials=True)] for r in support]
            counts = [count for group in counts_by_source for count in group]
            if item.trials.count not in counts:
                raise ValueError('result trials lack explicit trial-count evidence')
            if not any(has_model(r) and item.trials.count in group
                       for r, group in zip(support, counts_by_source)):
                raise ValueError('result trial count and model require literal binding in the same source')
            if len(set(counts)) != 1:
                missing.append('ambiguous_trials_binding')
            records.extend(support)
            fields.update(trials=item.trials.count, trials_reported=True)
        # Any overlap with a real detected table defers even a claimed prose row.
        box = primary['bbox']
        overlaps = any(t['page'] == primary['page'] and box[0] < t['bbox'][2] and
                       box[2] > t['bbox'][0] and box[1] < t['bbox'][3] and
                       box[3] > t['bbox'][1] for t in tables)
        table_cell = None
        if item.format == 'table':
            if item.table is None:
                missing.append('missing_table_anchors')
            else:
                anchors = refs([item.table.row_source_id, item.table.column_source_id])
                if len(anchors) != 2:
                    raise ValueError('table row and column require distinct anchors')
                selected_table = next((t for t in tables if t['id'] == item.table.table_id), None)
                if selected_table is None:
                    raise ValueError('unknown table ID')
                table_cell = TableCellEvidence(
                    row_label=Evidence(quote=anchors[0]['quote'],page=anchors[0]['page'],bbox=anchors[0]['bbox']).model_dump(),
                    column_header=Evidence(quote=anchors[1]['quote'],page=anchors[1]['page'],bbox=anchors[1]['bbox']).model_dump(),
                    table_bbox=selected_table['bbox'])
                # Run original geometry validator even when another field is missing.
                # A null metric stays in `missing`: header text is used ONLY to
                # check the supplied geometry, never to fill a writable proposal.
                probe = Fact(kind='result',entity=item.entity,sentence=primary['quote'],
                    quote=primary['quote'],page=primary['page'],bbox=primary['bbox'],
                    metric=item.metric if item.metric is not None else anchors[1]['quote'],
                    value=item.value,table_cell=table_cell)
                evidence_refs(paper, probe)
        elif overlaps or item.table is not None:
            raise ValueError('table content requires explicit table cell anchors')
        else:
            literal(item.entity, [primary])
            validate_entity_name(item.entity, primary['quote'])
            if item.metric is not None: literal(item.metric, [primary])
        if missing:
            deferred.append({'selection_index': index, 'entity': item.entity,
                             'source_id': item.source_id, 'reasons': missing})
            continue
        support = list({r['id']: r for r in records if r['id'] != primary['id']}.values())
        fact = Fact(kind='result', entity=item.entity, sentence=primary['quote'],
                    quote=primary['quote'], page=primary['page'], bbox=primary['bbox'],
                    metric=item.metric, value=item.value, table_cell=table_cell,
                    support=[Evidence(quote=r['quote'], page=r['page'], bbox=r['bbox']) for r in support], **fields)
        check_fact_contract(fact)
        planner.fact(fact, evidence_refs(paper, fact))
        proposed.append(fact)
    return proposed, {**stage_report, 'results': True, 'result_semantics_verified': False,
        'result_coverage_complete': False, 'result_table_mapping_complete': False,
        'result_raw_count': len(selected.items), 'result_proposed_count': len(proposed),
        'result_deferred_count': len(deferred), 'result_deferred': deferred,
        'result_processed_pages': allowed, 'result_processed_page_count': len(allowed),
        'result_detected_table_count': len(tables), 'result_selections': selected.model_dump()['items'],
        'result_scope': ('literal numerical proposals; all supplied sources retained; prose-only staged selection, semantic binding pending'
                         if result_stages else 'literal numerical proposals; filtered sources, semantic binding pending; ruled tables only'),
        'result_unaddressed_source_ids': sorted(set(by_id) - {i.source_id for i in selected.items})}
