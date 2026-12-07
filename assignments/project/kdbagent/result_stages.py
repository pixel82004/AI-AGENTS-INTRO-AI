"""Opt-in per-item result selection, using the caller's shared guarded ask."""
import json
import re
from decimal import Decimal
from typing import Any, Literal

from pydantic import FiniteFloat, create_model, field_validator

from .training_selection import Selection, TermChoice
from .result_selection import TrialChoice, ResultChoices, _numeric_tokens
from .ingest import Evidence
from .ingest_evidence import evidence_refs
from .ingest_candidates import validate_entity_name
from .ingest_budget import RequestBudget


class ResultRequestBudget(RequestBudget):
    """Count guarded result dispatches, including failed/cancelled requests.

    SDK RunUsage counts committed responses, not every attempted dispatch. Keep
    this application-owned integer separate and run the original guard first.
    """
    def __init__(self, progress):
        self.progress = progress

    async def before_model_request(self, ctx, request_context):
        checked = await super().before_model_request(ctx, request_context)
        self.progress['result_model_request_count'] += 1
        return checked


class Primary(Selection):
    entity: str
    source_id: int
    format: Literal['prose']
    value: FiniteFloat | None
    metric: str | None
    table: None

    @field_validator('source_id', mode='before')
    @classmethod
    def strict_source_id(cls, value):
        # Literal's equality matching otherwise converts True/1.0 to integer 1.
        if type(value) is not int:
            raise ValueError('result source ID must be an unchanged integer')
        return value


class Conditions(Selection):
    task: TermChoice | None
    benchmark: TermChoice | None
    suite: TermChoice | None
    embodiment: TermChoice | None
    perturbation: TermChoice | None
    trials: TrialChoice | None


def primary_eligibility(context, paper):
    """Mechanical admissibility only; retain every source and its rejection reasons."""
    models = sorted({m['entity'] for m in context['entity_mentions'] if m['role'] == 'model'})
    annotations, ids = [], []
    seen = set()
    for source in context['sources']:
        sid = source.get('id')
        if type(sid) is not int or sid in seen:
            raise ValueError('invalid or duplicate primary source ID')
        seen.add(sid)
        reasons, bound = [], []
        if 'table_id' in source:
            reasons.append('table_source')
        if type(source.get('page')) is not int or source['page'] not in context['allowed_pages']:
            reasons.append('outside_supplied_pages')
        else:
            try:
                evidence_refs(paper, Evidence(quote=source['quote'], page=source['page'], bbox=source['bbox']))
            except (ValueError, KeyError, IndexError, TypeError):
                reasons.append('invalid_literal_geometry')
        box = source.get('bbox')
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(v) in (int, float) for v in box):
            if any(t['page'] == source.get('page') and box[0] < t['bbox'][2] and
                   box[2] > t['bbox'][0] and box[1] < t['bbox'][3] and box[3] > t['bbox'][1]
                   for t in context['detected_tables']):
                reasons.append('overlaps_detected_table')
        else:
            reasons.append('invalid_source_geometry_shape')
        try:
            if len(_numeric_tokens(source.get('quote', ''))) != 1:
                reasons.append('numeric_entry_count_not_one')
        except ValueError:
            reasons.append('unsupported_printed_numeric_grammar')
        for entity in models:
            try:
                validate_entity_name(entity, source.get('quote', ''))
            except ValueError:
                continue
            bound.append(entity)
        if not bound:
            reasons.append('no_exact_proposed_model_bound')
        if not reasons:
            ids.append(sid)
        annotations.append({'source_id': sid, 'primary_eligible': not reasons,
                            'bound_proposed_models': bound, 'reasons': reasons})
    return annotations, ids


def primary_schema(ids):
    """No placeholder enum or request when no actual source is admissible."""
    if not ids:
        return None
    # Runtime-generated types, not static annotations: actual admissible IDs only.
    source_type: Any = Literal[tuple(ids)]
    item_schema = create_model('EligibleResultPrimary', __base__=Primary,
                               source_id=(source_type, ...))
    item_list: Any = list.__class_getitem__(item_schema)
    return create_model('ResultPrimaries', __base__=Selection,
                        items=(item_list, ...))


def validate_primary(item, context, paper):
    """Check every supplied primary field before any condition inference.

    This is a pre-request gate, not a substitute for the unchanged full result
    validation loop. Incomplete proposals still undergo every applicable guard.
    """
    if type(item.source_id) is not int or item.source_id not in context['eligible_primary_source_ids']:
        raise ValueError('unknown or ineligible result primary source ID')
    primary = next(r for r in context['sources'] if r['id'] == item.source_id)
    models = {m['entity'] for m in context['entity_mentions'] if m['role'] == 'model'}
    if item.entity not in models:
        raise ValueError('result references an unknown proposed model')
    if primary['page'] not in context['allowed_pages']:
        raise ValueError('result evidence outside supplied pages')
    evidence_refs(paper, Evidence(quote=primary['quote'], page=primary['page'], bbox=primary['bbox']))
    if item.format != 'prose' or item.table is not None or 'table_id' in primary:
        raise ValueError('staged results support prose only')
    box = primary['bbox']
    if any(t['page'] == primary['page'] and box[0] < t['bbox'][2] and box[2] > t['bbox'][0]
           and box[1] < t['bbox'][3] and box[3] > t['bbox'][1] for t in context['detected_tables']):
        raise ValueError('table content requires explicit table cell anchors')
    validate_entity_name(item.entity, primary['quote'])
    numbers = [Decimal(t.replace(',', '')) for t in _numeric_tokens(primary['quote'])]
    if len(numbers) != 1:
        raise ValueError('staged result primary requires one numeric entry')
    if item.value is not None and Decimal(str(item.value)) not in numbers:
        raise ValueError('result value is not explicitly printed at its original scale')
    if item.metric is not None:
        label = item.metric
        if not label or label != label.strip() or not re.search(
                r'(?<![\w-])' + re.escape(label) + r'(?![\w-]|\.\w)', primary['quote']):
            raise ValueError('result label must be a literal whole source span')


def select_results(context, paper, ask, progress):
    """Assemble actual same-item outputs; original result validation follows."""
    progress.update(result_requested_stage_count=0, result_processed_stage_count=0)
    if context['detected_tables']:
        raise ValueError('staged results are prose-only; detected ruled tables are unsupported')
    annotations, ids = primary_eligibility(context, paper)
    schema = primary_schema(ids)
    context = {**context, 'primary_source_eligibility': annotations,
               'eligible_primary_source_ids': ids}
    report = {'result_stages': True, 'result_primary_eligibility': annotations,
              'result_condition_decisions': [], 'result_whole_paper_absence_claimed': False,
              'result_eligible_primary_source_ids': ids,
              'result_stage_outcome': 'no_eligible_primary_sources' if not ids else 'primary_selection_requested'}
    if schema is None:
        return ResultChoices(items=[]), {**report, 'result_requested_stage_count': 0,
                                        'result_processed_stage_count': 0}
    progress['result_requested_stage_count'] += 1
    primary = ask('result_primary_selection', schema,
        'RESULT_PRIMARY_SELECTION: Select explicitly printed numerical performance results. '
        'Use the exact proposed model, immutable source ID, literal metric and PRINTED scale value. '
        'Do not select trial counts or identifiers as performance results. Eligibility is mechanical, '
        'not performance classification: it is not an answer. All raw sources remain available for '
        'condition/trial support. Missing fields stay null. '
        'No inference or repair. Empty items is not absence.\nCONTEXT:\n' + json.dumps(context),
        context['allowed_pages'])
    progress['result_processed_stage_count'] += 1
    assembled = []
    for index, item in enumerate(primary.items):
        validate_primary(item, context, paper)
        missing = ['missing_' + k for k in ('value', 'metric') if getattr(item, k) is None]
        report['result_condition_decisions'].append({'selection_index': index,
            'primary': item.model_dump(mode='json'), 'condition_stage_requested': not missing,
            'reasons': missing})
        conditions = {k: None for k in Conditions.model_fields}
        if item.value is not None and item.metric is not None:
            progress['result_requested_stage_count'] += 1
            response = ask(f'result_item_conditions_{index}', Conditions,
                'RESULT_ITEM_CONDITIONS: For THIS single untrusted primary proposal only, select '
                'independently evidenced conditions and trials. The proposal is not evidence. '
                'Use loaded ontology terms legal in each slot and literal supporting sources naming '
                'the same model. Cross-source support on supplied full original pages is permitted; '
                'do not guess associations. Trials require a printed positive integer count and '
                'supporting source IDs; never calculate or infer counts. '
                'Unsupported fields stay null, never an absence claim. '
                'Do not alter or output primary fields. Return one conditions object, not a list. '
                'No output grants semantic or ingestion authority.\nCONTEXT:\n' + json.dumps({
                    **context, 'untrusted_primary_proposal': item.model_dump(mode='json')}),
                context['allowed_pages'])
            progress['result_processed_stage_count'] += 1
            conditions = response.model_dump(mode='json')
        assembled.append({**item.model_dump(mode='json'), **conditions})
    report.update(result_stage_outcome='primary_items_selected' if assembled else 'no_primary_items_selected',
                  result_requested_stage_count=progress['result_requested_stage_count'],
                  result_processed_stage_count=progress['result_processed_stage_count'])
    return ResultChoices.model_validate({'items': assembled}), report
