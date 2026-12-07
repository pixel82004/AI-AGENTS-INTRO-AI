"""Opt-in M3 source-ID proposals, never a factual write authorization.

Every output reuses immutable literal sources and the existing writer contract.
Ontology vocabulary is discovered from the loaded bundle, not a label allowlist.
Entity roles, relationship entailment and aliases still require semantic review.
"""
import json
from typing import Literal

import pdfplumber
from pydantic import BaseModel, ConfigDict, Field

from .ingest import Evidence, Fact
from .ingest_evidence import evidence_refs
from .ingest_preflight import check_fact_contract
from .ingest_rows import Planner


class Selection(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class TermChoice(Selection):
    term: str
    source_ids: list[int] = Field(min_length=1)


class DatasetChoice(Selection):
    entity: str
    source_ids: list[int] = Field(min_length=1)
    collection: list[TermChoice]
    embodiments: list[TermChoice]
    tasks: list[TermChoice]
    modalities: list[TermChoice]


class DatasetChoices(Selection):
    items: list[DatasetChoice]


class TrainingChoice(Selection):
    entity: str
    dataset: str
    source_ids: list[int] = Field(min_length=1)
    association: Literal['training', 'evaluation_only', 'deferred'] | None
    role: TermChoice | None


class TrainingChoices(Selection):
    items: list[TrainingChoice]


def extract_training(ctx, paper, sources, mentions, ask):
    """Two bounded whole-source phases using the caller's SAME run budget.

    Full original allowed-page text accompanies source IDs and carried facts.
    Oversized requests fail the existing full-request guard; no clipping/retry
    fallback, budget reset, invented ontology addition or silent page expansion.
    """
    from .ingest_candidates import validate_entity_name
    planner = Planner(ctx, paper)
    by_id = {r['id']: r for r in sources}
    allowed = sorted({r['page'] for r in sources})
    with pdfplumber.open(paper.pdf) as doc:
        pages = [{'page': p, 'text': doc.pages[p - 1].extract_text() or ''} for p in allowed]
    terms = []
    for iri, fm in planner.terms.items():
        slots = []
        for slot in ('collection', 'role', 'embodiments', 'tasks', 'modalities'):
            try:
                planner.check_slot(iri, slot)
            except ValueError:
                continue
            slots.append(slot)
        if slots:
            terms.append({'iri': iri, 'labels': [fm.get('pref_label', '')] + fm.get('alt_labels', []),
                          'slots': slots, 'metadata': fm})
    context = {'sources': sources, 'source_pages': pages, 'allowed_pages': allowed,
               'entity_mentions': mentions, 'terms': terms}
    models = {i['entity'] for i in mentions if i['role'] == 'model'}
    datasets = {i['entity'] for i in mentions if i['role'] == 'dataset'}
    context['allowed_dataset_entities'] = sorted(datasets)
    context['allowed_model_entities'] = sorted(models)

    def refs(ids):
        if not ids or any(type(i) is not int or i not in by_id for i in ids):
            raise ValueError('unknown training source ID')
        result = [by_id[i] for i in dict.fromkeys(ids)]
        for r in result:
            if r['page'] not in allowed:
                raise ValueError('training evidence outside supplied pages')
            evidence_refs(paper, Evidence(quote=r['quote'], page=r['page'], bbox=r['bbox']))
        return result

    def named(name, records):
        # A name must be an exact whole literal span on a supplied source, never
        # a concatenation across quotes, normalized partial or inferred alias.
        import re
        if not isinstance(name, str):
            raise ValueError('training name is not a literal whole source name')
        pattern = re.compile(r'(?<![\w-])' + re.escape(name) + r'(?![\w-]|\.\w)')
        matched = next((r for r in records if pattern.search(r['quote'])), None)
        if matched is None:
            raise ValueError('training name is not a literal whole source name')
        validate_entity_name(name, matched['quote'])

    def mapped(choice, slot):
        records = refs(choice.source_ids)
        family = 'datasets' if slot in ('collection', 'role') else 'robotics' if slot in ('embodiments', 'tasks') else None
        iri = planner.term(choice.term, family, records, slot=slot)
        # The legacy planner's normalized substring check is not enough for a
        # source-ID adapter: a term label cannot bind only part of a word.
        import re
        fm = planner.terms[iri]
        labels = [fm.get('pref_label', '')] + fm.get('alt_labels', [])
        if not any(label and re.search(r'(?<![\w-])' + re.escape(label) + r'(?![\w-]|\.\w)',
                                      r['quote'], re.I) for label in labels for r in records):
            raise ValueError('ontology term lacks a literal whole source label')
        return iri, records

    def fact(kind, entity, records, **fields):
        first, *rest = list({r['id']: r for r in records}.values())
        result = Fact(kind=kind, entity=entity, sentence=first['quote'],
                      quote=first['quote'], page=first['page'], bbox=first['bbox'],
                      support=[Evidence(quote=r['quote'], page=r['page'], bbox=r['bbox']) for r in rest], **fields)
        check_fact_contract(result)
        evidence_refs(paper, result)
        return result

    instructions = ('Use only immutable sources on allowed_pages. Names must be exact whole literal names. '
        'Select existing ontology IRIs using actual metadata/labels AND literal source evidence; never invent a term. '
        'Use only the indicated slot types. Return every supported candidate and missing required field explicitly. '
        'Never infer training from evaluation, citation, co-occurrence or world knowledge. '
        'Role/alias/association meaning is semantically pending. No results phase.\nCONTEXT:\n')
    selected = ask('dataset_metadata', DatasetChoices, 'DATASET_METADATA: For every proposed dataset select '
        'description source IDs, collection methods, and supported embodiments/tasks/modalities. '
        'Only emit entities in allowed_dataset_entities; these are the exact previously proposed dataset names. '
        'Never emit model, task, benchmark, suite or embodiment names as dataset items. '
        'Missing collection is []; never invent it.\n' + instructions + json.dumps(context), allowed)
    facts, deferred = [], []
    for item in selected.items:
        records = refs(item.source_ids)
        named(item.entity, records)
        if item.entity not in datasets:
            raise ValueError('dataset metadata must reference a proposed dataset entity')
        fields = {}
        for slot in ('collection', 'embodiments', 'tasks', 'modalities'):
            fields[slot] = []
            for choice in getattr(item, slot):
                iri, support = mapped(choice, slot)
                fields[slot].append(iri)
                records.extend(support)
        if not fields['collection']:
            deferred.append({'kind': 'dataset', 'entity': item.entity,
                             'source_ids': item.source_ids, 'reason': 'missing_collection'})
            continue
        facts.append(fact('dataset', item.entity, records, **fields))
    for name in sorted(datasets - {i.entity for i in selected.items}):
        deferred.append({'kind': 'dataset', 'entity': name, 'reason': 'dataset_not_selected',
                         'source_ids': sorted({i['source_id'] for i in mentions if i['entity'] == name})})
    valid_datasets = {f.entity for f in facts}
    context['dataset_deferred'] = deferred
    context['dataset_facts'] = [f.model_dump(mode='json') for f in facts]
    selected_links = ask('training_link_selection', TrainingChoices, 'TRAINING_LINK_SELECTION: Inspect all supported '
        'named model->dataset associations. entity is an exact model name from allowed_model_entities; '
        'dataset is an exact dataset name from allowed_dataset_entities, never an ontology IRI. '
        'Collection-method IRIs describe dataset metadata, never model/dataset names. '
        'source_ids must cite the association sentence naming both exact entities, '
        'not just separate entity definitions; role.source_ids cite the printed role evidence. '
        'Mark evaluation-only separately. For evaluation_only, set role to null unless an actual supplied role term is explicitly supported. '
        'Never invent an evaluation role label. Missing role/association is null; '
        'do not fill required fields by guessing. Cite association sources and role-term sources.\n'
        + instructions + json.dumps(context), allowed)
    evaluation = []
    for item in selected_links.items:
        records = refs(item.source_ids)
        named(item.entity, records)
        named(item.dataset, records)
        if item.entity not in models or item.dataset not in datasets:
            raise ValueError('training link references an unknown proposed model/dataset')
        mapped_role = mapped(item.role, 'role') if item.role is not None else None
        if item.association == 'evaluation_only':
            evaluation.append(item.model_dump())
            continue
        reasons = []
        if item.association in (None, 'deferred'): reasons.append('missing_association')
        if item.role is None: reasons.append('missing_role')
        if item.dataset not in valid_datasets: reasons.append('dataset_metadata_deferred')
        if reasons:
            deferred.extend({'kind': 'trained_on', 'entity': item.entity, 'dataset': item.dataset,
                             'source_ids': item.source_ids, 'reason': reason} for reason in reasons)
            continue
        iri, support = mapped_role
        facts.append(fact('trained_on', item.entity, records + support, dataset=item.dataset, role=iri))
    for name in sorted(models - {i.entity for i in selected_links.items}):
        deferred.append({'kind': 'trained_on', 'entity': name, 'reason': 'association_not_selected',
                         'source_ids': sorted({i['source_id'] for i in mentions if i['entity'] == name})})
    responded = {i for item in selected_links.items for i in item.source_ids}
    return facts, {'training_links': True, 'training_coverage_complete': False,
                   'scope': 'length/location-filtered dataset/training proposals; not whole-paper semantic coverage',
                   'selection_policy': 'training_literal_sources_v1',
                   'training_response_source_ids': sorted(responded),
                   'training_unaddressed_source_ids': sorted(set(by_id) - responded),
                   'training_semantics_verified': False, 'training_deferred': deferred,
                   'training_evaluation_only': evaluation,
                   'training_source_pages': allowed,
                   'training_dataset_selections': selected.model_dump()['items'],
                   'training_link_selections': selected_links.model_dump()['items']}
