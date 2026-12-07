"""Read-only, source-ID candidate diagnostics; never a completed paper ingestion.

The caller constructs the model/settings from configuration. This module neither
loads credentials nor imports experimental setup scripts, registers media, writes
rows, annotates PDFs, persists manifests, nor reads a reusable extraction cache.

Publication contract: the CLI must invalidate latest eligibility BEFORE invoking
this function (including before PDF/model setup); record failed attempts on any
exception. Persist only a returned artifact, atomically linked to its summary by
run_id, resolved pdf_path, pdf_sha256 and artifact/manifest digests. A successful
candidate attempt is NOT eligible to skip a completed-paper ingest. Never fall
back to an older artifact after failure. No artifact here authorizes persistence.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import pdfplumber
from pypdf import PdfReader
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.usage import RunUsage, UsageLimits
from kdb_tools.agent import Chunk
from kdb_tools.locate import find_quote
from kdb_tools.validate import normalize_name

from .ingest import Evidence, Fact, Paper, PaperIdentity, _validate_options
from .ingest_budget import IngestBudgetError, RequestBudget
from .ingest_evidence import evidence_refs
from .ingest_preflight import preflight_rows


class GenericEntityNameError(ValueError):
    """Only explicit generic type words may be filtered, with an audit."""


def validate_entity_name(entity, quote):
    """Exact complete source token/span; not a semantic type assertion."""
    if isinstance(entity, str) and entity.casefold() in {'robot', 'policy', 'model', 'robot policy'}:
        raise GenericEntityNameError('Generic type words are not named entities')
    if not isinstance(entity, str) or not entity or entity != entity.strip() or not re.search(
            r'(?<![\w-])' + re.escape(entity) + r'(?![\w-]|\.\w)', quote):
        raise ValueError('Entity must be an exact complete source token or span')


def model_facts(records, selections):
    """Strict entrypoint: no filtering or repair of bad names/source IDs."""
    by_id = {r['id']: r for r in records}
    facts = []
    for item in selections:
        if type(item['source_id']) is not int or item['source_id'] not in by_id:
            raise ValueError('Unknown source ID')
        ref = by_id[item['source_id']]
        validate_entity_name(item['entity'], ref['quote'])
        facts.append(Fact(entity=item['entity'], kind='model', sentence=ref['quote'],
                          quote=ref['quote'], page=ref['page'], bbox=ref['bbox']))
    return facts


def filter_model_facts(records, selections):
    """Filter GenericEntityNameError ONLY. Everything else fails the run."""
    facts, rejected = [], []
    by_id = {r['id']: r for r in records}
    for index, item in enumerate(selections):
        try:
            facts.extend(model_facts(records, [item]))
        except GenericEntityNameError:
            rejected.append({'selection_index': index, 'entity': item['entity'],
                             'source_id': item['source_id'], 'page': by_id[item['source_id']]['page'],
                             'reason': 'generic_type_word'})
    return facts, rejected


class TitleChoice(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    selected_id: int = Field(ge=0)


class Choice(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    entity: str
    source_id: int = Field(ge=1)


class Choices(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    items: list[Choice]


@dataclass
class CandidateExtraction:
    paper: Paper
    facts: list[Fact]
    artifact: dict
    summary: dict
    usage: RunUsage

    @property
    def complete(self):
        return False

    @property
    def candidate_only(self):
        return True

    @property
    def semantic_review_pending(self):
        return True


def _sha256(pdf):
    return hashlib.sha256(Path(pdf).read_bytes()).hexdigest()


def header_identity(pdf):
    """Every metadata/header token must be valid, not just a matching prefix."""
    reader = PdfReader(pdf)
    text = '\n'.join(str(v) for v in (reader.metadata or {}).values())
    if reader.pages:
        text += '\n' + (reader.pages[0].extract_text() or '')
    with pdfplumber.open(pdf) as doc:
        if doc.pages:
            text += '\n' + (doc.pages[0].extract_text() or '')
    matches = []
    # Branding ("arXiv Production") and arxiv.org URLs are not identifier
    # headers. A colon, or whitespace followed by a digit, starts a header;
    # validate its ENTIRE unchanged token below, including malformed suffixes.
    for match in re.finditer(r'(?<!\w)arXiv(?:\s*:\s*|\s+(?=[0-9]))([^\s\[\](){},;]+)', text, re.I):
        token = re.fullmatch(r'([0-9]{4}\.[0-9]{4,5})(v[0-9]+)?', match.group(1))
        if token is None:
            raise ValueError('malformed arXiv header token')
        matches.append((token.group(1), token.group(2), match.group(0)))
    if not matches:
        raise ValueError('No literal PDF header identity')
    if len({m[0] for m in matches}) != 1:
        raise ValueError('ambiguous paper identity in PDF metadata/header')
    versions = {m[1] for m in matches if m[1]}
    if len(versions) > 1:
        raise ValueError('ambiguous paper version in PDF metadata/header')
    version = next(iter(versions), None)
    return next(m for m in matches if m[1] == version)


def candidates(pdf, page_number=1, *, entity_roles=False, training_links=False):
    """Literal unique sources, with original page geometry and explicit clipping.

    IDs are page-local; consumers must retain their associated original page.
    Eligibility is keyword-filtered, not a whole-page semantic absence audit.
    """
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[page_number - 1]
        chars = [c for c in page.chars if c.get('upright', True) and c['top'] < page.height * 0.4]
        words = pdfplumber.utils.extract_words(chars, extra_attrs=['size'])
        maxsize = max((w['size'] for w in words), default=0)
        selected = sorted([w for w in words if w['size'] >= maxsize - 0.6],
                          key=lambda w: (round(w['top'] / 3), w['x0']))
        title = ' '.join(w['text'] for w in selected)
        headings = []
        hits = find_quote(page, title) if title else []
        if len(hits) == 1:
            headings.append({'id': 1, 'quote': title, 'page': page_number, 'bbox': hits[0]})
        lines = [s.strip() for s in (PdfReader(pdf).pages[page_number - 1].extract_text() or '').splitlines() if s.strip()]
        snippets, seen = [], set()
        for n in range(len(lines)):
            for width in (1, 2, 3):
                text = ' '.join(lines[n:n + width])
                if text in seen or not 20 <= len(text) <= 650:
                    continue
                seen.add(text)
                keywords = r'model|policy|policies|method|framework|architecture|introduce|propose'
                if entity_roles:
                    keywords += r'|models|dataset|datasets|benchmark|benchmarks|robot|robots|suite|suites|ours'
                if not training_links and not re.search(r'\b(' + keywords + r')\b', text, re.I):
                    continue
                found = find_quote(page, text)
                if len(found) == 1:
                    snippets.append({'id': len(snippets) + 1, 'quote': text,
                                     'page': page_number, 'bbox': found[0]})
        return headings, snippets if entity_roles else snippets[:40], len(snippets)


def validate_candidates(pdf, identity, facts):
    """Original explicit identity/title, header conflict and geometry checks."""
    identifier, version, _ = header_identity(pdf)
    paper = Paper(Path(pdf), _sha256(pdf), title=identity.title,
                  identity=identity.arxiv_id, version=identity.version)
    refs = evidence_refs(paper, identity)
    text = ' '.join(r['quote'] for r in refs)
    if normalize_name(identity.title) not in normalize_name(text):
        raise ValueError('paper title is not explicit in identity evidence')
    if identity.arxiv_id not in text or (identity.version and identity.arxiv_id + identity.version not in text):
        raise ValueError('paper identifier/version is not explicit in identity evidence')
    if identifier != identity.arxiv_id:
        raise ValueError('extracted paper identity conflicts with PDF metadata/header')
    if version and version != identity.version:
        raise ValueError('extracted paper version conflicts with PDF metadata/header')
    metadata_title = str((PdfReader(pdf).metadata or {}).get('/Title') or '').strip()
    if metadata_title and normalize_name(metadata_title) != normalize_name(identity.title):
        raise ValueError('extracted title conflicts with PDF metadata; resolve explicitly')
    for fact in facts:
        if fact.kind != 'model':
            raise ValueError('candidate diagnostic permits model mentions only')
        validate_entity_name(fact.entity, fact.quote)
        evidence_refs(paper, fact)
    return paper


def extract_candidates(ctx, pdf, model, context=32768, settings=None, *,
                       start_page=1, end_page=None, request_output_tokens=1024,
                       timeout_seconds=180, request_limit=12, retries=0,
                       cumulative_output_tokens=8192, run_id=None, expected_pdf_sha256=None,
                       entity_roles=False, training_links=False, results=False, result_stages=False):
    """Return CandidateExtraction(artifact, summary, paper, facts, usage), or raise.

    Page bounds are inclusive ORIGINAL PDF pages (end=None means original end).
    Identity evidence always comes from page 1, even for a later requested range.
    All stages/retries share request/output/deadline limits; settings are copied,
    with max_tokens/timeout constrained by these explicit operational limits.
    ctx is the existing application Context, used solely for read-only preflight.
    Never catches schema/name/identity/geometry failures as an empty selection.
    A publisher may pass its already-created attempt's run_id and initial PDF
    digest. Omitted run_id generates a fresh UUID; no prior result is reusable.
    """
    if type(result_stages) is not bool or (result_stages and not results):
        raise ValueError('result_stages requires boolean opt-in and results=True')
    if type(results) is not bool or (results and not (training_links and entity_roles)):
        raise ValueError('results requires boolean opt-in, training_links=True and entity_roles=True')
    if type(training_links) is not bool or (training_links and not entity_roles):
        raise ValueError('training_links requires boolean opt-in and entity_roles=True')
    if type(entity_roles) is not bool:
        raise ValueError('entity_roles must be boolean')
    if run_id is not None and (not isinstance(run_id, str) or not re.fullmatch('[a-f0-9]{32}', run_id)):
        raise ValueError('invalid run ID')
    if expected_pdf_sha256 is not None and (not isinstance(expected_pdf_sha256, str)
            or not re.fullmatch('[a-f0-9]{64}', expected_pdf_sha256)):
        raise ValueError('invalid expected PDF digest')
    for name, value in [('request_output_tokens', request_output_tokens),
                        ('cumulative_output_tokens', cumulative_output_tokens),
                        ('timeout_seconds', timeout_seconds)]:
        if type(value) is not int:
            raise IngestBudgetError(f'{name} requires an explicit bounded integer')
    _validate_options(context, request_output_tokens=request_output_tokens,
                      cumulative_output_tokens=cumulative_output_tokens, timeout_seconds=timeout_seconds)
    for name, value, low, high in [('request_limit', request_limit, 1, 12), ('retries', retries, 0, 2)]:
        if type(value) is not int or not low <= value <= high:
            raise IngestBudgetError(f'{name} must be an integer in {low}..{high}')
    if ctx is None:
        raise ValueError('candidate extraction requires read-only preflight context')
    started = monotonic()
    pdf = Path(pdf).resolve()
    digest = _sha256(pdf)
    if expected_pdf_sha256 is not None and expected_pdf_sha256 != digest:
        raise ValueError('PDF digest differs from caller attempt')
    run_id = uuid.uuid4().hex if run_id is None else run_id
    total = len(PdfReader(pdf).pages)
    end_page = total if end_page is None else end_page
    if type(start_page) is not int or type(end_page) is not int or not 1 <= start_page <= end_page <= total:
        raise ValueError('page bounds must be integers within the original PDF')
    identifier, version, header = header_identity(pdf)
    headings, _, _ = candidates(pdf, 1)
    if not headings:
        raise ValueError('No uniquely located title candidate')
    usage, stages = RunUsage(), []
    limits = UsageLimits(request_limit=request_limit, tool_calls_limit=0,
                         output_tokens_limit=cumulative_output_tokens)
    effective_settings = {**(settings or {}), 'max_tokens': request_output_tokens, 'timeout': timeout_seconds}

    def unchanged():
        if _sha256(pdf) != digest:
            raise ValueError('PDF changed during candidate extraction')

    def ask(label, schema, prompt, pages):
        unchanged()
        remaining = timeout_seconds - (monotonic() - started)
        if remaining <= 0 or usage.requests >= request_limit:
            raise IngestBudgetError('whole-run request/time budget exhausted')
        deps = Chunk(pdf, pages)
        deps.ingest_context = context
        agent = Agent(model, output_type=NativeOutput(schema), deps_type=Chunk,
                      retries=retries, model_settings={**effective_settings, 'timeout': remaining})
        stage_start = monotonic()
        try:
            capability = RequestBudget()
            if result_stages and label.startswith('result_'):
                from .result_stages import ResultRequestBudget
                capability = ResultRequestBudget(progress)
            response = agent.run_sync(prompt, deps=deps, usage=usage, usage_limits=limits,
                                      capabilities=[capability], timeout=remaining)
        except (UsageLimitExceeded, TimeoutError) as exc:
            raise IngestBudgetError(f'Candidate budget/timeout exceeded: {type(exc).__name__}') from exc
        unchanged()
        if monotonic() - started > timeout_seconds:
            raise IngestBudgetError('whole-run time budget exhausted')
        stages.append({'stage': label, 'pages': pages, 'seconds': monotonic() - stage_start,
                       'requests_so_far': usage.requests, 'output_tokens_so_far': usage.output_tokens})
        return response.output

    title = ask('title_selection', TitleChoice,
                'TITLE_SELECTION: Select the complete printed article title; 0 rejects all.\nSOURCES:\n' + json.dumps(headings), [1])
    if title.selected_id not in {h['id'] for h in headings}:
        raise ValueError('Model did not select an available title')
    heading = next(h for h in headings if h['id'] == title.selected_id)
    with pdfplumber.open(pdf) as doc:
        boxes = find_quote(doc.pages[0], header)
    if len(boxes) != 1:
        raise ValueError('Ambiguous header evidence')
    identity = PaperIdentity(title=heading['quote'], arxiv_id=identifier, version=version,
                             quote=heading['quote'], page=1, bbox=heading['bbox'],
                             support=[Evidence(quote=header, page=1, bbox=boxes[0])])
    identity_paper = validate_candidates(pdf, identity, [])
    facts, filtered, coverage, selected_ids, raw_ids, sources = [], [], [], [], [], []
    role_data = None
    progress = None
    try:
        if entity_roles:
            progress = {'requested_page_count': end_page - start_page + 1,
                        'scanned_page_count': 0, 'processed_page_count': 0,
                        'planned_batch_count': 0, 'processed_batch_count': 0,
                        'failed_batch_count': 0, 'eligible_source_count': 0,
                        'unresolved_source_count': 0, 'incomplete': True}
            role_data = _entity_role_pages(pdf, identity_paper, start_page, end_page,
                                          ask, unchanged, request_limit - usage.requests, progress,
                                          training_links=training_links)
            facts, filtered, coverage, selected_ids, raw_ids, sources = role_data['legacy']
        for number in ([] if entity_roles else range(start_page, end_page + 1)):
            unchanged()
            _, records, eligible = candidates(pdf, number)
            sources.extend(records)
            selections = []
            if records:
                chosen = ask(f'model_selection_page_{number}', Choices,
                             'MODEL_SELECTION: Select only explicitly introduced/defined robot policy/model names. '
                             'Exact entity name and supporting source ID only. Exclude datasets, benchmarks, citations, '
                             'authors and vague mentions. Empty items is allowed, not a paper-wide absence claim.\nSOURCES:\n' + json.dumps(records), [number])
                selections = [item.model_dump() for item in chosen.items]
            kept, rejected = filter_model_facts(records, selections)
            facts.extend(kept)
            filtered.extend(rejected)
            rejected_indices = {r['selection_index'] for r in rejected}
            raw_ids.append({'page': number, 'ids': [s['source_id'] for s in selections]})
            selected_ids.append({'page': number, 'ids': [s['source_id'] for i, s in enumerate(selections) if i not in rejected_indices]})
            coverage.append({'page': number, 'processed': True, 'eligible_count': eligible,
                             'supplied_count': len(records), 'clipped': eligible > len(records),
                             'model_requested': bool(records), 'selected_count': len(kept),
                             'filtered_count': len(rejected), 'outcome':
                             ('no_eligible_filtered_excerpt' if not records else
                              'all_selections_filtered' if rejected and not kept else
                              'candidates_selected' if kept else 'no_models_selected')})
        paper = validate_candidates(pdf, identity, facts)
        training_report = None
        if training_links:
            from .training_selection import extract_training
            extra_facts, training_report = extract_training(
                ctx, paper, sources, role_data['report']['entity_mentions'], ask)
            facts.extend(extra_facts)
        result_report = None
        if results:
            progress.update(result_requested_stage_count=0 if result_stages else 1, result_processed_stage_count=0)
            if result_stages:
                progress['result_model_request_count'] = 0
            from .result_selection import extract_results
            extra_facts, result_report = extract_results(
                ctx, paper, sources, role_data['report']['entity_mentions'], facts, ask,
                list(range(start_page, end_page + 1)),
                **({'result_stages': True, 'stage_progress': progress} if result_stages else {}))
            if result_stages:
                result_report['result_model_request_count'] = progress['result_model_request_count']
            facts.extend(extra_facts)
            if not result_stages:
                progress['result_processed_stage_count'] = 1
                result_report.update(result_requested_stage_count=1, result_processed_stage_count=1)
        before = ctx.lake.snapshot()
        if entity_roles:
            # The legacy writer normalizes names for merging. Do not let a diagnostic
            # preflight silently equate distinct printed names; preserve all mentions
            # but fail the row-plan gate until identity is explicitly resolved.
            names = {f.entity for f in facts}
            existing = ctx.lake.con.execute('SELECT title, aliases FROM models').fetchall()
            if training_links:
                existing += ctx.lake.con.execute('SELECT title, aliases FROM datasets').fetchall()
            labels = set(names)
            for title, aliases in existing:
                aliases = json.loads(aliases) if isinstance(aliases, str) else (aliases or [])
                labels.update([title] + aliases)
            for name in names:
                if any(other != name and normalize_name(other) == normalize_name(name) for other in labels):
                    raise ValueError('normalized-name collision requires explicit entity identity resolution')
        preflight = preflight_rows(ctx, paper, facts)
        if ctx.lake.snapshot() != before:
            raise ValueError('read-only preflight changed lake snapshot')
        unchanged()
        if monotonic() - started > timeout_seconds:
            raise IngestBudgetError('whole-run time budget exhausted')
        common = {'run_id': run_id, 'pdf_path': str(pdf), 'pdf_sha256': digest,
                  'complete': False, 'completed_paper': False, 'candidate_only': True,
                  'semantic_review_pending': True, 'types_verified': False, 'aliases_verified': False,
                  'read_only': True, 'selection_policy': 'reject_generic_type_words_only_v1',
                  'scope': 'keyword-filtered model-mention candidates only; not complete graded ingestion',
                  'paper_total_pages': total, 'requested_start_page': start_page, 'requested_end_page': end_page,
                  'identity_source_pages': [1], 'processed_pages': [c['page'] for c in coverage],
                  'candidate_list_clipped': any(c['clipped'] for c in coverage)}
        artifact = {**common, 'identity': identity.model_dump(mode='json'),
                    'facts': [f.model_dump(mode='json') for f in facts], 'sources': sources,
                    'coverage': coverage, 'raw_selected_source_ids': raw_ids,
                    'selected_source_ids': selected_ids, 'filtered_selections': filtered}
        summary = {**common, 'status': 'candidate_diagnostic_passed', 'planned_rows': preflight['counts'],
                   'budgets': {'context': context, 'request_output_tokens': request_output_tokens,
                               'cumulative_output_tokens': cumulative_output_tokens,
                               'timeout_seconds': timeout_seconds, 'request_limit': request_limit,
                               'retries': retries, 'tool_calls_limit': 0},
                   'model_facts': len(facts), 'filtered_selection_count': len(filtered),
                   'coverage': coverage, 'stages': stages, 'requests': usage.requests,
                   'input_tokens': usage.input_tokens, 'output_tokens': usage.output_tokens,
                   'seconds': monotonic() - started}
        if role_data is not None:
            extra = role_data['report']
            artifact.update(extra)
            summary.update(extra)
        if training_report is not None:
            artifact.update(training_report)
            summary.update(training_report)
            summary['model_facts'] = sum(f.kind == 'model' for f in facts)
            summary['dataset_facts'] = sum(f.kind == 'dataset' for f in facts)
            summary['training_facts'] = sum(f.kind == 'trained_on' for f in facts)
        if result_report is not None:
            artifact.update(result_report)
            summary.update(result_report)
            summary['result_facts'] = sum(f.kind == 'result' for f in facts)
        return CandidateExtraction(paper, facts, artifact, summary, usage)
    except Exception as exc:
        if progress is not None:
            # Replace untrusted exception attributes with an owned numeric snapshot.
            progress['unattempted_batch_count'] = (progress['planned_batch_count']
                - progress['processed_batch_count'] - progress['failed_batch_count'])
            exc.candidate_coverage = {k: v for k, v in progress.items() if type(v) is int}
        raise


def _entity_role_pages(pdf, paper, start_page, end_page, ask, unchanged, available_requests, progress,
                       *, training_links=False):
    """All eligible snippets, bounded batches; no filtered scan is an absence audit.

    Source IDs are run-global and immutable once supplied. An overflow fails the
    diagnostic rather than clipping. Alias evidence must be in the same batch;
    unsupported cross-batch relationships remain unresolved, never inferred.
    """
    from .entity_selection import EntityChoices, validate_selections
    batch_size = 20
    pages, sources, batch_total = [], [], 0
    for number in range(start_page, end_page + 1):
        unchanged()
        _, records, eligible = candidates(pdf, number, entity_roles=True,
            **({'training_links': True} if training_links else {}))
        if eligible != len(records):
            raise ValueError('entity-role candidate coverage was clipped')
        records = [{**r, 'id': len(sources) + i + 1} for i, r in enumerate(records)]
        sources.extend(records)
        batches = [records[i:i + batch_size] for i in range(0, len(records), batch_size)]
        batch_total += len(batches)
        pages.append((number, records, batches))
        progress.update(scanned_page_count=len(pages), planned_batch_count=batch_total,
                        eligible_source_count=len(sources), unresolved_source_count=len(sources))
    if batch_total > min(10, available_requests):
        raise IngestBudgetError(f'entity-role batch overflow: {batch_total} required; '
                                f'{min(10, available_requests)} available; no entity batches attempted')
    facts, filtered, coverage, selected_ids, raw_ids, mentions = [], [], [], [], [], []
    unresolved, batch_reports = [], []
    responded, conflicting = set(), set()
    for number, records, batches in pages:
        # Geometry is checked for every supplied source, including nonmodel,
        # filtered, and unselected sources. No fake dataset Fact is constructed.
        for r in records:
            evidence_refs(paper, Evidence(quote=r['quote'], page=r['page'], bbox=r['bbox']))
        page_kept, page_rejected, page_raw, page_unresolved = [], [], [], []
        for index, batch in enumerate(batches, 1):
            progress['failed_batch_count'] = 1  # Cleared only after validated success.
            chosen = ask(f'entity_roles_page_{number}_batch_{index}', EntityChoices,
                'ENTITY_ROLE_SELECTION: Classify named mentions as model, dataset, benchmark, robot, '
                'suite, other, negated, cited_only, or deferred. Only affirmative introduced/defined '
                'policy/model names are model. A robot model is a model; robot means a physical hardware embodiment. '
                'A dataset is a collection of data; a benchmark is an evaluation standard; a suite groups evaluation tasks. '
                'Negated and cited-only mentions are NOT introduced models. '
                'Use exact whole names and immutable source IDs. Never merge entities by normalized names. '
                'For each selected canonical entity, inspect the supplied sources for explicit alternative-name relationships. '
                'Include every explicitly supported abbreviation/alternative name (including literal ours when the source '
                'explicitly identifies it with that named entity), citing an in-batch source containing both names. '
                'Do not treat unrelated co-occurrence as equivalence. If the relationship cannot be supported in this '
                'batch, omit it; an empty aliases list is not a verified absence. '
                'ours is only an alias resolved to a supported explicit canonical name, never an entity. '
                'Unselected sources and explicit deferred mentions remain unresolved; omitted alias relationships '
                'are not individually tracked. Empty items is not an absence claim. '
                'Return aliases as a list (empty allowed). All proposals require semantic review. '
                'Alias schema example (illustrative, not a source): source 7 says "CedarPolicy (CP, ours) is a model." '
                'The item is {"entity": "CedarPolicy", "source_id": 7, "role": "model", "aliases": '
                '[{"alias": "CP", "source_id": 7}, {"alias": "ours", "source_id": 7}]}. '
                'Apply the structure to the actual sources only; never return example names or IDs absent from them.\nSOURCES:\n'
                + json.dumps(batch), [number])
            raw = [i.model_dump() for i in chosen.items]
            kept, rejected = validate_selections(batch, raw)
            progress['failed_batch_count'] = 0
            progress['processed_batch_count'] += 1
            page_raw.extend(raw)
            page_kept.extend(kept)
            page_rejected.extend({**r, 'batch': index} for r in rejected)
            # A response is not resolution: any explicit deferral survives
            # classified neighbours. Multiple roles for the exact same mention
            # are conservatively flagged, not semantically adjudicated.
            responded.update(i['source_id'] for i in kept)
            # validate_selections has checked all literal bindings, including
            # audited generics; filtering must not erase an explicit deferral.
            deferred = {i['source_id'] for i in raw if i['role'] == 'deferred'}
            mention_roles = {}
            for item in kept:
                mention_roles.setdefault((item['source_id'], item['entity']), set()).add(item['role'])
            conflicts = {source_id for (source_id, _), roles in mention_roles.items() if len(roles) > 1}
            conflicting.update(conflicts)
            resolved = {i['source_id'] for i in kept if i['role'] != 'deferred'} - deferred - conflicts
            missing = [r['id'] for r in batch if r['id'] not in resolved]
            progress['unresolved_source_count'] -= len(batch) - len(missing)
            page_unresolved.extend(missing)
            batch_reports.append({'page': number, 'batch': index, 'status': 'processed',
                                  'source_ids': [r['id'] for r in batch],
                                  'selected_count': len(kept), 'filtered_count': len(rejected),
                                  'unresolved_source_ids': missing})
        mentions.extend(page_kept)
        filtered.extend(page_rejected)
        unresolved.extend(page_unresolved)
        facts.extend(model_facts(records, [i for i in page_kept if i['role'] == 'model']))
        raw_ids.append({'page': number, 'ids': [i['source_id'] for i in page_raw]})
        selected_ids.append({'page': number, 'ids': [i['source_id'] for i in page_kept]})
        coverage.append({'page': number, 'processed': True, 'eligible_count': len(records),
                         'supplied_count': len(records), 'clipped': False,
                         'model_requested': bool(batches), 'batch_count': len(batches),
                         'failed_batch_count': 0, 'selected_count': len(page_kept),
                         'filtered_count': len(page_rejected),
                         'unresolved_source_count': len(page_unresolved),
                         'outcome': ('no_eligible_filtered_excerpt' if not records else
                                     'all_selections_filtered' if page_rejected and not page_kept else
                                     'candidates_selected' if page_kept else 'no_entities_selected')})
        progress['processed_page_count'] += 1
    roles = ('model', 'dataset', 'benchmark', 'robot', 'suite', 'other', 'negated', 'cited_only', 'deferred')
    report = {**progress, 'unattempted_batch_count': 0, 'entity_roles': True, 'incomplete': True,
              'scope': 'keyword-filtered entity-role/alias diagnostic; not whole-paper semantic coverage',
              'selection_policy': 'entity_roles_literal_sources_v1',
              'entity_mentions': mentions, 'role_counts': {role: sum(i['role'] == role for i in mentions) for role in roles},
              'batch_size': batch_size, 'batch_limit': 10, 'batch_count': batch_total,
              'failed_batch_count': 0, 'empty_page_count': sum(not r for _, r, _ in pages),
              'empty_batch_count': sum(b['selected_count'] == 0 for b in batch_reports),
              'unresolved_source_ids': unresolved, 'unresolved_source_count': len(unresolved),
              'responded_source_ids': sorted(responded), 'responded_source_count': len(responded),
              'conflicting_role_source_ids': sorted(conflicting),
              'role_conflicts_adjudicated': False,
              'alias_coverage_complete': False,
              'coverage_definition': (
                  'Role-response/source-selection coverage only: responded sources have a validated non-generic '
                  'role proposal; unresolved sources have no classified proposal, an explicit deferral, or '
                  'multiple proposed roles for the same exact entity/source. Role conflicts are not adjudicated; '
                  'source-selection coverage is not an alias audit. Omitted alias relationships are not individually tracked.'),
              'batches': batch_reports}
    return {'legacy': (facts, filtered, coverage, selected_ids, raw_ids, sources), 'report': report}
