"""Opt-in, read-only staged extraction. No registration or factual writes."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from kdb_tools.agent import Chunk, extraction_agent
from kdb_tools.media import sha256_of
from pydantic_ai import NativeOutput, ModelRetry
from pydantic_ai.usage import RunUsage, UsageLimits
from pypdf import PdfReader
import pdfplumber

from .ingest import Paper, Fact, PaperIdentity, Evidence
from .ingest_evidence import evidence_refs
from .staged_schemas import SCHEMAS
from .ingest_budget import RequestBudget, IngestBudgetError

KINDS = tuple(SCHEMAS)

@dataclass
class Coverage:
    kind: str
    page: int
    processed: bool = False
    extracted: int = 0
    deferred: list[str] = field(default_factory=list)
    not_present: bool = False

@dataclass
class Deferred:
    kind: str
    pages: list[int]
    reason: str

@dataclass
class Extraction:
    paper: Paper
    facts: list[Fact]
    coverage: list[Coverage]
    deferred: list[Deferred]
    complete: bool = False
    preflight: object | None = None
    usage: RunUsage = field(default_factory=RunUsage)
    validated_state: list[dict] = field(default_factory=list)


def extract_paper(ctx, pdf, model, context=32768, settings=None, *, pages_per_chunk=3,
                  request_output_tokens=2048, cumulative_output_tokens=24576,
                  timeout_seconds=180, request_limit=12, tool_calls_limit=24,
                  retries=1, native_output=False, entity_only=False):
    """Return validated candidates and honest coverage, never write any lake state.

    Context/output/time/request limits include retries and all phases of this call.
    Native JSON can be explicitly enabled for a provider supporting that mode.
    """
    _options(context, pages_per_chunk, request_output_tokens, cumulative_output_tokens,
             timeout_seconds, request_limit, tool_calls_limit, retries)
    pdf = Path(pdf).absolute()
    header = PdfReader(pdf).pages[0].extract_text() or ''
    matches = set(re.findall(r'arXiv\s*:?\s*([0-9]{4}\.[0-9]{4,5})(v[0-9]+)?', header, re.I))
    if len({i for i, _ in matches}) > 1 or len({v for _, v in matches if v}) > 1:
        raise ValueError('ambiguous PDF header identity/version')
    identity = next(iter(matches))[0] if matches else None
    version = next((v for _, v in matches if v), None)
    paper = Paper(pdf, sha256_of(pdf.read_bytes()), identity=identity, version=version)
    with pdfplumber.open(pdf) as doc:
        texts = {n: p.extract_text() or '' for n, p in enumerate(doc.pages, 1)}
    result = Extraction(paper, [], [], [])
    started = monotonic()
    state = result.validated_state
    settings = {**(settings or {}), 'max_tokens': request_output_tokens, 'timeout': timeout_seconds}
    for kind in KINDS:
        targets = [1] if kind == 'bibliography' else list(texts)
        for start in range(0, len(targets), pages_per_chunk):
            pages = targets[start:start + pages_per_chunk]
            entries = [Coverage(kind, p) for p in pages]
            result.coverage.extend(entries)
            if entity_only and kind not in ('bibliography', 'model', 'dataset', 'benchmark'):
                _defer(result, entries, 'entity-only mode skips this phase')
                continue
            remaining = timeout_seconds - (monotonic() - started)
            if remaining <= 0 or result.usage.requests >= request_limit:
                _defer(result, entries, 'whole-paper request/time budget exhausted')
                continue
            allowed = sorted(set(pages) | ({r['page'] for s in state for r in s['refs']}
                            if kind in ('trained_on', 'result') else set()))
            prompt = 'PHASE: ' + kind + '\nTARGET PAGES: ' + json.dumps(pages) + '\nSOURCE PAGES: ' + json.dumps(allowed) + '\n' + '\n'.join(
                f'=== page {p} ===\n{texts[p]}' for p in allowed)
            if kind in ('trained_on', 'result'):
                prompt += '\nVALIDATED STATE:\n' + json.dumps(state, ensure_ascii=False)
            if ctx is not None:
                from .ingest_prompt import prepare
                prompt = prepare(ctx, pdf, allowed, prompt)
            agent = _agent(model, kind, paper, settings, retries, native_output)
            deps = Chunk(pdf, allowed)
            deps.target_pages = pages
            deps.ingest_context = context
            try:
                run_result = agent.run_sync(prompt, deps=deps,
                    usage=result.usage,
                    usage_limits=UsageLimits(request_limit=request_limit, tool_calls_limit=tool_calls_limit,
                                             output_tokens_limit=cumulative_output_tokens),
                    capabilities=[RequestBudget()], timeout=remaining)
                out = run_result.output
                from pydantic_ai.messages import RetryPromptPart
                if any(isinstance(p, RetryPromptPart) for m in run_result.all_messages() for p in m.parts):
                    _defer(result, entries, 'validation retry occurred; repaired output retained but dropped-candidate completeness requires audit')
                for entry in entries:
                    entry.processed = True
                    entry.not_present = out.not_present
                for item in out.items:
                    if kind == 'bibliography':
                        paper.title = item.title
                    else:
                        fact = Fact(kind=kind, **item.model_dump())
                        result.facts.append(fact)
                        state.append({'kind': kind, 'data': item.model_dump(), 'refs': evidence_refs(paper, fact)})
                    for entry in entries:
                        if item.page == entry.page:
                            entry.extracted += 1
                for condition in getattr(out, 'conditions', []):
                    state.append({'kind': 'conditions', 'data': condition.model_dump(), 'refs': evidence_refs(paper, condition)})
                if not out.items and not out.not_present and not out.deferred and not getattr(out, 'conditions', []):
                    _defer(result, entries, 'empty response without a local absence statement')
                if out.deferred:
                    _defer(result, entries, '; '.join(out.deferred))
            except Exception as exc:
                _defer(result, entries, f'{type(exc).__name__}: {exc}')
    if result.facts:
        try:
            if ctx is None:
                raise ValueError('semantic preflight requires a read-only application context')
            from .ingest_preflight import preflight_rows
            result.preflight = preflight_rows(ctx, paper, result.facts)
        except Exception as exc:
            result.deferred.append(Deferred('preflight', list(texts), f'{type(exc).__name__}: {exc}'))
    result.complete = bool(paper.title and paper.identity and result.facts and
                           any(f.kind == 'result' for f in result.facts) and
                           result.preflight is not None and not result.deferred and
                           all(c.processed for c in result.coverage) and not entity_only)
    return result


def _agent(model, kind, paper, settings, retries, native):
    schema = SCHEMAS[kind]
    instructions = ('Use only supplied SOURCE PAGES. Extract this PHASE only, with primary evidence on TARGET PAGES. '
        'Quotes must be literal, pages 1-based, bbox null for unique prose. Never guess geometry or fields. '
        'Conditions may come from VALIDATED STATE only when its full source page is supplied. '
        'Report every unresolved candidate in deferred; not_present is local to target pages, never paper-wide. '
        'Do not drop a candidate after a validation retry: repair its evidence or record it in deferred. '
        'trials_reported=false is not accepted without a paper-wide absence audit; defer unknown trial counts. '
        'For benchmark phase also extract complete explicit evaluation conditions for later requests.')
    agent = extraction_agent(model, NativeOutput(schema) if native else schema,
                             instructions, settings=settings, retries=retries)

    @agent.output_validator
    def strict(run, out):
        from kdb_tools.validate import normalize_name
        try:
            if out.items and out.not_present:
                raise ValueError('not_present conflicts with extracted candidates')
            if kind == 'bibliography' and len(out.items) > 1:
                raise ValueError('ambiguous multiple paper titles')
            for item in out.items + getattr(out, 'conditions', []):
                if item.page not in run.deps.target_pages:
                    raise ValueError('primary evidence must belong to the target pages')
                refs = evidence_refs(paper, item)
                text = normalize_name(' '.join(r['quote'] for r in refs))
                if kind == 'bibliography':
                    if item.page != 1 or not paper.identity:
                        raise ValueError('bibliography requires actual first-page arXiv header')
                    if normalize_name(item.title) not in text:
                        raise ValueError('title is not explicit in evidence')
                    # Deterministically located actual header, never a model-generated ID.
                    header = PdfReader(paper.pdf).pages[0].extract_text() or ''
                    match = re.search(r'arXiv\s*:?\s*' + re.escape(paper.identity + (paper.version or '')), header, re.I)
                    identity = PaperIdentity(**item.model_dump(), arxiv_id=paper.identity,
                        version=paper.version, support=[Evidence(quote=match.group(0), page=1)])
                    evidence_refs(paper, identity)
                elif hasattr(item, 'entity'):
                    if normalize_name(item.entity) not in text:
                        raise ValueError('entity is not explicit in evidence')
                    fact = Fact(kind=kind, **item.model_dump())
                    for field_name in ('aliases', 'collection', 'dataset', 'role', 'task', 'benchmark', 'suite', 'embodiment', 'metric'):
                        value = getattr(fact, field_name)
                        for label in value if isinstance(value, list) else ([value] if value else []):
                            if not label.startswith('https://') and normalize_name(label) not in text:
                                raise ValueError(f'{field_name} is not explicit in evidence')
                    if kind == 'result':
                        numbers = [float(v.replace(',', '')) for v in re.findall(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])', fact.quote)]
                        counts = [int(v.replace(',', '')) for v in re.findall(r'\b([0-9][0-9,]*)\s+(?:evaluation\s+)?trials\b', ' '.join(r['quote'] for r in refs), re.I)]
                        if fact.value not in numbers or fact.trials not in counts:
                            raise ValueError('result value/trials lack exact numeric evidence')
                    from .ingest_preflight import check_fact_contract
                    check_fact_contract(fact)
                    if kind == 'result' and (item.trials is None or not item.trials_reported):
                        raise ValueError('trial absence requires verified whole-paper audit; defer this result')
                else:
                    for name in ('task', 'benchmark', 'suite', 'embodiment'):
                        if normalize_name(getattr(item, name)) not in text:
                            raise ValueError(f'{name} is not explicit in condition evidence')
                    if str(item.trials) not in item.quote:
                        raise ValueError('trial count is not explicit in condition evidence')
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return out
    return agent


def _defer(result, entries, reason):
    for entry in entries:
        entry.deferred.append(reason)
    result.deferred.append(Deferred(entries[0].kind, [e.page for e in entries], reason))


def _options(context, pages, output, cumulative, timeout, requests, tools, retries):
    values = {'context': (context, 2048, 32768), 'pages_per_chunk': (pages, 1, 100),
              'request_output_tokens': (output, 1, 8192),
              'cumulative_output_tokens': (cumulative, 1, 24576),
              'timeout_seconds': (timeout, 1, 180), 'request_limit': (requests, 1, 12),
              'tool_calls_limit': (tools, 0, 24), 'retries': (retries, 0, 2)}
    for name, (value, lo, hi) in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise IngestBudgetError(f'{name} must be an integer in {lo}..{hi}')
    if output > context // 4 or output > cumulative:
        raise IngestBudgetError('request output must fit context // 4 and cumulative output')
