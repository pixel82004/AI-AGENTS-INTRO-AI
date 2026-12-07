"""Evidence-backed incremental ingestion; all lake writes use course actions."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects, read_row
from kdb_tools.agent import Chunk, Quote, extraction_agent, pdf_chunks
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from pydantic import BaseModel, Field, ConfigDict, FiniteFloat
from pydantic_ai import Agent, ModelRetry
from pypdf import PdfReader
from .ingest_evidence import evidence_refs

class Evidence(Quote):
    model_config = ConfigDict(extra="forbid")
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)


class PaperIdentity(Evidence):
    title: str
    arxiv_id: str = Field(pattern=r"^[0-9]{4}\.[0-9]{4,5}$")
    version: str | None = Field(default=None, pattern=r"^v[0-9]+$")
    support: list[Evidence] = Field(default_factory=list)


class LocatedEvidence(Quote):
    model_config = ConfigDict(extra='forbid')
    bbox: list[FiniteFloat] = Field(min_length=4, max_length=4)


class TableCellEvidence(BaseModel):
    """Separate exact anchors within a detected ruled table, not a spliced quote."""
    model_config = ConfigDict(extra='forbid')
    row_label: LocatedEvidence
    column_header: LocatedEvidence
    table_bbox: list[FiniteFloat] = Field(min_length=4, max_length=4)


class Fact(Evidence):
    entity: str = Field(description="Entity named exactly as in evidence")
    kind: Literal["model", "dataset", "benchmark", "trained_on", "result"]
    sentence: str = Field(description="Conservative paraphrase supported by evidence")
    # bbox is inherited from Evidence (bottom-left PDF points).
    table_cell: TableCellEvidence | None = None
    aliases: list[str] = Field(default_factory=list)
    support: list[Evidence] = Field(default_factory=list, description='Exact additional evidence for conditions or aliases')
    model_class: str | None = None
    collection: list[str] = Field(default_factory=list)
    embodiments: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    dataset: str | None = None
    role: str | None = None
    task: str | None = None
    benchmark: str | None = None
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None
    trials: int | None = Field(default=None, ge=1)
    trials_reported: bool | None = None
    value: float | None = Field(default=None, allow_inf_nan=False)
    metric: str | None = None

class ChunkFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper: PaperIdentity | None = None
    facts: list[Fact] = Field(default_factory=list)

INSTRUCTIONS = """Extract only explicitly supported facts. Copy exact quotes and 1-based
page numbers. Do not infer training data from evaluation datasets, invent conditions,
or fill missing facts with world knowledge. Entity names and aliases must be explicit
in evidence. Copy a printed short name as entity when that is what the source says;
do not expand it to a canonical name from existing-library context. Every entity
and alias must occur in that fact's own primary or support quotes. If the required
name or fields cannot be evidenced, omit the fact rather than guess or return an
incomplete candidate. Dataset collection must be nonempty with explicitly quoted
collection methods; trained_on must supply both dataset and role.
Use the exact document lookup ID and page list supplied in EXTRACTION
CONTEXT for tools; do not infer a filename or version from your knowledge.
Geometry uses bottom-left PDF points. Never guess a bbox: for a unique prose quote,
set bbox=null so the program locates it exactly. Repeated quotes require the exact
bbox returned by a successful find_quote call; if no reliable location exists, omit
that fact instead of inventing coordinates. A paper identity is optional: return it
only when its title and identifier/version have exact evidence on the supplied pages.
Use kind=model for model definitions (optional model_class ontology term), dataset
for dataset descriptions with collection method terms; trained_on for model->dataset
links with role terms, and result for measured values. Results require value, metric,
task, benchmark, suite, embodiment, trials_reported, and any reported perturbation.
Supply additional exact support quotes for each condition not in the primary quote.
Set trials_reported=false only when the paper does not report a trial count; leave
trials null, never infer it from benchmark conventions. Values retain their printed
scale (42 percent is 42, not 0.42). The primary quote must contain the value. Numeric
cells in ruled tables require table_cell with separately located row_label (the
exact model name) and column_header (the exact metric), each with page and bbox,
and table_bbox matching a detected table. Keep the primary quote the exact numeric
cell value with bbox. Do not splice widely spaced columns into a prose quote.
Without trustworthy table geometry, supply an ordinary exact prose row context
or drop the cell; an isolated number and a remote caption are not enough. Do not equate Ours
with a named model without quoted identity evidence. Benchmarks are existing ontology
terms, not datasets. Return paper identity with exact evidence for title, arxiv_id and
version when metadata is absent. Never infer a version from your knowledge.
Return no fact when evidence is missing. Never return executable computation code."""

@dataclass
class Paper:
    pdf: Path
    sha256: str
    title: str | None = None
    identity: str | None = None
    version: str | None = None

    @property
    def arxiv_id(self) -> str:
        return self.identity or re.sub(r"v[0-9]+$", "", self.pdf.stem)

@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact]
    rows: list[str]
    checked: Checked = field(default_factory=Checked)

def make_agent(model, root: Path | None = None, settings: dict | None = None, *,
               native_output: bool = False, retries: int = 2) -> Agent[Chunk, ChunkFacts]:
    # Native transport changes serialization only; both evidence validators remain.
    from pydantic_ai import NativeOutput
    agent = extraction_agent(model, NativeOutput(ChunkFacts) if native_output else ChunkFacts,
                             INSTRUCTIONS, root=root, settings=settings, retries=retries)

    @agent.output_validator
    def exact_evidence(ctx, out):
        from kdb_tools.validate import normalize_name
        paper = Paper(ctx.deps.document, sha256_of(ctx.deps.document.read_bytes()))
        try:
            for item in out.facts + ([out.paper] if out.paper else []):
                refs = evidence_refs(paper, item)
                if isinstance(item, Fact):
                    from .ingest_preflight import check_fact_contract
                    check_fact_contract(item)
                    if item.kind != 'benchmark':
                        from .ingest_rows import validate_entity_names
                        validate_entity_names(item.entity, item.aliases, refs)
                if isinstance(item, PaperIdentity):
                    text = ' '.join(r['quote'] for r in refs)
                    if normalize_name(item.title) not in normalize_name(text):
                        raise ValueError('paper title is not explicit in identity evidence')
                    if item.arxiv_id not in text or (item.version and item.arxiv_id + item.version not in text):
                        raise ValueError('paper identifier/version is not explicit in identity evidence')
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return out

    return agent

# These are application safety bounds, not claims about a provider's capacity.
OPTION_BOUNDS = {'pages_per_chunk': (1, 100),
                 'request_output_tokens': (1, 32768),
                 'cumulative_output_tokens': (1, 262144),
                 'timeout_seconds': (1, 600)}


def _validate_options(context, **options):
    from .ingest_budget import IngestBudgetError
    if not isinstance(context, int) or isinstance(context, bool) or context < 2048:
        raise IngestBudgetError('context budget must be an integer of at least 2048 tokens')
    for name, value in options.items():
        low, high = OPTION_BOUNDS[name]
        if (value is None and name == 'pages_per_chunk') or (
                value is not None and (not isinstance(value, int) or isinstance(value, bool)
                                       or not low <= value <= high)):
            raise IngestBudgetError(f'{name} must be an integer in {low}..{high}')
    request = options.get('request_output_tokens')
    if request is not None:
        if request > context // 4:
            raise IngestBudgetError('request_output_tokens must not exceed context // 4')
        cumulative = options.get('cumulative_output_tokens')
        if request > (8192 if cumulative is None else cumulative):
            raise IngestBudgetError('cumulative_output_tokens must be at least request_output_tokens')


def extract(agent: Agent[Chunk, ChunkFacts], pdf: Path, pages: list[int], prompt: str,
            context: int = 32768, *, request_output_tokens: int | None = None,
            cumulative_output_tokens: int | None = None,
            timeout_seconds: int | None = None) -> ChunkFacts:
    from pydantic_ai.usage import UsageLimits
    from pydantic_ai.exceptions import UsageLimitExceeded
    from .ingest_budget import RequestBudget, IngestBudgetError
    _validate_options(context, request_output_tokens=request_output_tokens,
                      cumulative_output_tokens=cumulative_output_tokens, timeout_seconds=timeout_seconds)
    deps = Chunk(pdf, pages)
    deps.ingest_context = context
    settings = {'max_tokens': 2048, **(agent.model_settings or {})}
    if request_output_tokens is None:
        settings['max_tokens'] = min(settings['max_tokens'], 2048, context // 4)
    else:
        settings['max_tokens'] = min(request_output_tokens, context // 4)
    if timeout_seconds is not None:
        settings['timeout'] = timeout_seconds
    try:
        return agent.run_sync(prompt, deps=deps, model_settings=settings,
                              capabilities=[RequestBudget()],
                              usage_limits=UsageLimits(request_limit=12, tool_calls_limit=24,
                                                       output_tokens_limit=(8192 if cumulative_output_tokens is None
                                                                            else cumulative_output_tokens)),
                              timeout=120 if timeout_seconds is None else timeout_seconds).output
    except (UsageLimitExceeded, TimeoutError) as exc:
        raise IngestBudgetError(f'Ingestion budget/timeout exceeded: {exc}') from exc

def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    pdf = Path(pdf).absolute()
    reader = PdfReader(pdf)
    metadata = reader.metadata or {}
    # Identity is derived from document metadata/content, never guessed from a basename.
    text = ' '.join(str(v) for v in metadata.values())
    # Drawing-order text preserves rotated arXiv headers that line-order extraction splits.
    if reader.pages:
        text += '\n' + (reader.pages[0].extract_text() or '')
    import pdfplumber
    with pdfplumber.open(pdf) as doc:
        if doc.pages:
            text += '\n' + (doc.pages[0].extract_text() or '')
    matches = re.findall(r"arXiv\s*:?\s*([0-9]{4}\.[0-9]{4,5})(v[0-9]+)?", text, re.I)
    identities = set(matches)
    if len({m[0] for m in identities}) > 1:
        raise ValueError('ambiguous paper identity in PDF metadata/header')
    identity = matches[0][0] if matches else None
    versions = {m[1] for m in matches if m[1]}
    if len(versions) > 1:
        raise ValueError('ambiguous paper version in PDF metadata/header')
    version = next(iter(versions), None)
    from .ingest_evidence import ensure_paper_mapping
    ensure_paper_mapping(ctx, identity, sha256_of(pdf.read_bytes()), version)
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or
        (f"https://arxiv.org/abs/{identity}{version or ''}" if identity else f"upload:{pdf.name}")})
    title = str(metadata.get('/Title') or '').strip()
    return Paper(pdf, sha256_of(pdf.read_bytes()), title or None, identity, version)


def ingest(ctx: Context, pdf: Path, agent: Agent[Chunk, ChunkFacts], context: int,
           pages_per_chunk: int = 3, origin: str | None = None, *,
           request_output_tokens: int | None = None,
           cumulative_output_tokens: int | None = None,
           timeout_seconds: int | None = None) -> Ingested:
    """Ingest with optional per-chunk budgets; omitted options keep legacy limits.

    Explicit request output must fit the context's reserved quarter and cumulative
    output budget. All limits apply afresh to each chunk, not to the whole PDF.
    """
    options = {name: value for name, value in {
        'request_output_tokens': request_output_tokens,
        'cumulative_output_tokens': cumulative_output_tokens,
        'timeout_seconds': timeout_seconds}.items() if value is not None}
    _validate_options(context, pages_per_chunk=pages_per_chunk, **options)
    paper = register(ctx, pdf, origin)
    facts = []
    for chunk, prompt in pdf_chunks(paper.pdf, pages_per_chunk):
        from .ingest_prompt import prepare
        import json
        prompt = prepare(ctx, paper.pdf, chunk.pages, prompt)
        guard.check(INSTRUCTIONS + json.dumps(ChunkFacts.model_json_schema()) + prompt, context)
        output = extract(agent, paper.pdf, chunk.pages, prompt, context=context, **options)
        if output.paper:
            identity = output.paper
            if paper.identity and paper.identity != identity.arxiv_id:
                raise ValueError('extracted paper identity conflicts with PDF metadata/header')
            if paper.version and identity.version and paper.version != identity.version:
                raise ValueError('extracted paper version conflicts with PDF metadata/header')
            if paper.title and paper.title != identity.title:
                from kdb_tools.validate import normalize_name
                if normalize_name(paper.title) != normalize_name(identity.title):
                    raise ValueError('extracted title conflicts with PDF metadata; resolve explicitly')
            paper.title = identity.title
            paper.identity = identity.arxiv_id
            paper.version = identity.version or paper.version
        facts.extend(output.facts)
    rows = write_rows(ctx, paper, facts)
    return Ingested(paper, facts, rows, check(ctx, rows))

def check(ctx: Context, rows: list[str]) -> Checked:
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()

def write_rows(ctx: Context, paper: Paper, facts: list[Fact]) -> list[str]:
    from .ingest_rows import write
    return write(ctx, paper, facts)

