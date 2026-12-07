"""Resolve typed answer citations against stored rows, never model-generated quotes."""
from __future__ import annotations

from dataclasses import dataclass

from kdb_tools import media as M
from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools


class CitationError(ValueError):
    pass


@dataclass(frozen=True)
class Citation:
    number: int
    object: str
    evidence_index: int
    sha256: str
    paper: str
    arxiv_id: str | None
    page: int | None
    bbox: list[float] | None
    quote: str | None
    value: str | None
    fragment: str


def claim_citations(claim):
    """Primary evidence followed by additional cross-record/cross-paper premises."""
    return [claim, *getattr(claim, 'supports', [])]


def resolve(ctx: Context, answer) -> list[Citation]:
    """Deduplicate citations in first-use order; fail rather than print missing evidence."""
    tools = KdbTools(ctx.root, ctx=ctx)
    seen, out = set(), []
    if not answer.answerable:
        if answer.claims:
            raise CitationError('A refusal cannot also assert cited claims.')
        return []
    if not answer.claims:
        raise CitationError('An answerable response needs at least one supported claim.')
    for claim in (source for part in answer.claims for source in claim_citations(part)):
        row = tools.get_object(claim.object)
        if row is None:
            raise CitationError(f'The cited record does not exist: {claim.object}')
        evidence = row.get('evidence') or []
        for index in claim.evidence:
            if type(index) is not int or not 0 <= index < len(evidence):
                raise CitationError(f'Invalid evidence index {index} on {claim.object}')
            key = (claim.object, index)
            if key in seen:
                continue
            ref = M.MediaRef.model_validate(evidence[index])
            media = M.lookup(ctx.lake, ref.sha256)
            if media is None:
                raise CitationError(f'The cited PDF is not registered: {ref.sha256}')
            if not ref.quote and ref.value is None:
                raise CitationError('A citation must point to an exact stored quote or value.')
            # Paper rows identify the original source, including for saved analyses.
            found = ctx.lake.con.execute('SELECT title, arxiv_id FROM papers WHERE media = ? ORDER BY iri',
                                         [ref.sha256]).fetchall()
            if len(found) > 1:
                raise CitationError('Multiple paper records name the same original PDF.')
            title, arxiv = found[0] if found else (media.get('name') or 'Registered source', None)
            out.append(Citation(len(out) + 1, claim.object, index, ref.sha256, title, arxiv,
                                ref.page, ref.bbox, ref.quote, ref.value, ref.fragment()))
            seen.add(key)
    return out


def render(answer, citations: list[Citation]) -> str:
    """Human-readable answer followed by exact stored evidence and record identifiers."""
    if not answer.answerable:
        return 'Cannot answer from the database: ' + (answer.note or 'Supporting evidence is missing.')
    numbers = {(c.object, c.evidence_index): c.number for c in citations}
    lines = []
    for claim in answer.claims:
        try:
            used = dict.fromkeys(numbers[(source.object, index)]
                                 for source in claim_citations(claim) for index in source.evidence)
            marks = ' '.join(f'[{number}]' for number in used)
        except KeyError as exc:
            raise CitationError('Resolve every citation before rendering the answer.') from exc
        lines.append(f'{claim.text} {marks}')
    if answer.note:
        lines.append('Note: ' + answer.note)
    lines.append('\nSources:')
    for c in citations:
        locator = f', page {c.page}' if c.page is not None else ''
        source_id = f' ({c.arxiv_id})' if c.arxiv_id else ''
        lines.extend([f'[{c.number}] {c.paper}{source_id}{locator}',
                      f'    Evidence: {c.quote if c.quote is not None else c.value}',
                      f'    Record: {c.object}#evidence/{c.evidence_index}',
                      f'    PDF: {c.sha256}{c.fragment}'])
    return '\n'.join(lines)
