"""Read-only, allowlisted SQL retrieval with keyset pagination.

No SQL text, table path or column path supplied by the model is executed verbatim.
A cursor is the last returned row IRI; repeat the same filters with that cursor.
"""
from __future__ import annotations

import json
from typing import Literal

import physical_ai_kdb
from kdb_tools.actions import Context
from kdb_tools.tools import ToolInputError
from pydantic import BaseModel, Field

Table = Literal["papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"]
BINDINGS = physical_ai_kdb.bindings()
TABLES = {b["table"]: (iri, frozenset(b["columns"]) | {"iri", "type", "team"}) for iri, b in BINDINGS.items()}
MAX_PAGE = 50
MAX_PAGE_CHARS = 16000


class RowPage(BaseModel):
    rows: list[dict] = Field(default_factory=list)
    has_more: bool = False
    next_cursor: str | None = None
    note: str = "Repeat the same filters with next_cursor until has_more is false before claiming completeness."


def retrieve(ctx: Context, table: Table, *, where: dict[str, str] | None = None,
             limit: int = 20, cursor: str | None = None, include_evidence: bool = False) -> RowPage:
    """A bounded page ordered by IRI; evidence is omitted by default."""
    if table not in TABLES:
        raise ToolInputError("Unknown table; choose one of " + ", ".join(TABLES))
    if not 1 <= limit <= MAX_PAGE:
        raise ToolInputError(f"limit must be between 1 and {MAX_PAGE}")
    class_iri, columns = TABLES[table]
    where = where or {}
    if set(where) - columns:
        raise ToolInputError("Unknown filter columns: " + ", ".join(sorted(set(where) - columns)))
    clauses, args = ["type = ?"], [class_iri]
    if cursor is not None:
        clauses.append("iri > ?")
        args.append(cursor)
    for col, value in where.items():
        clauses.append(f'CAST("{col}" AS VARCHAR) = ?')
        args.append(str(value))
    return _page(ctx, table, clauses, args, limit, include_evidence)


def _page(ctx, table, clauses, args, limit, include_evidence):
    columns = sorted(TABLES[table][1] - (set() if include_evidence else {"evidence"}))
    selected = ", ".join(f'"{c}"' for c in columns)
    cur = ctx.lake.con.execute(
        f'SELECT {selected} FROM "{table}" WHERE {" AND ".join(clauses)} ORDER BY iri LIMIT ?',
        [*args, limit + 1])
    rows = [dict(zip(columns, r)) for r in cur.fetchall()]
    for row in rows:
        if isinstance(row.get("evidence"), str):
            row["evidence"] = json.loads(row["evidence"])
    page = RowPage(has_more=len(rows) > limit)
    used = 0
    for row in rows[:limit]:
        size = len(json.dumps(row, ensure_ascii=False, default=str))
        if used + size > MAX_PAGE_CHARS:
            if not page.rows:
                raise ToolInputError("One row exceeds the page budget; omit evidence and use get_object with an evidence cursor.")
            page.has_more = True
            break
        page.rows.append(row)
        used += size
    if page.has_more and page.rows:
        page.next_cursor = page.rows[-1]["iri"]
    return page


CONDITIONS = {
    "results": {"task", "benchmark", "suite", "embodiment", "perturbation"},
    "models": {"model_class"},
    "datasets": {"collection", "embodiments", "tasks", "modalities"},
    "trained_on": {"role"},
}
GROUP_COLUMNS = ("task", "benchmark", "suite", "embodiment", "perturbation", "trials", "trials_reported", "metric")
LIST_COLUMNS = {"collection", "embodiments", "tasks", "modalities"}


def _term_iris(ctx: Context, value: str) -> list[str]:
    from kdb_tools import bundle as B
    from kdb_tools.validate import term_at
    bundle = B.load(ctx.root)
    terms = {p.frontmatter["iri"]: p for p in bundle.concepts
             if p.frontmatter and p.frontmatter.get("type") == "Term" and isinstance(p.frontmatter.get("iri"), str)}
    if value in terms:
        selected = {value}
    else:
        selected = {iri for iri, p in terms.items()
                    if value.casefold() in [s.casefold() for s in [p.frontmatter.get("pref_label", ""),
                                                                  *p.frontmatter.get("alt_labels", [])] if isinstance(s, str)]}
    if len(selected) > 1:
        raise ToolInputError("Ambiguous term label; specify one exact IRI: " + ", ".join(sorted(selected)))
    if not selected:
        raise ToolInputError("Unknown ontology term; use an exact term IRI or preferred/alternate label.")
    children: dict[str, set[str]] = {}
    for iri, page in terms.items():
        for ref in page.frontmatter.get("broader", []):
            target = terms.get(ref) or term_at(bundle, page, ref)
            if target and target.frontmatter.get("iri"):
                children.setdefault(target.frontmatter["iri"], set()).add(iri)
    stack = list(selected)
    while stack:
        for child in children.get(stack.pop(), set()) - selected:
            selected.add(child)
            stack.append(child)
    return sorted(selected)


def _entity_predicate(table: str, value: str, args: list) -> str:
    # table is chosen by our code, never interpolated from arbitrary model text.
    args.extend([value, value, value])
    return (f"SELECT iri FROM {table} WHERE iri = ? OR lower(title) = lower(?) "
            "OR list_contains(list_transform(coalesce(aliases, []), lambda x: lower(x)), lower(?))")


def search(ctx: Context, table: Table, *, text: str | None = None, model: str | None = None,
           dataset: str | None = None, conditions: dict[str, str] | None = None,
           limit: int = 20, cursor: str | None = None, include_evidence: bool = False) -> RowPage:
    """Search entities/linked rows and ontology descendants; never aggregate unlike results.

    model/dataset accept an exact IRI, title or alias. conditions keys are column names;
    values are exact term IRIs or unambiguous preferred/alternate labels. Multiple
    conditions are ANDed. Results expose a condition_group, not a cross-group ranking.
    """
    if table not in TABLES:
        raise ToolInputError("Unknown table")
    if not 1 <= limit <= MAX_PAGE:
        raise ToolInputError(f"limit must be between 1 and {MAX_PAGE}")
    clauses, args = ["type = ?"], [TABLES[table][0]]
    if cursor is not None:
        clauses.append("iri > ?")
        args.append(cursor)
    if text is not None:
        cols = sorted(TABLES[table][1] & {"iri", "title", "description", "question", "answer", "aliases"})
        clauses.append("(" + " OR ".join(f'contains(lower(CAST("{c}" AS VARCHAR)), lower(?))' for c in cols) + ")")
        args.extend([text] * len(cols))
    if model is not None:
        entity = _entity_predicate("models", model, args)
        if table == "models":
            clauses.append(f"iri IN ({entity})")
        elif table in {"results", "trained_on"}:
            clauses.append(f"model IN ({entity})")
        elif table == "datasets":
            clauses.append(f"iri IN (SELECT dataset FROM trained_on WHERE model IN ({entity}))")
        else:
            raise ToolInputError("model filter applies to models, datasets, results or trained_on")
    if dataset is not None:
        entity = _entity_predicate("datasets", dataset, args)
        if table == "datasets":
            clauses.append(f"iri IN ({entity})")
        elif table == "trained_on":
            clauses.append(f"dataset IN ({entity})")
        elif table in {"models", "results"}:
            col = "iri" if table == "models" else "model"
            clauses.append(f"{col} IN (SELECT model FROM trained_on WHERE dataset IN ({entity}))")
        else:
            raise ToolInputError("dataset filter applies to datasets, models, results or trained_on")
    for col, value in (conditions or {}).items():
        if col not in CONDITIONS.get(table, set()):
            raise ToolInputError("Unknown condition column for this table")
        iris = _term_iris(ctx, value)
        if col in LIST_COLUMNS:
            clauses.append("(" + " OR ".join(f'list_contains("{col}", ?)' for _ in iris) + ")")
        else:
            clauses.append(f'"{col}" IN ({", ".join("?" for _ in iris)})')
        args.extend(iris)
    page = _page(ctx, table, clauses, args, limit, include_evidence)
    if table == "results":
        for row in page.rows:
            row["condition_group"] = {key: row.get(key) for key in GROUP_COLUMNS}
        page.note += " Different condition_group values are not comparable; unknown conditions do not establish equivalence."
    return page
