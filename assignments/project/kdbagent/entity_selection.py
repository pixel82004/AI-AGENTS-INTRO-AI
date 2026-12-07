"""Shared read-only mention contract. Literal checks do NOT establish meaning.

Roles and alias relationships are model proposals, always pending semantic review.
No normalized-name deduplication, entity merging or writable dataset facts here.
"""
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


Role = Literal['model', 'dataset', 'benchmark', 'robot', 'suite', 'other',
               'negated', 'cited_only', 'deferred']


class AliasChoice(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    alias: str
    source_id: int = Field(ge=1)


class EntityChoice(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    entity: str
    source_id: int = Field(ge=1)
    role: Role
    aliases: list[AliasChoice]


class EntityChoices(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    items: list[EntityChoice]


def validate_selections(records, selections):
    # Lazy import keeps the existing public model-only validator authoritative.
    from .ingest_candidates import validate_entity_name, GenericEntityNameError
    def named(name, quote):
        # M2 binds every name before generic filtering, including legacy generic
        # model words. Leave the public M1 validator/filter ordering unchanged.
        if not isinstance(name, str) or not name or name != name.strip() or not re.search(
                r'(?<![\w-])' + re.escape(name) + r'(?![\w-]|\.\w)', quote):
            raise ValueError('Entity must be an exact complete source token or span')
        if isinstance(name, str) and name.casefold() in {
                'dataset', 'datasets', 'benchmark', 'benchmarks', 'suite', 'suites', 'robots'}:
            raise GenericEntityNameError('Generic type words are not named entities')
        validate_entity_name(name, quote)
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('Duplicate source IDs')
    kept, rejected = [], []
    for index, raw in enumerate(selections):
        item = EntityChoice.model_validate(raw).model_dump()
        if item['source_id'] not in by_id:
            raise ValueError('Unknown source ID')
        ref = by_id[item['source_id']]
        if item['entity'].casefold() == 'ours':
            raise ValueError('ours requires an explicit supported canonical name')
        # Validate aliases before generic filtering: no non-generic evidence error
        # may be hidden by a generic canonical name.
        for alias in item['aliases']:
            if alias['source_id'] not in by_id:
                raise ValueError('Unknown alias source ID')
            quote = by_id[alias['source_id']]['quote']
            named(alias['alias'], quote)
            try:
                named(item['entity'], quote)
            except GenericEntityNameError:
                raise ValueError('Alias requires a named canonical entity') from None
            except ValueError:
                raise ValueError('Alias evidence must contain canonical name') from None
        try:
            named(item['entity'], ref['quote'])
        except GenericEntityNameError:
            rejected.append({**item, 'selection_index': index, 'page': ref['page'],
                             'reason': 'generic_type_word'})
            continue
        kept.append(item)
    return kept, rejected
