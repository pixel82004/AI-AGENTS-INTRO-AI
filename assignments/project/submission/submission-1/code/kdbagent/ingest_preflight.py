"""Offline semantic gates, separate from the permissive extraction schema.

check_fact_contract is pure: no model, ontology, PDF or lake access. Cross-chunk
references are deliberately resolved only by whole-paper preflight_rows.
"""
from math import isfinite


class FactContractError(ValueError):
    """Machine-readable field errors, with a readable retry-safe message."""
    def __init__(self, kind, errors):
        self.kind = kind
        self.errors = dict(errors)
        self.code = 'fact_contract'
        super().__init__(f'{kind} fact contract: ' + '; '.join(
            f'{field}: {message}' for field, message in self.errors.items()))


def check_fact_contract(fact):
    """Return None if writer-required fields are present; otherwise ValueError.

    This does not establish evidence, ontology meaning or reference existence.
    It accepts a Fact-like object but never fills in missing values.
    """
    kind = getattr(fact, 'kind', None)
    errors = {}

    def text(field):
        value = getattr(fact, field, None)
        if not isinstance(value, str) or not value.strip():
            errors[field] = 'requires a nonempty explicitly evidenced string'

    if kind not in ('model', 'dataset', 'benchmark', 'trained_on', 'result'):
        errors['kind'] = 'unsupported fact kind'
    text('entity')
    if kind == 'dataset':
        values = getattr(fact, 'collection', None)
        if not isinstance(values, list) or not values or any(
                not isinstance(v, str) or not v.strip() for v in values):
            errors['collection'] = 'requires a nonempty list of collection-method terms'
    if kind == 'trained_on':
        text('dataset')
        text('role')
    if kind == 'result':
        for field in ('metric', 'task', 'benchmark', 'suite', 'embodiment'):
            text(field)
        value = getattr(fact, 'value', None)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            errors['value'] = 'requires a finite reported number'
        trials = getattr(fact, 'trials', None)
        status = getattr(fact, 'trials_reported', None)
        if type(status) is not bool:
            errors['trials_reported'] = 'requires explicit true or false'
        if trials is not None and (type(trials) is not int or trials < 1):
            errors['trials'] = 'requires a positive integer when reported'
        elif status is True and trials is None:
            errors['trials'] = 'required when trials_reported=true'
        elif status is False and trials is not None:
            errors['trials'] = 'must be null when trials_reported=false'
    if errors:
        raise FactContractError(kind, errors)


def preflight_rows(ctx, paper, facts):
    """Return {'counts': table->count, 'pending': (table, iri)->row} or raise.

    Runs the writer's full whole-paper planner, including evidence geometry,
    immutable mappings, entity aliases, ontology slots and contested claims.
    Reads the bundle/lake/PDF but never annotates, invokes actions or writes.
    Counts describe planned rows (including merges), not committed new rows.
    The result is detached metadata, not authorization to skip validation later.
    The legacy write path remains non-atomic; promotion requires an isolated lake.
    """
    from copy import deepcopy
    from .ingest_rows import CLASSES, plan
    planner = plan(ctx, paper, facts)
    return {'counts': {table: sum(t == table for t, _ in planner.pending)
                       for table in CLASSES},
            'pending': deepcopy(planner.pending)}
