"""Fictional role decisions: literal validation is not semantic verification."""
import importlib
import pytest


def module():
    try:
        return importlib.import_module('kdbagent.entity_selection')
    except ModuleNotFoundError:
        pytest.fail('shared role selection layer missing')


def source(quote='CopperBot (CB, ours) is a model; CopperData is a dataset.'):
    return {'id': 1, 'page': 2, 'bbox': [1, 2, 3, 4], 'quote': quote}


def test_roles_and_literal_aliases_remain_distinct_mentions():
    m = module()
    items = [dict(entity='CopperBot', source_id=1, role='model', aliases=[dict(alias='CB', source_id=1), dict(alias='ours', source_id=1)]),
             dict(entity='CopperData', source_id=1, role='dataset', aliases=[])]
    kept, rejected = m.validate_selections([source()], items)
    assert [i['role'] for i in kept] == ['model', 'dataset']
    assert kept[0]['aliases'][0]['alias'] == 'CB'
    assert not rejected


@pytest.mark.parametrize('role', ['negated', 'cited_only', 'deferred', 'benchmark', 'robot', 'suite', 'other'])
def test_all_diagnostic_roles_are_retained(role):
    kept, _ = module().validate_selections([source()], [dict(entity='CopperBot', source_id=1, role=role, aliases=[])])
    assert kept[0]['role'] == role


@pytest.mark.parametrize('item', [
    dict(entity='ours', source_id=1, role='model', aliases=[]),
    dict(entity='Copper', source_id=1, role='model', aliases=[]),
    dict(entity='CopperBot', source_id=999, role='model', aliases=[]),
    dict(entity='CopperBot', source_id=True, role='model', aliases=[]),
    dict(entity='CopperBot', source_id=1, role='model', aliases=[dict(alias='Invented', source_id=1)]),
    dict(entity='CopperBot', source_id=1, role='model', aliases=[dict(alias='CB', source_id=999)]),
])
def test_unsupported_names_sources_and_aliases_hard_fail(item):
    with pytest.raises(ValueError):
        module().validate_selections([source()], [item])


def test_alias_evidence_must_bind_both_names():
    records = [source(), {**source('CB is a robot model.'), 'id': 2}]
    with pytest.raises(ValueError, match='canonical'):
        module().validate_selections(records, [dict(entity='CopperBot', source_id=1, role='model', aliases=[dict(alias='CB', source_id=2)])])


def test_generic_filter_is_typed_and_audited_without_merging_names():
    records = [source('Copper-Bot and Copper Bot are distinct model names; model is generic.')]
    items = [dict(entity=n, source_id=1, role='model', aliases=[]) for n in ['Copper-Bot', 'Copper Bot', 'model']]
    kept, rejected = module().validate_selections(records, items)
    assert [i['entity'] for i in kept] == ['Copper-Bot', 'Copper Bot']
    assert rejected[0]['reason'] == 'generic_type_word'
    assert rejected[0]['page'] == 2
    with pytest.raises(ValueError):
        module().validate_selections(records, [dict(entity='model', source_id=999, role='model', aliases=[])])


@pytest.mark.parametrize('name', ['dataset', 'benchmark', 'suite', 'datasets', 'benchmarks', 'robots'])
def test_role_generic_type_words_are_audited_without_changing_legacy_validator(name):
    kept, rejected = module().validate_selections([source(f'The {name} is a generic type, not a name.')],
        [dict(entity=name, role='dataset', source_id=1, aliases=[])])
    assert kept == []
    assert rejected[0]['reason'] == 'generic_type_word'


@pytest.mark.parametrize('name', ['dataset', 'datasets', 'benchmark', 'benchmarks',
                                  'suite', 'suites', 'robots', 'model', 'robot',
                                  'policy', 'robot policy'])
@pytest.mark.parametrize('quote_kind', ['absent', 'case_mismatch', 'partial'])
def test_m2_generic_requires_exact_literal_before_filter(name, quote_kind):
    quote = {'absent': 'CopperBot is our fictional method.',
             'case_mismatch': f'The {name.upper()} is a generic type.',
             'partial': f'The {name}-extra is not that complete word.'}[quote_kind]
    with pytest.raises(ValueError, match='exact complete source'):
        module().validate_selections([source(quote)],
            [dict(entity=name, role='other', source_id=1, aliases=[])])


def test_legacy_generic_filter_remains_unchanged():
    from kdbagent.ingest_candidates import filter_model_facts, GenericEntityNameError, validate_entity_name
    # M1's documented legacy ordering is deliberately outside this opt-in fix.
    with pytest.raises(GenericEntityNameError):
        validate_entity_name('model', 'CopperBot is a fictional method.')
    facts, rejected = filter_model_facts([source('CopperBot is a fictional method.')],
                                        [dict(entity='model', source_id=1)])
    assert facts == [] and rejected[0]['reason'] == 'generic_type_word'
