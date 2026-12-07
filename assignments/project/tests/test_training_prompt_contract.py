"""Synthetic prompt contract regression for actual M3 live selection failures."""
import json
from test_training_links import training_pdf, ctx, initialized, project, paper, run, choose


def test_training_phase_explains_association_source_and_evaluation_role(ctx,training_pdf):
    def inspect(prompt,*args):
        if 'TRAINING_LINK_SELECTION:' in prompt:
            instructions=prompt.split('CONTEXT:\n')[0]
            assert 'association sentence naming both exact entities' in instructions
            assert 'not just separate entity definitions' in instructions
            assert 'For evaluation_only, set role to null' in instructions
            assert 'Never invent an evaluation role label' in instructions
            assert 'entity is an exact model name from allowed_model_entities' in instructions
            assert 'dataset is an exact dataset name from allowed_dataset_entities, never an ontology IRI' in instructions
            context=json.loads(prompt.split('CONTEXT:\n')[1])
            assert context['allowed_model_entities']==['CopperBot']
        return choose(prompt,*args)
    result,_=run(ctx,training_pdf,inspect)
    assert result.summary['planned_rows']['trained_on']==1


def test_dataset_phase_explicitly_limits_entity_namespace(ctx,training_pdf):
    def inspect(prompt,*args):
        if 'DATASET_METADATA:' in prompt:
            instructions=prompt.split('CONTEXT:\n')[0]
            assert 'Only emit entities in allowed_dataset_entities' in instructions
            assert 'Never emit model, task, benchmark, suite or embodiment names as dataset items' in instructions
            context=json.loads(prompt.split('CONTEXT:\n')[1])
            assert context['allowed_dataset_entities']==['CopperData','EvalData']
        return choose(prompt,*args)
    result,_=run(ctx,training_pdf,inspect)
    assert result.summary['planned_rows']['datasets']==2
