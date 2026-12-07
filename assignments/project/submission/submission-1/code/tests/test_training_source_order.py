"""M3-R1: source ordering must not change whole-name validation."""
import json
import pytest
from test_training_links import training_pdf, ctx, initialized, project, paper, run, choose
from test_ingest_candidates import make_pdf


@pytest.mark.parametrize('stage',['dataset','training'])
@pytest.mark.parametrize('order',['partial_first','whole_first','partial_only'])
def test_whole_name_support_is_order_independent(ctx,training_pdf,stage,order):
    make_pdf(training_pdf,[['CopperBot is a fictional robot model.'],
        ['CopperData is a dataset collected by synthetic simulation.',
         'EvalData is a dataset collected by synthetic simulation.',
         'CopperDataPlus is a different fictional collection.'],
        ['CopperBot uses the CopperData dataset for pretraining.',
         'CopperBot uses the EvalData dataset for evaluation only.',
         'CopperBotPlus uses CopperData for pretraining.']])
    def callback(prompt,*args):
        out=choose(prompt,*args)
        target='DATASET_METADATA:' if stage=='dataset' else 'TRAINING_LINK_SELECTION:'
        if target in prompt:
            context=json.loads(prompt.split('CONTEXT:\n')[1])
            quote=('CopperDataPlus is a different fictional collection.' if stage=='dataset'
                   else 'CopperBotPlus uses CopperData for pretraining.')
            partial=next(r['id'] for r in context['sources'] if r['quote']==quote)
            good=out['items'][0]['source_ids'][0]
            out['items'][0]['source_ids']=([partial] if order=='partial_only' else
                [partial,good] if order=='partial_first' else [good,partial])
        return out
    if order=='partial_only':
        with pytest.raises(ValueError,match='training name is not a literal whole source name'):
            run(ctx,training_pdf,callback)
    else:
        result,_=run(ctx,training_pdf,callback)
        assert result.summary['training_facts']==1
        assert result.semantic_review_pending and not result.complete
    assert ctx.lake.con.execute('SELECT count(*) FROM trained_on').fetchone()==(0,)
