"""Fictional source-selection must retain valid rows, not fabricate missing fields."""
import pytest
from kdbagent import ingest
from kdbagent.lake import open_context
from test_starter import ctx, initialized, project, scripted
from test_ingest_pipeline import paper, seed_terms, typed_facts, TEXT


def sources(pdf):
    from kdbagent.ingest_candidates import candidates
    return candidates(pdf, 1, entity_roles=True, training_links=True)[1]


def choice(records, entity, quote, kind='model', **kw):
    return dict(entity=entity, kind=kind, source_id=next(r['id'] for r in records if r['quote']==quote),
                support_ids=[], disposition='supported') | kw


def test_mixed_incomplete_does_not_erase_valid_model(ctx, paper, initialized):
    from kdbagent.ingest_selection import assemble
    from kdb_tools import ground, validate
    seed_terms(ctx,paper)
    records=sources(paper)
    choices=[choice(records,'CopperBot',TEXT), choice(records,'CopperData',typed_facts()[1]['quote'],'dataset'),
             choice(records,'CopperBot',typed_facts()[-1]['quote'],'result')]
    registered=ingest.register(ctx,paper)
    out,audit=assemble(registered,[1],records,choices)
    assert [f.kind for f in out.facts]==['model']
    assert len(audit)==2 and audit[0]['missing_fields']==['collection']
    assert 'value' in audit[1]['missing_fields']
    rows=ingest.write_rows(ctx,registered,out.facts)
    ctx.lake.close()
    reopened=open_context(initialized/'kdb.toml',initialized/'kdb')
    try:
        assert reopened.lake.con.execute('SELECT title FROM models').fetchall()==[('CopperBot',)]
        assert reopened.lake.con.execute('SELECT count(*) FROM datasets').fetchone()[0]==0
        assert not ingest.check(reopened,rows).errors
        assert not validate.validate(reopened.root,lake=reopened.lake).errors
        assert not ground.ground(reopened.root,lake=reopened.lake,store=reopened.store).errors
    finally: reopened.lake.close()


@pytest.mark.parametrize('mutation',[{'entity':'CopperBot Expanded'},{'source_id':99999},{'support_ids':[99999]}])
def test_incomplete_never_hides_invalid_supplied_provenance(ctx,paper,mutation):
    from kdbagent.ingest_selection import assemble
    records=sources(paper)
    raw=choice(records,'CopperBot',TEXT,'dataset')|mutation
    with pytest.raises(ValueError): assemble(ingest.register(ctx,paper),[1],records,[raw])
    assert ctx.lake.con.execute('SELECT count(*) FROM models').fetchone()[0]==0


def test_nonaffirmative_choices_stay_deferred(ctx,paper):
    from kdbagent.ingest_selection import assemble
    records=sources(paper)
    for disposition in ('deferred','nonmodel','negated','cited_only'):
        out,audit=assemble(ingest.register(ctx,paper),[1],records,[choice(records,'CopperBot',TEXT,disposition=disposition)])
        assert not out.facts and audit[0]['reason']==disposition


def test_fresh_native_selection_through_writer_reopen(ctx,paper,initialized):
    import json
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.usage import RunUsage
    from kdbagent.ingest_selection import extract_page
    records=sources(paper)
    proposed={'items':[choice(records,'CopperBot',TEXT),choice(records,'CopperData',typed_facts()[1]['quote'],'dataset')]}
    observed=[]
    def respond(messages,info):
        observed.extend(str(m) for m in messages)
        return ModelResponse(parts=[TextPart(json.dumps(proposed))])
    registered=ingest.register(ctx,paper)
    reports=[];usage=RunUsage()
    out=extract_page(ctx,registered,1,FunctionModel(respond),usage,60,on_report=reports.append)
    assert usage.requests==1 and len(out.facts)==1 and len(reports[-1]['deferred'])==1
    assert any('SOURCES' in message for message in observed)
    rows=ingest.write_rows(ctx,registered,out.facts)
    ctx.lake.close()
    reopened=open_context(initialized/'kdb.toml',initialized/'kdb')
    try:
        assert reopened.lake.con.execute('SELECT title FROM models').fetchall()==[('CopperBot',)]
        assert not ingest.check(reopened,rows).errors
    finally:reopened.lake.close()


def test_header_parser_distinguishes_metadata_branding_from_header(tmp_path):
    from fpdf import FPDF
    from kdbagent.ingest_candidates import header_identity
    path=tmp_path/'fiction.pdf'
    doc=FPDF();doc.set_creator('arXiv Production https://arxiv.org/abs/9901.00011v1');doc.set_subject('https://arxiv.org/abs/9901.00011v1')
    doc.add_page();doc.set_font('Helvetica',size=10);doc.text(20,20,'arXiv:9901.00011v1');doc.output(str(path))
    assert header_identity(path)[:2]==('9901.00011','v1')


def test_failed_later_batch_retains_only_prior_validated_facts(ctx,paper,monkeypatch):
    import json
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse,TextPart
    from pydantic_ai.usage import RunUsage
    from kdbagent import ingest_selection as selection
    ref=next(r for r in sources(paper) if r['quote']==TEXT)
    records=[dict(ref,id=n) for n in range(1,26)]
    monkeypatch.setattr(selection,'candidates',lambda *a,**kw:([],records,len(records)))
    calls=[]
    def respond(messages,info):
        calls.append(1)
        raw={'entity':'CopperBot' if len(calls)==1 else 'CopperBot Expanded','kind':'model','source_id':1 if len(calls)==1 else 25,'support_ids':[],'disposition':'supported'}
        return ModelResponse(parts=[TextPart(json.dumps({'items':[raw]}))])
    reports=[]
    registered=ingest.register(ctx,paper)
    out=selection.extract_page(ctx,registered,1,FunctionModel(respond),RunUsage(),60,on_report=reports.append)
    assert [f.entity for f in out.facts]==['CopperBot']
    assert reports[-1]['failed_batches']==1 and reports[-1]['processed_batches']==1
    assert reports[-1]['status']=='partial'
    ingest.write_rows(ctx,registered,out.facts)
    assert ctx.lake.con.execute('SELECT title FROM models').fetchall()==[('CopperBot',)]
