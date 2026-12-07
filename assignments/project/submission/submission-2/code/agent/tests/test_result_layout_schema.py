"""Provider-facing result schemas match actually detected source layouts."""
from typing import get_args
from kdbagent import result_selection
from test_result_candidates import (
    ctx, initialized, project, paper, result_pdf, table_pdf, offline,
    run, table_choice,
)


def test_prose_only_document_cannot_offer_table_output_branch(ctx,result_pdf,monkeypatch):
    original=result_selection.extract_results
    seen=[]
    def wrapped(context,paper,sources,mentions,facts,ask,allowed_pages):
        def inspect(stage,schema,prompt,pages):
            item=get_args(schema.model_fields['items'].annotation)[0]
            properties=item.model_json_schema()['properties']
            assert properties['format'].get('const')=='prose'
            assert properties['table'].get('type')=='null'
            seen.append(True)
            return ask(stage,schema,prompt,pages)
        return original(context,paper,sources,mentions,facts,inspect,allowed_pages)
    monkeypatch.setattr(result_selection,'extract_results',wrapped)
    result,_=run(ctx,result_pdf)
    assert seen==[True]
    assert result.summary['result_proposed_count']==1


def test_real_ruled_tables_retain_geometry_choice_schema(ctx,table_pdf,monkeypatch):
    original=result_selection.extract_results
    seen=[]
    def wrapped(context,paper,sources,mentions,facts,ask,allowed_pages):
        def inspect(stage,schema,prompt,pages):
            item=get_args(schema.model_fields['items'].annotation)[0]
            assert item is result_selection.ResultChoice
            seen.append(True)
            return ask(stage,schema,prompt,pages)
        return original(context,paper,sources,mentions,facts,inspect,allowed_pages)
    monkeypatch.setattr(result_selection,'extract_results',wrapped)
    result,_=run(ctx,table_pdf,table_choice)
    assert seen==[True]
    assert result.summary['result_proposed_count']==2
