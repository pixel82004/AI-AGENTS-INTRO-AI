"""Fictional regressions for actual tool contract and complete-wire PRE budget."""
import asyncio
import json
from types import SimpleNamespace
import httpx2
import pytest
from pydantic_ai import models
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from kdbagent import ask
from kdbagent.retrieval import TABLES
from test_wire_budget import completion, run_scripted


def test_query_objects_schema_advertises_only_actual_queryable_classes():
    agent=ask.make_agent(FunctionModel(lambda m,i: ModelResponse(parts=[])))
    tool=next(t.tools['query_objects'] for t in agent.toolsets if 'query_objects' in getattr(t,'tools',{}))
    schema=tool.function_schema.json_schema
    assert set(schema['properties']['class_iri']['enum'])=={v[0] for v in TABLES.values()}


def test_application_tool_retry_has_fixed_safe_category():
    from kdb_tools.tools import ToolInputError
    @ask._retry
    def bad():
        raise ToolInputError('Unknown filter columns: FICTIONAL_SECRET')
    try: bad()
    except Exception as cause:
        from pydantic_ai.exceptions import UnexpectedModelBehavior
        err=UnexpectedModelBehavior("Tool 'fictional' exceeded max retries count of 2")
        err.__cause__=cause
    metadata=ask.failure_metadata(err)
    assert metadata['application_retry_reason']=='unknown_filter_column'
    assert 'FICTIONAL_SECRET' not in json.dumps(metadata)


def test_bound_pre_budget_counts_complete_wire_not_repeated_internal_instructions(monkeypatch):
    monkeypatch.setattr(models,'ALLOW_MODEL_REQUESTS',True)
    attempts=[]
    async def handle(request):
        body=json.loads(request.content)
        attempts.append(len(request.content))
        # Valid no-op retrieval calls, not schema validation retries.
        return httpx2.Response(200,json=completion(body,usage=(len(request.content)+2)//3,**(
            {'name':'list_classes','args':{}} if len(attempts)<17 else {})))
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from kdbagent.question_wire_budget import capture_model
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle),trust_env=False) as client:
            model=OpenAIChatModel('SCRIPTED-fixture',provider=OpenAIProvider(base_url='https://offline.invalid/v1',api_key='fictional',http_client=client))
            deps=SimpleNamespace(question_context=32768,list_classes=lambda:[{'fixture':'x'*1500}])
            with capture_model(model,client):
                return await ask.make_agent(model).run('Fictional missing item?',deps=deps)
    result=asyncio.run(run())
    assert len(attempts)==17 and not result.output.answerable
    assert all((n+2)//3<32768*3//4 for n in attempts)


def test_bound_wire_pre_rejects_large_serialized_settings_before_network(monkeypatch):
    monkeypatch.setattr(models,'ALLOW_MODEL_REQUESTS',True)
    async def handle(request):
        pytest.fail('Oversize complete body must not reach transport')
    with pytest.raises(ask.QuestionRunError) as error:
        run_scripted(handle,settings={'extra_body':{'fictional_padding':'x'*90000}})
    assert ask.failure_metadata(error.value)['reason']=='pre_context_budget'
