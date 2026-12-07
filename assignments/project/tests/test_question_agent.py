"""Offline question-agent contracts. All lake contents and PDFs are synthetic."""
import json

import pytest
from pydantic_ai import models
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from kdbagent import ask
from test_starter import (ctx, initialized, project, paper, scripted, MODEL, RESULT,
                          seed_robotics_terms, ROBOTICS)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)


def test_paged_retrieval_uses_sql_and_exposes_actionable_cursor(ctx):
    from kdbagent.retrieval import retrieve
    # These writes are only to the temporary test lake, never the actual project lake.
    for n in range(55):
        ctx.lake.con.execute("INSERT INTO models (iri, type, team, title) VALUES (?, ?, ?, ?)",
                             [f"https://example.invalid/models/{n:03}", MODEL, "team-7", f"Fictional {n}"])
    first = retrieve(ctx, "models", limit=50)
    assert len(first.rows) == 50 and first.has_more
    assert first.next_cursor == first.rows[-1]["iri"]
    second = retrieve(ctx, "models", limit=50, cursor=first.next_cursor)
    assert len(second.rows) == 5 and not second.has_more
    assert len({r["iri"] for r in first.rows + second.rows}) == 55
    assert "evidence" not in first.rows[0]
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone()[0] == 55


def test_search_follows_descendants_and_entity_links_without_comparing_conditions(ctx):
    from kdbagent.retrieval import search
    seed_robotics_terms(ctx)
    parent = ROBOTICS + "tasks/pick-and-place"
    child = "https://example.invalid/tasks/precise-pick"
    path = ctx.root / "ontology" / "extra" / "tasks" / "precise.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\ntype: Term\niri: {child}\npref_label: Precise pick\n"
                    "broader: [/ontology/robotics/tasks/pick-and-place.md]\n---\nSynthetic term.\n")
    ctx.lake.con.execute("INSERT INTO models (iri, type, title, aliases) VALUES (?, ?, ?, ?)",
                         ["urn:model:one", MODEL, "Fictional Alpha", ["Alias A"]])
    dataset_class = "https://kdb.aegean.ai/vla/classes/dataset"
    ctx.lake.con.execute("INSERT INTO datasets (iri, type, title) VALUES (?, ?, ?)",
                         ["urn:data:one", dataset_class, "Fictional Data"])
    ctx.lake.con.execute("INSERT INTO trained_on (iri, type, model, dataset, role) VALUES (?, ?, ?, ?, ?)",
                         ["urn:link", "https://kdb.aegean.ai/vla/classes/trained-on", "urn:model:one", "urn:data:one", parent])
    for i, task, perturbation in [(1, parent, None), (2, child, "urn:perturbed"), (3, "urn:other", None)]:
        ctx.lake.con.execute("INSERT INTO results (iri, type, model, task, perturbation, value) VALUES (?, ?, ?, ?, ?, ?)",
                             [f"urn:result:{i}", RESULT, "urn:model:one", task, perturbation, i])
    result = search(ctx, "results", model="Alias A", dataset="Fictional Data", conditions={"task": "Pick and place"})
    assert [r["iri"] for r in result.rows] == ["urn:result:1", "urn:result:2"]
    assert result.rows[0]["condition_group"] != result.rows[1]["condition_group"]
    assert "not comparable" in result.note
    assert not search(ctx, "results", model="' OR TRUE --").rows
    with pytest.raises(ValueError, match="column|condition"):
        search(ctx, "results", conditions={'task\"; DELETE FROM results; --': parent})
    with pytest.raises(ValueError, match="table"):
        search(ctx, 'results\"; DELETE FROM models; --')
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone()[0] == 3


def retrieved_script(payload, calls=None):
    """Expose the requested fictional citations through real get_object calls."""
    refs = [citation for claim in payload.get('claims', []) for citation in [claim, *claim.get('supports', [])]]
    count = 0
    def respond(messages, info):
        nonlocal count
        if calls is not None:
            calls.append(messages)
        count += 1
        if count == 1 and refs:
            return ModelResponse(parts=[ToolCallPart('get_object', {'iri': ref['object']}, tool_call_id=f'fixture-{i}')
                                        for i, ref in enumerate(refs)])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])
    return FunctionModel(respond)


def test_existing_but_unexposed_citation_retries_then_fails():
    payload = {'answerable': True, 'claims': [{'text': 'Blue.', 'object': 'urn:one', 'evidence': [0]}]}
    calls = []
    def respond(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])
    with pytest.raises(UnexpectedModelBehavior):
        ask.make_agent(FunctionModel(respond), retries=1).run_sync('Fictional?', deps=Lookup())
    assert len(calls) == 2
    assert 'retriev' in str(calls[-1]).lower() or 'expos' in str(calls[-1]).lower()


class Lookup:
    def get_object(self, iri):
        if iri in {"urn:one", "urn:two"}:
            return {"iri": iri, "evidence": [{"quote": "Synthetic device is blue."}]}
        return None


@pytest.mark.parametrize("payload", [
    {"answerable": False, "claims": [{"text": "Blue.", "object": "urn:one", "evidence": [0]}]},
    {"answerable": True, "claims": [{"text": "", "object": "urn:one", "evidence": [0]}]},
    {"answerable": True, "claims": [{"text": "Both are blue.", "object": "urn:one", "evidence": [0],
                                      "supports": [{"object": "urn:missing", "evidence": [0]}]}]},
])
def test_consistency_and_every_support_citation_are_validated(payload):
    agent = ask.make_agent(retrieved_script(payload), retries=0)
    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync("Synthetic question", deps=Lookup())


def test_cross_paper_support_and_honest_entailment_boundary():
    payload = {"answerable": True, "claims": [{"text": "Both synthetic devices are blue.",
               "object": "urn:one", "evidence": [0], "kind": "synthesis",
               "supports": [{"object": "urn:two", "evidence": [0]}]}]}
    output = ask.make_agent(retrieved_script(payload)).run_sync("Synthetic question", deps=Lookup()).output
    assert output.claims[0].supports[0].object == "urn:two"
    # Existence/index validation cannot guarantee semantic entailment of arbitrary prose.
    payload["claims"][0]["text"] = "The synthetic device weighs 900 kilograms."
    output = ask.make_agent(retrieved_script(payload)).run_sync("Synthetic question", deps=Lookup()).output
    assert output.claims[0].text.endswith("900 kilograms.")
    assert "entailment" in ask.INSTRUCTIONS


def test_answer_run_returns_full_result_and_budget_blocks_before_model(ctx):
    calls = []
    def respond(messages, info):
        calls.append(messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])
    agent = ask.make_agent(FunctionModel(respond))
    result = ask.answer_run(agent, ctx, "Missing fictional information?")
    assert not result.output.answerable and result.output.note
    assert result.usage.requests == 1
    assert result.all_messages() and result.all_messages_json()
    with pytest.raises(ask.QuestionRunError, match="budget|context"):
        ask.answer_run(agent, ctx, "X" * 100000, context=8192)
    assert len(calls) == 1


def test_whole_conversation_tool_result_budget_and_operational_failures(ctx):
    calls = []
    def respond(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("large_fixture", {})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])
    agent = ask.make_agent(FunctionModel(respond))
    @agent.tool_plain
    def large_fixture() -> str:
        return "SYNTHETIC" * 20000
    with pytest.raises(ask.QuestionRunError, match="budget|context"):
        ask.answer_run(agent, ctx, "Synthetic question", context=32768)
    assert len(calls) == 1
    def broken(messages, info):
        raise OSError("synthetic transport error")
    with pytest.raises(OSError, match="synthetic transport"):
        ask.answer_run(ask.make_agent(FunctionModel(broken)), ctx, "Synthetic question")


def test_real_tool_sql_evidence_pagination_and_full_conversation(ctx):
    evidence = [{"quote": f"Synthetic evidence {n}."} for n in range(7)]
    iri = ctx.iri_base + "models/synthetic"
    ctx.lake.con.execute("INSERT INTO models (iri, type, title, evidence) VALUES (?, ?, ?, ?)",
                         [iri, MODEL, "Fictional Tool Device", json.dumps(evidence)])
    before = ctx.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0]
    calls = []
    def respond(messages, info):
        from pydantic_ai.messages import ToolReturnPart
        calls.append(messages)
        n = len(calls)
        if n == 1:
            return ModelResponse(parts=[ToolCallPart("search_rows", {"table": "models", "text": "Fictional Tool"})])
        if n == 2:
            parts = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            assert parts[-1].content.rows[0]["iri"] == iri
            return ModelResponse(parts=[ToolCallPart("get_object", {"iri": iri, "evidence_cursor": 5})])
        if n == 3:
            parts = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            row = parts[-1].content
            assert row["evidence_offset"] == 5 and row["evidence_count"] == 7
            assert not row["evidence_has_more"] and row["next_evidence_cursor"] is None
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name,
                                 {"answerable": True, "claims": [{"text": "Synthetic evidence 6.",
                                  "object": iri, "evidence": [6]}]})])
        raise AssertionError("unexpected model call")
    agent = ask.make_agent(FunctionModel(respond))
    names = [name for ts in agent.toolsets for name in getattr(ts, "tools", {})]
    assert names[:3] == ["list_classes", "query_objects", "get_object"]
    assert set(names) == {"list_classes", "query_objects", "get_object", "search_rows"}
    result = ask.answer_run(agent, ctx, "What is the fictional device?")
    assert result.usage.requests == 3 and result.output.claims[0].evidence == [6]
    assert "Synthetic evidence 6." in result.all_messages_json().decode()
    assert ctx.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0] == before


def test_request_limits_transport_settings_and_suspected_truncation(ctx):
    from pydantic_ai.exceptions import UsageLimitExceeded
    from pydantic_ai.usage import RequestUsage
    seen = []
    def endless(messages, info):
        seen.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart("fixture_ping", {})])
    agent = ask.make_agent(FunctionModel(endless), settings={"timeout": 2, "max_tokens": 123})
    @agent.tool_plain
    def fixture_ping() -> str:
        return "synthetic ping"
    # Full instructions are retained in historical SDK messages: context can
    # legitimately stop an endless loop before the request cap. Prove that guard
    # first, then isolate the independent hard 20-request cap with a short,
    # TEST-ONLY public instruction override, not a larger context/budget.
    with pytest.raises(ask.QuestionRunError, match="request budget"):
        ask.answer_run(agent, ctx, "Synthetic repeated tool request")
    assert 0 < len(seen) < 20
    seen.clear()
    with agent.override(instructions="Fictional request-limit-only fixture."), pytest.raises(UsageLimitExceeded, match="request_limit"):
        ask.answer_run(agent, ctx, "Synthetic repeated tool request")
    assert len(seen) == 20
    assert all(s["timeout"] == 2 and s["max_tokens"] == 123 for s in seen)
    # FunctionModel's default token estimator omits schemas/instructions. A tiny
    # subclass reports provider-style usage instead, still without network access.
    class ReportingModel(FunctionModel):
        @property
        def system(self):
            return "synthetic-provider"
    def cut(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})],
                             usage=RequestUsage(input_tokens=10, output_tokens=10))
    with pytest.raises(ask.QuestionRunError, match="truncation"):
        ask.answer_run(ask.make_agent(ReportingModel(cut)), ctx, "Synthetic words " * 1000)


def test_explicit_comparison_cannot_mix_result_conditions(ctx):
    for i, perturbation in [(1, None), (2, "urn:changed-view")]:
        ctx.lake.con.execute("INSERT INTO results (iri, type, task, benchmark, suite, embodiment, trials, trials_reported, metric, perturbation, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [f"urn:compare:{i}", RESULT, "urn:task", "urn:bench", "urn:suite", "urn:robot", 10, True,
                              "success percent", perturbation, json.dumps([{"quote": "Synthetic result."}])])
    payload = {"answerable": True, "claims": [{"text": "The first model outperforms the second.",
               "kind": "comparison", "object": "urn:compare:1", "evidence": [0],
               "supports": [{"object": "urn:compare:2", "evidence": [0]}]}]}
    with pytest.raises(UnexpectedModelBehavior):
        ask.answer_run(ask.make_agent(retrieved_script(payload), retries=0), ctx, "Compare synthetic results")
