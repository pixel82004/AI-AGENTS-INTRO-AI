"""Fictional operational diagnostics; never retain exception/provider bodies."""
import asyncio
import json
from types import SimpleNamespace
import pytest
from kdbagent import ask


def test_pre_budget_reason_and_numbers(monkeypatch):
    monkeypatch.setattr(ask, '_request_estimate', lambda request: 1600)
    with pytest.raises(ask.QuestionRunError) as caught:
        asyncio.run(ask._RequestBudget().before_model_request(
            SimpleNamespace(deps=SimpleNamespace(question_context=2048)), object()))
    assert caught.value.diagnostic == {'reason': 'pre_context_budget',
        'estimated_tokens': 1600, 'context_tokens': 2048, 'threshold_tokens': 1536}


def test_unknown_exception_content_is_not_diagnostic():
    error = ask.QuestionRunError('SECRET fictional provider body')
    safe = ask.failure_metadata(error)
    assert safe['reason'] == 'run_failed'
    assert 'SECRET' not in json.dumps(safe)
    assert set(safe) == {'reason', 'frames'}
    assert safe['frames'] == []
