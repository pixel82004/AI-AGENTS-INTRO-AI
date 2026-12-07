"""Bound every extraction request, including tool results and validation retries."""
import json
from dataclasses import asdict

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessagesTypeAdapter


class IngestBudgetError(ValueError):
    """Operational extraction failure; never treat this as an empty paper."""


def request_estimate(request_context):
    messages = ModelMessagesTypeAdapter.dump_json(request_context.messages)
    params = json.dumps(asdict(request_context.model_request_parameters), default=str, ensure_ascii=False)
    settings = json.dumps(request_context.model_settings or {}, default=str)
    return (len(messages) + len(params.encode('utf-8')) + len(settings.encode('utf-8')) + 2) // 3


class RequestBudget(AbstractCapability):
    async def before_model_request(self, ctx, request_context):
        context = ctx.deps.ingest_context
        estimate = request_estimate(request_context)
        if estimate > context * 3 // 4:
            raise IngestBudgetError(f'Ingestion request budget exceeded: estimated {estimate} tokens for {context}-token context')
        return request_context

    async def after_model_request(self, ctx, *, request_context, response):
        estimate = request_estimate(request_context)
        reported = response.usage.input_tokens
        # Synthetic models do not count tool/output schemas or instructions.
        if request_context.model.system not in {'function', 'test'} and estimate >= 4096 and reported < estimate * 0.35:
            raise IngestBudgetError(f'Possible ingestion context truncation: estimated {estimate} input tokens but provider reported {reported}')
        return response
