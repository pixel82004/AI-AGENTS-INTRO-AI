"""Safe SDK failure categories with fictional sensitive payloads."""
import json
from pydantic import BaseModel, ValidationError
from pydantic_ai.exceptions import UnexpectedModelBehavior, ModelRetry
from kdbagent.ask import failure_metadata


def test_output_retry_category_preserves_only_validation_codes():
    class Payload(BaseModel):
        answerable: bool
    try:
        Payload.model_validate_json('SECRET provider invalid JSON')
    except ValidationError as cause:
        error = UnexpectedModelBehavior('Exceeded maximum output retries (2)')
        error.__cause__ = cause
    safe = failure_metadata(error)
    assert safe['sdk_failure'] == 'output_retries_exhausted'
    assert safe['validation_codes'] == ['json_invalid']
    assert 'SECRET' not in json.dumps(safe)


def test_tool_retry_and_unknown_payload_are_not_confused():
    error = UnexpectedModelBehavior("Tool 'SECRET' exceeded max retries count of 2. Consider raising the retry limit")
    error.__cause__ = ModelRetry('SECRET body')
    safe = failure_metadata(error)
    assert safe['sdk_failure'] == 'tool_retries_exhausted'
    assert safe['retry_cause'] == 'model_retry'
    assert 'SECRET' not in json.dumps(safe)
    unknown = failure_metadata(UnexpectedModelBehavior('SECRET arbitrary response'))
    assert unknown['sdk_failure'] == 'unexpected_model_behavior'
    assert 'SECRET' not in json.dumps(unknown)
