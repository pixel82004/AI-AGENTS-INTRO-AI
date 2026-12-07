"""Ingestion CLI compatibility and bounded options, offline only."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from fpdf import FPDF
from kdb_tools import config
from kdbagent import cli, ingest
from test_starter import ctx, initialized, paper, project, scripted


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from pydantic_ai import models
    monkeypatch.setattr(models, 'ALLOW_MODEL_REQUESTS', False)


def test_cli_passes_explicit_options_to_real_ingestion(initialized, monkeypatch, capsys):
    pdf = initialized / 'kdb/papers/9901.00008.pdf'
    doc = FPDF(unit='pt', format='letter')
    doc.set_title('Fictional CLI options')
    doc.set_subject('arXiv:9901.00008v1')
    for n in range(4):
        doc.add_page()
        doc.set_font('Helvetica', size=10)
        doc.text(60, 90, f'Fictional CLI page {n + 1}.')
    doc.output(str(pdf))
    original = ingest.ingest
    calls = []
    model_calls = []
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    def respond(messages, info):
        model_calls.append(info.model_settings)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'facts': []})])
    monkeypatch.setattr(config, 'model_from', lambda cfg: FunctionModel(respond))
    def observed(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(ingest, 'ingest', observed)
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'ingest', str(pdf),
                     '--origin', 'fictional:options', '--pages-per-chunk', '1',
                     '--request-output-tokens', '8192', '--cumulative-output-tokens', '24576',
                     '--timeout-seconds', '180']) == 0
    assert calls == [{'origin': 'fictional:options', 'pages_per_chunk': 1,
                      'request_output_tokens': 8192, 'cumulative_output_tokens': 24576,
                      'timeout_seconds': 180}]
    assert len(model_calls) == 4
    assert all(c['max_tokens'] == 8192 and c['timeout'] == 180 for c in model_calls)
    assert '0 facts, 1 rows written' in capsys.readouterr().out


def test_cli_without_options_still_calls_the_legacy_ingest_signature(initialized, paper, monkeypatch):
    monkeypatch.setattr(config, 'model_from', lambda cfg: scripted({'facts': []})[0])
    calls = []
    def legacy(ctx, pdf, agent, context, pages_per_chunk=3, origin=None):
        calls.append((pdf, pages_per_chunk, origin))
        return SimpleNamespace(facts=[], rows=[], checked=SimpleNamespace(errors=[], warnings=[]))
    monkeypatch.setattr(ingest, 'ingest', legacy)
    assert cli.main(['--config', str(initialized / 'kdb.toml'), 'ingest', str(paper)]) == 0
    assert calls == [(paper, 3, None)]
    # Older callers can also construct _ingest's namespace without new attributes.
    assert cli._ingest(initialized / 'kdb.toml', initialized / 'kdb',
                       SimpleNamespace(pdf=paper, origin=None)) == 0


@pytest.mark.parametrize('flag, bad', [
    ('--pages-per-chunk', '0'), ('--pages-per-chunk', '101'),
    ('--request-output-tokens', '32769'), ('--cumulative-output-tokens', '262145'),
    ('--timeout-seconds', '601'), ('--timeout-seconds', '1.5'),
    ('--request-output-tokens', 'False'),
])
def test_cli_rejects_invalid_options_before_config_lookup(monkeypatch, capsys, flag, bad):
    def forbidden():
        raise AssertionError('invalid arguments must not discover/open the database')
    monkeypatch.setattr(cli.KL, 'find_config', forbidden)
    with pytest.raises(SystemExit) as error:
        cli.main(['ingest', 'fictional.pdf', flag, bad])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert flag in message and 'integer in' in message


def test_ingest_help_describes_the_new_flags(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(['ingest', '--help'])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ['--pages-per-chunk', '--request-output-tokens', '--cumulative-output-tokens', '--timeout-seconds']:
        assert flag in help_text
