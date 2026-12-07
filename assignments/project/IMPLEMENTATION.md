# Implemented agent — Parts 2–5

**Status:** requested functionality is implemented and verified offline: **94 passed, 1 inherited Windows export failure, 0 skipped**. Independent re-review of the four ingestion fixes passed with no remaining confirmed security/logic findings in that review. Read `../setup/parts2-5-combined.json` and `parts2-5-review-round-2.json` for evidence. This is **not submission-ready**: live-model compatibility, real-paper extraction quality and full-library coverage still need testing.

## What changed

| Files | Responsibility |
|---|---|
| `kdbagent/ingest.py` | Typed extraction, document identity, chunk processing, registered input and checks |
| `ingest_prompt.py` | Relevant ontology/entity vocabulary and positioned numeric words |
| `ingest_evidence.py` | Exact quote location, disambiguation, stable keys, merged highlights/evidence |
| `ingest_budget.py` | Per-request limits including tool results/retries, usage-gap detection and safe operational failures |
| `ingest_rows.py` | Entity deduplication, training/results records, ontology mapping, incremental logged actions and disputes |
| `ask.py`, `retrieval.py` | Read-only bounded retrieval, citation/refusal checks, comparison conditions, request budgets |
| `citations.py` | Primary and extra supporting citations resolved to original stored evidence |
| `history.py` | SQLite questions, answers, sources, conversation, usage and version provenance |
| `display.py` | Highlighted-region PNGs; optional iTerm2/Kitty inline display |
| `analyses.py` | Validate and ground a proposed saved analysis in a disposable staging lake before committing |
| `cli.py` | Connects all commands, filters, outputs and safe operational-error reporting |

The supplied dependency versions, ontology, and original PDF bytes were not changed. Some original starter tests that expected `NotImplementedError` now test working behavior; the model-error test now patches the full-run boundary. The course checks and export test were not weakened or skipped.

## How one fact moves through the code

`ingest` asks your own model for typed facts with exact evidence. The deterministic writer locates the evidence, resolves names and ontology terms, merges existing entities, preserves earlier evidence/aliases, and submits changed rows through course actions. Its annotated copies are registered. Mechanical validation and grounding inspect the resulting records.

`ask` retrieves records, returns typed claims and extra cross-paper premises, validates their references, and resolves the stored source text before closing the lake. The full run—not just the answer—is available for history. Example from the actual CLI:

```python
result = ask.answer_run(agent, ctx, args.question, context=cfg.context)
answer = result.output
refs = resolve(ctx, answer)
```

The installed Pydantic AI exposes `result.usage` as a property. The CLI retains compatibility with callable usage adapters used by older test code. All primary and `supports` references are retained for rendering, history and saving.

## Offline verification — no API key required

From PowerShell:

```powershell
cd C:\Users\clane\Documents\Hermes\physical-ai-kdb
.\run.cmd python ..\setup\run_implementation_tests.py
```

For a standalone working demonstration without a model key:

```powershell
.\run.cmd python ..\setup\demo_features.py
```

It creates a fresh fictional project under `setup/feature-demo-*`, runs the actual CLI through ingestion, cited answer, highlighted PNG, validated save, refusal and paper-filtered history, and saves a transcript. Latest output paths are in `setup/feature-demo-latest.json`. It does not touch your assigned-paper lake.

This explicitly disables real model requests. Tests generate fictional PDFs and temporary lakes under the Hermes scratch folder; they do not use your assigned PDFs or production lake. Reports are `setup/parts2-5-combined.{log,xml,json}`. The current full run still fails the inherited Windows catalog-export test; a nonzero exit is not a claim that everything passed.

Individual suites:

```powershell
.\run.cmd pytest tests/test_ingest_pipeline.py tests/test_incremental_pipeline.py -q
.\run.cmd pytest tests/test_question_agent.py tests/test_cli_features.py -q
.\run.cmd python ..\setup\learning\run_checks.py
```

The earlier six-test citation exercise now passes; its empty-positive-answer rule is implemented.

## Live connection is a separate gate

```powershell
.\run.cmd python ..\setup\check_connection.py
```

The process running it must have `OPENROUTER_API_KEY`. Use the private local prompt described in `../setup/PART-1-STATUS.md`; never paste the key into chat, commands as a literal, or source files. That checker sends synthetic setup messages only. Its report must say `live_checks_passed` before treating connection/tool compatibility as verified. The initial real-key checks were blocked.

## First real paper — run only after connection succeeds

```powershell
.\run.cmd kdb ingest kdb/papers/2406.09246.pdf
.\run.cmd okf-validate kdb
.\run.cmd okf-ground kdb
```

This invokes **your own program** to read the paper. Review its output and evidence manually before proceeding to more papers. A zero-error grounding report proves location/highlight validity, not semantic support or completeness of extraction. Do not start by batch-ingesting the full library.

Do not ingest `2510.13626.pdf` (LIBERO-Plus) before Submission 2.

## Question and evidence commands

After useful records exist:

```powershell
.\run.cmd kdb ask "Which models were trained on the same datasets?"
.\run.cmd kdb ask "Which models were trained on the same datasets?" --show
.\run.cmd kdb ask "Which models were trained on the same datasets?" --save
.\run.cmd kdb history
.\run.cmd kdb history --paper 2406.09246
.\run.cmd kdb history --limit 10 --offset 10
```

These are usage examples, not claimed answers about the library. PNGs default to `agent/evidence/<history-id>/`; `--out` chooses another directory. `--json` on ask/history provides machine-readable output. History is in `agent/history.sqlite`, outside the kDB; it and evidence previews are ignored by Git.

A refused answer is not saved as an analysis. A failed grounding check leaves the real analysis table/snapshot unchanged. A successful save records the answer's **pre-save** lake snapshot in history.

## Incremental verification

Synthetic tests cover second-paper additions, unchanged unrelated rows/pages, merged aliases/evidence, repeat-ingestion no-ops and course snapshot-diff action provenance.

The full-library 29→30 held-out-paper experiment remains for your real build. Record actual commits and snapshot integers, and avoid `ask --save` between the two measurements. Then use:

```powershell
.\run.cmd okf-diff kdb --lake-config kdb.toml --snapshots BEFORE AFTER
.\run.cmd okf-diff kdb --git BASE_COMMIT NEW_COMMIT
```

Replace uppercase placeholders with your recorded values. No real assigned-paper ingestion was run while implementing these features.

## Limits and remaining work

- Extraction is deliberately conservative: uncertain/noncontiguous table associations, ungrounded names or unknown ontology terms are rejected, not guessed. Expect model/paper-specific tuning after a real one-paper trial.
- Spatial numeric evidence uses `table_cell.row_label`, `table_cell.column_header`, and `table_cell.table_bbox`, with the primary exact numeric quote and bbox. Anchors must occupy the same detected ruled table, the same row/column as the value, and are independently cited/highlighted. Borderless or ambiguous tables remain rejected unless ordinary exact prose provides the required evidence; cross-column concatenation is never treated as a prose sentence.
- Another PDF hash/version for an already-known arXiv ID is rejected rather than replacing the original mapping and breaking old citations. Version replacement requires a separate explicit policy, not a silent upsert.
- No OCR or automatic ontology extension is implemented. Use the supplied cited ontology-extension workflow when needed.
- Paper metadata and extracted identity must be checked during the first real-paper trial. If title/identity cannot be recovered, the writer does not invent a Paper record; verify paper-record coverage rather than treating a media registration or fact count as proof that the entire paper was captured.
- The writer does not execute model-generated calculations. Any derived number requires a separately implemented, reproducible computation record; the question agent is instructed not to invent one.
- Chunking is fixed-size and oversized requests fail; adaptive shrinking is not implemented. Both extraction and asking guard full requests, including tools/retries, and check suspicious provider usage gaps. Extraction is bounded per chunk at 12 requests, 24 tool calls, 8192 cumulative output tokens and 120 seconds; response output is capped at min(2048, context/4). Budget/truncation checks remain conservative estimates, not provider-tokenizer guarantees.
- Mechanical reference validation cannot prove claim/evidence entailment. Inspect representative results, tables, aliases, trial reporting and disagreements yourself.
- The inherited Windows export/restore failure is unresolved. Submission readiness requires a verified supported export and restore, not a manual directory copy.
- Your real lake remains at its initial empty-instance state. Building the 30-paper database, the official incremental update, submission exports/report and demo remain pending.
- Code is local and uncommitted; no GitHub remote/push was added. Review the working code and approve publication separately.
