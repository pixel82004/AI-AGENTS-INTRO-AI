# Submission 1 — current partial cKB snapshot

This is the current functioning `ask` demo state, frozen **before any ingest-last ingestion**. It is not the original interrupted batch lake, and is not a 30-paper-complete submission. Existing `../SUBMISSION1.json` is preserved historical material; this directory is the newer complete code/bundle/export package.

## Exact source and snapshot

Source config: `C:/Users/clane/Documents/AI project/setup/qa-refusal-live/run/kdb.toml`; matching bundle: sibling `kdb/`. This is the target configured by the user's `setup/ask.ps1` shortcut. Team: `ethan-bunagan`. Snapshot: **59**. The matching implementation is copied from the dirty, tested working tree, not merely its older HEAD. `ARTIFACT-MANIFEST.json` binds the exact published code, bundle and export bytes to this repository commit; the old source HEAD in verification is provenance only.

| Table | Persisted rows |
|---|---:|
| papers | 7 |
| models | 17 |
| datasets | 0 |
| trained_on | 0 |
| results | 0 |
| contested | 0 |
| analyses | 10 |
| computations | 0 |

There are 17 registered media objects and 56 action-log rows. Corpus extraction remains partial, not seven complete-paper analyses. Earlier processing had failed/deferred pages. Some existing model records are semantically questionable (including a generic training-hyperparameters record); they are preserved honestly, not silently repaired. Mechanical validation and literal grounding do not establish entity classification, entailment or complete coverage. Saved Analysis rows are part of the current authorized cKB state; private standalone QA prompts/output logs and SQLite history are not packaged.

## Contents and verification

- `code/`: current Python implementation, fictional regression tests, `pyproject.toml`, `uv.lock` and implementation documentation. No venv, local model, credentials or standalone private QA artifacts.
- `kdb/`: exact matching bundle, including source/seed PDFs and ontology. The held-out PDF's presence as supplied seed media is **not** ingestion.
- `lake-export/`: byte chunks of one official-format ZIP; no lake content has been omitted. Export manifest/catalog/data/media stay inside the ZIP.
- `verification.json`: counts, row/schema digests, source/restore equality, held-out audit and supplied checker results.
- `ARTIFACT-MANIFEST.json`: exact relative paths, byte lengths, SHA-256 and Git blob IDs (excludes itself).

Fresh official restore (`kdb_tools.export.restore`) independently reopened through its generated public `kdb.toml` matched every instance table, system table, snapshot and media byte/length. Supplied validation: **0 errors / 0 warnings**. Grounding: **80 checked, 0 errors / 0 warnings**. All **34 instance evidence references** were audited against the ingest-last PDF hash: **zero matches**. Ontology seed citations are allowed and retained. No paper analysis or model call was performed during packaging. Fresh fictional export/refusal focused regressions: **10 passed**, with one dependency deprecation warning; this is not a fresh full-suite pass.

The app-side Windows exporter uses logical DuckDB catalog copy and retains the official manifest/hash/restore format; the installed upstream dependency is not patched. Full frozen source, raw dirty diff and backup audits are retained locally outside the published tree. Original bundle/lake, frozen first-ten submission and interrupted ledgers were hash-verified unchanged. Source logical state and noncatalog bytes remained unchanged; see verification for catalog byte status.

## Reassemble and restore (PowerShell)

From this directory, concatenate the numbered parts as binary bytes:

```powershell
$zip = [IO.File]::Create((Join-Path $PWD 'lake-export.zip'))
try {
  Get-ChildItem .\lake-export\lake-export.zip.part* | Sort-Object Name | ForEach-Object {
    $part = [IO.File]::OpenRead($_.FullName)
    try { $part.CopyTo($zip) } finally { $part.Dispose() }
  }
} finally { $zip.Dispose() }
Get-FileHash .\lake-export.zip -Algorithm SHA256
Expand-Archive .\lake-export.zip .\unpacked-export
```

Compare the ZIP hash/size with `verification.json`. Install the locked project dependencies using `uv sync --locked` in `code/` with compatible Python. The actual verified restore API is:

```python
from pathlib import Path
from kdb_tools.export import restore
restore(Path('unpacked-export/ethan-bunagan-59'), Path('restored'))
```

Copy `kdb/` next to the restored config (not into an immutable baseline). The restore-generated config is the authoritative lake path configuration; copy only the model settings from `kdb.toml.example` if local QA is desired. The example requires an independently available Ollama model and contains no credential. Run `python -m kdbagent.cli --help` in `code/` for the supported options. No model runtime or virtual environment is bundled.

## Remaining assignment deliverables

This publication does not claim full rubric compliance: most corpus coverage, datasets/training links/numerical results and semantic review remain incomplete. The authorized Drive folder is `1aATmc9c06Rm_v2D6xcOE_RanecL9O674`. Drive upload is **pending**: the authenticated desktop folder was reached, but file selection was blocked because this delegated turn has no interactive approval channel. No Drive upload success is claimed. A pre-existing `ProjectVideo.mp4` was visible in that folder; its content and uncut rubric compliance have not been independently verified, and a submission README video link is still outstanding. No sharing permission is changed. Submission 2 and its <=2-page changes/findings report require the separate ingest-last run; no such ingestion has occurred in this package.
