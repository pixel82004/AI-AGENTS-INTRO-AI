# Physical AI kDB — Submission 1 partial fallback

Ethan Bunagan (`pixel82004`). This is an honest partial Submission 1 baseline, **not full-course completion**. This README overrides historical claims in IMPLEMENTATION.md.

## Artifacts

- Lake export / fallback folder: https://drive.google.com/drive/folders/1aATmc9c06Rm_v2D6xcOE_RanecL9O674
- Uncut demonstration video: **PENDING**; no video link available.
- Matching bundle: `kdb/` here; use with the frozen snapshot-49 export.
- Export folder: `ethan-bunagan-49`; official manifest SHA-256: `02016b4097f14cddd4efaf8554764052bdd4b10d8605274fede5997889d75ab1`.
- Ready local artifact: `C:/Users/clane/Documents/Hermes/physical-ai-kdb/setup/submission-first-ten-20261206/export/ethan-bunagan-49/`, accompanied by sibling `kdb/`. This is a local provenance path, not a download link. Drive upload/access is verified separately; a folder URL alone does not certify upload or staff access.

The commit containing this README binds the code and bundle inventory in `submission/SUBMISSION1-MANIFEST.json` to that immutable export. No lake, actual runtime configuration, credentials, model weights, private histories or raw transcripts are stored in Git.

## Actual coverage and limitations

Snapshot 49 contains **7 papers and 17 models**, 46 action-log rows and 17 media entries. The other six instance tables (datasets, trained_on, results, contested, analyses, computations) have **zero rows**. First ten attempted papers: **7 partial, 3 failed, 0 complete**. Initial 30-paper coverage and dataset/training/result coverage remain missing. No corpus paper is certified complete.

The matching bundle preserves all **31 original assigned PDFs**, ontology and generated annotations. Supplied held-out original/seed material is present, but Submission 1 instance evidence has **zero holdout citations**. PDF presence is not ingestion. This baseline makes **no Submission 2 success claim**.

Saved export verification exercised real application export, official fresh restore and independent reopening. Supplied validation/grounding returned **0 errors and 0 warnings**. All 18 manifest-listed export files, 163 bundle files and 17 media payloads matched. These are mechanical/provenance checks, not proof of semantic entailment, full coverage or hidden-question acceptance.

Saved post-QA focused evidence records **66 tests, 0 failures/errors/skips**. A bounded actual isolated answer/refusal pair passed: supported answer with citation/display/save/readback/history/checks; missing-information refusal recovered one formatting failure within unchanged retries. This does not establish universal reliability, native-plus-tools acceptance, multi-paper grading acceptance or the uncut recording. No fresh complete-suite pass is claimed for publication. The QA saved Analysis is in its isolated restore, not this export.

## Install

Use Python 3.11+ (exercised with 3.13) and uv. From this directory:

```powershell
uv sync --locked --group dev
Copy-Item kdb.toml.example kdb.toml
uv run kdb --help
uv run pytest
```

`pyproject.toml` and `uv.lock` carry actual dependencies and pinned course Git tags. `kdb.toml.example` is an example, **not the tested runtime provider configuration**. Explicitly set your server URL, supported model, context/reasoning options and environment-variable key reference. Never put keys in TOML or Git. No model/server is shipped; example model settings are not hardware compatibility claims. These commands are instructions, not publication-time execution results.

## Restore before use

Download the complete `ethan-bunagan-49` directory from Drive, including its official manifest and catalog/data/media. Choose a **new absent writable destination**, never the frozen backup. From this directory, with the download at `downloads/ethan-bunagan-49`:

```powershell
uv run python -c "from pathlib import Path; from kdb_tools.export import restore; restore(Path('downloads/ethan-bunagan-49'), Path('working-restore'))"
uv run kdb --config working-restore/kdb.toml --kdb kdb history
uv run okf-validate kdb --lake-config working-restore/kdb.toml
uv run okf-ground kdb --lake-config working-restore/kdb.toml
```

Use the generated public kdb.toml through the normal loader, not the restore API's mixed-separator Windows return object. Add model settings to the **working restore's** config before inference. Pass explicit config and bundle paths. `ask --show --save` writes to the working lake. Keep private generated answers/history/previews out of Git.

The Windows application export adapter (`kdbagent.exporting`) uses DuckDB logical catalog copy with the official manifest format. Installed dependencies are unchanged; the direct upstream `okf-export` raw-open-catalog Windows limitation is not claimed fixed.

## Remaining work

Incomplete corpus/fact-kind coverage; semantic review; broader grading-server/hidden-question acceptance; uncut multi-paper answer/refusal/highlight/save/check/history video; verified submission links/access; and separately scoped held-out incremental update/report remain outstanding. This publication preserves a usable partial fallback, not completed coursework.
