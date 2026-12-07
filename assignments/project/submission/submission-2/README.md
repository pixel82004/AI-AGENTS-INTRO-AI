# Submission 2 - populated PARTIAL update (snapshot 63)

**Current result: verified persisted partial update, NOT a completed paper/corpus.**
This supersedes the failed-status landing page; the previous failed attempt remains byte-for-byte under `historical/failed-attempt-da6c6577/` and in Git history. Submission 1 is unchanged.

## Actual result
- Official snapshot **59 -> 63**: **+1 paper, +8 models**; no other instance-row changes/removals. Totals: **8 papers, 25 models, 10 analyses**; 0 datasets/training links/results/contested/computations.
- **5 source batches processed, 9 failed, 115 deferred; all 32 pages partial; complete=false.** Page-payload validation is NOT complete-paper coverage.
- Validation/grounding: **0 errors, 0 warnings**; official diff: 0 errors and 11 `diff.row-added` warnings (8 models, 1 paper, 2 media). No uncredited changes. Semantic classification, aliases and entailment remain pending.
- Supplied program extraction/validation produced these operational counts. The publishing assistant did not independently analyze the paper or invent research findings/contradictions.

## Contents and alignment
- `CHANGES-REPORT.pdf`: program-produced operational report within the **two-page** limit; editable text in `CHANGES-REPORT.md`.
- `code/agent/`: exact reviewed implementation, tests, dependency specification and `uv.lock`. `code/setup/`: exact recovery runner and supporting controllers. `SOURCE-CLOSURE.json` binds exact executed source and configuration bytes; `runtime/kdb.toml` is the exact credential-free loopback configuration. These bytes are aligned to **this Git commit**, not the older baseline commit.
- `lake-parts/` and `LAKE-PARTS-MANIFEST.json`: complete original verified ZIP as ordered 90,000,000-byte maximum binary parts. **No LFS pointers; no omitted parquet or media.** Whole ZIP: 757,284,717 bytes; SHA-256 `02ce8588c439fa13e32031f5a55e17bfddecb6c02b075d5692e22a5c1c3b00d6`; 188 files.
- ZIP contains official `export/ethan-bunagan-63/` (catalog, parquet, media, official manifest), matching full `kdb/` ontology/PDF bundle, README and operational audits. It contains no executable code or weights. `LAKE-ARCHIVE-CONTENTS.json` lists every file/hash. The same ZIP bytes are the Drive-ready **lake-and-bundle** archive (not a code upload).
- `evidence/`: safe operational verification/counts. Earlier audit/review files retain their original local-review/not-yet-published wording as historical provenance; **this commit and the top-level manifest establish publication alignment**, not a restamped ingestion audit.
- `ARTIFACT-MANIFEST.json`: every payload file's byte length, SHA-256 and Git blob ID (excluding this self-referential manifest). Credentials, virtualenvs, model weights, private extraction/tool logs and local QA history files are excluded. Existing saved Analysis rows remain part of the official lake.

## Reassemble and restore (no inference)
From this folder with Python 3.13:
```powershell
python reassemble_lake.py
python -m zipfile -e submission2-populated-partial-snapshot63.zip restored-package
```
The script verifies EVERY part, whole-archive size/hash, all ZIP CRCs and the 188-file member count before publishing its output; it refuses overwrite. Use `python reassemble_lake.py <new-output.zip>` for another output path. All nine parts are required in manifest order.

Install the pinned project dependencies in `code/agent` using Python 3.13 and `uv sync --locked` (a model server is unnecessary for restore/checks). Official restoration with that environment:
```powershell
python -c "from kdb_tools.export import restore; restore('restored-package/export/ethan-bunagan-63', 'fresh-lake')"
```
Use the generated `fresh-lake/kdb.toml` and `restored-package/kdb` through the project CLI; do not copy over an existing lake. Restore was already independently verified before publication. Read the CLI help for check/validate/ground command syntax; never ingest or `ask --save` against this frozen artifact.

## Executable recovery scope
`code/setup/run_submission2_recovery.py` is the EXACT executed provenance-bound runner, not a portable one-click launcher. It deliberately retains canonical Windows paths and requires a fresh official snapshot-59 baseline, original exact PDF, readiness/pilot evidence and protected-source inventories. The other exact controllers/dependencies are included. To reproduce inference elsewhere, configure paths explicitly in a separate working copy, satisfy those original safety prerequisites, and use a NEW output/lake; do not erase original outputs or weaken checks. Model generation is nondeterministic. The safe archive restoration above reproduces the submitted persisted state without inference.

## Remaining gaps
No complete-paper, alias, model-semantic, dataset/training/result, video-compliance or full-rubric claim is made. Focused final regressions: 191 passed, not a full-project pass. GitHub and Drive delivery are separate: a Git commit alone does not prove Drive upload, access or sharing. Original lake/source, prior attempts and interrupted ledgers are preserved.
