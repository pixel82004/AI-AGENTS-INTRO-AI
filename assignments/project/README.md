# Physical AI kDB — Submission 1 - I screwed this up

Ethan Bunagan (`pixel82004`). This is an honest partial Submission 1 baseline, **not full-course completion**. This README overrides historical claims in IMPLEMENTATION.md.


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


## Remaining work

Incomplete corpus/fact-kind coverage; semantic review; broader grading-server/hidden-question acceptance; uncut multi-paper answer/refusal/highlight/save/check/history video; verified submission links/access; and separately scoped held-out incremental update/report remain outstanding. This publication preserves a usable partial fallback, not completed coursework.
