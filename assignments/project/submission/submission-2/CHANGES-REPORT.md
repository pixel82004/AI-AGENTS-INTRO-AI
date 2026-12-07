Submission 2: FAILED ingestion attempt - not a successful Submission 2

Program-produced changes and findings report

Baseline: published commit cba3cbd997689789073df6ca694da86c43041c8d

Official restore snapshot 59 -> independently reopened snapshot 60.

Exact attached PDF: 2510.13626v3; 32 pages; SHA-256 661de08e0ed1bb4bb4774177cac9fafa94f06b5385fa2f4107a1927b9a4aada7.

Actual persisted changes

papers: +0 added, 0 changed, 0 removed; 7 prior rows unchanged.

models: +0 added, 0 changed, 0 removed; 17 prior rows unchanged.

datasets: +0 added, 0 changed, 0 removed; 0 prior rows unchanged.

trained_on: +0 added, 0 changed, 0 removed; 0 prior rows unchanged.

results: +0 added, 0 changed, 0 removed; 0 prior rows unchanged.

contested: +0 added, 0 changed, 0 removed; 0 prior rows unchanged.

analyses: +0 added, 0 changed, 0 removed; 10 prior rows unchanged.

computations: +0 added, 0 changed, 0 removed; 0 prior rows unchanged.

Target paper rows: 0. Operational registration only: action delta 1, media delta 1.

Bundle-file changes: {"added": 0, "changed": 0, "removed": 0}.

Coverage, failures and limits

Coverage: {"accepted_facts": 0, "deferred": 16, "extracted_facts": 14, "failed": 13, "running": 0, "total_pages": 32, "unattempted": 0, "validated": 3}.

Page failure categories: {"IngestBudgetError": 3, "ModelAPIError": 6, "RunTimedOut": 3, "UnexpectedModelBehavior": 1}. Saved SDK request counter: 8; failed or cancelled provider requests may lack completed token usage.

Existing configuration and guards retained: loopback Ollama qwen3.5:4b-q4_K_M, context 32768, native extraction, 900-second paper scheduling budget, <=90-second page run, <=75-second API request, 4096 output-token request cap, original evidence/identity/writer validation. No production code, model or inference mode changed.

Verification and interpretation

Independent-reopen checks: {"check_errors": 0, "grounding": {"errors": 0, "warnings": 0}, "validation": {"errors": 0, "warnings": 0}}.

Protected baselines and interrupted runs unchanged: True; unrelated instance rows unchanged: True.

No model-derived instance update was persisted. Media/action registration is not knowledge ingestion. No research finding or contradiction is inferred from failed extraction, and no unchanged database is presented as a successful Submission 2. No Submission 2 export was created; any published failed-attempt status report is not a completed ingestion.

The prior interrupted December 6 attempt remains untouched. This report contains operational findings only, not an independent analysis of the assigned paper. The full page ledger, sanitized exception chains and private program output are retained locally.

Retained-output root audit (no new inference)

The metadata title is present (74 characters); zero title-selection calls were expected. Original registration identity/version matched. Revalidated payload checksums and original evidence checks passed for pages 8, 13 and 14, but none of the 14 retained facts passed the unchanged writer preflight.

All 10 model facts have canonical names absent from their own exact evidence, with no aliases involved. Both dataset facts lack collection-method terms. Both result facts lack required numerical/condition fields and fail the existing reported-trials policy. No title/name/field was filled, no rejected payload was rewritten, and no guard was weakened. There is no safe cached write to recover.

The 13 failed pages comprise API/page timeouts, existing context-budget rejection and one structured-output failure. A tiny fictional native-output probe passed, but it did not establish realistic extraction capacity. Remedy would require separately tested extraction-boundary work, not another blind replay.
