# Submission 2 — FAILED ATTEMPT STATUS ONLY

**This is not a successful Submission 2. No new knowledge rows were persisted.** The original Submission 1 remains unchanged in [`../submission-1/`](../submission-1/), at baseline commit `cba3cbd997689789073df6ca694da86c43041c8d`.

The authorized attached `2510.13626v3.pdf` was passed through the user's existing local ingestion program in a **new official restore of snapshot 59**. SHA-256: `661de08e0ed1bb4bb4774177cac9fafa94f06b5385fa2f4107a1927b9a4aada7`; 32 pages. No production-code, model, timeout, inference-mode, evidence-validator or writer changes were made.

## Actual outcome

- Snapshot 59 -> 60: **only +1 media registration and +1 action-log row**.
- **Zero target-paper rows; zero accepted facts; zero written instance rows.** All prior instance-row digests and bundle-file hashes unchanged.
- 3 pages validated, 13 failed, 16 deferred under the existing paper budget. The 900-second inference-scheduling bound plus synchronous preparation/finalization took 932.392 seconds in the controller; this is not advertised as a hard 900-second end-to-end cap.
- 14 facts extracted, all rejected by the unchanged writer/controller. Saved SDK counter: 8 requests, 69,209 input tokens and 8,433 output tokens; timeout/cancelled work may not have complete usage.
- Independent reopen: ingest checks/validation/grounding all **zero errors**, supplied validation/grounding also **zero warnings**. The official snapshot diff has zero errors and one warning; clean checks do not establish successful ingestion.
- Protected Submission 1, original lake/bundle, prior interrupted Submission 2 and unrelated batch ledgers remain unchanged.

## Concrete cause; no safe cached recovery

The metadata title was already present; zero title-selection requests were expected, not a missing-title prerequisite. Retained outputs were checksum-verified and revalidated through original evidence guards. However:

- All **10 model facts** name canonical entities absent from their own evidence. There are no aliases to remove; manufacturing or replacing the names would be an unsupported repair.
- Both dataset facts lack required collection-method terms.
- Both result facts lack mandatory numerical/condition fields and fail the existing reported-trials policy.

Thus **zero retained facts pass the original full writer preflight**. A fictional writer-boundary regression reproduced strict rejection of absent names/aliases without changing validators. Failed pages were classified as API/page timeouts, existing context-budget rejection and one structured-output failure. No repeated blind ingestion or fabricated fallback was attempted. Additional extraction-boundary work requires fictional-first verification and another bounded authorized run; it is not represented as done here.

## Files

- [`CHANGES-REPORT.pdf`](CHANGES-REPORT.pdf): **one-page** program-produced changes/findings report, within the two-page limit. It reports operational findings, not invented research conclusions.
- `ATTEMPT-STATUS.json`: actual finalized counters, before/after row diff, coverage and check status.
- `ROOT-CAUSE-AUDIT.json`, `BINDING-AUDIT.json`: no-model, read-only structural and original-writer checks; no paper claims or quotes.
- `PAGE-DIAGNOSTICS.json`: sanitized page status/counters and exception type/frame metadata only.
- `ARTIFACT-MANIFEST.json`: exact payload byte lengths, SHA-256 and Git blob IDs.

The original failed page ledger, model-produced payloads, private logs and exact source fingerprint remain local under `C:/Users/clane/Documents/AI project/setup/submission2-current-20261207/`. They were not restamped, rewritten or promoted.

**No new lake export/restore artifact is claimed or uploaded for this failed attempt.** The verified Submission 1 export remains available separately. No unchanged lake is published here as a completed incremental result. Drive upload was not retried and no sharing permissions were changed. Video content/compliance and the remaining assignment rubric are not certified by this report.
