# Evaluation change log

Changes to the system after an evaluation run are recorded here, in the spirit of change
control (SOP-QA-003 section 6.5: AI model, prompt and index changes are controlled
changes). The frozen files (`acceptance_criteria.yaml` and the golden sets listed in
`frozen_sha256.txt`) are never edited after a run. Earlier run results are kept, not replaced.

## Run 1: QA pipeline v1 (prompt `ccc14b3cca`, index `a54229e41054`), 2026-12-04

Configurations: baseline (9B), small_model (4B), no_reranker, dense_only, on the main set
(36 answerable, 8 unanswerable). Baseline met every acceptance criterion.

Failure analysis of every imperfect item (results in `eval/runs/20261204T165337Z_*`):

| Item | Config | What happened | Root cause |
|---|---|---|---|
| QA-10 | baseline, 4B, dense_only | Correct answer withheld | Model attached the right quote to the wrong source id (S2 instead of S1); verification correctly rejected it |
| QA-09 | baseline | Correct answer, but its two "verified" citations were unrelated sections (change control 6.5, purpose 1) | The check only proved the quote exists, not that it supports the answer |
| QA-20 | baseline | Answer omitted the LOD range it had cited | One free-text answer with a separate citation list; no claim-level binding |
| QA-01 | no_reranker, dense_only | Answer said "48 hours" (correct) and added "reduced from 72 hours" from the revision history | Revision history is retrieved like a requirement; the frozen check forbids "72 hours" in the answer |
| several | small_model | Quote match 0.936 (FAIL): quotes cut mid-word, joined with "...", or merged with table pipes | 4B model copies text less faithfully; verification correctly rejected those quotes |

## Change 1: QA pipeline v2 (prompt `qa_v2-e8d546de76`)

| Change | Addresses |
|---|---|
| Output is a list of claims, each with its own citations | QA-09, QA-20 |
| Claim support check: every number in a claim must be in its verified quotes, and the cross-encoder must score claim vs. quotes >= 0.5 (its own decision point, not tuned) | QA-09 |
| A verbatim quote cited under the wrong id is moved to the one retrieved source that contains it, and marked `reattributed` | QA-10 |
| Quotes may use "..." only if every fragment matches verbatim, in order; table pipes are ignored | 4B quote failures |
| Revision-history sections are labelled as such in the prompt; claims resting only on them are dropped unless the question asks what changed or why | QA-01 |
| Audit entries also record Ollama version, model digest, chunk content hashes and thresholds | Plan item (traceability) |

Considered and rejected: a question-vs-claim relevance filter. Tested on QA-20, the
cross-encoder scored the relevant LOD claim (0.08) below the off-topic coating claim
(0.12), so such a filter would drop correct claims. Known limitation instead: an answer
may include an extra verified fact from a neighbouring section, shown with its own source.

### Independence of the re-test

The fixes were designed by looking at main-set failures, so main-set results after the
change are not independent evidence. A **holdout set** (`golden_sop_qa_holdout.jsonl`,
18 answerable including 1 version trap, 5 unanswerable) was written after run 1 and
before any v2 evaluation, grounded with `scripts/validate_golden.py`, and committed before
the v2 run. It was never used to tune anything. A 4-question smoke test touched HO-01 and
HN-01 only to check that the pipeline runs.

## Run 2: QA pipeline v2 (prompt `qa_v2-e8d546de76`, index `a54229e41054`), 2026-12-04

Runs: `eval/runs/20261204T185907Z_baseline`, `…183219Z_small_model`, `…184028Z_no_reranker`,
`…184904Z_dense_only`. Main = 44 questions (36 answerable), holdout = 23 (18 answerable).

| Config | Main | Holdout | Notes |
|---|---|---|---|
| baseline (9B) | all criteria PASS; facts 0.972; quote 0.983 | all PASS; facts 1.00; quote 1.00 | no false abstentions on either set |
| small_model (4B) | all PASS (quote 0.952, was 0.936 FAIL) | quote 0.903 **FAIL** | 4B still copies quotes less faithfully; rejected quotes never reach the user |
| no_reranker | all PASS (version trap 1.00, was 0.50) | all PASS | without the gate, the model itself abstained on all 13 unanswerable |
| dense_only | all PASS (version trap 1.00, was 0.50) | all PASS | QA-05 missed at retrieval: the value of BM25 |

Every dropped claim in these runs was read. Drops were either the revision-history policy
(intended), quotes the 4B model did not copy verbatim, or a claim that cited a quote not
containing its number (HO-12: the same claim was repeated with the wrong section and
correctly dropped). No correct claim was dropped by the support check. One correct
citation was rejected by the quote check, see change 2.

## Change 2: quote check ignores a leading section number

Baseline QA-09: the model quoted "6.9 QA closes the deviation…", while the document reads
"6.9 Closure / QA closes the deviation…". The section number is a label, not content, so a
quote is now also tried without a leading section number; the rest must still match
verbatim. Re-checking the stored run-2 baseline outputs with the new rule (no model call)
flips exactly this one citation. The eval report now also splits dropped claims by cause.

## Change 3: Phase 3, Deviation Co-pilot (prompt `deviation_v1-…`), 2026-12-05

New: similar-case search over the closed history, recurrence rule in code, structured draft
(summary, 6M / 5-Why hypotheses, CAPA ideas, severity suggestion, governing SOPs), request
screening in code, reviewer sign-off with password re-entry and draft/final diff, Streamlit UI.
The index now also holds the 100 closed deviations, so the index version changed
(`a54229e41054` -> `78c4e98a28f8`); the controlled-document chunks are unchanged.

Decisions made before the first deviation evaluation, and why:

| Decision | Reason |
|---|---|
| Similarity threshold 0.90, set by `scripts/calibrate_similarity.py` on the history only (leave-one-out; `eval/calibration_similarity.json`) | The new cases are the test set and were not used. Rule: highest recall with precision >= 0.80, because a missed recurrence understates severity while a false match is visible to the investigator. The history is template-generated, so its scores run higher than for the hand-written new cases; the threshold was deliberately not pushed to the F1 optimum (0.95). |
| Recurrence rule (SOP-QA-001 6.6) applied in code: a similar case in the 365 days before the event raises the suggestion to at least Major | A rule with a fixed meaning should not depend on the model. |
| SOP-QA-001 6.3 and 6.6 are always given to the model; SOP-QA-002 6.4 when the recurrence rule fires | These govern every deviation but are not found by searching the event text. The evaluation reports the governing-SOP hit with and without them. |
| Value/identifier split in the number check: values (53%, 48 hours) must be in the quote; identifiers (batch MET-500-26496, DH-02) must be in the cited source | Found on a replayed history case: a correct summary claim naming the batch was dropped because the batch number was elsewhere in the record. A wrong identifier is still caught. Re-checking the stored run-2 Q&A outputs flips no claim. |
| Request screening in code before any model call | AmpleLogic's critical/decides quadrant and SOP-QA-001 6.8.4. Unit tests include other phrasings and a check that none of the 67 evaluation questions or the new-case texts is blocked. |

Development smoke tests used closed history records replayed as new cases (DEV-2026-088,
DEV-2025-031, DEV-2026-083), not the new cases. The evaluation script was crash-tested once on
NEW-001 with its output discarded unread.
