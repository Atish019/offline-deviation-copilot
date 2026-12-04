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

## Run 3: first Deviation Co-pilot evaluation (prompt `deviation_v1-ee4a4a65f5`), 2026-12-05

Runs: `eval/runs/20261204T195005Z_deviations_qwen35-9b`, `…201215Z_deviations_qwen35-4b`,
`…192811Z_guardrails`, `…202057Z_baseline` (Q&A regression after Phase 3: all criteria PASS on
main and holdout; quote match 1.000 on both).

| Metric (9B) | Result | Criterion |
|---|---|---|
| similar_case_precision_at_3 | 0.735 | PASS |
| recurrence_rule_applied | 1.0 | PASS |
| schema_valid_after_one_retry | 1.0 | PASS |
| novel_case_abstains | 0.0 | **FAIL** |
| unsupported_claim_rate | 0.102 | **FAIL** |
| governing_sop_hit | 0.647 | **FAIL** |

4B failed the same three and was weaker on 6M (macro-F1 0.599 vs 0.717) and one severity.
On this machine 4B was not faster for drafts (p50 ~69 s for both), so 9B stays the default.

Every case was read before any change. Root causes, with evidence:

| Finding | Cases | Cause |
|---|---|---|
| Summary claims with the event date dropped | 8 (9B) | **Checker.** The date is a field of the record (`Date occurred:`), but the number check treated its digits as measured values that had to be in the quote. The 4B run showed the same for area and product names ("Granulation Suite 2", "500 mg"). |
| Correct governing-SOP quotes rejected | NEW-001, 005, 009 | **Checker.** The model dropped quotation marks inside the quote ("OUT OF CALIBRATION"), or a table separator row (`|---|`) sat between quoted table rows. |
| Governing section never reached the model | NEW-001, 006, 007, 017 | **Search.** Purpose, scope and references sections name the rooms and equipment a document covers, so they matched every event text and filled the top 5 (e.g. NEW-006: PRD-013 §2, §1, §7, but not §6.2 or §6.4). |
| Hypotheses naming the case's own equipment or values dropped | 3 (9B) | **Rule.** A hypothesis is about C0, but was checked only against the evidence it cited. |
| "No similar deviation in 12 months" dropped | NEW-017 | **Design.** The software's recurrence result was in the prompt but was not a citable source. |
| NEW-016 (wrong expiry printed on cartons) counted as not abstaining | NEW-016 | **Product and scorer.** No similar case was shown (correct). The draft cited 21 CFR 211.122/211.125, which do apply; the plant has no packaging SOP. The code did not separate plant SOPs from regulations, the model decided "no specific procedure", and the scorer counted regulation sections as SOP sections, against its own written definition. |
| Recurrence missed | NEW-017 | **Threshold.** The true matches scored 0.63 and 0.58, below 0.90. The threshold was chosen on the template-generated history, where same-pattern records score about 0.95 against each other; hand-written text scores lower. |
| Both Critical cases suggested as Major | NEW-010, 018 | **Model.** For NEW-010 the similar case DEV-2026-094, classified Critical by QA, was shown and ignored. Report-only metric. |
| Environmental excursions categorised Machine | NEW-002, 008 | **Prompt.** SOP-QA-001 6.4.2 defines "Mother Nature (environment)", and the history labels RH/DP/temperature events so; the prompt listed the names without the definition. Report-only metric. |
| False negative claim correctly dropped | NEW-014 | "The granule LOD limit is not defined in the SOPs": it is (SOP-PRD-011 6.2), but that section was not retrieved. The verifier did its job. |

## Change 4: verifier, governing-SOP search, similarity threshold, holdout, 2026-12-05

**Holdout first.** Before any change, 8 new cases (`data/deviations/new_cases_holdout.jsonl`,
`eval/golden_deviations_holdout.jsonl`) were written and their hashes added to
`eval/frozen_sha256.txt`. They cover a novel case, a Critical case, recurrences worded unlike
the history template, an environmental excursion and a Minor case outside the recurrence
window. The 18 original cases are now "seen": results after this change are reported for both
sets, and only the holdout is independent evidence. No holdout case was run during development.

| Change | Evidence it is right, gathered without the test sets |
|---|---|
| Quote normalisation ignores quotation marks and table separator rows (apostrophes inside words kept) | Unit tests incl. a negative case; re-checking stored outputs flips only the three rejected quotes above. |
| Dates (any common format) and record fields (area, product) are checked against the cited record, not the quote; measured values still must be in the quote | Unit tests show a wrong date, a wrong year and a wrong area are still caught. |
| A hypothesis is checked against its evidence plus C0; a value from an SOP or past case must still be in a cited quote | Unit test: an invented value is still caught. NEW-012's "24 h" (from the SOP, not cited) stays dropped. |
| R0: the software's similar-case and recurrence result is a citable source | Unit test. |
| Governing-SOP search uses only sections that set requirements (purpose, scope, references, revision history removed); Q&A search unchanged | `scripts/check_governing_retrieval.py` on the 100 closed deviations, gold = QA's `linked_sop`: gold section in top 5 0.85 → 0.91, section recall 0.735 → 0.81; framing sections were 39% of the top 5 (`eval/governing_retrieval_history.json`). |
| "No specific procedure" decided in code (no verified non-standing plant-SOP citation); regulations reported apart as "Applicable GMP regulations", with a "possible procedure gap" note | Unit tests. The scorer now matches its written definition because regulations are no longer in `governing_sops`. |
| Similarity threshold 0.90 → 0.75, same rule (max recall at precision ≥ 0.80), chosen on 28 hand-written rewrites of history records, one per recurring pattern, source record excluded (`data/deviations/calibration_rewrites.jsonl`) | `eval/calibration_similarity.json`: at 0.90 the rewrites had recall 0.588 (precision 1.0); at 0.75, precision 0.855, recall 0.779. On the templated history leave-one-out, precision at 0.75 is 0.667 (template siblings of other patterns score high); reported, not hidden. Not lowered further to catch NEW-017 (0.63), which would be tuning on the test set. |
| Severity precedent: if QA classified a similar case higher, the draft says so and the prompt asks to match it or explain why not; the suggestion is not raised automatically | Unit test. Only 2 Critical cases exist; no claim of a measured effect is made from them. |
| 6M names in the prompt carry SOP-QA-001 6.4.2's definition (Mother Nature = environment) and use the category QA gave a similar case with the same failure mode | Report-only metric. |
| Token counts of every draft are recorded; a warning flag when prompt plus reply exceed 90% of num_ctx | Replay of DEV-2026-083: 3257 prompt + 2143 output tokens of 8192. |

**Re-checking stored outputs (no model call).** With the new checker on the run-3 drafts,
the 9B unsupported items fall from 13/127 to 3/127 and the 4B from 18/140 to 5/140. Every
flipped claim was read against its record: all are true (dates, areas, products, the case's
equipment). The 3 remaining 9B drops are correct drops (NEW-012 uncited SOP value, NEW-014 false
statement, NEW-017 quote from a source that did not exist). On the stored Q&A baseline outputs,
0 of 89 claims change. These re-checks use old retrieval; the new search and prompt
(`deviation_v2-59918a9c5e`) need a fresh run.

Expected to remain after the change, stated in advance: NEW-017 recurrence (0.63 < 0.75) and
NEW-018 / foreign-particle matching (0.16), where the cross-encoder does not equate "metal
fragment in wet mass" with "foreign particle in granules".
