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

## Run 4: after Change 4 (prompt `deviation_v2-59918a9c5e`), 2026-12-05

Runs: `eval/runs/20261205T032206Z_deviations_qwen35-9b`, `…035235Z_deviations_qwen35-4b`,
`…040124Z_baseline` (Q&A: all criteria PASS on main and holdout).

| Gate | 9B main | 9B holdout | 4B main | 4B holdout |
|---|---|---|---|---|
| similar_case_precision_at_3 (≥ 0.70) | 0.824 | **0.476** | 0.824 | **0.476** |
| novel_case_abstains (= 1.00) | 1.0 | 1.0 | 1.0 | 1.0 |
| recurrence_rule_applied (≥ 0.80) | 1.0 | 1.0 | 0.929 | 1.0 |
| unsupported_claim_rate (≤ 0.05) | 0.031 | 0.036 | **0.083** | 0.036 |
| governing_sop_hit (≥ 0.80) | 0.882 | **0.571** | **0.765** | **0.714** |
| schema_valid_after_one_retry (= 1.00) | 1.0 | 1.0 | 1.0 | 1.0 |

The holdout (written and frozen before Change 4, but committed in the same commit as Change 4,
so git alone does not show the order; `eval/frozen_sha256.txt` was written first) is the honest
generalisation result for Change 4. The similar-case and search results are identical for both
models because retrieval runs before the model.

Every case was read before any change, and the retrieval scores before the thresholds were
dumped. Root causes:

| Finding | Cases | Cause |
|---|---|---|
| True similar cases not shown | HD-004 (0.59), HD-005 (0.48–0.53), HD-008 (2nd–4th true match 0.53–0.67), NEW-017 (0.58–0.63) | **Threshold.** The fixed 0.75 cut-off, chosen on the rewrites, does not carry over to the holdout's wording: the rewrites were easier. The ranking is mostly right (rewrites: top-1 correct 27/28). Rejected after testing on the rewrites: reranking against the history's event text only (no root cause/CAPA) lowered recall at every threshold. |
| Wrong similar case ranked first | HD-002: clean-hold record 0.865, true PM-overdue records 0.58 and 0.40 | **Ranking.** "Press used nine days after planned maintenance date" reads to the cross-encoder like "equipment used after clean hold time expired". No fix found that is not tuning on this case. |
| Governing section missing | HD-001: SOP-QA-040 6.2 ("Shared or generic log-ins are prohibited") scored 0.027, under the 0.10 evidence floor. HD-002: SOP-ENG-021 6.5 not among the candidates | **Search.** The cross-encoder misses requirement text worded unlike the event. QA's own `linked_sop` on the similar closed cases names the right section in both. |
| True claims dropped | 5 claims with a time of day (01:00, 07:15, 08:40, 10:00, 11:20; all in C0); 2 with source tags (P1, P2) read as numbers; NEW-018 "batch … is ON HOLD" (support 0.31 against a quote without the batch number) | **Checker.** Dates are checked against the cited record, times were not; tags are not values; the support check did not see the record header that the number check already uses. |
| Correct drops | NEW-004 "48 h", NEW-012 "24 h" (uncited SOP values); NEW-014 (4B) invented quote; HD-002 (4B) "Description:" prefixed to a mid-text sentence; HD-005 (9B) table cells reordered in the quote; HD-004 hypothesis without evidence; several "12 months" not in the quote | **Model.** The verifier did its job. |
| 6M differs from QA's category for the shown similar cases | HD-006 (both models: Machine vs Method, both similar cases Method), NEW-002 (9B) | **Prompt/design.** R0 lists the similar cases' severity but not their category. HD-005 (Machine vs Mother Nature) follows from the missed similar cases. |
| Foreign matter suggested Major, label Critical | NEW-018, HD-004 | HD-004: the Critical precedent DEV-2025-031 (0.59) was not shown. NEW-018: no precedent found (0.16). A "foreign matter is Critical" prompt rule would be tuning on these two cases, so it is not added. |
| NEW-013 suggested Major, label Minor | NEW-013 (9B, 4B) | QA classified the two similar cases differently (DEV-2025-036 Minor, DEV-2025-043 Major); SOP-QA-001 6.3: "When in doubt, the higher classification is applied". Over-classification is reported, not changed. |

**Holdout spent.** The diagnosis above read the holdout's results, so holdout-1 is no longer
independent for the next change. Before any code for Change 5, a second holdout was written and
frozen (`data/deviations/new_cases_holdout2.jsonl`, `eval/golden_deviations_holdout2.jsonl`,
hashes in `eval/frozen_sha256.txt`) and committed on its own: 8 cases, six of them patterns not
in any earlier test set (over-lubrication, dirty hold, filter sleeve, late e-signature, damp
granules, colour variation), a novel case (contractor in outdoor shoes, no plant gowning SOP),
a Critical case (rejected excipient lot charged) and two Minor cases outside the recurrence
window.

## Change 5: possible matches, sections QA linked, verifier, category note, 2026-12-05

Prompt `deviation_v3-bd5c516805`. Holdout-2 was committed before this code. Every change below
was decided on development data (rewrites, history, main set) or on the seen holdout-1, never on
holdout-2.

| Change | Evidence, gathered without holdout-2 |
|---|---|
| **Possible matches.** When no past case reaches 0.75, cases scoring 0.50–0.75 are shown as "possible matches, to confirm or reject" (P1… in the prompt, flagged in R0, the draft and the UI). They are shown only: no recurrence floor, no linked sections, no CAPA rule. R0 states that if QA confirms one within 12 months, SOP-QA-001 6.6 makes the deviation at least Major | `scripts/calibrate_similarity.py`, new rule "highest threshold with recall ≥ 0.90 on the rewrites": 0.50 (recall 0.926, precision 0.677). "Only when none is confirmed": on the main set, possible matches beside a confirmed one were wrong in 4 of 5 cases. On the seen sets this shows DEV-2025-031 (Critical) for HD-004, two of the four true matches for HD-005, and two of three for NEW-017; it also shows a wrong possible match for the novel NEW-016 (clean hold, 0.72), counted by the new report metric `novel_with_possible_match` |
| **Sections QA linked.** The SOP sections that QA linked when it closed a confirmed similar case are added to the sources, marked "linked by QA in DEV-…", if the search did not find them | Rewrites (gold = the source record's `linked_sop`, standing sections excluded): search alone 20/28, search plus linked sections of confirmed matches 27/28. HD-001 now gets SOP-QA-040 6.2. Cost: a wrong confirmed match brings a wrong section (HD-002, NEW-014: SOP-ENG-020 6.3); the model and the investigator see the "linked by" origin. `governing_sop_hit_search_only` now excludes these sections; `governing_sop_hit_without_standing` counts them |
| **Times of day** are checked against the cited record, like dates; a wrong time is still caught; a colon after a time is punctuation ("at 03:15: RH 55%"), seconds are not a time | Unit tests. All 5 dropped times (01:00, 07:15, 08:40, 10:00, 11:20) are in their C0 records |
| **Source tags** (C0, P1, S12, R0) in a statement are not values | Unit test: "P1 recorded a 7 mm fragment" still counts 7 |
| **Support check** scores the claim twice, as written and without its identifiers and the cited record's area and product (already verified by the number check), and keeps the higher score | Cross-encoder on NEW-018's true claim: 0.31 → 0.86. Four false claims about the same batch ("released to the market", "rejected and destroyed", "RMG-02 remained in use", "passed all release tests") stay below 0.08 both ways. **Rejected after the same test:** adding the record's field line to the quote raised the true claim to 0.99 but also the false ones to 0.66–0.96. Scoring only the stripped claim was also rejected: claims that only restate record fields ("The product was X, batch Y") fell below 0.5 |
| **Category in R0** for every shown case, and a category note when every shown case has one QA category and the draft gives another (the model's answer is kept, not overridden) | Unit tests. HD-006 (both models) and NEW-002 (9B) gave a category different from both QA-categorised similar cases |
| Holdout-2 loader and eval `--set main|holdout|holdout2|all` (default all); `possible_recurrence_flagged` reported beside `recurrence_detected_vs_history` | P@3 now counts what is shown, possible matches included, right or wrong |

**Re-checking stored outputs (no model call).** Run 4's drafts with run 4's sources and the new
checker (support re-scored by the cross-encoder): 9B unsupported items main 4/130 → 2/130,
holdout 2/55 → 1/55; 4B main 11/132 → 9/132, holdout 2/56 → 1/56. Six claims flip to
supported and none to dropped; each was read against its record and is true (NEW-011, NEW-018,
HD-003 for 9B; NEW-004, NEW-006, HD-001 for 4B). Stored Q&A baseline: 0 of 89 claims change
(the Q&A support path is unchanged).

Expected to remain, stated before the run:
- HD-002: the wrong case (clean hold, 0.865) is a confirmed match, so the true PM-overdue cases are not shown.
- NEW-018: the true match scores 0.16.
- Support check misses kept as drops: NEW-008 4B ("lasted for 30 minutes starting at 16:00", 0.38), NEW-012 4B ("P1 and P2 were classified as Major", 0.02).
- 4B's own errors (uncited "48 hours" and "12 months", an invented quote), so 4B may still fail `unsupported_claim_rate`; 9B stays the default.
- NEW-016 now shows a wrong possible match. It is flagged as possible, and nothing follows from it automatically.

## Run 5: after Change 5 (prompt `deviation_v3-bd5c516805`), 2026-12-05

Runs: `eval/runs/20261205T054527Z_deviations_qwen35-9b`, `…062250Z_deviations_qwen35-4b`,
`…063022Z_baseline` (Q&A: all criteria PASS on main and holdout, unchanged).

| Gate | 9B main | 9B holdout (seen) | 9B **holdout-2** | 4B main | 4B holdout (seen) | 4B **holdout-2** |
|---|---|---|---|---|---|---|
| similar_case_precision_at_3 (≥ 0.70) | 0.863 | **0.667** | **0.69** | 0.863 | **0.667** | **0.69** |
| novel_case_abstains (= 1.00) | 1.0 | 1.0 | **0.0** | 1.0 | 1.0 | **0.0** |
| recurrence_rule_applied (≥ 0.80) | 1.0 | 1.0 | 0.8 | 1.0 | 1.0 | 0.8 |
| unsupported_claim_rate (≤ 0.05) | 0.0 | 0.0 | 0.018 | **0.094** | **0.053** | 0.033 |
| governing_sop_hit (≥ 0.80) | 0.941 | **0.714** | 0.857 | 0.941 | 0.857 | 0.857 |
| schema_valid_after_one_retry (= 1.00) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Against Run 4 (9B): main P@3 0.824 → 0.863, unsupported 0.031 → 0.0, governing 0.882 → 0.941;
holdout-1 P@3 0.476 → 0.667, governing 0.571 → 0.714, unsupported 0.036 → 0.0. Holdout-1 was read
while designing Change 5, so these gains are not evidence of generalisation. **Holdout-2 is the
independent result**: three gates fail on it.

Holdout-2 cases, read after the run:

| Case | Result | Cause |
|---|---|---|
| H2-004 late e-signatures | No case shown (none ≥ 0.50; 4 true cases in history), so no recurrence floor: Minor vs label Major | **Retrieval.** "Entries signed later as a group" is not matched to the history's wording |
| H2-003 filter sleeve | Confirmed match DEV-2025-016 (0.81, correct pattern) but the 2026-08-01 case is not shown, so recurrence is missed; the model still suggested Major | **Retrieval**, second true case below 0.50 |
| H2-008 colour variation | Three possible matches, all wrong; the true DEV-2025-008 is 5th (0.547). Model suggested Major, label Minor | **Ranking**; the over-classification is the model's own (nothing in code raised it) |
| H2-005 novel (contractor shoes) | No case shown (correct), but both models cite SOP-PRD-012 6.5 (compression room temperature and RH) as governing, instead of "no specific procedure" | **Model.** A real section about the room, not about gowning. The citation is verbatim and valid, so the verifier cannot catch a wrong choice of section; the investigator must |
| H2-001, H2-002, H2-003 (9B) | 6M differs from QA's category of the shown similar cases | **Model**; the category note fired in all three, as designed. 4B got all eight right |
| H2-006, H2-007 | Correct throughout (H2-007 Critical with the recurrence) | |

4B's unsupported items on main are mostly its own: it states numbers that are not in the quote it
cites (NEW-004 "52 hours", NEW-006 "40–45 °C", NEW-014 "1.5%"). Those are correct drops; 9B stays
the default.

**Iteration stops here.** Each change-and-run cycle costs about two hours, and holdout-2 has now
been read too, so a Change 6 aimed at these cases would be tuning on its own test. The failures
above are reported as known limitations, not fixed:
- Similar-case retrieval misses events worded unlike the history (H2-004, H2-003, H2-008, HD-002, NEW-018). Mitigation in the product: the investigator sees "no close match" and decides; the recurrence floor is never applied silently in either direction.
- The model can pick a real but wrong SOP section (H2-005). The verifier proves a quote exists, not that the section is the right one; review by QA remains required (SOP-QA-001 6.8.2).
- 9B's 6M category disagrees with QA's precedent on some cases; the category note makes it visible.
