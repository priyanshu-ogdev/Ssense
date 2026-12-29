# AI-Assisted Provisional DPDP Draft Labels — Provenance & Verification

> **WARNING — PROVISIONAL AI DRAFT LABELS, NOT BLIND HUMAN GOLD LABELS**
>
> These files were produced by AI annotators (`@labeller-1`, `@labeller-2`, `@labeller-3`) and independently audited by `@label-verifier`.
> They are **NOT** blind human gold labels and **MUST NOT** replace `eval/labeller_a.json`, `eval/labeller_b.json`, or `eval/gold.json`, nor be reported as human-adjudicated ground truth.
> Use them solely as a provisional triage/bootstrap draft for human legal review (prioritizing the `148` findings marked `needs_human_review: true`).

## Artifacts

| File | Description |
| --- | --- |
| `shard_1.json` | `@labeller-1` output for `p001.txt`–`p010.txt` (74 findings, 34 `needs_human_review`) |
| `shard_2.json` | `@labeller-2` output for `p011.txt`–`p020.txt` (137 findings, 52 `needs_human_review`) |
| `shard_3.json` | `@labeller-3` output for `p021.txt`–`p030.txt` (146 findings, 62 `needs_human_review`) |
| `draft_labels_merged.json` | All 30 policies sorted `p001.txt`–`p030.txt` with full fields (`type`, `quote`, `section`, `confidence`, `rationale`, `needs_human_review`) |
| `draft_labels_score_format.json` | Compatible score-harness format (`{policy: [{"type": ..., "quote": ...}]}`) |
| `README_PROVENANCE.md` | This provenance and QC audit document |

## Isolation & Methodology

- Annotators and reviewer followed `eval/LABELLING_GUIDE.md` (Doctrine of Affirmative Duty) and constrained all `type` values to the exact 26 `violation_type` enums in `libs/contracts/schemas/dpdp_schema.json`.
- Zero access to `eval/run1/`, `eval/smoke/`, or any model output.
- Zero modifications to `eval/labeller_a.json`, `eval/labeller_b.json`, or `eval/gold.json`.

## Automated Verification Summary

| Check | Result |
| --- | --- |
| Policies covered | **30 / 30** (exact sorted keys `p001.txt`–`p030.txt`) |
| Total findings | **357** |
| Valid schema enums (`type` in 26 enums) | **357 / 357** (**0** invalid enums) |
| Required fields present & typed | **357 / 357** |
| Duplicate `(type, normalized_quote)` within policy | **0** |
| Raw character-exact quote match | **342 / 357** (95.8%) — all 15 differences are whitespace/newline-collapsed multi-line clauses in `shard_1.json` |
| Whitespace-normalized exact quote match | **357 / 357** (**100.0%**) |
| Alphanumeric-normalized exact quote match | **357 / 357** (**100.0%**) |
| Confidence split | `high`: **208**, `medium`: **137**, `low`: **12** |
| Flagged `needs_human_review: true` | **148 / 357** (41.5%) |
| Suspicious `SDF_*` flags without SDF claim | **0** (all 3 SDF enums unused) |
| Hard errors / bad quotes / invalid enums | **0** |

## Counts by `violation_type` (all 26 enums)

| `violation_type` | Count |
| --- | ---: |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 56 |
| `PURPOSE_LIMITATION_VIOLATION` | 47 |
| `NOTICE_INADEQUATE` | 34 |
| `LEGITIMATE_USES_ABUSE` | 30 |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 28 |
| `CONSENT_MECHANICS_VIOLATION` | 26 |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 24 |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 23 |
| `CHILD_CONSENT_VIOLATION` | 19 |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 14 |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 |
| `PENALTY_AVOIDANCE` | 11 |
| `ILLEGAL_EXEMPTION_CLAIM` | 8 |
| `SECURITY_SAFEGUARDS_MISSING` | 8 |
| `SCOPE_APPLICATION_EVASION` | 6 |
| `BREACH_NOTIFICATION_FAILURE` | 4 |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 |
| `LANGUAGE_ACCESSIBILITY` | 2 |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 |
| `ALGORITHMIC_PROFILING_SDF` | 0 |
| `APPEAL_PROCESS_VIOLATION` | 0 |
| `BOARD_COMPLIANCE_VIOLATION` | 0 |
| `CONSENT_MANAGER_OBSTRUCTION` | 0 |
| `SDF_DATA_LOCALIZATION_VIOLATION` | 0 |
| `SDF_OBLIGATIONS_MISSING` | 0 |

## Per-Policy Summary

| Policy | Findings | Human Review | Bytes | Notes |
| --- | ---: | ---: | ---: | --- |
| `p001.txt` | 13 | 7 | 22,750 |  |
| `p002.txt` | 10 | 5 | 21,720 |  |
| `p003.txt` | 11 | 5 | 13,699 |  |
| `p004.txt` | 8 | 3 | 25,538 |  |
| `p005.txt` | 9 | 4 | 59,490 |  |
| `p006.txt` | 8 | 5 | 17,214 |  |
| `p007.txt` | 6 | 3 | 18,233 |  |
| `p008.txt` | 0 | 0 | 8,453 | Scrape stub (TOC/landing only, no policy body) |
| `p009.txt` | 9 | 2 | 15,601 |  |
| `p010.txt` | 0 | 0 | 5,541 | Scrape artifact (404 Not Found page) |
| `p011.txt` | 12 | 4 | 21,690 |  |
| `p012.txt` | 16 | 8 | 53,597 |  |
| `p013.txt` | 12 | 5 | 12,850 |  |
| `p014.txt` | 18 | 8 | 28,771 |  |
| `p015.txt` | 12 | 5 | 21,469 |  |
| `p016.txt` | 13 | 6 | 54,485 |  |
| `p017.txt` | 9 | 1 | 18,376 |  |
| `p018.txt` | 14 | 3 | 46,182 |  |
| `p019.txt` | 14 | 3 | 27,548 |  |
| `p020.txt` | 17 | 9 | 27,210 |  |
| `p021.txt` | 14 | 6 | 24,478 |  |
| `p022.txt` | 9 | 6 | 11,467 |  |
| `p023.txt` | 13 | 8 | 52,677 |  |
| `p024.txt` | 12 | 3 | 16,713 |  |
| `p025.txt` | 19 | 7 | 32,115 |  |
| `p026.txt` | 18 | 8 | 21,853 |  |
| `p027.txt` | 14 | 4 | 30,035 | Two concatenated policies audited |
| `p028.txt` | 13 | 5 | 17,775 |  |
| `p029.txt` | 18 | 7 | 28,519 |  |
| `p030.txt` | 16 | 8 | 20,143 |  |

## Independent QC Spot-Check Notes

1. **Zero-finding policies (`p008.txt`, `p010.txt`) are scrape artifacts, NOT compliant policies:**
   - `p008.txt` (Groww) contains only a Privacy Policy landing/TOC stub (`1. Privacy Policy - General`, `2. Privacy Policy for Loans`) and navigation/footer links, with no policy body.
   - `p010.txt` (smallcase) is an HTTP `404 Not Found` page (`Page not found - smallcase`).
   - Neither shard 2 nor shard 3 had any 0-finding policies; spot-checks were performed on lowest-count/borderline policies (`p013.txt`, `p017.txt`, `p022.txt`, `p023.txt`, `p024.txt`).
   - **Recommendation for evaluation:** Exclude or re-scrape `p008.txt` and `p010.txt` before computing false-positive rates on "clean" policies.
2. **All 12 `low`-confidence findings** were manually reviewed and appropriately carry `needs_human_review: true` (e.g., English-precedence disclaimers in `p001[12]`/`p026[0]`, boilerplate security disclaimers in `p006[7]`, Rule 8(2) applicability questions in `p020[13]`/`p030[10]`, incident-response omission flags in `p026[16]`/`p028[10]`, generic timeframe wording in `p022[8]`).
3. **Safe-harbor & conditional-duty review:**
   - All 6 `DATA_RETENTION_LIMIT_EXCEEDED` findings whose quotes reference legal/statutory obligations (`p005[4]`, `p016[10]`, `p020[14]`, `p023[5]`, `p025[12]`, `p026[11]`) were inspected: each explicitly targets an overbroad non-statutory catch-all (e.g., `"internal record keeping purposes"`, `"business compliances"`, `"legitimate business purposes"`), not statutory RBI/SEBI/PMLA retention.
   - All 19 `CHILD_CONSENT_VIOLATION` findings were inspected: none fire on adults-only sites. Borderline items (`p013[0]` `"Mother & Baby Care"` service heading without parental consent clause; `p016[11]` EdTech unaffiliated-site interest-based ads; `p020[1]` unverified `"indicative age range"`; `p023[11]` CCPA under-16 clause with no global under-18 cutoff) are properly marked `medium` + `needs_human_review: true`.
   - Zero `SDF_*` or `ALGORITHMIC_PROFILING_SDF` flags were emitted.
4. **Known provisional-draft recall gaps noticed during spot-check (for human reviewers to adjudicate):**
   - `p013.txt` (line 53): `"We may retain your personal information for as long as required to provide you with services or if otherwise required under any law."` — open-ended retention clause not flagged as `DATA_RETENTION_LIMIT_EXCEEDED` in `shard_2.json`.
   - `p024.txt` (line 124): `"In the event of any personal data breach that negatively impacts your rights or raises significant risk, we will notify the Data Protection Board..."` — harm/risk threshold restricting mandatory §8(6)/Rule 7 breach notification not flagged as `BREACH_NOTIFICATION_FAILURE` in `shard_3.json`.
   - `p027.txt` contains two concatenated privacy policies (Thrillophilia + embedded Rediscover Paradise/ABI); consider splitting or noting during gold adjudication.
   - `p023.txt` (`LOG_RETENTION_MANDATE_VIOLATION`, Rule 8(3) 100-day IP deletion) and `p030.txt` (invalidated EU-US Privacy Shield, Rule 8(2) inactivity de-identification) are borderline entity/jurisdiction questions correctly flagged `needs_human_review: true`.
5. **Formatting note:** All 15 non-raw-exact quotes occur in `shard_1.json` (`p005.txt`: 5, `p007.txt`: 1, `p009.txt`: 9) solely due to line breaks collapsed to spaces; 357/357 (100.0%) match verbatim after whitespace normalization.
