# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 27
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=1.193s, statutory_engine=5.449s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 238 | 1.000 | 0.040 | 0.078 [0.044, 0.110] | 0.079 | 0.042 [0.025, 0.060] | 0.520 | 0.163 | N/A |
| `statutory_engine_only` | 34 | 22 | 214 | 0.607 | 0.137 | 0.224 [0.163, 0.283] | 0.214 | 0.139 [0.102, 0.180] | 0.544 | 0.156 | N/A |
| `statutory_engine_no_m06` | 32 | 0 | 216 | 1.000 | 0.129 | 0.229 [0.161, 0.297] | 0.219 | 0.132 [0.091, 0.174] | 0.565 | 0.296 | N/A |
| `deterministic_combined` | 38 | 22 | 210 | 0.633 | 0.153 | 0.247 [0.179, 0.301] | 0.235 | 0.154 [0.110, 0.197] | 0.552 | 0.179 | N/A |
| `slm_raw` | 62 | 31 | 186 | 0.667 | 0.250 | 0.364 [0.296, 0.438] | 0.364 | 0.248 [0.199, 0.314] | 0.591 | 0.256 | N/A |
| `slm_verified` | 58 | 30 | 190 | 0.659 | 0.234 | 0.345 [0.281, 0.412] | 0.346 | 0.239 [0.188, 0.298] | 0.584 | 0.242 | N/A |
| `ssense_full_neuro_symbolic` | 86 | 51 | 162 | 0.628 | 0.347 | 0.447 [0.380, 0.499] | 0.435 | 0.313 [0.256, 0.373] | 0.617 | 0.283 | N/A |
| `ssense_active_neuro_symbolic` | 88 | 31 | 160 | 0.739 | 0.355 | 0.480 [0.413, 0.533] | 0.472 | 0.314 [0.263, 0.376] | 0.643 | 0.365 | N/A |
| `ssense_active_neuro_symbolic_verified` | 84 | 30 | 164 | 0.737 | 0.339 | 0.464 [0.398, 0.517] | 0.457 | 0.306 [0.252, 0.363] | 0.636 | 0.353 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 56 | 34 | 28 | 6 | 22 | 22 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 88 | 58 | 48 | 10 | 30 | 29 | 1 |
| `statutory_engine` | 56 | 34 | 21 | 13 | 22 | 21 | 1 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 93 | 62 | 52 | 10 | 31 | 31 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 19 | 13 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 88 | 58 | 48 | 10 | 30 | 30 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 19 | 13 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `adapter_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.985 (133/135, CI [0.948, 0.996], UCB95 0.995) |
| `extracted_json_valid` | 0.985 (133/135, CI [0.948, 0.996], UCB95 0.995) |
| `schema_valid_raw` | 0.830 (112/135, CI [0.757, 0.884], UCB95 0.876) |
| `schema_valid` | 0.830 (112/135, CI [0.757, 0.884], UCB95 0.876) |
| `quotes_found_in_text` | 0.958 (92/96, CI [0.898, 0.984], UCB95 0.981) |
| `statute_reference_valid_rate` | 1.000 (96/96, CI [0.962, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/96, CI [0.000, 0.038], UCB95 0.027) |
| `outputs_with_foreign_law_terms` | 0.007 (1/135, CI [0.001, 0.041], UCB95 0.033) |
| `foreign_law_citations` | 0.007 (1/135, CI [0.001, 0.041], UCB95 0.033) |
| `quote_to_gold_match` | 0.110 (9/82, CI [0.059, 0.196], UCB95 0.179) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 0 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 1 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 95 |
| `verifier_kept_violations` | 90 |
| `verifier_dropped_violations` | 5 |
| `verifier_duplicates_merged` | 0 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 5, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 0, "duplicate": 0}` |
| `schema_error_breakdown` | `{"missing 'network_action'": 41, "missing 'offending_entities'": 41}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 28 | 22 | 50 | 0.5000 | 0.479888 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 22 | 2 | 24 | 15.0417 | 3.5882e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 29 | 25 | 54 | 0.1667 | 0.683489 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 48 | 29 | 77 | 4.2078 | 0.0395395 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 1 | 4 | 5 | 0.8000 | 0.375 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 25 | 3 | 28 | 15.7500 | 2.74405e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 21 | 2 | 23 | 14.0870 | 6.60419e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 1 | 4 | 5 | 0.8000 | 0.375 | exact_binomial_two_sided |

## 5. Inference Timing Summary (Per Bucket)

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | In Trunc | Out Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adapter_bucket_4bit` | 150 | 4.52 | 19.48 | 16.52 | 34.92 | 37.39 | 2478.53 | 1825.7 | 223.7 | 0 | 0 | 0 |

### End-to-End Per-Policy Timing Summary

| Run | Policies | Avg Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | >45s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adapter_bucket_4bit` | 30 | 5.00 | 40.59 | 77.22 | 82.62 | 130.70 | 151.29 | 2478.53 | 28 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `statutory_engine_no_m06` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` | `ssense_active_neuro_symbolic` | `ssense_active_neuro_symbolic_verified` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/1/4) | 0.000 (0/1/4) | 0.143 (2/22/2) | 0.000 (0/1/4) | 0.000 (0/1/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.611 (11/3/11) | 0.611 (11/3/11) | 0.718 (14/3/8) | 0.718 (14/3/8) | 0.718 (14/3/8) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 26 | 0.323 (5/0/21) | 0.514 (9/0/17) | 0.514 (9/0/17) | 0.556 (10/0/16) | 0.267 (4/0/22) | 0.267 (4/0/22) | 0.595 (11/0/15) | 0.595 (11/0/15) | 0.595 (11/0/15) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.714 (10/7/1) | 0.615 (8/7/3) | 0.615 (8/7/3) | 0.714 (10/7/1) | 0.615 (8/7/3) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 20 | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.261 (3/0/17) | 0.261 (3/0/17) | 0.333 (4/0/16) | 0.333 (4/0/16) | 0.333 (4/0/16) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 22 | 0.000 (0/0/22) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.387 (6/3/16) | 0.387 (6/3/16) | 0.649 (12/3/10) | 0.649 (12/3/10) | 0.649 (12/3/10) |
| `ILLEGAL_EXEMPTION_CLAIM` | 4 | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) |
| `LEGITIMATE_USES_ABUSE` | 13 | 0.267 (2/0/11) | 0.143 (1/0/12) | 0.143 (1/0/12) | 0.267 (2/0/11) | 0.571 (6/2/7) | 0.600 (6/1/7) | 0.600 (6/1/7) | 0.571 (6/2/7) | 0.600 (6/1/7) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) |
| `NOTICE_INADEQUATE` | 23 | 0.160 (2/0/21) | 0.231 (3/0/20) | 0.231 (3/0/20) | 0.357 (5/0/18) | 0.083 (1/0/22) | 0.083 (1/0/22) | 0.357 (5/0/18) | 0.357 (5/0/18) | 0.357 (5/0/18) |
| `PENALTY_AVOIDANCE` | 9 | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.200 (1/0/8) | 0.200 (1/0/8) | 0.200 (1/0/8) | 0.200 (1/0/8) | 0.200 (1/0/8) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.276 (4/0/21) | 0.214 (3/0/22) | 0.214 (3/0/22) | 0.276 (4/0/21) | 0.214 (3/0/22) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 22 | 0.000 (0/0/22) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.581 (9/0/13) | 0.533 (8/0/14) | 0.706 (12/0/10) | 0.743 (13/0/9) | 0.706 (12/0/10) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.333 (2/4/4) | 0.333 (2/4/4) | 0.462 (3/4/3) | 0.462 (3/4/3) | 0.462 (3/4/3) |
