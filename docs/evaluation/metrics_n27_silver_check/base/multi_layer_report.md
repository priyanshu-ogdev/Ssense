# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 27
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.797s, statutory_engine=4.397s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 238 | 1.000 | 0.040 | 0.078 [0.044, 0.110] | 0.079 | 0.042 [0.025, 0.060] | 0.520 | 0.163 | N/A |
| `statutory_engine_only` | 34 | 22 | 214 | 0.607 | 0.137 | 0.224 [0.163, 0.283] | 0.214 | 0.139 [0.102, 0.180] | 0.544 | 0.156 | N/A |
| `statutory_engine_no_m06` | 32 | 0 | 216 | 1.000 | 0.129 | 0.229 [0.161, 0.297] | 0.219 | 0.132 [0.091, 0.174] | 0.565 | 0.296 | N/A |
| `deterministic_combined` | 38 | 22 | 210 | 0.633 | 0.153 | 0.247 [0.179, 0.301] | 0.235 | 0.154 [0.110, 0.197] | 0.552 | 0.179 | N/A |
| `slm_raw` | 128 | 68 | 120 | 0.653 | 0.516 | 0.577 [0.535, 0.620] | 0.575 | 0.356 [0.330, 0.400] | 0.683 | 0.390 | N/A |
| `slm_verified` | 109 | 61 | 139 | 0.641 | 0.440 | 0.522 [0.461, 0.577] | 0.520 | 0.321 [0.291, 0.368] | 0.653 | 0.340 | N/A |
| `ssense_full_neuro_symbolic` | 131 | 83 | 117 | 0.612 | 0.528 | 0.567 [0.510, 0.623] | 0.559 | 0.379 [0.346, 0.431] | 0.673 | 0.359 | N/A |
| `ssense_active_neuro_symbolic` | 146 | 68 | 102 | 0.682 | 0.589 | 0.632 [0.585, 0.678] | 0.632 | 0.401 [0.374, 0.447] | 0.719 | 0.456 | N/A |
| `ssense_active_neuro_symbolic_verified` | 129 | 61 | 119 | 0.679 | 0.520 | 0.589 [0.526, 0.649] | 0.588 | 0.372 [0.339, 0.425] | 0.693 | 0.415 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 56 | 34 | 28 | 6 | 22 | 22 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 170 | 109 | 93 | 16 | 61 | 61 | 0 |
| `statutory_engine` | 56 | 34 | 19 | 15 | 22 | 22 | 0 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 196 | 128 | 110 | 18 | 68 | 68 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 15 | 17 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 170 | 109 | 93 | 16 | 61 | 61 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 17 | 15 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `base_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.993 (134/135, CI [0.959, 0.999], UCB95 0.998) |
| `extracted_json_valid` | 0.993 (134/135, CI [0.959, 0.999], UCB95 0.998) |
| `schema_valid_raw` | 0.985 (133/135, CI [0.948, 0.996], UCB95 0.995) |
| `schema_valid` | 0.985 (133/135, CI [0.948, 0.996], UCB95 0.995) |
| `quotes_found_in_text` | 0.924 (182/197, CI [0.878, 0.953], UCB95 0.950) |
| `statute_reference_valid_rate` | 1.000 (197/197, CI [0.981, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/197, CI [0.000, 0.019], UCB95 0.014) |
| `outputs_with_foreign_law_terms` | 0.022 (3/135, CI [0.008, 0.063], UCB95 0.054) |
| `foreign_law_citations` | 0.015 (2/135, CI [0.004, 0.052], UCB95 0.044) |
| `quote_to_gold_match` | 0.281 (41/146, CI [0.214, 0.359], UCB95 0.346) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 1 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 0 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 196 |
| `verifier_kept_violations` | 170 |
| `verifier_dropped_violations` | 26 |
| `verifier_duplicates_merged` | 0 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 26, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 0, "duplicate": 0}` |
| `schema_error_breakdown` | `{"minLength 'evidence_quote'": 1}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 28 | 22 | 50 | 0.5000 | 0.479888 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 22 | 2 | 24 | 15.0417 | 3.5882e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 27 | 39 | 66 | 1.8333 | 0.175286 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 93 | 61 | 154 | 6.2403 | 0.012237 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 7 | 19 | 26 | 4.6538 | 0.0289593 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 39 | 9 | 48 | 17.5208 | 1.52218e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 22 | 2 | 24 | 15.0417 | 3.5882e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 7 | 17 | 24 | 3.3750 | 0.0639147 | exact_binomial_two_sided |

## 5. Inference Timing Summary (Per Bucket)

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | In Trunc | Out Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_bucket_4bit` | 150 | 4.41 | 15.85 | 18.10 | 28.16 | 37.59 | 2714.38 | 1825.7 | 463.1 | 0 | 0 | 1 |

### End-to-End Per-Policy Timing Summary

| Run | Policies | Avg Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | >45s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_bucket_4bit` | 30 | 5.00 | 69.51 | 91.87 | 90.48 | 108.08 | 112.34 | 2714.38 | 30 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `statutory_engine_no_m06` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` | `ssense_active_neuro_symbolic` | `ssense_active_neuro_symbolic_verified` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/0/4) | 0.000 (0/0/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.833 (15/4/2) | 0.824 (14/3/3) | 0.824 (14/3/3) | 0.833 (15/4/2) | 0.824 (14/3/3) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.214 (3/3/19) | 0.148 (2/3/20) | 0.438 (7/3/15) | 0.485 (8/3/14) | 0.438 (7/3/15) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 26 | 0.323 (5/0/21) | 0.514 (9/0/17) | 0.514 (9/0/17) | 0.556 (10/0/16) | 0.471 (8/0/18) | 0.424 (7/0/19) | 0.667 (13/0/13) | 0.700 (14/0/12) | 0.667 (13/0/13) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.667 (10/9/1) | 0.538 (7/8/4) | 0.538 (7/8/4) | 0.667 (10/9/1) | 0.538 (7/8/4) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 20 | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.870 (20/6/0) | 0.844 (19/6/1) | 0.844 (19/6/1) | 0.870 (20/6/0) | 0.844 (19/6/1) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.200 (2/16/0) | 0.211 (2/15/0) | 0.211 (2/15/0) | 0.200 (2/16/0) | 0.211 (2/15/0) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 22 | 0.000 (0/0/22) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.667 (13/4/9) | 0.684 (13/3/9) | 0.810 (17/3/5) | 0.791 (17/4/5) | 0.810 (17/3/5) |
| `ILLEGAL_EXEMPTION_CLAIM` | 4 | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 13 | 0.267 (2/0/11) | 0.143 (1/0/12) | 0.143 (1/0/12) | 0.267 (2/0/11) | 0.556 (5/0/8) | 0.556 (5/0/8) | 0.632 (6/0/7) | 0.632 (6/0/7) | 0.632 (6/0/7) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/8/1) | 0.000 (0/7/1) | 0.000 (0/7/1) | 0.000 (0/8/1) | 0.000 (0/7/1) |
| `NOTICE_INADEQUATE` | 23 | 0.160 (2/0/21) | 0.231 (3/0/20) | 0.231 (3/0/20) | 0.357 (5/0/18) | 0.870 (20/3/3) | 0.718 (14/2/9) | 0.750 (15/2/8) | 0.870 (20/3/3) | 0.750 (15/2/8) |
| `PENALTY_AVOIDANCE` | 9 | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.471 (8/1/17) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.471 (8/1/17) | 0.323 (5/1/20) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 22 | 0.000 (0/0/22) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.875 (21/5/1) | 0.826 (19/5/3) | 0.851 (20/5/2) | 0.875 (21/5/1) | 0.851 (20/5/2) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.250 (2/8/4) | 0.143 (1/7/5) | 0.375 (3/7/3) | 0.444 (4/8/2) | 0.375 (3/7/3) |
