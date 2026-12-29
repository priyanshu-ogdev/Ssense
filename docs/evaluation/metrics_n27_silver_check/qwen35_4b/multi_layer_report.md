# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 27
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.914s, statutory_engine=4.391s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 238 | 1.000 | 0.040 | 0.078 [0.044, 0.110] | 0.079 | 0.042 [0.025, 0.060] | 0.520 | 0.163 | N/A |
| `statutory_engine_only` | 34 | 22 | 214 | 0.607 | 0.137 | 0.224 [0.163, 0.283] | 0.214 | 0.139 [0.102, 0.180] | 0.544 | 0.156 | N/A |
| `statutory_engine_no_m06` | 32 | 0 | 216 | 1.000 | 0.129 | 0.229 [0.161, 0.297] | 0.219 | 0.132 [0.091, 0.174] | 0.565 | 0.296 | N/A |
| `deterministic_combined` | 38 | 22 | 210 | 0.633 | 0.153 | 0.247 [0.179, 0.301] | 0.235 | 0.154 [0.110, 0.197] | 0.552 | 0.179 | N/A |
| `slm_raw` | 103 | 63 | 145 | 0.620 | 0.415 | 0.498 [0.434, 0.553] | 0.492 | 0.376 [0.322, 0.430] | 0.638 | 0.311 | N/A |
| `slm_verified` | 100 | 60 | 148 | 0.625 | 0.403 | 0.490 [0.427, 0.554] | 0.485 | 0.373 [0.322, 0.430] | 0.636 | 0.309 | N/A |
| `ssense_full_neuro_symbolic` | 116 | 80 | 132 | 0.592 | 0.468 | 0.523 [0.459, 0.580] | 0.511 | 0.410 [0.359, 0.467] | 0.646 | 0.311 | N/A |
| `ssense_active_neuro_symbolic` | 117 | 63 | 131 | 0.650 | 0.472 | 0.547 [0.481, 0.601] | 0.541 | 0.406 [0.355, 0.468] | 0.667 | 0.365 | N/A |
| `ssense_active_neuro_symbolic_verified` | 114 | 60 | 134 | 0.655 | 0.460 | 0.540 [0.465, 0.603] | 0.534 | 0.403 [0.353, 0.467] | 0.664 | 0.363 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 56 | 34 | 28 | 6 | 22 | 22 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 160 | 100 | 78 | 22 | 60 | 58 | 2 |
| `statutory_engine` | 56 | 34 | 15 | 19 | 22 | 20 | 2 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 166 | 103 | 81 | 22 | 63 | 63 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 13 | 19 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 160 | 100 | 78 | 22 | 60 | 60 | 0 |
| `statutory_engine_no_m06` | 32 | 32 | 13 | 19 | 0 | 0 | 0 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `Qwen__Qwen3.5-4B_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.919 (124/135, CI [0.860, 0.954], UCB95 0.950) |
| `extracted_json_valid` | 0.919 (124/135, CI [0.860, 0.954], UCB95 0.950) |
| `schema_valid_raw` | 0.919 (124/135, CI [0.860, 0.954], UCB95 0.950) |
| `schema_valid` | 0.919 (124/135, CI [0.860, 0.954], UCB95 0.950) |
| `quotes_found_in_text` | 0.989 (177/179, CI [0.960, 0.997], UCB95 0.996) |
| `statute_reference_valid_rate` | 1.000 (180/180, CI [0.979, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/180, CI [0.000, 0.021], UCB95 0.015) |
| `outputs_with_foreign_law_terms` | 0.052 (7/135, CI [0.025, 0.103], UCB95 0.093) |
| `foreign_law_citations` | 0.052 (7/135, CI [0.025, 0.103], UCB95 0.093) |
| `quote_to_gold_match` | 0.286 (40/140, CI [0.217, 0.365], UCB95 0.352) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 11 |
| `buckets_over_45s` | 40 |
| `rejected_reports` | 3 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 171 |
| `verifier_kept_violations` | 164 |
| `verifier_dropped_violations` | 6 |
| `verifier_duplicates_merged` | 1 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 4, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 2, "duplicate": 1}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 28 | 22 | 50 | 0.5000 | 0.479888 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 22 | 2 | 24 | 15.0417 | 3.5882e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 19 | 23 | 42 | 0.2143 | 0.643969 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 78 | 58 | 136 | 2.6544 | 0.102913 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 3 | 3 | 6 | 0.0000 | 1 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 23 | 5 | 28 | 10.3214 | 0.000912234 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 20 | 2 | 22 | 13.1364 | 0.000121117 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 3 | 3 | 6 | 0.0000 | 1 | exact_binomial_two_sided |

## 5. Inference Timing Summary (Per Bucket)

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | In Trunc | Out Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen__Qwen3.5-4B_bucket_4bit` | 140 | 8.70 | 34.09 | 36.36 | 65.04 | 66.59 | 5090.04 | 1858.7 | 561.7 | 41 | 0 | 11 |

### End-to-End Per-Policy Timing Summary

| Run | Policies | Avg Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | >45s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen__Qwen3.5-4B_bucket_4bit` | 28 | 5.00 | 120.76 | 180.51 | 181.79 | 234.82 | 237.39 | 5090.04 | 28 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `statutory_engine_no_m06` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` | `ssense_active_neuro_symbolic` | `ssense_active_neuro_symbolic_verified` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/0/4) | 0.143 (2/22/2) | 0.000 (0/2/4) | 0.000 (0/2/4) | 0.143 (2/22/2) | 0.000 (0/2/4) | 0.000 (0/2/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.500 (6/1/11) | 0.435 (5/1/12) | 0.435 (5/1/12) | 0.500 (6/1/11) | 0.435 (5/1/12) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.370 (5/0/17) | 0.467 (7/1/15) | 0.467 (7/1/15) | 0.606 (10/1/12) | 0.606 (10/1/12) | 0.606 (10/1/12) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 26 | 0.323 (5/0/21) | 0.514 (9/0/17) | 0.514 (9/0/17) | 0.556 (10/0/16) | 0.541 (10/1/16) | 0.541 (10/1/16) | 0.714 (15/1/11) | 0.714 (15/1/11) | 0.714 (15/1/11) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.476 (5/5/6) | 0.476 (5/5/6) | 0.476 (5/5/6) | 0.476 (5/5/6) | 0.476 (5/5/6) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 20 | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.095 (1/0/19) | 0.811 (15/2/5) | 0.811 (15/2/5) | 0.811 (15/2/5) | 0.811 (15/2/5) | 0.811 (15/2/5) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.333 (1/3/1) | 0.400 (1/2/1) | 0.400 (1/2/1) | 0.333 (1/3/1) | 0.400 (1/2/1) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 22 | 0.000 (0/0/22) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.483 (7/0/15) | 0.471 (8/4/14) | 0.424 (7/4/15) | 0.556 (10/4/12) | 0.595 (11/4/11) | 0.556 (10/4/12) |
| `ILLEGAL_EXEMPTION_CLAIM` | 4 | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.000 (0/0/4) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 13 | 0.267 (2/0/11) | 0.143 (1/0/12) | 0.143 (1/0/12) | 0.267 (2/0/11) | 0.552 (8/8/5) | 0.552 (8/8/5) | 0.552 (8/8/5) | 0.552 (8/8/5) | 0.552 (8/8/5) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/8/1) | 0.000 (0/8/1) | 0.000 (0/8/1) | 0.000 (0/8/1) | 0.000 (0/8/1) |
| `NOTICE_INADEQUATE` | 23 | 0.160 (2/0/21) | 0.231 (3/0/20) | 0.231 (3/0/20) | 0.357 (5/0/18) | 0.791 (17/3/6) | 0.762 (16/3/7) | 0.762 (16/3/7) | 0.791 (17/3/6) | 0.762 (16/3/7) |
| `PENALTY_AVOIDANCE` | 9 | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) | 0.000 (0/0/9) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.435 (5/8/5) | 0.455 (5/7/5) | 0.455 (5/7/5) | 0.435 (5/8/5) | 0.455 (5/7/5) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 22 | 0.000 (0/0/22) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.308 (4/0/18) | 0.514 (9/4/13) | 0.514 (9/4/13) | 0.595 (11/4/11) | 0.595 (11/4/11) | 0.595 (11/4/11) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.500 (2/0/4) | 0.444 (4/8/2) | 0.444 (4/8/2) | 0.526 (5/8/1) | 0.526 (5/8/1) | 0.526 (5/8/1) |
