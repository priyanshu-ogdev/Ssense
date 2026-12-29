# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 28
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.440s, statutory_engine=2.395s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.040, 0.110] | 0.077 | 0.040 [0.022, 0.060] | 0.520 | 0.160 | N/A |
| `statutory_engine_only` | 32 | 25 | 224 | 0.561 | 0.125 | 0.204 [0.146, 0.267] | 0.194 | 0.110 [0.082, 0.144] | 0.536 | 0.128 | N/A |
| `statutory_engine_no_m06` | 30 | 2 | 226 | 0.938 | 0.117 | 0.208 [0.147, 0.277] | 0.198 | 0.103 [0.076, 0.137] | 0.556 | 0.263 | N/A |
| `deterministic_combined` | 36 | 25 | 220 | 0.590 | 0.141 | 0.227 [0.168, 0.288] | 0.215 | 0.124 [0.094, 0.159] | 0.544 | 0.151 | N/A |
| `slm_raw` | 107 | 66 | 149 | 0.618 | 0.418 | 0.499 [0.445, 0.548] | 0.494 | 0.376 [0.330, 0.428] | 0.639 | 0.312 | N/A |
| `slm_verified` | 104 | 63 | 152 | 0.623 | 0.406 | 0.492 [0.435, 0.544] | 0.486 | 0.373 [0.326, 0.427] | 0.636 | 0.310 | N/A |
| `ssense_full_neuro_symbolic` | 119 | 86 | 137 | 0.580 | 0.465 | 0.516 [0.461, 0.566] | 0.504 | 0.404 [0.358, 0.457] | 0.641 | 0.300 | N/A |
| `ssense_active_neuro_symbolic` | 120 | 68 | 136 | 0.638 | 0.469 | 0.541 [0.484, 0.592] | 0.535 | 0.399 [0.355, 0.453] | 0.662 | 0.354 | N/A |
| `ssense_active_neuro_symbolic_verified` | 117 | 65 | 139 | 0.643 | 0.457 | 0.534 [0.475, 0.587] | 0.528 | 0.397 [0.351, 0.450] | 0.660 | 0.352 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 57 | 32 | 26 | 6 | 25 | 25 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 167 | 104 | 83 | 21 | 63 | 61 | 2 |
| `statutory_engine` | 57 | 32 | 14 | 18 | 25 | 23 | 2 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 173 | 107 | 86 | 21 | 66 | 66 | 0 |
| `statutory_engine_no_m06` | 32 | 30 | 12 | 18 | 2 | 2 | 0 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 167 | 104 | 83 | 21 | 63 | 63 | 0 |
| `statutory_engine_no_m06` | 32 | 30 | 12 | 18 | 2 | 2 | 0 |
| `scl_regex` | 10 | 10 | 1 | 9 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `Qwen__Qwen3.5-4B_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.914 (128/140, CI [0.856, 0.950], UCB95 0.946) |
| `extracted_json_valid` | 0.914 (128/140, CI [0.856, 0.950], UCB95 0.946) |
| `schema_valid_raw` | 0.914 (128/140, CI [0.856, 0.950], UCB95 0.946) |
| `schema_valid` | 0.914 (128/140, CI [0.856, 0.950], UCB95 0.946) |
| `quotes_found_in_text` | 0.989 (184/186, CI [0.962, 0.997], UCB95 0.996) |
| `statute_reference_valid_rate` | 1.000 (187/187, CI [0.980, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/187, CI [0.000, 0.020], UCB95 0.014) |
| `outputs_with_foreign_law_terms` | 0.050 (7/140, CI [0.024, 0.100], UCB95 0.090) |
| `foreign_law_citations` | 0.050 (7/140, CI [0.024, 0.100], UCB95 0.090) |
| `quote_to_gold_match` | 0.286 (42/147, CI [0.219, 0.363], UCB95 0.350) |
| `gold_statute_reference_accuracy` | 0.819 (118/144, CI [0.749, 0.874], UCB95 0.866) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 12 |
| `buckets_over_45s` | 41 |
| `rejected_reports` | 3 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 178 |
| `verifier_kept_violations` | 171 |
| `verifier_dropped_violations` | 6 |
| `verifier_duplicates_merged` | 1 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 4, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 2, "duplicate": 1}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 25 | 51 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 23 | 2 | 25 | 16.0000 | 1.94311e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 18 | 26 | 44 | 1.1136 | 0.291215 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 83 | 61 | 144 | 3.0625 | 0.0797571 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 3 | 3 | 6 | 0.0000 | 1 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 24 | 5 | 29 | 11.1724 | 0.000546113 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 21 | 2 | 23 | 14.0870 | 6.60419e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 3 | 3 | 6 | 0.0000 | 1 | exact_binomial_two_sided |

## 5. Inference Timing Summary (Per Bucket)

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | In Trunc | Out Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen__Qwen3.5-4B_bucket_4bit` | 140 | 8.70 | 34.09 | 36.36 | 65.04 | 66.59 | 5090.04 | 1858.7 | 561.7 | 41 | 0 | 12 |

### End-to-End Per-Policy Timing Summary

| Run | Policies | Avg Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | >45s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen__Qwen3.5-4B_bucket_4bit` | 28 | 5.00 | 120.76 | 180.51 | 181.79 | 234.82 | 237.39 | 5090.04 | 28 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `statutory_engine_no_m06` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` | `ssense_active_neuro_symbolic` | `ssense_active_neuro_symbolic_verified` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/2/4) | 0.000 (0/2/4) | 0.138 (2/23/2) | 0.000 (0/2/4) | 0.000 (0/2/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.500 (6/1/11) | 0.435 (5/1/12) | 0.435 (5/1/12) | 0.500 (6/1/11) | 0.435 (5/1/12) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.467 (7/1/15) | 0.467 (7/1/15) | 0.588 (10/2/12) | 0.588 (10/2/12) | 0.588 (10/2/12) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.526 (10/1/17) | 0.526 (10/1/17) | 0.698 (15/1/12) | 0.698 (15/1/12) | 0.698 (15/1/12) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.455 (5/6/6) | 0.455 (5/6/6) | 0.455 (5/6/6) | 0.455 (5/6/6) | 0.455 (5/6/6) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) | 0.857 (3/1/0) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.821 (16/2/5) | 0.821 (16/2/5) | 0.821 (16/2/5) | 0.821 (16/2/5) | 0.821 (16/2/5) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.333 (1/3/1) | 0.400 (1/2/1) | 0.400 (1/2/1) | 0.333 (1/3/1) | 0.400 (1/2/1) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.457 (8/4/15) | 0.412 (7/4/16) | 0.541 (10/4/13) | 0.579 (11/4/12) | 0.541 (10/4/13) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.581 (9/8/5) | 0.581 (9/8/5) | 0.581 (9/8/5) | 0.581 (9/8/5) | 0.581 (9/8/5) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/9/1) | 0.000 (0/9/1) | 0.000 (0/9/1) | 0.000 (0/9/1) | 0.000 (0/9/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.800 (18/3/6) | 0.773 (17/3/7) | 0.773 (17/3/7) | 0.800 (18/3/6) | 0.773 (17/3/7) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.417 (5/9/5) | 0.435 (5/8/5) | 0.435 (5/8/5) | 0.417 (5/9/5) | 0.435 (5/8/5) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) | 0.323 (5/1/20) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.541 (10/4/13) | 0.541 (10/4/13) | 0.615 (12/4/11) | 0.615 (12/4/11) | 0.615 (12/4/11) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.444 (4/8/2) | 0.444 (4/8/2) | 0.421 (4/9/2) | 0.421 (4/9/2) | 0.421 (4/9/2) |
