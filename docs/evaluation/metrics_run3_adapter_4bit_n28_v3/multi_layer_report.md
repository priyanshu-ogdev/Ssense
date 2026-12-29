# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 28
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.448s, statutory_engine=2.382s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.040, 0.110] | 0.077 | 0.040 [0.022, 0.060] | 0.520 | 0.160 | N/A |
| `statutory_engine_only` | 32 | 25 | 224 | 0.561 | 0.125 | 0.204 [0.146, 0.267] | 0.194 | 0.110 [0.082, 0.144] | 0.536 | 0.128 | N/A |
| `statutory_engine_no_m06` | 30 | 2 | 226 | 0.938 | 0.117 | 0.208 [0.147, 0.277] | 0.198 | 0.103 [0.076, 0.137] | 0.556 | 0.263 | N/A |
| `deterministic_combined` | 36 | 25 | 220 | 0.590 | 0.141 | 0.227 [0.168, 0.288] | 0.215 | 0.124 [0.094, 0.159] | 0.544 | 0.151 | N/A |
| `slm_raw` | 64 | 32 | 192 | 0.667 | 0.250 | 0.364 [0.297, 0.432] | 0.364 | 0.247 [0.195, 0.307] | 0.591 | 0.257 | N/A |
| `slm_verified` | 59 | 31 | 197 | 0.656 | 0.230 | 0.341 [0.274, 0.408] | 0.342 | 0.235 [0.181, 0.295] | 0.582 | 0.239 | N/A |
| `ssense_full_neuro_symbolic` | 86 | 54 | 170 | 0.614 | 0.336 | 0.434 [0.378, 0.489] | 0.422 | 0.299 [0.248, 0.361] | 0.611 | 0.268 | N/A |
| `ssense_active_neuro_symbolic` | 89 | 33 | 167 | 0.730 | 0.348 | 0.471 [0.416, 0.526] | 0.463 | 0.303 [0.256, 0.363] | 0.639 | 0.355 | N/A |
| `ssense_active_neuro_symbolic_verified` | 84 | 32 | 172 | 0.724 | 0.328 | 0.452 [0.395, 0.508] | 0.445 | 0.292 [0.245, 0.353] | 0.630 | 0.340 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 57 | 32 | 26 | 6 | 25 | 25 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 90 | 59 | 50 | 9 | 31 | 29 | 2 |
| `statutory_engine` | 57 | 32 | 20 | 12 | 25 | 23 | 2 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 96 | 64 | 55 | 9 | 32 | 31 | 1 |
| `statutory_engine_no_m06` | 32 | 30 | 18 | 12 | 2 | 1 | 1 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 90 | 59 | 50 | 9 | 31 | 30 | 1 |
| `statutory_engine_no_m06` | 32 | 30 | 18 | 12 | 2 | 1 | 1 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `adapter_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.986 (138/140, CI [0.949, 0.996], UCB95 0.995) |
| `extracted_json_valid` | 0.986 (138/140, CI [0.949, 0.996], UCB95 0.995) |
| `schema_valid_raw` | 0.836 (117/140, CI [0.766, 0.888], UCB95 0.881) |
| `schema_valid` | 0.836 (117/140, CI [0.766, 0.888], UCB95 0.881) |
| `quotes_found_in_text` | 0.960 (95/99, CI [0.901, 0.984], UCB95 0.982) |
| `statute_reference_valid_rate` | 1.000 (99/99, CI [0.963, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/99, CI [0.000, 0.037], UCB95 0.027) |
| `outputs_with_foreign_law_terms` | 0.007 (1/140, CI [0.001, 0.039], UCB95 0.031) |
| `foreign_law_citations` | 0.007 (1/140, CI [0.001, 0.039], UCB95 0.031) |
| `quote_to_gold_match` | 0.107 (9/84, CI [0.057, 0.191], UCB95 0.175) |
| `gold_statute_reference_accuracy` | 0.619 (52/84, CI [0.512, 0.716], UCB95 0.701) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 0 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 1 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 98 |
| `verifier_kept_violations` | 92 |
| `verifier_dropped_violations` | 6 |
| `verifier_duplicates_merged` | 0 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 6, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 0, "duplicate": 0}` |
| `schema_error_breakdown` | `{"missing 'network_action'": 41, "missing 'offending_entities'": 41}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 25 | 51 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 23 | 2 | 25 | 16.0000 | 1.94311e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 28 | 28 | 56 | 0.0000 | 1 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 50 | 29 | 79 | 5.0633 | 0.0238198 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 1 | 5 | 6 | 1.5000 | 0.21875 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 27 | 3 | 30 | 17.6333 | 8.43033e-06 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 22 | 2 | 24 | 15.0417 | 3.5882e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 1 | 5 | 6 | 1.5000 | 0.21875 | exact_binomial_two_sided |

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
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/1/4) | 0.000 (0/1/4) | 0.138 (2/23/2) | 0.000 (0/1/4) | 0.000 (0/1/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.611 (11/3/11) | 0.611 (11/3/11) | 0.718 (14/3/8) | 0.718 (14/3/8) | 0.718 (14/3/8) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.312 (5/0/22) | 0.312 (5/0/22) | 0.615 (12/0/15) | 0.615 (12/0/15) | 0.615 (12/0/15) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.690 (10/8/1) | 0.593 (8/8/3) | 0.593 (8/8/3) | 0.690 (10/8/1) | 0.593 (8/8/3) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.250 (3/0/18) | 0.250 (3/0/18) | 0.320 (4/0/17) | 0.320 (4/0/17) | 0.320 (4/0/17) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) | 0.000 (0/2/2) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.424 (7/3/16) | 0.375 (6/3/17) | 0.632 (12/3/11) | 0.667 (13/3/10) | 0.632 (12/3/11) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.545 (6/2/8) | 0.571 (6/1/8) | 0.571 (6/1/8) | 0.545 (6/2/8) | 0.571 (6/1/8) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.080 (1/0/23) | 0.080 (1/0/23) | 0.345 (5/0/19) | 0.345 (5/0/19) | 0.345 (5/0/19) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) | 0.267 (2/3/8) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.276 (4/0/21) | 0.214 (3/0/22) | 0.214 (3/0/22) | 0.276 (4/0/21) | 0.214 (3/0/22) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.562 (9/0/14) | 0.516 (8/0/15) | 0.686 (12/0/11) | 0.722 (13/0/10) | 0.686 (12/0/11) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.333 (2/4/4) | 0.333 (2/4/4) | 0.308 (2/5/4) | 0.308 (2/5/4) | 0.308 (2/5/4) |
