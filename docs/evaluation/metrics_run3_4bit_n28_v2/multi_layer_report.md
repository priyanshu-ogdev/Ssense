# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 28
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.438s, statutory_engine=2.353s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.040, 0.110] | 0.077 | 0.040 [0.022, 0.060] | 0.520 | 0.160 | N/A |
| `statutory_engine_only` | 32 | 25 | 224 | 0.561 | 0.125 | 0.204 [0.146, 0.267] | 0.194 | 0.110 [0.082, 0.144] | 0.536 | 0.128 | N/A |
| `statutory_engine_no_m06` | 30 | 2 | 226 | 0.938 | 0.117 | 0.208 [0.147, 0.277] | 0.198 | 0.103 [0.076, 0.137] | 0.556 | 0.263 | N/A |
| `deterministic_combined` | 36 | 25 | 220 | 0.590 | 0.141 | 0.227 [0.168, 0.288] | 0.215 | 0.124 [0.094, 0.159] | 0.544 | 0.151 | N/A |
| `slm_raw` | 130 | 71 | 126 | 0.647 | 0.508 | 0.569 [0.523, 0.613] | 0.567 | 0.351 [0.322, 0.396] | 0.679 | 0.382 | N/A |
| `slm_verified` | 116 | 66 | 140 | 0.637 | 0.453 | 0.530 [0.474, 0.582] | 0.528 | 0.325 [0.295, 0.372] | 0.657 | 0.345 | N/A |
| `ssense_full_neuro_symbolic` | 135 | 90 | 121 | 0.600 | 0.527 | 0.561 [0.504, 0.616] | 0.552 | 0.368 [0.334, 0.423] | 0.668 | 0.348 | N/A |
| `ssense_active_neuro_symbolic` | 146 | 71 | 110 | 0.673 | 0.570 | 0.617 [0.566, 0.664] | 0.616 | 0.385 [0.354, 0.439] | 0.710 | 0.438 | N/A |
| `ssense_active_neuro_symbolic_verified` | 133 | 67 | 123 | 0.665 | 0.520 | 0.583 [0.523, 0.639] | 0.581 | 0.361 [0.328, 0.413] | 0.689 | 0.404 | N/A |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 57 | 32 | 26 | 6 | 25 | 25 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 182 | 116 | 99 | 17 | 66 | 65 | 1 |
| `statutory_engine` | 57 | 32 | 16 | 16 | 25 | 24 | 1 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_raw` | 201 | 130 | 112 | 18 | 71 | 69 | 2 |
| `statutory_engine_no_m06` | 32 | 30 | 13 | 17 | 2 | 0 | 2 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

### `ssense_active_neuro_symbolic_verified`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 182 | 116 | 99 | 17 | 66 | 65 | 1 |
| `statutory_engine_no_m06` | 32 | 30 | 14 | 16 | 2 | 1 | 1 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `base_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.993 (139/140, CI [0.961, 0.999], UCB95 0.998) |
| `extracted_json_valid` | 0.993 (139/140, CI [0.961, 0.999], UCB95 0.998) |
| `schema_valid_raw` | 0.986 (138/140, CI [0.949, 0.996], UCB95 0.995) |
| `schema_valid` | 0.986 (138/140, CI [0.949, 0.996], UCB95 0.995) |
| `quotes_found_in_text` | 0.926 (187/202, CI [0.881, 0.954], UCB95 0.951) |
| `statute_reference_valid_rate` | 1.000 (202/202, CI [0.981, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/202, CI [0.000, 0.019], UCB95 0.013) |
| `outputs_with_foreign_law_terms` | 0.021 (3/140, CI [0.007, 0.061], UCB95 0.052) |
| `foreign_law_citations` | 0.014 (2/140, CI [0.004, 0.051], UCB95 0.042) |
| `quote_to_gold_match` | 0.290 (45/155, CI [0.225, 0.366], UCB95 0.353) |
| `gold_statute_reference_accuracy` | 0.467 (70/150, CI [0.389, 0.546], UCB95 0.534) |
| `input_prompts_truncated` | 0 |
| `prompts_truncated` | 0 |
| `outputs_truncated` | 1 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 0 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 201 |
| `verifier_kept_violations` | 182 |
| `verifier_dropped_violations` | 19 |
| `verifier_duplicates_merged` | 0 |
| `verifier_rejected_breakdown` | `{"fabricated_quote": 19, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 0, "duplicate": 0}` |
| `schema_error_breakdown` | `{"minLength 'evidence_quote'": 1}` |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 25 | 51 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `statutory_engine_no_m06 vs statutory_engine_only` | 23 | 2 | 25 | 16.0000 | 1.94311e-05 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 22 | 36 | 58 | 2.9138 | 0.0869489 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 99 | 65 | 164 | 6.6402 | 0.00975608 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 5 | 14 | 19 | 3.3684 | 0.0635681 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 36 | 6 | 42 | 20.0238 | 2.82888e-06 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 23 | 2 | 25 | 16.0000 | 1.94311e-05 | exact_binomial_two_sided |
| `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 4 | 13 | 17 | 3.7647 | 0.0490417 | exact_binomial_two_sided |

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
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.138 (2/23/2) | 0.000 (0/0/4) | 0.000 (0/0/4) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.811 (15/5/2) | 0.800 (14/4/3) | 0.800 (14/4/3) | 0.811 (15/5/2) | 0.800 (14/4/3) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.207 (3/4/19) | 0.143 (2/4/20) | 0.424 (7/4/15) | 0.471 (8/4/14) | 0.424 (7/4/15) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.457 (8/0/19) | 0.412 (7/0/20) | 0.650 (13/0/14) | 0.683 (14/0/13) | 0.650 (13/0/14) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.645 (10/10/1) | 0.552 (8/10/3) | 0.552 (8/10/3) | 0.645 (10/10/1) | 0.552 (8/10/3) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.875 (21/6/0) | 0.851 (20/6/1) | 0.851 (20/6/1) | 0.875 (21/6/0) | 0.851 (20/6/1) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.200 (2/16/0) | 0.211 (2/15/0) | 0.211 (2/15/0) | 0.200 (2/16/0) | 0.211 (2/15/0) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.683 (14/4/9) | 0.700 (14/3/9) | 0.818 (18/3/5) | 0.800 (18/4/5) | 0.818 (18/3/5) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.526 (5/0/9) | 0.526 (5/0/9) | 0.600 (6/0/8) | 0.600 (6/0/8) | 0.600 (6/0/8) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/8/1) | 0.000 (0/7/1) | 0.000 (0/7/1) | 0.000 (0/8/1) | 0.000 (0/7/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.851 (20/3/4) | 0.744 (16/3/8) | 0.744 (16/3/8) | 0.851 (20/3/4) | 0.744 (16/3/8) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.471 (8/1/17) | 0.424 (7/1/18) | 0.424 (7/1/18) | 0.471 (8/1/17) | 0.424 (7/1/18) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.857 (21/5/2) | 0.809 (19/5/4) | 0.833 (20/5/3) | 0.857 (21/5/2) | 0.833 (20/5/3) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.250 (2/8/4) | 0.143 (1/7/5) | 0.133 (1/8/5) | 0.250 (2/8/4) | 0.133 (1/8/5) |
