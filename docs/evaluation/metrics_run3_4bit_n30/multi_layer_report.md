# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 30
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.462s, statutory_engine=2.503s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.039, 0.110] | 0.040 [0.021, 0.060] | 0.520 | 0.163 | 0.000 (0/2) |
| `statutory_engine_only` | 32 | 26 | 224 | 0.552 | 0.125 | 0.204 [0.144, 0.266] | 0.110 [0.081, 0.147] | 0.538 | 0.135 | 0.500 (1/2) |
| `deterministic_combined` | 36 | 26 | 220 | 0.581 | 0.141 | 0.226 [0.165, 0.288] | 0.124 [0.093, 0.160] | 0.546 | 0.158 | 0.500 (1/2) |
| `slm_raw` | 130 | 86 | 126 | 0.602 | 0.508 | 0.551 [0.499, 0.598] | 0.339 [0.309, 0.384] | 0.672 | 0.361 | 1.000 (2/2) |
| `slm_verified` | 110 | 77 | 146 | 0.588 | 0.430 | 0.497 [0.436, 0.555] | 0.302 [0.269, 0.348] | 0.641 | 0.311 | 1.000 (2/2) |
| `ssense_full_neuro_symbolic` | 130 | 102 | 126 | 0.560 | 0.508 | 0.533 [0.470, 0.593] | 0.347 [0.309, 0.401] | 0.657 | 0.322 | 1.000 (2/2) |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 58 | 32 | 26 | 6 | 26 | 26 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 187 | 110 | 94 | 16 | 77 | 76 | 1 |
| `statutory_engine` | 58 | 32 | 17 | 15 | 26 | 25 | 1 |
| `scl_regex` | 10 | 10 | 0 | 10 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `base_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.993 (149/150, CI [0.963, 0.999], UCB95 0.999) |
| `extracted_json_valid` | 0.993 (149/150, CI [0.963, 0.999], UCB95 0.999) |
| `schema_valid` | 0.987 (148/150, CI [0.953, 0.996], UCB95 0.996) |
| `quotes_found_in_text` | 0.931 (202/217, CI [0.889, 0.958], UCB95 0.954) |
| `statute_reference_valid_rate` | 1.000 (217/217, CI [0.983, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/217, CI [0.000, 0.017], UCB95 0.012) |
| `outputs_with_foreign_law_terms` | 0.020 (3/150, CI [0.007, 0.057], UCB95 0.049) |
| `quote_to_gold_match` | 0.295 (43/146, CI [0.227, 0.373], UCB95 0.360) |
| `gold_statute_reference_accuracy` | 0.440 (62/141, CI [0.360, 0.522], UCB95 0.509) |
| `prompts_truncated` | 0 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 0 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 216 |
| `verifier_kept_violations` | 187 |
| `verifier_dropped_violations` | 29 |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 26 | 52 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 26 | 42 | 68 | 3.3088 | 0.0681187 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 94 | 76 | 170 | 1.7000 | 0.192136 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 9 | 20 | 29 | 3.4483 | 0.0614283 | exact_binomial_two_sided |

## 5. Inference Timing Summary

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_bucket_4bit` | 150 | 4.41 | 15.85 | 18.10 | 28.16 | 37.59 | 2714.38 | 1825.7 | 463.1 | 0 | 0 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.133 (2/24/2) | 0.133 (2/24/2) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.133 (2/24/2) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.811 (15/5/2) | 0.800 (14/4/3) | 0.800 (14/4/3) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.194 (3/6/19) | 0.138 (2/5/20) | 0.412 (7/5/15) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.457 (8/0/19) | 0.412 (7/0/20) | 0.650 (13/0/14) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.625 (10/11/1) | 0.500 (7/10/4) | 0.500 (7/10/4) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/1/3) | 0.000 (0/1/3) | 0.000 (0/1/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.840 (21/8/0) | 0.816 (20/8/1) | 0.816 (20/8/1) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.190 (2/17/0) | 0.200 (2/16/0) | 0.200 (2/16/0) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.651 (14/6/9) | 0.667 (14/5/9) | 0.783 (18/5/5) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.500 (5/1/9) | 0.421 (4/1/10) | 0.500 (5/1/9) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/8/1) | 0.000 (0/7/1) | 0.000 (0/7/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.816 (20/5/4) | 0.683 (14/3/10) | 0.714 (15/3/9) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.471 (8/1/17) | 0.323 (5/1/20) | 0.323 (5/1/20) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.824 (21/7/2) | 0.776 (19/7/4) | 0.800 (20/7/3) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.222 (2/10/4) | 0.125 (1/9/5) | 0.118 (1/10/5) |
