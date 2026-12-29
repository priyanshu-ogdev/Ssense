# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 30
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.909s, statutory_engine=4.432s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.039, 0.110] | 0.040 [0.021, 0.060] | 0.520 | 0.163 | 0.000 (0/2) |
| `statutory_engine_only` | 32 | 26 | 224 | 0.552 | 0.125 | 0.204 [0.144, 0.266] | 0.110 [0.081, 0.147] | 0.538 | 0.135 | 0.500 (1/2) |
| `deterministic_combined` | 36 | 26 | 220 | 0.581 | 0.141 | 0.226 [0.165, 0.288] | 0.124 [0.093, 0.160] | 0.546 | 0.158 | 0.500 (1/2) |
| `slm_raw` | 34 | 6 | 222 | 0.850 | 0.133 | 0.230 [0.192, 0.269] | 0.135 [0.110, 0.164] | 0.561 | 0.258 | 1.000 (2/2) |
| `slm_verified` | 33 | 6 | 223 | 0.846 | 0.129 | 0.224 [0.185, 0.265] | 0.132 [0.106, 0.162] | 0.559 | 0.253 | 1.000 (2/2) |
| `ssense_full_neuro_symbolic` | 63 | 32 | 193 | 0.663 | 0.246 | 0.359 [0.304, 0.414] | 0.221 [0.185, 0.266] | 0.593 | 0.266 | 1.000 (2/2) |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 58 | 32 | 26 | 6 | 26 | 26 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 39 | 33 | 27 | 6 | 6 | 6 | 0 |
| `statutory_engine` | 58 | 32 | 23 | 9 | 26 | 26 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `base_production`

| Metric | Value |
|---|---|
| `valid_json` | 0.000 (0/30, CI [0.000, 0.114], UCB95 0.083) |
| `extracted_json_valid` | 1.000 (30/30, CI [0.886, 1.000], UCB95 1.000) |
| `schema_valid` | 0.000 (0/30, CI [0.000, 0.114], UCB95 0.083) |
| `quotes_found_in_text` | 0.975 (39/40, CI [0.871, 0.996], UCB95 0.994) |
| `statute_reference_valid_rate` | 1.000 (40/40, CI [0.912, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/40, CI [0.000, 0.088], UCB95 0.063) |
| `outputs_with_foreign_law_terms` | 0.000 (0/30, CI [0.000, 0.114], UCB95 0.083) |
| `quote_to_gold_match` | 0.137 (7/51, CI [0.068, 0.257], UCB95 0.235) |
| `gold_statute_reference_accuracy` | 0.843 (43/51, CI [0.720, 0.918], UCB95 0.909) |
| `prompts_truncated` | 0 |
| `buckets_over_45s` | 29 |
| `rejected_reports` | 0 |
| `repaired_from_keys_count` | 29 |
| `verifier_raw_violations` | 40 |
| `verifier_kept_violations` | 39 |
| `verifier_dropped_violations` | 1 |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 26 | 52 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 30 | 27 | 57 | 0.0702 | 0.791366 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 27 | 6 | 33 | 12.1212 | 0.000324063 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 0 | 1 | 1 | 0.0000 | 1 | exact_binomial_two_sided |

## 5. Inference Timing Summary

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_production` | 30 | 15.25 | 72.78 | 91.52 | 219.47 | 276.80 | 2745.72 | 1871.9 | 122.2 | 29 | 0 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.133 (2/24/2) | 0.133 (2/24/2) | 0.000 (0/0/4) | 0.000 (0/0/4) | 0.133 (2/24/2) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.087 (1/0/21) | 0.087 (1/0/21) | 0.414 (6/1/16) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.526 (10/1/17) | 0.526 (10/1/17) | 0.698 (15/1/12) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.429 (3/0/8) | 0.429 (3/0/8) | 0.429 (3/0/8) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.414 (6/2/15) | 0.414 (6/2/15) | 0.414 (6/2/15) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.083 (1/0/22) | 0.083 (1/0/22) | 0.516 (8/0/15) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.250 (2/0/12) | 0.250 (2/0/12) | 0.444 (4/0/10) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.214 (3/1/21) | 0.214 (3/1/21) | 0.485 (8/1/16) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.387 (6/0/19) | 0.333 (5/0/20) | 0.333 (5/0/20) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.083 (1/0/22) | 0.083 (1/0/22) | 0.357 (5/0/18) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.222 (1/2/5) | 0.222 (1/2/5) | 0.200 (1/3/5) |
