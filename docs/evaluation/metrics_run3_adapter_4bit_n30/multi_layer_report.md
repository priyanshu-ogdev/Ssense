# Ssense Multi-Layer Evaluation Report

- **Policies evaluated:** 30
- **Mode:** Full neuro-symbolic (deterministic + SLM)
- **Deterministic runtime:** scl_regex=0.453s, statutory_engine=2.437s

## 1. Layer-by-Layer Comparison

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.039, 0.110] | 0.040 [0.021, 0.060] | 0.520 | 0.163 | 0.000 (0/2) |
| `statutory_engine_only` | 32 | 26 | 224 | 0.552 | 0.125 | 0.204 [0.144, 0.266] | 0.110 [0.081, 0.147] | 0.538 | 0.135 | 0.500 (1/2) |
| `deterministic_combined` | 36 | 26 | 220 | 0.581 | 0.141 | 0.226 [0.165, 0.288] | 0.124 [0.093, 0.160] | 0.546 | 0.158 | 0.500 (1/2) |
| `slm_raw` | 64 | 42 | 192 | 0.604 | 0.250 | 0.354 [0.284, 0.420] | 0.239 [0.186, 0.297] | 0.585 | 0.233 | 1.000 (2/2) |
| `slm_verified` | 59 | 41 | 197 | 0.590 | 0.230 | 0.331 [0.263, 0.398] | 0.228 [0.173, 0.287] | 0.576 | 0.214 | 1.000 (2/2) |
| `ssense_full_neuro_symbolic` | 86 | 65 | 170 | 0.570 | 0.336 | 0.423 [0.362, 0.479] | 0.291 [0.237, 0.351] | 0.606 | 0.252 | 1.000 (2/2) |

## 2. Per-Layer Contribution Attribution

### `deterministic_combined`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `statutory_engine` | 58 | 32 | 26 | 6 | 26 | 26 | 0 |
| `scl_regex` | 10 | 10 | 4 | 6 | 0 | 0 | 0 |

### `ssense_full_neuro_symbolic`

| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `slm_verified` | 100 | 59 | 50 | 9 | 41 | 39 | 2 |
| `statutory_engine` | 58 | 32 | 20 | 12 | 26 | 24 | 2 |
| `scl_regex` | 10 | 10 | 2 | 8 | 0 | 0 | 0 |

## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)

### `adapter_bucket_4bit`

| Metric | Value |
|---|---|
| `valid_json` | 0.987 (148/150, CI [0.953, 0.996], UCB95 0.996) |
| `extracted_json_valid` | 0.987 (148/150, CI [0.953, 0.996], UCB95 0.996) |
| `schema_valid` | 0.827 (124/150, CI [0.758, 0.879], UCB95 0.872) |
| `quotes_found_in_text` | 0.964 (106/110, CI [0.910, 0.986], UCB95 0.984) |
| `statute_reference_valid_rate` | 1.000 (110/110, CI [0.966, 1.000], UCB95 1.000) |
| `out_of_range_citations` | 0.000 (0/110, CI [0.000, 0.034], UCB95 0.024) |
| `outputs_with_foreign_law_terms` | 0.007 (1/150, CI [0.001, 0.037], UCB95 0.029) |
| `quote_to_gold_match` | 0.107 (9/84, CI [0.057, 0.191], UCB95 0.175) |
| `gold_statute_reference_accuracy` | 0.619 (52/84, CI [0.512, 0.716], UCB95 0.701) |
| `prompts_truncated` | 0 |
| `buckets_over_45s` | 0 |
| `rejected_reports` | 1 |
| `repaired_from_keys_count` | 0 |
| `verifier_raw_violations` | 109 |
| `verifier_kept_violations` | 103 |
| `verifier_dropped_violations` | 6 |

## 4. Paired Exact Two-Sided McNemar Tests

| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |
|---|---:|---:|---:|---:|---:|---|
| `deterministic_combined vs scl_regex_only` | 26 | 26 | 52 | 0.0000 | 1 | exact_binomial_two_sided |
| `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs slm_raw` | 28 | 29 | 57 | 0.0000 | 1 | exact_binomial_two_sided |
| `ssense_full_neuro_symbolic vs deterministic_combined` | 50 | 39 | 89 | 1.1236 | 0.289096 | exact_binomial_two_sided |
| `slm_verified vs slm_raw` | 1 | 5 | 6 | 1.5000 | 0.21875 | exact_binomial_two_sided |

## 5. Inference Timing Summary

| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | Trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adapter_bucket_4bit` | 150 | 4.52 | 19.48 | 16.52 | 34.92 | 37.39 | 2478.53 | 1825.7 | 223.7 | 0 | 0 |

## 6. Per-Type F1 Breakdown (Types Present in Gold)

| Violation Type | Gold Support | `scl_regex_only` | `statutory_engine_only` | `deterministic_combined` | `slm_raw` | `slm_verified` | `ssense_full_neuro_symbolic` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 0.000 (0/0/4) | 0.133 (2/24/2) | 0.133 (2/24/2) | 0.000 (0/1/4) | 0.000 (0/1/4) | 0.133 (2/24/2) |
| `CHILD_CONSENT_VIOLATION` | 17 | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.000 (0/0/17) | 0.200 (2/1/15) | 0.200 (2/1/15) | 0.200 (2/1/15) |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.000 (0/0/22) | 0.357 (5/1/17) | 0.357 (5/1/17) | 0.595 (11/4/11) | 0.595 (11/4/11) | 0.700 (14/4/8) |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.312 (5/0/22) | 0.500 (9/0/18) | 0.541 (10/0/17) | 0.303 (5/1/22) | 0.303 (5/1/22) | 0.600 (12/1/15) |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.000 (0/0/11) | 0.667 (10/9/1) | 0.571 (8/9/3) | 0.571 (8/9/3) |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 (0/0/3) |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.091 (1/0/20) | 0.240 (3/1/18) | 0.240 (3/1/18) | 0.308 (4/1/17) |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/3/2) | 0.000 (0/3/2) | 0.000 (0/3/2) |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.000 (0/0/23) | 0.467 (7/0/16) | 0.467 (7/0/16) | 0.424 (7/3/16) | 0.375 (6/3/17) | 0.632 (12/3/11) |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 (0/0/5) |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/0/2) | 0.000 (0/1/2) | 0.000 (0/1/2) | 0.000 (0/1/2) |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.250 (2/0/12) | 0.133 (1/0/13) | 0.250 (2/0/12) | 0.522 (6/3/8) | 0.545 (6/2/8) | 0.545 (6/2/8) |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/0/1) | 0.000 (0/1/1) | 0.000 (0/1/1) | 0.000 (0/1/1) |
| `NOTICE_INADEQUATE` | 24 | 0.154 (2/0/22) | 0.222 (3/0/21) | 0.345 (5/0/19) | 0.077 (1/1/23) | 0.077 (1/1/23) | 0.333 (5/1/19) |
| `PENALTY_AVOIDANCE` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.182 (1/0/9) | 0.182 (1/0/9) | 0.182 (1/0/9) |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.000 (0/0/10) | 0.250 (2/4/8) | 0.250 (2/4/8) | 0.250 (2/4/8) |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.000 (0/0/25) | 0.276 (4/0/21) | 0.214 (3/0/22) | 0.214 (3/0/22) |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.000 (0/0/23) | 0.296 (4/0/19) | 0.296 (4/0/19) | 0.545 (9/1/14) | 0.500 (8/1/15) | 0.667 (12/1/11) |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.000 (0/0/6) | 0.200 (1/3/5) | 0.200 (1/3/5) | 0.200 (1/3/5) |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.000 (0/0/6) | 0.000 (0/1/6) | 0.000 (0/1/6) | 0.308 (2/5/4) | 0.308 (2/5/4) | 0.286 (2/6/4) |
