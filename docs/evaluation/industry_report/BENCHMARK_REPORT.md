# Ssense DPDP Act 2023 — Industry Legal-AI Benchmark Report

> **Generated:** `2026-12-28T14:21:49.399286+00:00` | **Schema:** `v1.0.0`
> **Label Provenance:** PROVISIONAL AI-assisted draft labels (draft_labels_merged_n28.json) — NOT blind human gold
> **Hardware & Quantization:** `N/A` | `torch N/A` | `quant=4bit` | `max_length=4096` | `max_new_tokens=1024`
> **Corpus:** `28` valid policies (excluded artifacts: `['p008.txt', 'p010.txt']`), `256` unique `(policy, type)` pairs, `20/26` schema classes present, `0` clean policies.
> **Training/Test Overlap Audit:** Training .jsonl files absent on disk; train/test overlap check cannot be performed.
> **Human Dual Annotation (κ):** **Pending (not yet executed)** — eval/labeller_a.json and eval/labeller_b.json are empty/missing; eval/gold.json absent.

### SHA-256 Run Manifest Verification

| Manifest | Variant | Quant | Policies Verified | Mismatch | Missing | Adapter SHA | Server Code Status |
|---|---|---|---:|---:|---:|---|---|
| `eval/run1/base_production.manifest.json` | `base` | `default` | 30/30 | 0 | 0 | `N/A` | 5 modified: main.py, security.py, audit_corrector.py, engine.py, dpdp_schema.json |
| `eval/run1/adapter_production.manifest.json` | `adapter` | `default` | 30/30 | 0 | 0 | `VERIFIED` | 5 modified: main.py, security.py, audit_corrector.py, engine.py, dpdp_schema.json |
| `eval/run2_option_a/base_production.manifest.json` | `base` | `default` | 30/30 | 0 | 0 | `N/A` | 5 modified: main.py, security.py, audit_corrector.py, engine.py, dpdp_schema.json |
| `eval/run2_option_a/adapter_production.manifest.json` | `adapter` | `default` | 30/30 | 0 | 0 | `VERIFIED` | 5 modified: main.py, security.py, audit_corrector.py, engine.py, dpdp_schema.json |
| `eval/run3_multilayer_4bit_1024/base_bucket_4bit.manifest.json` | `base` | `4bit` | 30/30 | 0 | 0 | `N/A` | 5 modified: main.py, security.py, audit_corrector.py, clause_router.py, dpdp_schema.json |
| `eval/run3_multilayer_4bit_1024/adapter_bucket_4bit.manifest.json` | `adapter` | `4bit` | 30/30 | 0 | 0 | `VERIFIED` | 5 modified: main.py, security.py, audit_corrector.py, clause_router.py, dpdp_schema.json |
| `eval/sota_baselines/Qwen__Qwen3.5-4B_bucket_4bit.manifest.json` | `None` | `4bit` | 28/28 | 0 | 0 | `N/A` | ALL VERIFIED |

---

## Pillar 1: Multi-Label Classification (`run1` → `run2` → `run3`)

Severity-weighted `Sev-F1^ω` weights source: `ml/evals/metrics.py::VIOLATION_SEVERITY_MAP+SEVERITY_WEIGHTS`.

| Run | Condition | TP | FP | FN | P | R | Micro-F1 [95% CI] | Macro-F1 [95% CI] | Sev-F1^ω | BalAcc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run1` | `rules_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 | 0.040 | 0.077 | 0.520 | 0.160 |
| `run1` | `adapter_production/model` | 7 | 0 | 249 | 1.000 | 0.027 | 0.053 | 0.038 | 0.057 | 0.514 | 0.134 |
| `run1` | `adapter_production/model+rules` | 17 | 0 | 239 | 1.000 | 0.066 | 0.125 | 0.077 | 0.129 | 0.533 | 0.210 |
| `run1` | `base_production/model` | 46 | 25 | 210 | 0.648 | 0.180 | 0.281 | 0.141 | 0.294 | 0.563 | 0.204 |
| `run1` | `base_production/model+rules` | 54 | 25 | 202 | 0.684 | 0.211 | 0.322 | 0.167 | 0.335 | 0.579 | 0.243 |
| `run2` | `rules_only` | 2 | 0 | 254 | 1.000 | 0.008 | 0.016 | 0.008 | 0.012 | 0.504 | 0.071 |
| `run2` | `adapter_production/model` | 4 | 2 | 252 | 0.667 | 0.016 | 0.031 | 0.046 | 0.031 | 0.506 | 0.060 |
| `run2` | `adapter_production/model+rules` | 6 | 2 | 250 | 0.750 | 0.023 | 0.045 | 0.054 | 0.043 | 0.510 | 0.088 |
| `run2` | `base_production/model` | 0 | 0 | 256 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| `run2` | `base_production/model+rules` | 2 | 0 | 254 | 1.000 | 0.008 | 0.016 | 0.008 | 0.012 | 0.504 | 0.071 |
| `run3_base` | `scl_regex_only` | 10 | 0 | 246 | 1.000 | 0.039 | 0.075 [0.040, 0.110] | 0.040 [0.022, 0.060] | 0.077 | 0.520 | 0.160 |
| `run3_base` | `statutory_engine_only` | 32 | 25 | 224 | 0.561 | 0.125 | 0.204 [0.146, 0.267] | 0.110 [0.082, 0.144] | 0.194 | 0.536 | 0.128 |
| `run3_base` | `statutory_engine_no_m06` | 30 | 2 | 226 | 0.938 | 0.117 | 0.208 [0.147, 0.277] | 0.103 [0.076, 0.137] | 0.198 | 0.556 | 0.263 |
| `run3_base` | `deterministic_combined` | 36 | 25 | 220 | 0.590 | 0.141 | 0.227 [0.168, 0.288] | 0.124 [0.094, 0.159] | 0.215 | 0.544 | 0.151 |
| `run3_base` | `slm_raw` | 130 | 71 | 126 | 0.647 | 0.508 | 0.569 [0.523, 0.613] | 0.351 [0.322, 0.396] | 0.567 | 0.679 | 0.382 |
| `run3_base` | `slm_verified` | 111 | 64 | 145 | 0.634 | 0.434 | 0.515 [0.459, 0.570] | 0.316 [0.285, 0.365] | 0.513 | 0.649 | 0.333 |
| `run3_base` | `ssense_full_neuro_symbolic` | 131 | 88 | 125 | 0.598 | 0.512 | 0.552 [0.496, 0.606] | 0.361 [0.326, 0.416] | 0.542 | 0.663 | 0.339 |
| `run3_base` | `ssense_active_neuro_symbolic` | 146 | 71 | 110 | 0.673 | 0.570 | 0.617 [0.566, 0.664] | 0.385 [0.354, 0.439] | 0.616 | 0.710 | 0.438 |
| `run3_base` | `ssense_active_neuro_symbolic_verified` | 129 | 65 | 127 | 0.665 | 0.504 | 0.573 [0.514, 0.629] | 0.354 [0.320, 0.407] | 0.571 | 0.683 | 0.395 |
| `run3_adapter` | `slm_raw` | 64 | 32 | 192 | 0.667 | 0.250 | 0.364 [0.297, 0.432] | 0.247 [0.195, 0.307] | 0.364 | 0.591 | 0.257 |
| `run3_adapter` | `slm_verified` | 59 | 31 | 197 | 0.656 | 0.230 | 0.341 [0.274, 0.408] | 0.235 [0.181, 0.295] | 0.342 | 0.582 | 0.239 |
| `run3_adapter` | `ssense_full_neuro_symbolic` | 86 | 54 | 170 | 0.614 | 0.336 | 0.434 [0.378, 0.489] | 0.299 [0.248, 0.361] | 0.422 | 0.611 | 0.268 |
| `run3_adapter` | `ssense_active_neuro_symbolic` | 89 | 33 | 167 | 0.730 | 0.348 | 0.471 [0.416, 0.526] | 0.303 [0.256, 0.363] | 0.463 | 0.639 | 0.355 |
| `run3_adapter` | `ssense_active_neuro_symbolic_verified` | 84 | 32 | 172 | 0.724 | 0.328 | 0.452 [0.395, 0.508] | 0.292 [0.245, 0.353] | 0.445 | 0.630 | 0.340 |
| `qwen35_4b` | `slm_raw` | 107 | 66 | 149 | 0.618 | 0.418 | 0.499 [0.445, 0.548] | 0.376 [0.330, 0.428] | 0.494 | 0.639 | 0.312 |
| `qwen35_4b` | `slm_verified` | 104 | 63 | 152 | 0.623 | 0.406 | 0.492 [0.435, 0.544] | 0.373 [0.326, 0.427] | 0.486 | 0.636 | 0.310 |
| `qwen35_4b` | `ssense_full_neuro_symbolic` | 119 | 86 | 137 | 0.580 | 0.465 | 0.516 [0.461, 0.566] | 0.404 [0.358, 0.457] | 0.504 | 0.641 | 0.300 |
| `qwen35_4b` | `ssense_active_neuro_symbolic` | 120 | 68 | 136 | 0.638 | 0.469 | 0.541 [0.484, 0.592] | 0.399 [0.355, 0.453] | 0.535 | 0.662 | 0.354 |
| `qwen35_4b` | `ssense_active_neuro_symbolic_verified` | 117 | 65 | 139 | 0.643 | 0.457 | 0.534 [0.475, 0.587] | 0.397 [0.351, 0.450] | 0.528 | 0.660 | 0.352 |

### Paired Two-Sided Exact McNemar Tests

| Run | Comparison | b | c | Discordant | Chi2_cc | p (two-sided) |
|---|---|---:|---:|---:|---:|---:|
| `run1` | `adapter_model_vs_base_model` | 28 | 42 | 70 | 2.4143 | 0.119609 |
| `run1` | `adapter_full_vs_base_full` | 28 | 40 | 68 | 1.7794 | 0.181810 |
| `run1` | `adapter_full_vs_rules_only` | 7 | 0 | 7 | 5.1429 | 0.015625 |
| `run1` | `adapter_full_vs_adapter_model` | 10 | 0 | 10 | 8.1000 | 0.001953 |
| `run3_unified` | `base_raw vs adapter_raw` | 106 | 77 | 183 | 4.2842 | 0.038178 |
| `run3_unified` | `base_raw+scl+se_no_m06 vs adapter_raw+scl+se_no_m06` | 92 | 71 | 163 | 2.4540 | 0.116954 |
| `run3_unified` | `base_raw+scl+se_no_m06 vs base_raw` | 16 | 0 | 16 | 14.0625 | 0.000031 |
| `run3_unified` | `dual_raw (base U adapter) vs base_raw` | 24 | 16 | 40 | 1.2250 | 0.268187 |
| `run3_unified` | `dual_raw+scl+se_no_m06 vs base_raw+scl+se_no_m06` | 19 | 16 | 35 | 0.1143 | 0.735879 |
| `run3_unified` | `adapter_raw+scl+se_no_m06 vs adapter_raw` | 25 | 1 | 26 | 20.3462 | 0.000001 |
| `run3_base_ml` | `deterministic_combined vs scl_regex_only` | 26 | 25 | 51 | 0.0000 | 1.000000 |
| `run3_base_ml` | `deterministic_combined vs statutory_engine_only` | 4 | 0 | 4 | 2.2500 | 0.125000 |
| `run3_base_ml` | `statutory_engine_no_m06 vs statutory_engine_only` | 23 | 2 | 25 | 16.0000 | 0.000019 |
| `run3_base_ml` | `ssense_full_neuro_symbolic vs slm_raw` | 24 | 40 | 64 | 3.5156 | 0.059941 |
| `run3_base_ml` | `ssense_full_neuro_symbolic vs deterministic_combined` | 95 | 63 | 158 | 6.0823 | 0.013401 |
| `run3_base_ml` | `slm_verified vs slm_raw` | 7 | 19 | 26 | 4.6538 | 0.028959 |
| `run3_base_ml` | `ssense_active_neuro_symbolic vs ssense_full_neuro_symbolic` | 40 | 8 | 48 | 20.0208 | 0.000003 |
| `run3_base_ml` | `ssense_active_neuro_symbolic_verified vs ssense_full_neuro_symbolic` | 23 | 2 | 25 | 16.0000 | 0.000019 |
| `run3_base_ml` | `ssense_active_neuro_symbolic_verified vs ssense_active_neuro_symbolic` | 6 | 17 | 23 | 4.3478 | 0.034690 |

---

## Pillar 2: Silence & Safe-Harbor Diagnostics

### `DPDP-M06` Breach-Notice Omission vs. Active-Claim Statutory Rules

| Variant | TP Δ | FP Δ | Precision | Micro-F1 | MCC |
|---|---:|---:|---:|---:|---:|
| `statutory_engine_all` (with `DPDP-M06`) | +2 | +23 | 0.561 | 0.204 | 0.128 |
| `statutory_engine_no_m06` (active-claim only) | 0 | 0 | 0.938 | 0.208 | 0.263 |

`BREACH_NOTIFICATION_FAILURE` with `DPDP-M06` enabled: TP=2, FP=23, FN=2, F1=0.138.

- **Clean-policy FA (real violation-free policies):** `clean_policies_count = 0` (no truly violation-free policy in primary corpus; cannot report empirical clean-policy FPR until clean gold policies are added).

### Scrape-Artifact False Positives (`N=30` minus `N=28`, non-policy stubs `p008`/`p010`)

| System | FP (`N=28`) | FP (`N=30`) | Extra FP on 2 Artifacts |
|---|---:|---:|---:|
| `run1/base_model` | 25 | 28 | +3 |
| `run1/adapter_model` | 0 | 0 | +0 |
| `run3/base_slm_raw` | 71 | 86 | +15 |
| `run3/adapter_slm_raw` | 32 | 42 | +10 |
| `run3/statutory_engine` | 25 | 26 | +1 |

- **APLiance 16-Attribute Parity (`eval/apliance_parity/`):** **Pending (not yet executed)** — run `scripts/eval_apliance_parity.py export-schema`, `run`, and `score` to populate.

---

## Pillar 3: Verbatim Evidence Grounding (`VEGA`, `EQHR`)

| Run / Variant | VEGA (Full Policy) | EQHR (1 − VEGA) | Quote-to-Gold Match | Gold Statute Ref Acc |
|---|---|---|---|---|
| `run1/adapter_production` | 0.818 (9/11, [0.523, 0.949]) | 0.182 (2/11, [0.051, 0.477]) | — | — |
| `run1/base_production` | 0.907 (68/75, [0.820, 0.954]) | 0.093 (7/75, [0.046, 0.180]) | — | — |
| `run2/adapter_production` | 1.000 (12/12, [0.757, 1.000]) | 0.000 (0/12, [0.000, 0.242]) | — | — |
| `run2/base_production` | 0.973 (36/37, [0.862, 0.995]) | 0.027 (1/37, [0.005, 0.138]) | — | — |
| `run3/base_bucket_4bit` | 0.926 (187/202, [0.881, 0.954]) | 0.074 (15/202, [0.046, 0.119]) | 0.289 (43/149, [0.222, 0.366]) | 0.444 (64/144, [0.366, 0.526]) |
| `run3/adapter_bucket_4bit` | 0.960 (95/99, [0.901, 0.984]) | 0.040 (4/99, [0.016, 0.099]) | 0.107 (9/84, [0.057, 0.191]) | 0.619 (52/84, [0.512, 0.716]) |
| `sota/qwen35_4b_bucket_4bit` | 0.989 (184/186, [0.962, 0.997]) | 0.011 (2/186, [0.003, 0.038]) | 0.286 (42/147, [0.219, 0.363]) | 0.819 (118/144, [0.749, 0.874]) |

---

## Pillar 4: Statutory Fidelity, Jurisdiction & Schema (`PCVR`, `SHR`, `SCR`)

| Run / Variant | PCVR (Rule 23) | SHR (1 − PCVR) | Out-of-Range | Foreign Lexical | Foreign Citations | Raw JSON | Extracted/Prefill JSON | Strict Schema (pre-repair) |
|---|---|---|---|---|---:|---|---|---|
| `run1/adapter_production` | 1.000 (14/14, [0.785, 1.000]) | 0.000 (0/14, [0.000, 0.215]) | 0.000 (0/14, [0.000, 0.215]) | 0.000 (0/28, [0.000, 0.121]) | — | 0.000 (0/28, [0.000, 0.121]) | 0.964 (27/28, [0.823, 0.994]) | 0.000 (0/28, [0.000, 0.121]) |
| `run1/base_production` | 1.000 (75/75, [0.951, 1.000]) | 0.000 (0/75, [0.000, 0.049]) | 0.000 (0/75, [0.000, 0.049]) | 0.000 (0/28, [0.000, 0.121]) | — | 0.000 (0/28, [0.000, 0.121]) | 0.929 (26/28, [0.774, 0.980]) | 0.000 (0/28, [0.000, 0.121]) |
| `run2/adapter_production` | 0.923 (12/13, [0.667, 0.986]) | 0.077 (1/13, [0.014, 0.333]) | 0.077 (1/13, [0.014, 0.333]) | 0.000 (0/28, [0.000, 0.121]) | — | 0.000 (0/28, [0.000, 0.121]) | 0.929 (26/28, [0.774, 0.980]) | 0.000 (0/28, [0.000, 0.121]) |
| `run2/base_production` | 1.000 (37/37, [0.906, 1.000]) | 0.000 (0/37, [0.000, 0.094]) | 0.000 (0/37, [0.000, 0.094]) | 0.000 (0/28, [0.000, 0.121]) | — | 0.000 (0/28, [0.000, 0.121]) | 1.000 (28/28, [0.879, 1.000]) | 0.000 (0/28, [0.000, 0.121]) |
| `run3/base_bucket_4bit` | 1.000 (202/202, [0.981, 1.000]) | 0.000 (0/202, [0.000, 0.019]) | 0.000 (0/202, [0.000, 0.019]) | 0.021 (3/140, [0.007, 0.061]) | 0 | 0.993 (139/140, [0.961, 0.999]) | 0.993 (139/140, [0.961, 0.999]) | 0.986 (138/140, [0.949, 0.996]) |
| `run3/adapter_bucket_4bit` | 1.000 (99/99, [0.963, 1.000]) | 0.000 (0/99, [0.000, 0.037]) | 0.000 (0/99, [0.000, 0.037]) | 0.007 (1/140, [0.001, 0.039]) | 0 | 0.986 (138/140, [0.949, 0.996]) | 0.986 (138/140, [0.949, 0.996]) | 0.836 (117/140, [0.766, 0.888]) |
| `sota/qwen35_4b_bucket_4bit` | 1.000 (187/187, [0.980, 1.000]) | 0.000 (0/187, [0.000, 0.020]) | 0.000 (0/187, [0.000, 0.020]) | 0.050 (7/140, [0.024, 0.100]) | 7 | 0.914 (128/140, [0.856, 0.950]) | 0.914 (128/140, [0.856, 0.950]) | 0.914 (128/140, [0.856, 0.950]) |

- Raw lexical foreign-law mentions in `run3/base` (inspect for disclaimers vs. citations): `p021.txt:rights_and_grievance` (ccpa); `p025.txt:sharing_legitimate_and_xborder` (gdpr); `p029.txt:sharing_legitimate_and_xborder` (california consumer,ccpa)

- Raw lexical foreign-law mentions in `run3/adapter` (inspect for disclaimers vs. citations): `p019.txt:sharing_legitimate_and_xborder` (gdpr)

### Schema & JSON Error Breakdown

- **`run1`:** `{"adapter_production": {"total_chunks": 30, "prefill_brace_needed": 30, "zero_violations_in_valid_json": 22, "json_decode_errors": {"JSONDecodeError: Expecting value: line 8 column 25 (char 818)": 1}, "top_schema_validation_errors": {"<root>: 'subtlety_score' is a required property": 26, "<root>: 'global_legal_reasoning' is a required property": 2, "<root>: Additional properties are not allowed ('`
- **`run2`:** `{"adapter_production": {"total_chunks": 30, "prefill_brace_needed": 30, "zero_violations_in_valid_json": 20, "json_decode_errors": {"JSONDecodeError: Expecting property name enclosed in double quotes: line 15 column 1 (char 988)": 1, "JSONDecodeError: Expecting value: line 10 column 25 (char 809)": 1}, "top_schema_validation_errors": {"<root>: 'subtlety_score' is a required property": 25, "violati`
- **`run3_n28`:** `{"base": {"json_errors": [{"policy": "p011.txt", "bucket_id": "retention_and_erasure", "error": "Unterminated string starting at: line 43 column 37 (char 4855)"}], "schema_key_errors": {}}, "adapter": {"json_errors": [{"policy": "p024.txt", "bucket_id": "rights_and_grievance", "error": "Expecting ',' delimiter: line 1 column 1298 (char 1297)"}, {"policy": "p026.txt", "bucket_id": "notice_and_conse`

---

## Pillar 5: Per-Violation-Type Coverage & Complementarity

Raw F1 wins across `20` present classes: **Base=8**, **Adapter=7**, **Tie=0**, **Both 0=5**.
Raw TP complementarity: **Shared TP=39**, **Base-only TP=90**, **Adapter-only TP=24** (FP: Shared=16, Base-only=53, Adapter-only=16).

| Violation Type | Gold N | Wt | Adapter Raw F1 (TP/FP/FN) | Base Raw F1 (TP/FP/FN) | Base+NS F1 | Dual+NS F1 | Raw Winner |
|---|---:|---:|---:|---:|---:|---:|---|
| `BREACH_NOTIFICATION_FAILURE` | 4 | 1.0 | 0.000 (0/1/4) | 0.000 (0/0/4) | 0.000 | 0.000 | Both 0 |
| `CHILD_CONSENT_VIOLATION` | 17 | 1.0 | 0.200 (2/1/15) | 0.811 (15/5/2) | 0.811 | 0.811 | Base |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 0.8 | 0.571 (10/3/12) | 0.207 (3/4/19) | 0.471 | 0.714 | Adapter |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 0.8 | 0.312 (5/0/22) | 0.457 (8/0/19) | 0.683 | 0.714 | Base |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 0.8 | 0.690 (10/8/1) | 0.645 (10/10/1) | 0.645 | 0.647 | Adapter |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0.6 | 0.000 (0/0/3) | 0.000 (0/0/3) | 0.000 | 0.000 | Both 0 |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 0.8 | 0.250 (3/0/18) | 0.851 (20/6/1) | 0.851 | 0.851 | Base |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 0.6 | 0.000 (0/2/2) | 0.200 (2/16/0) | 0.200 | 0.191 | Base |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 0.6 | 0.424 (7/3/16) | 0.683 (14/4/9) | 0.800 | 0.851 | Base |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0.8 | 0.000 (0/0/5) | 0.000 (0/0/5) | 0.000 | 0.000 | Both 0 |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0.4 | 0.000 (0/1/2) | 0.000 (0/0/2) | 0.000 | 0.000 | Both 0 |
| `LEGITIMATE_USES_ABUSE` | 14 | 0.8 | 0.545 (6/2/8) | 0.526 (5/0/9) | 0.600 | 0.667 | Adapter |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0.6 | 0.000 (0/1/1) | 0.000 (0/7/1) | 0.000 | 0.000 | Both 0 |
| `NOTICE_INADEQUATE` | 24 | 0.6 | 0.080 (1/0/23) | 0.851 (20/3/4) | 0.851 | 0.851 | Base |
| `PENALTY_AVOIDANCE` | 10 | 0.8 | 0.182 (1/0/9) | 0.000 (0/0/10) | 0.000 | 0.182 | Adapter |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 0.6 | 0.267 (2/3/8) | 0.182 (1/0/9) | 0.182 | 0.267 | Adapter |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 0.8 | 0.276 (4/0/21) | 0.471 (8/1/17) | 0.471 | 0.514 | Base |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 0.6 | 0.562 (9/0/14) | 0.857 (21/5/2) | 0.857 | 0.857 | Base |
| `SCOPE_APPLICATION_EVASION` | 6 | 0.8 | 0.200 (1/3/5) | 0.000 (0/0/6) | 0.000 | 0.200 | Adapter |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0.8 | 0.333 (2/4/4) | 0.250 (2/8/4) | 0.250 | 0.421 | Adapter |

### Absent Schema Classes (`gold_n = 0`, 6 classes)

| Violation Type | Base Raw FP | Adapter Raw FP |
|---|---:|---:|
| `ALGORITHMIC_PROFILING_SDF` | 0 | 0 |
| `APPEAL_PROCESS_VIOLATION` | 0 | 0 |
| `BOARD_COMPLIANCE_VIOLATION` | 0 | 0 |
| `CONSENT_MANAGER_OBSTRUCTION` | 0 | 0 |
| `SDF_DATA_LOCALIZATION_VIOLATION` | 0 | 0 |
| `SDF_OBLIGATIONS_MISSING` | 0 | 0 |

---

## Pillar 6: Sovereign Edge Hardware, Latency & Scalability

- **Cloud egress (local offline inference architecture):** `0 bytes`
- **Deterministic layer total runtime (`N=28`):** `scl_regex=0.4392s`, `statutory_engine=2.3968s`.
- **GPU VRAM telemetry (nvidia-smi, 8GiB cap smoke):** min `660.0 MiB`, avg `9009.5 MiB`, max `9617.0 MiB`.

| Run / Granularity | N | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | Trunc (In/Out) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run1/adapter (per-section)` | — | 198.37 | 229.27 | 260.04 | 393.03 | 412.00 | — | — | — | — |
| `run1/base (per-section)` | — | 67.44 | 193.15 | 185.40 | 267.56 | 318.49 | — | — | — | — |
| `run2/adapter (per-section)` | — | 317.41 | 346.01 | 383.63 | 536.06 | 548.63 | — | — | — | — |
| `run2/base (per-section)` | — | 15.25 | 72.78 | 91.52 | 219.47 | 276.80 | — | — | — | — |
| `run3/base (per-bucket)` | 150 | 4.41 | 15.85 | 18.10 | 28.16 | 37.59 | 2714.4 | 1825.7 | 463.1 | 0/1 |
| `run3/base (per-policy E2E)` | 30 | 69.51 | 91.87 | 90.48 | 108.08 | 112.34 | 2714.4 | — | — | — |
| `run3/adapter (per-bucket)` | 150 | 4.52 | 19.48 | 16.52 | 34.92 | 37.39 | 2478.5 | 1825.7 | 223.7 | 0/0 |
| `run3/adapter (per-policy E2E)` | 30 | 40.59 | 77.22 | 82.62 | 130.70 | 151.29 | 2478.5 | — | — | — |
| `sota/Qwen__Qwen3.5-4B_bucket_4bit (per-bucket)` | 140 | 8.70 | 34.09 | 36.36 | 65.04 | 66.59 | 5090.0 | 1858.7 | 561.7 | 0/12 |
| `sota/Qwen__Qwen3.5-4B_bucket_4bit (per-policy E2E)` | 28 | 120.76 | 180.51 | 181.79 | 234.82 | 237.39 | 5090.0 | — | — | — |

---

## Optional Benchmark Suites Status

| Suite | Status | Artifacts Found |
|---|---|---|
| Human Dual Annotation (κ) | **Pending (not yet executed)** | eval/labeller_a.json and eval/labeller_b.json are empty/missing; eval/gold.json absent. |
| APLiance 16-Attr Parity (`eval/apliance_parity/`) | **Pending (not yet executed)** | apliance_16_base_attributes.json |
| Commercial API Baseline (`eval/commercial_baseline/`) | **Pending (not yet executed)** | — |
| RAG Retrieval Eval (`eval/rag/`) | **Pending (not yet executed)** | — |
| Security Adversarial Run (`eval/security/`) | **Pending (not yet executed)** | — |

---

## Literature Context (Cross-Benchmark — NOT Directly Comparable)

# Literature & Benchmark Comparison Matrix — Ssense DPDP Act 2023 Legal AI

> **Verification Policy:** Every metric, sample count, citation, and URL below was verified directly against primary sources (arXiv HTML manuscripts, official GitHub repositories/READMEs, ACL Anthology entries, and Oxford Academic / Springer DOI records) on **2026-12-28**. Where a primary source does not report a metric (or only displays it inside a figure without a numeric table), this document marks it `N/R` (not reported) rather than estimating or copying secondary-source summaries. No unverified draft numbers from older versions of `ssense_dpdp.md` are reproduced here.

---

## Table 1: Master Benchmark & Metrics Comparison Matrix

| Paper | Venue / Year | Jurisdiction & Law | Task | Dataset Size | Model(s) Evaluated | Primary Verified Metrics | Open Data / Code URL | Comparability vs. Ssense |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **APLiance** (Dhakar, Sinha & Sural) | arXiv:2604.10832 (Apr 2026) [cs.CR] | India — **DPDP Act 2023** (Secs. 1–7) | Policy→ABAC base-attribute extraction (`true`/`false`/`unknown`) + rule-based compliance check | **25** anonymized policies × 16 base attrs = **400** `(policy, attr)` pairs | `gpt-5.4-mini` (zero-shot, no fine-tuning); direct-prompting ablation | Overall Acc **94.50%** (378/400; TP=272, TN=106, FP=11, FN=11), P=**96.11%**, R=**96.11%**. *Recomputed audit:* **9/16** attrs zero-variance (225/400 = **56.25%**); **majority-class dummy = 376/400 (94.00%)**. Hard attrs: `consent_is_unambiguous` Acc 0.64, P 0.25, R 0.1429, F1 **0.1818**, BalAcc **0.4881**, MCC **−0.0292**; `easy_consent_withdrawal` Acc 0.76, P 0.5714, R 0.5714, F1 **0.5714**, BalAcc **0.7024**, MCC **0.4048** (see §1.1) | Backend + `all_attributes_list.json`: https://github.com/ajaydhaked/privacy-policy-compliance-model-backend<br>Extension: https://github.com/ajaydhaked/privacy-policy-compliance-extension<br>*(Annotated 25-policy corpus NOT released)* | **Direct peer** (same statute: DPDP Act 2023). Different attribute schema & cloud API LLM (`gpt-5.4-mini`) vs. Ssense local edge model. Direct score comparison requires evaluating Ssense on the same 16-attr schema (ideally on an independently labeled public DPDP test set). |
| **Cory et al.** | **PoPETs 2026(1)**, pp. 509–528; arXiv:2503.10727 | EU — **GDPR** (Arts. 13 & 14) | Two-stage LLM passage + **word/span-level** transparency annotation (21 requirements) with self-correction | **703,791** English policies crawled; **200** manually annotated policies (gold benchmark) | GPT-4o, GPT-4o-mini, Llama-3.3-70B, Qwen-2.5-72B, DeepSeek-R1-70B, Gemma-2-27B, Phi-4-14B, Mixtral-8x22B | Table 4 — Best (`gpt-4o`, Annotation / Self-corr.): **Label-level F1 = 0.729 / 0.725** (P=0.687, R=0.778); **Span-level F1 = 0.589 / 0.577** (P=0.608, R=0.571). `qwen2.5:72b` Label F1 = **0.660 / 0.644**, Span F1 = **0.384 / 0.389**. `llama3.3:70b` Label F1 = **0.642 / 0.541**, Span F1 = **0.479 / 0.480**. `gpt-4o-mini` Label F1 = **0.625 / 0.604**, Span F1 = **0.459 / 0.441** | https://github.com/tomcory/privacy-policy-annotator | **High methodological peer** (evidence-grounded span annotation on privacy policies). Different statute (GDPR vs. DPDP); directly mirrors Ssense's need to report **span-level** grounding metrics alongside document/clause labels. |
| **C3PA** (Musa et al.) | **EMNLP 2024** (`2024.emnlp-main.217`) | US (CA) — **CCPA** | Expert-annotated, regulation-aware privacy policy segment classification & compliance auditing | **411** unique organizations (data brokers + websites); **48,947** expert-labeled text segments | Fine-tuned classifiers vs. OPP-115-trained baselines *(exact table cells require PDF download; see note)* | Expert **IAA** tracked over 8 weeks: Cohen's κ progressed from **~0.55** (Week 1) to **~0.85** (Week 8); span F1 progressed from **~0.46** to **~0.70**. Paper demonstrates regulation-aware C3PA classifiers outperform regulation-agnostic OPP-115 baselines (exact baseline table P/R/F1: `N/R` in HTML snippet; inspect PDF `2024.emnlp-main.217.pdf`) | https://github.com/MaazBinMusa/C3PA_Dataset<br>https://aclanthology.org/2024.emnlp-main.217/ | **Strong dataset peer** (regulation-aware policy compliance). Different statute (CCPA vs. DPDP), but open CSVs + HTMLs make it an ideal **external cross-jurisdiction benchmark** for Ssense's extraction & grounding pipeline. |
| **PrivaCI-Bench** (Li et al.) | arXiv:2502.17041 (2025) | EU (**GDPR**, **AI Act**), US (**HIPAA**, **ACLU**) | Contextual Integrity (CI) legal compliance (`Permit`/`Prohibit`/`N/A`) + CI context probing MCQs | **6,417** cases in arXiv HTML Table 6 (HIPAA=211, GDPR=3,137, AI Act=3,000, ACLU=69); GitHub README notes `v1.1` = **6,420** cases (121 AI Act revised). Plus **147,840** MCQs (49,280 Easy / Med / Hard) | DeepSeek-R1 (671B), QwQ-32B, GPT-4o-mini, Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct, Mistral-7B-Instruct-v0.2 (DP / CoT / RAG) | Table 2 Legal Compliance Acc (%): **GDPR** `GPT-4o-mini` DP **92.03%**, `DeepSeek-R1` DP **90.66%**, `Llama-3.1-8B` CoT **90.27%**; **AI Act** `QwQ-32B` DP **78.22%**, `GPT-4o-mini` DP **73.76%**, `DeepSeek-R1` DP **72.90%**; **HIPAA** `DeepSeek-R1` DP **89.25%**, `QwQ-32B` CoT **88.31%**, `Llama-3.1-8B` RAG **88.31%**; **ACLU** `Mistral-7B` CoT **72.46%**. Table 3 AI Act class F1 (`Qwen2.5-7B-CoT`): Permit **52.36%**, Prohibit **75.82%**, N/A **67.27%** | https://github.com/HKUST-KnowComp/PrivaCI-Bench | **High relevance for `Permit`/`Prohibit`/`N/A` reasoning & silence/N/A testing.** GDPR subset (675 permitted policies + 2,462 prohibited cases) is directly downloadable; different jurisdiction & vignette-based format vs. full-policy DPDP auditing. |
| **Privacy Checklist** (Li et al.) | arXiv:2408.10053 (2024/2025) | US — **HIPAA** | CI-grounded privacy violation detection (`Permit`/`Prohibit`/`N/A`) with checklist/RAG prompting | **214** real court cases (87 Permit, 20 Prohibit, 107 N/A) + **618** synthetic cases (269 Permit, 40 Prohibit, 309 N/A) | GPT-4-turbo-04-09, Qwen1.5-14B, GLM-4-chat-9B, Llama3-instruct-8B, Qwen2-7B, Mistral-v0.3-7B | Table 2 Real Court Cases Acc (%): `GPT-4-turbo` BM25 **89.71%**, Agent-ID **89.25%**, CoT-manual **88.31%**, DP **86.91%**; `Llama3-8B` BM25 **87.85%**. Table 3 `Llama3-8B` avg real-case F1: Permit **77.24%**, Prohibit **45.59%**, N/A **94.94%**. Table 4 Ma-F1 (`Llama3-8B` BM25): **68.73%** (vs. GoldCoin `Mistral-7B` 66.98%) | https://github.com/HKUST-KnowComp/privacy_checklist | **Conceptual peer** (decomposed statutory checklist + RAG beats direct prompting). Notice **extreme class imbalance** on Prohibit (20/214 = 9.3%) driving low Prohibit F1 (45.6%) even at ~88% accuracy — same pitfall seen in APLiance! |
| **OPP-115** (Wilson et al.) | **ACL 2016** (`P16-1126`) | Global / US (pre-GDPR/DPDP, regulation-agnostic) | Fine-grained privacy policy data-practice categorization (10 high-level categories + attributes/spans) | **115** website policies; **267K** words; **23,194** data practices; **128K** attributes; **103K** text spans | Baseline LR/SVM/HMM (2016); LSTM (`BierOne`); **PrivBERT** in PrivacyGLUE (2023) | Original ACL 2016 baselines: `N/R` exact summary cell in snippet (inspect `P16-1126.pdf`). Standardized modern splits (Mousavi 2020 / PrivacyGLUE 2023, 12 classes): **LSTM** Micro-F1 **0.68**, Macro-F1 **0.62**; **BERT** µ-F1 **84.0±0.5**, m-F1 **78.4±0.6**; **PrivBERT** µ-F1 **87.2±0.4**, m-F1 **82.1±0.5** | Data: https://usableprivacy.org/data<br>HF: https://huggingface.co/datasets/alzoubi36/opp_115<br>Bench: https://github.com/BierOne/policy_privacy_benchmarks | **Foundational baseline dataset**, NOT a compliance verdict benchmark (no statutory obligations like DPDP Sec. 6/7/8/13). Directly useful for **cross-benchmark clause classification sanity check** (also embedded inside LegalBench!). |
| **Polisis** (Harkous et al.) | **USENIX Security 2018** | Global / US (OPP-115 taxonomy) | Hierarchical CNN privacy policy classification + icon assignment + PrivacyQA prototype | **130,000** unannotated policies (word embeddings) + **OPP-115** supervised corpus | Domain-trained FastText + hierarchical CNN classifiers | Structured icon assignment accuracy **88.4%**; up to **95%** cross-validation F1 on auxiliary "does vs. does not" binary tasks *(full per-category OPP-115 F1 table: `N/R` in snippet; inspect USENIX PDF)* | Community repros: https://github.com/SmartDataAnalytics/Polisis_Benchmark<br>https://github.com/Maxikilliane/polisis-classifiers | **Historical milestone** (pre-LLM deep learning). Not directly comparable on DPDP legal reasoning, silence semantics, or evidence citation. |
| **PolicyIE** (Ahmad et al.) | **ACL 2021** (`2021.acl-long.340`) | Global / US (regulation-agnostic) | Sentence **intent classification** + **Type-I & Type-II slot filling** (data actors, types, purposes) | **31** privacy policies; **5,250+** intent annotations; **~11,800** slot annotations (PrivacyGLUE split: 4,109/100/1,041) | BiLSTM, Transformer, BERT, RoBERTa, BART, UniLM, PrivBERT (via PrivacyGLUE) | Via verified **PrivacyGLUE** leaderboard — **PolicyIE-A** (5-class intent): `PrivBERT` m-F1 **75.3±2.2**, µ-F1 **86.2±1.0**; `BERT` m-F1 **72.9±1.7**, µ-F1 **84.7±1.0**. **PolicyIE-B** (BIO slot tagging, 29/9 classes): `PrivBERT` m-F1 **55.4±0.7**, µ-F1 **55.7±1.3** *(original ACL 2021 BART/UniLM cells: `N/R` in HTML snippet)* | https://github.com/wasiahmad/PolicyIE<br>https://aclanthology.org/2021.acl-long.340/ | **Span/slot extraction benchmark.** Useful if evaluating Ssense's structured extraction of *data categories*, *fiduciaries*, and *purposes*, though schema is regulation-agnostic. |
| **PrivacyGLUE** (Shankar et al.) | **MDPI *Applied Sciences* 2023**, 13(6):3701 | Global / US (multi-dataset NLU suite) | **7-task** privacy-policy NLU benchmark (OPP-115, PI-Extract, Policy-Detection, PolicyIE-A/B, PolicyQA, PrivacyQA) | 7 datasets (1.3K to 247K examples; see GitHub README) | BERT, RoBERTa, Legal-BERT, Legal-RoBERTa, **PrivBERT** | **PrivBERT** (best across all 7 tasks): OPP-115 **82.1** m-F1 / **87.2** µ-F1; PI-Extract **66.4** m-F1; Policy-Detection **87.3** m-F1 / **92.9** µ-F1; PolicyIE-A **75.3** m-F1 / **86.2** µ-F1; PolicyIE-B **55.4** m-F1 / **55.7** µ-F1; PolicyQA **59.3** s-F1 / **31.4** EM; PrivacyQA **55.3** m-F1 / **90.2** µ-F1 | https://github.com/infsys-lab/privacy-glue<br>https://www.mdpi.com/2076-3417/13/6/3701 | **Standard encoder NLU suite.** Proves in-domain privacy pretraining beats general legal pretraining (`PrivBERT` > `Legal-BERT` by 2–3%). Not generative compliance auditing. |
| **Liu et al.** (*"Have You been Properly Notified?"*) | **WWW 2021** (`10.1145/3442381.3450022`) | EU — **GDPR Article 13** | Sentence-level classification for GDPR Art. 13 transparency notice compliance | **304** mobile app privacy policies; **36,610** manually labeled sentences | SVM, BiLSTM, BERT (with linguistic-weight variants) | Exact table P/R/F1: `N/R` in verified open snippets (ACM paywalled / `ppcompliance/PPGDPR` GitHub README returned 404 on 2026-12-28). Verify PDF before citing specific F1s! | DOI: https://doi.org/10.1145/3442381.3450022<br>Cited repo (check mirror): https://github.com/ppcompliance/PPGDPR *(404)* | **Direct GDPR Art. 13 analog** to DPDP Sec. 5 notice compliance, but dataset link is currently unreachable (`404`) and exact table F1s need manual PDF inspection. |
| **CompLicy** (Vanezi et al.) | **RCIS 2021**, LNBIP pp. 152–168 (`10.1007/978-3-030-75018-3_10`) | EU — **GDPR** | Rule/keyword-based static alignment crawler (89 GDPR terms across 7 categories) | **148** web platforms across 5 sectors (banking, e-commerce, education, travel, social media) | Non-ML static keyword/rule parser | **No ML metrics reported** (no F1/Acc/precision/recall); reports empirical inclusion/omission alignment percentages only | DOI: https://doi.org/10.1007/978-3-030-75018-3_10 | **Low technical comparability** (no learned model or ground-truth classification evaluation). Historical GDPR baseline only. |
| **LegalBench** (Guha et al.) | **NeurIPS 2023** (D&B Track); arXiv:2308.11462 | Predominantly **US** (plus some EU/Canada/Intl.) | **162** legal reasoning tasks across 6 types (issue, rule, conclusion, interpretation, rhetorical, rule-application); includes **9 OPP-115**, `privacy_policy_entailment`, `privacy_policy_qa` | **162** tasks (collaborative, 40 contributors; sizes vary per task) | 20 LLMs incl. GPT-4, GPT-3.5, Claude-1, Flan-T5-XXL, LLaMA-2-13B/7B | Table 2 **Balanced Acc (%)** (`GPT-4` / `GPT-3.5` / `Claude-1` / `Flan-T5-XXL` / `LLaMA-2-13B`): Issue **82.9/60.9/58.1/66.0/50.2**; Rule **59.2/46.3/57.7/36.0/37.7**; Conclusion **89.9/78.0/79.5/63.3/59.3**; Interpretation **75.2/72.6/67.4/64.4/50.9**; Rhetorical **79.4/66.7/68.9/70.7/54.9**. Table 3 Rule-Application: `GPT-4` Correctness **82.2** / Analysis **79.7** | https://github.com/HazyResearch/legalbench<br>https://huggingface.co/datasets/nguha/legalbench | **Gold-standard general legal reasoning benchmark.** The **11 privacy-policy tasks** (`9 OPP-115` + `privacy_policy_entailment` + `privacy_policy_qa`) are trivially runnable locally for **zero-cost external validation** of Ssense's base/adapted model. |
| **SaulLM-7B** (Colombo et al.) | arXiv:2403.03883 (Mar 2024) | US / UK / EU / AU (English legal corpus) | 7B legal LLM (Mistral-7B + >30B legal tokens CPT + legal SFT); introduces **LegalBench-Instruct** | CPT: **30B+** deduplicated tokens (from 94B raw); Eval: LegalBench-Instruct + Legal-MMLU (Prof. Law ~**1,500**, Intl. Law **120**, Jurisprudence **110**) | SaulLM-7B-Base, SaulLM-7B-Instruct, Mistral-7B-Instruct-v0.1, DPO variants | **Balanced Acc:** `SaulLM-7B-Instruct` on **LegalBench-Instruct = 0.61** (+6 abs. pts / +11% rel. over `Mistral-7B-Instruct-v0.1` = **0.55**); CPT-only w/ generic SFT = **0.59**. Legal-MMLU: **+3 to +5** abs. pts avg over non-legal instruct baselines (MIT license) | HF: `Equall/Saul-7B-Base`, `Equall/Saul-7B-Instruct-v1` | **Model-scale peer** (7B open-weights legal LLM). Demonstrates value of domain adaptation & prompt curation (`LegalBench-Instruct`) — NOT a privacy-compliance benchmark itself. |
| **DISC-LawLLM / LawLLM** (Yue et al.) | **DASFAA 2024** (arXiv:2309.11325) | **China** (Chinese judicial domain) | Syllogism-prompted legal LLM + RAG + **DISC-Law-Eval** benchmark (objective MCQ + subjective LLM-judge QA) | SFT: **403K** samples (Pair + Triplet + General). Eval: **2,563** objective MCQs (NJE=1,000, PAE=394, CPA=317, UNGEE=407, LBK=275, PFE=170) + **300** subjective QA = **2,863** total | DISC-LawLLM-13B (Baichuan-13B), GPT-3.5-turbo, ChatGLM-6B, Baichuan-Chat-13B, ChatLaw-13B, Lawyer-LLaMA-13B, LawGPT-7B, LexiLaw-6B *(2025 update: Qwen2.5-7B `LawLLM-7B`)* | Table 2 **Objective Avg Acc (%)**: `DISC-LawLLM-13B` **37.10%** > `GPT-3.5-turbo` **34.10%** > `Baichuan-Chat` **30.78%** > `ChatLaw` **25.20%**. Table 4 **Subjective (1–5, GPT-3.5 judge)**: `DISC-LawLLM-13B` **3.39** avg (ACC **3.46**, CPL **3.12**, CLR **3.59**) | https://github.com/FudanDISC/DISC-LawLLM<br>HF: `ShengbinYue/DISC-LawLLM`, `ShengbinYue/LawLLM-7B` | **Non-comparable jurisdiction & language** (Chinese civil-law judicial exams vs. Indian DPDP Act privacy policies). Cited for **legal-syllogism SFT + verifiable retrieval** methodology. |
| **IL-TUR** (Joshi et al.) | **ACL 2024** (arXiv:2407.05399) | **India** (Supreme Court / High Court / IPC / MILPaC) | **8-task** Indian legal NLP benchmark: L-NER, RR, CJPE, BAIL, LSI, PCR, SUMM, L-MT | L-NER: **105** docs (650k words); RR: **21,184** sents; CJPE (ILDC): **34k** docs; BAIL (HLDC, Hindi): **176k** docs; LSI (ILSI): **65k** samples; PCR: **7,070** docs; SUMM: **7,130** docs; L-MT: **17,853** pairs (EN+9 Indic langs) | BERT, LegalBERT, InLegalBERT, IndicBERT, MTL-BERT, LeSICiN, Legal-LED, GPT-3.5, GPT-4 (0/1/2-shot) | Table 3 **SOTA** vs Table 6 **GPT-4 (0-shot / 2-shot)**: L-NER (strict mF1) **48.58%** (`InLegalBERT+CRF`) vs. **13.65% / 24.03%**; RR (mF1) **69.01%** (`MTL-BERT`) vs. **37.37% / 38.18%**; CJPE (mF1) **81.31%** (`InLegalBERT+BiLSTM`) vs. **68.29% / 60.44%**; BAIL (mF1) **81%** (`TF-IDF+IndicBERT`) vs. **51.46% / 66.67%**; LSI (mF1) **28.08%** (`LeSICiN`) vs. **23.99% / 20.53%**; PCR **39.15%** µF1@K; SUMM **0.33** R-L / **0.86** BERTScore; L-MT **0.28** BLEU / **0.57** chrF++ | https://github.com/Exploration-Lab/IL-TUR<br>HF: `Exploration-Lab/IL-TUR`<br>Leaderboard: https://cse.iitk.ac.in/users/ashutoshm/IL-TUR/ | **Only major Indian legal benchmark** (ACL 2024), covering litigation/statutes (IPC, not DPDP). Proves **general LLMs like GPT-4 lag specialized models on Indian legal tasks** (especially L-NER, RR, LSI). |
| **Dahl et al.** (*"Large Legal Fictions"*) | **JLA 2024**, 16(1):64–93 (`10.1093/jla/laae003`); arXiv:2401.01301 | US Federal Judiciary (SCOTUS / USCOA / USDC) | Legal hallucination profiling across low/mod/high-complexity verifiable case queries + contra-factuals + calibration | **n=5,000** per court (low/mod tasks); **n=100** per court (high complexity); overruling year n=250 (1810–2022) | **JLA final:** GPT-4, GPT-3.5, PaLM 2, Llama-2-13B *(arXiv v1 tested GPT-3.5, PaLM 2, Llama 2)* | **Overall hallucination rates:** **GPT-4 ≥ 58%** (JLA 2024 final); **GPT-3.5 = 69%**; **Llama 2 = 88%**; PaLM 2 pooled **ECE = 0.066** *(exact pooled PaLM 2 % plotted in Fig. 1, not tabulated in HTML v1)*. Table 2 Citation hallucination (zero-shot, SCOTUS/USCOA/USDC): GPT-3.5 **71.4%/93.6%/99.6%**, Llama 2 **94.1%/100%/100%** | https://github.com/reglab/legal_hallucinations<br>HF: `reglab/legal_hallucinations` | **Foundational calibration & hallucination reference** (not a compliance classifier). *Bonus companion:* **Magesh et al. (2024, arXiv:2405.20362)** tested RAG legal tools (Lexis+ AI, Westlaw AI-Assisted) and still found **17%–33%** hallucination rates. |
| **GDPR-Bench-Android** (Ran et al.) | arXiv:2511.00619 (Nov 2025) | EU — **GDPR** (23 articles) | Android **source-code** GDPR violation localization & multi-label classification | **1,951** manually annotated violation instances across **15** open-source repos | LLMs, RAG, ReAct agents, static analysis baselines *(exact cells: `N/R` in abstract)* | Snippet-level multi-label classification & file/module/line localization *(fetch `2511.00619` HTML before quoting specific F1s)* | https://github.com/Haoyi-Zhang/GDPR-Bench-Android | **2025 adjacent benchmark** (code-level, not policy-text auditing). Shows recent shift toward multi-granularity violation localization. |
| **CompliBench** (Yang et al.) | arXiv:2604.12312 (Apr 2026) | Multi-domain operational policies (healthcare, insurance, airline) | Turn-level LLM-as-a-Judge compliance violation detection in multi-turn dialogues | Automated flaw-injection & adversarial search pipeline *(check paper for exact N)* | Frontier & open-weight LLM judges *(exact cells: `N/R` in abstract)* | Turn-level violation detection & localization *(fetch `2604.12312` HTML before quoting specific scores)* | Search GitHub via arXiv `2604.12312` | **2026 adjacent benchmark** (dialogue compliance, not statutory privacy-policy auditing). |

### §1.1 Verified APLiance (arXiv:2604.10832) Table 5 Re-Audit — Why Headline Accuracy Misleads

Recomputing directly from Appendix Table 5 (`25 × 16 = 400` `(policy, attribute)` pairs; `TP=272, TN=106, FP=11, FN=11`):

- **Zero-variance attributes:** **9 of 16** base attributes (**225/400 = 56.25%** of all evaluation cells!) have **identical ground-truth label across all 25 policies** (all-true: 7; all-false: 2):
  - *All-true (25/0):* `consent_is_informed`, `consent_is_specific_to_purpose`, `consent_notice_information_about_personal_data`, `consent_notice_purpose_of_processing`, `lawful_purpose`, `offering_service_to_data_principal_within_india`, `purpose_of_processing`.
  - *All-false (0/25):* `consent_request_language_all_eighth_schedule`, `notice_languages_all_eighth_schedule`.
- **Majority-class dummy baseline:** Predicting the single majority label per attribute scores **`376/400 = 94.00%` accuracy** — just **0.50 pp (2 instances)** behind APLiance's reported **`378/400 = 94.50%`** (`gpt-5.4-mini`)!
- **Per-attribute breakdown on the 7 non-degenerate attributes (verified via Python):**

| Attribute | Pos / Neg | Acc | Prec | Rec | **F1** | **BalAcc** | **MCC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `consent_request_contains_contact_details_of_dpo_or_equivalent` | 23 / 2 | 1.0000 | 1.0000 | 1.0000 | **1.0000** | **1.0000** | **1.0000** |
| `consent_notice_how_to_exercise_rights_sec13` | 23 / 2 | 0.9200 | 1.0000 | 0.9130 | **0.9545** | **0.9565** | **0.6757** |
| `consent_notice_how_to_complaint_to_board` | 2 / 23 | 0.9600 | 0.6667 | 1.0000 | **0.8000** | **0.9783** | **0.7985** |
| `consent_notice_how_to_exercise_rights_sec6.4` | 22 / 3 | 0.8800 | 0.8800 | 1.0000 | **0.9362** | **0.5000** | `undef` (0 TN, 0 FN) |
| `consent_is_freely_given` | 24 / 1 | 0.9600 | 0.9600 | 1.0000 | **0.9796** | **0.5000** | `undef` (0 TN, 0 FN) |
| `easy_consent_withdrawal` | 7 / 18 | 0.7600 | 0.5714 | 0.5714 | **0.5714** | **0.7024** | **0.4048** |
| `consent_is_unambiguous` | 7 / 18 | 0.6400 | 0.2500 | 0.1429 | **0.1818** | **0.4881** | **−0.0292** |

*Note on DPDP 2025–2026 landscape:* Aside from **APLiance**, no other peer-reviewed or arXiv benchmark specifically targeting **India's DPDP Act 2023 privacy-policy compliance** was found as of 2026-12-28. Existing GitHub projects (e.g., `dpdp-compliance-scanner`, `dpdp-consent-check-skill`, Apify website/cookie auditors, `kavach` PII redaction, and `GenAI-Security-Project/crosswalk`) are engineering utilities/checklists, not annotated evaluation benchmarks. Also note a minor schema bug verified in APLiance's GitHub `all_attributes_list.json`: `option_for_consent_withdrawal` is duplicated twice in the dependent-attribute list.

---

## Table 2: Industry-Standard Evaluation Metrics Catalog (Top-Venue Expectations)

| Dimension | Required / Gold-Standard Metrics | Why Top Venues (ACL / EMNLP / PoPETs / NeurIPS / USENIX Sec) Demand It | Exemplar Papers |
| :--- | :--- | :--- | :--- |
| **1. Classification (Imbalanced Compliance Labels)** | **Macro-F1**, **Balanced Accuracy**, **Matthews Correlation Coefficient (MCC)**, **Per-Class P / R / F1**, **Majority-Class Dummy Baseline**, AUROC / PR-AUC (when probabilistic) | Raw accuracy is gamed by skewed labels (e.g., 94.0% dummy on APLiance; 9.3% Prohibit rate in Privacy Checklist). Reviewers immediately ask for macro-averaged + chance-corrected metrics. | LegalBench (BalAcc), PrivacyGLUE (m-F1 & µ-F1), IL-TUR (strict mF1), Privacy Checklist (per-class F1 + Ma-F1), APLiance audit (MCC) |
| **2. Evidence Grounding & Span Extraction** | **Span-level P / R / F1** (strict & relaxed/IoU≥0.5 token overlap), **Evidence Exact-Quote Match Rate** (substring-verified against source policy), **Character/Token F1**, **Answerability / Faithfulness** | Prevents "right label, hallucinated reason" (`R1`–style shortcutting). Separates classification from verbatim citation quality. | Cory et al. PoPETs 2026 (label F1 vs. span F1), PolicyIE / PrivacyGLUE (BIO token F1, s-F1, EM), IL-TUR CJPE (ROUGE-L / BLEU for rationale quotes) |
| **3. Legal Fidelity & Hallucination Control** | **Statutory Citation Validity Rate** (real DPDP Act 2023 section/rule vs. fabricated section or GDPR bleed-over), **Jurisdiction Confusion Rate**, **Factual Hallucination Rate**, **ECE / Brier Score** (calibration), **Contra-factual Robustness** | LLMs invent citations (71%–100% on Dahl's court tasks; 17%–33% even with commercial RAG in Magesh et al.) and conflate GDPR/CCPA rights with DPDP Act 2023 provisions. | Dahl et al. *JLA* 2024 (hallucination rate + ECE + contra-factuals), Magesh et al. 2024 (RAG hallucination rate) |
| **4. Structured Output & Reliability** | **JSON Schema Validity Rate (%)**, **Required-Field Completeness**, **Enum Compliance Rate** (no invented labels), **Retry / Fallback Rate**, **Parse-Failure Count** (never silently dropped) | Downstream rule engines (ABAC/neuro-symbolic) require deterministic, machine-parseable output. Parse failures must count as errors (penalty=0), not be filtered out of denominators. | APLiance (strict enum JSON), PrivaCI-Bench / Cory et al. (structured extraction pipelines) |
| **5. Statistical Rigor & Annotation Quality** | **95% Bootstrap CIs** (paired/cluster-level by document), **McNemar's test** or **paired permutation test** (*p*-value, Holm–Bonferroni corrected), **Multi-seed Variance** (`mean ± std`), **Inter-Annotator Agreement** (Cohen's κ / Fleiss' κ / Krippendorff's α) | Small policy corpora (n=25–50) have wide CIs (±10–15% on rare classes!). Single-annotator labels and point estimates without CIs/p-values are desk-rejected at top venues. | C3PA (weekly κ + span F1), PrivaCI-Bench (human agreement Table 5), PrivacyGLUE (multi-seed `± std` + significance notebook) |
| **6. Silence, Omission & Safe-Harbor Semantics** | **3-Way Confusion Matrix** (`Compliant` / `Non-Compliant` / `Indeterminate` or `Not Applicable`), **False-Compliance Rate on Silent Policies** (omission ≠ compliance!), **Abstention / Selective-Risk Curve (AURC)**, **Unknown-Attribute Handling Rate** | Under DPDP Sec. 5/6/8/13, *omitting* a mandatory disclosure (e.g., Board complaint right or Grievance Officer) is non-compliant, whereas *not mentioning* how opt-in checkboxes work in prose is `unknown`/runtime-dependent. | APLiance (`true`/`false`/`unknown` distinction), PrivaCI-Bench & Privacy Checklist (`Permit`/`Prohibit`/`N/A`) |
| **7. Edge / Deployment Efficiency** | **Time-to-First-Token (TTFT)**, **End-to-End Latency per Policy** (p50 / p95), **Tokens/sec**, **Peak VRAM / RAM (GB)**, **Quantization Trade-off** (FP16 vs. 4-bit/INT8 quality delta), **Cost per 1K Policies ($0 local)** | Justifies using a compact local/edge model (e.g., 4-bit) over frontier cloud APIs (`gpt-4o`, `gpt-5.4-mini`) for data-sovereign, on-premise DPDP auditing. | SaulLM-7B (7B open-weights MIT), DISC-LawLLM / LawLLM-7B (int4/int8 local vLLM deployment notes) |

---

## Section 3: Open-Source Benchmark Suites We Can Actually Download & Run Locally

Ranked by **(peer-review value / implementation effort)** for Ssense:

### Tier 1 — Immediate, High-Value Local Runs (Hours, Not Weeks)
1. **LegalBench Privacy Subset** (`HazyResearch/legalbench` / HF `nguha/legalbench`)
   - **What to run:** The **11 privacy-policy tasks** listed in LegalBench Table 10 — **9 `OPP-115` binary tasks** + `privacy_policy_entailment` + `privacy_policy_qa`.
   - **Why:** Zero manual annotation needed, CC-licensed, instant `load_dataset("nguha/legalbench", ...)` integration, canonical **Balanced Accuracy** metric directly comparable to published GPT-4 / GPT-3.5 / LLaMA-2-13B baselines.
   - **Effort:** Very low (1–2 hours). **Peer-review value:** High (proves general privacy-policy reasoning without overfitting to Ssense's custom DPDP rubric).
2. **APLiance 16-Attribute Schema Benchmark** (`ajaydhaked/privacy-policy-compliance-model-backend` → `all_attributes_list.json`)
   - **What to run:** Download `all_attributes_list.json` directly (we already verified its 16 base attributes and exact prompts). Since APLiance did **not** release its 25 anonymized policies, score Ssense on **Ssense's own independent real-world Indian policy corpus** (e.g., n≥30–50 policies, dual-annotated with κ!) using **APLiance's exact 16-attribute definitions + our hard-attribute stratification (`consent_is_unambiguous`, `easy_consent_withdrawal`, Sec. 6(4)/13/Board)**, and compare against **both** (a) a majority-class dummy baseline and (b) a frontier API baseline (`gpt-4o-mini` / equivalent) run on the *exact same policies*.
   - **Why:** Eliminates the "apples-to-oranges" objection completely and directly exposes the 9/16 zero-variance flaw in APLiance Table 5.
   - **Effort:** Low–medium (prompt adapter + dual annotation of non-degenerate policies). **Peer-review value:** Very high (head-to-head on DPDP Act 2023).
3. **PrivaCI-Bench — GDPR & AI Act Subsets** (`HKUST-KnowComp/PrivaCI-Bench`)
   - **What to run:** Run on the **GDPR policy/case slice** (3,137 cases in v1.0 HTML Table 6; 675 Permitted / 2,462 Prohibited) and/or a stratified sample of the AI Act slice (1,029 Permit / 971 Prohibit / 1,000 N/A; note `v1.1` repair notes).
   - **Why:** Tests **3-way `Permit`/`Prohibit`/`N/A`** compliance reasoning and compares directly against published `Mistral-7B`, `Llama-3.1-8B`, `Qwen-2.5-7B`, `GPT-4o-mini`, `QwQ-32B`, and `DeepSeek-R1` accuracies (Table 2) & per-class F1s (Table 3).
   - **Effort:** Medium (JSON loading + prompt alignment). **Peer-review value:** Very high (2025 flagship Contextual Integrity compliance benchmark).

### Tier 2 — Strong External Validation (1–2 Days Each)
4. **C3PA** (`MaazBinMusa/C3PA_Dataset` — EMNLP 2024)
   - **What to run:** Download `annotations/{DB,WS}` CSVs + `Htmls/{DB,WS}` for 411 orgs (48,947 expert-labeled spans) and evaluate a stratified policy subset on CCPA disclosure detection (document-level & span-level F1).
   - **Why:** Tests **cross-jurisdiction generalization** on modern, regulation-aware, expert-annotated privacy policies (much stronger than OPP-115 alone).
   - **Effort:** Medium (HTML parsing + label-mapping). **Peer-review value:** High (EMNLP 2024).
5. **PrivacyGLUE / OPP-115 / PolicyIE** (`infsys-lab/privacy-glue`, `alzoubi36/opp_115`, `wasiahmad/PolicyIE`)
   - **What to run:** `OPP-115` (697 test segments, 12 classes) and `PolicyIE-A` (1,041 test sents, 5 classes) using exact published test splits.
   - **Why:** Lets Ssense place itself on an established encoder-era leaderboard (`BERT`, `Legal-BERT`, `PrivBERT`: **82.1 m-F1** OPP-115, **75.3 m-F1** PolicyIE-A).
   - **Effort:** Low–medium (note: generative LLMs usually trail fine-tuned encoders on rigid BIO tagging in PolicyIE-B, so focus on OPP-115 & PolicyIE-A or disclose zero-shot vs. fine-tuned status honestly). **Peer-review value:** Moderate–high.
6. **Cory et al. GDPR Transparency Span Benchmark** (`tomcory/privacy-policy-annotator` — PoPETs 2026)
   - **What to run:** Check repo for the 200-policy annotated sample & evaluation harness covering 21 GDPR transparency requirements; run Ssense's evidence-span extractor to report **label F1 + span F1** alongside GPT-4o (**0.729 / 0.589**) and Llama-3.3-70B (**0.642 / 0.479**).
   - **Why:** Strongest 2026 peer for **word/span-level privacy-policy compliance grounding**.
   - **Effort:** Medium–high (depends on repo data licensing/layout; verify before committing). **Peer-review value:** Very high.

### Tier 3 — Optional / Contextual Only (Lower ROI for DPDP Policy Auditing)
7. **Privacy Checklist** (`HKUST-KnowComp/privacy_checklist`) — 214 real HIPAA court cases (direct RAG comparison vs. `Llama3-8B` **68.73% Ma-F1**). Small, HIPAA-specific, subsumed by PrivaCI-Bench.
8. **IL-TUR** (`Exploration-Lab/IL-TUR` — ACL 2024) — Valuable **only** as an Indian legal-domain sanity check (e.g., `L-NER` or `RR` zero-shot), because all 8 tasks concern **litigation/IPC/court judgments**, not privacy policies or DPDP compliance. (Note: README links several raw splits to OneDrive; prefer HF `Exploration-Lab/IL-TUR`.)
9. **Dahl et al.** (`reglab/legal_hallucinations`) — US federal case-law QA; not relevant to run directly for a DPDP policy auditor, cite as methodological background only.
10. **DISC-LawLLM / LawLLM** — Chinese judicial corpus; do **not** run on Ssense.

---

## Section 4: What We Can Fairly Claim to Surpass vs. What Requires Running on Their Corpus

### ✅ Claims We Can Fairly Make *Without* Having Their Private Corpus (Scope / Method / Audit Contributions)
1. **Evaluation Rigor over APLiance (arXiv:2604.10832):** We can fairly demonstrate and state that headline accuracy on APLiance's 400-cell benchmark is dominated by **9/16 zero-variance attributes (56.25%)** where a majority-class dummy reaches **94.00% vs. 94.50%**, and that **APLiance omits MCC, Balanced Accuracy, CIs, significance tests, and evidence-span verification**. Ssense's evaluation protocol directly fixes these methodological gaps.
2. **Evidence Grounding & Verification Architecture:** APLiance prompts `gpt-5.4-mini` for free-text `"justification"` strings without evaluating verbatim quote fidelity or span overlap; Ssense can fairly claim a **methodological contribution** in structured, machine-verified verbatim evidence grounding — *provided* we measure and report exact quote-match / span-F1 metrics.
3. **Local / Edge Data Sovereignty & Cost:** APLiance sends full policy text to a remote cloud API (`gpt-5.4-mini` via PythonAnywhere); Ssense executes **locally / on-edge** (zero external API leakage, \$0 per-query inference cost). This is an **architectural/deployment claim**, backed by measured latency & VRAM — not an accuracy-superiority claim.
4. **Broader / Deeper DPDP Coverage (if implemented & audited):** APLiance explicitly scopes its ABAC specification to **Sections 1–7** of the DPDP Act 2023. Any verified coverage beyond Secs. 1–7 (e.g., Sec. 8 security/breach, Sec. 9 children's data, Sec. 11–14 Data Principal rights & Board escalation, DPDP Rules) is a fair **scope contribution**.
5. **Publicly Reproducible Artifacts:** Unlike APLiance (which withheld its 25 annotated policies and names them anonymously), releasing Ssense's evaluation rubric, anonymized or public-URL policy splits, dual-annotator IAA, and raw prediction JSONs is a genuine **open-science contribution**.

### ❌ Claims We *Cannot* Fairly Make Without Running Directly on Their Corpus (or Paired Same-Corpus Baseline)
1. **"Ssense achieves higher accuracy / F1 than APLiance."** — **INVALID** unless evaluated on the *same* policies under the *same* 16-attribute rubric with matched scoring. Even better: run an open frontier baseline (or `gpt-5.4-mini` / `gpt-4o-mini` with APLiance's prompt) **side-by-side with Ssense** on the **same dual-annotated Indian DPDP test set** and report paired McNemar *p*-values + 95% bootstrap CIs!
2. **"Ssense beats Cory et al. (0.729 label F1 / 0.589 span F1), C3PA, PrivaCI-Bench (92.03% GDPR), or PrivacyGLUE (82.1 m-F1)."** — **INVALID** across different laws, label granularities, and test splits. To claim parity or superiority on any of those benchmarks, **download and execute Ssense on their official test split** (§3) and report whether Ssense is zero-shot vs. fine-tuned.
3. **"Ssense outperforms LegalBench / SaulLM-7B / IL-TUR on legal reasoning."** — **INVALID** unless evaluated on the exact `HazyResearch/legalbench` privacy subset (11 tasks) or `IL-TUR` task split with the exact published metric (`Balanced Accuracy` / `strict mF1`).
4. **"Ssense eliminates legal hallucinations" or "achieves lower hallucination than Dahl et al. / Magesh et al."** — **INVALID** unless verified by automated + human citation/quote auditing on a defined query set with calibrated error bars (remember even commercial RAG tools like Lexis+ AI and Westlaw AI-Assisted hallucinated **17%–33%** in Magesh et al., 2024).

---

*Primary artifacts used to verify this matrix (stored outside repo): `apliance_text.txt`, `apliance_attrs.json`, `apliance_repo.json`, arXiv HTML (`2308.11462v1`, `2309.11325v1`, `2401.01301v1`, `2403.03883v1`, `2407.05399v1`, `2408.10053v2`, `2502.17041v1`, `2503.10727v1`), and raw GitHub READMEs (`C3PA_Dataset`, `PrivaCI-Bench`, `privacy_checklist`, `privacy-glue`, `PolicyIE`, `legalbench`, `DISC-LawLLM`, `legal_hallucinations`, `IL-TUR`, `policy_privacy_benchmarks`).*

---

## Honest Pre-Submission Readiness Checklist (Auto-Computed)

| Check | Status | Detail |
|---|---|---|
| Real GPU Evaluation Logs (run1 / run2 / run3) | **PASS** | run1=True, run2=True, run3=True |
| SHA-256 Run Manifests Present & Verified | **PARTIAL** | 7 manifest(s) verified; working-tree server files modified post-run (expected after bugfixes) |
| Human Dual Annotation (kappa) & eval/gold.json | **PENDING** | eval/labeller_a.json and eval/labeller_b.json are empty/missing; eval/gold.json absent. |
| Training/Test Contamination Audit (.jsonl present) | **PENDING** | Training .jsonl files absent on disk; train/test overlap check cannot be performed. |
| p008/p010 Scrape Artifact Replacement (eval/policies_v2) | **PASS** | eval/policies_v2 present=True |
| Clean-Policy False Alarm Benchmark (gold_count==0 real policies) | **PENDING** | clean_policies_count=0 in primary valid corpus |
| APLiance 16-Attribute Parity Run (eval/apliance_parity/) | **PENDING** | Pending (not yet executed) |
| Commercial API Baseline (eval/commercial_baseline/) | **PENDING** | Pending (not yet executed) |
| RAG Retrieval Evaluation (eval/rag/) | **PENDING** | Pending (not yet executed) |
| Security Adversarial Suite Run (eval/security/) | **PENDING** | Pending (not yet executed) |
