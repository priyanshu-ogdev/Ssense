# Ssense Evaluation & Benchmark Hub (Reproducible, Log-Backed)

> [!CAUTION]
> **Scientific Integrity & Provenance Notice**
>
> All metrics in this directory are **computed directly from saved raw GPU inference logs** (`eval/run1/*.jsonl`) by [scripts/build_eval_summary.py](file:///d:/1%29MY%20PROJECTS/ssense/scripts/build_eval_summary.py) and independently cross-checked against [ml/evals/run_real_eval.py](file:///d:/1%29MY%20PROJECTS/ssense/ml/evals/run_real_eval.py).
>
> **Important label provenance caveat:** The reference labels used to score `eval/run1/` are **AI-assisted PROVISIONAL draft labels** (`eval/ai_draft_labels/draft_labels_merged.json`), **NOT** blind human gold labels. Independent human review/adjudication of the `148` flagged items (and `eval/gold.json`) is required before treating classification scores as final peer-reviewed ground truth.
>
> Legacy hardcoded scorecards previously stored in `docs/paper/results_data/` and `ml/evals/run_apliance_benchmark.py` / `run_unified_eval.py` are **DEPRECATED — DO NOT CITE**. See [DEPRECATED_DO_NOT_CITE.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/paper/results_data/DEPRECATED_DO_NOT_CITE.md) and [CODE_VS_PAPER_AUDIT.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/CODE_VS_PAPER_AUDIT.md).

## Directory Map

| File | Purpose |
| --- | --- |
| [REAL_EVAL_RESULTS.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/REAL_EVAL_RESULTS.md) | Complete journal-ready tables (Tables 1–8), CIs, McNemar tests, hardware telemetry, root-cause decomposition, and honest Results-section justification. |
| [REPRODUCIBILITY.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/REPRODUCIBILITY.md) | Frozen Option B environment, CLI commands, SHA-256 manifests, full 30-policy source registry, and Option A patch status. |
| [CODE_VS_PAPER_AUDIT.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/CODE_VS_PAPER_AUDIT.md) | Reconciliation ledger: deprecated hardcoded scripts vs. measured Option B gaps vs. verified Option A fixes vs. pre-submission gates. |
| [metrics/run1_score_n28.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_score_n28.json) | Primary `N=28` real full-policy JSON (excludes scrape artifacts `p008.txt`, `p010.txt`). |
| [metrics/run1_score_n30.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_score_n30.json) | Appendix `N=30` all-file JSON (includes both scrape artifacts). |
| [metrics/run1_schema_audit.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_schema_audit.json) | Exact prefill vs. raw JSON parse errors and `jsonschema` validation failure reasons. |
| [metrics/run1_hardware_telemetry.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_hardware_telemetry.json) | Both manifests, `run1` latency/token stats (`9 GiB` offload), and `smoke` (`9 GiB` vs `8 GiB` `nvidia-smi`). |
| [metrics/run1_per_policy_summary.csv](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_per_policy_summary.csv) | Policy-by-policy coverage, latency, tokens, JSON validity, prediction counts, and trust scores (`p001`–`p030`). |
| [metrics/run1_per_type_breakdown.csv](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_per_type_breakdown.csv) | All 26 DPDP schema violation types: gold support, TP/FP/FN, and F1 across conditions (`N=28`). |

## Headline Snapshot (Frozen Option B, `N=28` Real Full Policies, **Provisional** Labels)

| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 (20 gold types) | MCC | Mean Trust Score |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `rules_only` (7 regexes) | 2 | 1 | 254 | 0.667 | 0.008 | 0.015 [0.000, 0.038] | 0.008 | 0.042 | — |
| `adapter_production/model` | 7 | 0 | 249 | **1.000** | 0.027 | 0.053 [0.023, 0.087] | 0.035 | 0.134 | 95.71 |
| `adapter_production/model+rules` | 9 | 1 | 247 | 0.900 | 0.035 | 0.068 [0.032, 0.101] | 0.042 | 0.136 | 94.46 |
| `base_production/model` | 47 | 24 | 209 | 0.662 | 0.184 | 0.287 [0.254, 0.326] | 0.145 | 0.214 | 69.46 |
| `base_production/model+rules` | 49 | 25 | 207 | 0.662 | **0.191** | **0.297** [0.260, 0.338] | **0.151** | **0.219** | 68.21 |

## Raw Output & Infrastructure Integrity (`N=28` Real Policies)

- **Policy character coverage (frozen `1` chunk × `2,800` chars):** **`13.51%`** mean (`12.30%` median, `4.78%–27.21%`, **`0 / 28`** fully audited); only **`15.97%`** (`57 / 357`) of provisional gold findings fell inside the audited chunk.
- **Statute citation validity (Rules 1–23, Act §§1–44):** **`14 / 14` (100.0%)** adapter, **`75 / 75` (100.0%)** base.
- **Foreign-law bleed (GDPR/CCPA/HIPAA/COPPA/etc.):** **`0 / 28` (0.0%, UCB95 `8.8%`)** both adapter and base.
- **Strict pre-repair JSON validity:** `0 / 28` without prefill `{` (`30/30` omit leading `{` by prompt design); **`27 / 28` (96.4%)** adapter and **`26 / 28` (92.9%)** base with prefill `{`.
- **Strict pre-repair schema validity:** **`0 / 28`** for both (missing required `subtlety_score` / `global_legal_reasoning` masked by `validate_and_repair_report()`, which recovered `28/28`).
- **RTX 3060 `9 GiB` chunk timeout exceedance (`> 45 s`):** **`30 / 30` (100.0%)** adapter (`avg 260.0 s`, range `198.4–412.0 s`) and **`30 / 30` (100.0%)** base (`avg 185.4 s`, range `67.4–318.5 s`).

## Rebuild Command

```powershell
& "d:\Ssense\.venv-eval\Scripts\python.exe" "d:\Ssense\scripts\build_eval_summary.py"
```
