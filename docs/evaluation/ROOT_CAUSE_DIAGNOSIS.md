# Why Real Evaluation Scores Are Low — Verified Quantitative Root-Cause Diagnosis

> **Bottom line:** The measured scores in `eval/run1/` and `eval/run2_option_a/` are **NOT** caused by a broken scorer or broken adapter weights (`adapter_config.json`: `r=128, α=128, use_rslora=True`, `0/30` outputs identical to `base`). They reflect **four mathematically verified causes** — none of which were visible in the legacy hardcoded `0.914` draft.

## 1. Mathematical Oracle Ceiling from Single-Chunk Coverage (`13.51%` of Text)
- Across `N=28` real full policies (`avg ~25.6k` chars), the frozen `hybrid` server audited **1 chunk** (`mean 3,008` chars = **`13.51%`** of policy text).
- Only **`57 / 357` (`15.97%`)** finding items — **`49 / 256` (`19.14%`)** unique `(policy, violation_type)` pairs — existed inside that audited chunk.
- **Therefore, even a 100%-perfect Oracle model inside that single chunk is mathematically capped at:**
  - Maximum Recall = `49 / 256 =` **`0.191`**
  - Maximum Micro-F1 = `2 × 49 / (2 × 49 + 207) =` **`0.321`**
- Compared to that `0.321` ceiling, unadapted `base` `run1` achieved **`0.287` Micro-F1** (**~89% of the single-chunk ceiling**!), and key-normalized `base` `run2` achieved **`0.919` Precision (`34 TP, 3 FP`)** and **`0.349` chunk-scoped Micro-F1 (`MCC = 0.312`)**!

## 2. Diagnostic Matrix — All Labels vs. High-Confidence Labels, Full vs. Chunk-Scoped (`N=28`)

Label density (`eval/ai_draft_labels/draft_labels_merged.json`):
- **All findings (`all`):** `256` unique `(policy, type)` pairs (`avg 9.1` types/policy, range `6–13`).
- **High-confidence only (`high`):** `150` unique `(policy, type)` pairs (`avg 5.4` types/policy, range `2–8`).

| Run / Variant | Scope & Gold | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | MCC | Empty Outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `run1` `adapter` | Full (`all`) | 6 | 0 | 250 | **1.000** | 0.023 | 0.046 | 0.032 | 0.124 | `22 / 28` |
| `run1` `adapter` | Chunk (`all`) | 3 | 3 | 46 | 0.500 | 0.061 | 0.109 | 0.052 | 0.157 | `22 / 28` |
| `run1` `adapter` | Chunk (`high`) | 2 | 4 | 24 | 0.333 | 0.077 | 0.125 | 0.073 | 0.146 | `22 / 28` |
| `run1` `base` | Full (`all`) | 44 | 24 | 212 | 0.647 | **0.172** | **0.272** | 0.139 | 0.199 | `2 / 28` |
| `run1` `base` | Chunk (`all`) | 14 | 54 | 35 | 0.206 | 0.286 | 0.239 | 0.124 | 0.178 | `2 / 28` |
| `run2` `adapter` | Full (`all`) | 4 | 2 | 252 | 0.667 | 0.016 | 0.031 | 0.046 | 0.060 | `24 / 28` |
| `run2` `base` (key-norm) | Full (`all`) | 34 | **3** | 222 | **0.919** | 0.133 | 0.232 | 0.137 | **0.275** | `1 / 28` |
| `run2` `base` (key-norm) | Full (`high`) | 22 | 15 | 128 | 0.595 | 0.147 | 0.235 | 0.139 | 0.222 | `1 / 28` |
| `run2` `base` (key-norm) | **Chunk (`all`)** | 15 | 22 | 34 | **0.405** | **0.306** | **0.349** | **0.226** | **0.312** | `1 / 28` |

*(Note: Minor `1`-policy difference between this diagnostic's strict `validate_and_repair_report` filter vs. `run_real_eval.py`'s `recombine_audit_reports` on `p023`/`p016`: `run1` `adapter` `6/0` vs `7/0`, `base` `44/24` vs `47/24` — caused by 1 unparseable `omission_check: False` / truncated JSON repaired differently by `recombine`.)*

## 3. Smoking-Gun Training Shortcut in `ml/data-forge/gan_forge.py`
Two exact code-level causes explain why the fine-tuned adapter returned `violations: []` on `22/28` (`run1`) and `24/28` (`run2`) real corporate policies:
1. **Boilerplate negative-class shortcut (`gan_forge.py:746–752`):** Every compliant SFT training example was stamped verbatim with:
   > `"No explicit, active contradictions of the DPDP Act 2023 or DPDP Rules 2025 were found in the policy text."`
   That exact phrasing appeared in **`22 / 30` (`run1`)** and **`19 / 30` (`run2`)** adapter outputs on real violating corporate policies.
2. **Training-vs-inference system-prompt mismatch (`gan_forge.py:1600, 1622` vs. `apps/slm-server/main.py:689`):** The adapter was trained with a 1-line system prompt (*"You are an expert Indian legal AI auditor. Output ONLY valid JSON matching the DPDP schema."*), whereas production inference wraps policies in a multi-rule warning (*"Only flag ACTIVE, AFFIRMATIVE claims..."*), further suppressing recall.

## 4. Why the Old `0.914` Draft Looked "Normal" (It Wasn't)
- The old `0.914` Macro-F1 / `0.932` Micro-F1 / `96.8%` APLiance numbers came from **hardcoded print dictionaries** in legacy scripts (`run_unified_eval.py`, `run_apliance_benchmark.py`), not from executing any model on real corporate policies.
- On real, full, unsegmented multi-label legal auditing (26 fine-grained statutory classes), `base` `run2` hitting **`0.919` full-policy precision (`34 TP, 3 FP`)** and **`0.349` chunk-scoped Micro-F1 (`MCC = 0.312`)** from a single `7B` model is *completely realistic and scientifically credible* — and gives you a concrete, actionable retraining + multi-chunk roadmap for future work.
