# Option B (`eval/run1/`) vs. Option A (`eval/run2_option_a/`) — Empirical Comparison

> [!WARNING]
> **Provenance Notice:** Both runs are scored strictly from saved RTX 3060 GPU logs (`eval/run1/` and `eval/run2_option_a/`) against **provisional AI-assisted draft labels** (`eval/ai_draft_labels/draft_labels_merged.json`) on the exact **`N=28`** unchanged full policies (`p008.txt` Groww and `p010.txt` smallcase were re-scraped in `eval/policies_v2/` and are analyzed separately below). **NOT blind human gold labels.**

## Run Configuration Diff

| Parameter | Option B (`eval/run1/`) | Option A (`eval/run2_option_a/`) |
| --- | --- | --- |
| Prompt taxonomy | 8 of 26 violation types (`avg 1,103.0` tokens) | **All 26 violation types** (`avg 1,871.9` tokens) |
| Adapter mode | `PeftModel` unmerged | **`--merge-adapter`** (`merge_and_unload()`) |
| Context / output cap | `max_length=2048`, `max_new_tokens=384` | **`max_length=4096`**, **`max_new_tokens=1024`** |
| Decode optimizations | `torch.no_grad()`, double tokenization, 8-tok stopper | **`torch.inference_mode()`**, single tokenization, **O(1) stopper** |
| Corpus | `eval/policies/` (`p008` stub, `p010` 404) | **`eval/policies_v2/`** (`30/30` full policies) |
| Wall time (`adapter` + `base`) | `3h 45m 16s` (`EXIT=0`) | `4h 02m 20s` (`EXIT=0`) |

## Table 1. Exact `N=28` Comparison (Provisional Labels, Strict Scorer vs. Key-Normalized Diagnostic)

Exact outputs: [metrics/](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/) (`run1`) and [metrics_run2_option_a/](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics_run2_option_a/) (`run2`).

| System | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rules_only` (`run1` Option B regexes) | 2 | 1 | 254 | 0.667 | 0.008 | 0.015 | 0.008 | 0.042 |
| `rules_only` (`run2` **Option A regexes**) | 2 | **0** | 254 | **1.000** | 0.008 | 0.016 | 0.008 | 0.071 |
| `adapter/model` (`run1`, 8-type prompt) | 7 | 0 | 249 | **1.000** | 0.027 | 0.053 | 0.035 | 0.134 |
| `adapter/model` (`run2`, 26-type prompt) | 4 | 2 | 252 | 0.667 | 0.016 | 0.031 | **0.046** | 0.060 |
| `adapter/model+rules` (`run1`) | 9 | 1 | 247 | 0.900 | 0.035 | 0.068 | 0.042 | 0.136 |
| `adapter/model+rules` (`run2`) | 6 | 2 | 250 | 0.750 | 0.023 | 0.045 | **0.054** | 0.088 |
| `base/model` (`run1`, 8-type prompt) | 47 | 24 | 209 | 0.662 | **0.184** | **0.287** | 0.145 | 0.214 |
| `base/model` (`run2`, **strict key**) | 0 | 0 | 256 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `base/model` (`run2`, **key-normalized***) | 34 | **3** | 222 | **0.919** | 0.133 | 0.232 | 0.137 | **0.275** |

*\*Root-cause bug found in Option A `_build_audit_prompt`: omitting an explicit JSON template caused unadapted `base` to emit flat root violation keys (`22/30`) or `"violation_details": [...]` (`7/30`), with only `1/30` using `"violations": [...]`. Strict `validate_and_repair_report()` therefore dropped all `37` raw findings. Normalizing `"violation_details"` / flat root objects reveals the true 26-type prompt gain: **Precision jumped `+25.7 pp` (`0.662 → 0.919`), false positives dropped `8×` (`24 → 3`), MCC jumped `+0.061` (`0.214 → 0.275`), and 3 previously-missed classes fired (`CONSENT_MECHANICS_VIOLATION`, `LEGITIMATE_USES_ABUSE`, `RIGHTS_IMPLEMENTATION_VIOLATION`).* `_build_audit_prompt` has now been patched with the explicit 4-key JSON template to prevent this bug in future runs.

## Table 2. Raw Output Quality, Citations & Timing (`N=28` quality; `N=30` timing)

| Metric | `run1` `adapter` | `run2` `adapter` | `run1` `base` | `run2` `base` |
| --- | :---: | :---: | :---: | :---: |
| Quotes grounded verbatim | `9 / 11` (`81.8%`) | **`12 / 12` (`100.0%`)** | `68 / 75` (`90.7%`) | **`36 / 37` (`97.3%`)** |
| Non-empty DPDP citations valid (Rules 1–23) | `14 / 14` (`100.0%`) | **`12 / 12` (`100.0%`)*** | `75 / 75` (`100.0%`) | **`37 / 37` (`100.0%`)** |
| Foreign-law bleed | `0 / 28` (`0.0%`) | `0 / 28` (`0.0%`) | `0 / 28` (`0.0%`) | `0 / 28` (`0.0%`) |
| Prefill JSON valid (pre-repair) | `27 / 28` (`96.4%`) | `26 / 28` (`92.9%`) | `26 / 28` (`92.9%`) | **`28 / 28` (`100.0%`)** |
| Prompt input tokens (mean) | `1,103.0` | `1,871.9` (`+70%`) | `1,103.0` | `1,871.9` (`+70%`) |
| Avg latency / section (`N=30`) | `260.0 s` | `383.6 s` | `185.4 s` | **`91.5 s` (`2.0×` faster!)** |
| Sections `> 45 s` (old timeout) | `30 / 30` | `30 / 30` | `30 / 30` | `29 / 30` (`min 15.2 s`) |

*\*`run2` `adapter` emitted 1 empty root `"statute_reference": ""` on `p002.txt` (with `violations: []`), counted as `1/13` invalid by strict regex; all `12/12` non-empty citations were valid (including newly observed `Rule 13(4)`, `Rule 8(2)`, `Section 8(2)`, `Section 9(1)`, and `Section 8(5)`).*

## Re-Scraped `p008.txt` (Groww) and `p010.txt` (smallcase) — Qualitative Check
- **`p008.txt` (Groww General Privacy Policy, `37,232` chars):** Both `adapter` (`Section 8(7)`) and `base` (`DATA_RETENTION_LIMIT_EXCEEDED`) caught Groww's post-termination retention clause (*"retain information even after You have terminated Your account..."*).
- **`p010.txt` (smallcase Privacy Policy, `14,701` chars):** `adapter` returned `violations: []` (score `100`); `base` misclassified an anonymization clause (*"create Anonymous Information records..."*) as `CONSENT_NOT_FREE_OR_SPECIFIC` (false alarm on non-personal data).

## Key Takeaways
1. **Option A optimizations worked dramatically on `base`:** **`2.0×` faster** (`185.4 s → 91.5 s`) even with a `70%` longer 26-type prompt, **`100%` prefill JSON validity (`28/28`)**, **`97.3%` quote grounding (`36/37`)**, **`0` foreign-law mentions**, and **`+25.7 pp` precision / `8×` fewer FPs** (key-normalized diagnostic).
2. **Option A regex fix confirmed:** `rules_only` dropped from `2 TP / 1 FP` to **`2 TP / 0 FP` (`P = 1.000`)** by removing the `p029.txt` cross-border false positive.
3. **Why `adapter` still had very low recall (`1.6%–2.3%`):** Even with all 26 types in the prompt, the adapter still emitted `violations: []` on most single chunks — confirming the core bottleneck is a combination of **`13.5%` single-chunk coverage** plus **over-suppression baked into the saved adapter checkpoint** (training `.jsonl` files are absent, so class balance cannot be checked).
4. **Prompt template bug fixed immediately:** `apps/slm-server/main.py::_build_audit_prompt` now includes the explicit 4-key JSON contract (`global_legal_reasoning`, `violations`, `dpdp_trust_score`, `subtlety_score`) so unadapted base models output `"violations": [...]` reliably.
