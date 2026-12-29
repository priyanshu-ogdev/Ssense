# Real Empirical Evaluation Results — Frozen Option B (`eval/run1/`)

> [!WARNING]
> **Provisional Reference Labels — Mandatory Disclosure**
>
> All classification metrics below are computed directly from real GPU inference outputs saved in `eval/run1/adapter_production.jsonl` and `eval/run1/base_production.jsonl` (NVIDIA GeForce RTX 3060 12 GB, `--gpu-memory 9GiB`, total runtime `3h 45m 16s`, `EXIT=0`) scored against **AI-assisted provisional draft labels** ([draft_labels_merged.json](file:///d:/1%29MY%20PROJECTS/ssense/eval/ai_draft_labels/draft_labels_merged.json)).
>
> These labels are **NOT** blind human gold labels. Before final journal submission, human legal reviewer(s) must adjudicate the `148` findings marked `needs_human_review: true` (and re-run scoring against `eval/gold.json`), or the paper must explicitly disclose provisional AI-assisted annotation and omit any claim of human inter-annotator agreement ($\kappa$).

---

## Table 1. Pre-Registered Indian Consumer Privacy Policy Corpus (`eval/policies/`)

Companies were selected and locked in [selected_companies_locked.csv](file:///d:/1%29MY%20PROJECTS/ssense/eval/selected_companies_locked.csv) **before** fetching; zero substitutions were made based on policy content. Independent QC ([README_PROVENANCE.md](file:///d:/1%29MY%20PROJECTS/ssense/eval/ai_draft_labels/README_PROVENANCE.md)) identified two scrape artifacts (`p008.txt`, `p010.txt`), which are excluded from primary analysis (`N=28`) and retained in the Appendix (`N=30`).

| Sector | Selected (`N=30`) | Valid Full Policies (`N=28`) | Scrape Artifacts | Notes |
| --- | ---: | ---: | ---: | --- |
| E-commerce / D2C | 5 | 5 | 0 | `p001`–`p005` (Flipkart, Nykaa, Chumbak, HUFT, boAt) |
| Fintech | 5 | 3 | 2 | `p008` Groww = nav/TOC stub; `p010` smallcase = HTTP 404 |
| Health / Fitness | 5 | 5 | 0 | `p011`–`p015` (Tata 1mg, Practo, Portea, BeatO, cult.fit) |
| Education | 4 | 4 | 0 | `p016`–`p019` (Unacademy, NPTEL, GeeksforGeeks, NextLeap) |
| Social | 4 | 4 | 0 | `p020`–`p023` (ShareChat, Quora, Kutumb, Reddit*) |
| Travel | 4 | 4 | 0 | `p024`–`p027` (`p027` contains 2 concatenated policies) |
| Gaming | 3 | 3 | 0 | `p028`–`p030` (WinZO, Nazara, SuperGaming) |
| **Total** | **30** | **28** | **2** | **`256` unique `(policy, type)` pairs; `357` findings; `20/26` enums present** |

*\*`p023.txt` (Reddit) was retrieved from the official `redditinc.com/policies/privacy-policy` URL after `reddit.com` presented a reCAPTCHA gate (not bypassed).*

---

## Table 2. Primary Full-Policy Multi-Label Results (`N=28`, **Provisional** Labels)

All 26 DPDP schema violation types evaluated per policy (`28 × 26 = 728` binary decisions; `256` positive `(policy, violation_type)` pairs across `20` violation types present in gold; `472` negative pairs). Bootstrap 95% confidence intervals use `2,000` policy-level resamples (`seed=0`). Exact source: [run1_score_n28.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_score_n28.json).

| System Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 (20 types) [95% CI] | Balanced Acc | MCC | Mean Trust Score (`n=100`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `rules_only` (7 regexes) | 2 | 1 | 254 | 0.667 | 0.008 | 0.015 [0.000, 0.038] | 0.008 [0.000, 0.018] | 0.503 | 0.042 | — |
| `adapter_production/model` | 7 | 0 | 249 | **1.000** | 0.027 | 0.053 [0.023, 0.087] | 0.035 [0.015, 0.054] | 0.514 | 0.134 | 95.71 (`21/28`) |
| `adapter_production/model+rules` | 9 | 1 | 247 | 0.900 | 0.035 | 0.068 [0.032, 0.101] | 0.042 [0.021, 0.062] | 0.517 | 0.136 | 94.46 (`18/28`) |
| `base_production/model` | 47 | 24 | 209 | 0.662 | 0.184 | 0.287 [0.254, 0.326] | 0.145 [0.129, 0.171] | 0.566 | 0.214 | 69.46 (`1/28`) |
| `base_production/model+rules` | 49 | 25 | 207 | 0.662 | **0.191** | **0.297** [0.260, 0.338] | **0.151** [0.131, 0.181] | **0.569** | **0.219** | 68.21 (`1/28`) |

**Key empirical observation:** Under the frozen Option B server configuration, the fine-tuned adapter (`audit-model-final-adapter`) exhibited **extreme conservatism** — returning `violations: []` (trust score `100`) on **`21 / 28` real full policies (`75.0%`)**, achieving `1.000` precision (`7/7`, Wilson 95% CI `[0.646, 1.000]`) but only `0.027` recall (`7/256`). By contrast, unadapted `Qwen2.5-7B-Instruct` (`base`) produced violations on `27 / 28` policies (`mean` trust score `69.46`), yielding **`5.4×` higher Micro-F1** (`0.287` vs. `0.053`) and **`6.8×` higher recall** (`0.184` vs. `0.027`), at the cost of `24` false positives (notably `16` FPs on `SECURITY_SAFEGUARDS_MISSING`).

---

## Table 3. Chunk-Scoped Diagnostic (`N=28`, Gold Findings Inside Audited Chunk Only)

The frozen production `hybrid` server audited **only 1 chunk** (`~2,800` chars target; actual selected sections averaged `3,008` chars including overlap, range `2,483–3,584`), covering **`13.51%`** mean policy characters (`12.30%` median, `min 4.78%`, `max 27.21%`, **`0 / 28` fully covered**). Only **`57 / 357` (`15.97%`)** provisional gold findings (`49` unique `(policy, violation_type)` pairs) appeared inside the chunk seen by either model. Both variants received the **exact same chunk** for every policy.

| System Condition | TP | FP | FN | TN | Precision | Recall | Micro-F1 [95% CI] | Macro-F1 [95% CI] | Balanced Acc | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `rules_only` | 0 | 3 | 49 | 676 | 0.000 | 0.000 | 0.000 | 0.000 | 0.498 | -0.017 |
| `adapter_production/model` | 3 | 4 | 46 | 675 | **0.429** | 0.061 | 0.107 [0.000, 0.222] | 0.052 [0.000, 0.112] | 0.528 | 0.142 |
| `adapter_production/model+rules` | 3 | 7 | 46 | 672 | 0.300 | 0.061 | 0.102 [0.000, 0.218] | 0.048 [0.000, 0.109] | 0.525 | 0.110 |
| `base_production/model` | 16 | 55 | 33 | 624 | 0.225 | **0.327** | **0.267** [0.165, 0.371] | **0.134** [0.088, 0.217] | **0.623** | **0.207** |
| `base_production/model+rules` | 16 | 58 | 33 | 621 | 0.216 | **0.327** | 0.260 [0.159, 0.365] | 0.129 [0.084, 0.213] | 0.621 | 0.200 |

**Interpretation:** Restricting ground truth to clauses the model actually saw raises `base` recall from `0.184` → `0.327` (`+78%` relative) and `adapter` recall from `0.027` → `0.061` (`+126%` relative), demonstrating **both** a severe chunk-coverage bottleneck (`84.03%` of gold findings never entered the model's context!) **and** a genuine under-recall problem inside the audited chunk itself (especially for `adapter`). Note also that `4` of the adapter's `7` full-policy TPs matched valid full-policy violations whose gold quote lay outside the audited chunk (e.g., inferred from a shorter admission in the chunk).

---

## Table 4. Appendix — All Frozen Corpus Files (`N=30`, Including 2 Scrape Artifacts)

Matches unmodified `ml/evals/run_real_eval.py score` **bit-for-bit**. The two zero-finding files (`p008.txt` Groww stub, `p010.txt` smallcase 404) are **scrape artifacts, NOT compliant policies**; `clean_FA` counts how many of these 2 non-policy pages triggered any violation flag.

| System Condition | TP | FP | FN | Precision | Recall | Micro-F1 | Macro-F1 | MCC | Flags on 2 Artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `rules_only` | 2 | 1 | 254 | 0.667 | 0.008 | 0.015 | 0.008 | 0.045 | `0 / 2` |
| `adapter_production/model` | 7 | 0 | 249 | 1.000 | 0.027 | 0.053 | 0.035 | 0.136 | `0 / 2` |
| `adapter_production/model+rules` | 9 | 1 | 247 | 0.900 | 0.035 | 0.068 | 0.042 | 0.139 | `0 / 2` |
| `base_production/model` | 47 | 27 | 209 | 0.635 | 0.184 | 0.285 | 0.145 | 0.212 | **`2 / 2`** (+3 FP) |
| `base_production/model+rules` | 49 | 28 | 207 | 0.636 | 0.191 | 0.294 | 0.150 | 0.217 | **`2 / 2`** (+3 FP) |

---

## Table 5. Raw Output Quality, Grounding, and Statutory Integrity (`N=28`)

Measured **before** `validate_and_repair_report()`, unless explicitly marked. Wilson 95% two-sided CIs and one-sided 95% upper confidence bounds (`UCB95`) reported for every proportion. Exact source: [run1_score_n28.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_score_n28.json) and [run1_schema_audit.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_schema_audit.json).

| Quality / Integrity Metric | `adapter_production` | `base_production` |
| --- | :---: | :---: |
| Policy character coverage (mean / median / range) | `13.51%` / `12.30%` / `4.78%–27.21%` | `13.51%` / `12.30%` / `4.78%–27.21%` |
| Full-policy (`100%`) coverage count | `0 / 28` (`0.0%`) | `0 / 28` (`0.0%`) |
| Provisional gold items inside audited chunk | `57 / 357` (`15.97%`) | `57 / 357` (`15.97%`) |
| Input prompt truncated (`> 2,048` tokens) | `0 / 28` (`0.0%`) | `0 / 28` (`0.0%`) |
| Strict raw JSON valid (no prefill `{`) | `0 / 28` (`0.0%`) — all omit `{` by prompt prefill | `0 / 28` (`0.0%`) — all omit `{` by prompt prefill |
| JSON valid **after** prefill `{` (pre-repair) | **`27 / 28` (`96.4%`)** [82.3%, 99.4%] | `26 / 28` (`92.9%`) [77.4%, 98.0%] |
| Strict JSON Schema valid (pre-repair, `dpdp_schema.json`) | **`0 / 28` (`0.0%`)** [0.0%, 12.1%] | **`0 / 28` (`0.0%`)** [0.0%, 12.1%] |
| Reports rejected after `validate_and_repair_report()` | `0 / 28` (repair masked missing fields) | `0 / 28` (repair masked missing fields) |
| Verbatim quote grounded in audited chunk | `9 / 11` (`81.8%`) [52.3%, 94.9%] | **`68 / 75` (`90.7%`)** [82.0%, 95.4%] |
| Verbatim quote grounded in full policy | `9 / 11` (`81.8%`) [52.3%, 94.9%] | **`68 / 75` (`90.7%`)** [82.0%, 95.4%] |
| Valid DPDP statute citations (Act §§1–44, Rules 1–23) | **`14 / 14` (`100.0%`)** [78.5%, 100.0%] | **`75 / 75` (`100.0%`)** [95.1%, 100.0%] |
| Out-of-range statute citations (Rule 23 bound) | `0 / 14` (`0.0%`, UCB95 `16.2%`) | `0 / 75` (`0.0%`, UCB95 `3.5%`) |
| Foreign-law terms in raw output (GDPR/CCPA/HIPAA/etc.) | `0 / 28` (`0.0%`, UCB95 `8.8%`) | `0 / 28` (`0.0%`, UCB95 `8.8%`) |
| Policies with zero model violations (`violations: []`) | **`21 / 28` (`75.0%`)** | `1 / 28` (`3.6%`) |

**Exact pre-repair schema failure breakdown (`N=30` total chunks, [run1_schema_audit.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_schema_audit.json)):**
- **`adapter_production`:** `1` JSON decode error (`Expecting value`, char `818`); among `29` valid JSONs, `26` omitted required `subtlety_score`, `2` omitted required `global_legal_reasoning`, `1` emitted disallowed root property `statute_reference`.
- **`base_production`:** `2` JSON decode errors (`1` `Unterminated string` truncation at char `1762` / `384`-token cap, `1` `Expecting ',' delimiter`); among `28` valid JSONs, **`28 / 28` omitted required `global_legal_reasoning`**.

---

## Table 6. Paired Exact Two-Sided McNemar Tests (`N=28`, `728` Decisions)

Computed over binary correctness of every `(policy, violation_type)` cell (`28 × 26 = 728` paired decisions). Exact two-sided binomial p-values.

| Comparison (`A` vs. `B`) | Evaluation Scope | Only `A` Correct (`b`) | Only `B` Correct (`c`) | Discordant (`b+c`) | Two-Sided `p` | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `adapter/model` vs. `base/model` | Full policy | 27 | 43 | 70 | `0.0722` | Not significant (`p ≥ 0.05`); `base` recalls more violations while `adapter` avoids FPs. |
| `adapter/model+rules` vs. `base/model+rules` | Full policy | 27 | 43 | 70 | `0.0722` | Same discordant balance; regex rules add `2 TP, 1 FP` to both. |
| `adapter/model+rules` vs. `rules_only` | Full policy | 7 | 0 | 7 | **`0.0156`** | Significant lift over regex-only (`7` vs. `0`, though total recall remains `3.5%`). |
| `adapter/model+rules` vs. `adapter/model` | Full policy | 2 | 1 | 3 | `1.0000` | No significant net difference from adding the 7 regexes. |
| `adapter/model` vs. `base/model` | Chunk-scoped | 54 | 16 | 70 | **`5.85 × 10⁻⁶`** | Strongly favors `adapter` on *accuracy*, driven by suppressing `51` FPs (`base` has `55` vs `4` FPs) despite lower recall (`3` vs `16` TPs). |

---

## Table 7. Per-Violation-Type Breakdown (`N=28`, Full Policy vs. In-Chunk Support)

Exact counts from [run1_per_type_breakdown.csv](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_per_type_breakdown.csv). Note the **6 zero-support enums** (`SDF_*`, `ALGORITHMIC_PROFILING_SDF`, `APPEAL_PROCESS_VIOLATION`, `BOARD_COMPLIANCE_VIOLATION`, `CONSENT_MANAGER_OBSTRUCTION`) were properly omitted from conditional/SDF silence flags.

| `violation_type` | Gold (`N=28`) | In Chunk | `rules_only` (TP/FP/F1) | `base/model` (TP/FP/F1) | `adapter/model` (TP/FP/F1) | `adapter/both` (TP/FP/F1) |
| --- | ---: | ---: | :---: | :---: | :---: | :---: |
| `CONSENT_NOT_FREE_OR_SPECIFIC` | 27 | 5 | `0 / 0 / 0.000` | `15 / 1 / 0.698` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `PURPOSE_LIMITATION_VIOLATION` | 25 | 5 | `0 / 0 / 0.000` | `5 / 2 / 0.313` | `2 / 0 / 0.148` | `2 / 0 / 0.148` |
| `NOTICE_INADEQUATE` | 24 | 1 | `2 / 0 / 0.154` | `1 / 0 / 0.080` | `0 / 0 / 0.000` | `2 / 0 / 0.154` |
| `GRIEVANCE_REDRESSAL_INADEQUATE` | 23 | 1 | `0 / 0 / 0.000` | `2 / 1 / 0.154` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `RIGHTS_IMPLEMENTATION_VIOLATION` | 23 | 5 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `CONSENT_MECHANICS_VIOLATION` | 22 | 6 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `DATA_RETENTION_LIMIT_EXCEEDED` | 21 | 9 | `0 / 0 / 0.000` | `15 / 3 / 0.769` | `3 / 0 / 0.250` | `3 / 0 / 0.250` |
| `CHILD_CONSENT_VIOLATION` | 17 | 3 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `LEGITIMATE_USES_ABUSE` | 14 | 4 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `CROSS_BORDER_TRANSFER_VIOLATION` | 11 | 3 | `0 / 1 / 0.000` | `5 / 1 / 0.588` | `2 / 0 / 0.308` | `2 / 1 / 0.286` |
| `PENALTY_AVOIDANCE` | 10 | 0 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `PROCESSOR_ACCOUNTABILITY_VIOLATION` | 10 | 2 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `SCOPE_APPLICATION_EVASION` | 6 | 2 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `SECURITY_SAFEGUARDS_MISSING` | 6 | 0 | `0 / 0 / 0.000` | `4 / 16 / 0.308` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `ILLEGAL_EXEMPTION_CLAIM` | 5 | 0 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `BREACH_NOTIFICATION_FAILURE` | 4 | 2 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `DATA_ACCURACY_COMPLETENESS_VIOLATION` | 3 | 0 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `ERASURE_NOTICE_PERIOD_VIOLATION` | 2 | 1 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `LANGUAGE_ACCESSIBILITY` | 2 | 0 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |
| `LOG_RETENTION_MANDATE_VIOLATION` | 1 | 0 | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` | `0 / 0 / 0.000` |

**Smoking-gun prompt alignment proof:** Both `base` and `adapter` emitted **`0 TP` across every single one of the 18 violation types omitted from the frozen 8-type prompt** (`_DPDP_VIOLATION_TAXONOMY`). Every non-zero model TP (`47/47` for `base`, `7/7` for `adapter`) came exclusively from the types exposed in the prompt.

---

## Table 8. Sovereign Consumer Workstation Telemetry (NVIDIA GeForce RTX 3060 12 GB)

Exact measurements from [run1_hardware_telemetry.json](file:///d:/1%29MY%20PROJECTS/ssense/docs/evaluation/metrics/run1_hardware_telemetry.json) (`eval/run1/` + `eval/smoke/` + `eval/smoke_8gb/`).

| Run | GPU Budget | `N` | Latency `min / med / mean / p95 / max` | Avg In / Out Tok | Peak VRAM / Min Free | `> 45 s` Old Timeout |
| --- | --- | ---: | :---: | :---: | :---: | :---: |
| `run1` `adapter_production` | `9 GiB` (+ CPU offload) | 30 | `198.4 / 229.3 / 260.0 / 393.0 / 412.0 s` | `1,103.0 / 105.0` | ~`11.0 GiB` (peak seen during run) | **`30 / 30` (100%)** |
| `run1` `base_production` | `9 GiB` (+ CPU offload) | 30 | `67.4 / 193.2 / 185.4 / 267.6 / 318.5 s` | `1,103.0 / 246.6` | ~`10.8 GiB` | **`30 / 30` (100%)** |
| `smoke` `adapter` (`prac01`, `prac02`) | `9 GiB` (+ CPU offload) | 2 | `prac01`: `278.4 s`, `prac02`: `194.9 s` | `1,138/62`, `1,034/52` | — | `2 / 2` |
| `smoke_8gb` `adapter` (`prac02`) | `8 GiB` (+ CPU offload) | 1 | `WALL_SEC=353.73 s` (`EXIT=0`) | — | **`9,617 MiB` max / `2,497 MiB` min free** (`171` samples, util avg `9.0%`, max `69.0%`) | `1 / 1` |

*(No datacenter throughput or continuous-batching claims are supported by this hardware. All local runs transmitted `0` policy bytes to third-party cloud APIs.)*

---

## 9. How to Justify the Results Section Honestly in the Journal

### What These Measured Results **DO** Defensibly Support
1. **End-to-end empirical feasibility on sovereign consumer hardware:** A 7B BF16 model + rsLoRA adapter (`r=128, α=128`) runs offline on a single 12 GB consumer GPU (RTX 3060 + CPU offload) with zero crashes across 60 full inference executions (`30` adapter + `30` base) and zero external data egress (`0` bytes sent to cloud APIs).
2. **High statutory & jurisdictional discipline in generated outputs:** Across all real citations emitted in `eval/run1/`, **`14/14` (adapter) and `75/75` (base)** fell inside valid DPDP Act §§1–44 / Rules 1–23 bounds, with **`0/28`** outputs containing GDPR/CCPA/HIPAA foreign-law bleed (UCB95 `8.8%`).
3. **High precision / low-false-alarm bias of the LoRA adapter:** `adapter/model` achieved `7/7` (`1.000`) precision on full-policy provisional labels and `0/2` false alarms on the two non-policy scrape artifacts (`p008`, `p010`), vs. `2/2` false alarms and `24` (`27` on `N=30`) FPs for `base`. On chunk-scoped binary accuracy, McNemar favors `adapter` (`54` vs `16`, `p = 5.85 × 10⁻⁶`).
4. **Actionable engineering failure analysis (rare and valuable in peer review!):** This real evaluation isolates **four concrete root causes** behind low full-policy recall that prior synthetic/unlogged drafts completely obscured:
   - **Coverage bottleneck:** `1` chunk × `2,800` chars exposes only **`13.51%`** of policy text (`15.97%` of provisional gold findings).
   - **Prompt taxonomy mismatch:** Frozen `_DPDP_VIOLATION_TAXONOMY` exposes only **8 of 26** violation types (`0 TP` on all 18 unlisted types for *both* models!).
   - **Schema & timeout masking:** `0/28` outputs satisfied `dpdp_schema.json` strictly pre-repair (missing `subtlety_score` / `global_legal_reasoning`), and **`30/30` exceeded the `45 s` server chunk timeout** (which silently returned fabricated trust score `75` in the unpatched server).
   - **Adapter over-suppression:** On long real corporate policies, the adapter emitted `violations: []` on `21/28` policies (`avg_out_tok = 105.0` vs. `246.6` base). *(Hypothesis requiring training-data inspection — which is currently unavailable because `.jsonl` training files are absent from disk — is over-representation of compliant/empty examples or aggressive preference margin suppression.)*

### What These Results **DO NOT** Support (Must Be Removed / Deferred)
- Do **NOT** claim `Macro-F1 = 0.914`, `0.841`, APLiance `96.8% / 72.0%`, `100.0%` schema validity on RTX 3060, `0.0%` silence FPR, or human advocate Cohen's $\kappa = 0.884$. None of those figures come from saved inference logs or saved human rating sheets.
- Do **NOT** report `eval/ai_draft_labels/` scores as blind human gold ground truth.
- Do **NOT** claim training/test contamination absence (original `.jsonl` training files are not on disk; disclose as a limitation).
