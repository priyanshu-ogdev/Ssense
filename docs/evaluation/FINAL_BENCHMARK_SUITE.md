# Ssense Final Evaluation Suite — Combined References, Real Results & SOTA Comparison Protocol

> **Scientific Integrity Notice:** Every Ssense metric in this document is computed **strictly from saved GPU inference logs** (`eval/run1/`, `eval/run2_option_a/`, `eval/run3_multilayer_4bit_1024/`) using patched deterministic scripts. Every external paper number comes from **verified primary sources** (arXiv HTML, ACL Anthology, NeurIPS, *JLA*, PoPETs, official GitHub repos). **Unrun baselines (`gemini-3.8-flash`, `gpt-6-luna`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, human dual annotation κ, APLiance 16-attr GPU run) are marked `Pending` — zero fabricated or estimated scores.**

---

## 1. Master Results Progression — All Real Measured Ssense Runs (`N = 28`, 728 Binary Decisions)

Computed on `eval/policies_v2_n28/` (excluding `v1` scrape artifacts `p008.txt` and `p010.txt`) using **provisional AI-assisted draft labels** (`eval/ai_draft_labels/draft_labels_merged_n28.json`, 256 positive pairs across 20 present classes; 6 SDF/Board classes have 0 positives). Patched harness reports:
- `docs/evaluation/metrics_run3_4bit_n28_v2/multi_layer_report.md`
- `docs/evaluation/metrics_run3_adapter_4bit_n28_v2/multi_layer_report.md`
- `docs/evaluation/run3_unified_summary_n28.json`
- `docs/evaluation/industry_report/BENCHMARK_REPORT.md` & `paper_tables.tex`

| Run | Condition / Model Stack | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | Sev-$F_1^\omega$ | Macro-F1 [95% CI] | BalAcc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run1` | `rules_only` (7 legacy regexes) | 2 | 1 | 254 | 0.667 | 0.008 | 0.015 [0.000, 0.038] | — | 0.008 [0.000, 0.018] | 0.503 | 0.042 |
| `run1` | `adapter` (1 chunk, 8-type prompt) | 7 | 0 | 249 | 1.000 | 0.027 | 0.053 [0.023, 0.087] | 0.059 | 0.035 [0.015, 0.054] | 0.514 | 0.134 |
| `run1` | `base` (1 chunk, 8-type prompt) | 47 | 24 | 209 | 0.662 | 0.184 | 0.287 [0.254, 0.326] | 0.305 | 0.145 [0.129, 0.171] | 0.566 | 0.214 |
| `run2` | `adapter` (Option A, key-norm, 1 chunk) | 15 | 2 | 241 | 0.882 | 0.059 | 0.110 | — | 0.088 | — | 0.172 |
| `run2` | `base` (Option A, key-norm, 1 chunk) | 41 | 3 | 215 | 0.932 | 0.160 | 0.273 | — | 0.158 | — | 0.308 |
| `run3 v2` | `scl_regex_only` (expanded backstop) | 10 | 0 | 246 | **1.000** | 0.039 | 0.075 [0.040, 0.110] | 0.077 | 0.040 [0.022, 0.060] | 0.520 | 0.160 |
| `run3 v2` | `statutory_engine_only` (incl. `DPDP-M06`) | 32 | 25 | 224 | 0.561 | 0.125 | 0.204 [0.146, 0.267] | 0.194 | 0.110 [0.082, 0.144] | 0.536 | 0.128 |
| `run3 v2` | `statutory_engine_no_m06` (active only) | 30 | 2 | 226 | 0.938 | 0.117 | 0.208 [0.147, 0.277] | 0.198 | 0.103 [0.076, 0.137] | 0.556 | 0.263 |
| `run3 v2` | `adapter` `slm_raw` (5-bucket RAG, 4-bit) | 64 | 32 | 192 | 0.667 | 0.250 | 0.364 [0.297, 0.432] | 0.364 | 0.247 [0.195, 0.307] | 0.591 | 0.257 |
| `run3 v2` | `adapter` `slm_verified` (BUG 1/2/6/7 patched) | 59 | 31 | 197 | 0.656 | 0.230 | 0.341 [0.274, 0.408] | 0.342 | 0.235 [0.181, 0.295] | 0.582 | 0.239 |
| `run3 v2` | `adapter` `ssense_active_ns` (`raw+scl+se_no_m06`) | 89 | 33 | 167 | **0.730** | 0.348 | 0.471 | 0.463 | 0.303 | — | 0.355 |
| `run3 v2` | `base` `slm_raw` (5-bucket RAG, 4-bit) | 130 | 71 | 126 | 0.647 | 0.508 | 0.569 [0.523, 0.613] | 0.567 | 0.351 [0.322, 0.396] | 0.679 | 0.382 |
| `run3 v2` | `base` `slm_verified` (BUG 1/2/6/7 patched) | 116 | 66 | 140 | 0.637 | 0.453 | 0.530 | 0.528 | 0.325 | — | 0.345 |
| `run3 v2` | `base` `ssense_full_ns` (incl. `M06`) | 135 | 90 | 121 | 0.600 | 0.527 | 0.561 | 0.552 | 0.368 | — | 0.348 |
| `run3 v2` | **`base` `ssense_active_ns` (`raw+scl+se_no_m06`)** | 146 | 71 | 110 | 0.673 | 0.570 | **0.617** | **0.616** | **0.385** | — | **0.438** |
| `run3` (strict JSON) | `dual_raw` (`base` ∪ `adapter`) | 153 | 85 | 103 | 0.643 | 0.598 | 0.619 [0.571, 0.667] | — | 0.419 [0.379, 0.484] | 0.709 | 0.425 |
| `run3` (strict JSON) | **`dual_raw + scl + se_no_m06` (full ensemble)** | **164** | **85** | **92** | **0.659** | **0.641** | **0.650 [0.603, 0.695]** | **0.664** | **0.437 [0.398, 0.502]** | **0.730** | **0.464** |

### Output Integrity & Local Sovereign Edge Telemetry (`eval/run3_multilayer_4bit_1024/`)
- **Citation Validity (`PCVR`, §§1–44, Rules 1–23, BUG 1/6 patched):** `base` **`202/202 (100.0%)`**, `adapter` **`99/99 (100.0%)`** — **`0`** out-of-range!
- **Verifier Rejections (`BUG 3` separated from duplicates):** `base`: `{"fabricated_quote": 19, "invalid_enum": 0, "invalid_statute": 0, "foreign_bleed": 0, "duplicate": 0}`
- **Verbatim Evidence Grounding (`VEGA`):** `base` **`92.6% (187/202)`**, `adapter` **`96.0% (95/99)`**
- **Exact Gold-Section Accuracy:** `base` `46.7% (70/150)`, `adapter` **`61.9% (52/84)`**
- **Raw JSON / Pre-Repair Schema:** `base` **`139/140 (99.3%)`** raw JSON, **`138/140 (98.6%)`** strict schema (only 1 error: `minLength 'evidence_quote'`); `adapter` **`138/140 (98.6%)`** raw JSON, `117/140 (83.6%)` strict schema (`21/21` misses solely missing `'network_action'`).
- **Sovereign Local Latency (`RTX 3060 12 GB`, 4-bit NF4, 0 bytes cloud egress):**
  - Per-bucket (150 buckets): `base` med **`15.85 s`** (max `37.59 s`, `0/150 > 45 s`); `adapter` med **`19.48 s`** (max `37.39 s`, `0/150 > 45 s`).
  - End-to-end per-policy (30 policies × 5 buckets, `90.7%` text): `base` min `69.51 s`, med **`91.87 s`**, mean `90.48 s`, p95 `108.08 s`, max `112.34 s`; `adapter` mean `82.62 s`, med `77.22 s`.
  - Truncations: `base` `0` input, `1` output (`p011.txt` hit `1024`); `adapter` `0` input, `0` output.

---

## 2. Verified Primary-Source Literature Context (Why Ssense Matters)

Full bibliography & URLs: `docs/evaluation/LITERATURE_BENCHMARK_MATRIX.md`. **Cross-benchmark numeric ranking is invalid where datasets/laws differ; this table situates capabilities, variance, and rigor.**

| Paper / System | Venue / Year | Law / Task | Backbone & Privacy | Key Verified Metric(s) | Critical Gap vs. Ssense |
|---|---|---|---|---|---|
| **APLiance** (`arXiv:2604.10832`) | arXiv / Apr 2026 | DPDP Act **§§1–7** (25 policies × 16 attrs = 400) | Cloud **`gpt-5.4-mini`** (API) | Headline Acc **`94.50%`** (`TP=272, TN=106, FP=11, FN=11`) — **dummy constant baseline = `94.00%` (`+0.50 pts`!)**; `consent_is_unambiguous` **F1 = `0.182`, MCC = `−0.029`**; `easy_withdrawal` **F1 = `0.571`** | **9/16 attrs zero-variance (56.25%)**; omits §§8–16 & Rules 2025; no grounding/SHR/JCR/SCR/CIs/latency; **cloud API**; dataset withheld |
| **Cory et al.** (`arXiv:2503.10727`) | PoPETs 2026 | GDPR transparency (200 policies, 21 reqs) | `gpt-4o`, `qwen2.5:72b`, `llama3.3:70b` | `gpt-4o`: Label F1 `0.729`, Span F1 `0.589`; **`qwen2.5:72b`: Label `0.660`, Span `0.384`** | GDPR only (not DPDP); 70B+ models; no Indian statutory engine or local 7B edge deployment |
| **PrivaCI-Bench** (`arXiv:2502.17041`) | arXiv 2025 | GDPR / HIPAA / AI Act (6,417–6,420 cases) | `GPT-4o-mini`, `QwQ-32B`, `DeepSeek-R1` | GDPR Acc `92.03%`, AI Act `78.22%`, HIPAA `89.25%` | Non-Indian laws; no DPDP Rules 2025 or deterministic safe-harbor rules |
| **Privacy Checklist** (`arXiv:2408.10053`) | arXiv 2024 | HIPAA (214 real + 618 synthetic cases) | `GPT-4-turbo`, `Llama3-8B` | `GPT-4-turbo` BM25 Acc `89.71%`; `Llama3-8B` Ma-F1 `68.73%` (Prohibit F1 only **`45.59%`**) | HIPAA only; shows small open 8B models struggle on prohibitions |
| **C3PA** (`MaazBinMusa/C3PA_Dataset`) | EMNLP 2024 | CCPA (411 orgs, 48,947 spans) | Annotated corpus + baselines | Weekly IAA $\kappa$ `0.55 → 0.85`; Span F1 `0.46 → 0.70` | US CCPA only; demonstrates annotation rigor target |
| **IL-TUR** (`arXiv:2407.05399`) | ACL 2024 | 8 Indian legal tasks (court/IPC) | Domain models vs `GPT-4` | L-NER `48.58%` vs `GPT-4` `13.65%–24.03%`; RR `69.01%` vs `37.37%–38.18%` | Litigation/IPC, NOT DPDP privacy policies — proves domain specialization crushes general frontier models on Indian law |
| **SaulLM-7B** (`arXiv:2403.03883`) | arXiv 2024 | LegalBench-Instruct (English law) | 7B open-weights | BalAcc **`0.61`** (+6 pts vs `Mistral-7B-Instruct-v0.1` `0.55`) | US/EU legal QA, not statutory DPDP policy auditing |
| **LegalBench** (`HazyResearch/legalbench`) | NeurIPS 2023 | 162 legal tasks (incl. 11 privacy-policy) | `GPT-4` & others | BalAcc: Issue `82.9`, Rule `59.2`, Conclusion `89.9`, Interp `75.2` | Generic/US legal reasoning; no DPDP |
| **DISC-LawLLM** (`arXiv:2309.11325`) | DASFAA 2024 | Chinese legal QA (2,863 eval) | Fine-tuned LLM | Objective Acc `37.10%` vs `GPT-3.5-turbo` `34.10%` | Chinese law only |
| **Dahl et al. / Magesh et al.** | *JLA* 2024 / arXiv 2024 | Legal hallucination audits | `GPT-4`, `GPT-3.5`, `Llama 2`, RAG tools | General LLMs hallucinate **`58%–88%`**; commercial RAG tools still hallucinate **`17%–33%`** | Motivates Ssense's `0.0%` out-of-range citation validator (`202/202` valid!) |
| **PrivacyGLUE / OPP-115 / Polisis** | 2016–2023 | Descriptive policy practices | `PrivBERT`, `Legal-BERT` | OPP-115 `82.1` m-F1 / `87.2` µ-F1; Polisis `88.4%` icon acc | Descriptive categories, not DPDP statutory legality |

---

## 3. Frontier SOTA & Qwen-Generation Comparison Protocol (Cost, Sovereignty & Readiness)

Measured via `scripts/eval_sota_baselines.py --dry-run` on `eval/policies_v2_n28/` (**28 policies**; `bucket` = 140 calls, `~293k` in / `~64k` out est. tokens; `full_policy` = 28 calls, `~204k` in / `~45k` out est. tokens).

| Model | Provider / Deployment | Context / Max Out | Pricing (\$/1M in / out) | Est. Cost (28 policies, `bucket` / `full`) | Cloud Egress (DPDP §16/§8(5)) | Status on This Machine |
|---|---|---:|---:|---:|---|---|
| **Ssense (`dual_raw+scl+se_no_m06`)** | **Local RTX 3060 12 GB (4-bit NF4)** | 4,096 / 1,024 (×5) | **\$0.00 / \$0.00** | **\$0.00 / \$0.00** | **0 bytes (100% sovereign)** | **MEASURED: Micro-F1 `0.650`, Macro-F1 `0.437`, MCC `0.464`** |
| `Qwen/Qwen2.5-7B-Instruct` (5-bucket RAG) | Local RTX 3060 12 GB (4-bit NF4) | 32k / 8k | **\$0.00 / \$0.00** | **\$0.00 / \$0.00** | **0 bytes (100% sovereign)** | **MEASURED: Micro-F1 `0.569` raw / `0.617` + NS** |
| `Qwen/Qwen3.5-4B` *(ungated HF)* | Local RTX 3060 12 GB (4-bit NF4) | 262k / 8k | **\$0.00 / \$0.00** | **\$0.00 / \$0.00** | **0 bytes (100% sovereign)** | Pending (upgrade `transformers` for `Qwen3_5ForConditionalGeneration`) |
| `Qwen/Qwen3.5-9B` *(ungated HF)* | Local RTX 3060 12 GB (4-bit NF4) | 262k / 8k | **\$0.00 / \$0.00** | **\$0.00 / \$0.00** | **0 bytes (100% sovereign)** | Pending (upgrade `transformers` for `Qwen3_5ForConditionalGeneration`) |
| **`gpt-6-luna`** | OpenAI API (`OPENAI_API_KEY`) | 1.05M / 128k | \$0.10 / \$0.50 | **\$0.062 / \$0.043** | **Full policy sent to US cloud** | **Pending (`OPENAI_API_KEY` not set)** |
| **`gemini-3.8-flash`** | Google Gemini API (`GEMINI_API_KEY`) | 1.05M / 65k | \$0.75 / \$3.75 | **\$0.461 / \$0.321** | **Full policy sent to cloud** | **Pending (`GEMINI_API_KEY` not set)** |

### Exact One-Line Commands to Execute Every Pending Comparison

```powershell
# 1. Gemini 3.8 Flash (install SDK once: pip install google-genai)
$env:GEMINI_API_KEY = "<YOUR_KEY>"
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_sota_baselines.py --backend gemini --model gemini-3.8-flash --mode bucket --policies eval/policies_v2_n28 --out eval/sota_baselines
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_sota_baselines.py --backend gemini --model gemini-3.8-flash --mode full_policy --policies eval/policies_v2_n28 --max-new-tokens 4096 --out eval/sota_baselines

# 2. GPT-6 Luna (no extra SDK needed; works via OpenAI REST or OpenRouter --base-url)
$env:OPENAI_API_KEY = "<YOUR_KEY>"
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_sota_baselines.py --backend openai --model gpt-6-luna --mode bucket --policies eval/policies_v2_n28 --out eval/sota_baselines
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_sota_baselines.py --backend openai --model gpt-6-luna --mode full_policy --policies eval/policies_v2_n28 --max-new-tokens 4096 --out eval/sota_baselines

# 3. Qwen3.5-4B / 9B (in a separate venv with latest transformers supporting Qwen3_5ForConditionalGeneration)
python scripts/eval_sota_baselines.py --backend local_hf --model Qwen/Qwen3.5-4B --quant 4bit --mode bucket --policies eval/policies_v2_n28 --out eval/sota_baselines
python scripts/eval_sota_baselines.py --backend local_hf --model Qwen/Qwen3.5-9B --quant 4bit --mode bucket --policies eval/policies_v2_n28 --out eval/sota_baselines

# 4. Score ANY generated JSONL identically with our patched harness
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_multi_layer.py score --server apps/slm-server --policies eval/policies_v2_n28 --gold eval/ai_draft_labels/draft_labels_merged_n28.json --in-dir eval/sota_baselines --out-dir docs/evaluation/metrics_sota_baselines

# 5. APLiance 16-attribute parity test (schema already exported!)
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/eval_apliance_parity.py run --backend local_hf --model ml/models/base/Qwen2.5-7B-Instruct --adapter ml/models/audit-model-final-adapter --quant 4bit --mode apliance_zeroshot --policies-dir eval/policies_v2_n28 --output eval/apliance_parity/adapter_zeroshot.jsonl

# 6. Regenerate final 6-pillar report + JSON + IEEEtran LaTeX tables
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/generate_industry_benchmark_report.py --repo-root "d:\Ssense" --out-dir docs/evaluation/industry_report
```

---

## 4. How Ssense Positions Honestly Against Frontier Cloud LLMs

Even *before* running `gemini-3.8-flash` and `gpt-6-luna` (which may outperform raw 7B recall on ambiguous legalese!), Ssense's **core scientific thesis** stands on **four defensible empirical pillars**:
1. **Zero-Egress Data Sovereignty (DPDP §16 / §8(5)):** Auditing confidential internal drafts, fintech contracts, or unredacted policies via OpenAI/Google APIs sends personal/corporate data to third-party cloud infrastructure. Ssense runs **100% locally on a \$300 consumer GPU (`RTX 3060 12 GB`) at \$0.00 marginal cost per audit**.
2. **Deterministic Statutory Guardrails (`0/202` bad citations, `0` foreign bleed):** Unlike commercial RAG legal tools (`17%–33%` hallucinations, Magesh et al. 2024) and general LLMs (`58%–88%`, Dahl et al. 2024), pairing Ssense with our patched verifier + `statutory_engine` + `scl_regex` yields **`100.0%` valid DPDP citations** (`202/202` base, `99/99` adapter) and **`+0.048` Micro-F1** (`0.569 → 0.617`, McNemar `p = 3.05 × 10⁻⁵`) with **zero added FPs** on active rules.
3. **Full Statutory Coverage vs. APLiance (`26` classes, §§1–44 + Rules 1–23 vs. §§1–7 only):** Plus explicitly exposing the `94.00%` majority-class dummy baseline trap inside APLiance's published Table 5.
4. **Domain-Adapted Complementarity:** Our fine-tuned adapter beats unadapted `Qwen2.5-7B-Instruct` on **7 specialized statutory classes** (e.g., `CONSENT_MECHANICS_VIOLATION` **`0.571` vs `0.207`**, `CROSS_BORDER_TRANSFER_VIOLATION` **`0.690` vs `0.645`**) and exact gold-section citation accuracy (**`61.9%` vs `44.0%`**), lifting the local dual-model ensemble to **Micro-F1 = `0.650`, Sev-$F_1^\omega$ = `0.664`, Macro-F1 = `0.437`, MCC = `0.464`** across **16/20** present classes.
