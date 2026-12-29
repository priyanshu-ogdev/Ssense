---
language:
  - en
license: apache-2.0
base_model: unsloth/Qwen2.5-7B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
  - dpdp
  - india
  - privacy-policy
  - compliance-auditing
  - legal-nlp
  - neuro-symbolic
  - lora
  - rslora
  - simpo
  - qwen2.5
  - unsloth
  - peft
  - trl
---

<div align="center">

# DPDP-SSense — Audit Adapter (v1)

### Sovereign, Edge-Deployable rsLoRA Adapter for Indian DPDP Act 2023 & Rules 2025 Privacy-Policy Auditing

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B--Instruct-6D28D9?style=flat-square&logo=huggingface)](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct)
[![Adapter](https://img.shields.io/badge/PEFT-rsLoRA%20r%3D128%20(%CE%B1%3D128)-0F766E?style=flat-square)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![Regulation](https://img.shields.io/badge/Statute-DPDP%20Act%202023%20%26%20Rules%202025-1D4ED8?style=flat-square)](https://www.meity.gov.in/)
[![Edge](https://img.shields.io/badge/4--bit%20Edge-0%20B%20Cloud%20Egress-047857?style=flat-square)](#compute--environmental-profile)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)
[![Status](https://img.shields.io/badge/Status-Research%20Preview%20(v1)-B45309?style=flat-square)](#bias-risks-limitations--diagnostic-root-causes)

<p>
  <a href="#quick-summary-metrics">Summary Metrics</a> &bull;
  <a href="#model-details--adapter-specifications">Model Details</a> &bull;
  <a href="#verified-benchmark-results-n--28-indian-policies">Benchmarks</a> &bull;
  <a href="#quickstart-inference">Quickstart</a> &bull;
  <a href="#bias-risks-limitations--diagnostic-root-causes">Limitations</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

> [!IMPORTANT]
> **Critical Research Advisory — Read Before Deploying**
>
> 1. **Silver-Standard Reference Labels (No Human Adjudication):** All evaluation numbers on this card are computed on `N = 28` real Indian corporate privacy policies (`728` binary policy × violation-type cells) against **AI-generated draft reference labels** (`draft_labels_score_format.json`) with **no blind human legal adjudication or inter-annotator κ** yet.
> 2. **Aggregate Recall Trade-Off vs. Base Model:** On aggregate strict-JSON metrics, this **v1 synthetic adapter underperforms unadapted `unsloth/Qwen2.5-7B-Instruct`** (`Micro-F1 = 0.359` vs. `0.568`; `Recall = 0.246` vs. `0.504`), driven primarily by a documented boilerplate negative-class shortcut from synthetic SFT data generation (`57/140` buckets). Its strongest **non-artifact** advantage over the base model is **`CONSENT_MECHANICS_VIOLATION` (`F1 = 0.571` vs. `0.207`, `n = 22`)**, alongside higher precision with active rules (`0.736`), stronger verbatim quote grounding (`VEGA = 96.0%`), and higher exact gold-section match (`61.9%` vs. `44.4%`).
> 3. **Recommended Deployment & Legal Disclaimer:** Deploy this adapter **only paired with the base model and Ssense's deterministic active-claim neuro-symbolic rules** as a **human-in-the-loop research prototype**. It does **not** constitute legal advice, regulatory certification, or automated enforcement.

---

## Quick Summary Metrics

Evaluated locally on an `NVIDIA GeForce RTX 3060 (12 GB)` using **unmasked Hugging Face `transformers` decoding (`do_sample=False`, 4-bit NF4 — no grammar mask; contrast with production `vLLM` + `XGrammar` CFG decoding)** under strict `json.loads()` (`N = 28` Indian policies, `5` routed buckets/policy = `140` buckets, `26` schema classes / `728` cells, `20` present classes / `256` gold positives).

| Metric | `adapter_raw` (v1) | `adapter + active NS` (patched) | `base_raw` (`Qwen2.5-7B`) | `base + active NS` (patched) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Micro-F1** (`uF1`) | `0.359` | `0.472` | `0.568` | **`0.623`** | Strict `json.loads()`, `728` cells |
| **Macro-F1** (`mF1`, `20` present classes) | `0.245` | `0.309` | `0.350` | **`0.393`** | Unweighted mean over present classes |
| **MCC** (`26c`) | `0.253` | `0.359` | `0.384` | **`0.447`** | Balanced correlation under imbalance |
| **Verbatim Grounding (`VEGA`)** | **`96.0%`** (`95/99`) | — | `92.6%` (`187/202`) | — | Quote found verbatim in policy text |
| **Syntactic In-Range Citations** | **`100.0%`** (`99/99`) | — | **`100.0%`** (`202/202`) | — | DPDP §§1–44, Rules 1–23 (`0` out-of-range) |
| **Gold-Section Match** | **`61.9%`** (`52/84`) | — | `44.4%` (`64/144`) | — | Exact section match on matched findings |
| **Valid Strict JSON / Raw Schema** | `98.6%` / `83.6%` | — | `99.3%` / `98.6%` | — | Adapter misses tail keys on `21/140` buckets |
| **Peak GPU VRAM** | `~9.5 GB` | — | `~9.5 GB` | — | `RTX 3060 12 GB`, 4-bit NF4 (`0` offload) |
| **Mean End-to-End Latency** | **`80.5 s / policy`** | — | `89.8 s / policy` | — | `0/150` buckets `>45 s` (max `37.39 s`) |
| **Cloud Data Egress** | **`0 B`** | **`0 B`** | **`0 B`** | **`0 B`** | 100% offline local inference |

> **Reference Floors & Ceilings:** All-negative dummy floor = `uF1 = 0.000`, `Acc = 0.648`, `BalAcc = 0.500`, `MCC = 0.000`. In-sample test-prior majority oracle (upper-bound diagnostic using label prevalence) = `uF1 = 0.758`, `Acc = 0.841`, `BalAcc = 0.811`, `MCC = 0.643`.

---

## Model Details & Adapter Specifications

`DPDP-SSense` is a **Rank-Stabilized LoRA (`rsLoRA`)** PEFT adapter trained on top of `unsloth/Qwen2.5-7B-Instruct` for structured, evidence-grounded compliance auditing of corporate privacy policies under India's **Digital Personal Data Protection (DPDP) Act, 2023** and **DPDP Rules, 2025**. It is designed to operate inside the **Ssense** neuro-symbolic auditing pipeline alongside deterministic statutory rules (`scl_regex` + active-claim `statutory_engine`), a verbatim-quote verifier, and a DPDP statutory RAG index.

### Adapter Configuration (`adapter_config.json`)

| Parameter | Value |
| --- | --- |
| **Repository** | [`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense) |
| **Base Model** | [`unsloth/Qwen2.5-7B-Instruct`](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct) (`Qwen2ForCausalLM`) |
| **PEFT Method** | `LORA` with **Rank-Stabilized LoRA (`use_rslora: true`)** |
| **Rank (`r`) / Alpha (`lora_alpha`)** | `128` / `128` |
| **Effective rsLoRA Scale** | `lora_alpha / sqrt(r) = 128 / sqrt(128) = 11.3137` |
| **Dropout / Bias** | `lora_dropout = 0.0`, `bias = "none"`, `lora_bias = false` |
| **Target Modules (7 linear projections)** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Task Type** | `CAUSAL_LM` |
| **PEFT Version** | `0.18.1` (`unsloth_fixed: true`) |
| **Weights File (`adapter_model.safetensors`)** | `1,291,899,160` bytes (`1.20 GiB` / `1.29 GB`) |
| **Adapter SHA-256** | `c4bb1e6d4a230d47b3ccfea5946047d3c93353e3cbc4b080569d829517bfc579` |
| **License** | Apache 2.0 |

### Weight Forensics & Training Recipe

- **Weight Health Verification:** `392` `float32` adapter tensors; `0` NaN, `0` Inf, `0` dead/zero layers. Relative Frobenius update norm `||ΔW||_F / ||W_base||_F` spans **`0.92%–3.96%`**, confirming healthy, non-degenerate fine-tuned weights (the low recall on real policies is a data/prompt-distribution issue, *not* corrupted weights).
- **Two-Stage Alignment Objective:**
  1. **Stage 1 — Supervised Fine-Tuning (SFT):** Structured JSON output following the Ssense raw SLM schema (`global_legal_reasoning`, `violations[]`, `dpdp_trust_score`, `subtlety_score`) using a 3-step deductive active-claim check (`step_1_active_claim_analysis`, `step_2_statute_match`, `omission_check`, `step_3_semantic_justification`).
  2. **Stage 2 — SimPO (Reference-Free Preference Optimization via TRL `CPOTrainer`):** v1 trained with **`β = 2.0, γ = 0.5`** to suppress hallucinated citations and omission-based false positives (note: subsequent diagnostics indicate `β = 2.0` was overly aggressive and contributed to recall suppression; v2 retrain recipe defaults to `β = 1.0, γ = 0.5`).
- **Synthetic Teacher Model:** `Qwen2-72B-Instruct` (`Qwen2-72B-Instruct-FP8` synthetic loophole/policy generator in `ml/data-forge/gan_forge.py`).
- **Training Data Transparency Disclosure:** The original synthetic training `.jsonl` files (`audit_sft_data.jsonl`, `audit_dpo_data.jsonl`) are **not present on disk** in the released repository archive. Consequently, an automated training/test overlap audit against the `N = 28` evaluation corpus could **not** be executed and is disclosed as an explicit limitation.

---

## Intended Use & Out-of-Scope Use

### Intended Use
- **Research & Benchmarking:** Evaluating parameter-efficient legal adaptation, synthetic-to-real transfer gaps, boilerplate negative shortcuts, and neuro-symbolic complementarity on Indian privacy law.
- **Human-in-the-Loop Triage (Paired Setup):** Assisting privacy engineers and researchers in surfacing candidate active-claim clauses with verbatim quotes and DPDP Act 2023 / Rules 2025 references when **paired with the base model + Ssense active deterministic rules**.
- **Sovereign / Air-Gapped Auditing:** Running local 4-bit NF4 inference on consumer GPUs (`12 GB` VRAM) with `0 B` external cloud data transmission.

### Out-of-Scope Use
- **Do NOT** use as a substitute for qualified Indian legal counsel, Data Protection Officer (DPO) sign-off, or formal DPDP compliance certification.
- **Do NOT** use for automated regulatory enforcement, penalties, takedowns, or legal determinations without human expert review.
- **Do NOT** deploy the standalone v1 adapter expecting high recall on full corporate privacy policies (see [Limitations](#bias-risks-limitations--diagnostic-root-causes)).
- **Do NOT** rely on this adapter for non-Indian privacy regimes (GDPR, CCPA, HIPAA, LGPD, PDPA) or litigation/case-law research.

### Recommended Deployment Setup
For best precision/recall balance on consumer hardware (`RTX 3060 12 GB`):
1. Run **`unsloth/Qwen2.5-7B-Instruct` (4-bit NF4)** with the Ssense **5-bucket clause router** + **active-claim deterministic rules** (`scl_regex` + `statutory_engine` without omission rule `DPDP-M06`) as the primary recall backbone (`uF1 = 0.623`, `MCC = 0.447`).
2. Optionally run this **`DPDP-SSense` v1 adapter** alongside it as a precision-focused specialist (notably on `CONSENT_MECHANICS_VIOLATION` and exact section citation verification) inside a **human-in-the-loop** review queue.

---

## Verified Benchmark Results (`N = 28` Indian Policies)

All headline metrics below use **uniform half-up 3-decimal rounding**, strict **`json.loads()`** parsing, **`N = 28` valid Indian corporate privacy policies** across e-commerce, fintech, health, education, social, travel, and gaming (excluding scrape-artifact stubs `p008.txt` and `p010.txt`), `26` schema classes (`728` cells; `20` classes present with `256` positives, `6` SDF/Board classes absent with `0` positives).

> **Deterministic Verification Source:** `scripts/reproduce_section8_stats.py` → `docs/evaluation/section8_stats_verified.md` / `section8_stats_verified.json` (executed against saved 4-bit NF4 GPU inference logs with SHA-256 verified manifests).

### 1. Main Comparison Table (`strict json.loads()`, `26c / 728 cells`)

| System / Condition | TP / FP / FN | Precision | Recall | Micro-F1 (`uF1`) | Macro-F1 (`mF1`, 20c) | BalAcc (`26c`) | MCC (`26c`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Deterministic Active Rules** | | | | | | | |
| `scl_regex` (patched) | `10 / 0 / 246` | **`1.000`** | `0.039` | `0.075` | `0.040` | `0.520` | `0.160` |
| `SE_no_m06` (active only, patched) | `32 / 0 / 224` | **`1.000`** `[0.893, 1.000]` | `0.125` | `0.222` | `0.129` | `0.563` | `0.291` |
| `SE_no_m06` (active only, frozen) | `30 / 2 / 226` | `0.938` | `0.117` | `0.208` | `0.103` | `0.556` | `0.263` |
| `SE_all` (incl. `DPDP-M06` omission, patched) | `34 / 23 / 222` | `0.596` `[0.467, 0.714]` | `0.133` | `0.217` | `0.136` | `0.542` | `0.149` |
| **Single Models (Raw 5-Bucket SLM)** | | | | | | | |
| `adapter_raw` (**DPDP-SSense v1**) | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.589` | `0.253` |
| `Qwen3.5-4B` (`--no-think`, 4-bit) | `99 / 47 / 157` | **`0.678`** | `0.387` | `0.493` | **`0.385`** | `0.644` | `0.342` |
| `base_raw` (`Qwen2.5-7B-Instruct`, 4-bit) | `129 / 69 / 127` | `0.652` | **`0.504`** | **`0.568`** | `0.350` | **`0.679`** | **`0.384`** |
| **Model + Active Neuro-Symbolic (`scl_regex + SE_no_m06`)** | | | | | | | |
| `adapter + active NS` (patched) | `89 / 32 / 167` | **`0.736`** | `0.348` | `0.472` | `0.309` | `0.640` | `0.359` |
| `adapter + active NS` (frozen) | `88 / 33 / 168` | `0.727` | `0.344` | `0.467` | `0.301` | `0.637` | `0.351` |
| `Qwen3.5-4B + active NS` (patched) | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | **`0.419`** | `0.675` | `0.401` |
| `Qwen3.5-4B + active NS` (frozen) | — | — | — | `0.544` | — | — | — |
| `base + active NS` (patched) | `147 / 69 / 109` | `0.681` | **`0.574`** | **`0.623`** | `0.393` | **`0.714`** | **`0.447`** |
| `base + active NS` (frozen) | `145 / 69 / 111` | `0.678` | `0.566` | `0.617` | `0.384` | `0.710` | `0.440` |
| **Exploratory Post-Hoc Dual Ensemble** | | | | | | | |
| `dual + active NS*` (patched) | `165 / 85 / 91` | `0.660` | `0.645` | `0.652` | `0.441` | `0.732` | `0.467` |
| `dual + active NS*` (frozen) | `164 / 85 / 92` | `0.659` | `0.641` | `0.650` | `0.437` | `0.730` | `0.464` |
| **Reference Diagnostic Baselines** | | | | | | | |
| All-negative dummy floor | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.500` | `0.000` |
| In-sample test-prior oracle *(uses label priors)* | `182 / 42 / 74` | `0.813` | `0.711` | `0.758` | `0.357` | `0.811` | `0.643` |

\* **`dual + active NS*`** (`base ∪ adapter + scl_regex + SE_no_m06`) is an **exploratory post-hoc union**. Under unified Holm-Bonferroni correction (`k = 10` cell-level exact two-sided McNemar tests), it is **not statistically significant vs. `base + active NS`** (`b/c = 19/16`, `p_raw = 0.736`, **`p_holm = 1.000` n.s.**).

### 2. Selected Statistical Tests (Unified Holm-Bonferroni `k = 10` & Cluster-Level `N = 28`)

- **Adding Active NS Rules Delivers Large, Significant Gains on Every Model:**
  - `adapter + active NS` vs. `adapter_raw`: `b/c = 25/1`, `p_raw = 8.05e-7`, **`p_holm = 8.00e-6`** (cluster paired `W/L/T = 18/0/10`, `Δmean F1 = +0.115`).
  - `base + active NS` vs. `base_raw`: `b/c = 16/0`, `p_raw = 3.05e-5`, **`p_holm = 2.75e-4`** (cluster paired `W/L/T = 16/0/12`, `Δmean F1 = +0.052`).
  - `Qwen3.5-4B + active NS` vs. `Qwen3.5-4B`: `b/c = 15/2`, `p_raw = 2.35e-3`, **`p_holm = 0.019`** (cluster paired `W/L/T = 13/0/15`, `Δmean F1 = +0.057`).
- **`base_raw` vs. `adapter_raw`:** Cluster-level paired per-policy `W/L/T = 23/5/0`, `Δmean F1 = +0.217` (`d_z = +1.062`, Wilcoxon `p = 8.6e-5`, 10k boot `ΔuF1` 95% CI `[+0.131, +0.283]`); cell-level McNemar `b/c = 106/77`, `p_raw = 0.038`, `p_holm = 0.229`.
- **Where `DPDP-SSense` v1 Beats `Qwen2.5-7B-Instruct`:**
  - **`CONSENT_MECHANICS_VIOLATION` (`n = 22`):** `adapter_raw` **`F1 = 0.571`** (`10/3/12`) vs. `base_raw` `0.207` (`3/4/19`) — strongest **non-artifact** advantage.
  - Across `20` present classes, `adapter_raw` led `7` classes (also incl. `CROSS_BORDER_TRANSFER_VIOLATION` `0.690` vs. `0.645`, `LEGITIMATE_USES_ABUSE` `0.545` vs. `0.526`, `SECURITY_SAFEGUARDS_MISSING` `0.333` vs. `0.250`, `PROCESSOR_ACCOUNTABILITY_VIOLATION` `0.267` vs. `0.182`, `SCOPE_APPLICATION_EVASION` `0.200` vs. `0.000`, `PENALTY_AVOIDANCE` `0.182` vs. `0.000`) while `base_raw` led `8` classes (`Both 0` on `5` classes).
- **Shard-2 `CB/SEC` Sensitivity Disclosure:** Pre-merge draft label `shard_2.json` contained `8/11` `CROSS_BORDER_TRANSFER_VIOLATION` and `8/8` `SECURITY_SAFEGUARDS_MISSING` entries (merged `gold_n = 11` and `6`, respectively). Excluding `CB` (`245` positives): `base_raw = 0.563` vs. `adapter_raw = 0.329` (`Δ = +0.233`). Excluding both `CB & SEC` (`239` positives): `base_raw = 0.575` vs. `adapter_raw = 0.329` (`Δ = +0.246`).
- **`N = 27` Sensitivity (`p027.txt` Excluded, `extract_json_object` Basis):** `p027.txt` contains two concatenated policy documents. Excluding it yields **`adapter_raw = 0.364 → +active NS = 0.480`** (`MCC = 0.365`) and **`base_raw = 0.577 → +active NS = 0.632`** (`MCC = 0.456`), confirming results are insensitive to `p027.txt`.

### 3. Output Integrity & Edge Diagnostics (`140` Buckets, `N = 28`)

| Diagnostic | `adapter_raw` (v1) | `base_raw` (`Qwen2.5-7B`) | `Qwen3.5-4B` (`--no-think`) |
| --- | ---: | ---: | ---: |
| Valid strict JSON | `98.6%` (`138/140`) | `99.3%` (`139/140`) | `91.4%` (`128/140`) |
| Pre-repair strict schema valid | `83.6%` (`117/140`) | **`98.6%`** (`138/140`) | `91.4%` (`128/140`) |
| `VEGA` (verbatim quote grounding) | **`96.0%`** (`95/99`) | `92.6%` (`187/202`) | `98.9%` (`184/186`) |
| Syntactic in-range citations | **`100.0%`** (`99/99`) | **`100.0%`** (`202/202`) | **`100.0%`** (`187/187`) |
| Exact gold-section match | `61.9%` (`52/84`) | `44.4%` (`64/144`) | **`81.9%`** (`118/144`) |
| Truncations (input / output) | **`0 / 0`** | `0 / 1` | `0 / 12` |
| Verified foreign-law citations | **`0`** (`1/140` raw lexical `"GDPR"`) | **`0`** (`3/140` raw lexical) | `7/140` lexical |
| Empty violation buckets | `44.3%` (`62/140`) | `2.1%` (`3/140`) | `19.3%` (`27/140`) |
| Verbatim boilerplate refusal buckets | **`40.7%` (`57/140`)** | `0.0%` (`0/140`) | `0.0%` (`0/140`) |
| Missing tail keys (`network_action`, `offending_entities`) | `41/97` strict (`42.3%`) / `41/98` raw (`41.8%`) | `0` | `0` |
| Bucket latency > `45 s` | **`0 / 150`** (max `37.39 s`) | **`0 / 150`** (max `37.59 s`) | `41 / 140` (max `66.59 s`) |
| Mean policy latency (`N = 28`) | **`80.5 s`** | `89.8 s` | `181.8 s` |

<p align="center">
  <img src="./figures/fig1_overall_architecture.png" width="96%" alt="Ssense overall neuro-symbolic architecture" />
</p>
<p align="center">
  <img src="./figures/fig4_model_benchmark_comparison.png" width="49%" alt="Multi-layer benchmark comparison (N=28)" />
  <img src="./figures/fig6_edge_latency_profile.png" width="49%" alt="RTX 3060 12 GB edge latency profile" />
</p>

> *Figures:* Verified benchmark charts and architecture diagrams (`fig1`–`fig6`) are hosted under `figures/` on this Hub repo and maintained in the source repository under `docs/figures/`.

---

## Quickstart Inference

Install dependencies:

```bash
pip install -U torch transformers peft bitsandbytes accelerate
```

Load **`PRiyanshu0-1/DPDP-SSense`** on top of `unsloth/Qwen2.5-7B-Instruct` in **4-bit NF4** (~`9.5 GB` peak VRAM on a `12 GB` GPU):

```python
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct"
ADAPTER_REPO = "PRiyanshu0-1/DPDP-SSense"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=torch.bfloat16,
)

# IMPORTANT: Do NOT call set_scale() or override scaling manually.
# adapter_config.json sets use_rslora=True (alpha=128, r=128 -> scale=11.3137);
# PeftModel.from_pretrained() preserves the exact rsLoRA scaling automatically.
# Note: in this Hub monorepo layout, the adapter weights reside in `models/audit-model-final-adapter`.
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_REPO,
    subfolder="models/audit-model-final-adapter",
)
model.eval()

system_prompt = (
    "You are an expert Indian legal AI auditor specializing in the DPDP Act 2023 "
    "and DPDP Rules 2025. Output ONLY valid JSON with top-level keys: "
    "global_legal_reasoning, violations, dpdp_trust_score, subtlety_score. "
    "Each item in violations must include: step_1_active_claim_analysis, "
    "step_2_statute_match, omission_check, step_3_semantic_justification, "
    "statute_reference, violation_type, evidence_quote, network_action, offending_entities."
)

policy_excerpt = (
    "By using our app, you grant us a perpetual, irrevocable right to share your "
    "personal data with unnamed marketing partners and affiliates without separate notice."
)

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": f"Audit this privacy policy excerpt:\n\n{policy_excerpt}"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=1024,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )

generated = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(generated)
# Note: v1 adapter omits network_action / offending_entities on ~42% of findings;
# apply Ssense's validator/repair layer before strict schema validation.
```

### Raw Output Schema (`dpdp_slm_output_schema.json`)

The raw SLM JSON contract contains **4 required top-level keys** (`additionalProperties: false`):

```json
{
  "global_legal_reasoning": "string",
  "violations": [
    {
      "step_1_active_claim_analysis": "string",
      "step_2_statute_match": "string",
      "omission_check": false,
      "step_3_semantic_justification": "string",
      "statute_reference": "Section 6(1)",
      "violation_type": "CONSENT_NOT_FREE_OR_SPECIFIC",
      "evidence_quote": "exact verbatim quote from policy",
      "network_action": "WARN_USER_ONLY",
      "offending_entities": []
    }
  ],
  "dpdp_trust_score": 40,
  "subtlety_score": 65
}
```

### Optional Merging (FP16 / BF16 Only)

Do **not** call `merge_and_unload()` on a 4-bit `bitsandbytes` model. To export a merged standalone checkpoint (requiring `~16 GB+` VRAM or CPU RAM):

```python
base_bf16 = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(
    base_bf16,
    ADAPTER_REPO,
    subfolder="models/audit-model-final-adapter",
).merge_and_unload()
merged.save_pretrained("./dpdp-ssense-merged-bf16")
tokenizer.save_pretrained("./dpdp-ssense-merged-bf16")
```

For full production orchestration (5-bucket clause routing, deterministic `scl_regex` + active-claim `statutory_engine`, quote verifier, RAG statutory index, and companion chat adapter), use the Ssense server pipeline (`apps/slm-server/`).

---

## Bias, Risks, Limitations & Diagnostic Root Causes

We document every known failure mode verified in code and GPU logs:

1. **Boilerplate Negative-Class Shortcut (`57/140 = 40.7%` buckets):** Prior to v2 remediation, in `ml/data-forge/gan_forge.py`, every synthetic compliant SFT example shared an identical verbatim reasoning sentence (*"No explicit, active contradictions of the DPDP Act 2023 or DPDP Rules 2025 were found in the policy text."*). The adapter memorized this template and emits `violations: []` on `62/140` (`44.3%`) real corporate policy buckets, heavily depressing recall (`0.246`).
2. **Missing Tail Keys (`41/97` strict / `41/98` raw = `41.8%`):** `21/140` buckets omit `network_action` and `offending_entities` (dropping raw pre-repair schema validity from `98.6%` JSON to `83.6%` strict schema). Post-generation schema defaults or constrained decoding resolve this cleanly at serving time.
3. **Training-vs-Inference Prompt Mismatch & Aggressive SimPO (`β = 2.0`):** v1 SFT used a 1-line system prompt whereas production inference injects detailed active-claim firewall rules; paired with `β = 2.0` SimPO, this further suppresses borderline violation recall.
4. **AI-Generated Silver Reference Labels (No Human κ):** Evaluation labels (`256` positives) are AI-generated drafts without blind legal-advocate dual annotation. Cross-shard skew (`shard_2.json`: `8/11` `CB`, `8/8` `SEC`) is disclosed above.
5. **Zero Clean Policies in Corpus:** All `28` real Indian corporate policies contain ≥1 provisional violation (`0` verified clean policies), so empirical **clean-policy false-alarm rate (FPR)** cannot yet be estimated.
6. **Concatenated Source Document (`p027.txt`):** `p027.txt` (Thrillophilia) combines two policy texts; `N = 27` sensitivity analysis confirms stable conclusions (`0.364 → 0.480` adapter, `0.577 → 0.632` base).
7. **Absent Training `.jsonl` Archive:** Source SFT/SimPO `.jsonl` files are not retained on disk, preventing automated train/test overlap checks against the evaluation corpus.
8. **6 Unobserved Schema Classes (`gold_n = 0`):** `ALGORITHMIC_PROFILING_SDF`, `APPEAL_PROCESS_VIOLATION`, `BOARD_COMPLIANCE_VIOLATION`, `CONSENT_MANAGER_OBSTRUCTION`, `SDF_DATA_LOCALIZATION_VIOLATION`, and `SDF_OBLIGATIONS_MISSING` had zero positives in the `N = 28` corpus (and `0` FPs from both base and adapter).

### Roadmap to v2
- Remove boilerplate negative templates and cap compliant ratio (`MAX_COMPLIANT_RATIO = 0.30`, `MAX_BOILERPLATE_RATIO = 0.05` — already implemented in updated `train_audit.py`).
- Align SFT/SimPO system prompt identically with production 5-bucket inference prompts.
- Recalibrate SimPO from `β = 2.0` → **`β = 1.0, γ = 0.5, lr = 3e-6`**.
- Retain training `.jsonl` SHA-256 manifests and group-safe `eval_group_ids.json` splits.
- Add blind dual-annotated human gold labels (computing Cohen's κ) and verified clean/safe-harbor policies.

---

## Compute & Environmental Profile

- **Inference Hardware:** `NVIDIA GeForce RTX 3060` (`12,288 MiB` GDDR6 VRAM), Windows / Python `3.12.10`
- **Inference Runtime (Full `N = 30` × `5` buckets = `150` buckets):** `2,478.5 s` (`41.3 min`) total for adapter; `2,714.4 s` (`45.2 min`) total for base.
- **Marginal Cost & Privacy:** `$0.00` per policy audit; **`0 B`** cloud egress (100% local execution).
- **Training Carbon Estimate:** Exact training GPU-hours and cloud region for the original v1 adapter run are **not retained on disk**; estimates are omitted rather than guessed.

---

## License

This adapter and model card are released under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)**, inheriting compatibility with `unsloth/Qwen2.5-7B-Instruct`. Users remain responsible for complying with the base model license and applicable laws (including India's DPDP Act, 2023).

## Citation

```bibtex
@software{dpdp_ssense_2026,
  title   = {DPDP-SSense: Sovereign Neuro-Symbolic rsLoRA Adapter for Indian DPDP Act 2023 Privacy-Policy Auditing},
  author  = {[Author Name(s)]},
  year    = {2026},
  version = {1.0-research-preview},
  url     = {https://huggingface.co/PRiyanshu0-1/DPDP-SSense},
  note    = {PEFT rsLoRA adapter (r=128, alpha=128) on unsloth/Qwen2.5-7B-Instruct. Evaluated on N=28 Indian corporate policies with AI-generated silver-standard reference labels (no human adjudication).}
}
```
