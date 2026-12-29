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

# DPDP-SSense

**Rank-Stabilized LoRA (`rsLoRA`) Adapter for Evidence-Grounded Privacy-Policy Auditing under India's DPDP Act, 2023 & Rules, 2025**

[![Base Model](https://img.shields.io/badge/base-Qwen2.5--7B--Instruct-4F46E5?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct)
[![PEFT](https://img.shields.io/badge/PEFT-rsLoRA%20r%3D128%20%CE%B1%3D128-0D9488?style=flat-square)](#model-details)
[![Statute](https://img.shields.io/badge/statute-DPDP%20Act%202023%20%2B%20Rules%202025-1D4ED8?style=flat-square)](https://www.meity.gov.in/)
[![Edge](https://img.shields.io/badge/cloud%20egress-0%20B-0F172A?style=flat-square)](#compute-profile)
[![License](https://img.shields.io/badge/license-Apache%202.0-334155?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)

[Overview](#overview) &bull; [Model Details](#model-details) &bull; [Benchmarks](#benchmarks) &bull; [Quickstart](#quickstart) &bull; [Limitations](#limitations) &bull; [Compute Profile](#compute-profile) &bull; [Citation](#citation)

</div>

---

## Overview

| Field | Value |
| --- | --- |
| **Model ID** | [`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense) (`models/audit-model-final-adapter`) |
| **Base Model** | [`unsloth/Qwen2.5-7B-Instruct`](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct) (`Qwen2ForCausalLM`) |
| **Method** | PEFT `rsLoRA` (`r = 128`, `α = 128`, effective scale `11.3137`) · Stage 1 SFT + Stage 2 SimPO |
| **Best Verified Paired Setup** | `Qwen2.5-7B-Instruct + Active NS` → **`uF1 = 0.623`**, **`MCC = 0.447`**, `0 B` cloud egress (`N = 28`) |
| **Adapter v1 Standalone** | `uF1 = 0.359` (`+ Active NS: 0.472`) · **`VEGA = 96.0%`** · **`PCVR = 100.0%`** · **`CONSENT_MECHANICS F1 = 0.571`** |
| **Recommended Role** | Research preview paired with `Qwen2.5-7B-Instruct` + Ssense deterministic active-claim rules (human-in-the-loop) |
| **License & Source** | Apache 2.0 · Code & reproducible logs: [`github.com/priyanshu-ogdev/Ssense`](https://github.com/priyanshu-ogdev/Ssense) |

> **Release Status:** v1 research preview evaluated on `N = 28` real Indian corporate privacy policies against AI-generated silver-standard draft labels (**no human adjudication yet**). Standalone v1 prioritizes precision and quote grounding over recall (`base > adapter` on aggregate Micro-F1; see [Benchmarks](#benchmarks) and [Limitations](#limitations)). **Decision support only — not legal advice.**

<p align="center">
  <img src="./figures/fig1_overall_architecture.png" width="100%" alt="Ssense four-column offline neuro-symbolic system architecture" />
</p>

---

## Model Details

### Adapter Configuration (`adapter_config.json`)

| Parameter | Value |
| --- | --- |
| **PEFT Method** | `LORA` with Rank-Stabilized LoRA (`use_rslora: true`) |
| **Rank / Alpha / Scale** | `r = 128`, `lora_alpha = 128` → `α / √r = 11.3137` |
| **Dropout / Bias** | `lora_dropout = 0.0`, `bias = "none"`, `lora_bias = false` |
| **Target Modules (7 linear)** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Task Type / PEFT Version** | `CAUSAL_LM` · `peft 0.18.1` (`unsloth_fixed: true`) |
| **Weights (`adapter_model.safetensors`)** | `1,291,899,160` B (`1.20 GiB`) |
| **SHA-256 Checksum** | `c4bb1e6d4a230d47b3ccfea5946047d3c93353e3cbc4b080569d829517bfc579` |

### Weight Forensics & Training Recipe

- **Weight Health:** `392` `float32` adapter tensors; `0` NaN, `0` Inf, `0` dead layers. Relative Frobenius update norm `‖ΔW‖_F / ‖W_base‖_F` spans **`0.92%–3.96%`**, confirming healthy fine-tuned weights (recall deficits reflect synthetic SFT data/prompt distribution, not corrupted checkpoints).
- **Stage 1 (SFT):** Structured JSON following the Ssense raw SLM schema (`global_legal_reasoning`, `violations[]`, `dpdp_trust_score`, `subtlety_score`) with 3-step active-claim deductive fields.
- **Stage 2 (SimPO via TRL `CPOTrainer`):** v1 trained with `β = 2.0, γ = 0.5` (subsequent diagnostics indicate `β = 2.0` suppressed borderline recall; v2 config defaults to `β = 1.0, γ = 0.5, lr = 3e-6`).
- **Synthetic Teacher:** `Qwen2-72B-Instruct-FP8` generator (`ml/data-forge/gan_forge.py`). Source `.jsonl` training archives are not retained on disk, so automated train/test overlap checks could not be executed.

### Intended & Out-of-Scope Use

| Intended Use | Out-of-Scope Use |
| --- | --- |
| Research on legal PEFT adaptation, synthetic-to-real transfer gaps, and neuro-symbolic auditing | Substituting for qualified Indian legal counsel, DPO sign-off, or DPDP compliance certification |
| Human-in-the-loop triage paired with `Qwen2.5-7B-Instruct` + active deterministic rules (`scl_regex + SE_no_m06`) | Standalone high-recall production auditing or automated regulatory enforcement |
| Sovereign, air-gapped 4-bit NF4 inference on `12 GB` consumer GPUs (`0 B` egress) | Non-Indian privacy regimes (GDPR, CCPA, HIPAA, LGPD, PDPA) or case-law litigation research |

---

## Benchmarks

Evaluated locally on an **NVIDIA GeForce RTX 3060 (12 GB)** using **unmasked Hugging Face `transformers` decoding (`do_sample=False`, 4-bit NF4 — no grammar mask; contrast with production `vLLM` + `XGrammar` CFG decoding)** under **strict `json.loads()`**, **uniform half-up 3-decimal rounding**, and **`N = 28` valid Indian corporate privacy policies** (`140` routed buckets, `728` binary policy × class cells, `20/26` present classes / `256` positives, AI-generated silver-standard labels).

### Main Comparison (`26c / 728 cells`)

| System / Condition | TP / FP / FN | Precision | Recall | Micro-F1 | Macro-F1 (20c) | BalAcc (26c) | MCC (26c) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scl_regex` *(patched)* | `10 / 0 / 246` | **`1.000`** | `0.039` | `0.075` | `0.040` | `0.520` | `0.160` |
| `SE_no_m06` *(active only, patched)* | `32 / 0 / 224` | **`1.000`** | `0.125` | `0.222` | `0.129` | `0.563` | `0.291` |
| `SE_all` *(incl. `DPDP-M06`, patched)* | `34 / 23 / 222` | `0.596` | `0.133` | `0.217` | `0.136` | `0.542` | `0.149` |
| `adapter_raw` (**DPDP-SSense v1**) | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.589` | `0.253` |
| `Qwen3.5-4B` *(`--no-think`, 4-bit)* | `99 / 47 / 157` | **`0.678`** | `0.387` | `0.493` | **`0.385`** | `0.644` | `0.342` |
| `base_raw` (`Qwen2.5-7B-Instruct`) | `129 / 69 / 127` | `0.652` | **`0.504`** | **`0.568`** | `0.350` | **`0.679`** | **`0.384`** |
| `adapter + active NS` *(patched)* | `89 / 32 / 167` | **`0.736`** | `0.348` | `0.472` | `0.309` | `0.640` | `0.359` |
| `Qwen3.5-4B + active NS` *(patched)* | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | **`0.419`** | `0.675` | `0.401` |
| **`base + active NS` *(patched)*** | `147 / 69 / 109` | `0.681` | **`0.574`** | **`0.623`** | `0.393` | **`0.714`** | **`0.447`** |
| `dual + active NS*` *(exploratory)* | `165 / 85 / 91` | `0.660` | `0.645` | `0.652` | `0.441` | `0.732` | `0.467` |
| All-negative floor | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.500` | `0.000` |
| In-sample prior oracle *(upper bound)* | `182 / 42 / 74` | `0.813` | `0.711` | `0.758` | `0.357` | `0.811` | `0.643` |

*\*`dual + active NS*` (`base ∪ adapter + scl_regex + SE_no_m06`) is an exploratory post-hoc union and is **not statistically significant vs. `base + active NS`** (`b/c = 19/16`, `p_raw = 0.736`, **`p_holm = 1.000`**). Frozen pre-patch equivalents: `SE_no_m06 = 30/2 (P=0.938)`, `adapter+NS = 0.467`, `Q3.5+NS = 0.544`, `base+NS = 0.617`, `dual+NS* = 0.650`.*

<p align="center">
  <img src="./figures/fig4_model_benchmark_comparison.png" width="100%" alt="Ssense multi-layer benchmark evaluation and structural reliability" />
</p>

<p align="center">
  <img src="./figures/fig5_omission_ablation_and_complementarity.png" width="100%" alt="Patched DPDP-M06 omission ablation and 20-class F1 heatmap" />
</p>

### Key Statistical & Sensitivity Findings

- **Active NS rules transfer significantly (`k = 10` Holm-Bonferroni):** `adapter` (`p_holm = 8.00e-6`, `b/c = 25/1`), `base` (`p_holm = 2.75e-4`, `b/c = 16/0`), and `Qwen3.5-4B` (`p_holm = 0.019`, `b/c = 15/2`).
- **`base_raw` vs. `adapter_raw`:** Cluster per-policy `Δmean F1 = +0.217` (`W/L/T = 23/5/0`, `d_z = +1.062`, Wilcoxon `p = 8.6e-5`, 10k boot `ΔuF1` 95% CI `[+0.131, +0.283]`); cell-level `p_holm = 0.229`.
- **Where v1 Adapter Leads:** Strongest non-artifact advantage is **`CONSENT_MECHANICS_VIOLATION`** (`n = 22`: **`0.571`** vs. `0.207` base), plus higher `VEGA` quote grounding (`96.0%` vs. `92.6%`) and exact gold-section match (`61.9%` vs. `44.4%`).
- **Shard-2 `CB/SEC` Sensitivity:** Excl. `CB` (`245` pos.): `base 0.563` vs. `adapter 0.329` (`Δ = +0.233`). Excl. both `CB & SEC` (`239` pos.): `0.575` vs. `0.329` (`Δ = +0.246`).
- **`N = 27` Sensitivity (`p027.txt` excluded, `extract_json_object`):** `adapter 0.364 → 0.480` (`MCC = 0.365`), `base 0.577 → 0.632` (`MCC = 0.456`).

### Output Integrity (`140` Buckets, `N = 28`)

| Diagnostic | `adapter_raw` (v1) | `base_raw` (`Qwen2.5-7B`) | `Qwen3.5-4B` (`--no-think`) |
| --- | ---: | ---: | ---: |
| Valid strict JSON / Pre-repair schema | `98.6%` / `83.6%` | **`99.3%` / `98.6%`** | `91.4%` / `91.4%` |
| `VEGA` (verbatim quote grounding) | `96.0%` (`95/99`) | `92.6%` (`187/202`) | **`98.9%`** (`184/186`) |
| In-range DPDP citations (`PCVR`) | **`100.0%`** (`99/99`) | **`100.0%`** (`202/202`) | **`100.0%`** (`187/187`) |
| Exact gold-section match | `61.9%` (`52/84`) | `44.4%` (`64/144`) | **`81.9%`** (`118/144`) |
| Truncations (input / output) | **`0 / 0`** | `0 / 1` | `0 / 12` |
| Empty / verbatim boilerplate buckets | `44.3%` / `40.7%` | `2.1%` / `0.0%` | `19.3%` / `0.0%` |
| Missing tail keys (`network_action`, `offending_entities`) | `41/97` strict (`42.3%`) | **`0`** | **`0`** |
| Bucket latency `> 45 s` / Mean policy (`N = 28`) | **`0/150` / `80.5 s`** | **`0/150` / `89.8 s`** | `41/140` / `181.8 s` |

<p align="center">
  <img src="./figures/fig6_edge_latency_profile.png" width="100%" alt="Sovereign edge latency profile on RTX 3060 12 GB" />
</p>

---

## Quickstart

```bash
pip install -U torch transformers peft bitsandbytes accelerate
```

```python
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

# Preserve exact rsLoRA scaling (alpha=128, r=128 -> scale=11.3137); do NOT call set_scale().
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

print(tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### Raw SLM Output Contract (`dpdp_slm_output_schema.json`)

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

### Merging (BF16 / FP16 Only — Never Merge 4-bit BnB)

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

---

## Limitations

| # | Known Limitation | Verified Impact / Mitigation |
| ---: | --- | --- |
| 1 | **Boilerplate negative shortcut (`40.7%` buckets)** | Prior to v2 remediation, `ml/data-forge/gan_forge.py` reused a verbatim compliant template, depressing v1 recall (`0.246`). v2 caps `MAX_COMPLIANT_RATIO = 0.30` and `MAX_BOILERPLATE_RATIO = 0.05`. |
| 2 | **Missing tail schema keys (`41/97` strict)** | `21/140` buckets omit `network_action` / `offending_entities` (raw schema `83.6%` vs. `98.6%` JSON). Resolved by schema repair or `vLLM` + `XGrammar` serving. |
| 3 | **Prompt mismatch & SimPO `β = 2.0`** | v1 SFT used a 1-line prompt vs. multi-rule production inference. v2 aligns prompts and recalibrates SimPO to `β = 1.0, γ = 0.5, lr = 3e-6`. |
| 4 | **Silver-standard labels (no human κ)** | AI-generated draft labels (`256` positives); `shard_2.json` skew (`8/11` `CB`, `8/8` `SEC`) disclosed in [Benchmarks](#benchmarks). Blind dual legal annotation is planned. |
| 5 | **Zero clean policies in corpus** | Empirical clean-policy false-alarm rate (FPR) cannot yet be estimated. |
| 6 | **Concatenated `p027.txt`** | Two concatenated policy texts; `N = 27` sensitivity confirms stable conclusions. |
| 7 | **Absent training `.jsonl` archive** | Prevents automated train/test overlap audits; v2 retains SHA-256 manifests and group-safe splits. |
| 8 | **6 unobserved schema classes (`gold_n = 0`)** | SDF/Board classes had zero positives (and zero FPs from both base and adapter) in `N = 28`. |

---

## Compute Profile

| Property | Value |
| --- | --- |
| **Inference Hardware** | `NVIDIA GeForce RTX 3060` (`12,288 MiB` GDDR6 VRAM), Windows, Python `3.12.10` |
| **Peak VRAM / Cloud Egress** | `~9.5 GB` (`7B` 4-bit NF4, `0` offload) · **`0 B` cloud egress** |
| **Full `N = 30` (`150` buckets) Runtime** | `2,478.5 s` (`41.3 min`) adapter · `2,714.4 s` (`45.2 min`) base |
| **Training Carbon Estimate** | Exact v1 training GPU-hours/region are not retained on disk; omitted rather than estimated. |

---

## License

Released under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)**, compatible with `unsloth/Qwen2.5-7B-Instruct`.

## Citation

```bibtex
@misc{roy2026dpdpssense,
  author       = {Roy, Priyanshu},
  title        = {DPDP-SSense: Rank-Stabilized LoRA Adapter for Indian DPDP Act 2023 Privacy-Policy Auditing},
  year         = {2026},
  month        = dec,
  version      = {1.0-research-preview},
  license      = {Apache-2.0},
  howpublished = {\url{https://huggingface.co/PRiyanshu0-1/DPDP-SSense}},
  note         = {PEFT rsLoRA adapter (r=128, alpha=128) on unsloth/Qwen2.5-7B-Instruct. Evaluated on N=28 Indian corporate policies with AI-generated silver-standard reference labels (no human adjudication). Source: https://github.com/priyanshu-ogdev/Ssense}
}
```
