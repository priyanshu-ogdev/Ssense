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

# DPDP-SSense — Dialogue Adapter (Companion)

### Grounded Conversational rsLoRA Adapter for Explaining Ssense DPDP Audit Reports & Statutory Provisions

[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B--Instruct-6D28D9?style=flat-square&logo=huggingface)](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct)
[![Adapter](https://img.shields.io/badge/PEFT-rsLoRA%20r%3D64%20(%CE%B1%3D16)-0F766E?style=flat-square)](#adapter-specifications)
[![Regulation](https://img.shields.io/badge/Statute-DPDP%20Act%202023%20%26%20Rules%202025-1D4ED8?style=flat-square)](https://www.meity.gov.in/)
[![License](https://img.shields.io/badge/License-Apache%202.0-334155?style=flat-square)](https://www.apache.org/licenses/LICENSE-2.0)
[![Eval Status](https://img.shields.io/badge/Citizen--QA%20Benchmark-Not%20Yet%20Executed-B45309?style=flat-square)](#evaluation-status)

</div>

---

> [!WARNING]
> **Evaluation Status Notice:** **No dedicated quantitative citizen-QA benchmark has been executed yet** for this companion dialogue adapter. Do not quote external accuracy, faithfulness, or judge scores for this checkpoint until a reproducible evaluation suite with saved transcripts is run and audited.

---

## Model Overview

This companion **Rank-Stabilized LoRA (`rsLoRA`)** adapter powers the multi-turn conversational assistant inside **Ssense**. Rather than auditing raw full-length privacy policies directly (handled by the sibling [`DPDP-SSense` audit adapter](https://huggingface.co/PRiyanshu0-1/DPDP-SSense) + deterministic rules), it explains:

- **Completed site audits** injected through anchored `[AUDIT SUMMARY FOR <domain>]` context blocks.
- **General DPDP Act 2023 / Rules 2025 questions** grounded in retrieved statutory passages (`[RETRIEVED_LAW_CONTEXT]` / `[STATUTORY CONTEXT]` RAFT-style grounding).

It is a **research prototype** for human-in-the-loop education and privacy-policy navigation — **not legal advice**.

## Adapter Specifications

Verified directly from `adapter_config.json` and `ml/slm-training/train_chatbot.py`:

| Parameter | Value |
| --- | --- |
| **Base Model** | [`unsloth/Qwen2.5-7B-Instruct`](https://huggingface.co/unsloth/Qwen2.5-7B-Instruct) (`Qwen2ForCausalLM`) |
| **PEFT Method** | `LORA` with **Rank-Stabilized LoRA (`use_rslora: true`)** |
| **Rank (`r`) / Alpha (`lora_alpha`)** | `64` / `16` |
| **Effective rsLoRA Scale** | `lora_alpha / sqrt(r) = 16 / sqrt(64) = 2.0` |
| **Dropout / Bias** | `lora_dropout = 0.0`, `bias = "none"`, `lora_bias = false` |
| **Target Modules (7 linear projections)** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Task Type** | `CAUSAL_LM` |
| **PEFT Version** | `0.18.1` (`unsloth_fixed: true`) |
| **Weights File (`adapter_model.safetensors`)** | `645,975,704` bytes (`616.1 MiB` / `646.0 MB`) |
| **Training Context Window** | `max_seq_length = 4096` (`max_prompt_length_dpo = 3000`) |
| **SFT Regularization** | `NEFTune α = 5` (`CHATBOT_NEFTUNE_ALPHA = 5`), `lr = 1.5e-5` |
| **SimPO Alignment** | `β = 1.0`, `γ = 0.5`, `lr = 5e-6` (TRL `CPOTrainer`) |
| **License** | Apache 2.0 |

> **Training Data Disclosure:** The source synthetic dialogue `.jsonl` files (`chatbot_sft_data.jsonl`, `chatbot_dpo_data.jsonl`) are not present in the local repository archive, so dataset-level composition and overlap checks cannot be independently audited from disk.

## Grounded Prompt Format

In production (`apps/slm-server/main.py`), prompts anchor retrieved evidence explicitly so the model stays grounded:

```text
[AUDIT SUMMARY FOR example.com]
Trust Score: ...
Verified findings:
- ...

User question: What does this site say about withdrawing my consent?
```

For general DPDP Act queries without an audited domain, Ssense activates RAG fallback and injects retrieved statutory context blocks before generation, instructing the model to refuse cleanly when the provided context does not support an answer.

## Quickstart Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "unsloth/Qwen2.5-7B-Instruct"
ADAPTER_REPO = "PRiyanshu0-1/DPDP-SSense"
ADAPTER_SUBFOLDER = "models/chatbot-model-final-adapter"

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

# Preserve use_rslora=True scaling (16 / sqrt(64) = 2.0); do NOT call set_scale().
model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, subfolder=ADAPTER_SUBFOLDER)
model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "You are Ssense, a concise assistant explaining Indian DPDP Act 2023 "
            "audit summaries. Answer strictly from the provided context. "
            "If the context does not contain the answer, say so clearly."
        ),
    },
    {
        "role": "user",
        "content": (
            "[AUDIT SUMMARY FOR example.com]\n"
            "- CONSENT_MECHANICS_VIOLATION (Section 6(4)): Policy states withdrawal "
            "requires mailing a physical signed letter.\n\n"
            "Question: How easy is it to withdraw consent on example.com?"
        ),
    },
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(output_ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

## Evaluation Status

- **Dedicated Quantitative Citizen-QA Benchmark:** **Not yet executed.**
- Recommended next evaluation steps before any public benchmark claim:
  1. Build a blind-reviewed multi-turn citizen-QA set spanning single-site audit summaries, multi-site comparisons, general DPDP statutory queries, and unanswerable distractor questions.
  2. Measure grounded faithfulness, abstention precision on missing context, statutory citation validity (`§§1–44`, `Rules 1–23`), and foreign-law leakage.
  3. Archive raw transcripts, SHA-256 manifests, and per-item scoring scripts.

## Limitations & Responsible Use

- **No Formal Legal Advice:** Outputs are informational summaries grounded in upstream audit artifacts; if the upstream audit misses a clause or reflects silver-label noise, the chatbot cannot recover it reliably without RAG evidence.
- **Unverified Dialogue Metrics:** Because no citizen-QA benchmark has been executed yet, hallucination rate, refusal calibration, and multi-turn degradation remain unquantified.
- **Jurisdiction Scope:** Designed solely for India's DPDP Act 2023 and DPDP Rules 2025.
- **Do not call `merge_and_unload()` on 4-bit BnB models**; merge only in FP16/BF16 if a standalone checkpoint is required.

## Citation

```bibtex
@misc{roy2026dpdpssense_chat,
  author       = {Roy, Priyanshu},
  title        = {DPDP-SSense Companion Dialogue Adapter (rsLoRA)},
  year         = {2026},
  month        = dec,
  version      = {1.0-research-preview},
  license      = {Apache-2.0},
  howpublished = {\url{https://huggingface.co/PRiyanshu0-1/DPDP-SSense}},
  note         = {PEFT rsLoRA adapter (r=64, alpha=16, scale=2.0) on unsloth/Qwen2.5-7B-Instruct for grounded DPDP audit QA. No dedicated quantitative citizen-QA benchmark executed yet.}
}
```
