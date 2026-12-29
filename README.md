<div align="center">

# Ssense

**Offline Neuro-Symbolic Privacy-Policy Auditing for India's DPDP Act, 2023 & Rules, 2025**

*Run structured, evidence-grounded statutory compliance audits locally on a single 12 GB consumer GPU — zero cloud egress.*

[![Release](https://img.shields.io/badge/release-v2.3.0-1D4ED8?style=flat-square)](CITATION.cff)
[![License](https://img.shields.io/badge/license-Apache%202.0-334155?style=flat-square)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-PRiyanshu0--1%2FDPDP--SSense-0D9488?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![Server](https://img.shields.io/badge/server-FastAPI%20%7C%20Python%203.12-0F766E?style=flat-square&logo=fastapi&logoColor=white)](apps/slm-server/main.py)
[![Extension](https://img.shields.io/badge/extension-Chrome%20MV3-2563EB?style=flat-square&logo=googlechrome&logoColor=white)](apps/extension/public/manifest.json)
[![Egress](https://img.shields.io/badge/cloud%20egress-0%20B-0F172A?style=flat-square)](#benchmarks)

[Architecture](#architecture) &bull; [Capabilities](#capabilities) &bull; [Benchmarks](#benchmarks) &bull; [Product Showcase](#product-showcase) &bull; [Quick Start](#quick-start) &bull; [Model Release](#model-release) &bull; [Citation](#citation)

</div>

---

<table>
<tr>
<td align="center" width="25%"><strong>0.623</strong><br/><sub>Best Verified Micro-F1<br/><code>Base + Active NS (N = 28)</code></sub></td>
<td align="center" width="25%"><strong>100.0%</strong><br/><sub>In-Range DPDP Citations<br/><code>Act §§1–44 · Rules 1–23</code></sub></td>
<td align="center" width="25%"><strong>32 / 0</strong><br/><sub>Active-Rule TP / FP<br/><code>P = 1.000 [0.893, 1.000]</code></sub></td>
<td align="center" width="25%"><strong>0 B</strong><br/><sub>External Cloud Egress<br/><code>RTX 3060 12 GB · 4-bit NF4</code></sub></td>
</tr>
</table>

> **Overview & Status:** **Ssense** pairs a Manifest V3 browser extension, a hardened local FastAPI server, hybrid statutory RAG, and deterministic active-claim verification to audit corporate privacy policies entirely on-device. *Research preview (`N = 28` Indian policies, silver-standard reference labels; decision support, not legal advice — see [Evaluation Methodology & Key Findings](#evaluation-methodology--key-findings)).*

---

## Architecture

<p align="center">
  <img src="docs/figures/fig1_overall_architecture.png" width="100%" alt="Ssense four-column offline neuro-symbolic system architecture" />
</p>

<details>
<summary><strong>View editable Mermaid diagram</strong></summary>

```mermaid
flowchart LR
    EXT["1. Chrome Extension (MV3)<br/>Discovery · Trust Score · Co-Pilot"] -->|"HMAC POST"| SEC["2. Ingress & Cache<br/>security.py · audit_store.py"]
    SEC -->|"cache miss"| RAG["3. Router & Hybrid RAG<br/>5 Buckets · 143-Entry Act Tree"]
    RAG --> LLM["Local SLM (engine.py)<br/>HF 4-bit NF4 / vLLM + XGrammar"]
    LLM --> DET["4. Active-Claim Backstop<br/>scl_regex + statutory_engine"]
    RAG --> DET
    DET --> OUT["Validated V26 JSON<br/>0 B Cloud Egress"]
```

</details>

For full module counts, request flows, security boundaries, and serving-path differences (`vLLM` vs. unmasked Hugging Face 4-bit NF4), see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Capabilities

| Layer | Capability | Verified Design & Contract |
| --- | --- | --- |
| **Statutory Schema** | `V₂₆` Violation Taxonomy | Split contracts: [`dpdp_slm_output_schema.json`](libs/contracts/schemas/dpdp_slm_output_schema.json) & API envelope [`dpdp_audit_envelope_schema.json`](libs/contracts/schemas/dpdp_audit_envelope_schema.json) |
| **Retrieval Grounding** | 143-Entry Act & Rules Tree | [`dpdp_act_tree.json`](libs/contracts/schemas/dpdp_act_tree.json) covering DPDP Act Sections `1–44` and Rules `1–23` with BM25 + `bge-small-en-v1.5` + RRF (`k = 60`) + `bge-reranker-v2-m3` |
| **Long-Policy Routing** | 5-Bucket Semantic Router | [`clause_router.py`](apps/slm-server/clause_router.py) lifts oracle quote coverage from `19.1%` (single-chunk) to `75.0%` (`54.3%` unique micro / `68.8%` mean union) |
| **Deterministic Backstop** | Active-Claim Rules (`SLM + Rules`) | [`audit_corrector.py`](apps/slm-server/audit_corrector.py) (`scl_regex`) + [`statutory_engine.py`](apps/slm-server/statutory_engine.py) (silence rule `DPDP-M06` excluded) — `32/0` TP/FP (`P = 1.000` patched) |
| **Local Inference** | Dual Serving Paths | Evaluated on **4-bit NF4 Hugging Face** (`RTX 3060 12 GB`, unmasked greedy decoding); optional **vLLM + XGrammar** CFG path for constrained serving |
| **Hardening & Privacy** | Zero Raw Text Persistence | HMAC-SHA256 signing (`30 s` window + nonce replay), SSRF private/metadata IP blocking, `64k`-char / `8 MB` cap, entropy screening (`H(x) > 5.0`); SQLite WAL stores structured JSON + hash only |
| **Browser Client** | Manifest V3 Extension & Co-Pilot | Live policy URL discovery, Trust Score badge, portfolio audit history, policy-grounded Q&A sidepanel, and DOM/network enforcement controls ([`apps/extension/`](apps/extension)) |

---

## Benchmarks

Headline metrics below are reproduced deterministically by [`scripts/reproduce_section8_stats.py`](scripts/reproduce_section8_stats.py) from [`docs/evaluation/section8_stats_verified.json`](docs/evaluation/section8_stats_verified.json) using **strict `json.loads()`**, **uniform half-up 3-decimal rounding**, and **`N = 28` valid Indian corporate privacy policies** (`728` binary policy × class cells, `20/26` classes present, `256` positives). Full tables, confidence intervals, per-class F1, power analysis, and APLiance re-audit live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| System / Condition | TP / FP / FN | Precision | Recall | Micro-F1 | Macro-F1 (20c) | BalAcc (26c / 20c) | MCC (26c / 20c) | Reference / Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All-negative dummy *(floor)* | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.500 / 0.500` | `0.000 / 0.000` | `Acc = 0.648` (26c) |
| `scl_regex` *(patched)* | `10 / 0 / 246` | `1.000` | `0.039` | `0.075` | `0.040` | `0.520 / 0.520` | `0.160 / 0.147` | P 95% CI `[0.722, 1.000]` |
| `SE_no_m06` *(patched)* | `32 / 0 / 224` | `1.000` | `0.125` | `0.222` | `0.129` | `0.563 / 0.563` | `0.291 / 0.268` | Frozen: `30/2`, `P = 0.938`, `MCC = 0.263` |
| `adapter_raw` *(5-bucket)* | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.589 / 0.570` | `0.253 / 0.187` | `40.7%` boilerplate refusal buckets |
| `adapter + NS` *(patched)* | `89 / 32 / 167` | `0.736` | `0.348` | `0.472` | `0.309` | `0.640 / 0.621` | `0.359 / 0.293` | Frozen `uF1 = 0.467`; `p_holm = 8.05e-6` |
| `Qwen3.5-4B` *(`--no-think`)* | `99 / 47 / 157` | `0.678` | `0.387` | `0.493` | `0.385` | `0.644 / 0.618` | `0.342 / 0.268` | `VEGA 98.9%`; gold sec. `81.9%` |
| `Qwen3.5-4B + NS` *(patched)* | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | `0.419` | `0.675 / 0.649` | `0.401 / 0.328` | Frozen `uF1 = 0.544`; `p_holm = 0.0188` |
| `base_raw` (`Qwen2.5-7B`) | `129 / 69 / 127` | `0.652` | `0.504` | `0.568` | `0.350` | `0.679 / 0.638` | `0.384 / 0.289` | `VEGA 92.6%`; `89.8 s/policy` |
| **`base + NS` *(patched)*** | `147 / 69 / 109` | **`0.681`** | **`0.574`** | **`0.623`** | `0.393` | **`0.714 / 0.674`** | **`0.447 / 0.355`** | Frozen `uF1 = 0.617`; `p_holm = 2.75e-4` |
| `dual + NS*` *(exploratory)* | `165 / 85 / 91` | `0.660` | `0.645` | `0.652` | `0.441` | `0.732 / 0.682` | `0.467 / 0.366` | Frozen `uF1 = 0.650`; n.s. vs. `base+NS` (`p_holm = 1.000`) |
| In-sample oracle *(upper bound)* | `182 / 42 / 74` | `0.813` | `0.711` | `0.758` | — | `0.811 / 0.786` | `0.643 / 0.582` | Uses test-set priors (`Acc = 0.841`) |

<p align="center">
  <img src="docs/figures/fig4_model_benchmark_comparison.png" width="100%" alt="Ssense multi-layer benchmark evaluation and structural reliability" />
</p>

<p align="center">
  <img src="docs/figures/fig6_edge_latency_profile.png" width="100%" alt="Sovereign edge latency profile on RTX 3060 12 GB" />
</p>

### Evaluation Methodology & Key Findings

| Finding | Summary & Statistical Context |
| --- | --- |
| **Base vs. Adapter (`base > adapter`)** | Unadapted `Qwen/Qwen2.5-7B-Instruct` outperforms the v1 synthetic rsLoRA + SimPO adapter on both single-chunk (`0.287` vs. `0.053`) and 5-bucket evaluation (`0.568` vs. `0.359`; cluster per-policy `ΔF1 = +0.217`, Wilcoxon `p = 8.6e-5`; cell-level `p_holm = 0.229`). Root causes: memorized compliant boilerplate (`40.7%` of buckets), missing tail schema keys (`41.8%` raw), and a v1 prompt mismatch. |
| **Cross-Model Trade-Off (`Qwen3.5-4B`)** | `Qwen/Qwen3.5-4B` (`--no-think`, `~4.4 GB` VRAM) trails `base` on Micro-F1 (`0.493` vs. `0.568`) but **leads on Macro-F1 (`0.385` vs. `0.350`), verbatim quote grounding (`VEGA 98.9%` vs. `92.6%`), and exact gold-section match (`81.9%` vs. `44.4%`)**. |
| **Deterministic Guardrails Transfer** | Adding active-claim rules (`scl_regex + SE_no_m06`) delivers statistically significant Micro-F1 gains on **all three** models (`p_holm ≤ 0.0188` across `k = 10` Holm-Bonferroni tests). Removing silence rule `DPDP-M06` eliminates `23/23` patched rule false positives (`P: 0.596 → 1.000`). |
| **Dataset & Label Scope** | Evaluated against **AI-generated silver-standard draft labels** (`eval/ai_draft_labels/`, no human adjudication or Cohen's κ yet); `0` verified clean compliant policies exist in the corpus; original v1 training `.jsonl` files are not retained on disk. Always interpret alongside the all-negative floor (`0.000`) and in-sample prior oracle (`0.758`). |

---

## Product Showcase

<p align="center">
  <img src="docs/figures/fig8_extension_showcase.png" width="100%" alt="Manifest V3 extension interface and verified patched runtime telemetry" />
</p>

---

## Quick Start

### 1. Reproduce Benchmark Statistics (CPU-Only, Pure Python Stdlib)

```bash
python scripts/reproduce_section8_stats.py
```

### 2. Run Core Unit Tests (`77/77` Passing)

```bash
python -m pytest apps/slm-server/tests/test_clause_router.py \
                 apps/slm-server/tests/test_statutory_engine.py \
                 apps/slm-server/tests/test_inference_pipeline_fixes.py \
                 apps/slm-server/tests/test_dynamic_partitioning.py
```

### 3. Launch the Local SLM Server

**Docker Compose:**

```bash
cd apps/slm-server
cp .env.example .env                     # Configure HMAC secrets (never commit .env)
docker compose --profile gpu up -d       # Alternatives: --profile cpu | --profile jetson
curl -f http://127.0.0.1:8000/health
```

**Direct Local Setup:**

```bash
cd apps/slm-server
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --host 127.0.0.1 --port 8000
```

See [`docs/MANUAL_START_GUIDE.md`](docs/MANUAL_START_GUIDE.md) and [`docs/TESTING_WINDOWS.md`](docs/TESTING_WINDOWS.md) for platform-specific details.

### 4. Build & Load the Chrome Extension (Manifest V3)

```bash
cd apps/extension
npm install && npm run build
```

Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `apps/extension/dist`.

---

## Model Release

Open-weights artifacts are maintained at **[`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)**.

| Artifact | Base Model / Spec | Recommended Role |
| --- | --- | --- |
| `unsloth/Qwen2.5-7B-Instruct` *(+ active NS)* | 4-bit NF4, `~9.5 GB` VRAM | **Primary evaluated baseline** (`uF1 = 0.623`, `MCC = 0.447`) |
| `models/audit-model-final-adapter` | rsLoRA `r=128, α=128` (`1.20 GiB`) | Research preview specialist (strongest on `CONSENT_MECHANICS_VIOLATION`, `0.571` vs. `0.207`) |
| `models/chatbot-model-final-adapter` | rsLoRA `r=64, α=16` (`616.1 MiB`) | Grounded audit-explanation dialogue adapter *(citizen-QA eval pending)* |

See [`docs/huggingface/DPDP_SSENSE_HF_CARD.md`](docs/huggingface/DPDP_SSENSE_HF_CARD.md) and [`docs/huggingface/UPLOAD_CHECKLIST.md`](docs/huggingface/UPLOAD_CHECKLIST.md) for full cards, weight forensics, and loading instructions.

---

## Repository Layout

```text
ssense/
├── apps/
│   ├── extension/               # Manifest V3 Chrome extension (TypeScript, React, Vite)
│   └── slm-server/              # FastAPI server, 5-bucket router, RAG, rules, tests
├── libs/contracts/schemas/      # V₂₆ SLM/envelope schemas & 143-entry dpdp_act_tree.json
├── ml/                          # Data Forge prompts, rsLoRA/SimPO training, adapter cards
├── eval/                        # Frozen GPU logs, policies, manifests & silver labels
├── scripts/                     # Stats reproducer, evaluators & figure generators
├── docs/                        # ARCHITECTURE.md, BENCHMARKS.md, figures/, guides
└── CITATION.cff                 # Machine-readable software citation metadata
```

---

## Documentation Index

| Document | Description |
| --- | --- |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Complete verified benchmark suite (`run1 → run3`, 20-class F1, CIs, power, APLiance re-audit) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Detailed component architecture, Mermaid flows, serving paths & known gaps |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Threat model, HMAC signing, SSRF & prompt-injection defenses |
| [`docs/README.md`](docs/README.md) | Full technical documentation map |
| [`docs/figures/`](docs/figures/) | Verified PNG + SVG architecture, benchmark, latency & UI figures |
| [`docs/evaluation/section8_stats_verified.md`](docs/evaluation/section8_stats_verified.md) | Deterministically reproduced statistical summary (`N = 28`) |
| [`docs/evaluation/industry_report/BENCHMARK_REPORT.md`](docs/evaluation/industry_report/BENCHMARK_REPORT.md) | Regenerated multi-pillar report & SHA-256 manifest checks |
| [`docs/huggingface/DPDP_SSENSE_HF_CARD.md`](docs/huggingface/DPDP_SSENSE_HF_CARD.md) | Hugging Face model card mirror (`PRiyanshu0-1/DPDP-SSense`) |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation metadata (GitHub **"Cite this repository"**) |

---

## Citation

Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)), or copy the BibTeX entry below (compatible with standard BibTeX, IEEE, Elsevier, and BibLaTeX):

```bibtex
@misc{roy2026ssense,
  author       = {Roy, Priyanshu and Das, Anubhav},
  title        = {Ssense: Offline Neuro-Symbolic Auditing of Privacy Policies under India's DPDP Act},
  year         = {2026},
  month        = dec,
  version      = {2.3.0},
  license      = {Apache-2.0},
  howpublished = {\url{https://github.com/priyanshu-ogdev/Ssense}},
  note         = {Software, statutory schemas, and reproducible evaluation logs. Companion weights: https://huggingface.co/PRiyanshu0-1/DPDP-SSense}
}
```

---

## License & Disclaimer

Released under the **[Apache License 2.0](LICENSE)**. Only structured audit JSON and SHA-256 policy fingerprints are cached locally; raw policy text is discarded after inference (`0 B` cloud egress). **Ssense is an automated research prototype and compliance decision-support tool — not legal advice, regulatory certification, or a determination by the Data Protection Board of India or any court.**
