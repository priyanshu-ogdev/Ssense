<div align="center">

# Ssense

**Offline Neuro-Symbolic Privacy-Policy Auditing for India's DPDP Act, 2023 & Rules, 2025**

*Run structured, evidence-grounded statutory compliance audits locally — no external cloud uploads.*

[![Release](https://img.shields.io/badge/release-v2.3.0-1D4ED8?style=flat-square)](CITATION.cff)
[![License](https://img.shields.io/badge/license-Apache%202.0-334155?style=flat-square)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-PRiyanshu0--1%2FDPDP--SSense-0D9488?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![Extension](https://img.shields.io/badge/Chrome-Manifest%20V3-2563EB?style=flat-square&logo=googlechrome&logoColor=white)](apps/extension/public/manifest.json)

[Architecture](#architecture) &bull; [Capabilities](#capabilities) &bull; [Benchmarks](#benchmarks) &bull; [Showcase](#showcase) &bull; [Quick Start](#quick-start) &bull; [Citation](#citation)

</div>

---

<table>
<tr>
<td align="center" width="25%"><strong>0.623</strong><br/><sub>Best Verified Micro-F1<br/><code>Base + Active Rules</code></sub></td>
<td align="center" width="25%"><strong>100%</strong><br/><sub>In-Range DPDP Citations<br/><code>Act §§1–44 · Rules 1–23</code></sub></td>
<td align="center" width="25%"><strong>32 / 0</strong><br/><sub>Active-Rule TP / FP<br/><code>Precision = 1.000</code></sub></td>
<td align="center" width="25%"><strong>Offline</strong><br/><sub>Local-Only Auditing<br/><code>No cloud uploads</code></sub></td>
</tr>
</table>

> **Ssense** combines a Manifest V3 browser extension, a local FastAPI server, hybrid statutory RAG, and deterministic active-claim verification to audit corporate privacy policies on-device. *Research preview (`N = 28` Indian policies, silver-standard labels; decision support, not legal advice).*

---

## Architecture

<p align="center">
  <img src="docs/figures/fig1_overall_architecture.png" width="100%" alt="Ssense four-column offline neuro-symbolic system architecture" />
</p>

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for component details, request flows, security boundaries, and serving paths.

---

## Capabilities

| Layer | Capability | Design Summary |
| --- | --- | --- |
| **Statutory Schema** | `V₂₆` Violation Taxonomy | Split JSON contracts: [`dpdp_slm_output_schema.json`](libs/contracts/schemas/dpdp_slm_output_schema.json) & [`dpdp_audit_envelope_schema.json`](libs/contracts/schemas/dpdp_audit_envelope_schema.json) |
| **Retrieval Grounding** | 143-Entry Act & Rules Tree | [`dpdp_act_tree.json`](libs/contracts/schemas/dpdp_act_tree.json) covering DPDP Act Sections `1–44` and Rules `1–23` (BM25 + `bge-small-en-v1.5` + RRF + `bge-reranker-v2-m3`) |
| **Long-Policy Routing** | 5-Bucket Semantic Router | [`clause_router.py`](apps/slm-server/clause_router.py) lifts oracle quote coverage from `19.1%` (single-chunk) to `75.0%` |
| **Deterministic Backstop** | Active-Claim Rules | [`audit_corrector.py`](apps/slm-server/audit_corrector.py) (`scl_regex`) + [`statutory_engine.py`](apps/slm-server/statutory_engine.py) (excluding omission rule `DPDP-M06`) — `32 / 0` TP/FP |
| **Inference Paths** | Local & Constrained Serving | Evaluated with local 4-bit NF4 greedy decoding (`Transformers`); optional `vLLM` + `XGrammar` CFG serving supported |
| **Privacy & Hardening** | No Raw Text Persistence | HMAC-SHA256 signing, nonce replay checks, SSRF blocking, and entropy screening; SQLite WAL stores structured JSON + policy hash only |
| **Browser Client** | Chrome MV3 Extension & Co-Pilot | Auto policy discovery, Trust Score badge, audit history, grounded Q&A sidepanel, and browser-side controls ([`apps/extension/`](apps/extension)) |

---

## Benchmarks

Evaluated on **`N = 28` Indian corporate privacy policies** (`728` binary policy × class cells, `20/26` present classes, `256` positives) under **strict `json.loads()`** and **uniform half-up 3-decimal rounding**. Full tables, confidence intervals, statistical tests, and reproduction details are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| System | TP / FP / FN | Precision | Recall | Micro-F1 | Macro-F1 (20c) | MCC (26c) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All-negative dummy | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | Lower-bound floor (`Acc = 0.648`) |
| `scl_regex` | `10 / 0 / 246` | `1.000` | `0.039` | `0.075` | `0.040` | `0.160` | High-precision regex rules |
| `SE_no_m06` | `32 / 0 / 224` | `1.000` | `0.125` | `0.222` | `0.129` | `0.291` | Active statutory rules only |
| `adapter_raw` (v1) | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.253` | `VEGA 96.0%`; `40.7%` boilerplate refusals |
| `adapter + Active NS` | `89 / 32 / 167` | `0.736` | `0.348` | `0.472` | `0.309` | `0.359` | Significant gain over raw (`p_holm < 1e-5`) |
| `Qwen3.5-4B` (`--no-think`) | `99 / 47 / 157` | `0.678` | `0.387` | `0.493` | `0.385` | `0.342` | `VEGA 98.9%`; gold section `81.9%` |
| `Qwen3.5-4B + Active NS` | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | `0.419` | `0.401` | Significant gain over raw (`p_holm = 0.019`) |
| `base_raw` (`Qwen2.5-7B`) | `129 / 69 / 127` | `0.652` | `0.504` | `0.568` | `0.350` | `0.384` | `VEGA 92.6%`; `98.6%` pre-repair schema |
| **`base + Active NS`** | `147 / 69 / 109` | **`0.681`** | **`0.574`** | **`0.623`** | `0.393` | **`0.447`** | Primary baseline (`p_holm = 2.75e-4`) |
| `dual + Active NS*` | `165 / 85 / 91` | `0.660` | `0.645` | `0.652` | `0.441` | `0.467` | Exploratory union (n.s. vs. `base + NS`) |
| In-sample prior oracle | `182 / 42 / 74` | `0.813` | `0.711` | `0.758` | — | `0.643` | Upper bound using test priors (`Acc = 0.841`) |

<p align="center">
  <img src="docs/figures/fig4_model_benchmark_comparison.png" width="100%" alt="Ssense multi-layer benchmark evaluation and structural reliability" />
</p>

### Key Findings

| Topic | Takeaway |
| --- | --- |
| **Base vs. Adapter (`base > adapter`)** | Unadapted `Qwen/Qwen2.5-7B-Instruct` outperforms the v1 synthetic rsLoRA + SimPO adapter on Micro-F1 (`0.568` vs. `0.359`), driven by memorized compliant boilerplate (`40.7%` of buckets), missing tail schema keys (`41.8%` raw), and a v1 prompt mismatch. |
| **Cross-Model Trade-Off** | `Qwen/Qwen3.5-4B` (`--no-think`) trails `base` on Micro-F1 (`0.493` vs. `0.568`) but **leads on Macro-F1 (`0.385`), verbatim quote grounding (`98.9%`), and exact gold-section match (`81.9%`)**. |
| **Deterministic Rules Transfer** | Active-claim rules (`scl_regex + SE_no_m06`) yield statistically significant Micro-F1 gains across all three models (`p_holm ≤ 0.0188`). Dropping omission rule `DPDP-M06` removes `23/23` patched rule false positives (`P: 0.596 → 1.000`). |
| **Evaluation Scope** | Reference labels are AI-generated drafts (`eval/ai_draft_labels/`, no human adjudication or Cohen's κ yet); `0` verified clean policies exist in the corpus; original v1 training `.jsonl` files are unavailable on disk. |

---

## Showcase

<p align="center">
  <img src="docs/figures/fig8_extension_showcase.png" width="100%" alt="Manifest V3 extension interface and verified runtime telemetry" />
</p>

---

## Quick Start

### 1. Reproduce Statistics & Run Core Tests

```bash
python scripts/reproduce_section8_stats.py

python -m pytest apps/slm-server/tests/test_clause_router.py \
                 apps/slm-server/tests/test_statutory_engine.py \
                 apps/slm-server/tests/test_inference_pipeline_fixes.py \
                 apps/slm-server/tests/test_dynamic_partitioning.py
```

### 2. Start the Local Server

```bash
cd apps/slm-server
cp .env.example .env                    # Configure HMAC secrets (never commit .env)
docker compose --profile gpu up -d      # Alternatives: --profile cpu | --profile jetson
curl -f http://127.0.0.1:8000/health
```

For non-Docker local setup, see [`docs/MANUAL_START_GUIDE.md`](docs/MANUAL_START_GUIDE.md) and [`docs/TESTING_WINDOWS.md`](docs/TESTING_WINDOWS.md).

### 3. Build & Load the Chrome Extension

```bash
cd apps/extension
npm install && npm run build
```

Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select `apps/extension/dist`.

---

## Model Release

Open-weights adapters are hosted at **[`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)**.

- **Primary evaluated baseline:** `unsloth/Qwen2.5-7B-Instruct` paired with Ssense's active-claim deterministic rules (`uF1 = 0.623`, `MCC = 0.447`).
- **Audit adapter (`models/audit-model-final-adapter`):** `rsLoRA r=128, α=128` research preview (strongest on `CONSENT_MECHANICS_VIOLATION`, `0.571` vs. `0.207` base).
- **Dialogue adapter (`models/chatbot-model-final-adapter`):** `rsLoRA r=64, α=16` for grounded audit explanations *(citizen-QA evaluation pending)*.

---

## Repository Layout

```text
ssense/
├── apps/
│   ├── extension/               # Manifest V3 Chrome extension (TypeScript, React, Vite)
│   └── slm-server/              # FastAPI server, router, RAG, deterministic rules, tests
├── libs/contracts/schemas/      # V₂₆ JSON schemas & 143-entry dpdp_act_tree.json
├── ml/                          # Data Forge, rsLoRA/SimPO training, adapter cards
├── eval/                        # Saved eval logs, policies, manifests & silver labels
├── scripts/                     # Stats reproducer, evaluators & figure generators
├── docs/                        # Architecture, benchmarks, figures & user guides
└── CITATION.cff                 # Machine-readable citation metadata
```

**Documentation:** [`Architecture`](docs/ARCHITECTURE.md) &bull; [`Benchmarks`](docs/BENCHMARKS.md) &bull; [`Security`](docs/SECURITY.md) &bull; [`All Docs`](docs/README.md)

---

## Citation

Use GitHub's **"Cite this repository"** button in the sidebar (generated from [`CITATION.cff`](CITATION.cff)), or copy one of the entries below:

### BibTeX

```bibtex
@software{Roy_Ssense_2026,
  author  = {Roy, Priyanshu and Das, Anubhav},
  title   = {{Ssense: Offline Neuro-Symbolic Auditing of Privacy Policies under India's DPDP Act}},
  month   = {12},
  year    = {2026},
  version = {2.3.0},
  url     = {https://github.com/priyanshu-ogdev/Ssense}
}
```

### APA

> Roy, P., & Das, A. (2026). *Ssense: Offline Neuro-Symbolic Auditing of Privacy Policies under India's DPDP Act* (Version 2.3.0) [Computer software]. https://github.com/priyanshu-ogdev/Ssense

---

## License & Disclaimer

Released under the **[Apache License 2.0](LICENSE)**. Only structured audit JSON and policy fingerprints are cached locally; raw policy text is discarded after analysis. **Ssense is a research prototype and decision-support tool — not legal advice, regulatory certification, or a determination by the Data Protection Board of India or any court.**
