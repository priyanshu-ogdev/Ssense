<div align="center">

# Ssense

**Offline Neuro-Symbolic Privacy-Policy Auditing for India's DPDP Act, 2023 & Rules, 2025**

*Audit corporate privacy policies locally with structured JSON findings, verbatim evidence quotes, and deterministic statutory verification — no external policy uploads.*

[![Release](https://img.shields.io/badge/release-v2.3.0-1D4ED8?style=flat-square)](CITATION.cff)
[![License](https://img.shields.io/badge/license-Apache%202.0-334155?style=flat-square)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/models-PRiyanshu0--1%2FDPDP--SSense-0D9488?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![Chrome MV3](https://img.shields.io/badge/Chrome-Manifest%20V3-2563EB?style=flat-square&logo=googlechrome&logoColor=white)](apps/extension/public/manifest.json)
[![FastAPI](https://img.shields.io/badge/server-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](apps/slm-server/main.py)
[![DPDP Act 2023](https://img.shields.io/badge/statute-DPDP%20Act%202023-4F46E5?style=flat-square)](libs/contracts/schemas/dpdp_act_tree.json)

[Why Ssense](#why-ssense) &bull; [Architecture](#architecture) &bull; [Use Cases](#use-cases) &bull; [Benchmarks](#benchmarks) &bull; [Showcase](#showcase) &bull; [Tech Stack](#tech-stack) &bull; [Quick Start](#quick-start) &bull; [Citation](#citation)

</div>

---

<table>
<tr>
<td width="33%" valign="top">
  <strong>🧩 V₂₆ Statutory Taxonomy</strong><br/>
  <sub>26 structured DPDP violation types with split SLM &amp; API-envelope JSON schemas aligned to the Act's Schedule.</sub>
</td>
<td width="33%" valign="top">
  <strong>📚 143-Entry Act &amp; Rules Tree</strong><br/>
  <sub>Hybrid BM25 + BGE + RRF + cross-encoder retrieval grounded across DPDP Act §§1–44 and DPDP Rules 1–23.</sub>
</td>
<td width="33%" valign="top">
  <strong>🗂️ 5-Bucket Semantic Routing</strong><br/>
  <sub>Splits long privacy policies into focused statutory buckets, lifting oracle quote coverage from <code>19.1%</code> to <code>75.0%</code>.</sub>
</td>
</tr>
<tr>
<td width="33%" valign="top">
  <strong>⚖️ 32 / 0 Active-Rule Precision</strong><br/>
  <sub>Deterministic <code>scl_regex</code> + active statutory rules (silence rule <code>DPDP-M06</code> excluded) achieve <code>P = 1.000</code> patched.</sub>
</td>
<td width="33%" valign="top">
  <strong>📈 0.623 Verified Micro-F1</strong><br/>
  <sub>Strict <code>json.loads()</code> on <code>N = 28</code> Indian policies with <code>100.0%</code> syntactically valid, in-range DPDP citations.</sub>
</td>
<td width="33%" valign="top">
  <strong>🔒 Local-Only Inference</strong><br/>
  <sub>HMAC-SHA256 signing, SSRF blocking, and SQLite WAL cache storing structured JSON + hash only — raw policy text is discarded.</sub>
</td>
</tr>
</table>

---

## Why Ssense

General-purpose LLMs struggle with real-world privacy-policy compliance auditing under Indian law:

- **Jurisdiction drift & hallucinated citations** — Generic models frequently apply GDPR or CCPA standards or invent non-existent statutory sections instead of citing DPDP Act, 2023 and Rules, 2025.
- **Long-policy truncation** — Real corporate policies span thousands of words, causing single-chunk prompts to miss critical clauses (`19.1%` oracle coverage vs. `75.0%` with Ssense's 5-bucket router).
- **Cloud privacy exposure** — SaaS policy-checking tools transmit browsing context and policy URLs to third-party APIs; Ssense executes auditing locally on your own server.

> *Research preview evaluated on `N = 28` Indian corporate privacy policies against AI-generated silver-standard reference labels (no human adjudication yet). Automated decision support — not legal advice.*

---

## Architecture

<p align="center">
  <img src="docs/figures/fig1_overall_architecture.png" width="100%" alt="Ssense four-column offline neuro-symbolic system architecture" />
</p>

### Key Engineering Decisions

| Decision | Chosen Design | Why It Matters |
| --- | --- | --- |
| **Server-Side Fetching & Hardening** | `policy_fetcher.py` (`httpx` + `lxml`, SSRF private/metadata IP block, `64k`-char / `8 MB` cap) | Keeps the extension lightweight and blocks server-side request forgery or oversized inputs |
| **No Raw Policy Text Persistence** | `audit_store.py` (in-memory LRU + SQLite WAL, 90-day TTL keyed by policy SHA-256) | Stores only structured audit reports, hashes, and pre-computed chat context; raw policy prose is discarded after analysis |
| **Active-Claim Verification** | `clause_router.py` + `audit_corrector.py` + `statutory_engine.py` (no `DPDP-M06`) | Suppresses false positives from benign silence while guaranteeing verbatim-quote checks and `32 / 0` active-rule precision |
| **Honest Dual Serving Paths** | Evaluated on unmasked 4-bit NF4 `Transformers`; optional `vLLM` (`StructuredOutputsParams`) | Keeps published benchmarks faithful to actual greedy decoding while supporting schema-constrained production serving |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full component details and security boundaries (including optional Google OAuth2 history sync endpoints).

---

## Use Cases

<table>
<tr>
<td width="33%" valign="top">
  <strong>🏢 Privacy Engineers &amp; DPOs</strong><br/><br/>
  <sub>Triage corporate privacy policies before release with clause-level DPDP Act/Rules references, verbatim evidence quotes, and human-in-the-loop review queues — keeping internal drafts off third-party LLM APIs.</sub>
</td>
<td width="33%" valign="top">
  <strong>🔬 Legal-NLP Researchers</strong><br/><br/>
  <sub>Reproduce controlled <code>N = 28</code> multi-layer evaluations, study synthetic-to-real transfer gaps (<code>base &gt; adapter</code>), test neuro-symbolic rule transfer, and re-score saved logs once blind human labels are collected.</sub>
</td>
<td width="33%" valign="top">
  <strong>👤 Everyday Citizens</strong><br/><br/>
  <sub>Browse with a Manifest V3 popup showing plain-language Trust Scores and tiered findings, ask policy-grounded questions in the Co-Pilot sidepanel, and track audited sites in portfolio history.</sub>
</td>
</tr>
</table>

---

## Benchmarks

Evaluated on **`N = 28` Indian corporate privacy policies** (`728` binary policy × class cells, `20/26` present classes, `256` positives) under **strict `json.loads()`** and **uniform half-up 3-decimal rounding**. Full tables, Wilson CIs, Holm-Bonferroni tests, per-class F1, APLiance context, and reproduction commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| System | TP / FP / FN | Precision | Recall | Micro-F1 | Macro-F1 (20c) | MCC (26c) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| All-negative dummy | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | Lower-bound floor (`Acc = 0.648`) |
| `scl_regex` | `10 / 0 / 246` | `1.000` | `0.039` | `0.075` | `0.040` | `0.160` | High-precision regex rules |
| `SE_no_m06` | `32 / 0 / 224` | `1.000` | `0.125` | `0.222` | `0.129` | `0.291` | Active statutory rules only |
| `adapter_raw` (v1) | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.253` | `VEGA 96.0%`; `40.7%` boilerplate refusals |
| `adapter + Active NS` | `89 / 32 / 167` | `0.736` | `0.348` | `0.472` | `0.309` | `0.359` | Significant gain (`p_holm < 1e-5`) |
| `Qwen3.5-4B` (`--no-think`) | `99 / 47 / 157` | `0.678` | `0.387` | `0.493` | `0.385` | `0.342` | `VEGA 98.9%`; gold section `81.9%` |
| `Qwen3.5-4B + Active NS` | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | `0.419` | `0.401` | Significant gain (`p_holm = 0.019`) |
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
| **Base vs. Adapter (`base > adapter`)** | Unadapted `Qwen/Qwen2.5-7B-Instruct` outperforms the v1 synthetic rsLoRA + SimPO adapter on Micro-F1 (`0.568` vs. `0.359`), traced to memorized compliant boilerplate (`40.7%` of buckets), missing tail schema keys (`41.8%` raw), and a v1 prompt mismatch. |
| **Cross-Model Trade-Off** | `Qwen/Qwen3.5-4B` (`--no-think`) trails `base` on Micro-F1 (`0.493` vs. `0.568`) but **leads on Macro-F1 (`0.385`), verbatim quote grounding (`98.9%`), and exact gold-section match (`81.9%`)**. |
| **Deterministic Rules Transfer** | Active-claim rules (`scl_regex + SE_no_m06`) lift Micro-F1 significantly on all three models (`p_holm ≤ 0.0188`). Excluding silence rule `DPDP-M06` eliminates `23/23` patched rule false positives (`P: 0.596 → 1.000`). |
| **Evaluation Scope** | Reference labels are AI-generated drafts (`eval/ai_draft_labels/`, no human adjudication or Cohen's κ yet); `0` verified clean policies exist in the corpus; original v1 training `.jsonl` files are unavailable on disk. |

---

## Showcase

<p align="center">
  <img src="docs/figures/fig8_extension_showcase.png" width="100%" alt="Manifest V3 extension interface and verified runtime telemetry" />
</p>

<sub>*UI screenshots depict an illustrative demo session with a masked neutral account; scores shown inside the extension UI are demo data, not <code>eval/run1</code>–<code>run3</code> benchmark results.*</sub>

### Example Audit Output (`dpdp_slm_output_schema.json`)

```json
{
  "global_legal_reasoning": "The policy authorizes ongoing sharing of personal data with unnamed marketing partners without separate notice or specific, revocable consent.",
  "violations": [
    {
      "step_1_active_claim_analysis": "Active affirmative clause claims a perpetual, irrevocable right to share personal data with unnamed third parties.",
      "step_2_statute_match": "Conflicts with free, specific, informed, unconditional, and revocable consent requirements under DPDP Act, 2023.",
      "omission_check": false,
      "step_3_semantic_justification": "An irrevocable blanket right prevents withdrawal as easily as giving consent and omits itemized partner disclosures.",
      "statute_reference": "Section 6(1)",
      "violation_type": "CONSENT_NOT_FREE_OR_SPECIFIC",
      "evidence_quote": "perpetual, irrevocable right to share your personal data with unnamed marketing partners",
      "network_action": "WARN_USER_ONLY",
      "offending_entities": []
    }
  ],
  "dpdp_trust_score": 40,
  "subtlety_score": 65
}
```

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Browser Extension** | ![Chrome MV3](https://img.shields.io/badge/Chrome-MV3-2563EB?style=flat-square&logo=googlechrome&logoColor=white) ![React](https://img.shields.io/badge/React-18.3-087EA4?style=flat-square&logo=react&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-5.5-3178C6?style=flat-square&logo=typescript&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-5.3-646CFF?style=flat-square&logo=vite&logoColor=white) ![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white) · `Zustand 4.5`, `Framer Motion`, `Lucide`, `Vitest`, MAIN-world API spoofing (`api-spoof.ts`), `MutationObserver` + CSS overlay blocking (`dark-pattern-blocker.ts`) |
| **API Server & Security** | ![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?style=flat-square&logo=fastapi&logoColor=white) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?style=flat-square&logo=sqlite&logoColor=white) ![Redis](https://img.shields.io/badge/Redis-7.4-DC382D?style=flat-square&logo=redis&logoColor=white) ![Nginx](https://img.shields.io/badge/Nginx-1.27-009639?style=flat-square&logo=nginx&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white) · `Uvicorn`, `Pydantic v2`, `SSE-Starlette`, `HTTPX (HTTP/2)`, `BeautifulSoup4`, `lxml`, `Fernet` + HMAC-SHA256, `slowapi`, `Prometheus` |
| **Inference & Hybrid RAG** | ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Transformers_%2B_PEFT-5.x-FFD21E?style=flat-square&logo=huggingface&logoColor=000) `Accelerate`, `bitsandbytes` (4-bit NF4), `vLLM 0.27` (`StructuredOutputsParams`), `safetensors`, `jsonschema`, `rank-bm25`, `sentence-transformers`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-reranker-v2-m3` |
| **Training & Utilities** | `Unsloth` (`use_rslora=True`), `TRL 0.24` (`SFTTrainer`, `CPOTrainer` SimPO), `Datasets`, `Ray`, `Playwright`, `PyMuPDF`, `readability-lxml`, `Qwen2-72B-Instruct-FP8` (synthetic teacher) · Standalone ![Rust](https://img.shields.io/badge/Rust-2021-000000?style=flat-square&logo=rust&logoColor=white) crate (`libs/rust-utils`: hashing & validators, not yet linked into runtime) |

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

Open-weights artifacts are hosted at **[`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)**.

- **Primary evaluated baseline:** `unsloth/Qwen2.5-7B-Instruct` paired with Ssense's active-claim deterministic rules (`uF1 = 0.623`, `MCC = 0.447`).
- **Audit adapter (`models/audit-model-final-adapter`):** `rsLoRA r=128, α=128` research preview (strongest on `CONSENT_MECHANICS_VIOLATION`, `0.571` vs. `0.207` base).
- **Dialogue adapter (`models/chatbot-model-final-adapter`):** `rsLoRA r=64, α=16` for grounded audit explanations *(citizen-QA evaluation pending)*.

---

## Repository Layout

```text
ssense/
├── apps/
│   ├── extension/               # Manifest V3 Chrome extension (React, TypeScript, Vite)
│   └── slm-server/              # FastAPI server, router, RAG, deterministic rules, tests
├── libs/
│   ├── contracts/schemas/       # V₂₆ JSON schemas & 143-entry dpdp_act_tree.json
│   └── rust-utils/              # Standalone Rust hashing & validator crate
├── ml/                          # Data Forge, rsLoRA/SimPO training, adapter cards
├── eval/                        # Saved eval logs, policies, manifests & silver labels
├── scripts/                     # Stats reproducer, evaluators & figure generators
├── docs/                        # Architecture, benchmarks, figures & user guides
└── CITATION.cff                 # Machine-readable citation metadata
```

**Documentation:** [`Architecture`](docs/ARCHITECTURE.md) &bull; [`Benchmarks`](docs/BENCHMARKS.md) &bull; [`Security`](docs/SECURITY.md) &bull; [`All Docs`](docs/README.md)

---

## Authors

| Author | Affiliation | Role |
| --- | --- | --- |
| **Priyanshu Roy** ([@priyanshu-ogdev](https://github.com/priyanshu-ogdev)) | Dept. of CSE, Institute of Engineering and Management, Kolkata | Architecture, ML Training, Evaluation & Extension |
| **Anubhav Das** ([@Anubhav225](https://github.com/Anubhav225)) | Dept. of CSE, Institute of Engineering and Management, Kolkata | Neuro-Symbolic Evaluation, Pipeline Fixes & Audits |

---

## Citation

Use GitHub's **"Cite this repository"** button in the sidebar (generated from [`CITATION.cff`](CITATION.cff)), or copy the BibTeX entry below:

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

---

## License & Disclaimer

Released under the **[Apache License 2.0](LICENSE)**. Only structured audit JSON and policy fingerprints are cached locally; raw policy text is discarded after analysis. **Ssense is a research prototype and decision-support tool — not legal advice, regulatory certification, or a determination by the Data Protection Board of India or any court.**
