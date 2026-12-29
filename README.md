<div align="center">

# 🛡️ Ssense — Offline Neuro-Symbolic DPDP Act Compliance Auditor

**Sovereign, on-device auditing of privacy policies under India's Digital Personal Data Protection (DPDP) Act, 2023 and DPDP Rules, 2025 — running locally on a single 12 GB consumer GPU with zero cloud egress.**

[![Version](https://img.shields.io/badge/version-1.0.0-2563eb.svg)](apps/extension/public/manifest.json)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-PRiyanshu0--1%2FDPDP--SSense-ffcc00.svg?logo=huggingface&logoColor=000)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![Python & FastAPI](https://img.shields.io/badge/Server-Python%20%7C%20FastAPI-009688.svg?logo=fastapi&logoColor=white)](apps/slm-server/main.py)
[![Manifest V3](https://img.shields.io/badge/Chrome%20Extension-Manifest%20V3-2ea043.svg?logo=googlechrome&logoColor=white)](apps/extension/public/manifest.json)
[![DPDP Act 2023 + Rules 2025](https://img.shields.io/badge/Statute-DPDP%20Act%202023%20%2B%20Rules%202025-6f42c1.svg)](libs/contracts/schemas/dpdp_act_tree.json)
[![Edge Inference](https://img.shields.io/badge/Cloud%20Egress-0%20B%20(RTX%203060%2012%20GB)-0f172a.svg)](docs/BENCHMARKS.md)

[Evaluation Showcase](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Quick Start](#-quick-start) · [Hugging Face Release](#-hugging-face-model-release) · [Documentation Index](#-documentation-index)

</div>

---

## What Ssense Is

**Ssense** is an **offline neuro-symbolic compliance auditing platform and open research prototype** built around India's **Digital Personal Data Protection (DPDP) Act, 2023** and **DPDP Rules, 2025**. It pairs a Manifest V3 Chrome extension and a FastAPI inference server with a deterministic statutory verification layer so privacy policies are analyzed locally on consumer hardware (`0 B` cloud egress) rather than uploaded to third-party APIs.

> [!WARNING]
> **Scientific Transparency & Model Status**
>
> All reported benchmark metrics are computed deterministically from saved GPU inference logs (`eval/`) under **strict `json.loads()`** parsing against **archived AI-generated silver-standard reference labels** (`eval/ai_draft_labels/`, **no human adjudication or Cohen's κ**; `0` clean compliant policies in the evaluated corpus; original `.jsonl` training files unavailable on disk).
>
> - **Key negative finding (`base > adapter`):** Under both single-chunk (`0.287` vs. `0.053` Micro-F1) and 5-bucket RAG evaluation (`0.568` vs. `0.359`), unadapted `Qwen/Qwen2.5-7B-Instruct` (`base`) **outperforms** the synthetic rsLoRA + SimPO `adapter` (cluster per-policy `ΔF1 = +0.217`, Wilcoxon `p = 8.6 × 10⁻⁵`; cell-level Holm-adjusted McNemar `p_holm = 0.229`). The deficit traces to memorized compliant boilerplate (`40.7%` of buckets), missing tail schema keys (`41.8%` of raw violations), and a training-prompt mismatch.
> - **Cross-model trade-offs:** `Qwen/Qwen3.5-4B` (`--no-think`, `4.4 GB` VRAM) trails `base` on Micro-F1 (`0.493` vs. `0.568`, uniform half-up rounding from `0.4925`) but **leads on Macro-F1 (`0.385` vs. `0.350`), verbatim quote grounding (`VEGA` `98.9%` vs. `92.6%`), and gold-section match (`81.9%` vs. `44.4%`)**.
> - **Deterministic guardrails transfer:** Adding active-claim rules (`scl_regex` + `statutory_engine` excluding silence rule `DPDP-M06`) yields statistically significant Micro-F1 gains on **all three** evaluated models (`p_holm ≤ 0.0188`).
> - **Reference dummies:** Always interpret accuracy and F1 alongside the **all-negative floor** (`uF1 = 0.000`, `Acc = 0.648`) and the **in-sample test-prior oracle dummy** (`uF1 = 0.758`, `Acc = 0.841`, `MCC = 0.643`). Ssense is **decision support, not legal advice**.

---

## Key Capabilities

- **26-Node Statutory Taxonomy (`V₂₆`)** — Structured JSON violation schema (`libs/contracts/schemas/dpdp_slm_output_schema.json` + API envelope `dpdp_audit_envelope_schema.json`) mapped to severity tiers aligned with the Act's Schedule.
- **143-Entry Act & Rules 1–23 Tree** — `libs/contracts/schemas/dpdp_act_tree.json` grounds retrieval across DPDP Act Sections `1–44` and DPDP Rules `1–23` with natural sorting and bucket-starvation fixes.
- **5-Bucket Semantic Policy Routing** — `apps/slm-server/clause_router.py` partitions long privacy policies into focused statutory buckets (`54.3%` unique micro / `68.8%` mean union coverage), lifting the oracle quote-coverage ceiling from `19.1%` (single-chunk) to `75.0%`.
- **Affirmative Duty Silence Filter** — Suppresses spurious omission findings when conditional statutory duties are simply unmentioned, preserving verbatim-quote checks (`_is_fabricated_silence_quote()`).
- **Deterministic Active-Claim Backstop (`V_SLM ∪ V_rule`)** — Combines `scl_regex` (`audit_corrector.py`) and `statutory_engine.py` (with post-hoc silence rule `DPDP-M06` excluded) for high-precision, zero-cost verification (`32/0` TP/FP, `P = 1.000 [0.893, 1.000]` patched on both `N = 28` and `N = 27`).
- **Dual-Mode Inference Path** — Runs **4-bit NF4 Hugging Face inference** locally on a single RTX 3060 12 GB GPU (`engine.py`; **no grammar mask** on the evaluated HF path — raw JSON/schema validation runs directly) and supports **vLLM serving** (with XGrammar constrained decoding available on the vLLM path only).
- **Manifest V3 Extension & Citizen Co-Pilot** — Automatically discovers policy URLs, displays tiered DPDP findings and Trust Scores, logs portfolio history, and answers policy-grounded questions via the Co-Pilot sidepanel (`apps/extension/`).
- **Endpoint & Fetch Hardening** — HMAC-SHA256 request signing (sliding timestamp + nonce replay check), private/metadata IP SSRF blocking, `64,000`-char / `8 MB` fetch caps, NFKC normalization, and Shannon entropy prompt screening (`security.py`, `policy_fetcher.py`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph Ext["Chrome Extension (Manifest V3 — apps/extension)"]
        DOM["Content Scripts<br/>Policy URL Discovery · Tracker Removal"]
        UI["Popup · Co-Pilot Sidepanel · Options"]
        SW["service-worker.ts<br/>HMAC-SHA256 Signed Requests"]
    end

    subgraph Server["Local FastAPI Server (apps/slm-server/main.py — 0 B Cloud Egress)"]
        SEC["security.py<br/>HMAC · Nonce · SSRF · Entropy H(x) > 5.0<br/>Schema Validation & Repair"]
        FETCH["policy_fetcher.py<br/>httpx + lxml · SHA-256 Hash<br/>64k-char / 8 MB Cap (raw text discarded)"]
        CACHE["audit_store.py<br/>SQLite WAL Cache (90-day TTL)<br/>+ Pre-computed Co-Pilot Context"]
        ROUTE["clause_router.py<br/>clean_policy_prose() · 5-Bucket Router<br/>Affirmative Duty Silence Filter"]
        RAG["rag_engine.py<br/>BM25 + bge-small-en-v1.5 + RRF (k=60)<br/>bge-reranker-v2-m3 · 143-Entry Act Tree"]
        LLM["engine.py<br/>HF 4-bit NF4 (RTX 3060, no grammar mask)<br/>or vLLM Serving Path (XGrammar)"]
        DET["Deterministic Backstop<br/>audit_corrector.py (scl_regex)<br/>+ statutory_engine.py (active rules)"]
    end

    DOM --> SW
    UI --> SW
    SW -->|"POST /v1/audit/by-url<br/>POST /v1/chat/stream"| SEC
    SEC --> CACHE
    CACHE -->|"cache miss"| FETCH --> ROUTE
    ROUTE --> RAG --> LLM
    LLM --> DET --> SEC
    FETCH --> DET
    SEC --> CACHE
```

---

## Verified Evaluation Snapshot (`N = 28`, Strict `json.loads()`)

All headline metrics below use **uniform half-up 3-decimal rounding** from `docs/evaluation/section8_stats_verified.json` (generated by `scripts/reproduce_section8_stats.py`) on `28` valid Indian consumer privacy policies (`728` binary decisions, `20/26` classes present, AI-generated silver-standard labels). Full tables, `run1 → run2 → run3` progression, per-class F1, CIs, power analysis, and APLiance context are in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

| System / Condition | TP / FP / FN | Precision | Recall | Micro-F1 | Macro-F1 (20c) | BalAcc (26c / 20c) | MCC (26c / 20c) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| All-negative dummy (floor) | `0 / 0 / 256` | `0.000` | `0.000` | `0.000` | `0.000` | `0.500 / 0.500` | `0.000 / 0.000` | `Acc = 0.648` (26c) |
| `scl_regex` (patched) | `10 / 0 / 246` | `1.000` | `0.039` | `0.075` | `0.040` | `0.520 / 0.520` | `0.160 / 0.147` | P CI `[0.722, 1.000]` |
| `SE_no_m06` (patched) | `32 / 0 / 224` | `1.000` | `0.125` | `0.222` | `0.129` | `0.563 / 0.563` | `0.291 / 0.268` | Frozen: `30/2`, `P=0.938`, `MCC=0.263` |
| `adapter_raw` (5-bucket) | `63 / 32 / 193` | `0.663` | `0.246` | `0.359` | `0.245` | `0.589 / 0.570` | `0.253 / 0.187` | `40.7%` boilerplate buckets |
| `adapter + NS` *(patched)* | `89 / 32 / 167` | `0.736` | `0.348` | `0.472` | `0.309` | `0.640 / 0.621` | `0.359 / 0.293` | Frozen `uF1=0.467`; `p_holm=8.05e-6` |
| `Qwen3.5-4B` (`--no-think`) | `99 / 47 / 157` | `0.678` | `0.387` | `0.493` | `0.385` | `0.644 / 0.618` | `0.342 / 0.268` | `VEGA 98.9%`; gold sec. `81.9%` |
| `Qwen3.5-4B + NS` *(patched)* | `115 / 47 / 141` | `0.710` | `0.449` | `0.550` | `0.419` | `0.675 / 0.649` | `0.401 / 0.328` | Frozen `uF1=0.544`; `p_holm=0.0188` |
| `base_raw` (`Qwen2.5-7B`) | `129 / 69 / 127` | `0.652` | `0.504` | `0.568` | `0.350` | `0.679 / 0.639` | `0.384 / 0.289` | `VEGA 92.6%`; `89.8 s/policy` |
| **`base + NS` *(patched)*** | `147 / 69 / 109` | **`0.681`** | **`0.574`** | **`0.623`** | `0.393` | **`0.714 / 0.674`** | **`0.447 / 0.355`** | Frozen `uF1=0.617`; `p_holm=2.75e-4` |
| `dual + NS*` *(exploratory)* | `165 / 85 / 91` | `0.660` | `0.645` | `0.652` | `0.441` | `0.732 / 0.683` | `0.467 / 0.366` | Frozen `uF1=0.650`; **n.s.** vs. `base+NS` (`p_holm=1.000`) |
| In-sample oracle dummy | `182 / 42 / 74` | `0.813` | `0.711` | `0.758` | — | `0.811 / 0.786` | `0.643 / 0.582` | Uses test-set priors (`Acc=0.841`) |

<p align="center">
  <img src="docs/paper/figures_verified/fig4_model_benchmark_comparison.png" width="49%" alt="Multi-layer benchmark comparison and structural reliability" />
  <img src="docs/paper/figures_verified/fig6_edge_latency_profile.png" width="49%" alt="RTX 3060 12 GB edge latency profile" />
</p>

<p align="center">
  <img src="docs/paper/figures_verified/fig8_extension_interface.png" width="49%" alt="Manifest V3 extension interface (demo account, PII masked)" />
  <img src="docs/paper/figures_verified/fig9_dashboard_and_pipeline.png" width="49%" alt="Portfolio dashboard and verified six-stage execution pipeline" />
</p>

> *UI screenshots (`fig8`, `fig9`) show an illustrative demonstration session with a masked neutral demo account; displayed UI trust scores are not part of the `eval/run1`–`run3` empirical benchmarks.*

---

## Repository Layout

```text
ssense/
├── apps/
│   ├── extension/                 # Manifest V3 Chrome extension (TypeScript, React, Vite)
│   └── slm-server/                # FastAPI inference & guardrail server
│       ├── main.py                # Endpoints (/v1/audit/by-url, /v1/chat/stream, /health)
│       ├── clause_router.py       # 5-bucket semantic policy router & Silence Filter
│       ├── rag_engine.py          # Hybrid BM25 + BGE + RRF + Cross-Encoder reranker
│       ├── engine.py              # HF 4-bit NF4 local engine & vLLM serving wrapper
│       ├── audit_corrector.py     # scl_regex backstop & quote checks
│       ├── statutory_engine.py    # Deterministic statutory rule engine
│       ├── audit_store.py         # SQLite WAL audit cache (no raw policy text stored)
│       ├── policy_fetcher.py      # Hardened HTTP policy fetcher & HTML parser
│       ├── security.py            # HMAC-SHA256, SSRF, entropy filter, schema repair
│       └── tests/                 # Unit tests (core routing/rules/pipeline: 69/69)
├── libs/contracts/schemas/        # V₂₆ SLM/envelope schemas & 143-entry dpdp_act_tree.json
├── ml/                            # Data Forge prompts, training configs & eval metrics
├── eval/                          # Frozen GPU logs, manifests, policies & AI silver labels
├── scripts/                       # Deterministic stats, multi-layer eval & figure generators
├── docs/                          # Technical documentation, BENCHMARKS.md & paper figures
├── ssense_dpdp.md                 # Primary journal manuscript source
└── JOURNAL_START_HANDOFF.md       # Ground-truth changelog & submission handoff
```

---

## 🤗 Hugging Face Model Release

Open-weights artifacts are hosted at **[`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)**.

- **Important note before deploying:** Because our controlled evaluation shows unadapted `Qwen/Qwen2.5-7B-Instruct` outperforming the current `audit-model-final-adapter` checkpoint on recall and Micro-F1 (see [Benchmarks](docs/BENCHMARKS.md)), pair any local deployment with the **active-claim deterministic guardrails** (`scl_regex` + `statutory_engine` without `DPDP-M06`) and treat `base` + active NS as the primary evaluated baseline.
- Review the [`eval/`](eval/) transparency disclosures and [`JOURNAL_START_HANDOFF.md`](JOURNAL_START_HANDOFF.md) before downstream use.

---

## Quick Start

### 1. Reproduce Verified Benchmark Statistics (CPU-Only, Pure Python Stdlib)

No GPU, API keys, or external packages are required to verify the Section VIII headline numbers directly from the archived logs:

```bash
python scripts/reproduce_section8_stats.py
```

Outputs `docs/evaluation/section8_stats_verified.json` and `docs/evaluation/section8_stats_verified.md`.

### 2. Run Core Unit Tests (`69/69` verified passing)

```bash
python -m pytest apps/slm-server/tests/test_clause_router.py \
                 apps/slm-server/tests/test_statutory_engine.py \
                 apps/slm-server/tests/test_inference_pipeline_fixes.py
```

### 3. Start the SLM Server (Docker Compose)

```bash
cd apps/slm-server
cp .env.example .env   # Configure HMAC secret & profile settings (never commit .env)

# Pick one hardware profile:
docker compose --profile gpu up -d      # Discrete NVIDIA GPU (e.g., RTX 3060 12 GB)
# docker compose --profile cpu up -d    # CPU-only fallback
# docker compose --profile jetson up -d # ARM64 edge device
```

Verify the server is live:

```bash
curl -f http://127.0.0.1:8000/health
```

### 4. Run the SLM Server Locally (Without Docker)

```bash
cd apps/slm-server
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --host 127.0.0.1 --port 8000
```

See [`docs/MANUAL_START_GUIDE.md`](docs/MANUAL_START_GUIDE.md) and [`docs/TESTING_WINDOWS.md`](docs/TESTING_WINDOWS.md) for platform-specific setup notes.

### 5. Build & Load the Chrome Extension (Manifest V3)

```bash
cd apps/extension
npm install
npm run build
```

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select `apps/extension/dist`.
3. Configure the local server endpoint in the extension **Options** panel.

---

## Documentation Index

| Document | Description |
|---|---|
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Complete verified benchmark showcase (`run1 → run3`, 20-class F1, statistics, grounding, diagnostics, APLiance re-audit, repro commands) |
| [`docs/README.md`](docs/README.md) | Master technical documentation map |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System architecture & design history |
| [`docs/SLM_Server_Architecture.md`](docs/SLM_Server_Architecture.md) | Inference serving engine, caching & backend layout |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Threat model, HMAC signing, SSRF & prompt-injection defenses |
| [`docs/evaluation/section8_stats_verified.md`](docs/evaluation/section8_stats_verified.md) | Deterministically verified Section VIII statistics summary |
| [`docs/evaluation/industry_report/BENCHMARK_REPORT.md`](docs/evaluation/industry_report/BENCHMARK_REPORT.md) | Regenerated multi-pillar benchmark report & SHA-256 manifest checks |
| [`docs/huggingface/DPDP_SSENSE_HF_CARD.md`](docs/huggingface/DPDP_SSENSE_HF_CARD.md) | Hugging Face model card for [`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense) |
| [`docs/huggingface/UPLOAD_CHECKLIST.md`](docs/huggingface/UPLOAD_CHECKLIST.md) | Step-by-step Hugging Face upload & verification checklist |
| [`docs/paper/PAPER_ATTACHMENT_DESIGN.md`](docs/paper/PAPER_ATTACHMENT_DESIGN.md) | Complete Elsevier research-paper attachment blueprint (5 zero-blank-cell Markdown + LaTeX tables, `RQ1–RQ4`, figure map) |
| [`ssense_dpdp.md`](ssense_dpdp.md) | Full journal manuscript source (Tables I–XXIII, Figs. 1–10) |
| [`JOURNAL_START_HANDOFF.md`](JOURNAL_START_HANDOFF.md) | Ground-truth changelog, audit fixes & remaining submission checklist |

---

## Citation

If you use Ssense, its DPDP taxonomy/rule engine, or its reproducible evaluation harness in research, please cite the manuscript:

```bibtex
@misc{ssense_dpdp_2026,
  title  = {Ssense: A Neuro-Symbolic Framework and Empirical Analysis of Domain Adaptation for DPDP Act Compliance Auditing},
  year   = {2026},
  url    = {https://huggingface.co/PRiyanshu0-1/DPDP-SSense},
  note   = {Software, statutory schemas, and reproducible evaluation logs (Apache-2.0)}
}
```

---

## License & Disclaimer

- **License:** Released under the [Apache License 2.0](LICENSE).
- **Privacy Guarantee:** Only structured audit JSON and SHA-256 policy fingerprints are cached locally in `audit_store.py`; raw privacy policy text is discarded after inference. Local 4-bit inference incurs `0 B` cloud egress.
- **Disclaimer:** Ssense is an automated compliance decision-support tool and research prototype. It does **not** constitute legal advice, a formal compliance certification, or a determination by the Data Protection Board of India or any court.
