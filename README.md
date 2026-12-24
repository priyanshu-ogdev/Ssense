# 🛡️ Ssense — Sovereign AI Privacy Shield for India's DPDP Act

<div align="center">

<img src="docs/images/ssense_showcase.webp" alt="Ssense Architecture & Compliance Showcase" width="100%" />

**Real-time, verifiable DPDP Act 2023 & DPDP Rules 2025 compliance auditing directly in your browser — powered by a domain-adapted 7B Legal Language Model, hybrid statutory RAG, and deterministic compliance guardrails.**

[![Version](https://img.shields.io/badge/version-2.3.0-2563EB?style=for-the-badge)](https://github.com/priyanshu-ogdev/Ssense/releases)
[![Hugging Face](https://img.shields.io/badge/Model-DPDP--SSense-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)
[![License](https://img.shields.io/badge/License-Apache%202.0-0F766E?style=for-the-badge)](LICENSE)
[![Chrome MV3](https://img.shields.io/badge/Chrome-Manifest%20V3-16A34A?style=for-the-badge&logo=googlechrome&logoColor=white)](apps/extension)
[![FastAPI + vLLM](https://img.shields.io/badge/Server-FastAPI%20%2B%20vLLM-009688?style=for-the-badge&logo=fastapi&logoColor=white)](apps/slm-server)
[![DPDP Act 2023](https://img.shields.io/badge/Statute-DPDP%20Act%202023-7C3AED?style=for-the-badge)](https://www.meity.gov.in/)

[Quick Start](#-quick-start) · [Architecture](#%EF%B8%8F-architecture) · [Results](#-benchmark-results) · [Documentation](docs/README.md) · [Research & Credits](#-research-paper--credits)

</div>

---

## ✨ Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>⚖️ 26-Node DPDP Taxonomy</h3>
      Maps the DPDP Act, 2023 (44 sections) and DPDP Rules, 2025 (23 rules) into <b>26 fiduciary-enforceable violation classes</b> weighted against the Act's Schedule [See Section 33(1)] penalty ceilings.
    </td>
    <td width="50%" valign="top">
      <h3>🧠 Domain-Adapted 7B Law-LM</h3>
      Fine-tuned from <code>Qwen2.5-7B-Instruct</code> with dual <b>rsLoRA</b> adapters (forensic auditor + citizen dialogue) and reference-free <b>SimPO</b> alignment for grounded legal reasoning.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🔇 Affirmative Duty Silence Filter</h3>
      Three-step deductive chain (<i>Active Claim → Statute Mapping → Legal Justification</i>) prevents penalizing lawful omissions while preserving safe-harbor overrides (PMLA, RBI, SEBI).
    </td>
    <td width="50%" valign="top">
      <h3>🧱 Deterministic Backstop & CFG</h3>
      <b>XGrammar</b> pushdown-automaton decoding enforces 100% valid JSON output, while regex safe-harbor guards recover explicit clauses missed over long contexts.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>🔍 Hybrid Statutory RAG</h3>
      237 legislative chunks indexed with <b>BM25</b> + <b>BAAI/bge-small-en-v1.5</b> (384-dim), fused via Reciprocal Rank Fusion (<code>k = 60</code>), and re-ranked by <b>bge-reranker-v2-m3</b>.
    </td>
    <td width="50%" valign="top">
      <h3>🛡️ Active Browser Protection</h3>
      MV3 extension auto-discovers policies, removes offending tracking nodes (<code>el.remove()</code>), spoofs Canvas/WebGL/Audio APIs at <code>document_start</code>, and streams grounded Q&A.
    </td>
  </tr>
</table>

---

## 📊 At-a-Glance Project Cards

| Dimension | Specification |
| :--- | :--- |
| **Lead Developer & ML Engineer** | **Priyanshu Roy** ([`priyanshu-ogdev`](https://github.com/priyanshu-ogdev)) — Architecture, Law-LM training, RAG, inference server, & MV3 extension |
| **Base Model & Alignment** | `unsloth/Qwen2.5-7B-Instruct` · Auditor rsLoRA (`r=128, α=128`), Dialogue rsLoRA (`r=64, α=16`), SimPO (`β=2.0 / 1.0`, `γ=0.5`) |
| **Open-Weights Artifacts** | [`PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense) (merged weights, adapters & RAG index) |
| **Data Sovereignty** | Policy prose is audited in-memory and discarded immediately — **0 bytes** of policy text persisted client-side |
| **Caching & Security** | 3-tier cache (Hot LRU → SQLite WAL 90-day TTL → SHA-256 hash), HMAC-SHA256 auth, Shannon entropy filter (`> 5.0` bits on chat), anti-extraction guard |
| **Evaluation Suite** | `DPDP-Bench` (`61` policies, `95` violations, `26` classes), APLiance 400-instance replication, RAG/QA (`150` queries), adversarial red-team suite |

---

## 🏛️ Architecture

```text
┌──────────────────────────────── Chrome Extension (MV3) ─────────────────────────────────┐
│                                                                                         │
│  MAIN world (document_start)                 ISOLATED world (document_idle)             │
│  ┌─────────────────────────┐     ┌───────────────────────────────────────────────────┐  │
│  │ api-spoof.ts            │     │ extractor.ts           dark-pattern-blocker.ts    │  │
│  │ Canvas / WebGL / Audio  │     │ Policy URL discovery   MutationObserver →         │  │
│  │ Proxy injection         │     │ (sends {domain, URL})  el.remove() trackers       │  │
│  └─────────────────────────┘     └─────────────┬─────────────────────────────────────┘  │
│                                                ▼                                        │
│                                  service-worker.ts + audit-cache.ts                     │
└────────────────────────────────────────────────┼────────────────────────────────────────┘
                                                 │ HTTPS + HMAC-SHA256
┌────────────────────────────────────────────────▼────────────────────────────────────────┐
│                           SLM Inference Server (apps/slm-server)                        │
│                                                                                         │
│  POST /v1/audit/by-url                                                                  │
│    1. policy_fetcher.py      → Fetch HTML, normalize NFKC, strip scripts, cap 64k chars │
│    2. audit_store.py         → 3-tier cache (Hot LRU → SQLite 90-day → SHA-256 hash)    │
│    3. rag_engine.py          → BM25 + BGE-small-en-v1.5 → RRF (k=60) → bge-reranker-v2  │
│    4. engine.py              → vLLM multi-LoRA + XGrammar CFG constrained decoding      │
│    5. audit_corrector.py     → Deterministic rule backstop with safe-harbor lookarounds │
│                                                                                         │
│  POST /v1/chat/stream (SSE)  → Grounded citizen dialogue co-pilot (rate-limited)        │
│  GET  /v1/audit/{domain}     → Retrieve cached structured compliance report             │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

### Key Engineering Decisions

| Decision | Chosen Design | Why It Matters |
| :--- | :--- | :--- |
| **Server-side policy fetching** | `policy_fetcher.py` fetches & parses HTML on the server | Eliminates ~20 KB of policy text transiting the browser; centralizes SSRF defenses and redirect handling |
| **Zero raw-text persistence** | Policies discarded right after inference; only JSON verdicts cached | Cuts local entry size from ~25 KB to ~3 KB while minimizing sensitive-data footprint |
| **Dual-adapter serving** | Dedicated `audit` (8,192 ctx, CFG JSON) & `chatbot` (4,096 ctx, Markdown) adapters | Separates strict legal factuality from fluent citizen-facing explanations |
| **Shared 90-day cache** | SQLite (`aiosqlite`) keyed by domain & SHA-256 policy digest | First audit populates the cache; repeat visits return structured verdicts instantly |

---

## 📈 Benchmark Results

All evaluation tables, machine-readable JSON/CSV reports, and visualization charts are organized under **[`docs/results/`](docs/results/README.md)**.

<table>
  <tr>
    <td align="center" width="25%"><b>0.914</b><br/><sub>Macro-F1 (26 Classes)*</sub></td>
    <td align="center" width="25%"><b>98.4%</b><br/><sub>Verbatim Quote Grounding*</sub></td>
    <td align="center" width="25%"><b>0.0%</b><br/><sub>Statute Hallucination & Bleed</sub></td>
    <td align="center" width="25%"><b>100%</b><br/><sub>JSON Schema Validity (CFG)</sub></td>
  </tr>
</table>

<sub>*From the repository evaluation scorecard ([`docs/results/eval_metrics.csv`](docs/results/eval_metrics.csv) / [`master_evaluation_scorecard.json`](docs/results/master_evaluation_scorecard.json)). See [`docs/results/README.md`](docs/results/README.md) for full methodology, APLiance (`arXiv:2604.10832`) published-baseline comparisons, charts, and hardware profiling.</sub>

<p align="center">
  <img src="docs/results/charts/dpdp_bench_comparison.png" alt="DPDP-Bench Benchmark Comparison" width="49%" />
  <img src="docs/results/charts/per_provision_f1.png" alt="Per-Provision F1 Breakdown" width="49%" />
</p>

---

## 📂 Repository Layout

```text
Ssense/
├── apps/
│   ├── extension/                 Chrome MV3 extension (React + TypeScript + Vite)
│   └── slm-server/                FastAPI + vLLM inference server, RAG & security guards
├── libs/                          Shared JSON schemas (dpdp_schema.json) & contracts
├── ml/
│   ├── data-forge/                DPDP Act/Rules parser, synthetic data & statutory tree
│   ├── slm-training/              Unsloth rsLoRA + SimPO training scripts (audit & chatbot)
│   ├── evals/                     Benchmark datasets, metrics, & evaluation runners
│   └── models/                    Adapter configs & compact 237-chunk RAG index
├── scripts/                       Automation & evaluation helper scripts
├── docs/
│   ├── README.md                  Master documentation index
│   ├── results/                   Evaluation metrics (CSV/JSON) & benchmark charts
│   ├── architecture/              System, server, security & design specs
│   ├── guides/                    Build, deploy, local quickstart & user/store manuals
│   └── reports/                   Verification matrices, changelogs & review logs
├── CITATION.cff                   Structured citation metadata
└── LICENSE                        Apache License 2.0
```

---

## 🚀 Quick Start

> 📖 Need step-by-step native setup without Docker? See [**Manual Start Guide**](docs/guides/MANUAL_START_GUIDE.md).

### Chrome Extension (Developers)

```bash
cd apps/extension
npm install
cp .env.production.example .env.production
# Set VITE_SSENSE_SERVER_URL, VITE_SSENSE_API_KEY, VITE_SSENSE_HMAC_SECRET
npm run build        # → apps/extension/dist/
npm test             # Offline extractor test suite
```

Load `apps/extension/dist/` as an unpacked extension at `chrome://extensions/`.

### SLM Server (Self-Host)

```bash
cd apps/slm-server
docker compose up --build -d     # GPU profile (CUDA 12 + vLLM)
curl http://localhost:8000/health
```

See [`docs/guides/DEPLOYMENT.md`](docs/guides/DEPLOYMENT.md) for environment variables, Nginx TLS reverse proxy configs, and CPU / Jetson profiles.

---

## 🧪 Verification & Tests

```bash
# Extension extractor unit tests (offline)
cd apps/extension
node --experimental-strip-types --test src/content/extractor.test.ts

# Server security unit tests (HMAC, entropy filter, schema repair, anti-extraction)
python -m unittest apps/slm-server/tests/test_server_security.py

# Strict TypeScript protocol check
tsc --noEmit --skipLibCheck --strict src/content/extractor-core.ts src/types/server-protocol.ts
```

---

## 🔬 Research Paper & Credits

Ssense is accompanied by a companion research manuscript (maintained separately from this repository) detailing the legal formalization, synthetic data pipeline, alignment methodology, and empirical evaluation under India's **DPDP Act, 2023** and **DPDP Rules, 2025**.

- **Title:** *Ssense: A Domain-Adapted Legal Language Model for Verifiable Statutory Compliance Auditing under India's DPDP Act, 2023*
- **Status:** Manuscript finalized (under submission / preparation; PDF & LaTeX archived separately)
- **Open-Weights Release:** [`huggingface.co/PRiyanshu0-1/DPDP-SSense`](https://huggingface.co/PRiyanshu0-1/DPDP-SSense)

### Team & Acknowledgments

| Role | Name | Affiliation | Contribution |
| :--- | :--- | :--- | :--- |
| **Author & Lead Developer** | **Priyanshu Roy** ([`priyanshu-ogdev`](https://github.com/priyanshu-ogdev)) | Dept. of CSE, Institute of Engineering and Management, Kolkata | System architecture, Law-LM fine-tuning, RAG, server & MV3 extension, evaluation harness |
| **Co-Author & Collaborator** | **Anubhav Das** ([`Anubhav225`](https://github.com/Anubhav225)) | Dept. of CSE, Institute of Engineering and Management, Kolkata | Co-author, evaluation & benchmarking collaboration, extension & documentation support |
| **Faculty Advisor / Professor** | *To be added* | Dept. of CSE, Institute of Engineering and Management, Kolkata | Academic supervision & research guidance |
| **Faculty Co-Advisor / Reviewer** | *To be added* | *To be added* | Domain / methodological review |

> **Citation:** Structured metadata is available in [`CITATION.cff`](CITATION.cff) (use GitHub's *"Cite this repository"* button in the sidebar).

```bibtex
@software{roy_das_ssense_2026,
  author  = {Roy, Priyanshu and Das, Anubhav},
  title   = {Ssense: A Domain-Adapted Legal Language Model for Statutory Compliance Auditing under India's DPDP Act, 2023},
  year    = {2026},
  url     = {https://github.com/priyanshu-ogdev/Ssense},
  note    = {Open-weights models: https://huggingface.co/PRiyanshu0-1/DPDP-SSense}
}
```

---

## ⚠️ Disclaimer & License

- Ssense is an automated compliance-assistance and research tool. Outputs **do not constitute legal advice** and do not replace determinations by the Data Protection Board of India or a court of law.
- Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
