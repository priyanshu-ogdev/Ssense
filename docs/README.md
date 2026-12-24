# Ssense Documentation Index

Welcome to the engineering and evaluation documentation for **Ssense** — a DPDP Act 2023 / Rules 2025 privacy compliance platform combining a Chrome MV3 extension, a FastAPI + vLLM inference server, hybrid statutory RAG, and a fine-tuned 7B Legal Language Model.

> **Note:** Research manuscript drafts, LaTeX sources, PDFs, DOCX files, and bibliography dumps are intentionally kept out of this repository. Only structured evaluation results, charts, and engineering documentation live here.

---

## Directory Map

```text
docs/
├── README.md                          Master documentation index (this file)
├── images/
│   └── ssense_showcase.webp           Hero showcase graphic
├── results/                           Evaluation metrics, JSON/CSV scorecards & charts
│   ├── README.md                      Benchmark summary, provenance & visual gallery
│   ├── eval_metrics.csv               Model comparison table (CSV)
│   ├── master_evaluation_scorecard.json
│   ├── evaluation_results_comprehensive.json
│   ├── apliance_replication_report.json
│   └── charts/                        8 evaluation & hardware profile charts
├── architecture/                      System design, server, security & UI specs
│   ├── ARCHITECTURE.md
│   ├── SLM_Server_Architecture.md
│   ├── SECURITY.md
│   └── DESIGN.md
├── guides/                            Setup, deployment, Windows testbed & user manuals
│   ├── BUILD.md
│   ├── DEPLOYMENT.md
│   ├── MANUAL_START_GUIDE.md
│   ├── TESTING_WINDOWS.md
│   ├── USER_MANUAL.md
│   ├── CHROME_WEB_STORE_MANUAL.md
│   └── CHROME_WEB_STORE_LISTING.md
└── reports/                           Verification matrices, changelogs & review logs
    ├── project_report.md
    ├── verification.md
    ├── UPGRADES_2026_09.md
    ├── V1_RELEASE_UPGRADE.md
    └── reviews/
        ├── SLM_Server_Review_Round3.md
        └── SLM_Server_Review_Round4.md
```

---

## Sections

### 1. Evaluation Results
- [**Results Summary & Chart Gallery**](results/README.md) — `DPDP-Bench` multi-label scorecard, APLiance replication comparison (including verified published `arXiv:2604.10832` baseline metrics), component ablations, readability lift, sectoral breakdown, and edge hardware telemetry.

### 2. Architecture & Security
- [**System Architecture**](architecture/ARCHITECTURE.md) — End-to-end MV3 extension, SLM server, and caching design.
- [**SLM Server Architecture**](architecture/SLM_Server_Architecture.md) — Inference engine, vLLM multi-LoRA serving, VRAM partitioning, and SHA-256 caching.
- [**Security Model**](architecture/SECURITY.md) — HMAC-SHA256 authentication, NFKC normalization, Shannon entropy filtering, and anti-extraction guards.
- [**Design System**](architecture/DESIGN.md) — Visual tokens, palette, and UI/UX guidelines.

### 3. Build, Deployment & Usage Guides
- [**Manual Start Guide**](guides/MANUAL_START_GUIDE.md) — Run natively on bare metal without Docker.
- [**Production Deployment Guide**](guides/DEPLOYMENT.md) — Docker Compose, GPU/CPU/Jetson profiles, Nginx TLS, and Cloudflare tunnels.
- [**Monorepo Build Guide**](guides/BUILD.md) — Building TypeScript, Rust crates, and Python environments.
- [**Windows Testbed Guide**](guides/TESTING_WINDOWS.md) — CUDA drivers and local workstation setup.
- [**User Manual**](guides/USER_MANUAL.md) — Understanding Trust Scores, statutory violations, and the dialogue co-pilot.
- [**Chrome Web Store Manual**](guides/CHROME_WEB_STORE_MANUAL.md) & [**Store Listing**](guides/CHROME_WEB_STORE_LISTING.md) — Packaging and release copy.

### 4. Engineering Reports & Decision Logs
- [**Project Report**](reports/project_report.md) & [**Verification Matrix**](reports/verification.md)
- [**Platform Upgrades (Sep 2026)**](reports/UPGRADES_2026_09.md) & [**v1 → v2.3 Upgrade Notes**](reports/V1_RELEASE_UPGRADE.md)
- [**Review Round 3**](reports/reviews/SLM_Server_Review_Round3.md) & [**Review Round 4**](reports/reviews/SLM_Server_Review_Round4.md)
