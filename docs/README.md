# Ssense Documentation Hub

> **Last verified against disk:** `2026-12-30`  
> **Note:** Pre-audit paper drafts, deprecated hardcoded scripts, and superseded reviews have been removed from the repository and archived offline outside Git. Only verified engineering docs, reproducible evaluation reports, and publication-grade figures (`docs/figures/`) remain here.

---

## 1. Start Here

| Document | Purpose | Status |
| --- | --- | --- |
| [README.md](../README.md) | Project overview, verified results snapshot, quickstart, and repository layout | Verified on disk |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture, Mermaid diagrams, component inventory, dual serving paths (`vLLM` vs. HF 4-bit NF4), security model, and known gaps | Verified |
| [BENCHMARKS.md](BENCHMARKS.md) | Consolidated verified benchmark showcase (`run1 → run3`, 20-class F1, statistics, grounding, diagnostics, APLiance re-audit) | Verified (`N = 28`) |
| [figures/](figures/) | Verified PNG + SVG architecture, benchmark, latency, and PII-masked UI figures (`fig1`–`fig10`) | Verified |
| [DPDP_SSENSE_HF_CARD.md](huggingface/DPDP_SSENSE_HF_CARD.md) | Styled Hugging Face Hub model card for `PRiyanshu0-1/DPDP-SSense` (+ [UPLOAD_CHECKLIST.md](huggingface/UPLOAD_CHECKLIST.md)) | Verified |
| [CITATION.cff](../CITATION.cff) | Machine-readable software citation metadata | Verified |

---

## 2. Verified Evaluation & Audits

All supervised metrics below measure agreement against AI-generated silver-standard labels (`N = 28` valid policies / `728` binary cells; **no human adjudication or Cohen's κ exists yet**). Do not conflate single-chunk `run1`/`run2` with 5-bucket `run3`, or vLLM grammar-constrained serving with the unmasked HF 4-bit NF4 evaluation path.

| Document | Scope & Highlights |
| --- | --- |
| [evaluation/section8_stats_verified.md](evaluation/section8_stats_verified.md) | Deterministic statistical reproduction (`scripts/reproduce_section8_stats.py`): strict `json.loads()` (`26c`/`20c`), Wilson 95% CIs, Holm-Bonferroni (`k = 10`), cluster-level paired F1 (`N = 28`, 10k bootstrap), 80% power MDE, and patched `statutory_engine_no_m06` |
| [evaluation/industry_report/BENCHMARK_REPORT.md](evaluation/industry_report/BENCHMARK_REPORT.md) | 6-pillar legal-AI benchmark bundle (`run1` → `run2` → `run3`, `Qwen3.5-4B` baseline, manifest SHA-256 verification, VEGA/EQHR, PCVR/SHR/SCR, latency/VRAM) |
| [evaluation/FULL_SYSTEM_AUDIT_REPORT.md](evaluation/FULL_SYSTEM_AUDIT_REPORT.md) | Full-system 5-domain audit & remediation log (`2026-12-28`): quantization, multi-layer wiring, security hardening, Docker config, credential migration, schema split, `dpdp_act_tree.json` alignment |
| [evaluation/CODE_VS_PAPER_AUDIT.md](evaluation/CODE_VS_PAPER_AUDIT.md) | Forensic ledger separating deprecated/hardcoded legacy artifacts from frozen `eval/run1/` behaviour and Option A patches |
| [evaluation/LITERATURE_BENCHMARK_MATRIX.md](evaluation/LITERATURE_BENCHMARK_MATRIX.md) | Verified cross-benchmark comparison matrix (APLiance re-audit, Cory et al., C3PA, PrivaCI-Bench, OPP-115, PrivacyGLUE, LegalBench, IL-TUR, SaulLM-7B, Dahl et al.) |
| [evaluation/FINAL_BENCHMARK_SUITE.md](evaluation/FINAL_BENCHMARK_SUITE.md) | Final consolidated benchmark suite tables and methodology checklist |

### Additional Evaluation Notes

- [evaluation/README.md](evaluation/README.md) — Evaluation directory index and harness notes
- [evaluation/REPRODUCIBILITY.md](evaluation/REPRODUCIBILITY.md) — Reproducibility instructions & manifest checks
- [evaluation/REAL_EVAL_RESULTS.md](evaluation/REAL_EVAL_RESULTS.md) — Real policy evaluation notes
- [evaluation/ROOT_CAUSE_DIAGNOSIS.md](evaluation/ROOT_CAUSE_DIAGNOSIS.md) — Root-cause diagnosis of `run1`/`run2` gaps
- [evaluation/RUN1_VS_RUN2_OPTION_A.md](evaluation/RUN1_VS_RUN2_OPTION_A.md) — Option B vs. Option A diff analysis
- [evaluation/ARCHITECTURE_AND_RETRAIN_PLAN.md](evaluation/ARCHITECTURE_AND_RETRAIN_PLAN.md) — Retraining roadmap addressing abstention & routing gaps

---

## 3. Deployment, Build & Security

| Document | Purpose |
| --- | --- |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Server & Docker deployment profiles (`gpu`, `jetson`, `cpu`), Nginx TLS proxy, and environment variables |
| [BUILD.md](BUILD.md) | Build instructions for extension and server artifacts |
| [MANUAL_START_GUIDE.md](MANUAL_START_GUIDE.md) | Step-by-step manual startup guide |
| [TESTING_WINDOWS.md](TESTING_WINDOWS.md) | Windows-specific testing & verification guide |
| [SECURITY.md](SECURITY.md) | Security policy, threat model, HMAC-SHA256, SSRF controls, and vulnerability reporting |
| [DESIGN.md](DESIGN.md) | Visual & UX design specification |

---

## 4. Browser Extension & User Guides

| Document | Purpose |
| --- | --- |
| [USER_MANUAL.md](USER_MANUAL.md) | End-user guide for auditing policies and using citizen chat |
| [CHROME_WEB_STORE_MANUAL.md](CHROME_WEB_STORE_MANUAL.md) | Chrome Web Store packaging and submission manual |
| [CHROME_WEB_STORE_LISTING.md](CHROME_WEB_STORE_LISTING.md) | Store listing copy, permissions justification, and privacy disclosures |
