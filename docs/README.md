# Ssense Documentation Hub

> **Last verified against disk:** `2026-12-29`  
> **Important:** Ssense distinguishes strictly between **current, code-verified documentation** (Sections 1–4) and **historical pre-audit archives** (Section 5). **Never cite metrics** from Section 5 or from `docs/paper/results_data/`.

---

## 1. Start Here

| Document | Purpose | Status |
| --- | --- | --- |
| [README.md](../README.md) | Project overview, quickstart, and repository layout | Verified on disk |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Complete industrial system architecture, 3 Mermaid diagrams, exact verified component counts, dual serving paths (`vLLM` vs. HF 4-bit NF4), security model, and known gaps | Verified (`2026-12-29`) |
| [BENCHMARKS.md](BENCHMARKS.md) | Consolidated verified benchmark showcase (`run1 → run3`, 20-class F1, statistics, grounding, diagnostics, APLiance re-audit) | Current (verified) |
| [PAPER_ATTACHMENT_DESIGN.md](paper/PAPER_ATTACHMENT_DESIGN.md) | Complete Elsevier 6–8 page paper attachment blueprint (5 zero-blank-cell Markdown + LaTeX tables, `RQ1–RQ4`, figures, checklist) | Current (verified) |
| [DPDP_SSENSE_HF_CARD.md](huggingface/DPDP_SSENSE_HF_CARD.md) | Styled Hugging Face Hub model card for `PRiyanshu0-1/DPDP-SSense` (+ [UPLOAD_CHECKLIST.md](huggingface/UPLOAD_CHECKLIST.md)) | Current (verified) |

---

## 2. Verified Evaluation & Audits

All supervised metrics below measure agreement against AI-generated silver-standard labels (`N = 28` valid policies / `728` binary cells; **no human adjudication or Cohen's κ exists yet**). Do not conflate single-chunk `run1`/`run2` with 5-bucket `run3`, or vLLM grammar-constrained serving with the mask-free HF 4-bit NF4 path.

| Document | Scope & Highlights |
| --- | --- |
| [evaluation/section8_stats_verified.md](evaluation/section8_stats_verified.md) | Deterministic Section VIII reproduction (`scripts/reproduce_section8_stats.py`): strict `json.loads()` (`26c`/`20c`), Wilson 95% CIs, Holm-Bonferroni (`k = 10`), cluster-level paired F1 (`N = 28`, 10k bootstrap), 80% power MDE, and patched `statutory_engine_no_m06` |
| [evaluation/industry_report/BENCHMARK_REPORT.md](evaluation/industry_report/BENCHMARK_REPORT.md) | 6-pillar legal-AI benchmark bundle (`run1` → `run2` → `run3`, `Qwen3.5-4B` baseline, manifest SHA-256 verification, VEGA/EQHR, PCVR/SHR/SCR, latency/VRAM) |
| [evaluation/FULL_SYSTEM_AUDIT_REPORT.md](evaluation/FULL_SYSTEM_AUDIT_REPORT.md) | Full-system 5-domain audit & remediation log (`2026-12-28`): quantization, multi-layer wiring, security hardening, Docker config, Fernet/SHA-256 credential migration, schema split, `dpdp_act_tree.json` alignment |
| [evaluation/CODE_VS_PAPER_AUDIT.md](evaluation/CODE_VS_PAPER_AUDIT.md) | Forensic ledger separating deprecated/hardcoded legacy artifacts from frozen `eval/run1/` behaviour and Option A patches |
| [evaluation/LITERATURE_BENCHMARK_MATRIX.md](evaluation/LITERATURE_BENCHMARK_MATRIX.md) | Verified cross-benchmark comparison matrix (APLiance re-audit, Cory et al., C3PA, PrivaCI-Bench, OPP-115, PrivacyGLUE, LegalBench, IL-TUR, SaulLM-7B, Dahl et al.) |
| [evaluation/FINAL_BENCHMARK_SUITE.md](evaluation/FINAL_BENCHMARK_SUITE.md) | Final consolidated benchmark suite tables and methodology checklist |
| [JOURNAL_START_HANDOFF.md](../JOURNAL_START_HANDOFF.md) | Journal submission handoff & open checklist |

### Additional Technical & Research References (Verified on Disk)

- [evaluation/README.md](evaluation/README.md) — Evaluation directory index and harness notes
- [evaluation/REPRODUCIBILITY.md](evaluation/REPRODUCIBILITY.md) — Reproducibility instructions & manifest checks
- [evaluation/REAL_EVAL_RESULTS.md](evaluation/REAL_EVAL_RESULTS.md) — Real policy evaluation notes
- [evaluation/ROOT_CAUSE_DIAGNOSIS.md](evaluation/ROOT_CAUSE_DIAGNOSIS.md) — Root-cause diagnosis of `run1`/`run2` gaps
- [evaluation/RUN1_VS_RUN2_OPTION_A.md](evaluation/RUN1_VS_RUN2_OPTION_A.md) — Option B vs. Option A diff analysis
- [evaluation/ARCHITECTURE_AND_RETRAIN_PLAN.md](evaluation/ARCHITECTURE_AND_RETRAIN_PLAN.md) — Retraining roadmap addressing abstention & routing gaps
- [ssense_dpdp.md](../ssense_dpdp.md) — Current working manuscript draft (cross-check quantitative claims against [section8_stats_verified.md](evaluation/section8_stats_verified.md))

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

---

## 5. Historical / Pre-Audit Archive (**Do Not Cite Metrics**)

> [!CAUTION]
> **DO NOT CITE METRICS FROM THIS SECTION.** These files predate the forensic code-vs-paper audit (`2026-12-28`). Some reflect superseded architectures or draw from quarantined hardcoded scripts documented in [CODE_VS_PAPER_AUDIT.md](evaluation/CODE_VS_PAPER_AUDIT.md) and [DEPRECATED_DO_NOT_CITE.md](paper/results_data/DEPRECATED_DO_NOT_CITE.md). They are retained strictly for historical provenance.

| Archived Path | Reason Quarantined / Superseded |
| --- | --- |
| [paper/ssense_paper.md](paper/ssense_paper.md) | Pre-audit paper draft (superseded; contains unverified legacy claims) |
| [paper/eval_final.md](paper/eval_final.md) | Pre-audit evaluation summary |
| [paper/METHODOLOGY.md](paper/METHODOLOGY.md) | Pre-audit methodology draft |
| [paper/ssense_equations.md](paper/ssense_equations.md) | Legacy equation reference |
| [Evaluation.md](Evaluation.md) | Pre-audit evaluation doc |
| [project_report.md](project_report.md) | Historical project report |
| [verification.md](verification.md) | Pre-audit verification log |
| [reviews/SLM_Server_Review_Round3.md](reviews/SLM_Server_Review_Round3.md) | Historical server code review (Round 3) |
| [reviews/SLM_Server_Review_Round4.md](reviews/SLM_Server_Review_Round4.md) | Historical server code review (Round 4) |
| [paper/results_data/DEPRECATED_DO_NOT_CITE.md](paper/results_data/DEPRECATED_DO_NOT_CITE.md) | Deprecation notice for legacy `results_data/` bundle |
| [paper/results_data/EVALUATION_REPORT.md](paper/results_data/EVALUATION_REPORT.md) | Quarantined legacy report derived from hardcoded scripts |
| [SLM_Server_Architecture.md](SLM_Server_Architecture.md) | Superseded server architecture note (replaced by [ARCHITECTURE.md](ARCHITECTURE.md)) |
| [ssense_paper.md](ssense_paper.md) | Legacy root-copy paper draft |
| [ssense_equations.md](ssense_equations.md) | Legacy root-copy equations |
| [citations.md](citations.md) | Historical citation list |
| [DATA_FORGE_RESEARCH_GROUNDING.md](DATA_FORGE_RESEARCH_GROUNDING.md) | Historical design notes (original `.jsonl` outputs absent from disk) |
| [ML_ARCHITECTURE_RESEARCH_GROUNDING.md](ML_ARCHITECTURE_RESEARCH_GROUNDING.md) | Historical ML design notes |
| [TRAINING_RESEARCH_GROUNDING.md](TRAINING_RESEARCH_GROUNDING.md) | Historical training design notes |
| [PANEL_PRESENTATION_FIGURES.md](PANEL_PRESENTATION_FIGURES.md) | Historical presentation figure notes |
| [UPGRADES_2026_09.md](UPGRADES_2026_09.md) | Historical upgrade log (Sept 2026) |
| [V1_RELEASE_UPGRADE.md](V1_RELEASE_UPGRADE.md) | Historical v1 release upgrade notes |
