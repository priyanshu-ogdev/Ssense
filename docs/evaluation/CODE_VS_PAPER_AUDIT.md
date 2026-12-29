# Code-vs-Paper & Legacy Artifact Audit Ledger

This document prevents accidental reuse of ungrounded placeholder numbers and tracks the exact gap between the **legacy draft** (`ssense_final_paper.md` / `docs/paper/results_data/`), the **frozen Option B server** (`eval/run1/`), and the **Option A bugfix branch**.

## 1. Deprecated / Unverified Artifacts — **DO NOT CITE**

| Artifact | Problem Verified Forensically | Action |
| --- | --- | --- |
| `ml/evals/run_apliance_benchmark.py` | Prints hardcoded comparison numbers (`96.8%`, `72.0%`, CM); random dataset generator is never scored on any model. | Quarantined in Option A patch (`eval_fixer.patch`). Do not cite APLiance comparison without APLiance's dataset. |
| `ml/evals/run_unified_eval.py` | Prints hardcoded `Macro-F1 = 0.914` and baseline rows without running any model. | Quarantined in Option A patch (`eval_fixer.patch`). |
| `docs/paper/results_data/*` | Derived from the hardcoded scripts above (`eval_metrics.csv`, `master_evaluation_scorecard.json`, `apliance_replication_report.json`, `EVALUATION_REPORT.md`). | Marked with [DEPRECATED_DO_NOT_CITE.md](file:///d:/1%29MY%20PROJECTS/ssense/docs/paper/results_data/DEPRECATED_DO_NOT_CITE.md). |
| `scripts/paper_docx_gen/p8.py`–`p10.py` | Hardcoded DOCX table generators (origin of shifted `37.20%` FPR→SHR bug and `98.2%` mismatch). | Do not cite. |
| `ml/evals/holdout_policies/ground_truth.json` | 61 short synthetic snippets (`avg = 365 chars`, built from 35 distinct clauses), not full corporate privacy policies. | Replaced for real evaluation by `eval/policies/p001.txt`–`p030.txt`. |
| Advocate ratings / Judge scores (`κ = 0.884`) | Zero saved human rating sheets or judge transcripts exist on disk. | Omit until real blind human ratings are collected and archived. |
| Training `.jsonl` files | Not present on disk; training/test contamination check cannot be performed. | Disclose explicitly as a limitation. |

## 2. Frozen Option B Server (`eval/run1/`) — Measured Real Behaviour

| Topic | Legacy Draft Claim | Frozen Option B Code Reality | Measured Impact in `eval/run1/` |
| --- | --- | --- | --- |
| Grammar / Schema constraint | `100.0%` pushdown CFG | RTX 3060 HF path applies **no** grammar constraint (vLLM-only) | **`0 / 28`** pre-repair schema valid (`26/29` adapter miss `subtlety_score`; `28/28` base miss `global_legal_reasoning`). |
| Policy coverage | Full policy audit | `hybrid` default: `1` chunk × `2,800` chars | **`13.51%`** mean chars covered; **`15.97%`** (`57/357`) provisional gold items seen. |
| Violation taxonomy in prompt | All 26 types | `_DPDP_VIOLATION_TAXONOMY` listed **8 of 26** types | **`0 TP`** across all 18 unlisted types for *both* `adapter` and `base`. |
| Chunk timeout & failure honesty | Real score returned | `45 s` timeout fabricated `dpdp_trust_score: 75`; empty chunk fabricated `50` | **`30 / 30` (100%)** exceeded `45 s` (`avg 260.0 s` adapter, `185.4 s` base). |
| Rule / SCL layer | Full statutory engine | `audit_corrector.py` has **7 regex patterns** | `rules_only` fired 3× (`2 TP, 1 FP` on `N=28`). |
| Context & output caps | `8,192` context | `max_length=2,048`, `max_new_tokens=384` | `0 / 28` inputs truncated; `1` `base` output truncated mid-JSON. |

## 3. Option A Fixes (Verified in Worktrees — Ready for Merge & `run2`)

- **Server (`server_fixer.patch`, `34/34` unit tests PASS):** 26-type prompt taxonomy; configurable `AUDIT_MAX_TOKENS` & `AUDIT_CHUNK_TIMEOUT_S`; explicit coverage metadata (`chunks_total`, `chunks_audited`, `coverage_complete`, `truncated`); `audit_status` + `None` score on failure (no fake `75`/`50`); string/escape-aware `StopAtClosingBrace` & balanced JSON scanner; `evidence_quote: None` drop; statutory safe-harbor guards (`PMLA/RBI/SEBI/Income Tax/KYC/§17`).
- **Eval suite (`eval_fixer.patch`, `33/33` unit tests PASS):** Fail-closed quarantine on `run_apliance_benchmark.py` and `run_unified_eval.py`; `Rule 23` added to `metrics.py`; `_SUBCLAUSE_PAT` fixes `Section 8(1) (2023)` & `Section 1` vs `10`; Kuhn optimal bipartite matching; `wilson_ucb()` & exact `mcnemar_test()`; local-path `FileNotFoundError` fix.

## 4. Pre-Submission Checklist for the Journal

- [ ] **Tell guide / co-authors** that prior draft headline metrics (`0.914`, `96.8%`, `κ=0.884`) came from hardcoded scripts and are being replaced with real measured outputs.
- [ ] **Human label adjudication:** Have 1–2 human legal reviewers inspect and adjudicate [draft_labels_merged.json](file:///d:/1%29MY%20PROJECTS/ssense/eval/ai_draft_labels/draft_labels_merged.json) (prioritizing all `148` `needs_human_review: true` items) and save blind adjudicated labels to `eval/gold.json`.
- [ ] **Corpus cleanup (for Option A `run2`):** Re-scrape full privacy policy bodies for `p008.txt` (Groww) and `p010.txt` (smallcase) — do **not** overwrite `eval/run1/` inputs.
- [ ] **Merge Option A patches** onto a clean branch (`fix/option-a-server-eval`), re-run server & eval tests (including `fastapi`/`httpx` suites).
- [ ] **Run Option A multi-chunk 26-type evaluation (`eval/run2_option_a/`)** on the same hardware/clean corpus (`N=30` real policies) to measure the real gain from removing the `13.5%` coverage cap and `8`-type prompt bottleneck.
- [ ] **Fill author details & declarations:** Complete all `TODO`s in `eswa_submission/title_page.md` (authors, affiliations, funding, CRediT, competing interests, AI declaration).
