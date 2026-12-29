# Human Annotation & Review Packet (`eval/labeller_a.json`, `eval/labeller_b.json`)

> **Why this must be completed by real human reviewers:** Peer-reviewed journals require honest provenance for human-annotated ground truth and inter-annotator agreement (Cohen's $\kappa$). AI-generated labels **must not** be entered into `eval/labeller_a.json` or `eval/labeller_b.json` or disguised as human annotations.

## Quick Workflow (2 Independent Human Labellers)

1. **Stay blind to model outputs:** Do **not** open `eval/run1/`, `eval/smoke/`, or any `eval/run2*/` JSONL before finishing your annotations.
2. **Read the guidelines & schema:**
   - [LABELLING_GUIDE.md](file:///d:/1%29MY%20PROJECTS/ssense/eval/LABELLING_GUIDE.md) (Doctrine of Affirmative Duty, statutory safe harbors, conditional duties)
   - [dpdp_schema.json](file:///d:/1%29MY%20PROJECTS/ssense/libs/contracts/schemas/dpdp_schema.json) (exact 26 allowed `violation_type` enums)
3. **Annotate each policy independently** (`p001.txt`–`p030.txt` in `eval/policies_v2/` once `p008` Groww and `p010` smallcase are re-scraped; or `p001–p030` excluding `p008`/`p010` for `eval/run1/`):
   - Reviewer 1 writes **`eval/labeller_a.json`**
   - Reviewer 2 writes **`eval/labeller_b.json`**
   - Format per file:
     ```json
     {
       "p001.txt": [
         {"type": "CONSENT_NOT_FREE_OR_SPECIFIC", "quote": "exact verbatim quote copied from policy"}
       ],
       "p002.txt": []
     }
     ```
   - *(Optional triage aid, **not** blind:)* If only one reviewer is available or you are doing assisted adjudication instead of blind dual labelling, you may review [draft_labels_merged.json](file:///d:/1%29MY%20PROJECTS/ssense/eval/ai_draft_labels/draft_labels_merged.json) starting with the `148` items marked `needs_human_review: true` — and **disclose in the paper** that human review was AI-assisted (single reviewer, no blind Cohen's $\kappa$).
4. **Compute real inter-annotator agreement:**
   ```powershell
   & "d:\1)MY PROJECTS\ssense\.venv-eval\Scripts\python.exe" ml/evals/run_real_eval.py agree `
     --server apps/slm-server `
     --first eval/labeller_a.json `
     --second eval/labeller_b.json
   ```
5. **Resolve disagreements** (before checking model outputs) and save the adjudicated file as `eval/gold.json`.
6. **Re-score saved real GPU logs:**
   ```powershell
   & "d:\1)MY PROJECTS\ssense\.venv-eval\Scripts\python.exe" scripts/build_eval_summary.py
   & "d:\1)MY PROJECTS\ssense\.venv-eval\Scripts\python.exe" scripts/mcnemar_and_timing.py --gold eval/gold.json
   ```
