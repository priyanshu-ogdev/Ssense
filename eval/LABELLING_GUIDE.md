# Blind Human Labelling Protocol (DPDP Act 2023)

## Rules for Independent Labellers (A & B)
1. **Do NOT look at any model output, regex output, or the other labeller's file** before finishing all policies.
2. Read the **full text** of each policy in `eval/policies/p001.txt`, `p002.txt`, ... (neutral filenames).
3. Record each policy's source URL and capture date in `eval/policy_sources.csv` (kept separate from `eval/policies/`).
4. Write labels independently in:
   - `eval/labeller_a.json`
   - `eval/labeller_b.json`
5. Format:
   ```json
   {
     "p001.txt": [
       {"type": "NOTICE_INADEQUATE", "quote": "exact verbatim sentence from policy"}
     ],
     "p002.txt": []
   }
   ```
   - `[]` means **no active violation found**.
   - **Doctrine of Affirmative Duty:** only flag active unlawful claims or omitted mandatory fiduciary disclosures — do NOT flag silence on conditional duties (e.g., children's data when no child users are targeted).
6. Once both files are complete, compute inter-annotator agreement BEFORE adjudicating disagreements:
   ```powershell
   python ml/evals/run_real_eval.py agree --server apps/slm-server --first eval/labeller_a.json --second eval/labeller_b.json
   ```
7. Resolve disagreements into `eval/gold.json` **before** running `score`.

## Allowed `violation_type` Values (26 enums from `dpdp_schema.json`)
- `PURPOSE_LIMITATION_VIOLATION`
- `CONSENT_NOT_FREE_OR_SPECIFIC`
- `LEGITIMATE_USES_ABUSE`
- `NOTICE_INADEQUATE`
- `DATA_RETENTION_LIMIT_EXCEEDED`
- `ERASURE_NOTICE_PERIOD_VIOLATION`
- `LOG_RETENTION_MANDATE_VIOLATION`
- `CHILD_CONSENT_VIOLATION`
- `SECURITY_SAFEGUARDS_MISSING`
- `GRIEVANCE_REDRESSAL_INADEQUATE`
- `BREACH_NOTIFICATION_FAILURE`
- `PROCESSOR_ACCOUNTABILITY_VIOLATION`
- `SDF_OBLIGATIONS_MISSING`
- `SDF_DATA_LOCALIZATION_VIOLATION`
- `CROSS_BORDER_TRANSFER_VIOLATION`
- `CONSENT_MANAGER_OBSTRUCTION`
- `LANGUAGE_ACCESSIBILITY`
- `ALGORITHMIC_PROFILING_SDF`
- `RIGHTS_IMPLEMENTATION_VIOLATION`
- `DATA_ACCURACY_COMPLETENESS_VIOLATION`
- `BOARD_COMPLIANCE_VIOLATION`
- `PENALTY_AVOIDANCE`
- `APPEAL_PROCESS_VIOLATION`
- `SCOPE_APPLICATION_EVASION`
- `ILLEGAL_EXEMPTION_CLAIM`
- `CONSENT_MECHANICS_VIOLATION`
