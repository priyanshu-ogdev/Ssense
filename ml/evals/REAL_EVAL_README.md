# Real evaluation of Ssense

Put `run_real_eval.py` in your repo, e.g. `ml/evals/`. Run the commands from the repo root
(PowerShell: keep each command on one line).

## 1. Setup
A Python environment with a CUDA build of PyTorch, plus `transformers peft accelerate jsonschema`.

## 2. Test data
- `eval/policies/*.txt`: one full real policy per file, UTF-8. Record URL and date separately.
  Use neutral file names (`p001.txt`); the file name is shown to the model.
- `eval/gold.json`, written by people who have NOT seen any model output:

      {"p001.txt": [{"type": "NOTICE_INADEQUATE", "quote": "exact sentence"}],
       "p002.txt": []}

  Allowed types: the `violation_type` list in `dpdp_schema.json`. `[]` means compliant.
- Two labellers each write their own file, then:

      python ml/evals/run_real_eval.py agree --server apps/slm-server --first eval/a.json --second eval/b.json

## 3. Smoke test on 2 practice policies first (not from the test set)
    python ml/evals/run_real_eval.py run --server apps/slm-server --policies eval/practice --base ml/models/base/Qwen2.5-7B-Instruct --adapter ml/models/audit-model-final-adapter --variant adapter --out eval/smoke

Open the `.jsonl` and read the raw outputs.

## 4. Test runs
    python ml/evals/run_real_eval.py run --server apps/slm-server --policies eval/policies --base ml/models/base/Qwen2.5-7B-Instruct --variant base --out eval/run1
    python ml/evals/run_real_eval.py run --server apps/slm-server --policies eval/policies --base ml/models/base/Qwen2.5-7B-Instruct --adapter ml/models/audit-model-final-adapter --variant adapter --out eval/run1

Add `--coverage production` to a second adapter run to measure what the deployed default does
(it reads only one section of each policy). If a run stops, repeat the command; it resumes.

## 5. Score
    python ml/evals/run_real_eval.py score --server apps/slm-server --policies eval/policies --gold eval/gold.json --out eval/run1

Conditions reported: rules only, model only, model + rules. Keep the whole `eval/run1` folder.

## What this does not cover
- Differences from the server: no 45-second timeout or fallback report (slow chunks are counted),
  no prompt-injection filter on input, a model output that fails validation counts as no finding.
- A match is on violation type per policy. Quotes and citations are not matched to the gold quote.
- SaulLM, GPT-4o-mini, InLegalBERT, APLiance, judge scores, readability and stress tests are not run.
  Leave them out of the paper unless you run them.
- Training data files are missing, so overlap with training text cannot be checked. State this,
  and use policies that you know were not used to build the training set.
