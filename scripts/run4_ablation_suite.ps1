# Ssense Run 4 — Principled Zero-Retraining Ablation Suite (RTX 3060 12 GB)
# Uses fixed clause_router.py (zero RAG starvation, contact-block preservation, verbatim silence fix),
# fixed statutory_engine.py (M04/M05/R12 updates), and rsLoRA-safe --lora-scale multiplier.
# Run from repo root: powershell -ExecutionPolicy Bypass -File scripts\run4_ablation_suite.ps1

$ErrorActionPreference = "Stop"
$PY = ".\.venv-eval\Scripts\python.exe"
$BASE = "ml/models/base/Qwen2.5-7B-Instruct"
$ADAP = "ml/models/audit-model-final-adapter"
$POL = "eval/policies_v2_n27"
$OUT = "eval/run4_fixed_pipeline"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

Write-Host "`n=== [1/6] Base Qwen2.5-7B-Instruct (Fixed RAG + Scrubber, 4bit, 6000 chars/bucket) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --variant base --quant 4bit --prompt-mode bucket --max-chars-per-bucket 6000 --max-new-tokens 1024 --max-length 4096 --out $OUT

Write-Host "`n=== [2/6] Adapter (scale=1.0, Fixed RAG + Scrubber, bucket prompt) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --adapter $ADAP --variant adapter --quant 4bit --lora-scale 1.0 --prompt-mode bucket --max-chars-per-bucket 6000 --max-new-tokens 1024 --max-length 4096 --out $OUT

Write-Host "`n=== [3/6] Adapter (scale=0.5, rsLoRA-safe interpolation) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --adapter $ADAP --variant adapter --quant 4bit --lora-scale 0.5 --prompt-mode bucket --max-chars-per-bucket 6000 --max-new-tokens 1024 --max-length 4096 --out $OUT

Write-Host "`n=== [4/6] Adapter (scale=0.25, rsLoRA-safe interpolation) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --adapter $ADAP --variant adapter --quant 4bit --lora-scale 0.25 --prompt-mode bucket --max-chars-per-bucket 6000 --max-new-tokens 1024 --max-length 4096 --out $OUT

Write-Host "`n=== [5/6] Adapter (scale=1.0, compact training-matched prompt isolation) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --adapter $ADAP --variant adapter --quant 4bit --lora-scale 1.0 --prompt-mode compact --max-chars-per-bucket 6000 --max-new-tokens 1024 --max-length 4096 --out $OUT

Write-Host "`n=== [6/6] Base Qwen2.5-7B-Instruct (max_chars_per_bucket=9000 coverage probe) ==="
& $PY scripts/eval_multi_layer.py run-slm --policies $POL --base $BASE --variant base --quant 4bit --prompt-mode bucket --max-chars-per-bucket 9000 --max-new-tokens 1024 --max-length 4096 --out "$OUT\_cap9000"

Write-Host "`nAll run4 JSONLs written to $OUT. Score against human gold (eval/gold.json) when ready — do NOT tune knobs on eval/ai_draft_labels/."
