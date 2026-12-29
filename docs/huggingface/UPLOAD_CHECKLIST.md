# Hugging Face Release Upload & Verification Checklist

**Target Repository:** `https://huggingface.co/PRiyanshu0-1/DPDP-SSense` (keep `--private` during pre-submission review)  
**Source Folder (Audit Adapter):** `ml/models/audit-model-final-adapter/` (hosted on Hub at `models/audit-model-final-adapter/`)  
**Release Card Mirror:** `docs/huggingface/DPDP_SSENSE_HF_CARD.md` (must stay byte-for-byte identical to `ml/models/audit-model-final-adapter/README.md`)

> **Security Rule:** Never paste, commit, echo, or save your Hugging Face access token (`hf_...`) inside any file in this repo or inside chat logs. Authenticate interactively via `hf auth login` or via an ephemeral environment variable (`HF_TOKEN`).

---

## 1. Pre-Upload Verification (Local Checks)

Run these read-only checks from the repository root (`d:\Ssense`):

```powershell
# 1. Confirm README mirrors match byte-for-byte
$h1 = (Get-FileHash "ml\models\audit-model-final-adapter\README.md" -Algorithm SHA256).Hash
$h2 = (Get-FileHash "docs\huggingface\DPDP_SSENSE_HF_CARD.md" -Algorithm SHA256).Hash
if ($h1 -eq $h2) { "OK: README mirrors match ($h1)" } else { throw "MISMATCH between README copies!" }

# 2. Confirm exact local adapter config/tokenizer files (weights reside on Hub)
Get-ChildItem "ml\models\audit-model-final-adapter" | Select-Object Name, Length | Format-Table -AutoSize
```

Expected files inside `models/audit-model-final-adapter/` on Hub:
- [ ] `README.md` (styled model card with valid YAML frontmatter)
- [ ] `adapter_config.json` (`r=128, lora_alpha=128, use_rslora=true, peft_version=0.18.1`)
- [ ] `adapter_model.safetensors` (`1,291,899,160` bytes / `1.20 GiB`, SHA-256 `c4bb1e6d4a230d47b3ccfea5946047d3c93353e3cbc4b080569d829517bfc579`)
- [ ] `chat_template.jinja`
- [ ] `tokenizer.json`
- [ ] `tokenizer_config.json`

Pre-upload content safety checklist:
- [ ] **No secrets / tokens / `.env` / API keys** anywhere in uploaded files
- [ ] **No personal emails or private contact strings** in `README.md`
- [ ] **No fake `model-index` entries** in YAML frontmatter (prevents misleading HF leaderboard badges)
- [ ] **No unverified / legacy draft metrics** (`0.914`, `0.932`, `96.8%`, `κ=0.884`) anywhere in `README.md`
- [ ] **Single canonical weight path** — keep weights under `models/audit-model-final-adapter/` (do not duplicate `1.20 GiB` weights at repo root)

---

## 2. Upload via Modern `hf` CLI

Check CLI version and active account:

```powershell
hf version
hf auth whoami
```

### Update Root Model Card, Subfolder Cards, and Verified Figures

```powershell
# 1. Upload canonical root model card
hf upload PRiyanshu0-1/DPDP-SSense `
  "docs/huggingface/DPDP_SSENSE_HF_CARD.md" README.md `
  --type model `
  --commit-message "Update model card with verified N=28 benchmark & diagnostics"

# 2. Update subfolder READMEs (no weight re-upload)
hf upload PRiyanshu0-1/DPDP-SSense `
  "ml/models/audit-model-final-adapter/README.md" models/audit-model-final-adapter/README.md `
  --type model `
  --commit-message "Sync audit adapter README with verified v1 card"

hf upload PRiyanshu0-1/DPDP-SSense `
  "ml/models/chatbot-model-final-adapter/README.md" models/chatbot-model-final-adapter/README.md `
  --type model `
  --commit-message "Sync companion chatbot adapter README"

# 3. Upload verified benchmark/architecture PNGs into figures/
hf upload PRiyanshu0-1/DPDP-SSense `
  "docs/figures" figures `
  --type model `
  --include "fig1_overall_architecture.png" `
  --include "fig4_model_benchmark_comparison.png" `
  --include "fig5_omission_ablation_and_complementarity.png" `
  --include "fig6_edge_latency_profile.png" `
  --commit-message "Add verified architecture and benchmark figures"
```

---

## 3. Post-Upload Verification Checklist

```powershell
hf models info PRiyanshu0-1/DPDP-SSense --expand "private,lastModified,sha"
hf models card PRiyanshu0-1/DPDP-SSense --metadata
```

Confirm:
- [ ] **`private: true`** (if keeping repository private during review)
- [ ] **YAML Frontmatter Parsed Cleanly** — no `model-index`, `base_model: unsloth/Qwen2.5-7B-Instruct`, `library_name: peft`, `license: apache-2.0`
- [ ] **Advisory Alert Visible Above the Fold** — silver-label status, `0.359` vs `0.568` trade-off, unmasked HF vs vLLM/XGrammar note
- [ ] **Smoke-Test Load** in a clean Python environment:

```python
from peft import PeftConfig
cfg = PeftConfig.from_pretrained(
    "PRiyanshu0-1/DPDP-SSense",
    subfolder="models/audit-model-final-adapter",
)
assert cfg.base_model_name_or_path == "unsloth/Qwen2.5-7B-Instruct"
assert cfg.r == 128 and cfg.lora_alpha == 128 and cfg.use_rslora is True
print("OK:", cfg.peft_type, cfg.r, cfg.lora_alpha, cfg.use_rslora)
```
