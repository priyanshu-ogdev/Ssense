# Hugging Face Release Upload & Verification Checklist

**Target Repository:** `https://huggingface.co/PRiyanshu0-1/DPDP-SSense`  
**Source Folder (Audit Adapter):** `ml/models/audit-model-final-adapter/`  
**Release Card Mirror:** `docs/huggingface/DPDP_SSENSE_HF_CARD.md` (must stay byte-for-byte identical to `ml/models/audit-model-final-adapter/README.md`)

> **Security Rule:** Never paste, commit, echo, or save your Hugging Face access token (`hf_...`) inside any file in this repo or inside chat logs. Authenticate interactively or via an ephemeral environment variable (`HF_TOKEN`).

---

## 1. Pre-Upload Verification (Local Checks)

Run these read-only checks from the repository root (`d:\1)MY PROJECTS\ssense`):

```powershell
# 1. Confirm README mirrors match byte-for-byte
$h1 = (Get-FileHash "ml\models\audit-model-final-adapter\README.md" -Algorithm SHA256).Hash
$h2 = (Get-FileHash "docs\huggingface\DPDP_SSENSE_HF_CARD.md" -Algorithm SHA256).Hash
if ($h1 -eq $h2) { "OK: README mirrors match ($h1)" } else { throw "MISMATCH between README copies!" }

# 2. Confirm exact adapter files (DO NOT include .env, *.db, or unrelated files)
Get-ChildItem "ml\models\audit-model-final-adapter" | Select-Object Name, Length | Format-Table -AutoSize

# 3. Verify adapter_model.safetensors SHA-256 matches eval manifests
(Get-FileHash "ml\models\audit-model-final-adapter\adapter_model.safetensors" -Algorithm SHA256).Hash.ToLower()
# Expected: c4bb1e6d4a230d47b3ccfea5946047d3c93353e3cbc4b080569d829517bfc579
```

Expected files inside `ml/models/audit-model-final-adapter/`:
- [ ] `README.md` (styled model card with valid YAML frontmatter)
- [ ] `adapter_config.json` (`r=128, lora_alpha=128, use_rslora=true, peft_version=0.18.1`)
- [ ] `adapter_model.safetensors` (`1,291,899,160` bytes / `1.20 GiB`)
- [ ] `chat_template.jinja`
- [ ] `tokenizer.json`
- [ ] `tokenizer_config.json`

Pre-upload content safety checklist:
- [ ] **No secrets / tokens / `.env` / API keys** anywhere in uploaded files
- [ ] **No personal emails or private contact strings** in `README.md`
- [ ] **No fake `model-index` entries** in YAML frontmatter (prevents misleading HF leaderboard badges)
- [ ] **No unverified / legacy draft metrics** (`0.914`, `0.932`, `96.8%`, `κ=0.884`) anywhere in `README.md`
- [ ] **Do NOT accidentally upload** `chatbot-model-final-adapter/` into `PRiyanshu0-1/DPDP-SSense` unless you intentionally want a separate repo or subfolder (recommended: publish the companion chat adapter to its own Hub repo, e.g. `PRiyanshu0-1/DPDP-SSense-Chat`)

---

## 2. Option A — Upload via CLI (`huggingface-cli` / `hf`)

Install/update the Hub CLI if needed:

```powershell
pip install -U "huggingface_hub[cli]"
```

Authenticate (stores token locally outside the repo — never commit it):

```powershell
huggingface-cli login
# Verify active account (prints username only)
huggingface-cli whoami
```

### Dry-Run / Upload Only the Audit Adapter Folder

```powershell
# Upload exact adapter artifacts + README.md to main
huggingface-cli upload PRiyanshu0-1/DPDP-SSense `
  "ml/models/audit-model-final-adapter" . `
  --repo-type model `
  --commit-message "Release v1 model card with verified N=28 benchmark & diagnostics" `
  --exclude "*.tmp" "*.bak" "*.log" ".env*"
```

> **Optional — Upload Verified Benchmark Figures:**  
> To embed charts directly on the Hub card, upload only the verified PNGs (from `docs/paper/figures_verified/`) into `figures/` on the Hub repo, then add `<img src="./figures/..." />` references in both README copies:
>
> ```powershell
> huggingface-cli upload PRiyanshu0-1/DPDP-SSense `
>   "docs/paper/figures_verified" figures `
>   --repo-type model `
>   --include "fig1_overall_architecture.png" "fig2_training_alignment_pipeline.png" "fig4_model_benchmark_comparison.png" "fig5_omission_ablation_and_complementarity.png" "fig6_edge_latency_profile.png" `
>   --commit-message "Add verified architecture and benchmark figures"
> ```
>
> *(Do NOT upload deprecated figures or files from `scripts/_deprecated_hardcoded/`.)*

---

## 3. Option B — Upload via Web UI (`huggingface.co`)

1. Sign in to [huggingface.co/PRiyanshu0-1/DPDP-SSense](https://huggingface.co/PRiyanshu0-1/DPDP-SSense).
2. Open the **Files and versions** tab → **Add file** → **Upload files**.
3. Drag and drop the **6 exact files** from `ml/models/audit-model-final-adapter/`:
   - `README.md`
   - `adapter_config.json`
   - `adapter_model.safetensors`
   - `chat_template.jinja`
   - `tokenizer.json`
   - `tokenizer_config.json`
4. Enter commit message: `Update model card with verified N=28 benchmark and diagnostics`.
5. Click **Commit changes to `main`**.

---

## 4. Post-Upload Verification Checklist

Open `https://huggingface.co/PRiyanshu0-1/DPDP-SSense` in a browser and confirm:

- [ ] **YAML Frontmatter Parsed Cleanly** — No yellow "Invalid metadata" banner; right sidebar shows:
  - Library: `PEFT`
  - Pipeline tag: `Text Generation`
  - Base model: `unsloth/Qwen2.5-7B-Instruct`
  - Language: `English`
  - License: `apache-2.0`
  - Tags include `dpdp`, `india`, `rslora`, `simpo`, `qwen2.5`
- [ ] **Hero & Badges Render** — Title, tagline, and all shields.io badges display cleanly centered.
- [ ] **Advisory Alert Visible Above the Fold** — Readers immediately see silver-label status, `0.359` vs `0.568` trade-off, and human-in-the-loop disclaimer.
- [ ] **Tables & Code Blocks Clean** — No broken markdown pipes, no truncated JSON snippets, and no broken relative image links.
- [ ] **Smoke-Test Download & Load** in a clean Python environment:

```python
from peft import PeftConfig
cfg = PeftConfig.from_pretrained("PRiyanshu0-1/DPDP-SSense")
assert cfg.base_model_name_or_path == "unsloth/Qwen2.5-7B-Instruct"
assert cfg.r == 128 and cfg.lora_alpha == 128 and cfg.use_rslora is True
print("OK:", cfg.peft_type, cfg.r, cfg.lora_alpha, cfg.use_rslora)
```

---

## 5. Optional: Companion Chatbot Adapter (`chatbot-model-final-adapter`)

If publishing the companion dialogue adapter separately:
1. Create a new repository (e.g., `PRiyanshu0-1/DPDP-SSense-Chat`).
2. Upload only the 6 files in `ml/models/chatbot-model-final-adapter/` (`adapter_model.safetensors` is `645,975,704` bytes / `616.1 MiB`).
3. Confirm the **"No dedicated quantitative citizen-QA benchmark has been executed yet"** banner renders visibly.
