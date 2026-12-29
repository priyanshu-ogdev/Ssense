# Reproducibility, Manifests, and Environment (`eval/run1/`)

## 1. Execution Environment

- **OS:** Windows (PowerShell 5.1)
- **Python venv:** `d:\Ssense\.venv-eval` (Python `3.12.10`)
- **Hardware:** `NVIDIA GeForce RTX 3060` (`12,288 MiB` GDDR6 VRAM) + host CPU RAM offload
- **Key package pins** (full freeze in [eval/environment.txt](file:///d:/1%29MY%20PROJECTS/ssense/eval/environment.txt)):
  - `torch==2.14.1+cu126`
  - `transformers==4.51.3`
  - `peft==0.15.2`
  - `accelerate==1.6.0`
  - `huggingface-hub==0.30.2`
  - `jsonschema==4.26.0`

## 2. Exact Frozen Option B Commands

```powershell
# Adapter run (30/30 complete, EXIT=0)
& "d:\Ssense\.venv-eval\Scripts\python.exe" ml/evals/run_real_eval.py run `
  --server apps/slm-server `
  --policies eval/policies `
  --base ml/models/base/Qwen2.5-7B-Instruct `
  --adapter ml/models/audit-model-final-adapter `
  --variant adapter `
  --coverage production `
  --gpu-memory 9GiB `
  --out eval/run1

# Base run (30/30 complete, EXIT=0)
& "d:\Ssense\.venv-eval\Scripts\python.exe" ml/evals/run_real_eval.py run `
  --server apps/slm-server `
  --policies eval/policies `
  --base ml/models/base/Qwen2.5-7B-Instruct `
  --variant base `
  --coverage production `
  --gpu-memory 9GiB `
  --out eval/run1

# Reproduce docs/evaluation/metrics/* (does NOT touch eval/run1/)
& "d:\Ssense\.venv-eval\Scripts\python.exe" scripts/build_eval_summary.py
```

Total combined GPU execution wall time: **`3h 45m 16s`** (`task-2667`, `EXIT=0`).

## 3. SHA-256 Integrity Manifests (Frozen Option B Code & Model)

Recorded identically in [adapter_production.manifest.json](file:///d:/1%29MY%20PROJECTS/ssense/eval/run1/adapter_production.manifest.json) and [base_production.manifest.json](file:///d:/1%29MY%20PROJECTS/ssense/eval/run1/base_production.manifest.json):

| Component | SHA-256 |
| --- | --- |
| `ml/evals/run_real_eval.py` | `120b2d84f66e76f5ee20b18b682fb257fb26f50ad3a86de12290007b364645f4` |
| `apps/slm-server/main.py` | `8e993917cbc2ef1b08df29ca7f324d69a52be6a052e585a4009288b301df078e` |
| `apps/slm-server/security.py` | `c790b8e38c93a5c4f6f36c8b500d6d9347c7f14e860afcd98eb1876f67d736ad` |
| `apps/slm-server/audit_corrector.py` | `678a79f9e6051ae701ac88aeb33ed7c3401c8e83aec506e8195532c36ee0623a` |
| `apps/slm-server/engine.py` | `a5e6af7e6d46f4672de00da62e8bae64d44ae52533f79f7aaeac217fb5fdeeed` |
| `libs/contracts/schemas/dpdp_schema.json` | `155430015b0d7fd4fccbd36c5d937cae548540f61ca863c926aabc9b6eeaed58` |
| `audit-model-final-adapter/adapter_model.safetensors` | `c4bb1e6d4a230d47b3ccfea5946047d3c93353e3cbc4b080569d829517bfc579` |

*(Raw `.jsonl` logs: `adapter_production.jsonl` = `110,822` bytes / `30` lines; `base_production.jsonl` = `132,032` bytes / `30` lines.)*

## 4. Full Pre-Registered Policy Registry (`eval/policy_sources.csv`)

Locked before fetching in [eval/selected_companies_locked.csv](file:///d:/1%29MY%20PROJECTS/ssense/eval/selected_companies_locked.csv). Zero company swaps.

| File | Sector | Company | Size | Chars | Valid Full Policy? | Notes |
| --- | --- | --- | --- | ---: | :---: | --- |
| `p001.txt` | E-commerce | Flipkart | Large | 22,660 | Yes | — |
| `p002.txt` | E-commerce | Nykaa | Large | 21,633 | Yes | Redirected to `/privacy-policy/lp` |
| `p003.txt` | E-commerce (D2C) | Chumbak | Small/Mid | 13,521 | Yes | — |
| `p004.txt` | E-commerce (D2C) | Heads Up For Tails | Small/Mid | 24,655 | Yes | — |
| `p005.txt` | E-commerce (D2C) | boAt Lifestyle | Mid | 58,722 | Yes | — |
| `p006.txt` | Fintech | Zerodha | Large | 17,083 | Yes | — |
| `p007.txt` | Fintech | Razorpay | Large | 18,064 | Yes | — |
| `p008.txt` | Fintech | Groww | Large | 8,298 | **No (artifact)** | Nav/TOC stub only; excluded from `N=28` |
| `p009.txt` | Fintech | Kuvera | Small/Mid | 15,304 | Yes | — |
| `p010.txt` | Fintech | Smallcase | Small/Mid | 5,436 | **No (artifact)** | HTTP `404 Not Found`; excluded from `N=28` |
| `p011.txt` | Health | Tata 1mg | Large | 21,546 | Yes | — |
| `p012.txt` | Health | Practo | Mid | 53,083 | Yes | — |
| `p013.txt` | Health | Portea Medical | Small/Mid | 12,716 | Yes | — |
| `p014.txt` | Health | BeatO | Small | 28,654 | Yes | — |
| `p015.txt` | Health/Fitness | cult.fit | Mid | 21,160 | Yes | — |
| `p016.txt` | Education | Unacademy | Large | 54,079 | Yes | — |
| `p017.txt` | Education (Public) | NPTEL | Mid | 18,232 | Yes | — |
| `p018.txt` | Education | GeeksforGeeks | Mid | 45,608 | Yes | — |
| `p019.txt` | Education | NextLeap | Small | 27,286 | Yes | `/policy/privacy-policy` via footer |
| `p020.txt` | Social | ShareChat | Large | 27,002 | Yes | — |
| `p021.txt` | Social (global/India) | Quora | Large | 24,232 | Yes | — |
| `p022.txt` | Social | Kutumb | Small/Mid | 11,360 | Yes | — |
| `p023.txt` | Social (global/India) | Reddit | Large | 51,933 | Yes | Official `redditinc.com` URL (`reddit.com` had reCAPTCHA, not bypassed) |
| `p024.txt` | Travel | ixigo | Mid | 16,628 | Yes | `/about/privacy` via footer |
| `p025.txt` | Travel | Yatra | Mid | 32,114 | Yes | — |
| `p026.txt` | Travel | Cleartrip | Mid | 21,745 | Yes | — |
| `p027.txt` | Travel | Thrillophilia | Small/Mid | 29,809 | Yes | Contains 2 concatenated policies |
| `p028.txt` | Gaming | WinZO | Mid | 17,640 | Yes | — |
| `p029.txt` | Gaming | Nazara Technologies | Small/Mid | 28,468 | Yes | `/privacypolicy` via footer |
| `p030.txt` | Gaming | SuperGaming | Small | 19,906 | Yes | — |

*(Exact URLs and capture dates: [eval/policy_sources.csv](file:///d:/1%29MY%20PROJECTS/ssense/eval/policy_sources.csv).)*

## 5. Option A Bugfix Patches (Ready to Apply — Do Not Mix with `eval/run1/`)

Verified in isolated `share` worktrees and backed up to [option_a_patches](file:///<USER_HOME>/.gemini/antigravity/brain/319c87c3-1a34-48f4-9978-e0adbd3fe833/scratch/option_a_patches/):
- `server_fixer.patch` + `test_server_bugfixes.py` — **`34 / 34` PASS** (`EXIT=0`).
- `eval_fixer.patch` + `run_real_eval.py` + `test_eval_suite.py` — **`33 / 33` PASS** (`EXIT=0`).

Keep `eval/run1/` frozen with its original manifests; any Option A evaluation run must re-scrape `p008.txt`/`p010.txt` into a **new** `--out eval/run2_option_a/` directory.
