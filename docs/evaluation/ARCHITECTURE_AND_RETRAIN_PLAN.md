# Ssense DPDP Auditor — No-Retrain Production Architecture & Optional Retrain Appendix

**Status:** Active blueprint (branch `fix/option-a-server-eval`)  
**Scope constraint:** **No model retraining is planned.** Production optimization operates exclusively on the **existing local weights** (`Qwen/Qwen2.5-7B-Instruct` base and the existing `ml/models/audit-model-final-adapter` LoRA checkpoint). Retraining is documented strictly as an optional future-work appendix.

---

## 1. Verified Root-Cause Findings (RTX 3060 Runs)

Empirical measurements extracted from the frozen 30-policy evaluation artifacts on NVIDIA GeForce RTX 3060 (`eval/run1/` and `eval/run2_option_a/`):

| Artifact | n | Raw JSON valid* | Empty `violations` | `"no explicit, active"` boilerplate | Has `subtlety_score` | Top-level `statute_reference` leak | Median latency | Median prompt tok | Median new tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval/run1/adapter_production.jsonl` | 30 | 29/30 | **22/30** | **21/30** | 1/30 | 2/30 | 229.3 s | 1,106 | 57 |
| `eval/run1/base_production.jsonl` | 30 | 28/30 | 0/30 | 0/30 | 0/30 | 0/30 | 193.2 s | 1,106 | 258 |
| `eval/run2_option_a/adapter_production.jsonl` | 30 | 28/30 | **20/30** | **19/30** | 3/30 | 1/30 | 346.0 s | 1,882 | 58 |
| `eval/run2_option_a/base_production.jsonl` | 30 | 30/30 | 1/30 | 0/30 | 0/30 | **22/30** | **72.8 s** | 1,882 | 98 |

\*Parsed after prepending `{` because `_build_audit_prompt` pre-fills the assistant turn with `{\n`.

### Root-Cause Flow Diagram

```mermaid
flowchart TD
    subgraph Causes["Verified Root Causes"]
        C1["gan_forge.py:746-752\nOverwrote every compliant SFT row with\nverbatim boilerplate negative string"]
        C2["Prompt Mismatch\nTraining: 1-line system prompt (no schema/enums)\nInference: Multi-rule prompt + 26-enum taxonomy"]
        C3["train_audit.py\nNo compliant-ratio/boilerplate guard,\nBETA_SIMPO=2.0, checkpoint picked by eval_loss"]
        C4["Runtime Bottleneck (RTX 3060 12 GB)\nBF16 offload + max_chunks=1 (2800 chars)\ndrops 5-8 of 6-9 real policy sections"]
    end

    subgraph Symptoms["Observed Production Symptoms"]
        S1["Adapter abstains on 20-22/30 real policies\n(median 57-58 output tokens)"]
        S2["Schema drift: subtlety_score dropped\non 27-29/30 adapter & 30/30 base outputs;\nbase leaked top-level statute_reference (22/30)"]
        S3["High latency: 229-346 s/chunk (adapter)\nand 72.8-193.2 s/chunk (base)"]
    end

    subgraph Fixes["No-Retrain Production Mitigations (Active)"]
        F1["Use existing Qwen2.5-7B-Instruct base\n(or A/B gated) with constrained JSON decoding"]
        F2["Prompt tightening + negative schema hint\n+ strict pre-repair vs post-repair reporting"]
        F3["Multi-chunk keyword-diverse routing\n(5 DPDP buckets) + honest coverage metadata"]
        F4["Hardened neuro-symbolic backstop\n(tagged separately from raw model output)"]
        F5["merge_and_unload() + 4-bit Q4_K_M / NF4\nto keep 7B weights resident in 12 GB VRAM"]
    end

    C1 --> S1
    C2 --> S2
    C3 --> S1
    C4 --> S3
    S1 --> F1
    S2 --> F2
    S3 --> F5
    C4 --> F3
    S1 --> F4
```

### Key Insight

1. **The existing LoRA adapter suffers from severe negative-template memorization** (`"no explicit, active..."` emitted on `21/30` in `run1` and `19/30` in `run2_option_a`, ~57 tokens). Without retraining, it **cannot** be treated as a trustworthy high-recall default unless explicitly evaluated against base on human-adjudicated labels.
2. **The existing base model (`Qwen2.5-7B-Instruct`) does NOT have the boilerplate shortcut** (`0/30` in both runs) and runs `4.75×` faster than the adapter in `run2_option_a` (`72.8 s` vs `346.0 s` median). Its primary failure modes—missing `subtlety_score` (`0/30`) and leaking `statute_reference` at the top level (`22/30` in `run2_option_a`)—are **pure structural/schema issues** that can be fixed *without retraining* via constrained decoding and deterministic prompt/parser design.

---

## 2. No-Retrain Production Optimization Plan

### 2.1 Existing Weights Selection & Controlled A/B Matrix

Evaluate **only existing artifacts** on the locked 30-policy benchmark (once human-adjudicated labels replace draft labels in `eval/labeller_a.json` / `eval/labeller_b.json`):

| Variant | Weights | Expected Failure Mode | Role |
|---|---|---|---|
| **Base + Structured Prompt + Guided JSON** | `ml/models/base/Qwen2.5-7B-Instruct` | Potential over-flagging / lower precision on safe harbors | **Primary candidate** (no boilerplate shortcut) |
| **Base + Compact Prompt + Guided JSON** | `ml/models/base/Qwen2.5-7B-Instruct` | Fewer taxonomy cues → check per-class recall drop | Latency/recall ablation |
| **Existing Merged Adapter + Guided JSON** | `merge_and_unload(base, audit-model-final-adapter)` | Boilerplate abstention (`19–22/30` empty) | Keep as A/B baseline only; do not default unless recall gate passes |
| **Existing Merged Adapter + Compact Trained Prompt** | `merge_and_unload(base, audit-model-final-adapter)` | Matches training distribution closer, still carries boilerplate risk | Diagnostic ablation to isolate prompt mismatch vs weight bias |

**Decision rule:** Promote the variant that maximizes **Balanced Accuracy** and **Macro-F1** on adjudicated labels while meeting the recall floor (`>= 0.65`) and pre-repair schema validity (`>= 0.98` with guided decoding).

### 2.2 Prompt Optimization (Without Retraining)

1. **`structured` (4-key/9-key canonical contract) — recommended for Base:**
   - Include exact 4 top-level keys (`global_legal_reasoning`, `violations`, `dpdp_trust_score`, `subtlety_score`) and exact 9 item keys (`step_1_active_claim_analysis`, `step_2_statute_match`, `omission_check`, `step_3_semantic_justification`, `statute_reference`, `violation_type`, `evidence_quote`, `network_action`, `offending_entities`).
   - Add an explicit one-line negative constraint derived from the observed `run2_option_a` base failure:  
     `"Never place statute_reference, violation_type, or evidence_quote at the top level of the JSON object; they belong ONLY inside violations[]."`
   - Keep the 26-enum taxonomy anchored to `libs/contracts/schemas/dpdp_schema.json` (single source of truth).
2. **`compact` (trained prompt shape) — ablation only:**
   - Short 1-line system prompt + policy text, tested purely to quantify whether the existing adapter recovers recall when returned to its original training prompt format.
3. **Constrained / Guided JSON Decoding (zero retraining cost):**
   - Enforce `libs/contracts/schemas/dpdp_schema.json` directly at decode time via vLLM `guided_json` / XGrammar or Outlines / llama.cpp GBNF grammar.
   - Eliminates `top_level_statute_ref` leaks (`22/30` → `0/30`), missing `subtlety_score` (`0/30` → `30/30`), off-schema enums, and JSON truncation syntax errors.
   - Always include `additionalProperties: false` in the grammar so extra keys cannot be emitted.

### 2.3 Multi-Chunk Keyword-Diverse Coverage

Currently `apps/slm-server/main.py` defaults to `SSENSE_AUDIT_MAX_CHUNKS_HYBRID=1` (`2,800` chars), which silently skips 5–8 of the 6–9 sections in typical Indian corporate privacy policies (verified in `eval/run2_option_a/adapter_production.jsonl`: `p001.txt` has `chunks_total: 9`, `p002.txt` has `chunks_total: 9`, `p003.txt` has `chunks_total: 6`).

**Recommended no-retrain routing strategy:**

1. **Full coverage when feasible:** On quantized 4-bit RTX 3060 (Section 2.6), evaluate all chunks up to `max_chunks = 10` for complete policy coverage.
2. **Keyword-diverse bucket selection (when capped below `chunks_total`):**
   - Instead of pure total keyword density (which picks 2–3 similar tracking/cookie paragraphs and ignores children/retention/grievance/transfer!), enforce **round-robin selection across the 5 statutory buckets** in `_DPDP_KEYWORD_PATTERNS`:
     1. `consent_purpose`
     2. `sharing_tracking`
     3. `retention_security`
     4. `children_transfer`
     5. `rights_grievance`
   - Pick the highest-scoring unseen chunk from each bucket first, then fill any remaining budget by composite score (`coverage * 10 + min(density, 20)`).
   - Always preserve original document order when aggregating results.
3. **Deduplication on merge:** Deduplicate by `(violation_type, normalized_evidence_quote)` with substring/token-overlap fallback so overlap sentences (`overlap_sentences=2`) never double-count.
4. **Honest coverage metadata (mandatory):** Always emit `chunks_total`, `chunks_audited`, `chunks_skipped`, `coverage_complete`, `truncated`, and `audit_status` (`complete` | `incomplete` | `timeout` | `error`). Never report a `100` score for a partial audit as though the entire policy were clean.

### 2.4 Hardened Neuro-Symbolic Backstop (`audit_corrector.py`)

With no retraining, high-precision deterministic rules provide a verifiable safety net for explicit affirmative statutory violations that a 7B model may miss on dense legal prose:

- **Scope:** Target only unambiguous affirmative clauses with exact verbatim `evidence_quote` extraction and explicit safe-harbor exclusion checks (PMLA/RBI/SEBI/Income Tax statutory retention, anonymized/aggregated research under Sec 17(2)(b), adults-only disclaimers for Sec 9).
- **Priority rule families:**
  - Indefinite/perpetual retention without statutory mandate (`DATA_RETENTION_LIMIT_EXCEEDED`, Sec 8(7))
  - Presumed consent by browsing/continued use (`CONSENT_NOT_FREE_OR_SPECIFIC`, Sec 6(1))
  - Asymmetric/punitive withdrawal friction (`CONSENT_MECHANICS_VIOLATION`, Sec 6(4)-(6))
  - Explicit waiver/denial of Grievance Officer or appeals (`GRIEVANCE_REDRESSAL_INADEQUATE`, `APPEAL_PROCESS_VIOLATION`)
  - Explicit refusal of breach notification or disclaimer of processor liability (`BREACH_NOTIFICATION_FAILURE`, `PROCESSOR_ACCOUNTABILITY_VIOLATION`)
  - Explicit GDPR `"legitimate interest"` assertion under Indian scope (`LEGITIMATE_USES_ABUSE`, Sec 7)
  - Unrestricted offshore transfer to less-protective jurisdictions (`CROSS_BORDER_TRANSFER_VIOLATION`, Sec 16)
- **Strict attribution (no metric gaming):** Every finding emitted by the symbolic layer MUST carry provenance metadata (e.g., `detection_source: "symbolic_backstop"` vs `"slm"`). Evaluation reports MUST publish **SLM-only** and **SLM+Backstop hybrid** scores in separate columns.
- **No fabricated scores:** If LLM inference fails/times out on all chunks, preserve `dpdp_trust_score: null` and `audit_status: "timeout" | "error"` while still optionally surfacing flagged symbolic clauses separately.

### 2.5 Pre-Repair vs Post-Repair JSON & Schema Separation

To guarantee honest engineering visibility without masking model defects:

| Metric Layer | Definition | Purpose |
|---|---|---|
| **Pre-repair Raw Validity** | Parse model raw completion (plus pre-filled `{` if prompted) directly against `dpdp_schema.json` with `additionalProperties: false`. Zero key injection, zero renaming, zero truncation repair. | Measures true model/grammar compliance. |
| **Post-repair Validity** | Same check after `validate_and_repair_report()` normalizes known aliases or fills defaults. | Measures downstream API/extension contract safety. |
| **Repair Delta** | `post_repair_valid - pre_repair_valid` plus count of mutated fields (`keys_added`, `keys_dropped`, `enum_remapped`). | Flags silent regressions when prompt or decoding changes break the model. |

### 2.6 Sovereign RTX 3060 (12 GB VRAM) Deployment Architecture

Why `eval/run1` and `eval/run2_option_a` ran at **72.8–346.0 s per chunk**: Qwen2.5-7B in BF16 requires **~15.2 GB** for weights alone, exceeding the RTX 3060's **12 GB VRAM** and forcing CPU/RAM layer offloading on every decode step (with dynamic LoRA adapters adding extra host-device synchronization overhead).

```mermaid
flowchart LR
    P["Policy URL / Text"] --> C["Sentence-Safe Chunker\n(2,800 chars, overlap=2)"]
    C --> R["Keyword-Diverse Router\n(5 DPDP buckets)"]
    R --> E["Local Sovereign Engine\nQwen2.5-7B 4-bit (Q4_K_M / NF4)\n~4.8-5.5 GB VRAM fully resident"]
    E --> G["GBNF / Guided JSON\n(dpdp_schema.json)"]
    G --> M["Pre-Repair Audit Validator\n(raw metrics logged)"]
    M --> B["Deterministic Backstop\n(tagged: symbolic_backstop)"]
    B --> A["Deduplicated Aggregator\n+ Honest Coverage Contract"]
```

#### Hardware-Grounded Serving Options (12 GB VRAM Target)

| Runtime Mode | Weight Footprint | Fits 12 GB VRAM? | Adapter Strategy | Notes / Tradeoffs |
|---|---:|---|---|---|
| **BF16 + CPU Offload** (current baseline) | ~15.2 GB | No (spills to RAM) | Unmerged PEFT or merged | Verified `72.8–346.0 s/chunk`. Unsuitable for multi-chunk live UX. |
| **4-bit NF4 (bitsandbytes) + `merge_and_unload()`** | ~5.0–5.5 GB | **Yes** (leaves ~6 GB KV/activations) | **Merge once offline** (zero runtime LoRA overhead) | Drop-in HuggingFace path; benchmark against BF16 on 30-policy eval before promotion. |
| **4-bit GGUF `Q4_K_M` (`llama.cpp` / llama-server)** | ~4.7 GB | **Yes** (full GPU offload `-ngl 99`) | Merge offline → convert once to GGUF | Native GBNF JSON grammar built in; lowest idle RAM/VRAM; fastest sovereign desktop/edge serving on Windows RTX 3060. |
| **AWQ / GPTQ INT4 (vLLM where supported)** | ~4.5–5.0 GB | **Yes** | Merge offline → quantize | Best batch throughput on Linux GPU servers; Windows requires WSL2/Docker for vLLM. |
| **8-bit INT8** | ~8.0–8.5 GB | Tight (risks OOM at long context) | Merge offline | Only viable with capped `max_length=4096` and batch=1. |

**Honest Timeout & Status Contracts:**
- Chunk timeout (`SSENSE_AUDIT_CHUNK_TIMEOUT_S`) must align with measured p95 chunk latency + 30% headroom.
- On partial completion (`0 < chunks_succeeded < chunks_total`): return `audit_status: "incomplete"`, exact coverage object, and mark partial findings transparently.
- On total failure (`chunks_succeeded == 0`): return `audit_status: "timeout"` or `"error"`, `dpdp_trust_score: null`, `subtlety_score: null`, and actionable `audit_error` — never substitute a fabricated numeric score.

---

## 3. Validation Gating Criteria (Promotion Thresholds)

No configuration change (prompt, quantization, decoding grammar, router, or backstop) may be promoted to default without clearing **all** applicable gates on human-adjudicated labels (`eval/labeller_a.json` + `eval/labeller_b.json`):

| Metric | Gate Threshold | Notes |
|---|---:|---|
| **Balanced Accuracy** (violating vs compliant) | `>= 0.75` | Prevents trivial all-negative or all-positive gaming |
| **Binary Macro-F1** | `>= 0.72` | Evaluated per policy and per chunk |
| **Recall Floor (overall violating policies)** | `>= 0.65` | Blocks abstention collapse (vs `~0.02–0.33` symptom in `run1`/`run2`) |
| **Per-Class Recall Floor** (classes with `n >= 5`) | `>= 0.40` | Reported across all 26 `dpdp_schema.json` enums |
| **Pre-Repair Schema Validity** | `>= 0.98` (with guided JSON) / `>= 0.90` (unguided) | Exact 4 top-level keys, 9 item keys, `additionalProperties: false` |
| **Evidence-Quote Grounding Rate** | `>= 0.95` | Verbatim substring/normalized match inside audited policy chunk |
| **Citation Validity Rate** | `>= 0.90` | Cited Section/Rule exists in DPDP Act 2023 / Rules 2025 and matches `violation_type` |
| **Foreign-Law Bleed Rate** | `<= 0.02` | Rejects GDPR, CCPA, HIPAA, LGPD, PDPA, IT Act 2000 / SPDI bleed |
| **Boilerplate Negative Rate** | `<= 0.05` | Flags any recurrence of memorized `"no explicit, active..."` strings |
| **Coverage Completeness** (quantized 12 GB profile) | `>= 0.90` of chunks | Or explicit `truncated: true` + `audit_status: "incomplete"` |

---

## 4. Pipeline Bugfixes Already Completed on This Branch

Even though no retraining is planned, the two root-cause bugs in the forge/training scripts have been fixed and syntax-verified (`py_compile` clean):

1. **`ml/data-forge/gan_forge.py`:**
   - Removed the silent boilerplate overwrite in `validate_audit_quality()` and the `"No explicit"` → `"The policy contains no explicit"` rewrite in `run_audit_forge()`.
   - Removed the unused `LAZY_AUDIT` boilerplate template constant.
   - Added `validate_compliant_reasoning()`: enforces >=15 words / >=80 chars, rejects banned boilerplate substrings, requires DPDP concept markers, requires policy-specific clause anchoring (verbatim quote >=15 chars or >=4 shared content tokens), and checks similarity against `ACCEPTED_COMPLIANT_REASONING_BUFFER`.
   - Moved `foreign_legacy_markers` check before the compliant-audit early return.
   - Added strict schema enforcement from `libs/contracts/schemas/dpdp_schema.json`: exact 4 top-level keys, exact 9 violation keys (`additionalProperties: false`), and 26-enum `violation_type` membership check.
   - Added `build_canonical_audit_messages()` / `CANONICAL_AUDIT_SYSTEM_PROMPT` / `CANONICAL_DPDP_TAXONOMY` (aligned with `apps/slm-server/main.py::_build_audit_prompt` and all 26 schema enums) and emitted `source_id`, `is_compliant`, and `violation_types` metadata on saved SFT/DPO rows.
   - Fixed `init_llm()` to pass `tensor_parallel_size=TP_SIZE` instead of hardcoded `1`.
   - Updated `run_post_generation_analysis::extract_policy_text()` to parse `[POLICY TEXT SECTION]:\n`.

2. **`ml/slm-training/train_audit.py`:**
   - Added `load_dpdp_schema_contract()` reading `libs/contracts/schemas/dpdp_schema.json`.
   - Added `analyze_audit_dataset_balance()`: reports violating vs compliant-empty ratio, boilerplate negative ratio, per-class row counts across all 26 DPDP enums (flagging any enum `< 10`), and enforces hard guards (`AUDIT_MAX_COMPLIANT_RATIO=0.30`, `AUDIT_MAX_BOILERPLATE_RATIO=0.05`).
   - Added `verify_prompt_contract()`: verifies training prompts contain the canonical schema keys and all 26 DPDP enums.
   - Recalibrated SimPO defaults from aggressive `BETA_SIMPO=2.0, LR_DPO=5e-6` to `BETA_SIMPO=1.0, GAMMA_SIMPO=0.5, CPO_ALPHA_SIMPO=0.0, LR_DPO=3e-6` (env-overridable; prints `gamma/beta`).
   - Upgraded `run_grounding_audit()` to track `P`, `R`, `F1`, `Balanced Accuracy`, `Macro-F1`, `StrictSchema` (pre-repair), `EmptyPred`, `Boilerplate`, `ForeignBleed`, and `QuoteGround`, with a hard alert when `R < 0.25`.
   - Fixed leakage-safe grouped splits: added SHA-256 policy-body fallback fingerprinting and persisted `eval_group_ids.json` from Phase 1 SFT into Phase 2 SimPO.
   - Fixed portability/safety details: `DATA_NUM_PROC` (`1` on Windows, `8` on POSIX), clamped `eval_steps <= total_steps`, defensive `dtype` kwarg on `AutoModelForCausalLM.from_pretrained`, gated optional GGUF export (`AUDIT_EXPORT_GGUF=1`), logged installed `torch`/`transformers`/`trl`/`peft` versions, and saved `training_manifest.json` alongside adapters and merged models.

---

## Appendix A — Optional Future Work: Retraining Blueprint (Not Currently Scheduled)

If a future milestone authorizes compute to retrain Qwen2.5-7B-Instruct from scratch:

1. **Pre-requisite prompt cleanup (outside current file scope):** Remove the verbatim compliant template instruction `"The policy contains no explicit, active contradictions of the DPDP Act 2023."` from `ml/data-forge/prompts/judge_prompt.txt` so the teacher model stops proposing boilerplate that `gan_forge.py` now rejects.
2. **Balanced, full-26-class dataset recipe:**
   - Target `75–80%` violating / `20–25%` compliant (hard-capped at `<= 30%` compliant-empty by `train_audit.py`).
   - Minimum `100` unique policy sections per enum across all 26 `dpdp_schema.json` enums (`>= 2,600` violating SFT examples), plus `~650–800` compliant/hard-negative examples with unique, clause-grounded `global_legal_reasoning`.
   - Mix **hard negatives** (statutory exemptions under Sec 17, PMLA/RBI/SEBI retention mandates, anonymized research, adults-only platforms) with **camouflaged real-world corporate legalese** (scraped/chunked Indian privacy policies annotated via multi-judge consensus + human spot-check).
   - Run **exact + MinHash LSH decontamination** (Jaccard `>= 0.80` on 5-gram shingles) against the entire held-out evaluation corpus (`eval/policies_v2/`) before training.
3. **Training & SimPO recipe:**
   - Use the canonical inference-aligned prompt from `gan_forge.py::build_canonical_audit_messages()`.
   - Run Phase 1 SFT (BF16 + rsLoRA `r=128, alpha=128, lr=1.5e-5`), inspecting `eval_metrics` (`P/R/F1/BalAcc/MacroF1/Boilerplate`) — never select checkpoints by `eval_loss` alone.
   - Run Phase 2 SimPO only if SFT calibration warrants it, starting at `beta=1.0, gamma=0.5, cpo_alpha=0.0, lr=3e-6`, sweeping `gamma/beta ∈ [0.3, 0.5]`.
   - Always pass the same validation gating table (Section 3) on human-adjudicated labels before replacing production weights.
