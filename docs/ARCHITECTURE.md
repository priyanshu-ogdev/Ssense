# Ssense System Architecture

> **Status:** Verified against codebase on disk (`2026-12-29`) | **Scope:** DPDP Act 2023 & DPDP Rules 2025 compliance auditing (local-first, zero cloud egress)  
> **Replaces:** Legacy v2.3 architecture draft (retained in git history)

---

## 1. Executive Summary & Design Principles

Ssense is a **sovereign, neuro-symbolic legal compliance platform** that audits public website privacy policies against India's Digital Personal Data Protection (DPDP) Act, 2023 and DPDP Rules, 2025. It pairs a Chrome Manifest V3 browser extension with a self-hosted FastAPI inference server that executes locally with **0 bytes of cloud egress** for policy analysis.

### Core Architectural Principles

1. **Decoupled Reader + Deterministic Guard:** Neural language models (`Qwen2.5-7B-Instruct` or rsLoRA adapter `audit-model-final-adapter`) read nuanced prose and draft structured reasoning, while deterministic layers (`audit_corrector.py` regex backstop and `statutory_engine.py` attribute-rule engine) guard against missed explicit disclosures and enforce safe-harbor/negation logic.
2. **Zero Raw Policy Persistence:** The extension transmits **only `{domain, policyUrl}`** (never raw policy text on the primary `/v1/audit/by-url` path). The server fetches, normalizes, hashes (SHA-256), audits, and immediately `del`etes the raw text. Only the SHA-256 fingerprint, structured JSON report, and pre-computed `chat_context` summary are persisted in SQLite.
3. **Fail-Closed Security & Honest Coverage:** Unauthenticated, replayed, or SSRF-targeting requests fail closed. Partial or timed-out audits return explicit `audit_status` values (`"partial"` / `"incomplete"` / `"timeout"` / `"error"`) and are **never** cached for 90 days as `"complete"` results.
4. **Silence-Safe Conservatism:** Absent clauses are treated as unverified silence unless triggered by an affirmative statutory disclosure rule, suppressing false accusations when policies simply omit topics such as children's processing (§9).
5. **Dual Serving-Path Honesty:** Grammar-constrained JSON decoding is enforced on the **vLLM production path** (`StructuredOutputsParams`). The **consumer-GPU Hugging Face / Transformers path** (4-bit NF4 on RTX 3060 12 GB) runs **without a grammar mask** and relies on an explicit 4-key prompt template plus post-hoc repair/validation.

---

## 2. Architecture Diagrams

### 2.1 End-to-End System Topology

```mermaid
flowchart LR
    subgraph Ext["Chrome Extension (MV3)"]
        SPOOF["api-spoof.ts (MAIN world)"]
        DPB["dark-pattern-blocker.ts"]
        EXTRACT["extractor.ts (URL only)"]
        SW["service-worker.ts + api-client.ts"]
        UI["Side Panel / Popup / chat-widget.ts"]
    end

    subgraph Edge["TLS & API Gateway"]
        NGINX["Nginx TLS Proxy (:443 to :8000)"]
        SEC["security.py (API key, HMAC-SHA256, Nonce, Entropy)"]
        FAST["main.py (FastAPI v6.0.0, 17 endpoints)"]
    end

    subgraph Data["Fetch, Cache & Sovereignty"]
        FETCH["policy_fetcher.py (SSRF guard, 64 KB cap, SHA-256)"]
        ORCH["memory_orchestrator.py (LRU, Coalescing, Queue)"]
        SQLITE["audit_store.py (SQLite WAL, 90-day TTL)"]
        USERS["user_store.py / sync_store.py (SHA-256 keys, Fernet)"]
        REDIS["Redis / In-Process Rate Limiter"]
    end

    subgraph AI["Neuro-Symbolic Audit & Chat Stack"]
        PIPE["clause_router.py + statutory_engine.py + audit_corrector.py"]
        RAG["rag_engine.py (BM25 + BGE-Small + RRF)"]
        ENG["engine.py (vLLM Multi-LoRA OR HF 4-bit NF4)"]
    end

    EXTRACT --> SW
    SPOOF --> UI
    DPB --> UI
    UI --> SW
    SW -- "HMAC-SHA256 HTTPS" --> NGINX
    NGINX --> SEC --> FAST
    FAST --> ORCH
    ORCH --> REDIS
    ORCH --> SQLITE
    FAST --> USERS
    FAST --> FETCH
    FETCH -- "Raw text (in-RAM only)" --> PIPE
    PIPE --> RAG
    PIPE --> ENG
    ENG -- "Structured JSON report (raw text deleted)" --> SQLITE
```

### 2.2 Neuro-Symbolic Audit Pipeline

> Enabled in production via `SSENSE_USE_MULTI_LAYER=1` (`apps/slm-server/main.py`) and evaluated offline via `scripts/eval_multi_layer.py`.

```mermaid
flowchart TD
    RAW["Fetched Policy Text (<= 64,000 chars, NFKC sanitized)"] --> CLEAN["clean_policy_prose()"]
    CLEAN --> ROUTE["clause_router.py: 5-Bucket Semantic Router (<= 6,000 chars/bucket)"]
    RAW --> SCL["audit_corrector.py: scl_regex (10 patterns, safe-harbor guards)"]
    RAW --> SE["statutory_engine.py: 36 attrs, 24 active + 6 omission rules"]

    ROUTE --> STAT["load_dpdp_bucket_statutes() from dpdp_act_tree.json"]
    RAG_OPT["rag_engine.py: BM25 + BGE-Small (384-dim) + RRF (k=60) + optional reranker"] --> PROMPT
    STAT --> PROMPT["build_focused_bucket_prompt()"]

    PROMPT --> SERVE{"Serving Path"}
    SERVE -- "vLLM (GPU / Jetson)" --> VLLM["Multi-LoRA BF16 + StructuredOutputsParams JSON mask"]
    SERVE -- "HF / Transformers (RTX 3060)" --> HF["4-bit NF4 / BF16 CPU offload (NO grammar mask)"]

    VLLM --> REPAIR["StopAtClosingBrace + repair_json_string() + validate_and_repair_report()"]
    HF --> REPAIR

    REPAIR --> VSLM["V_SLM (bucket findings)"]
    SCL --> VSCL["V_SCL (active regex matches)"]
    SE --> VSE["V_SE (statutory rules)"]

    VSLM --> UNION["verify_and_merge_findings(): V_final = V_SLM union V_SCL union V_SE"]
    VSCL --> UNION
    VSE --> UNION

    UNION --> GUARD["Silence Filter + Foreign-Law Reject + Verbatim Quote Match + Sec 1-44 / Rule 1-23 Check"]
    GUARD --> SCORE["Trust Score T_rt (100 - sum deductions) + Subtlety Score S"]
    SCORE --> ENV["Post-Pipeline Envelope (dpdp_audit_envelope_schema.json)"]
```

### 2.3 Three-Tier Audit Cache & Request Coalescing Flow

```mermaid
flowchart TD
    REQ["POST /v1/audit/by-url {domain, policyUrl, force_refresh}"] --> T1{"Tier 1: Hot In-Memory LRU (_audit_hot: 512 entries, 5-min TTL)"}
    T1 -- "Hit (and not force_refresh)" --> RET1["Return hot_cache response (sub-ms)"]
    T1 -- "Miss" --> T2{"Tier 2: SQLite audit_store (WAL, 90-day TTL)"}
    T2 -- "Hit (and not force_refresh)" --> WARM["Warm Tier 1 LRU"] --> RET2["Return persistent_cache (~1 ms)"]
    T2 -- "Miss or force_refresh" --> LEASE{"Acquire Domain Audit Lease (active_audits)"}

    LEASE -- "Follower (audit in flight)" --> WAIT["Await leader Future (timeout 180 s)"] --> RET3["Return coalesced result"]
    LEASE -- "Leader" --> FETCH["policy_fetcher.py: LRU Fetch Cache (2,048 entries, 5-min TTL) or HTTP GET"]
    FETCH --> HASH{"Tier 3: SHA-256 policy_hash match in audit_store?"}
    HASH -- "Match (policy unchanged)" --> RET4["Return persistent_cache:hash_match (skip LLM)"]
    HASH -- "Mismatch / New" --> ADMIT["InferenceQueue.admit() (max_waiting=5000, wait<=180 s)"]
    ADMIT --> RUN["Run Audit Pipeline + del raw policy text"]
    RUN --> COMPLETE{"audit_status == 'complete'?"}
    COMPLETE -- "Yes (trust_score != null)" --> SAVE["Persist report_json + chat_context + policy_hash; warm Tier 1 & _context_hot"] --> REL["Complete leader lease & return HTTP 200"]
    COMPLETE -- "No (partial / incomplete / timeout / error)" --> NORET["Skip 90-day cache write; complete lease (200 partial / 504 timeout / 502 error)"]
```

---

## 3. Component-by-Component Engineering Specification

All file paths, line counts, constants, and counts below were verified directly against disk (`2026-12-29`).

| Component / File | Lines | Verified Counts & Key Constants | Responsibilities | Primary Failure Modes & Mitigations |
| --- | ---: | --- | --- | --- |
| `apps/slm-server/main.py` | 2,206 | FastAPI v6.0.0; **17 endpoints**; `SSENSE_USE_MULTI_LAYER` default `"0"`; `SSENSE_COMPUTE_PROFILE` default `"auto"` | API lifecycle, readiness (`/health` returns `503` until `llm_engine` ready), multi-layer orchestration, cache-miss admission, response header exposure (`X-Server-Time`) | Engine init delay → `503`; bucket timeout → `audit_status="incomplete"`, not cached; truncated coverage → `audit_status="partial"`, not cached |
| `apps/slm-server/clause_router.py` | 1,405 | **5 buckets**; `max_unit_chars=900`; Secs `1–44` / Rules `1–23` validator; `clean_policy_prose()` | Paragraph-preserving cleaning, 5-bucket semantic routing, statute excerpt injection, foreign-law bleed filtering, Silence Filter, multi-layer merge & deduplication | Duplicated fill across buckets (`54.3%` unique micro); strict colon-split quote rejections (`24/26` grounded `base` drops in frozen logs — see §7) |
| `apps/slm-server/statutory_engine.py` | 1,760 | **36 attributes** (**6** unwired); **30 rules** (**24** active `DPDP-R01`–`R24` + **6** omission `DPDP-M01`–`M06`); `MAX_EVIDENCE_PER_ATTRIBUTE=5` | Deterministic attribute extraction with section-scope flags, negation/non-personal carve-outs, India grievance officer & itemized notice detectors, severity-deducted Trust/Subtlety scoring | `DPDP-M06` silence rule causes `23/25` deterministic FPs; 6 extracted attributes are not yet consumed by `evaluate_statutory_compliance()` |
| `apps/slm-server/audit_corrector.py` | 558 | **10 regex patterns** (`_STATUTORY_PATTERNS`) mapping 1:1 to **10 unique violation enums** | Lossless active-claim backstop (`scl_regex`) with negation prefix, conditional child safe-harbor, statutory safe-harbor (PMLA/RBI/SEBI/Income Tax/GST/KYC/§17), and non-personal-data guards | ReDoS risk mitigated via disjoint tokens & `{0,120}` bounded spans; low recall by design (active admissions only) |
| `apps/slm-server/rag_engine.py` | 510 | BM25Okapi + `BAAI/bge-small-en-v1.5` (384-dim); `LRUEmbeddingCache=2048`; `rrf_k=60`; `retrieval_depth=50`; `rerank_depth=25`; `top_k=7`; `use_reranker=False` default | Zero-copy safetensors dense index + lexical BM25 fusion; relevance guard (`max_dense >= 0.52` and (`max_bm25 >= 4.5` or `max_dense >= 0.60`)); state-query isolation (`applies_to != "state"`); headroom-aware GPU/CPU placement (`8.0 GB` threshold) | Missing index files → graceful fallback mode; GPU thread contention → `_gpu_lock`; NaN vectors → sanitized before `fast_top_k()` |
| `apps/slm-server/engine.py` | 1,577 | `max_loras=2`, `max_lora_rank=128`, `max_model_len=8192` (vLLM); `SSENSE_QUANT_MODE=auto\|none\|4bit\|8bit`; `TARGET_TOTAL_MEMORY_GB=32.0` default | Unified inference engine: vLLM multi-LoRA (`gpu`/`jetson`) with `StructuredOutputsParams` JSON decoding, or Hugging Face Transformers (`4bit` NF4 / `8bit` / BF16 CPU offload) with `StopAtClosingBrace` | Timeout/cancel → `await engine.abort(request_id)` (vLLM); `<think>...</think>` stripping; no grammar mask on HF path (mitigated by repair/validation) |
| `apps/slm-server/security.py` | 911 | `±30 s` HMAC window; `MAX_POLICY_CHARS=64000`; `MAX_PROMPT_CHARS=1024`; Shannon entropy `>5.6` (or `>5.0` w/ token `>=32` or space `<0.08`) on prompts `>40` chars | API key + HMAC-SHA256 + post-HMAC nonce check, trusted proxy resolution (`SSENSE_TRUSTED_PROXIES`), ChatML delimiter neutralization, anti-extraction filter, `repair_json_string()` + `validate_and_repair_report()` | Clock drift → `X-Server-Time` calibration header; false-positive entropy block on legal URLs → relaxed for policy text, scoped to chat |
| `apps/slm-server/policy_fetcher.py` | 1,007 | `MAX_POLICY_CHARS=64000`; `MIN_POLICY_CHARS=500`; `FETCH_TIMEOUT_S=20`; `MAX_RESPONSE_BYTES=8 MB`; `MAX_REDIRECTS=6`; LRU cache `2048` / `300 s` | Server-side fetch, SSRF blocking (private/loopback/link-local/reserved/CGNAT/NAT64), hydration JSON extraction, boilerplate/stub filtering, English extraction, SHA-256 hashing | Residual DNS-rebinding TOCTOU window (documented in `_validate_fetch_url()`); TLS verification strictly enforced (no silent `verify=False`) |
| `apps/slm-server/audit_store.py` | 414 | `AUDIT_TTL_SECONDS=7776000` (90 days); `PRUNE_INTERVAL_S=21600` (6 h); `_chat_context_cache` cap `500` | Persistent SQLite WAL store for structured reports, `chat_context`, `trust_score`, `policy_hash`, and `policy_url` | Double-checked init lock; `policy_hash` mismatch returns `None`; post-commit cache invalidation on delete |
| `apps/slm-server/memory_orchestrator.py` | 581 | `_audit_hot`: `512`/`300 s`; `_context_hot`: `512`/`600 s`; `_nonce_cache`: `50,000`/`120 s`; `max_waiting=5000`; `max_queue_wait_seconds=180` | Tier 1 LRU caches, nonce store, Redis/in-process rate limiters (`60/min`, `200/day` chat; `1000/day` soft audit), audit & chat coalescing leases, bounded `InferenceQueue` | Redis unset → explicit fallback to in-process `SlidingWindowRateLimiter`; semaphore leak guard in `InferenceQueue.admit()` |
| Supporting server modules | — | `user_store.py` (919), `db_sync.py` (301), `sync_store.py` (232), `google_auth.py` (151), `multi_user_session.py` (137), `redis_limiter.py` (121), `patch_vllm.py` (97), `sitecustomize.py` (95) | Hashed API keys & Fernet-encrypted HMAC secrets, atomic SQLite backup/import (`VACUUM INTO`), encrypted user sync, Google ID-token verification, session tracking, Redis ZSET limiter | Missing `.sha256` sidecar refuses DB import; `SSENSE_USER_DB_ENCRYPTION_KEY` required for legacy plaintext migration |
| `apps/extension/src/` | — | MV3 TypeScript (`api-spoof.ts`, `dark-pattern-blocker.ts`, `extractor.ts`, `service-worker.ts`, `api-client.ts`, `audit-cache.ts`, `chat-widget.ts`, `sync-manager.ts`) | Privacy-preserving URL discovery (no page text exfiltration), client HMAC signing, local caching, side-panel UI, dark-pattern removal & API spoofing | Network offline → falls back to `chrome.storage.local` (`offline-cache-manager.ts`) |

### Verified FastAPI Endpoints (`apps/slm-server/main.py` — 17 Total)

| Method & Path | Group | Purpose |
| --- | --- | --- |
| `GET /health` | System | Liveness/readiness (`503` while `llm_engine` is initializing) |
| `GET /v1/status` | System | Active compute profile, engine status, and runtime metadata |
| `GET /v1/auth/ping` | Auth | Auth connectivity check |
| `POST /v1/auth/register` | Auth | Register device/user; issues API key (stored as SHA-256) & HMAC secret |
| `POST /v1/auth/google` | Auth | Verify Google `id_token` (strict `aud` validation) |
| `POST /v1/auth/heartbeat` | Auth | Client activity heartbeat |
| `GET /v1/auth/me` | Auth | Current authenticated user profile |
| `POST /v1/sync/push` | Sync | Push encrypted user state |
| `GET /v1/sync/pull` | Sync | Pull encrypted user state |
| `DELETE /v1/sync/data` | Sync | Delete synced user data |
| `GET /v1/admin/users` | Admin | User directory (loopback admin bypass gated in non-prod only) |
| `GET /v1/admin/users/export` | Admin | Export users (secrets redacted by default) |
| `POST /v1/audit/by-url` | Audit | **Primary:** `{domain, policyUrl}` → fetch, cache, audit, discard raw text |
| `POST /v1/audit` | Audit | **Legacy:** accepts pre-extracted `policyText`, hashes, audits, discards |
| `GET /v1/audit/{domain}` | Audit | Fetch cached structured audit report for a domain |
| `POST /v1/audit/{domain}/refresh` | Audit | Force re-fetch and re-audit of a cached domain |
| `POST /v1/chat/stream` | Chat | SSE streaming citizen Q&A grounded in cached audit context & RAG |

---

## 4. Contract Schemas & Statutory Tree Design

All four canonical JSON contracts live under `libs/contracts/schemas/` (divergent duplicate server schema removed during the `2026-12-28` hardening pass):

| Schema File | Lines | Role | Key Structure & Enums |
| --- | ---: | --- | --- |
| `dpdp_slm_output_schema.json` | 125 | **Raw SLM output contract** | Strict 4 required top-level keys (`global_legal_reasoning`, `violations`, `dpdp_trust_score`, `subtlety_score`). **26** `violation_type` enums; **5** `network_action` enums (`BLOCK_THIRD_PARTY`, `STRIP_TELEMETRY_HEADER`, `SPOOF_HARDWARE_API`, `INJECT_GPC_SIGNAL`, `WARN_USER_ONLY`). |
| `dpdp_audit_envelope_schema.json` | 169 | **Post-pipeline API envelope** | Extends raw output with nullable scores, `audit_status` (**5** enums: `complete`, `partial`, `failed`, `clean`, `insufficient_content`), `coverage` (`policy_chars`, `evaluated_chars`, `coverage_pct_of_policy`, `buckets_evaluated`, `truncated`), `sources`, `layer_reports`, `quote_match_mode` (**5** enums), `detection_mode` (**2** enums: `active_claim`, `mandatory_omission`), `severity` (**4** enums), and `explainability` (**4** methods). |
| `dpdp_schema.json` | 125 | **Backward-compatible alias** | Mirrors the 4-key contract with **26** `violation_type` enums and **5** `network_action` enums for legacy tooling and validators. |
| `dpdp_act_tree.json` | 860 | **Statutory lookup & prompt grounding** | **143 entries** total: **93** Section entries (unique Secs `3–17`, 15 top-level sections) + **50** Rule entries (all unique Rules `1–23`). |

### Five Semantic Audit Buckets (`clause_router.py`)

| Bucket ID | Target Statutes | Violation Enums Covered |
| --- | --- | ---: |
| `notice_and_consent` | Secs 4, 5, 6; Rules 3–7 | 6 |
| `retention_and_erasure` | Secs 8(3), 8(7), 12; Rule 8 | 4 |
| `rights_and_grievance` | Secs 11–14; Rule 14 | 5 |
| `sharing_legitimate_and_xborder` | Secs 3, 7, 8(2), 16, 17; Rule 15 | 6 |
| `security_breach_and_children` | Secs 8(5), 8(6), 9, 10; Rules 6, 7, 10–13 | 5 |
| **Total** | — | **26 / 26** |

> [!WARNING]
> **Honest Statutory Coverage Note (`dpdp_act_tree.json`):** Although all **26** violation enums are routed by `clause_router.py` and **all Rules 1–23** are present in `dpdp_act_tree.json`, only **18 / 26** violation enums are currently mapped inside `dpdp_act_tree.json`. The **8 unmapped enums** are: `ALGORITHMIC_PROFILING_SDF`, `CONSENT_MECHANICS_VIOLATION`, `DATA_ACCURACY_COMPLETENESS_VIOLATION`, `ERASURE_NOTICE_PERIOD_VIOLATION`, `ILLEGAL_EXEMPTION_CLAIM`, `LOG_RETENTION_MANDATE_VIOLATION`, `PENALTY_AVOIDANCE`, and `SDF_DATA_LOCALIZATION_VIOLATION`. Sections **18–44** (DPB institutional/procedural/penalty provisions) are excluded from the tree by design, though `is_valid_dpdp_statute_reference()` still syntactically permits citations in Sections `1–44` and Rules `1–23`.

---

## 5. Serving & Deployment Profiles

Ssense separates two fundamentally different inference backends inside `apps/slm-server/engine.py`. **Do not conflate their decoding guarantees:**

| Profile / Path | Backend & Quantization | Grammar Constraint | Memory / Hardware Target | Measured Latency (from `BENCHMARK_REPORT.md` / `ssense_dpdp.md`) |
| --- | --- | --- | --- | --- |
| **vLLM Production GPU** (`slm-server-gpu`, `Dockerfile.gpu`) | vLLM BF16 multi-LoRA (`max_loras=2`, `max_lora_rank=128`, `max_model_len=8192`, FP8 KV cache on Hopper/Ada/Blackwell, chunked prefill + prefix caching) | **Yes** — `StructuredOutputsParams(json=...)` (structured outputs backend such as XGrammar where configured) | High-VRAM discrete GPU (`TARGET_TOTAL_MEMORY_GB=32.0` default; dynamic `gpu_memory_utilization`) | Not benchmarked on disk in `eval/` (reference config only; see `apps/slm-server/vllm_config.json`) |
| **vLLM Jetson** (`slm-server-jetson`, `Dockerfile.jetson`) | vLLM BF16 multi-LoRA (`kv_cache_dtype="auto"`, conservative `min(target, total*0.6)` cap) | **Yes** — `StructuredOutputsParams(json=...)` | Unified-memory Jetson boards (~32 GB+) | Not benchmarked on disk |
| **HF Consumer-GPU 4-bit NF4** (`scripts/eval_multi_layer.py` / `SSENSE_QUANT_MODE=4bit`) | Transformers + `BitsAndBytesConfig` 4-bit NF4 (`device_map={"": 0}`, `max_length=4096`, `max_new_tokens=1024`, 100% GPU-resident) | **NO grammar mask** — explicit 4-key template + `StopAtClosingBrace` + `repair_json_string()` + `validate_and_repair_report()` | Single RTX 3060 12 GB (~6.6 GB base / ~9.5 GB adapter VRAM) | **Measured (`run3`, 150 buckets / 30 policies):** `base` `18.10 s` mean/bucket (`90.48 s` E2E/policy); `adapter` `16.52 s` mean/bucket (`82.62 s` E2E/policy) |
| **HF BF16 + CPU Offload** (legacy `run1`/`run2` profile) | Transformers BF16 `device_map="auto"` spilling layers to host RAM | **NO grammar mask** | Single RTX 3060 12 GB (9 GiB cap) + host RAM | **Measured (`run1`, single section):** `base` `185.40 s` mean (max `318.49 s`); `adapter` `260.04 s` mean (max `412.00 s`); 8 GiB smoke peak VRAM `9,617 MiB` |
| **CPU Docker** (`slm-server-cpu`, `Dockerfile.cpu`) | CPU Transformers fallback (`SSENSE_COMPUTE_PROFILE=cpu`, `max_concurrent=1`) | **NO grammar mask** | Non-GPU Docker host (`127.0.0.1:8000` bind, `no-new-privileges:true`) | Fallback / functional testing profile |

> [!NOTE]
> `apps/slm-server/vllm_config.json` is **documentation reference only** and is never imported by `engine.py`; live arguments are built directly in `ProductionAsyncEngine`. Note that `docker-compose.yml` binds server ports to `127.0.0.1:8000:8000`, removes `.:/app:rw` bind-mounts in production profiles, enables Redis `--requirepass` with `--maxmemory-policy noeviction`, and pins `cloudflare/cloudflared:2025.2.1`.

---

## 6. Security & Data-Sovereignty Model

| Control Layer | Implementation | Exact Verified Threshold / Behavior |
| --- | --- | --- |
| **Transport & Proxy** | Nginx TLS proxy (`:443 → :8000`, SSE buffering off) + loopback Docker bind | `SSENSE_TRUSTED_PROXIES` defaults to loopback-only; `127.0.0.1:8000` host binding |
| **Authentication & Replay Defense** | `security.py` + `user_store.py` | `X-Ssense-API-Key` stored as SHA-256 hash (`api_key_hash`); per-user HMAC secret Fernet-encrypted at rest (`hmac_secret_enc`). HMAC-SHA256 covers `METHOD:PATH:TIMESTAMP:NONCE` with `±30 s` window. Nonce replay cache (`50,000` entries, `120 s` TTL) runs **strictly after** HMAC verification to prevent unauthenticated eviction flooding. |
| **Rate Limiting** | `memory_orchestrator.py` + `redis_limiter.py` | Chat (`/v1/chat/stream`): `60 req/min` + `200 req/day` per client. Audit: soft tracking (`1,000/day`) without hard blocking since results are shared via the 90-day cache. |
| **SSRF & Fetch Caps** | `policy_fetcher.py` | Blocks private, loopback, link-local, multicast, reserved, unspecified, RFC 6598 CGNAT (`100.64.0.0/10`), and RFC 6052 NAT64 (`64:ff9b::/96`) on initial URL **and every redirect hop**. Enforces `64,000`-char extraction cap, `500`-char minimum, `8 MB` response cap, `20 s` timeout, and `6`-redirect limit. Strict TLS verification (no silent `verify=False` fallback). |
| **Input Normalization & Injection Shield** | `security.py` | NFKC normalization & stripping. Policy text neutralizes Qwen2.5 ChatML delimiters (`<\|im_start\|>`, `<\|im_end\|>`, `<\|endoftext\|>`) without falsely 422-rejecting AI vendors' own policies. Chat prompts (`<= 1,024` chars) reject jailbreak/extraction regexes and obfuscated payloads (>40 chars with Shannon entropy `H(x) > 5.6`, or `H(x) > 5.0` with `longest_token >= 32` or `space_ratio < 0.08`). |
| **Data Sovereignty & Persistence** | `policy_fetcher.py` + `audit_store.py` + `db_sync.py` | **0 B cloud egress** during inference. Raw policy text is held in RAM only and `del`-ed immediately after inference. SQLite persists only `policy_hash` (SHA-256), `policy_url`, `report_json`, `chat_context`, and `trust_score`. Database exports use `VACUUM INTO` with atomic `.sha256` sidecars. |
| **Residual Tracked Gap** | `policy_fetcher.py::_validate_fetch_url()` | DNS-rebinding TOCTOU window between `_resolve_and_check_host()` and `httpx` socket connection (tracked; closing cleanly requires IP-pinned TLS/SNI transport). |

---

## 7. Verified Pipeline Telemetry & Known Engineering Gaps

Verified quantitative results are maintained in [BENCHMARKS.md](BENCHMARKS.md), [section8_stats_verified.md](evaluation/section8_stats_verified.md), and [BENCHMARK_REPORT.md](evaluation/industry_report/BENCHMARK_REPORT.md) (all supervised metrics measured against AI-generated silver-standard labels on `N = 28` valid policies / `728` binary cells; **no human legal review or Cohen's κ exists yet**).

| Key Metric / Known Gap | Verified Measurement / Finding | Root Cause & Engineering Priority |
| --- | --- | --- |
| **5-bucket routing coverage** | `54.3%` unique micro paragraph coverage (`68.8%` mean union across `N = 27`, min `42.4%` on `p005.txt`), raw sum ratio `102.5%` | Paragraphs shared across buckets inflate raw sum; deduplicated cross-bucket packing or larger context window needed |
| **Pre-repair schema validity (`run3` HF 4-bit)** | `base`: `139/140` strict JSON, `138/140` (`98.6%`) schema valid; `adapter`: `138/140` JSON, `117/140` (`83.6%`) schema valid | No grammar mask on HF path; `41/98` raw `adapter` violations omitted `network_action` / `offending_entities` |
| **Deterministic active-claim guardrails** | Frozen `statutory_engine_no_m06`: `30 TP / 2 FP` (`P = 0.938`); post-patch: `32 TP / 0 FP` (`P = 1.000 [0.893, 1.000]`) on both `N=28` & `N=27`; `scl_regex`: `10 TP / 0 FP` (`0.44 s` total on `N=28`) | Portable across `base`, `adapter`, and `Qwen3.5-4B` (Holm-corrected McNemar `p <= 0.019`) |
| **`DPDP-M06` post-hoc omission rule** | `2 TP / 23 FP` (`P = 0.080`, `F1 = 0.138`) — accounts for `23/25` deterministic FPs | Fires on §8(6) breach-notice silence despite §8(6) not being a mandatory policy disclosure; excluded in active-NS ablations (post-hoc) |
| **Verifier colon-split artifact** | `base` strict substring verifier dropped `26` quotes (`24/26 = 92.3%` actually match policy text with `bigram >= 0.92`), causing `−0.054` raw / `−0.044` active-NS Micro-F1 drop | Colon-delimited sub-clauses split out before multi-span matching (`:\s+` removed post-run in `clause_router.py`) |
| **Unwired rule-engine attributes** | `6 / 36` extracted attributes in `statutory_engine.py` are never read by `evaluate_statutory_compliance()` | `has_inactivity_erasure_notice_window`, `has_reasonable_grievance_sla`, `has_statutory_safe_harbor_retention`, `has_third_party_processor_sharing`, `mentions_1yr_security_log_retention`, `mentions_cross_border_transfer` |
| **Statutory tree enum gap** | `8 / 26` violation enums unmapped in `dpdp_act_tree.json`; `Sec 18–44` excluded | Map remaining 8 enums cleanly and verify statutory citations for RAG grounding |
| **Missing `.jsonl` training provenance** | Original SFT/SimPO `.jsonl` files are absent from disk | Train/test overlap against `eval/policies/` cannot be audited; disclose explicitly |
| **Clean-policy specificity & corpus QC** | `0` genuinely compliant policies in `N = 28`; `p008.txt`/`p010.txt` are scrape stubs; `p027.txt` embeds an AB InBev Belgium GDPR policy (66.5% of file) | Add verified clean-policy stress suite and re-scrape stubs for future confirmatory runs |
| **Policy length & composite violations** | `64,000`-char crawl cap; composite violations (§8(7) ∧ §4(1)) not modeled | Extend streaming chunking and add composite statutory rules |

---

*See [docs/README.md](README.md) for the complete index of verified documentation vs. historical pre-audit archives.*
