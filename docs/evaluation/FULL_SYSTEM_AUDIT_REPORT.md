# Ssense Full-System Domain Audit & Remediation Report

**Date:** 2026-12-28  
**Method:** 5 parallel read-only Domain Auditors → 4 parallel surgical Fix Agents (strictly disjoint file ownership) → full unified test verification + regenerated 6-pillar industry benchmark bundle.

---

## 1. Domain Audit Coverage

| # | Domain Auditor | Files Audited |
|---|---|---|
| 1 | **Inference & Quantization Pipeline** | `engine.py`, `main.py`, `memory_orchestrator.py`, `vllm_config.json`, `patch_vllm.py` |
| 2 | **Neuro-Symbolic Legal Stack** | `clause_router.py`, `statutory_engine.py`, `audit_corrector.py`, `rag_engine.py` |
| 3 | **Backend Security, Storage & API** | `security.py`, `policy_fetcher.py`, `audit_store.py`, `user_store.py`, `sync_store.py`, `db_sync.py`, `google_auth.py`, `multi_user_session.py`, `redis_limiter.py`, `docker-compose.yml`, `Dockerfile.*`, `docker-entrypoint.sh` |
| 4 | **Modern Evaluation Suite** | `eval_multi_layer.py`, `eval_sota_baselines.py`, `eval_apliance_parity.py`, `generate_industry_benchmark_report.py`, `run_real_eval.py`, `metrics.py`, `stats.py` |
| 5 | **Legacy Eval Scripts & Contracts** | `dpdp_schema.json` (both copies), `build_eval_summary.py`, `generate_paper_eval_figures.py`, `verify.py`, `backend_loader.py`, all legacy `ml/evals/run_*.py`, `compare_sota_models.py` |

---

## 2. Key Bugs & Gaps Patched in This Pass

### A. Inference & Production Wiring (`engine.py`, `main.py`, `memory_orchestrator.py`, `patch_vllm.py`, `requirements.txt`)
- **4-bit NF4 auto-quantization (`engine.py`):** Added `SSENSE_QUANT_MODE` (`auto|none|4bit|8bit`); auto-picks `4bit` NF4 when CUDA VRAM is `6.0–15.5 GB` and `bitsandbytes` is importable (`device_map={"": 0}`, blocking `merge_and_unload()` under BnB). Added `bitsandbytes>=0.45.0` to `requirements.txt`.
- **Production multi-layer wiring (`main.py`):** Added opt-in `SSENSE_USE_MULTI_LAYER=1` invoking `clause_router.clean_policy_prose()`, `statutory_engine.evaluate_statutory_compliance()`, `route_policy_buckets()`, `build_focused_bucket_prompt()`, and `verify_and_merge_findings()`.
- **Prompt & schema mismatch fixed (`main.py`):** Default `'structured'` prompt now lists all 9 required violation fields; default `SSENSE_AUDIT_PROMPT_MODE` now matches `SSENSE_USE_ADAPTER` (`compact` if adapter, `structured` if base).
- **Coverage honesty & readiness (`main.py`):** Truncated audits now return `audit_status = "partial"` (stopping 90-day caching as unqualified `"complete"`/`100/100`); `/health` returns HTTP `503` until `llm_engine is not None`; loopback admin bypass gated behind `SSENSE_ALLOW_LOCALHOST_ADMIN=true` (`testclient` non-prod only); double RAG call eliminated.
- **Engine/runtime hardening (`engine.py`, `memory_orchestrator.py`, `patch_vllm.py`):** `StopAtClosingBrace(prefilled_brace=...)`, `eos_ids` `None` guard, `self.primary_device` + left-truncation for chat KV prefix cache, `await self.engine.abort(request_id)` on vLLM timeout/cancel, defensive `<think>...</think>` stripping, `policy_hash` check in hot cache, periodic eviction in `SlidingWindowRateLimiter`, capped `StreamBroadcaster._history`, `InferenceQueue.admit()` semaphore leak guard, dynamic `vllm` discovery & honest exit codes in `patch_vllm.py`.

### B. Neuro-Symbolic Legal Stack (`audit_corrector.py`, `clause_router.py`, `rag_engine.py`)
- **ReDoS & quadratic regex fixes (`audit_corrector.py`):** Replaced overlapping `_NEGATION_PREFIX_RE` (previously `>10s` hang) with disjoint separator/word tokens; capped `CONSENT_NOT_FREE_OR_SPECIFIC` spans to `{0,120}`; abbreviation-safe clause boundaries (`e.g.`); excluded upstream `omission_check: True` from dedup; fixed upward trust-score overwrite (`min(upstream, computed)`).
- **Verifier & router fixes (`clause_router.py`):** Blocked SLM spoofing via self-declared `source` / `_scl_injected`; fixed `_TREE_PREFIX_TO_BUCKET` trailing `\b` after `)` (**restored 15/17 `Sec 8(*)`/`Rule 13(*)` statute mappings!**); extended statute validator to reject comma/`&`/`and` out-of-range numbers (`Section 11, 45`, `Rules 10, 24`); removed `:\s+` from `_MULTISPAN_SPLIT_RE`; expanded `_FOOTER_LEGAL_KEEP_RE` & missing `LOG_RETENTION`/`GRIEVANCE`/`SCOPE_APPLICATION` keywords; fixed `coverage_pct_of_policy` (`None` when spans missing, never fake `100.0%`); switched dedup key to full `quote_norm`; preserved `rule_id`; exempted exact verbatim first-person admissions from silence rejection.
- **RAG fixes (`rag_engine.py`):** Expanded `_STATE_KEYWORDS` for Central Government DPDP provisions (`Rule 5`, `Rule 16`, `Rule 23`, `second schedule`); copied cached embeddings in `LRUEmbeddingCache`; `NaN`-safe `fast_top_k`; defaulted `use_reranker=False`; added `score_type` and pre-truncation chunk dedup.

### C. Backend Security & Storage (`security.py`, `policy_fetcher.py`, `user_store.py`, `sync_store.py`, `audit_store.py`, `db_sync.py`, `google_auth.py`, `redis_limiter.py`, `multi_user_session.py`)
- Explicit `SSENSE_TRUSTED_PROXIES` (default loopback-only), nonce check moved **after** HMAC signature verification, removed shared-secret fallback on user keys, O(n) inner-quote regex, ChatML delimiter neutralization on policy text, `_repaired_fields` flag, loud `MockLimiter` warning.
- Removed silent TLS `verify=False` fallback, blocked CGNAT `100.64.0.0/10` & NAT64 `64:ff9b::/96`, iterative depth-bounded JSON walker, unified redirect budget across HTTP + meta-refresh, DPDP-keyword protection for `<footer>`/`<aside>`/`<form>`.
- `contextlib.closing()` + `PRAGMA foreign_keys=ON` in `user_store.py` & `sync_store.py`; device-hijack guard; refused reactivating suspended users; locked counter mutations; transactional `import_users_data`/`delete_all`; redacted secrets by default in `export_users_data(include_secrets=False)`; clamped `updated_at` & fixed `prefs` cursor skip.
- Double-checked lock in `audit_store.initialize()`, post-commit cache pop in `delete()`, 500-entry `_chat_context_cache` cap, `policy_hash` mismatch returns `None`, awaited `_prune_task` on `close()`.
- Quote-escaped `VACUUM INTO`, hostname+PID+random temp names, atomic `.sha256`/`.meta.json`, refused missing `.sha256`, dropped stale `-wal`/`-shm` copy on `VACUUM INTO` import.
- Prod guard on `SSENSE_GOOGLE_SKIP_AUD_CHECK`, strict `id_token` `aud` check, JSON parse & empty `sub` guards.
- Redis socket timeouts, instance-scoped ZSET member ID, `aclose()`; monotonic clock & key-length caps in `multi_user_session.py`.

### D. Evaluation Suite & Reporting (`eval_multi_layer.py`, `eval_sota_baselines.py`, `eval_apliance_parity.py`, `generate_industry_benchmark_report.py`, secondary suites)
- Unified `Sev-F1^ω` weights onto `ml/evals/metrics.py` (`{CRITICAL:1.0, HIGH:0.8, MEDIUM:0.6, LOW:0.4}`); switched report generator to `*_v2` + `metrics_qwen35_4b_n28` + `eval/sota_baselines/` (consistent `FP=71` across Pillar 1 & 2, all 7 manifests verified, em-dash-free LaTeX, POSIX paths).
- Separated `input_truncated` vs `output_truncated` (`finish_reason` / `new_tokens >= max_new_tokens`), transient-only retries, reused `genai.Client`, `thoughts_tokens`/`reasoning_tokens`, torn final JSONL line recovery, manifest additions (`no_think`, `base_url`, `dpdp_act_tree.json`, `run_real_eval.py`).
- Hardened `eval_apliance_parity.py` (pre-loop manifest check, string-safe trailing comma strip, strict enum rejection, `device_map={"": 0}` for BnB, even-`n` median, duplicate policy detection).
- Secondary suite bug fixes: `correction_triggers` (`run_security_evals.py`), `int`/`bool` check (`run_grammar_evals.py`), removed stale `0.462` string (`run_accuracy_evals.py`), 32k error marker check (`benchmark_latency.py`), `golden_queries` CI denominator (`verify.py`).

---

## 3. Infrastructure & Contract Follow-Ups (Items 1–5 Completed 2026-12-28)
1. **COMPLETED — Docker & network config (`docker-compose.yml`, `docker-entrypoint.sh`, `Dockerfile.cpu`, `.env.example`):** Bound `"127.0.0.1:8000:8000"` instead of `"8000:8000"`; removed `.:/app:rw` bind-mount from production profiles; added `no-new-privileges:true` and CPU/memory limits across services; enabled Redis `--requirepass` (via `SSENSE_REDIS_PASSWORD`) and switched `--maxmemory-policy` to `noeviction`; pinned `cloudflare/cloudflared:2025.2.1` and replaced `network_mode: host` with compose network alias `http://slm-server:8000`; resolved `site-packages` dynamically in `docker-entrypoint.sh`; added `/app/.cache/vllm` and `/app/.cache/flashinfer` in `Dockerfile.cpu`. Validated with `docker compose config --quiet` (`EXIT = 0`).
2. **COMPLETED — Credential hashing & encryption migration (`user_store.py`, `requirements.txt`, `requirements-cpu.txt`, `test_user_store_and_auth.py`):** Stored API keys strictly as SHA-256 hashes (`api_key_hash`) and encrypted per-user HMAC secrets at rest (`hmac_secret_enc`, Fernet via `cryptography>=43.0.0` with HKDF/Encrypt-then-MAC stdlib fallback keyed by `SSENSE_USER_DB_ENCRYPTION_KEY`); added transactional legacy plaintext table rebuild + `VACUUM` + WAL truncate preserving `user_devices` / `user_ip_history` foreign keys; sanitized cached/profile dicts; rotated credentials on re-registration; bumped backup format to v2.0. Verified by 6/6 migration & tamper tests. *(Live `apps/slm-server/data/ssense_users.db` will auto-migrate on next server boot once `SSENSE_USER_DB_ENCRYPTION_KEY` is set.)*
3. **COMPLETED — Contract schema split (`libs/contracts/schemas/`):** Added `dpdp_slm_output_schema.json` (strict raw SLM output) and `dpdp_audit_envelope_schema.json` (nullable scores, `audit_status`, `coverage`, `sources`, `layer_reports`, `rule_id`, `quote_match_mode`, `explainability`); kept `dpdp_schema.json` as backward-compatible alias; removed divergent `apps/slm-server/schemas/dpdp_schema.json`; updated `security.py` and `clause_router.py` resolution paths. Validated with `Draft7Validator.check_schema`.
4. **COMPLETED — Deprecated legacy artifacts:** Quarantined `scripts/generate_paper_eval_figures.py` into `scripts/_deprecated_hardcoded/` with a README and fail-closed `SystemExit` guard; removed the dead synthetic baseline block from `ml/evals/compare_sota_models.py`.
5. **COMPLETED — Align `dpdp_act_tree.json`:** Added 17 entries covering all missing Rules (`Rules 1–4`, `17–23`) grounded in `ml/models/rag-index/dpdp_index.json` (total `143` entries, all `Rules 1–23` present and validated against the 26 schema enums), and synced all 3 copies byte-for-byte.
6. **PENDING (excluded from this pass) — External & human evals:** Cloud API keys for `gemini-3.8-flash` / `gpt-6-luna`, optional `Qwen3.5-9B`, `eval_apliance_parity.py` run, clean-policy/safe-harbor synthetic stress suite, and blind dual human adjudication (if reviewers become available).
