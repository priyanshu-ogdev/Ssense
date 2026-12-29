#!/usr/bin/env python3
"""
main.py — Ssense SLM Server  (v6 — server-side extraction, no policy text in DB)

Architecture changes in this version:
  - Policy text NEVER stored.  The server fetches, extracts, runs inference,
    then discards the raw text.  Only the audit report + a pre-computed chat
    context string are persisted (audit_store.py).
  - New primary audit endpoint: POST /v1/audit/by-url
      Extension sends {domain, policyUrl} — server does everything else.
      Cache lookup order:
        1. Hot in-memory layer   (sub-ms)
        2. SQLite by domain      (90-day TTL)
        3. Policy-hash shortcut  (unchanged policy → same result, any age)
        4. Server fetches URL, extracts text
        5. Hash check against stored hash (re-fetch hit → skip inference)
        6. Inference             (only on genuine miss or force_refresh)
  - Legacy POST /v1/audit (with policyText in body) kept for backward compat.
  - Chat endpoint reads pre-computed chat_context from audit_store — no
    JSON parsing or translate_audit_for_prompt() call on hot path.
  - Audit endpoints: NO rate limit (shared cache absorbs compute cost).
  - Chat endpoint:   rate-limited (60 req/min per api_key+IP).
"""

import asyncio
import json
import os
import re
import secrets
import sys
import time
import uuid
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from slowapi.errors import RateLimitExceeded

import db_sync
from audit_store import audit_store
from audit_corrector import apply_statutory_compliance_layer
from engine import ProductionAsyncEngine, detect_hardware_capabilities, _SYS_CONCISE, _SYS_THINKING
from memory_orchestrator import memory_orchestrator, QueueSaturatedError
from multi_user_session import multi_user_session_manager
from policy_fetcher import fetch_policy, FetchResult, close_shared_clients as close_policy_fetch_clients
from rag_engine import rag_engine
from security import (
    _rate_limit_exceeded_handler,
    check_model_extraction_attempt,
    get_client_ip,
    get_dpdp_schema,
    limiter,
    sanitize_input_prompt,
    validate_and_repair_report,
    verify_hmac_signature,
    verify_hmac_signature_chat,
)
from user_store import user_store
from sync_store import sync_store
from google_auth import (
    GoogleAuthError, verify_google_token, google_auth_configured, require_google_auth,
)

llm_engine: Optional[Any] = None
COMPUTE_PROFILE_ENV = os.getenv("SSENSE_COMPUTE_PROFILE", "auto").strip().lower()
if COMPUTE_PROFILE_ENV in ("", "auto"):
    COMPUTE_PROFILE = detect_hardware_capabilities()
    print(f"🔍 [Boot] Hardware auto-detected compute profile: '{COMPUTE_PROFILE}'")
else:
    COMPUTE_PROFILE = COMPUTE_PROFILE_ENV

CHAT_MAX_TOKENS_CONCISE  = 50 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 60
CHAT_MAX_TOKENS_THINKING = 120 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 200
AUDIT_MAX_TOKENS = max(
    256,
    int(os.getenv("SSENSE_AUDIT_MAX_TOKENS", "1024" if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else "2048")),
)
AUDIT_CHUNK_TIMEOUT_S = max(
    5.0,
    float(os.getenv("SSENSE_AUDIT_CHUNK_TIMEOUT_S", "120" if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else "60")),
)




# ── Model downloader ──────────────────────────────────────────────────────────
def ensure_models_exist():
    default_models = (
        Path("/app/models")
        if Path("/app/models").exists()
        else (Path(__file__).resolve().parent.parent.parent / "ml" / "models")
    )
    models_dir      = Path(os.getenv("MODELS_DIR", str(default_models)))
    base_model_dir  = models_dir / "base" / "Qwen2.5-7B-Instruct"
    ssense_repo     = "PRiyanshu0-1/DPDP-SSense"

    print("🔍 [Boot] Verifying AI weights and indices...")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    if not base_model_dir.exists() or not list(base_model_dir.glob("*.safetensors")):
        print(f"📥 [Boot] Downloading Qwen2.5-7B-Instruct → {base_model_dir}...")
        snapshot_download(
            repo_id="Qwen/Qwen2.5-7B-Instruct", local_dir=base_model_dir,
            ignore_patterns=["*.pt", "*.bin", "*.h5"],
        )

    # Relocate any already-downloaded content sitting in a nested models/models/
    # subfolder BEFORE checking whether a download is needed. Previously this
    # only ran AFTER a fresh download call, so content left nested by an
    # earlier interrupted/partial run was never found - the flat-path check
    # below would see nothing, and every restart re-triggered a full download.
    import shutil
    nested = models_dir / "models"
    if nested.exists() and nested.is_dir():
        print("📦 [Boot] Found previously downloaded content in a nested folder — moving into place...")
        for item in nested.iterdir():
            target = models_dir / item.name
            if not target.exists():
                shutil.move(str(item), str(target))
        try:
            nested.rmdir()  # only removes it if now empty; leaves it otherwise rather than deleting anything unexpected
        except OSError:
            pass

    audit_adapter = models_dir / "audit-model-final-adapter"
    if not audit_adapter.exists() or not list(audit_adapter.glob("*.safetensors")):
        print(f"📥 [Boot] Downloading Ssense adapters from {ssense_repo}...")
        snapshot_download(
            repo_id=ssense_repo, local_dir=models_dir,
            allow_patterns=["models/*"], ignore_patterns=["*.gguf"],
            local_dir_use_symlinks=False,
        )
        nested = models_dir / "models"
        if nested.exists():
            for item in nested.iterdir():
                target = models_dir / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))
            nested.rmdir()

    print("✅ [Boot] All AI weights verified.")
    return (
        base_model_dir,
        models_dir / "audit-model-final-adapter",
        models_dir / "chatbot-model-final-adapter",
    )


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_engine, COMPUTE_PROFILE
    print("🚀 Booting Ssense SLM Server v6 (server-side extraction)...")

    # Auto-import BEFORE audit_store opens the local DB file: if this is a
    # freshly-provisioned instance (empty ./data/db) and a prior export
    # exists at SSENSE_DB_EXPORT_PATH, the shared cache is pulled in here so
    # the server starts warm instead of cold. No-op if export isn't
    # configured, or if this instance already has its own local data — see
    # db_sync.py's docstring for the full safety rules.
    db_sync.import_if_new(audit_store._db_path)
    db_sync.import_if_new(user_store.db_path)
    db_sync.import_if_new(sync_store.db_path)

    await memory_orchestrator.verify_rate_limiter_backend()
    await audit_store.initialize()
    await user_store.initialize()
    await sync_store.initialize()
    base_dir, audit_dir, chat_dir = ensure_models_exist()
    await rag_engine.initialize()

    llm_engine = ProductionAsyncEngine(
        base_model_path=str(base_dir),
        audit_adapter_path=str(audit_dir),
        chatbot_adapter_path=str(chat_dir),
        compute_profile=COMPUTE_PROFILE,
    )
    # Synchronize COMPUTE_PROFILE with the engine's resolved profile (in case auto-adapted to hybrid)
    COMPUTE_PROFILE = getattr(llm_engine, "compute_profile", COMPUTE_PROFILE)

    # Background periodic export → SSENSE_DB_EXPORT_PATH (no-op if unset).
    sync_task = asyncio.create_task(db_sync.periodic_export_task([audit_store._db_path, user_store.db_path, sync_store.db_path]))

    print("✅ Ssense SLM Server ready.")
    yield
    print("🛑 Shutting down...")
    sync_task.cancel()
    try:
        await sync_task
    except asyncio.CancelledError:
        pass
    await db_sync.final_export([audit_store._db_path, user_store.db_path, sync_store.db_path])
    await audit_store.close()
    await user_store.close()
    if hasattr(sync_store, "close"):
        await sync_store.close()
    await close_policy_fetch_clients()
    if hasattr(rag_engine, "thread_pool"):
        rag_engine.thread_pool.shutdown(wait=False)


app = FastAPI(
    title="Ssense SLM Server",
    description="DPDP Act 2023 auditing — server-side extraction, 90-day shared cache.",
    version="6.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("SSENSE_ALLOWED_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    # Custom response headers are invisible to browser fetch() JS by default
    # (only a fixed CORS "safelist" is exposed cross-origin) — without this,
    # the rate-limit headers below would be sent but silently unreadable by
    # api-client.ts, and the UI would have no way to show remaining chat quota.
    expose_headers=[
        "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Window",
        "X-DailyLimit-Limit", "X-DailyLimit-Remaining", "X-DailyLimit-Reset",
        "X-Ssense-Audit-Remaining", "Retry-After", "X-Server-Time",
    ],
)


@app.middleware("http")
async def add_server_time_header(request: Request, call_next):
    """Network latency & temporal synchronization middleware:
    Injects accurate server epoch milliseconds into every response header so
    client extensions can calibrate clock drift and eliminate HMAC temporal 401s."""
    response = await call_next(request)
    response.headers["X-Server-Time"] = str(int(time.time() * 1000))
    return response


Instrumentator().instrument(app).expose(app, endpoint="/metrics")


# ── Request models ─────────────────────────────────────────────────────────────
class AuditByUrlRequest(BaseModel):
    domain:        str  = Field(..., description="Target website domain")
    policyUrl:     str  = Field(..., description="Direct URL to the privacy policy page")
    force_refresh: bool = Field(False, description="Bypass cache and re-fetch/re-audit")


class AuditByTextRequest(BaseModel):
    """Legacy: extension sends extracted policy text. Still supported."""
    domain:        str  = Field(...)
    policyText:    str  = Field(...)
    force_refresh: bool = Field(False)


class ChatRequest(BaseModel):
    domain:       str = Field(...)
    userPrompt:   str = Field(...)
    responseMode: str = Field("concise")


class RegisterRequest(BaseModel):
    name: Optional[str] = Field(None, max_length=100, description="User full name or display name")
    email: Optional[str] = Field(None, max_length=150, description="User email address")
    google_id: Optional[str] = Field(None, max_length=150, description="Google OAuth/profile identifier")
    avatar_url: Optional[str] = Field(None, max_length=500, description="Google Profile avatar image URL")
    device_name: Optional[str] = Field(None, max_length=100, description="Device hostname or laptop identifier")
    device_id: Optional[str] = Field(None, max_length=100, description="Client-generated unique installation ID")
    platform: Optional[str] = Field(None, max_length=50, description="OS or browser platform")
    invite_code: Optional[str] = Field(None, max_length=100, description="Optional invite code if required")


class GoogleAuthRequest(BaseModel):
    token: str = Field(..., min_length=20, max_length=4096, description="Google OAuth2 access token or OIDC ID token")
    token_type: str = Field("access_token", description="'access_token' or 'id_token'")
    device_name: Optional[str] = Field(None, max_length=100)
    device_id: Optional[str] = Field(None, max_length=100)
    platform: Optional[str] = Field(None, max_length=50)
    invite_code: Optional[str] = Field(None, max_length=100)


class SyncSiteRecord(BaseModel):
    domain: str = Field(..., min_length=1, max_length=253)
    updated_at: int = Field(..., gt=0, description="Epoch ms of last local modification")
    data: Dict[str, Any]


class SyncPrefsRecord(BaseModel):
    updated_at: int = Field(..., gt=0)
    data: Dict[str, Any]


class SyncPushRequest(BaseModel):
    sites: list[SyncSiteRecord] = Field(default_factory=list, max_length=200)
    prefs: Optional[SyncPrefsRecord] = None


class HeartbeatRequest(BaseModel):
    device_id: Optional[str] = Field(None, max_length=100, description="Client-generated unique installation ID")
    device_name: Optional[str] = Field(None, max_length=100, description="Device hostname or laptop identifier")


# ── Shared audit helpers ───────────────────────────────────────────────────────
_DPDP_KEYWORD_PATTERNS = {
    "notice": re.compile(
        r"\b(?:notice|itemized|privacy\s+notice|section\s*5|rule\s*3|eighth\s+schedule|language)\b",
        re.I,
    ),
    "consent": re.compile(
        r"\b(?:consent|purpose|legitimate|opt[-\s]?in|opt[-\s]?out|withdraw(?:al)?|freely\s+given|consent\s+manager)\b",
        re.I,
    ),
    "retention": re.compile(
        r"\b(?:retain(?:ed|ing|s)?|retention|indefinitely|permanently|storage\s+period|log\s+retention|archive[sd]?)\b",
        re.I,
    ),
    "erasure": re.compile(
        r"\b(?:erase|erasure|delete[sd]?|deletion|removal|inactive\s+account|correction|nomination|right\s+to\s+access)\b",
        re.I,
    ),
    "children": re.compile(
        r"\b(?:child|children|minor|minors|underage|under\s+(?:the\s+age\s+of\s+)?18|parental|verifiable\s+consent)\b",
        re.I,
    ),
    "grievance": re.compile(
        r"\b(?:grievance|officer|dpo|nodal|complaint[s]?|appeal[s]?|data\s+protection\s+board|redressal)\b",
        re.I,
    ),
    "cross_border": re.compile(
        r"\b(?:cross[-\s]?border|international|overseas|foreign|non[-\s]?notified|restricted\s+jurisdiction|locali[sz]ation|data\s+transfer[s]?)\b",
        re.I,
    ),
    "security": re.compile(
        r"\b(?:security|breach|safeguard[s]?|encrypt(?:ed|ion)?|incident|processor[s]?|third[-\s]part(?:y|ies)|share[sd]?|disclose[sd]?|broker[s]?|tracker[s]?|pixel[s]?|sdk|cookie[s]?|advertis(?:e|ing|er|ers)?)\b",
        re.I,
    ),
}


# Common abbreviations that a naive "split after . ! ?" regex mistakes for
# sentence ends (privacy policies are full of these: "U.S.", "Inc.", "e.g.",
# "Dept.", statute references like "Sec. 8", etc). Used by
# _split_into_sentences' merge-back pass below.
_SENTENCE_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "eg", "ie",
    "inc", "ltd", "co", "corp", "us", "uk", "eu", "no", "vol", "fig",
    "approx", "dept", "est", "art", "sec", "para", "cl", "govt", "assn",
    "gov", "rev", "std", "reg", "eqn",
}


def _split_into_sentences(text: str) -> list[str]:
    """Regex sentence splitter with an abbreviation-aware merge-back pass.

    A plain `re.split(r'(?<=[.!?])\\s+', text)` treats "the U.S. Department"
    as two sentences ("...the U.S." / "Department..."), which is exactly
    the kind of false sentence-boundary that made the old chunker's
    "sentence-safe" packing less reliable than it looked — every character
    was preserved somewhere, but semantically-connected clauses could still
    land in different chunks. Python regex lookbehind must be fixed-width,
    so a known-abbreviation set can't be built into the split pattern
    directly; instead this splits naively first, then walks the pieces and
    merges a split back together when the preceding fragment ends in a
    known abbreviation, a single-letter initial ("J. Smith"), or a decimal
    number ("3.5 million") — the standard trick for abbreviation-aware
    sentence splitting without a full NLP dependency.
    """
    if not text:
        return []
    raw_parts = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(raw_parts) <= 1:
        return [p for p in raw_parts if p]

    sentences: list[str] = []
    buf = raw_parts[0]
    for part in raw_parts[1:]:
        prev = buf.rstrip()
        # Matches trailing tokens with internal periods too ("U.S", "e.g"),
        # not just a single final word — a plain `[A-Za-z]+\.$` only ever
        # captures the LAST letter run ("S." out of "U.S."), which missed
        # exactly the multi-period abbreviations ("U.S.", "e.g.") most
        # likely to cause a false sentence break in policy text.
        word_match = re.search(r'((?:[A-Za-z]\.)*[A-Za-z]+)\.$', prev)
        is_known_abbrev = False
        if word_match:
            token = word_match.group(1).replace(".", "").lower()
            is_known_abbrev = token in _SENTENCE_ABBREVIATIONS
        is_single_letter_initial = bool(re.search(r'(?:^|\s)[A-Z]\.$', prev))
        is_decimal_number = bool(re.search(r'\d\.$', prev)) and bool(re.match(r'^\d', part))
        if is_known_abbrev or is_single_letter_initial or is_decimal_number:
            buf = f"{buf} {part}"
        else:
            sentences.append(buf)
            buf = part
    sentences.append(buf)
    return sentences


def chunk_policy_text(
    text: str,
    max_chunk_chars: int = 3200,
    overlap_sentences: int = 2,
) -> list[str]:
    """Splits policy text into coherent, sentence-safe segments of at most
    ~max_chunk_chars, with a small trailing-sentence overlap carried into
    the start of the next chunk for cross-boundary context.

    Two-level strategy:
      1. Split on blank-line paragraph boundaries first (`\\n\\s*\\n`) — the
         common case for well-formatted policy text, and it keeps whole
         paragraphs together where possible, which reads more naturally to
         the model than arbitrary sentence-level joins.
      2. Any paragraph that's STILL over max_chunk_chars on its own (a
         single giant run-on paragraph, or — very common for scraped-from-
         HTML policy text — a document with no blank lines separating
         sections at all, which makes step 1 return one giant "paragraph"
         covering the whole document) is subdivided at SENTENCE boundaries
         via `_split_into_sentences`, never mid-sentence and never mid-word.

    Final chunks are then packed by greedily filling up to max_chunk_chars
    from these paragraph/sentence-level units — packing only ever ends a
    chunk exactly between two such units, so no unit (and therefore no
    sentence) is ever split across the max_chunk_chars boundary either.

    `overlap_sentences` (default 2): after chunks are built, the last N
    sentences of chunk i are prepended to chunk i+1, clearly labeled as
    carried-over context. This directly targets the "properly recombined to
    receive the complete context" requirement — without it, a violation
    whose full meaning depends on the sentence immediately before a chunk
    boundary (e.g. "...as described above. This data is retained
    indefinitely.") can read as ambiguous or lose its antecedent when a
    chunk is evaluated in isolation. Set to 0 to disable.
    """
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    # If any individual paragraph exceeds max_chunk_chars, subdivide it at
    # SENTENCE boundaries (never mid-sentence, never mid-word).
    normalized_paragraphs: list[str] = []
    for p in paragraphs:
        if len(p) <= max_chunk_chars:
            normalized_paragraphs.append(p)
        else:
            sub_parts = _split_into_sentences(p)
            buf: list[str] = []
            buf_len = 0
            for part in sub_parts:
                if buf_len + len(part) + 1 > max_chunk_chars and buf:
                    normalized_paragraphs.append(" ".join(buf))
                    buf = [part]
                    buf_len = len(part)
                else:
                    buf.append(part)
                    buf_len += len(part) + 1
            if buf:
                normalized_paragraphs.append(" ".join(buf))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for p in normalized_paragraphs:
        p_len = len(p)
        if current_len + p_len + 2 > max_chunk_chars and current:
            chunks.append("\n\n".join(current))
            current = [p]
            current_len = p_len
        else:
            current.append(p)
            current_len += p_len + 2
    if current:
        chunks.append("\n\n".join(current))

    if overlap_sentences <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = [chunks[0]]
    max_overlap_chars = min(450, max(120, max_chunk_chars // 5))
    for i in range(1, len(chunks)):
        prev_sentences = _split_into_sentences(chunks[i - 1])
        tail_sents = prev_sentences[-overlap_sentences:]
        selected_tail: list[str] = []
        used_len = 0
        for sent in reversed(tail_sents):
            sent = sent.strip()
            if not sent:
                continue
            extra = len(sent) + (1 if selected_tail else 0)
            if selected_tail and used_len + extra > max_overlap_chars:
                break
            selected_tail.append(sent)
            used_len += extra
        tail = " ".join(reversed(selected_tail)).strip()
        if len(tail) > max_overlap_chars:
            clipped = tail[-max_overlap_chars:]
            sp = clipped.find(" ")
            tail = clipped[sp + 1:].strip() if 0 <= sp < len(clipped) - 1 else clipped.strip()
        if tail:
            overlapped.append(
                f"[...continued from previous section, for context: \"{tail}\"]\n\n{chunks[i]}"
            )
        else:
            overlapped.append(chunks[i])
    return overlapped


def _audit_max_chunks_for_profile() -> int:
    """Safety/cost CEILING on how many sections a single audit will evaluate.

    Checks SSENSE_AUDIT_MAX_CHUNKS first (global override), then profile-
    specific SSENSE_AUDIT_MAX_CHUNKS_CPU / _HYBRID / _GPU.
    """
    def _parse_cap(raw: Optional[str], fallback: int) -> int:
        if raw is None or not str(raw).strip():
            return fallback
        try:
            return max(0, int(str(raw).strip()))
        except ValueError:
            return fallback

    global_override = os.getenv("SSENSE_AUDIT_MAX_CHUNKS")
    if global_override is not None and global_override.strip():
        return _parse_cap(global_override, 3)

    if COMPUTE_PROFILE == "cpu":
        return _parse_cap(os.getenv("SSENSE_AUDIT_MAX_CHUNKS_CPU"), 2)
    elif COMPUTE_PROFILE in ("hybrid", "gpu-offload"):
        return _parse_cap(os.getenv("SSENSE_AUDIT_MAX_CHUNKS_HYBRID"), 3)
    return _parse_cap(os.getenv("SSENSE_AUDIT_MAX_CHUNKS_GPU"), 20)


def select_operative_chunks(chunks: list[str], max_chunks: int = 2) -> list[tuple[int, str]]:
    """Selects up to max_chunks policy sections maximizing coverage across distinct
    DPDP statutory categories (notice, consent, retention, erasure, children,
    grievance, cross_border, security) while penalizing near-duplicate chunks.

    Strips any leading overlap-context banner before scoring so carried-over
    context does not inflate a chunk's keyword score or similarity.
    Returns selected (original_index, chunk_text) pairs in document order.
    """
    if max_chunks <= 0:
        return []
    if len(chunks) <= max_chunks:
        return list(enumerate(chunks))

    overlap_banner_re = re.compile(
        r'^\[\.\.\.continued from previous section, for context: ".*?"\]\s*\n\n',
        re.S,
    )
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "your", "our", "you",
        "are", "may", "can", "will", "not", "all", "any", "have", "has", "was",
        "were", "such", "also", "when", "where", "which", "who", "how", "more",
        "into", "than", "then", "they", "them", "their", "its", "been", "being",
    }

    candidates = []
    for idx, c in enumerate(chunks):
        body = overlap_banner_re.sub("", c)
        cats = set()
        density = 0
        for cat, pat in _DPDP_KEYWORD_PATTERNS.items():
            hits = len(pat.findall(body))
            if hits > 0:
                cats.add(cat)
                density += min(hits, 4)
        base_score = len(cats) * 10 + min(density, 24)
        tokens = {
            tok for tok in re.findall(r"[a-z]{3,}", body.lower())
            if tok not in stopwords
        }
        candidates.append((idx, base_score, cats, tokens, c))

    chosen = []
    chosen_indices = set()
    covered_cats = set()

    while len(chosen) < max_chunks:
        best_item = None
        best_key = None
        for item in candidates:
            idx, base_score, cats, tokens, _ = item
            if idx in chosen_indices:
                continue
            new_cats = len(cats - covered_cats)
            max_sim = 0.0
            if tokens and chosen:
                for _, _, _, sel_tokens, _ in chosen:
                    if not sel_tokens:
                        continue
                    union_len = len(tokens | sel_tokens)
                    if union_len > 0:
                        sim = len(tokens & sel_tokens) / union_len
                        if sim > max_sim:
                            max_sim = sim
            # Strongly reward newly covered statutory categories; penalize near-duplicates.
            marginal_score = (new_cats * 25.0) + base_score - (max_sim * 30.0)
            key = (marginal_score, new_cats, base_score, -idx)
            if best_key is None or key > best_key:
                best_key = key
                best_item = item
        if best_item is None:
            break
        chosen.append(best_item)
        chosen_indices.add(best_item[0])
        covered_cats |= best_item[2]

    chosen.sort(key=lambda x: x[0])
    return [(idx, c) for idx, _, _, _, c in chosen]


def recombine_audit_reports(chunk_reports: list[Dict[str, Any]], domain: str) -> Dict[str, Any]:
    """Deterministically (no LLM call) fuses the violations from N flagged
    chunk reports into one deduplicated, congregated DPDP audit report.

    Called by _run_inference only on the subset of chunks that were already
    flagged (score < 100 and/or non-empty violations) — clean chunks are
    filtered out before this function ever sees them, so `chunk_reports`
    here should essentially never be empty and its "no violations survived
    dedup" branch below is a defensive edge case, not the expected path.
    """
    all_violations = []
    reasonings = []

    for r in chunk_reports:
        if not isinstance(r, dict):
            continue
        reasoning = str(r.get("global_legal_reasoning") or "").strip()
        if reasoning and "No explicit, active contradictions" not in reasoning and reasoning not in reasonings:
            reasonings.append(reasoning)
        v_list = r.get("violations")
        if not isinstance(v_list, list):
            continue
        for v in v_list:
            if isinstance(v, dict) and not v.get("omission_check", False):
                all_violations.append(v)

    unique_violations = []
    seen = set()
    for pos, v in enumerate(all_violations):
        vtype = str(v.get("violation_type") or "").strip()
        quote_norm = re.sub(r"[^a-z0-9]", "", str(v.get("evidence_quote") or "").lower())
        if quote_norm:
            key = (vtype, "q", quote_norm)
        else:
            ref_norm = re.sub(r"[^a-z0-9]", "", str(v.get("statute_reference") or "").lower())
            if ref_norm:
                key = (vtype, "r", ref_norm)
            else:
                just_norm = re.sub(r"[^a-z0-9]", "", str(v.get("step_3_semantic_justification") or "").lower())
                key = (vtype, "j", just_norm) if just_norm else (vtype, "pos", str(pos))
        if key in seen:
            continue
        seen.add(key)
        unique_violations.append(v)

    SEVERITY_DEDUCTIONS = {
        "PURPOSE_LIMITATION_VIOLATION": 15,
        "CONSENT_NOT_FREE_OR_SPECIFIC": 15,
        "CONSENT_MECHANICS_VIOLATION": 15,
        "CROSS_BORDER_TRANSFER_VIOLATION": 15,
        "SDF_DATA_LOCALIZATION_VIOLATION": 15,
        "CHILD_CONSENT_VIOLATION": 15,
        "LEGITIMATE_USES_ABUSE": 12,
        "NOTICE_INADEQUATE": 10,
        "DATA_RETENTION_LIMIT_EXCEEDED": 10,
        "SECURITY_SAFEGUARDS_MISSING": 10,
        "GRIEVANCE_REDRESSAL_INADEQUATE": 10,
        "PROCESSOR_ACCOUNTABILITY_VIOLATION": 10,
    }

    if not unique_violations:
        # Edge case only: every input here was pre-flagged by _run_inference,
        # so ending up with zero violations after dedup means the flagged
        # chunks' violations were all omission_check entries filtered out
        # above. 100 matches the model's own convention for a clean result
        # (see tests/test_server_security.py) rather than an arbitrary
        # different number for this path.
        dpdp_trust_score = 100
        subtlety_score = 0
        global_reasoning = (
            f"Comprehensive multi-section forensic audit of {domain} under the DPDP Act 2023 "
            "and DPDP Rules 2025 revealed no active statutory contradictions in operative policy text."
        )
    else:
        deduction = sum(SEVERITY_DEDUCTIONS.get(str(v.get("violation_type") or ""), 8) for v in unique_violations)
        dpdp_trust_score = max(5, 100 - deduction)
        subtlety_vals = []
        for chunk_r in chunk_reports:
            if not isinstance(chunk_r, dict):
                continue
            raw_sub = chunk_r.get("subtlety_score")
            if raw_sub is None or isinstance(raw_sub, bool):
                continue
            try:
                subtlety_vals.append(int(raw_sub))
            except (TypeError, ValueError):
                continue
        subtlety_score = max(subtlety_vals, default=0)
        subtlety_score = max(0, min(100, subtlety_score))

        violation_names = ", ".join(
            str(v.get("violation_type") or "UNKNOWN").replace("_", " ").title()
            for v in unique_violations
        )
        reasons_text = " ".join(reasonings[:2]) if reasonings else ""
        global_reasoning = (
            f"Forensic audit of {domain} across operative legal sections identified {len(unique_violations)} "
            f"statutory violation(s) under the DPDP Act 2023: {violation_names}. {reasons_text}"
        ).strip()

    # Merge explainability if present
    merged_explainability = None
    explainabilities = [
        r.get("explainability")
        for r in chunk_reports
        if isinstance(r, dict) and isinstance(r.get("explainability"), dict)
    ]
    if explainabilities:
        method = explainabilities[0].get("method", "SHAP")
        features = []
        seen_features = set()
        for x in explainabilities:
            raw_features = x.get("features")
            if not isinstance(raw_features, list):
                continue
            for f in raw_features:
                if not isinstance(f, dict):
                    continue
                feature_name = str(f.get("feature") or "").lower()
                if feature_name and feature_name not in seen_features:
                    seen_features.add(feature_name)
                    features.append(f)
        if features:
            merged_explainability = {"method": method, "features": features}

    final_report = {
        "global_legal_reasoning": global_reasoning,
        "violations": unique_violations,
        "dpdp_trust_score": dpdp_trust_score,
        "subtlety_score": subtlety_score,
    }

    if merged_explainability:
        final_report["explainability"] = merged_explainability

    return final_report


# DPDP Act 2023 violation taxonomy injected into the prompt to anchor the model's
# attention on specific statutory categories. This is a SOTA "taxonomy-anchored CoT"
# technique that eliminates the need for retraining by making the output schema
# explicit in the prompt itself. The model was fine-tuned on this schema, so
# naming the exact violation types activates the correct attention heads.
_DPDP_VIOLATION_TAXONOMY = """
VIOLATION TYPES (evaluate EACH exact enum from the DPDP Act 2023 & DPDP Rules 2025):
1. PURPOSE_LIMITATION_VIOLATION (Sec 4): Vague, incompatible, or unrelated secondary commercial processing beyond stated lawful purpose.
2. CONSENT_NOT_FREE_OR_SPECIFIC (Sec 6(1)): Bundled, coerced, pre-ticked, implied-by-browsing, or non-specific consent.
3. LEGITIMATE_USES_ABUSE (Sec 7): Claims GDPR "legitimate interest" or misuses statutory legitimate-use exceptions for commercial tracking/ads.
4. NOTICE_INADEQUATE (Sec 5, Rule 3): Claims processing without clear itemized notice of data categories and purposes.
5. DATA_RETENTION_LIMIT_EXCEEDED (Sec 8(7), Rule 8): Indefinite/permanent retention or refusal to erase data after purpose ends (excluding PMLA/RBI/SEBI/tax legal mandates).
6. ERASURE_NOTICE_PERIOD_VIOLATION (Rule 8(2)): Deletes/de-identifies inactive accounts without required advance notice.
7. LOG_RETENTION_MANDATE_VIOLATION (Rule 8(3)): Deletes required security/access logs before the mandatory 1-year retention floor.
8. CHILD_CONSENT_VIOLATION (Sec 9, Rules 10-12): Processes, tracks, monitors, or targets children (<18) without verifiable parental consent (do NOT flag adults-only policies).
9. SECURITY_SAFEGUARDS_MISSING (Sec 8(5), Rule 6): Disclaims or refuses reasonable technical/organizational security safeguards.
10. GRIEVANCE_REDRESSAL_INADEQUATE (Sec 13, Rule 9): Denies a Grievance Officer/contact mechanism or states complaints are ignored.
11. BREACH_NOTIFICATION_FAILURE (Sec 8(6), Rule 7): Refuses or delays mandatory breach notice to the Board and affected Data Principals.
12. PROCESSOR_ACCOUNTABILITY_VIOLATION (Sec 8(2)): Disclaims liability or contractual safeguards for third-party Data Processors.
13. SDF_OBLIGATIONS_MISSING (Sec 10, Rule 13): Significant Data Fiduciary disclaims mandatory DPO, audit, or DPIA duties (do NOT flag non-SDFs).
14. SDF_DATA_LOCALIZATION_VIOLATION (Sec 10(2), Rule 13(4)): Significant Data Fiduciary violates India data-localization orders.
15. CROSS_BORDER_TRANSFER_VIOLATION (Sec 16, Rule 15): Transfers data to Central-Government-restricted/non-notified jurisdictions or indefinitely to foreign brokers.
16. CONSENT_MANAGER_OBSTRUCTION (Sec 6(7)-(9), Rule 4): Blocks or refuses requests routed via registered Consent Managers.
17. LANGUAGE_ACCESSIBILITY (Sec 5(3), Rule 3): Refuses notice availability in English and Eighth Schedule languages.
18. ALGORITHMIC_PROFILING_SDF (Sec 10(2), Rule 13): Significant Data Fiduciary uses opaque/unassessed automated profiling risking harm.
19. RIGHTS_IMPLEMENTATION_VIOLATION (Sec 11-12, Rule 14): Restricts or charges unreasonable barriers for access, correction, erasure, or nomination rights.
20. DATA_ACCURACY_COMPLETENESS_VIOLATION (Sec 8(3)): Refuses accuracy/completeness obligations for data used in decisions or disclosures.
21. BOARD_COMPLIANCE_VIOLATION (Sec 27-28, Sec 33): States refusal to cooperate with Data Protection Board inquiries or directions.
22. PENALTY_AVOIDANCE (Sec 33, Sec 14): Attempts to shift fiduciary liability/penalties onto users or waive statutory obligations.
23. APPEAL_PROCESS_VIOLATION (Sec 29): Purports to waive or block statutory appeal rights against Board orders.
24. SCOPE_APPLICATION_EVASION (Sec 3): Claims exemption from DPDP despite processing digital personal data in/targeted at India.
25. ILLEGAL_EXEMPTION_CLAIM (Sec 17): Claims an unauthorized statutory exemption without legal basis.
26. CONSENT_MECHANICS_VIOLATION (Sec 6(4)-(6)): Makes consent withdrawal harder than giving it, penalizes withdrawal, or refuses withdrawal.

RULES:
- Flag ONLY ACTIVE, AFFIRMATIVE claims in the text (`omission_check: false`). Do NOT flag silence on conditional duties (children, SDF, localization). Respect PMLA/RBI/SEBI/tax retention safe harbors under Sec 8(7)/17.
- Provide an exact verbatim `evidence_quote` (>20 chars) copied from the policy text.
- Set `statute_reference` to the governing DPDP Section or Rule (e.g. "Section 9(1)", "Rule 8(3)").
- Valid `network_action` enums: BLOCK_THIRD_PARTY, STRIP_TELEMETRY_HEADER, SPOOF_HARDWARE_API, INJECT_GPC_SIGNAL, WARN_USER_ONLY.
"""


def _build_audit_prompt(domain: str, clean_text: str, prompt_mode: Optional[str] = None) -> str:
    """Builds the DPDP audit prompt in one of two env-configurable modes:

    - 'compact': Exact 1-line system prompt & user header matching
      ml/data-forge/gan_forge.py SFT/DPO training format for the existing LoRA
      adapter. Default when SSENSE_USE_ADAPTER is enabled (default '1').
    - 'structured': Taxonomy-anchored CoT with all 26 DPDP violation enums +
      explicit 4-key JSON template showing all 9 required violation fields.
      Default when SSENSE_USE_ADAPTER=0.

    Controlled via SSENSE_AUDIT_PROMPT_MODE ('structured' | 'compact').
    """
    if prompt_mode is None:
        import os as _os
        env_mode = _os.getenv("SSENSE_AUDIT_PROMPT_MODE", "").strip()
        if env_mode:
            prompt_mode = env_mode
        else:
            use_adapter_raw = _os.getenv("SSENSE_USE_ADAPTER", "1").strip().lower()
            use_adapter = use_adapter_raw not in ("0", "false", "no", "off")
            prompt_mode = "compact" if use_adapter else "structured"
    mode = str(prompt_mode).strip().lower()
    if mode not in ("structured", "compact"):
        mode = "structured"

    if COMPUTE_PROFILE == "cpu":
        max_chars = 2400
    elif COMPUTE_PROFILE in ("hybrid", "gpu-offload"):
        max_chars = 3600
    else:
        max_chars = 5000
    policy_slice = clean_text[:max_chars].strip()

    if mode == "compact":
        sys_msg = (
            "You are an expert Indian legal AI auditor. "
            "Output ONLY valid JSON matching the DPDP schema."
        )
        user_msg = (
            "Perform a forensic legal audit of the following Privacy Policy text under the "
            "Digital Personal Data Protection (DPDP) Act 2023 and DPDP Rules 2025. "
            "Output strictly valid JSON matching the schema.\n\n"
            f"## Privacy Policy\n{policy_slice}"
        )
        return (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    sys_msg = (
        "You are an expert DPDP Act 2023 forensic legal auditor. "
        "Analyze the provided corporate privacy policy SECTION for statutory violations under the "
        "Digital Personal Data Protection Act 2023 and DPDP Rules 2025. "
        "Follow these rules STRICTLY:\n"
        "1. Only flag ACTIVE, AFFIRMATIVE claims in the policy text (omission_check must be false).\n"
        "2. A verbatim evidence_quote (>20 chars) MUST be present for every violation.\n"
        "3. Set dpdp_trust_score to 100 if compliant; otherwise start at 100 and deduct 8-15 per violation (minimum 5).\n"
        "4. Output ONLY a valid JSON object matching this EXACT top-level structure (use 'violations', never 'violation_details' or flat root keys; include ALL 9 required fields in every violation object; no markdown, no extra text):\n"
        '{"global_legal_reasoning": "...", "violations": [{"step_1_active_claim_analysis": "...", "step_2_statute_match": "...", "omission_check": false, "step_3_semantic_justification": "...", "statute_reference": "Section X", "violation_type": "...", "evidence_quote": "...", "network_action": "WARN_USER_ONLY", "offending_entities": []}], "dpdp_trust_score": 100, "subtlety_score": 0}'
    )
    user_msg = (
        f"[POLICY TO AUDIT: {domain}]\n\n"
        f"{_DPDP_VIOLATION_TAXONOMY}\n"
        f"[POLICY TEXT SECTION]:\n{policy_slice}"
    )
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n{{\n"
    )


def translate_audit_for_prompt(report: Dict[str, Any]) -> str:
    """Compact statutory summary injected into chat prompts.
    Computed ONCE after inference and stored in audit_store.chat_context."""
    audit_status = report.get("audit_status", "complete")
    score = report.get("dpdp_trust_score")
    violations = report.get("violations") or []
    if score is None or audit_status in ("timeout", "error"):
        err = report.get("audit_error") or "audit did not complete"
        return f"Audit incomplete ({audit_status}): {err}. No compliance score assigned."
    prefix = "" if audit_status == "complete" else f"[PARTIAL/{audit_status.upper()}] "
    if not violations:
        return f"{prefix}Score: {score}/100 (Compliant, no critical violations found)."

    max_v = 6 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 10
    ev_len = 50 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 80
    parts = [f"{prefix}Score: {score}/100 | {len(violations)} Violation(s):"]
    for i, v in enumerate(violations[:max_v], 1):
        vtype = v.get("violation_type", "Unknown").replace("_", " ").title()
        ref   = v.get("statute_reference", "DPDP")
        ev    = v.get("evidence_quote", "").strip()[:ev_len]
        if ev:
            parts.append(f'{i}. {ref} {vtype}: "{ev}"')
        else:
            parts.append(f"{i}. {ref} {vtype}")
    return "\n".join(parts)


def _audit_response(source: str, report: Dict[str, Any], meta: Optional[Dict] = None) -> Dict:
    age_days = meta.get("age_days") if meta else None
    cache_age_hours = round(float(age_days) * 24.0, 1) if age_days is not None else 0.0
    return {
        "source":           source,
        "data":             report,
        "cached_at":        meta.get("cached_at") if meta else None,
        "age_days":         age_days,
        "cache_age_hours":  cache_age_hours,
        "policy_url":       meta.get("policy_url", "") if meta else "",
    }


# ── Audit-chunk concurrency bound (separate from InferenceQueue) ───────────
# _run_inference can fan ONE admitted audit request out to up to
# _audit_max_chunks_for_profile() (default 20 on GPU) concurrent
# generate_audit() calls via asyncio.gather. The InferenceQueue
# (memory_orchestrator.py) only counts REQUESTS, not the individual vLLM
# sequences a request produces internally — so N concurrently-admitted audit
# requests, each fanning out to ~20 chunks, could ask vLLM's scheduler for
# up to N*20 sequences at once. vLLM won't crash (its own scheduler just
# queues what doesn't fit in max_num_seqs), but that burst competes for the
# same batch slots as chat's decode steps, which IS a latency risk for the
# 10k+-concurrent-chat surface this server also has to serve well. This
# semaphore caps the TOTAL number of audit chunk-generations in flight
# across ALL audit requests globally, independent of how many requests the
# InferenceQueue has admitted — leaving the rest of vLLM's max_num_seqs
# budget free for chat. Sized conservatively relative to max_num_seqs (256
# default on GPU) so chat is never starved by an audit burst; raise only if
# you've confirmed audit throughput is the bottleneck for your traffic, not
# chat latency.
_audit_chunk_semaphore: Optional[asyncio.Semaphore] = None


def _get_audit_chunk_semaphore() -> asyncio.Semaphore:
    global _audit_chunk_semaphore
    if _audit_chunk_semaphore is None:
        if COMPUTE_PROFILE == "cpu":
            default_limit = "1"
        elif COMPUTE_PROFILE in ("hybrid", "gpu-offload"):
            default_limit = "1"
        else:
            default_limit = "32"
        limit = int(os.getenv("SSENSE_AUDIT_MAX_CONCURRENT_CHUNKS", default_limit))
        _audit_chunk_semaphore = asyncio.Semaphore(limit)
    return _audit_chunk_semaphore


async def _run_inference(domain: str, clean_text: str, raw_policy_for_scl: str = "") -> Dict[str, Any]:
    """Run the audit model across policy chunks and combine into one report.

    Design (matches how the audit LoRA was actually fine-tuned — one policy
    chunk in, one probabilistic score + chain-of-thought out — rather than
    asking it to perform a task shape it never saw in training):

      1. Split the policy into sentence-safe, appropriately-sized chunks
         (chunk_policy_text — unchanged from the previous round: no sentence
         cut in half, small cross-boundary overlap for context).
      2. Run EVERY chunk within the coverage cap through the model
         INDEPENDENTLY and concurrently — each chunk gets its own isolated
         score + reasoning, exactly the input/output shape the model was
         trained on. No chunk's output is shown to the model as input to
         another call.
      3. Discard every chunk that came back clean (dpdp_trust_score == 100,
         no violations) — a clean chunk contributes nothing to the final
         report and including its boilerplate "no issues found" reasoning
         would only dilute the reasoning of the chunks that actually found
         something.
      4. If NO chunk found anything, the policy is clean — return that
         directly, no further processing.
      5. If any chunk scored below 100, deterministically (in Python, NOT
         via another LLM call) merge the violations from every such chunk
         into one congregated violations list, dedup, and recompute a
         combined trust score from the full merged violation set.

    Why no second LLM "consolidation" pass: the audit LoRA adapter was
    fine-tuned specifically for (policy text) -> (score, CoT) — a
    single-chunk, single-pass task. Feeding it a synthetic prompt built from
    its own prior JSON outputs ("here are N sections' findings, reconcile
    them") is a task shape it never saw in training. Greedy decoding
    (temperature=0.0, already the default in engine.py) makes THAT specific
    generation deterministic, but deterministic-and-out-of-distribution is
    still unreliable — it just fails the same way every time instead of
    randomly. A second generative pass was tried in an earlier iteration of
    this pipeline and is deliberately removed: merging is now pure,
    auditable Python logic over model outputs the model actually knows how
    to produce, which also means one less LLM call (and one less unit of
    GPU contention against chat) per multi-chunk audit.
    """
    if COMPUTE_PROFILE == "cpu":
        chunk_size = 1800
        overlap = 1
    elif COMPUTE_PROFILE in ("hybrid", "gpu-offload"):
        chunk_size = 2800
        overlap = 2
    else:
        chunk_size = 3200
        overlap = 2

    import os as _os
    use_multi_layer = _os.getenv("SSENSE_USE_MULTI_LAYER", "0").strip().lower() in ("1", "true", "yes", "on")
    if use_multi_layer:
        from clause_router import (
            clean_policy_prose,
            route_policy_buckets,
            load_dpdp_bucket_statutes,
            build_focused_bucket_prompt,
            verify_and_merge_findings,
        )
        from statutory_engine import evaluate_statutory_compliance

        full_policy = raw_policy_for_scl or clean_text
        cleaned = clean_policy_prose(clean_text)
        stat_report = evaluate_statutory_compliance(full_policy, domain=domain)
        stat_tagged = dict(stat_report)
        stat_tagged["source"] = "statutory_engine"

        max_eval_buckets = min(5, max(0, _audit_max_chunks_for_profile()))
        all_buckets = route_policy_buckets(cleaned, max_chars_per_bucket=chunk_size, max_buckets=5)
        total_buckets = len(all_buckets)
        selected_buckets = (
            route_policy_buckets(cleaned, max_chars_per_bucket=chunk_size, max_buckets=max_eval_buckets)
            if 0 < max_eval_buckets < total_buckets
            else (all_buckets if max_eval_buckets > 0 else [])
        )
        statutes_map = load_dpdp_bucket_statutes()
        semaphore = _get_audit_chunk_semaphore()

        async def _run_bucket(bucket: Dict[str, Any]) -> Dict[str, Any]:
            prompt = build_focused_bucket_prompt(domain, bucket, statutes_map=statutes_map)
            req_id = str(uuid.uuid4())
            try:
                async with semaphore:
                    await asyncio.sleep(0.02)
                    raw = await asyncio.wait_for(
                        llm_engine.generate_audit(
                            request_id=req_id,
                            prompt=prompt,
                            schema=get_dpdp_schema(),
                            max_tokens=AUDIT_MAX_TOKENS,
                        ),
                        timeout=AUDIT_CHUNK_TIMEOUT_S,
                    )
                rep = validate_and_repair_report(raw)
                rep["source"] = "slm"
                rep["bucket_id"] = bucket.get("bucket_id", "")
                rep["bucket_chars"] = bucket.get("chars", 0)
                return rep
            except asyncio.TimeoutError:
                return {"_status": "timeout", "_error": f"Bucket '{bucket.get('bucket_id')}' timed out after {AUDIT_CHUNK_TIMEOUT_S}s"}
            except Exception as e:
                return {"_status": "error", "_error": str(e)}

        raw_bucket_results = await asyncio.gather(*[_run_bucket(b) for b in selected_buckets], return_exceptions=True)
        slm_reports: list[Dict[str, Any]] = []
        n_timed_out = 0
        n_failed = 0
        for res in raw_bucket_results:
            if isinstance(res, dict) and res.get("_status") == "timeout":
                n_timed_out += 1
            elif isinstance(res, dict) and res.get("_status") == "error":
                n_failed += 1
            elif isinstance(res, dict):
                slm_reports.append(res)
            elif isinstance(res, Exception):
                n_failed += 1

        scl_base = {"global_legal_reasoning": "", "violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}
        scl_report = apply_statutory_compliance_layer(scl_base, full_policy, domain)
        scl_tagged = dict(scl_report)
        scl_tagged["source"] = "scl_regex"

        merged = verify_and_merge_findings(
            policy_text=full_policy,
            domain=domain,
            layer_reports=[stat_tagged, scl_tagged, *slm_reports],
        )
        n_succeeded = len(slm_reports)
        truncated = len(selected_buckets) < total_buckets
        partial_failure = (n_failed > 0 or n_timed_out > 0)
        if not full_policy.strip():
            ml_status = "incomplete"
            merged["dpdp_trust_score"] = None
            merged["subtlety_score"] = None
        elif partial_failure:
            ml_status = "incomplete"
        elif truncated:
            ml_status = "partial"
        else:
            ml_status = "complete"
        merged["audit_status"] = ml_status
        merged["chunks_total"] = total_buckets
        merged["chunks_audited"] = len(selected_buckets)
        merged["coverage_complete"] = (total_buckets > 0 and n_succeeded >= total_buckets)
        merged["truncated"] = truncated
        merged["coverage_pct"] = (
            round(min(100.0, (n_succeeded / total_buckets) * 100.0), 1)
            if total_buckets > 0 else 0.0
        )
        merged["coverage"].update({
            "chunks_total": total_buckets,
            "chunks_audited": len(selected_buckets),
            "chunks_skipped": max(0, total_buckets - len(selected_buckets)),
            "chunks_succeeded": n_succeeded,
            "chunks_failed": n_failed,
            "chunks_timed_out": n_timed_out,
            "coverage_complete": merged["coverage_complete"],
            "truncated": truncated,
            "coverage_pct": merged["coverage_pct"],
            "compute_profile": COMPUTE_PROFILE,
            "pipeline_mode": "multi_layer",
        })
        return merged

    chunks = chunk_policy_text(clean_text, max_chunk_chars=chunk_size, overlap_sentences=overlap)
    max_eval_chunks = _audit_max_chunks_for_profile()
    chunks_total = len(chunks)

    def _attach_coverage(
        report: Dict[str, Any],
        audited_indices: list[int],
        chunks_succeeded: int,
        chunks_failed: int,
        chunks_timed_out: int,
        audit_status: str,
        audit_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        chunks_audited = len(audited_indices)
        coverage_complete = (chunks_total > 0 and chunks_succeeded >= chunks_total)
        truncated = chunks_audited < chunks_total
        effective_status = "partial" if (audit_status == "complete" and truncated) else audit_status
        coverage_pct = (
            round(min(100.0, (chunks_succeeded / chunks_total) * 100.0), 1)
            if chunks_total > 0 else 0.0
        )
        updated = dict(report)
        updated["audit_status"] = effective_status
        if audit_error:
            updated["audit_error"] = audit_error
        updated["chunks_total"] = chunks_total
        updated["chunks_audited"] = chunks_audited
        updated["coverage_complete"] = coverage_complete
        updated["truncated"] = truncated
        updated["coverage_pct"] = coverage_pct
        updated["coverage"] = {
            "chunks_total": chunks_total,
            "chunks_audited": chunks_audited,
            "chunks_skipped": max(0, chunks_total - chunks_audited),
            "chunks_succeeded": chunks_succeeded,
            "chunks_failed": chunks_failed,
            "chunks_timed_out": chunks_timed_out,
            "audited_chunk_indices": list(audited_indices),
            "coverage_complete": coverage_complete,
            "truncated": truncated,
            "coverage_pct": coverage_pct,
            "compute_profile": COMPUTE_PROFILE,
        }
        return updated

    if chunks_total == 0:
        empty_report = {
            "global_legal_reasoning": f"Audit of {domain} could not proceed: policy text was empty.",
            "violations": [],
            "dpdp_trust_score": None,
            "subtlety_score": None,
        }
        return _attach_coverage(empty_report, [], 0, 0, 0, "incomplete", "Empty policy text")

    if chunks_total > max_eval_chunks:
        cap_env_suffix = (
            "CPU" if COMPUTE_PROFILE == "cpu"
            else ("HYBRID" if COMPUTE_PROFILE in ("hybrid", "gpu-offload") else "GPU")
        )
        print(f"⚠️  [Audit/Pipeline] {domain}: policy split into {chunks_total} sections, "
              f"exceeding the {max_eval_chunks}-section cap for the '{COMPUTE_PROFILE}' profile. "
              f"Evaluating the {max_eval_chunks} highest statutory-keyword-density sections; "
              f"{chunks_total - max_eval_chunks} section(s) will NOT be evaluated this pass. "
              f"Raise SSENSE_AUDIT_MAX_CHUNKS_{cap_env_suffix} "
              f"for full coverage of unusually long policies.")
        selected = select_operative_chunks(chunks, max_chunks=max_eval_chunks)
    else:
        selected = list(enumerate(chunks))

    selected_indices = [idx for idx, _ in selected]
    if not selected:
        no_sel_report = {
            "global_legal_reasoning": f"Audit of {domain} selected 0 policy sections for inference.",
            "violations": [],
            "dpdp_trust_score": None,
            "subtlety_score": None,
        }
        return _attach_coverage(no_sel_report, [], 0, 0, 0, "incomplete", "No chunks selected (max_chunks <= 0)")

    print(f"📊 [Audit/Pipeline] {domain}: {len(clean_text)} chars → {chunks_total} section(s); evaluating {len(selected)} of them ({'full coverage' if len(selected) == chunks_total else 'capped'})...")

    semaphore = _get_audit_chunk_semaphore()

    async def _run_one(chunk_text: str) -> Dict[str, Any]:
        prompt = _build_audit_prompt(domain, chunk_text)
        req_id = str(uuid.uuid4())
        try:
            async with semaphore:
                # Yield event loop briefly so any concurrent chat request waiting for engine can be scheduled
                await asyncio.sleep(0.02)
                raw = await asyncio.wait_for(
                    llm_engine.generate_audit(
                        request_id=req_id,
                        prompt=prompt,
                        schema=get_dpdp_schema(),
                        max_tokens=AUDIT_MAX_TOKENS,
                    ),
                    timeout=AUDIT_CHUNK_TIMEOUT_S,
                )
            return validate_and_repair_report(raw)
        except asyncio.TimeoutError:
            print(f"⏱️ [Audit/Pipeline] Chunk inference for {domain} timed out after {AUDIT_CHUNK_TIMEOUT_S}s.")
            return {
                "_status": "timeout",
                "_error": f"Chunk inference timed out after {AUDIT_CHUNK_TIMEOUT_S}s",
            }
        except Exception as e:
            print(f"⚠️ [Audit/Pipeline] Chunk inference error for {domain}: {e}")
            return {
                "_status": "error",
                "_error": str(e),
            }

    # return_exceptions=True: a single chunk error doesn't cancel the other
    # N-1 in-flight requests.
    raw_results = await asyncio.gather(*[_run_one(text) for _, text in selected], return_exceptions=True)

    chunk_reports: list[Dict[str, Any]] = []
    timeout_errors: list[str] = []
    other_errors: list[str] = []
    for r in raw_results:
        if isinstance(r, dict) and r.get("_status") == "timeout":
            timeout_errors.append(r.get("_error", "timeout"))
        elif isinstance(r, dict) and r.get("_status") == "error":
            other_errors.append(r.get("_error", "error"))
        elif isinstance(r, dict):
            chunk_reports.append(r)
        elif isinstance(r, Exception):
            other_errors.append(str(r))

    n_succeeded = len(chunk_reports)
    n_timed_out = len(timeout_errors)
    n_failed = len(other_errors)
    if n_failed or n_timed_out:
        print(
            f"⚠️  [Audit/Pipeline] {domain}: {n_succeeded} succeeded, "
            f"{n_timed_out} timed out, {n_failed} errored."
        )

    if not chunk_reports:
        # Honest failure: do NOT fabricate a trust score (e.g. 75/70/50).
        if n_timed_out > 0 and n_failed == 0:
            fail_status = "timeout"
            fail_reason = f"All {n_timed_out} chunk(s) timed out after {AUDIT_CHUNK_TIMEOUT_S}s."
        else:
            fail_status = "error"
            sample_err = (other_errors or timeout_errors or ["unknown error"])[0]
            fail_reason = f"Inference failed ({n_timed_out} timeout(s), {n_failed} error(s)): {sample_err}"
        bare_failure = {
            "audit_status": fail_status,
            "audit_error": fail_reason,
            "global_legal_reasoning": (
                f"Audit of {domain} did not complete ({fail_status}): {fail_reason} "
                "No compliance score was assigned."
            ),
            "violations": [],
            "dpdp_trust_score": None,
            "subtlety_score": None,
        }
        bare_failure = _attach_coverage(
            bare_failure, selected_indices, n_succeeded, n_failed, n_timed_out, fail_status, fail_reason
        )
        # SCL still surfaces any explicit textual violations without fabricating a numeric score.
        return apply_statutory_compliance_layer(bare_failure, raw_policy_for_scl or clean_text, domain)

    partial_failure = (n_failed > 0 or n_timed_out > 0)
    final_status = "incomplete" if partial_failure else "complete"
    partial_err = (
        f"Partial audit: {n_timed_out} chunk(s) timed out and {n_failed} chunk(s) errored."
        if partial_failure else None
    )

    # Keep only chunks that found something — "good portions are removed".
    flagged_reports = [
        r for r in chunk_reports
        if (r.get("dpdp_trust_score") is not None and r.get("dpdp_trust_score") < 100)
        or bool(r.get("violations"))
    ]

    print(f"📊 [Audit/Pipeline] {domain}: {len(flagged_reports)}/{len(chunk_reports)} "
          f"section(s) flagged (score < 100 and/or violations found); "
          f"{'congregating their violations' if flagged_reports else 'no violations in evaluated sections'}.")

    if not flagged_reports:
        if partial_failure:
            bare_clean = {
                "global_legal_reasoning": (
                    f"Partial audit of {domain}: {n_succeeded} of {chunks_total} policy section(s) "
                    f"completed with no violations found, while {n_timed_out} timed out and "
                    f"{n_failed} failed. No compliance score was assigned."
                ),
                "violations": [],
                "dpdp_trust_score": None,
                "subtlety_score": None,
            }
        else:
            bare_clean = {
                "global_legal_reasoning": (
                    f"Forensic audit of {domain} under the DPDP Act 2023 and DPDP Rules 2025 "
                    f"revealed no active statutory contradictions across {len(chunk_reports)} "
                    f"of {chunks_total} policy section(s) evaluated."
                ),
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            }
        bare_clean = _attach_coverage(
            bare_clean, selected_indices, n_succeeded, n_failed, n_timed_out, final_status, partial_err
        )
        return apply_statutory_compliance_layer(bare_clean, raw_policy_for_scl or clean_text, domain)

    # Deterministic congregation of violations from ONLY the flagged sections.
    model_report = recombine_audit_reports(flagged_reports, domain)
    if partial_failure:
        # Preserve surfaced violations from succeeded chunks without fabricating a complete score.
        model_report["dpdp_trust_score"] = None
        model_report["subtlety_score"] = None
        model_report["global_legal_reasoning"] = (
            f"Partial audit of {domain}: {n_succeeded} of {chunks_total} policy section(s) "
            f"completed ({n_timed_out} timed out, {n_failed} failed); surfaced "
            f"{len(model_report.get('violations', []))} violation(s) from completed sections. "
            "No final compliance score was assigned."
        )
    model_report = _attach_coverage(
        model_report, selected_indices, n_succeeded, n_failed, n_timed_out, final_status, partial_err
    )

    # ── Statutory Compliance Layer (SCL) ────────────────────────────────────
    return apply_statutory_compliance_layer(model_report, raw_policy_for_scl or clean_text, domain)


@asynccontextmanager
async def _admitted():
    """
    Wraps the actual GPU-bound inference call in the manual admission queue
    (see InferenceQueue in memory_orchestrator.py). Raises HTTPException(503)
    with a Retry-After header — rather than letting QueueSaturatedError
    propagate as a raw 500 — if the wait line is already full or a slot
    never opened up within the configured timeout.
    """
    try:
        await memory_orchestrator.inference_queue.admit()
    except QueueSaturatedError as e:
        raise HTTPException(
            status_code=503,
            detail="Server queue saturated. Retry shortly.",
            headers={"Retry-After": str(e.retry_after)},
        )
    try:
        yield
    finally:
        memory_orchestrator.inference_queue.release()


def _is_admin_request(request: Request) -> bool:
    """Checks explicit admin token, admin API key, or gated loopback/test access."""
    admin_token = os.getenv("SSENSE_ADMIN_TOKEN", "").strip()
    req_token = request.headers.get("X-Ssense-Admin-Token", "").strip()
    if admin_token and req_token and secrets.compare_digest(req_token, admin_token):
        return True

    api_key = request.headers.get("X-Ssense-API-Key", "").strip()
    if api_key:
        user = user_store.get_user_by_api_key(api_key)
        if user and user.get("role") == "admin":
            return True

    client_ip = get_client_ip(request)
    is_prod = os.getenv("SSENSE_ENV", "development").strip().lower() == "production"
    if client_ip == "testclient" and not is_prod:
        return True

    allow_localhost = os.getenv("SSENSE_ALLOW_LOCALHOST_ADMIN", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )
    if allow_localhost and client_ip in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


# ── Health ─────────────────────────────────────────────────────────────────────
@app.get("/health", tags=["Health"])
async def health(request: Request):
    engine_ready = llm_engine is not None
    is_prod = os.getenv("SSENSE_ENV", "development").strip().lower() == "production"
    payload: Dict[str, Any] = {
        "status":       "online" if engine_ready else "degraded",
        "engine_ready": engine_ready,
        "timestamp":    int(time.time()),
    }
    if not is_prod or _is_admin_request(request):
        cache_stats = await audit_store.stats()
        q = memory_orchestrator.inference_queue
        payload.update({
            "backend":         getattr(llm_engine, "backend", "vllm") if engine_ready else None,
            "compute_profile": getattr(llm_engine, "compute_profile", COMPUTE_PROFILE),
            "active_jobs":     q.in_flight,
            "queue_waiting":   q.waiting,
            "max_concurrent":  q.max_concurrent,
            "max_queue":       q.max_waiting,
            "rag_ready":       rag_engine.is_ready,
            "audit_cache":     cache_stats,
        })
        if engine_ready and hasattr(llm_engine, "partition_info") and llm_engine.partition_info:
            payload["partition_info"] = llm_engine.partition_info
    status_code = 200 if engine_ready else 503
    return JSONResponse(status_code=status_code, content=payload)


_status_memo: Optional[Dict[str, Any]] = None
_status_memo_time: float = 0.0

@app.get("/v1/status", tags=["Health"])
async def status_probe():
    """
    Lightweight status probe for high-frequency client heartbeats and monitoring.
    Memoized for 5 seconds to support 10k+ concurrent clients without DB/engine overhead.
    """
    global _status_memo, _status_memo_time
    now = time.time()
    if _status_memo and (now - _status_memo_time) < 5.0:
        return _status_memo

    q = memory_orchestrator.inference_queue
    cache_stats = await audit_store.stats()
    _status_memo = {
        "online": True,
        "status": "ready" if (llm_engine is not None) else "starting",
        "cached_domains": cache_stats.get("total_cached_domains", 0),
        "queue_depth": q.waiting,
        "in_flight": q.in_flight,
        "model_loaded": llm_engine is not None,
        "active_sessions": multi_user_session_manager.active_session_count,
        "timestamp": int(now),
    }
    _status_memo_time = now
    return _status_memo


# ── Auth & Handshake Endpoints ───────────────────────────────────────────────
@app.get("/v1/auth/ping", tags=["Auth"])
async def auth_ping():
    """
    Public discovery & connectivity test for extensions and remote laptops.
    Allows clients to verify connection, read the public domain URL, and
    check if dynamic self-registration is enabled.
    """
    allow_reg = os.getenv("SSENSE_ALLOW_REGISTRATION", "true").strip().lower() in ("true", "1", "yes")
    return {
        "status": "online",
        "service": "Ssense SLM Server",
        "version": "6.0.0",
        "auth_required": True,
        "registration_open": allow_reg,
        "requires_invite": bool(os.getenv("SSENSE_INVITE_CODE", "").strip()),
        "public_url": os.getenv("SSENSE_PUBLIC_URL", "").strip(),
        "google_auth_required": require_google_auth(),
        "google_auth_configured": google_auth_configured(),
        "sync": True,
        "timestamp": int(time.time()),
        "server_time": int(time.time() * 1000),
    }


@app.post("/v1/auth/register", tags=["Auth"])
@limiter.limit("10/minute")
async def auth_register(request: Request, body: RegisterRequest):
    """
    Extension handshake & dynamic provisioning endpoint.
    Registers user and laptop, stores IP address and device metadata in SQLite,
    and returns a dedicated API key and HMAC secret directly to the extension.
    """
    allow_reg = os.getenv("SSENSE_ALLOW_REGISTRATION", "true").strip().lower() in ("true", "1", "yes")
    if not allow_reg:
        raise HTTPException(
            status_code=403,
            detail="Registration is disabled on this server. Contact the administrator for an API key.",
        )

    if require_google_auth():
        # An unverified e-mail must never be enough to obtain (or re-obtain) a
        # user's API key + HMAC secret: that would let anyone impersonate any
        # address.  Clients must use POST /v1/auth/google instead.
        raise HTTPException(
            status_code=403,
            detail="Sign in with Google is required. Use /v1/auth/google.",
        )

    required_invite = os.getenv("SSENSE_INVITE_CODE", "").strip()
    if required_invite and (body.invite_code != required_invite):
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing invite code for this server.",
        )

    client_ip = get_client_ip(request)
    ua = request.headers.get("User-Agent", body.platform or "Ssense-Extension")

    try:
        creds = await user_store.register_user(
            email=body.email or "",
            display_name=body.name or "",
            client_ip=client_ip,
            device_id=body.device_id,
            device_name=body.device_name,
            user_agent=ua,
            google_id=body.google_id,
            avatar_url=body.avatar_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ [Auth] Registration error: {e}")
        raise HTTPException(status_code=500, detail="Failed to register user credentials.")

    print(f"🔑 [Auth] Handshake successful for {creds.get('email', 'guest')} from IP {client_ip}")
    return {
        "status": "registered",
        "user_id": creds["user_id"],
        "email": creds["email"],
        "display_name": creds["display_name"],
        "google_id": creds.get("google_id"),
        "avatar_url": creds.get("avatar_url"),
        "api_key": creds["api_key"],
        "hmac_secret": creds["hmac_secret"],
        "device_id": creds["device_id"],
        "public_url": os.getenv("SSENSE_PUBLIC_URL", "").strip(),
        "created_at": creds["created_at"],
        "message": "Handshake successful. Store these credentials safely.",
    }


def _registration_payload(creds: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": "registered",
        "user_id": creds["user_id"],
        "email": creds["email"],
        "display_name": creds["display_name"],
        "google_id": creds.get("google_id"),
        "avatar_url": creds.get("avatar_url"),
        "api_key": creds["api_key"],
        "hmac_secret": creds["hmac_secret"],
        "device_id": creds["device_id"],
        "public_url": os.getenv("SSENSE_PUBLIC_URL", "").strip(),
        "created_at": creds["created_at"],
        "is_new": creds.get("is_new", False),
        "message": "Signed in with Google.",
    }


@app.post("/v1/auth/google", tags=["Auth"])
@limiter.limit("10/minute")
async def auth_google(request: Request, body: GoogleAuthRequest):
    """
    Verified sign-in. The extension obtains a Google token through
    chrome.identity; we validate it with Google (audience-checked) and only
    then provision / return the account's credentials. The e-mail therefore
    can't be spoofed by the client.
    """
    if os.getenv("SSENSE_ALLOW_REGISTRATION", "true").strip().lower() not in ("true", "1", "yes"):
        raise HTTPException(status_code=403, detail="Sign-ups are disabled on this server.")

    required_invite = os.getenv("SSENSE_INVITE_CODE", "").strip()
    if required_invite and body.invite_code != required_invite:
        raise HTTPException(status_code=403, detail="Invalid or missing invite code for this server.")

    try:
        ident = await verify_google_token(body.token, body.token_type)
    except GoogleAuthError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message)

    client_ip = get_client_ip(request)
    ua = request.headers.get("User-Agent", body.platform or "Ssense-Extension")
    try:
        creds = await user_store.register_user(
            email=ident.email,
            display_name=ident.name,
            client_ip=client_ip,
            device_id=body.device_id,
            device_name=body.device_name,
            user_agent=ua,
            google_id=ident.sub,
            avatar_url=ident.picture,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"❌ [Auth] Google sign-in error: {e}")
        raise HTTPException(status_code=500, detail="Failed to sign you in.")

    print(f"🔑 [Auth] Google sign-in OK for {ident.email} from {client_ip}")
    return _registration_payload(creds)


# ── Cross-device sync (per-account) ─────────────────────────────────────────
async def _sync_user_id(request: Request) -> str:
    api_key = request.headers.get("X-Ssense-API-Key", "")
    user = user_store.get_user_by_api_key(api_key)
    if not user:
        raise HTTPException(status_code=403, detail="Sync requires a signed-in Ssense account.")
    return user["user_id"]


@app.post("/v1/sync/push", tags=["Sync"], dependencies=[Depends(verify_hmac_signature)])
async def sync_push(request: Request, body: SyncPushRequest):
    uid = await _sync_user_id(request)
    res = await sync_store.push(
        uid,
        [s.model_dump() for s in body.sites],
        body.prefs.model_dump() if body.prefs else None,
    )
    return {"status": "ok", **res, "server_time": int(time.time() * 1000)}


@app.get("/v1/sync/pull", tags=["Sync"], dependencies=[Depends(verify_hmac_signature)])
async def sync_pull(request: Request, cursor: int = 0, limit: int = 200):
    uid = await _sync_user_id(request)
    limit = max(1, min(limit, 500))
    res = await sync_store.pull(uid, max(0, cursor), limit)
    return {"status": "ok", **res, "server_time": int(time.time() * 1000)}


@app.delete("/v1/sync/data", tags=["Sync"], dependencies=[Depends(verify_hmac_signature)])
async def sync_delete(request: Request):
    uid = await _sync_user_id(request)
    n = await sync_store.delete_all(uid)
    return {"status": "deleted", "records": n}



@app.post("/v1/auth/heartbeat", tags=["Auth"], dependencies=[Depends(verify_hmac_signature)])
async def auth_heartbeat(request: Request, body: Optional[HeartbeatRequest] = None):
    """
    Authenticated heartbeat to update dynamic laptop IP and verify token freshness.
    Called periodically or when laptop network interface changes.
    """
    api_key = request.headers.get("X-Ssense-API-Key", "")
    client_ip = get_client_ip(request)
    dev_id = body.device_id if body else None
    dev_name = body.device_name if body else None

    updated = await user_store.update_device_ip(
        api_key=api_key,
        client_ip=client_ip,
        device_id=dev_id,
        device_name=dev_name,
    )
    return {
        "status": "active",
        "client_ip": client_ip,
        "updated": updated,
        "server_time": int(time.time()),
    }


@app.get("/v1/auth/me", tags=["Auth"], dependencies=[Depends(verify_hmac_signature)])
async def auth_me(request: Request):
    """
    Retrieve authenticated user profile, registered devices, IP history, and quota stats.
    """
    api_key = request.headers.get("X-Ssense-API-Key", "")
    profile = await user_store.get_user_profile(api_key=api_key)
    if not profile:
        raise HTTPException(status_code=404, detail="User profile not found.")

    return {
        "user": profile["user"],
        "devices": profile["devices"],
        "recent_ips": profile["recent_ips"][:10],
        "current_ip": get_client_ip(request),
        "audit_remaining": getattr(request.state, "audit_remaining", 1000),
    }


@app.get("/v1/admin/users", tags=["Admin"])
async def admin_list_users(request: Request):
    """
    List all registered lab users, devices, active IPs, and usage stats.
    Protected by X-Ssense-Admin-Token or admin api_key.
    """
    if not _is_admin_request(request):
        raise HTTPException(
            status_code=403,
            detail="Admin authorization required (invalid X-Ssense-Admin-Token).",
        )

    users = await user_store.list_all_users()
    return {
        "total_users": len(users),
        "users": users,
        "timestamp": int(time.time()),
    }


@app.get("/v1/admin/users/export", tags=["Admin"])
async def admin_export_users(request: Request):
    """
    Administrative user registry export endpoint.
    Returns complete database snapshot (users, devices, IP trails) in portable JSON format.
    """
    if not _is_admin_request(request):
        raise HTTPException(
            status_code=403,
            detail="Admin authorization required (invalid X-Ssense-Admin-Token).",
        )

    data = await user_store.export_users_data()
    return JSONResponse(content=data)


# ── Audit: by URL (primary, preferred) ────────────────────────────────────────
@app.post("/v1/audit/by-url", tags=["Inference"],
          dependencies=[Depends(verify_hmac_signature)])
async def audit_by_url(request: Request, body: AuditByUrlRequest):
    """
    Extension sends {domain, policyUrl}.  Server fetches, extracts, audits.
    Raw policy text is used only during inference and immediately discarded.
    """
    await check_model_extraction_attempt(request, body.policyUrl)

    audit_headers = {
        "X-Ssense-Audit-Remaining": str(getattr(request.state, "audit_remaining", 1000))
    }

    # ── 1. Domain-level cache check ────────────────────────────────────────
    if not body.force_refresh:
        cached = await memory_orchestrator.get_audit_for_domain(body.domain)
        if cached:
            report, meta = cached
            print(f"⚡ [Audit/URL] Domain cache hit: {body.domain} ({meta.get('source')})")
            return JSONResponse(
                content=_audit_response(meta.get("source", "persistent_cache"), report, meta),
                headers=audit_headers,
            )

    # ── Request coalescing: prevent duplicate simultaneous audits for the same domain ──
    is_leader, lease_fut = await memory_orchestrator.acquire_audit_lease(body.domain)
    if not is_leader and not body.force_refresh:
        try:
            print(f"👥 [Audit/URL] Coalescing follower waiting on leader audit for {body.domain}...")
            coalesced_result = await asyncio.wait_for(lease_fut, timeout=180.0)
            c_status = coalesced_result.get("audit_status", "complete") if isinstance(coalesced_result, dict) else "complete"
            http_status = 504 if c_status == "timeout" else (502 if c_status == "error" else 200)
            return JSONResponse(status_code=http_status, content=coalesced_result, headers=audit_headers)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"⚠️ [Audit/URL] Follower lease wait failed for {body.domain} ({e}), falling back to independent audit")
            is_leader, lease_fut = await memory_orchestrator.acquire_audit_lease(body.domain)

    try:
        # ── 2. Fetch + extract ─────────────────────────────────────────────────
        fetch: FetchResult = await fetch_policy(body.policyUrl, force=body.force_refresh)
        if not fetch.ok:
            raise HTTPException(422, f"Could not extract policy: {fetch.error}")

        # ── 3. Policy-hash cache check (unchanged policy → same result) ────────
        if not body.force_refresh:
            cached = await memory_orchestrator.get_audit_for_domain(
                body.domain, policy_hash=fetch.policy_hash
            )
            if cached:
                report, meta = cached
                print(f"⚡ [Audit/URL] Hash match: {body.domain}")
                resp_data = _audit_response("persistent_cache:hash_match", report, meta)
                if is_leader:
                    await memory_orchestrator.complete_audit_lease(body.domain, result=resp_data)
                return JSONResponse(content=resp_data, headers=audit_headers)

        # ── 4. Inference ───────────────────────────────────────────────────────
        if llm_engine is None:
            raise HTTPException(503, "SLM engine is still initializing. Please wait a few moments.")
        async with _admitted():
            clean_text = sanitize_input_prompt(fetch.text, is_audit_policy=True)
            report     = await _run_inference(body.domain, clean_text, raw_policy_for_scl=clean_text)

            # !! Policy text is discarded here — never written to DB or returned !!
            del clean_text

            audit_status = report.get("audit_status", "complete")
            resp_data = _audit_response(
                "inference",
                report,
                {"policy_url": fetch.policy_url, "cached_at": int(time.time()), "age_days": 0},
            )
            resp_data["audit_status"] = audit_status
            if audit_status == "complete" and report.get("dpdp_trust_score") is not None:
                chat_ctx = translate_audit_for_prompt(report)
                await memory_orchestrator.save_audit(
                    body.domain, fetch.policy_hash, report, chat_ctx, fetch.policy_url
                )
            http_status = 504 if audit_status == "timeout" else (502 if audit_status == "error" else 200)
            if is_leader:
                await memory_orchestrator.complete_audit_lease(body.domain, result=resp_data)
            return JSONResponse(status_code=http_status, content=resp_data, headers=audit_headers)
    except BaseException as exc:
        if is_leader:
            await memory_orchestrator.complete_audit_lease(body.domain, error=exc)
        raise


# ── Audit: by text (legacy — extension pre-extracted) ─────────────────────────
@app.post("/v1/audit", tags=["Inference"],
          dependencies=[Depends(verify_hmac_signature)])
async def audit_by_text(request: Request, body: AuditByTextRequest):
    """
    Legacy endpoint: extension sends extracted policy text.
    Delegates to the same cache + inference path as /v1/audit/by-url.
    Text is sanitised, hashed, used for inference, then discarded.
    """
    clean_text = sanitize_input_prompt(body.policyText, is_audit_policy=True)
    await check_model_extraction_attempt(request, clean_text)

    import hashlib
    policy_hash = hashlib.sha256(clean_text.encode()).hexdigest()

    if not body.force_refresh:
        cached = await memory_orchestrator.get_audit_for_domain(
            body.domain, policy_hash=policy_hash
        )
        if cached:
            report, meta = cached
            del clean_text
            return _audit_response(meta.get("source", "persistent_cache"), report, meta)

    if llm_engine is None:
        raise HTTPException(503, "SLM engine is still initializing. Please wait a few moments.")
    async with _admitted():
        # Pass raw policy text to SCL for full-document regex scanning
        report = await _run_inference(body.domain, clean_text, raw_policy_for_scl=clean_text)
        del clean_text
        audit_status = report.get("audit_status", "complete")
        resp_data = _audit_response("inference", report)
        resp_data["audit_status"] = audit_status
        if audit_status == "complete" and report.get("dpdp_trust_score") is not None:
            chat_ctx = translate_audit_for_prompt(report)
            await memory_orchestrator.save_audit(body.domain, policy_hash, report, chat_ctx)
        http_status = 504 if audit_status == "timeout" else (502 if audit_status == "error" else 200)
        return JSONResponse(status_code=http_status, content=resp_data)


# ── Audit: GET cached ──────────────────────────────────────────────────────────
@app.get("/v1/audit/{domain}", tags=["Inference"],
         dependencies=[Depends(verify_hmac_signature)])
async def get_cached_audit(domain: str):
    cached = await memory_orchestrator.get_audit_for_domain(domain)
    if not cached:
        raise HTTPException(404, f"No cached audit for '{domain}'.")
    report, meta = cached
    return _audit_response(meta.get("source", "persistent_cache"), report, meta)


# ── Audit: force refresh ───────────────────────────────────────────────────────
@app.post("/v1/audit/{domain}/refresh", tags=["Inference"],
          dependencies=[Depends(verify_hmac_signature)])
async def refresh_audit(request: Request, domain: str, body: AuditByUrlRequest):
    # BUG FIX: this used to call `audit_by_url(body)`, silently binding `body`
    # to `audit_by_url`'s `request` parameter and leaving `body` unfilled -
    # every call raised "missing 1 required positional argument: 'body'".
    body.domain        = domain
    body.force_refresh = True
    return await audit_by_url(request, body)


# ── Chat: SSE stream (rate-limited) ───────────────────────────────────────────
@app.post("/v1/chat/stream", tags=["Inference"],
          dependencies=[Depends(verify_hmac_signature_chat)])
async def chat(request: Request, body: ChatRequest):
    """
    RAG-augmented SSE chat.
    Gate: requires a completed audit for the domain.
    Rate limit: 60 req/min per (api_key + IP). Audits are unlimited.
    Chat context read from pre-computed audit_store.chat_context — no JSON
    parsing on this hot path.
    """
    if llm_engine is None:
        raise HTTPException(503, "SLM engine is still initializing. Please wait a few moments.")
    user_header = request.headers.get("X-Ssense-User-Id", "")
    api_key = request.headers.get("X-Ssense-API-Key", "")
    user_id = f"{api_key}:{user_header}" if user_header else f"{api_key}:{get_client_ip(request)}"

    # Rate limits are pre-enforced in verify_hmac_signature_chat dependency.
    # Retrieve remaining quota recorded on request.state to avoid double-counting.
    remaining = getattr(request.state, "chat_remaining_min", None)
    daily_rem = getattr(request.state, "chat_remaining_day", None)
    daily_reset = getattr(request.state, "chat_reset_day", 86400)

    if remaining is None or daily_rem is None:
        client_id = f"chat:{user_id}"
        limited, remaining = await memory_orchestrator.enforce_chat_rate_limit(client_id)
        daily_limited, daily_rem, daily_reset = await memory_orchestrator.enforce_daily_chat_rate_limit(client_id)
        if limited:
            raise HTTPException(
                429,
                "Chat rate limit exceeded (60 req/min). Audit is unlimited.",
                headers={"Retry-After": "60", "X-RateLimit-Limit": "60", "X-RateLimit-Remaining": "0"},
            )
        if daily_limited:
            raise HTTPException(
                429,
                "Daily chat quota exceeded (200 req/day per user). Resets tomorrow. Audit is unlimited.",
                headers={"Retry-After": str(daily_reset), "X-DailyLimit-Limit": "200", "X-DailyLimit-Remaining": "0", "X-DailyLimit-Reset": str(daily_reset)},
            )

    rate_limit_headers = {
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": str(max(0, remaining)),
        "X-RateLimit-Window": "60",
        "X-DailyLimit-Limit": "200",
        "X-DailyLimit-Remaining": str(max(0, daily_rem)),
        "X-DailyLimit-Reset": str(daily_reset),
    }

    # Low-latency streaming headers: prevent intermediate edge proxies, Cloudflare tunnels,
    # and Nginx from buffering SSE token chunks into 4KB blocks
    sse_headers = {
        **rate_limit_headers,
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }

    clean_prompt = sanitize_input_prompt(body.userPrompt, is_audit_policy=False)
    await check_model_extraction_attempt(request, clean_prompt)
    mode       = "thinking" if body.responseMode == "thinking" else "concise"
    max_tokens = CHAT_MAX_TOKENS_THINKING if mode == "thinking" else CHAT_MAX_TOKENS_CONCISE

    # ── Audit gate (reads pre-computed context for current site + mentioned domains) ─
    audited_contexts, unaudited_domains = await memory_orchestrator.resolve_mentioned_domains(
        clean_prompt, current_domain=body.domain
    )

    # ── SOTA Upgrade: RAG Fallback for General DPDP Queries ─────────────────
    # When no audit context exists for the requested domain, probe the RAG
    # engine before returning a hard refusal. If the query matches DPDP Act
    # content (threshold-passing hit), allow a "general law mode" response
    # grounded purely in the authentic statutory index. This is in-distribution
    # for the chatbot LoRA, which was trained on [STATUTORY CONTEXT] blocks.
    _rag_general_mode = False
    _general_context_str = ""
    _general_hits: list[Dict[str, Any]] = []
    if not audited_contexts:
        # Only attempt RAG fallback if domain is empty/blank (true general query)
        # or if the user is explicitly asking about the DPDP Act/law in general
        _is_general_query = (
            not body.domain
            or body.domain in ("", "newtab", "blank", "localhost")
            or bool(re.search(
                r"\b(dpdp|data protection(?: act| law| officer)?|data principal|data fiduciary|"
                r"section \d+|rule \d+|consent|grievance officer|personal data|dpo|sdf|significant data)",
                clean_prompt, re.I
            ))
        )
        if _is_general_query:
            _rag_k = 1 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 3
            _gen_ctx, _gen_hits = await rag_engine.retrieve_context(
                clean_prompt, top_k=_rag_k, rerank_depth=10
            )
            if _gen_ctx and _gen_hits:
                _rag_general_mode = True
                _general_context_str = _gen_ctx
                _general_hits = _gen_hits
                print(f"📖 [Chat/General] RAG fallback activated for general DPDP query: \"{clean_prompt[:60]}\"")

    if not audited_contexts and not _rag_general_mode:
        async def _gate():
            yield f"data: {json.dumps({'event':'token','data':'Please run an Audit on a specific website before chatting about it. For general DPDP Act questions, try asking about a specific section or provision.'})}\n\n"
            yield f"data: {json.dumps({'event':'done'})}\n\n"
        return StreamingResponse(_gate(), media_type="text/event-stream", headers=sse_headers)

    # Format multi-site audit summaries using trained anchors [AUDIT SUMMARY FOR domain]
    audit_blocks = [
        f"[AUDIT SUMMARY FOR {d}]\n{ctx}" for d, ctx in audited_contexts.items()
    ]
    for d in unaudited_domains:
        audit_blocks.append(f"[AUDIT SUMMARY FOR {d}]\nNot yet audited in Ssense.")
    all_audit_context_str = "\n\n".join(audit_blocks)
    multi_site = len(audited_contexts) > 1
    if multi_site and mode == "concise":
        max_tokens = 70

    session_domain = body.domain if (body.domain and body.domain not in ("newtab", "blank", "localhost")) else (list(audited_contexts.keys())[0] if audited_contexts else "dpdp-general")
    history_turns = await multi_user_session_manager.get_history(user_id, session_domain)
    if history_turns and COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload"):
        history_turns = history_turns[-1:]
        if history_turns[0][0].strip().lower() == clean_prompt.strip().lower():
            history_turns = []

    # ── Multi-user request coalescing ──────────────────────────────────────
    # If no prior user-specific conversational turns exist, identical queries on the same
    # domain coalesce into one broadcast stream so concurrent users share GPU inference!
    if history_turns:
        coalesce_key = f"chat::{mode}::{user_id}::{session_domain}::{clean_prompt}"
    else:
        coalesce_key = f"chat::{mode}::{session_domain}::{clean_prompt}"

    task_key = memory_orchestrator.compute_sha256(coalesce_key, "chat")
    is_leader, broadcaster = await memory_orchestrator.acquire_execution_lease(task_key)

    if not is_leader:
        async def _coalesced():
            q = broadcaster.subscribe()
            follower_tokens = []
            while True:
                item = await q.get()
                if item is None:
                    break
                event, data = item
                if event == "token":
                    follower_tokens.append(data)
                yield f"data: {json.dumps({'event': event, 'data': data})}\n\n"
            if follower_tokens:
                await multi_user_session_manager.record_turn(
                    user_id, session_domain, clean_prompt, "".join(follower_tokens)
                )
        return StreamingResponse(_coalesced(), media_type="text/event-stream", headers=sse_headers)


    # ── Leader: admit into the bounded inference queue, then RAG + generate ─
    length_instr = (
        "Think step by step through the DPDP provisions. A thorough, well-reasoned answer is expected."
        if mode == "thinking"
        else "Answer in 2-3 direct sentences under 40 words. Be direct and skip preamble."
    )

    async def _primary():
        try:
            try:
                await memory_orchestrator.inference_queue.admit()
            except QueueSaturatedError as e:
                # Followers subscribed to this task_key are waiting on this
                # exact broadcaster — without this emit() they'd hang until
                # their own client-side timeout instead of failing fast.
                await broadcaster.emit("error", f"Server queue saturated. Retry in ~{e.retry_after}s.")
                yield f"data: {json.dumps({'event':'error','data':f'Server queue saturated. Retry in ~{e.retry_after}s.'})}\n\n"
                return

            try:
                # ── RAG General Mode (no audit context) ───────────────────────
                # When operating in general DPDP law mode (RAG fallback), skip
                # audit context entirely and answer purely from the statutory index.
                if _rag_general_mode:
                    sys_header = _SYS_THINKING if mode == "thinking" else _SYS_CONCISE
                    context_str = _general_context_str
                    # Reuse RAG hits from the fallback probe to avoid duplicate retrieval.
                    citations = [h["metadata"] for h in _general_hits]
                    general_domain = "dpdp-general"
                    general_history = await multi_user_session_manager.get_history(user_id, general_domain)
                    await broadcaster.emit("citations", citations)
                    yield f"data: {json.dumps({'event':'citations','data':citations})}\n\n"

                    prompt_parts = [sys_header]
                    if not general_history:
                        user_block = f"{context_str}\n\nGeneral Question about DPDP Act 2023: {clean_prompt}"
                        prompt_parts.append(f"<|im_start|>user\n{user_block}<|im_end|>\n<|im_start|>assistant\n")
                    else:
                        t1_u, t1_a = general_history[0]
                        prompt_parts.append(f"<|im_start|>user\n{context_str}\n\nGeneral Question about DPDP Act 2023: {t1_u}<|im_end|>\n<|im_start|>assistant\n{t1_a}<|im_end|>\n")
                        for u, a in general_history[1:]:
                            prompt_parts.append(f"<|im_start|>user\nGeneral Question about DPDP Act 2023: {u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n")
                        prompt_parts.append(f"<|im_start|>user\nGeneral Question about DPDP Act 2023: {clean_prompt}<|im_end|>\n<|im_start|>assistant\n")

                    prompt = "".join(prompt_parts)

                    req_id = str(uuid.uuid4())
                    generated_tokens = []
                    temperature_gen = 0.3 if mode == "thinking" else 0.0
                    async for tok in llm_engine.generate_chat_stream(
                        req_id, prompt,
                        max_tokens=max_tokens,
                        temperature=temperature_gen,
                        multi_site=False,
                    ):
                        generated_tokens.append(tok)
                        await broadcaster.emit("token", tok)
                        yield f"data: {json.dumps({'event':'token','data':tok})}\n\n"

                    if generated_tokens:
                        await multi_user_session_manager.record_turn(
                            user_id, general_domain, clean_prompt, "".join(generated_tokens)
                        )

                else:
                    # ── Normal audit-context mode ──────────────────────────────
                    # Tier 1E: Skip RAG text injection for Concise mode.
                    # The compact chat_context already contains the statutory violation
                    # reference (e.g. "Section 5(1) Notice Inadequate"). RAG only adds
                    # 50-120 tokens of full statutory text needed for deep reasoning
                    # (Thinking mode), not for a 2-3 sentence direct answer.
                    if mode == "thinking":
                        # Ground RAG in the audited statutory sections if the user is asking about site violations
                        rag_query = clean_prompt
                        if audited_contexts:
                            sec_matches = re.findall(r"(?:Section|Sec\.?)\s*\d+(?:\(\d+\))?", all_audit_context_str, re.I)
                            if sec_matches and any(w in clean_prompt.lower() for w in ("violation", "flagged", "evidence", "breach", "audit", "score", "why", "what")):
                                rag_query = f"{' '.join(sec_matches[:2])} {clean_prompt}"

                        rag_k = 1 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 3
                        rerank_depth = 10 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 25
                        context_str, hits = await rag_engine.retrieve_context(
                            rag_query, top_k=rag_k, rerank_depth=rerank_depth
                        )
                        citations = [h["metadata"] for h in hits]
                    else:
                        rerank_depth = 5 if COMPUTE_PROFILE in ("cpu", "hybrid", "gpu-offload") else 15
                        _, hits = await rag_engine.retrieve_context(
                            clean_prompt, top_k=1, rerank_depth=rerank_depth
                        )
                        citations = [h["metadata"] for h in hits]
                        context_str = ""

                    # Conditionally prepend [STATUTORY CONTEXT] block.
                    if len(audited_contexts) == 1 and body.domain in audited_contexts:
                        target_label = body.domain
                    else:
                        target_label = ", ".join(audited_contexts.keys())

                    sys_header = _SYS_CONCISE if mode == "concise" else _SYS_THINKING

                    # session_domain and history_turns are already computed in outer scope


                    audit_block = f"[AUDIT CONTEXT]\n{all_audit_context_str}"
                    prompt_parts = [sys_header]

                    if not history_turns:
                        u_parts = [audit_block]
                        if context_str:
                            u_parts.append(context_str)
                        if multi_site:
                            u_parts.append("Instruction: Directly compare the privacy scores, violations, and statutory provisions for each mentioned site.")
                        u_parts.append(f"Question about {target_label}: {clean_prompt}")
                        prompt_parts.append(f"<|im_start|>user\n" + "\n\n".join(u_parts) + "<|im_end|>\n<|im_start|>assistant\n")
                    else:
                        t1_u, t1_a = history_turns[0]
                        t1_parts = [audit_block, f"Question about {target_label}: {t1_u}"]
                        prompt_parts.append(f"<|im_start|>user\n" + "\n\n".join(t1_parts) + f"<|im_end|>\n<|im_start|>assistant\n{t1_a}<|im_end|>\n")
                        for u, a in history_turns[1:]:
                            prompt_parts.append(f"<|im_start|>user\nQuestion about {target_label}: {u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n")
                        curr_parts = []
                        if context_str:
                            curr_parts.append(context_str)
                        if multi_site:
                            curr_parts.append("Instruction: Directly compare the privacy scores, violations, and statutory provisions for each mentioned site.")
                        curr_parts.append(f"Question about {target_label}: {clean_prompt}")
                        prompt_parts.append(f"<|im_start|>user\n" + "\n\n".join(curr_parts) + "<|im_end|>\n<|im_start|>assistant\n")

                    prompt = "".join(prompt_parts)


                    await broadcaster.emit("citations", citations)
                    yield f"data: {json.dumps({'event':'citations','data':citations})}\n\n"

                    req_id = str(uuid.uuid4())
                    generated_tokens = []
                    temperature = 0.3 if mode == "thinking" else 0.0
                    # Tier 2C: pass multi_site flag so engine can apply repetition_penalty
                    async for tok in llm_engine.generate_chat_stream(
                        req_id, prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        multi_site=multi_site,
                    ):
                        generated_tokens.append(tok)
                        await broadcaster.emit("token", tok)
                        yield f"data: {json.dumps({'event':'token','data':tok})}\n\n"

                    if generated_tokens:
                        await multi_user_session_manager.record_turn(
                            user_id, session_domain, clean_prompt, "".join(generated_tokens)
                        )
            finally:
                memory_orchestrator.inference_queue.release()

            await broadcaster.emit("done")
            yield f"data: {json.dumps({'event':'done'})}\n\n"
        finally:
            await memory_orchestrator.cleanup_stream(task_key, broadcaster)

    return StreamingResponse(_primary(), media_type="text/event-stream", headers=sse_headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, workers=1, log_level="info", lifespan="on")
