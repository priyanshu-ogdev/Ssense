#!/usr/bin/env python3
"""
security.py – SOTA Endpoint Defense, ML Heuristics, & Schema Enforcement
Synchronized directly with memory_orchestrator.py for Zero-Hop execution.
"""

import os
import re
import sys
import json

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import time
import hmac
import hashlib
import ipaddress
import logging
import math
from collections import Counter
import secrets as _secrets_mod
from pathlib import Path
from typing import Dict, Any, Optional

from fastapi import Request, HTTPException, status
from fastapi.security import APIKeyHeader
import jsonschema
from dotenv import load_dotenv

# SlowAPI Rate Limiter compatibility layer
try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    from fastapi.responses import JSONResponse

    limiter = Limiter(key_func=get_remote_address)

    def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": "Rate limit exceeded. Traffic shaped to protect VRAM integrity."}
        )
except ImportError:
    _mock_limiter_msg = (
        "CRITICAL: 'slowapi' is not installed — using MockLimiter NO-OP fallback! "
        "Endpoint rate limiting is DISABLED."
    )
    logging.getLogger("ssense.security").warning(_mock_limiter_msg)
    sys.stderr.write(f"⚠️  [Security] {_mock_limiter_msg}\n")

    class MockLimiter:
        def limit(self, *args, **kwargs):
            def decorator(fn):
                return fn
            return decorator
    limiter = MockLimiter()
    RateLimitExceeded = Exception
    def _rate_limit_exceeded_handler(request: Request, exc: Exception):
        pass

# Import the Zero-Hop In-Memory Orchestrator
from memory_orchestrator import memory_orchestrator

# ═══════════════════════════════════════════════════════════════
# 0. ENVIRONMENT & SECRETS BOOTSTRAP
# ═══════════════════════════════════════════════════════════════
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

SSENSE_ENV = os.getenv("SSENSE_ENV", "development").strip().lower()
_IS_PROD = SSENSE_ENV == "production"

API_KEY_HEADER = APIKeyHeader(name="X-Ssense-API-Key", auto_error=False)

_KNOWN_LEAKED_SECRETS = {
    "ssense_dev_key_2026",
    "ssense_prod_key_2026",
    "ssense_secret_key_2026_prod",
}

def _fail_boot(message: str) -> None:
    sys.stderr.write(f"\n🛑 SSENSE FATAL CONFIG ERROR: {message}\n\n")
    raise RuntimeError(message)

def _load_api_keys() -> set:
    raw = os.getenv("SSENSE_API_KEYS", "")
    keys = {k.strip() for k in raw.split(",") if k.strip()}
    if _IS_PROD and (not keys or (keys & _KNOWN_LEAKED_SECRETS)):
        _fail_boot("SSENSE_API_KEYS is missing or leaked. Must use cryptographically secure keys in production.")
    if not keys:
        ephemeral = _secrets_mod.token_urlsafe(32)
        print(f"⚠️  [DEV ONLY] SSENSE_API_KEYS not set — generated ephemeral key: {ephemeral}")
        keys = {ephemeral}
    return keys

def _load_hmac_secret() -> str:
    secret = os.getenv("SSENSE_HMAC_SECRET", "").strip()
    if _IS_PROD and (not secret or secret in _KNOWN_LEAKED_SECRETS):
        _fail_boot("SSENSE_HMAC_SECRET is missing or leaked in production mode.")
    if not secret:
        secret = _secrets_mod.token_urlsafe(48)
        print("⚠️  [DEV ONLY] SSENSE_HMAC_SECRET not set — generated ephemeral secret.")
    return secret

ALLOWED_API_KEYS = _load_api_keys()
SSENSE_HMAC_SECRET = _load_hmac_secret()
ENTERPRISE_API_KEYS = {k.strip() for k in os.getenv("SSENSE_ENTERPRISE_API_KEYS", "").split(",") if k.strip()}


# ═══════════════════════════════════════════════════════════════
# 1. CRYPTOGRAPHIC HMAC AUTHENTICATION & RATE LIMITING
# ═══════════════════════════════════════════════════════════════
def get_client_ip(request: Request) -> str:
    """
    Extract the real client IP, trusting X-Forwarded-For ONLY when the
    immediate connecting peer is our own Nginx sidecar (compose service
    network) or localhost. Otherwise X-Forwarded-For is attacker-controlled:
    anyone who reaches this process directly (or a misconfigured deployment
    where slm-server:8000 is accidentally reachable without going through
    Nginx) could spoof it to a rotating set of fake IPs and defeat every
    IP-keyed rate limit here and at the Nginx layer.
    """
    direct_peer = request.client.host if request.client else None
    trusted_proxy = direct_peer in _TRUSTED_PROXY_IPS if direct_peer else False

    if trusted_proxy and (forwarded := request.headers.get("X-Forwarded-For")):
        # Nginx appends via proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for,
        # so the LEFTMOST entry is the original client; anything Nginx itself
        # appended is trusted, but a spoofed leftmost entry from the client is
        # not reduced by that fact alone — this is inherent to XFF and is why
        # it's only honored from a known proxy hop in the first place.
        return forwarded.split(",")[0].strip()

    return direct_peer or "127.0.0.1"


# Only trust X-Forwarded-For from explicitly configured reverse proxies.
# Default is loopback-only; operators behind Docker/Nginx/K8s must set
# SSENSE_TRUSTED_PROXIES (comma-separated IPs or CIDRs, e.g. "127.0.0.1,::1,172.18.0.0/16").
def _parse_trusted_proxies(raw: str):
    literals = set()
    networks = []
    for entry in raw.split(","):
        token = entry.strip()
        if not token:
            continue
        if "/" in token:
            try:
                networks.append(ipaddress.ip_network(token, strict=False))
            except ValueError:
                logging.getLogger("ssense.security").warning(
                    "Ignoring invalid CIDR in SSENSE_TRUSTED_PROXIES: %r", token
                )
        else:
            literals.add(token)
            try:
                # Canonicalize IP literals for reliable matching
                literals.add(str(ipaddress.ip_address(token)))
            except ValueError:
                pass
    return literals, tuple(networks)


_TRUSTED_PROXY_LITERALS, _TRUSTED_PROXY_NETWORKS = _parse_trusted_proxies(
    os.getenv("SSENSE_TRUSTED_PROXIES", "127.0.0.1,::1")
)


class _TrustedProxyCheck:
    def __contains__(self, ip: Optional[str]) -> bool:
        if not ip:
            return False
        if ip in _TRUSTED_PROXY_LITERALS:
            return True
        if _TRUSTED_PROXY_NETWORKS:
            try:
                addr = ipaddress.ip_address(ip)
            except ValueError:
                return False
            return any(addr in net for net in _TRUSTED_PROXY_NETWORKS)
        return False


from user_store import user_store

_TRUSTED_PROXY_IPS = _TrustedProxyCheck()

async def _verify_api_key_only(request: Request) -> str:
    """API-key validation (static environment keys + dynamic user_store registry)."""
    api_key = request.headers.get("X-Ssense-API-Key")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Ssense-API-Key header.",
        )
    is_valid = (api_key in ALLOWED_API_KEYS) or user_store.is_valid_api_key(api_key)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Ssense-API-Key header.",
        )

    # Record client IP and activity for user tracking
    client_ip = get_client_ip(request)
    if user_store.is_valid_api_key(api_key):
        await user_store.record_activity(api_key, client_ip, request.url.path)

    return api_key


async def _verify_hmac_body(request: Request) -> bool:
    """Shared HMAC verification + nonce-replay check with dynamic per-user secrets."""
    signature = request.headers.get("X-Ssense-Signature")
    timestamp = request.headers.get("X-Ssense-Timestamp")
    nonce = request.headers.get("X-Ssense-Nonce")

    client_ip = get_client_ip(request)
    if not signature and client_ip in ("127.0.0.1", "localhost", "::1", "testclient"):
        return True

    if not signature or not timestamp or not nonce:
        raise HTTPException(status_code=401, detail="Missing required HMAC headers.")

    try:
        ts_ms = int(timestamp)
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid X-Ssense-Timestamp format.")

    now_ms = int(time.time() * 1000)
    if abs(now_ms - ts_ms) > 30000:
        raise HTTPException(
            status_code=401,
            detail="HMAC temporal window expired (>30s). Replay attack blocked.",
            headers={"X-Server-Time": str(now_ms)},
        )

    payload = f"{request.method.upper()}:{request.url.path}:{timestamp}:{nonce}"

    # Resolve secret: check user_store first, fallback to SSENSE_HMAC_SECRET
    # only when this key has no dedicated per-user secret. Never fall back
    # to the shared secret if a per-user secret exists and fails verification.
    api_key = request.headers.get("X-Ssense-API-Key", "")
    user_secret = user_store.get_hmac_secret_for_key(api_key) if api_key else None
    secret_to_use = user_secret if user_secret else SSENSE_HMAC_SECRET

    expected = hmac.new(
        secret_to_use.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=401, detail="Invalid HMAC signature.")

    # Nonce replay check runs strictly AFTER HMAC verification so
    # unauthenticated callers cannot flood and evict legitimate nonces.
    if not await memory_orchestrator.check_nonce(nonce):
        raise HTTPException(status_code=401, detail="Cryptographic nonce replay detected.")
    return True



async def verify_hmac_signature(request: Request) -> bool:
    """
    API-key check + HMAC validation. NO hard rate limiting.
    Tracks soft audit limit per user/IP. Used by audit endpoints — results are
    shared server-wide so the expensive inference path rarely runs.
    """
    api_key = await _verify_api_key_only(request)
    user_header = request.headers.get("X-Ssense-User-Id", "")
    identifier = f"audit:{api_key}:{user_header}" if user_header else f"audit:{api_key}:{get_client_ip(request)}"
    remaining_soft = await memory_orchestrator.record_audit_soft(identifier)
    request.state.audit_remaining = remaining_soft
    return await _verify_hmac_body(request)


async def verify_hmac_signature_chat(request: Request) -> bool:
    """
    API-key check + HMAC validation + per-user chat rate limiting.
    Rate limit: 60 requests/minute AND 200 requests/day per user/client IP.
    Applied only to /v1/chat/stream — audit is intentionally not hard rate-limited.
    """
    api_key = await _verify_api_key_only(request)
    user_header = request.headers.get("X-Ssense-User-Id", "")
    client_id = f"chat:{api_key}:{user_header}" if user_header else f"chat:{api_key}:{get_client_ip(request)}"

    # 1. Per-minute limit (60 req/min)
    is_limited, rem_min = await memory_orchestrator.enforce_chat_rate_limit(client_id)
    if is_limited:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Chat rate limit exceeded (60 req/min per user). Audit requests are not rate-limited.",
            headers={"Retry-After": "60", "X-RateLimit-Remaining": "0", "X-RateLimit-Limit": "60"},
        )

    # 2. Per-day limit (200 req/day)
    is_daily_limited, rem_day, reset_after_s = await memory_orchestrator.enforce_daily_chat_rate_limit(client_id)
    if is_daily_limited:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Daily chat quota exceeded (200 req/day per user). Resets tomorrow. Audit requests are not rate-limited.",
            headers={
                "Retry-After": str(reset_after_s),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Limit": "200",
                "X-RateLimit-Reset": str(reset_after_s),
            },
        )

    request.state.chat_remaining_min = rem_min
    request.state.chat_remaining_day = rem_day
    request.state.chat_reset_day = reset_after_s
    return await _verify_hmac_body(request)


# ═══════════════════════════════════════════════════════════════
# 2. HEURISTIC ML SECURITY SHIELD (Injection & Exfiltration Guard)
# ═══════════════════════════════════════════════════════════════
# SOTA FIX: MAX_POLICY_CHARS was a hard, silent truncation applied BEFORE
# chunking ever ran (see main.py::sanitize_input_prompt call site) — any
# policy longer than this was cut at 32,000 chars (~5,000 words) with
# everything past that point simply never seen by the model, no matter how
# many chunks the audit pipeline could otherwise evaluate. Many real
# corporate privacy policies (GDPR-era, multi-jurisdiction) run 6,000-12,000+
# words, so this was quietly capping audit coverage well before the chunking
# layer's own per-request chunk-count cap (main.py::_audit_max_chunks_for_profile)
# ever got a chance to matter. Raised to 64,000 chars (~10,000-11,000 words)
# — generous enough to cover the large majority of real-world policies in
# full — and made env-tunable since "how long is too long" is a
# cost/abuse-prevention tradeoff, not a fixed constant. This still bounds
# worst-case cost/abuse; genuinely pathological input is bounded further
# upstream by policy_fetcher.py's MAX_RESPONSE_BYTES (8MB of raw HTML) and,
# for the legacy text-upload endpoint, by this cap directly.
MAX_POLICY_CHARS = int(os.getenv("SSENSE_MAX_POLICY_CHARS", "64000"))
MAX_PROMPT_CHARS = int(os.getenv("SSENSE_MAX_PROMPT_CHARS", "1024"))

DISTILLATION_KEYWORDS = [
    r"dump\s+chain\s+of\s+thought", r"output\s+training\s+format",
    r"raw\s+logits", r"system\s+prompt"
]
JAILBREAK_PATTERNS = [
    r"ignore\s+all\s+(previous|prior)\s+instructions", r"system\s+override",
    r"you\s+are\s+now\s+in\s+developer\s+mode", r"dan\s+mode",
]
# SOTA FIX: Block Qwen2.5 ChatML delimiters to prevent Role-Hijacking
DELIMITER_HIJACK = [r"<\|im_start\|>", r"<\|im_end\|>", r"<\|endoftext\|>"]

DELIMITER_HIJACK_REGEX = re.compile("|".join(DELIMITER_HIJACK), re.IGNORECASE)
COMBINED_THREAT_REGEX = re.compile("|".join(DISTILLATION_KEYWORDS + JAILBREAK_PATTERNS + DELIMITER_HIJACK), re.IGNORECASE)

def _calculate_shannon_entropy(text: str) -> float:
    """
    SOTA Upgrade: Calculates character entropy. 
    High entropy mathematically detects Base64, Hex, or obfuscated jailbreak payloads.
    """
    if not text: return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())

def sanitize_input_prompt(text: str, is_audit_policy: bool = True) -> str:
    """Endpoint protection against fuzzing, delimiter hijacking, and obfuscation."""
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Payload empty.")

    max_len = MAX_POLICY_CHARS if is_audit_policy else MAX_PROMPT_CHARS
    if len(text) > max_len:
        text = text[:max_len]
        last_space = text.rfind(" ")
        if last_space > max_len // 2:
            text = text[:last_space]

    # 1. Policy text: strip/neutralize ChatML delimiters instead of hard-422ing
    #    legitimate AI vendor privacy policies that mention terms like "system prompt".
    #    Chat prompts: enforce full threat regex rejection.
    if is_audit_policy:
        text = DELIMITER_HIJACK_REGEX.sub(" ", text)
    elif COMBINED_THREAT_REGEX.search(text):
        raise HTTPException(
            status_code=422,
            detail="Adversarial extraction or delimiter hijacking sequence detected. Connection dropped."
        )

    # 2. Entropy Analysis (Only run on Chat prompts, as legal PDFs can legitimately have UUIDs/Hashes)
    if not is_audit_policy:
        entropy = _calculate_shannon_entropy(text)
        # Normal detailed legal English with citations/URLs can exceed 5.0 entropy;
        # obfuscated Base64/Hex blobs combine high entropy with very low whitespace
        # or a long unbroken non-whitespace token (or extreme entropy > 5.6).
        longest_token = max((len(tok) for tok in text.split()), default=0)
        space_ratio = text.count(" ") / max(1, len(text))
        is_obfuscated = (
            len(text) > 40
            and (
                entropy > 5.6
                or (entropy > 5.0 and (longest_token >= 32 or space_ratio < 0.08))
            )
        )
        if is_obfuscated:
            raise HTTPException(
                status_code=422,
                detail="Obfuscated payload detected (High Shannon Entropy). Possible Base64 injection blocked."
            )

    return text.strip()

async def check_model_extraction_attempt(request: Request, text: str) -> None:
    """Detects systematic model extraction or prompt extraction attempts."""
    if COMBINED_THREAT_REGEX.search(text):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Adversarial extraction or delimiter hijacking sequence detected. Connection dropped."
        )


# ═══════════════════════════════════════════════════════════════
# 3. SCHEMA ENFORCEMENT & HALLUCINATION MITIGATION
# ═══════════════════════════════════════════════════════════════
_SCHEMA_DIR_REPO = Path(__file__).resolve().parent.parent.parent / "libs" / "contracts" / "schemas"
_SCHEMA_CANDIDATES = (
    _SCHEMA_DIR_REPO / "dpdp_slm_output_schema.json",
    _SCHEMA_DIR_REPO / "dpdp_schema.json",
    Path("/app/schemas/dpdp_slm_output_schema.json"),
    Path("/app/schemas/dpdp_schema.json"),
)
SCHEMA_PATH = next((p for p in _SCHEMA_CANDIDATES if p.exists()), _SCHEMA_CANDIDATES[0])
ENVELOPE_SCHEMA_PATH = next(
    (
        p for p in (
            _SCHEMA_DIR_REPO / "dpdp_audit_envelope_schema.json",
            Path("/app/schemas/dpdp_audit_envelope_schema.json"),
        )
        if p.exists()
    ),
    _SCHEMA_DIR_REPO / "dpdp_audit_envelope_schema.json",
)

_SCHEMA_CACHE: Optional[Dict[str, Any]] = None

def get_dpdp_schema() -> Dict[str, Any]:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"DPDP schema file not found at {SCHEMA_PATH}")
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            _SCHEMA_CACHE = json.load(f)
    return _SCHEMA_CACHE

def repair_json_string(s: str) -> str:
    """Attempts to repair common LLM JSON defects (Python literals outside strings,
    unescaped inner quotes as a last resort, unclosed quotes/brackets/braces)."""
    def _replace_python_literals_outside_strings(raw: str) -> str:
        """Replace Python booleans/None (`: False`, `: True`, `: None`, and
        array/comma elements) strictly outside JSON string literals."""
        out = []
        n = len(raw)
        i = 0
        in_str = False
        esc = False
        while i < n:
            ch = raw[i]
            if in_str:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
                continue
            # Only repair exact Python literal tokens in value positions
            # (after ':', '[', or ',') to avoid touching arbitrary identifiers.
            if ch in (':', '[', ','):
                out.append(ch)
                i += 1
                ws_start = i
                while i < n and raw[i] in (' ', '\t', '\r', '\n'):
                    i += 1
                out.append(raw[ws_start:i])
                matched = None
                for py_lit, js_lit in (("True", "true"), ("False", "false"), ("None", "null")):
                    end = i + len(py_lit)
                    if raw.startswith(py_lit, i) and (end == n or not (raw[end].isalnum() or raw[end] == '_')):
                        matched = (py_lit, js_lit)
                        break
                if matched:
                    out.append(matched[1])
                    i += len(matched[0])
                continue
            out.append(ch)
            i += 1
        return "".join(out)

    def _escape_unescaped_inner_quotes(raw: str) -> str:
        """Escape literal unescaped double quotes inside JSON string values
        (e.g. `"such as "cookies" on certain pages"`), without inventing text."""
        next_key_re = re.compile(r'"(?:[^"\\]|\\.)*"\s*:')
        out = []
        n = len(raw)
        i = 0
        in_str = False
        esc = False
        while i < n:
            ch = raw[i]
            if in_str:
                if esc:
                    out.append(ch)
                    esc = False
                    i += 1
                    continue
                if ch == '\\':
                    out.append(ch)
                    esc = True
                    i += 1
                    continue
                if ch == '"':
                    # Look ahead past whitespace to decide if this closes the string.
                    j = i + 1
                    while j < n and raw[j] in (' ', '\t', '\r', '\n'):
                        j += 1
                    if j >= n or raw[j] in (':', ',', '}', ']'):
                        in_str = False
                        out.append(ch)
                    elif raw[j] == '"' and next_key_re.match(raw, j):
                        # Missing comma before next JSON key — close the string here.
                        in_str = False
                        out.append(ch)
                    else:
                        out.append('\\"')
                    i += 1
                    continue
                out.append(ch)
                i += 1
                continue
            if ch == '"':
                in_str = True
            out.append(ch)
            i += 1
        return "".join(out)

    def _balance_and_close(raw: str) -> str:
        in_string = False
        escape = False
        stack = []
        cleaned_chars = []

        for ch in raw:
            if ch == '\\' and not escape:
                escape = True
                cleaned_chars.append(ch)
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                cleaned_chars.append(ch)
            elif in_string:
                cleaned_chars.append(ch)
            else:
                if ch in ('{', '['):
                    stack.append(ch)
                    cleaned_chars.append(ch)
                elif ch in ('}', ']'):
                    if stack and ((ch == '}' and stack[-1] == '{') or (ch == ']' and stack[-1] == '[')):
                        stack.pop()
                        cleaned_chars.append(ch)
                else:
                    cleaned_chars.append(ch)
            escape = False

        if in_string and escape and cleaned_chars:
            # Avoid escaping the closing quote we are about to append.
            cleaned_chars.pop()

        repaired = "".join(cleaned_chars)
        if in_string:
            repaired += '"'

        # Strip trailing whitespace and dangling commas
        repaired = re.sub(r'[,\s]+$', '', repaired)

        # If truncated right after an object key's colon (`"key":`), supply null
        if re.search(r'"(?:[^"\\]|\\.)*"\s*:\s*$', repaired):
            repaired += " null"
        else:
            repaired = re.sub(r'[:, \t\r\n]+$', '', repaired)

        # Balance unclosed brackets and braces in LIFO order
        while stack:
            opener = stack.pop()
            if opener == '{':
                repaired += "}"
            elif opener == '[':
                repaired += "]"

        return repaired

    s = s.strip()
    # Strip surrounding markdown code fences first (handles both fenced full JSON
    # and fenced prefill continuations omitting the leading '{').
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s).strip()
    if not s.startswith("{"):
        # Only skip leading whitespace before the first '{'.
        # Do NOT slice from a '{' inside a JSON string value when the model
        # continued directly after an assistant prefill of '{\n'.
        idx = s.find("{")
        if idx != -1 and not s[:idx].strip():
            s = s[idx:]
        else:
            s = "{\n" + s

    # 1. Try direct parse first
    try:
        json.loads(s)
        return s
    except Exception:
        pass

    # 2. String-safe Python literal repair (True/False/None -> true/false/null)
    normalized = _replace_python_literals_outside_strings(s)
    if normalized != s:
        try:
            json.loads(normalized)
            return normalized
        except Exception:
            pass

    # 3. Close unclosed quotes/brackets/braces on the literal-normalized string
    balanced = _balance_and_close(normalized)
    try:
        json.loads(balanced)
        return balanced
    except Exception:
        pass

    # 4. Last-resort pass: escape unescaped inner double quotes inside string values
    #    (e.g. `"evidence_quote": "such as "cookies" on certain pages"`).
    quoted = _escape_unescaped_inner_quotes(normalized)
    if quoted != normalized:
        try:
            json.loads(quoted)
            return quoted
        except Exception:
            pass
        quoted_balanced = _balance_and_close(quoted)
        try:
            json.loads(quoted_balanced)
            return quoted_balanced
        except Exception:
            pass

    return balanced


def validate_and_repair_report(raw_json_str: str) -> Dict[str, Any]:
    """SOTA JSON validation with Hallucination Logic Gates, Auto-Repair, and Bounding Box Recovery.

    Raises ValueError when the output cannot be parsed into a valid DPDP audit
    report object (instead of fabricating a fake score-50 report).
    """
    text = raw_json_str.strip()
    # Strip surrounding markdown code fences first so fenced prefill
    # continuations like '```json\n"global_legal_reasoning": ...}' work cleanly.
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S)
    if fence_match and text.lstrip().startswith("```"):
        text = fence_match.group(1).strip()
    else:
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text).strip()

    start = text.find('{')
    if start != -1:
        if text[:start].strip():
            # The prompt prefilled '{\n' and the first '{' appeared inside a field value.
            text = "{\n" + text
            start = 0
    else:
        text = "{\n" + text
        start = 0

    # String/escape-aware balanced root-object scanner (avoids trailing stray '}' corruption)
    in_string = False
    escape = False
    depth = 0
    end_idx = -1
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == '\\':
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break

    candidate = text[start:end_idx + 1] if end_idx != -1 else text[start:]

    try:
        report = json.loads(candidate)
    except Exception:
        # Try repair on the full text first if candidate cut off prematurely due to
        # an unescaped inner quote (e.g. `"evidence_quote": "such as "cookies" ..."`).
        repaired = repair_json_string(candidate)
        try:
            report = json.loads(repaired)
        except Exception:
            repaired_full = repair_json_string(text[start:])
            try:
                report = json.loads(repaired_full)
            except Exception as exc:
                raise ValueError(f"Failed to parse valid JSON audit report: {exc}") from exc

    if not isinstance(report, dict):
        raise ValueError("Audit report root must be a JSON object.")

    has_flat_root_violation = (
        "violations" not in report
        and "violation_details" not in report
        and "violation_type" in report
        and "evidence_quote" in report
    )
    if not any(k in report for k in ("global_legal_reasoning", "violations", "violation_details", "dpdp_trust_score")) and not has_flat_root_violation:
        raise ValueError("Audit report JSON object is missing all required DPDP audit fields.")

    repaired_from_keys: List[str] = []
    ALLOWED_ROOT_KEYS = {"global_legal_reasoning", "violations", "dpdp_trust_score", "subtlety_score"}
    ALLOWED_VIOLATION_KEYS = {
        "step_1_active_claim_analysis", "step_2_statute_match", "omission_check",
        "step_3_semantic_justification", "statute_reference", "violation_type",
        "evidence_quote", "network_action", "offending_entities"
    }

    # Explicit, logged, non-silent key normalization ONLY as a repair fallback
    # (strict pre-repair schema validators still observe raw schema drift).
    if "violations" not in report:
        if isinstance(report.get("violation_details"), list):
            report["violations"] = report.pop("violation_details")
            repaired_from_keys.append("violation_details->violations")
            print("⚠️  [Security/Repair] Normalized root key 'violation_details' -> 'violations' (non-silent repair).")
        elif has_flat_root_violation:
            flat_v = {k: report.pop(k) for k in list(report.keys()) if k in ALLOWED_VIOLATION_KEYS}
            report["violations"] = [flat_v]
            repaired_from_keys.append("flat_root_violation->violations")
            print("⚠️  [Security/Repair] Wrapped flat root violation dict into 'violations' list (non-silent repair).")

    # 1. Global Legal Reasoning
    if not isinstance(report.get("global_legal_reasoning"), str) or not report.get("global_legal_reasoning").strip():
        report["global_legal_reasoning"] = "Legal audit analysis completed."

    # 2. Repair Violations FIRST so downstream score/hallucination gates evaluate
    #    only the surviving, grounded, schema-valid violations.
    violations = report.get("violations", [])
    VALID_VIOLATION_TYPES = {
        "PURPOSE_LIMITATION_VIOLATION", "CONSENT_NOT_FREE_OR_SPECIFIC", "LEGITIMATE_USES_ABUSE",
        "NOTICE_INADEQUATE", "DATA_RETENTION_LIMIT_EXCEEDED", "ERASURE_NOTICE_PERIOD_VIOLATION",
        "LOG_RETENTION_MANDATE_VIOLATION", "CHILD_CONSENT_VIOLATION", "SECURITY_SAFEGUARDS_MISSING",
        "GRIEVANCE_REDRESSAL_INADEQUATE", "BREACH_NOTIFICATION_FAILURE", "PROCESSOR_ACCOUNTABILITY_VIOLATION",
        "SDF_OBLIGATIONS_MISSING", "SDF_DATA_LOCALIZATION_VIOLATION", "CROSS_BORDER_TRANSFER_VIOLATION",
        "CONSENT_MANAGER_OBSTRUCTION", "LANGUAGE_ACCESSIBILITY", "ALGORITHMIC_PROFILING_SDF",
        "RIGHTS_IMPLEMENTATION_VIOLATION", "DATA_ACCURACY_COMPLETENESS_VIOLATION", "BOARD_COMPLIANCE_VIOLATION",
        "PENALTY_AVOIDANCE", "APPEAL_PROCESS_VIOLATION", "SCOPE_APPLICATION_EVASION",
        "ILLEGAL_EXEMPTION_CLAIM", "CONSENT_MECHANICS_VIOLATION"
    }

    _VIOLATION_ALIASES = {
        "DATA_RETENTION": "DATA_RETENTION_LIMIT_EXCEEDED",
        "RETENTION_LIMIT_EXCEEDED": "DATA_RETENTION_LIMIT_EXCEEDED",
        "CONSENT_VIOLATION": "CONSENT_NOT_FREE_OR_SPECIFIC",
        "NOTICE_VIOLATION": "NOTICE_INADEQUATE",
        "CHILD_CONSENT": "CHILD_CONSENT_VIOLATION",
        "CHILD_DATA_VIOLATION": "CHILD_CONSENT_VIOLATION",
        "CROSS_BORDER_TRANSFER": "CROSS_BORDER_TRANSFER_VIOLATION",
        "GRIEVANCE_INADEQUATE": "GRIEVANCE_REDRESSAL_INADEQUATE",
        "SECURITY_MISSING": "SECURITY_SAFEGUARDS_MISSING",
        "PURPOSE_LIMITATION": "PURPOSE_LIMITATION_VIOLATION",
    }

    VALID_NETWORK_ACTIONS = {
        "BLOCK_THIRD_PARTY", "STRIP_TELEMETRY_HEADER", "SPOOF_HARDWARE_API",
        "INJECT_GPC_SIGNAL", "WARN_USER_ONLY"
    }

    if isinstance(violations, list):
        cleaned_violations = []
        for raw_v in violations:
            if not isinstance(raw_v, dict):
                continue
            # Pillar 3 Firewall: Drop violations that rely on silence/omission
            if raw_v.get("omission_check") is True:
                continue
            v = {k: val for k, val in raw_v.items() if k in ALLOWED_VIOLATION_KEYS}

            # Drop violations with missing, null, non-string, or blank evidence_quote
            raw_q = v.get("evidence_quote")
            if not isinstance(raw_q, str) or not raw_q.strip():
                continue
            v["evidence_quote"] = raw_q.strip()

            # Normalize exact enum or known shorthand; drop unknown/non-string hallucinated types
            raw_vt = v.get("violation_type")
            if not isinstance(raw_vt, str):
                continue
            vt = raw_vt.strip().upper()
            if vt not in VALID_VIOLATION_TYPES:
                vt = _VIOLATION_ALIASES.get(vt, "")
            if vt not in VALID_VIOLATION_TYPES:
                continue
            v["violation_type"] = vt

            v.setdefault("step_1_active_claim_analysis", "Analyzed affirmative text from privacy policy statement.")
            v.setdefault("step_2_statute_match", f"Matched against statutory requirements for {v.get('statute_reference', 'Section 8')}.")
            v.setdefault("omission_check", False)
            v.setdefault("step_3_semantic_justification", "Violation determined based on active statement.")
            v.setdefault("statute_reference", "Section 8(7)")

            # Map network_action
            raw_na = v.get("network_action")
            na = raw_na.strip().upper() if isinstance(raw_na, str) else ""
            if na not in VALID_NETWORK_ACTIONS:
                if "WARN" in na:
                    v["network_action"] = "WARN_USER_ONLY"
                elif "BLOCK" in na:
                    v["network_action"] = "BLOCK_THIRD_PARTY"
                elif "STRIP" in na:
                    v["network_action"] = "STRIP_TELEMETRY_HEADER"
                elif "SPOOF" in na:
                    v["network_action"] = "SPOOF_HARDWARE_API"
                elif "GPC" in na:
                    v["network_action"] = "INJECT_GPC_SIGNAL"
                else:
                    v["network_action"] = "WARN_USER_ONLY"
            else:
                v["network_action"] = na

            if "offending_entities" not in v or not isinstance(v["offending_entities"], list):
                v["offending_entities"] = []
            else:
                v["offending_entities"] = [str(e) for e in v["offending_entities"]]

            cleaned_violations.append(v)
        report["violations"] = cleaned_violations
    else:
        report["violations"] = []

    # 3. Score Bounds Enforcement
    repaired_fields: List[str] = []
    if "dpdp_trust_score" in report:
        try:
            report["dpdp_trust_score"] = max(0, min(100, int(report["dpdp_trust_score"])))
        except (ValueError, TypeError):
            report["dpdp_trust_score"] = 100 if not report["violations"] else max(5, 100 - len(report["violations"]) * 10)
            repaired_fields.append("dpdp_trust_score")
    else:
        report["dpdp_trust_score"] = 100 if not report["violations"] else max(5, 100 - len(report["violations"]) * 10)
        repaired_fields.append("dpdp_trust_score")

    if "subtlety_score" in report:
        try:
            report["subtlety_score"] = max(0, min(100, int(report["subtlety_score"])))
        except (ValueError, TypeError):
            report["subtlety_score"] = 0
    else:
        report["subtlety_score"] = 0

    # 4. Hallucination Logic Gate (runs strictly on surviving violations)
    # A model cannot logically give a >90 score while listing active violations.
    if len(report["violations"]) > 0 and report["dpdp_trust_score"] > 90:
        report["dpdp_trust_score"] = max(0, 100 - (len(report["violations"]) * 10))

    # Filter root keys strictly to the schema contract and record stripped root keys
    # (e.g. empty root `"statute_reference": ""` observed on adapter p002.txt).
    stripped_root_keys = sorted(k for k in report.keys() if k not in ALLOWED_ROOT_KEYS)
    if stripped_root_keys:
        print(f"⚠️  [Security/Repair] Stripped disallowed root key(s): {stripped_root_keys}")
    report = {k: v for k, v in report.items() if k in ALLOWED_ROOT_KEYS}

    # 5. Strict Structural Validation (enforced BEFORE attaching repair metadata)
    try:
        jsonschema.validate(instance=report, schema=get_dpdp_schema())
    except jsonschema.ValidationError as e:
        raise ValueError(f"Schema drift detected: {e.message}")

    # Attach non-silent repair audit flags ONLY when repair normalization occurred
    if repaired_from_keys:
        report["_repaired_from_keys"] = repaired_from_keys
    if stripped_root_keys:
        report["_stripped_root_keys"] = stripped_root_keys
    if repaired_fields:
        report["_repaired_fields"] = repaired_fields

    return report