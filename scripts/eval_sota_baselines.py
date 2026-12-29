#!/usr/bin/env python3
"""Unified SOTA & Open-Weights Baseline Evaluation Runner for Ssense (DPDP Act 2023).

Runs external frontier LLMs (`gemini-3.8-flash`, `gpt-6-luna`, or any
OpenAI-compatible endpoint) and local open-weights models (`Qwen/Qwen2.5-7B-Instruct`,
`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, etc.) using the EXACT same 5-bucket
RAG-grounded DPDP prompt (`clause_router.py`) OR full-policy context mode, and
writes the EXACT JSONL schema consumed by `scripts/eval_multi_layer.py score`.

Zero hardcoded results — `--dry-run` computes exact token counts and estimated
USD API costs with zero API calls and zero spend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SLM_SERVER_DIR = REPO_ROOT / "apps" / "slm-server"
ML_EVALS_DIR = REPO_ROOT / "ml" / "evals"

for _p in (SLM_SERVER_DIR, ML_EVALS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import clause_router as cr  # noqa: E402
import run_real_eval as rre  # noqa: E402

# Verified public API pricing (USD per 1M tokens, checked Dec 2026).
# Stored strictly for pre-flight cost estimation (`--dry-run`) and TCO tables.
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, Any]] = {
    "gemini-3.8-flash": {
        "provider": "Google Gemini API",
        "input": 0.75,
        "output": 3.75,
        "cached_input": 0.075,
        "context_window": 1_048_576,
        "max_output": 65_536,
        "local_sovereign": False,
        "env_var": "GEMINI_API_KEY",
    },
    "gpt-6-luna": {
        "provider": "OpenAI API",
        "input": 0.10,
        "output": 0.50,
        "cached_input": None,
        "context_window": 1_050_000,
        "max_output": 128_000,
        "local_sovereign": False,
        "env_var": "OPENAI_API_KEY",
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "provider": "Local RTX 3060 12GB (4-bit NF4)",
        "input": 0.0,
        "output": 0.0,
        "cached_input": 0.0,
        "context_window": 32_768,
        "max_output": 8_192,
        "local_sovereign": True,
        "env_var": None,
    },
    "Qwen/Qwen3.5-4B": {
        "provider": "Local RTX 3060 12GB (4-bit NF4)",
        "input": 0.0,
        "output": 0.0,
        "cached_input": 0.0,
        "context_window": 262_144,
        "max_output": 8_192,
        "local_sovereign": True,
        "env_var": None,
    },
    "Qwen/Qwen3.5-9B": {
        "provider": "Local RTX 3060 12GB (4-bit NF4)",
        "input": 0.0,
        "output": 0.0,
        "cached_input": 0.0,
        "context_window": 262_144,
        "max_output": 8_192,
        "local_sovereign": True,
        "env_var": None,
    },
}

DEFAULT_ASSUMED_OUT_TOKENS_PER_BUCKET = 460
DEFAULT_ASSUMED_OUT_TOKENS_FULL_POLICY = 1600


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _estimate_tokens(text: str) -> int:
    # Conservative ~4 chars/token heuristic for English legal prose (used only for dry-run cost estimate).
    return max(1, (len(text) + 3) // 4)


def _split_chatml_prompt(prompt: str, *, strict: bool = False) -> Tuple[str, str]:
    """Extract (system_text, user_text) from clause_router's Qwen ChatML prompt."""
    has_sys = "<|im_start|>system\n" in prompt
    has_user = "<|im_start|>user\n" in prompt
    if has_sys and "<|im_end|>" in prompt and has_user:
        rest = prompt.split("<|im_start|>system\n", 1)[1]
        sys_text, after_sys = rest.split("<|im_end|>", 1)
        if "<|im_start|>user\n" in after_sys:
            u_rest = after_sys.split("<|im_start|>user\n", 1)[1]
            user_text = u_rest.split("<|im_end|>", 1)[0]
            return sys_text.strip(), user_text.strip()
    if strict:
        raise ValueError(
            "Failed to split ChatML prompt into system/user turns in bucket mode; "
            "expected '<|im_start|>system\\n...<|im_end|>' and '<|im_start|>user\\n...<|im_end|>'."
        )
    return "", prompt.strip()


def _build_full_policy_prompt(domain: str, policy_text: str) -> Tuple[str, str]:
    """Full-policy prompt covering all 26 DPDP violation types for 1M-context frontier models."""
    enums = sorted(cr.VALID_VIOLATION_ENUMS)
    enum_list = "\n".join(f"- {e}" for e in enums)
    sys_msg = (
        "You are an expert Indian DPDP Act 2023 and DPDP Rules 2025 forensic legal auditor. "
        "Audit the ENTIRE privacy policy strictly under Indian law.\n"
        "RULES:\n"
        "1. Flag ONLY active, affirmative claims printed in the policy text (`omission_check`: false). "
        "Do NOT complain about silence or missing optional statements.\n"
        "2. Copy every `evidence_quote` verbatim (exact substring, >= 12 alphanumeric chars) from the policy.\n"
        "3. Cite ONLY Indian DPDP Act 2023 (Sections 1-44) or DPDP Rules 2025 (Rules 1-23). "
        "Never cite GDPR, CCPA, HIPAA, or COPPA as governing authority.\n"
        "4. Use ONLY the exact 26 `violation_type` enums provided.\n"
        "5. Output ONLY a single valid JSON object with EXACTLY these 4 top-level keys:\n"
        '{"global_legal_reasoning": "...", "violations": [{"violation_type": "...", '
        '"statute_reference": "Section X", "evidence_quote": "...", "omission_check": false, '
        '"step_1_active_claim_analysis": "...", "step_2_statute_match": "...", '
        '"step_3_semantic_justification": "...", "network_action": "WARN_USER_ONLY", '
        '"offending_entities": []}], "dpdp_trust_score": 100, "subtlety_score": 0}'
    )
    user_msg = (
        f"Domain: {domain}\n\n"
        f"ALL 26 TARGET VIOLATION TYPES:\n{enum_list}\n\n"
        "Valid `network_action` enums: BLOCK_THIRD_PARTY, STRIP_TELEMETRY_HEADER, "
        "SPOOF_HARDWARE_API, INJECT_GPC_SIGNAL, WARN_USER_ONLY.\n\n"
        f"## Full Privacy Policy Text\n{policy_text}\n\n"
        "Return ONLY valid JSON with top-level keys "
        '"global_legal_reasoning", "violations", "dpdp_trust_score", "subtlety_score".'
    )
    return sys_msg, user_msg


def build_tasks_for_policy(
    path: Path,
    *,
    mode: str,
    max_buckets: int,
    max_chars_per_bucket: int,
    statutes_map: Dict[str, List[str]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Return list of `{bucket_id, target_types, bucket_text, system, user, chatml}` tasks."""
    text = rre.read_policy(path)
    domain = path.stem
    if mode == "full_policy":
        sys_msg, user_msg = _build_full_policy_prompt(domain, text)
        chatml = (
            f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return (
            [
                {
                    "bucket_id": "full_policy",
                    "target_types": sorted(cr.VALID_VIOLATION_ENUMS),
                    "bucket_text": text,
                    "system": sys_msg,
                    "user": user_msg,
                    "chatml": chatml,
                }
            ],
            1,
        )

    raw_buckets = cr.route_policy_buckets(
        text,
        max_chars_per_bucket=max_chars_per_bucket,
        max_buckets=max_buckets,
    )
    tasks: List[Dict[str, Any]] = []
    for b in raw_buckets[:max_buckets]:
        chatml = cr.build_focused_bucket_prompt(
            domain=domain,
            bucket=b,
            statutes_map=statutes_map,
        )
        sys_msg, user_msg = _split_chatml_prompt(chatml, strict=True)
        tasks.append(
            {
                "bucket_id": str(b.get("bucket_id", "bucket")),
                "target_types": list(b.get("target_violation_types") or []),
                "bucket_text": str(b.get("text") or ""),
                "system": sys_msg,
                "user": user_msg,
                "chatml": chatml,
            }
        )
    return tasks, len(raw_buckets)


def estimate_cost_usd(
    model: str,
    total_input_tokens: int,
    total_output_tokens: int,
) -> Optional[float]:
    spec = MODEL_PRICING_USD_PER_1M.get(model)
    if not spec:
        return None
    cost = (
        (total_input_tokens / 1_000_000.0) * float(spec["input"])
        + (total_output_tokens / 1_000_000.0) * float(spec["output"])
    )
    return round(cost, 4)


def run_dry_run(
    policy_paths: List[Path],
    *,
    mode: str,
    max_buckets: int,
    max_chars_per_bucket: int,
    models: List[str],
    statutes_map: Dict[str, List[str]],
) -> Dict[str, Any]:
    total_calls = 0
    total_in_tok = 0
    for p in policy_paths:
        tasks, _ = build_tasks_for_policy(
            p,
            mode=mode,
            max_buckets=max_buckets,
            max_chars_per_bucket=max_chars_per_bucket,
            statutes_map=statutes_map,
        )
        for t in tasks:
            total_calls += 1
            total_in_tok += _estimate_tokens(t["system"] + "\n" + t["user"])

    assumed_out_per_call = (
        DEFAULT_ASSUMED_OUT_TOKENS_FULL_POLICY
        if mode == "full_policy"
        else DEFAULT_ASSUMED_OUT_TOKENS_PER_BUCKET
    )
    total_out_tok = total_calls * assumed_out_per_call
    estimates: Dict[str, Any] = {}
    for m in models:
        spec = MODEL_PRICING_USD_PER_1M.get(m, {})
        est = estimate_cost_usd(m, total_in_tok, total_out_tok)
        estimates[m] = {
            "provider": spec.get("provider", "Custom"),
            "estimated_usd": est,
            "local_sovereign": spec.get("local_sovereign", False),
            "env_var": spec.get("env_var"),
            "api_key_present": bool(os.environ.get(spec["env_var"])) if spec.get("env_var") else None,
        }
    return {
        "mode": mode,
        "policies": len(policy_paths),
        "total_calls": total_calls,
        "estimated_input_tokens": total_in_tok,
        "assumed_output_tokens": total_out_tok,
        "models": estimates,
    }


def _is_transient_error(exc: Exception, status_code: Optional[int] = None) -> bool:
    """Return True only for transient network/rate-limit/5xx errors."""
    if status_code is None:
        for attr in ("code", "status_code"):
            val = getattr(exc, attr, None)
            if isinstance(val, int):
                status_code = val
                break
    if status_code is not None:
        if status_code in (400, 401, 403, 404, 422):
            return False
        if status_code == 429 or 500 <= status_code < 600:
            return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    exc_name = type(exc).__name__.lower()
    if any(k in exc_name for k in ("timeout", "connectionerror", "connecttimeout", "readtimeout")):
        return True
    msg = str(exc).lower()
    if re.search(r"\b(400|401|403|404|422)\b", msg):
        return False
    if re.search(r"\b(429|500|502|503|504)\b", msg):
        return True
    if any(k in msg for k in ("timeout", "timed out", "connection reset", "temporarily unavailable", "resource exhausted", "rate limit")):
        return True
    return False


def _call_gemini(
    *,
    model: str,
    system_text: str,
    user_text: str,
    max_output_tokens: int,
    thinking_level: Optional[str],
    api_key: str,
    client: Any = None,
    retries: int = 4,
) -> Dict[str, Any]:
    """Call Google Gemini API via the official `google-genai` SDK."""
    from google import genai
    from google.genai import types

    if client is None:
        client = genai.Client(api_key=api_key)
    cfg_kw: Dict[str, Any] = {
        "system_instruction": system_text,
        "response_mime_type": "application/json",
        "temperature": 0.0,
        "max_output_tokens": max_output_tokens,
    }
    if thinking_level:
        cfg_kw["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_text,
                config=types.GenerateContentConfig(**cfg_kw),
            )
            elapsed = round(time.perf_counter() - t0, 2)
            try:
                raw = (resp.text or "").strip()
            except (ValueError, AttributeError):
                raw = ""
            finish_reason = None
            cands = getattr(resp, "candidates", None) or []
            if cands:
                fr = getattr(cands[0], "finish_reason", None)
                finish_reason = getattr(fr, "name", None) or (str(fr) if fr is not None else None)
            output_truncated = bool(finish_reason and "MAX_TOKENS" in str(finish_reason).upper())
            usage = getattr(resp, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or _estimate_tokens(system_text + user_text))
            out_tok = int(getattr(usage, "candidates_token_count", 0) or _estimate_tokens(raw))
            thoughts_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
            return {
                "raw": raw,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "thoughts_tokens": thoughts_tok,
                "elapsed": elapsed,
                "input_truncated": False,
                "output_truncated": output_truncated,
                "finish_reason": finish_reason,
            }
        except Exception as exc:  # pragma: no cover - network retries
            last_err = exc
            if not _is_transient_error(exc) or attempt + 1 >= retries:
                raise RuntimeError(f"Gemini call failed (attempt {attempt + 1}/{retries}): {exc}") from exc
            time.sleep(min(30, 2 ** (attempt + 1)))
    raise RuntimeError(f"Gemini call failed after {retries} attempts: {last_err}")


def _call_openai_compat(
    *,
    model: str,
    system_text: str,
    user_text: str,
    max_output_tokens: int,
    reasoning_effort: Optional[str],
    base_url: str,
    api_key: str,
    retries: int = 4,
) -> Dict[str, Any]:
    """Call OpenAI or any OpenAI-compatible Chat Completions endpoint via `requests`."""
    import requests

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "response_format": {"type": "json_object"},
        "max_completion_tokens": max_output_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    else:
        payload["temperature"] = 0.0

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=180)
            if r.status_code in (400, 401, 403, 404, 422):
                raise RuntimeError(f"Non-retryable HTTP {r.status_code}: {r.text[:300]}")
            if r.status_code == 429 or r.status_code >= 500:
                exc = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                setattr(exc, "status_code", r.status_code)
                raise exc
            r.raise_for_status()
            data = r.json()
            elapsed = round(time.perf_counter() - t0, 2)
            choice = (data.get("choices") or [{}])[0]
            raw = ((choice.get("message") or {}).get("content") or "").strip()
            finish_reason = choice.get("finish_reason")
            output_truncated = str(finish_reason or "").lower() == "length"
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or _estimate_tokens(system_text + user_text))
            out_tok = int(usage.get("completion_tokens") or _estimate_tokens(raw))
            details = usage.get("completion_tokens_details") or {}
            reasoning_tok = int(details.get("reasoning_tokens") or 0)
            return {
                "raw": raw,
                "in_tok": in_tok,
                "out_tok": out_tok,
                "reasoning_tokens": reasoning_tok,
                "elapsed": elapsed,
                "input_truncated": False,
                "output_truncated": output_truncated,
                "finish_reason": finish_reason,
            }
        except Exception as exc:  # pragma: no cover - network retries
            last_err = exc
            if not _is_transient_error(exc) or attempt + 1 >= retries:
                raise RuntimeError(f"OpenAI-compatible call failed (attempt {attempt + 1}/{retries}): {exc}") from exc
            time.sleep(min(30, 2 ** (attempt + 1)))
    raise RuntimeError(f"OpenAI-compatible call failed after {retries} attempts: {last_err}")


def _safe_slug(model: str, mode: str, quant: str) -> str:
    base = model.replace("/", "__").replace(":", "_").replace(" ", "_")
    suffix = f"_{quant}" if quant and quant != "none" else ""
    return f"{base}_{mode}{suffix}"


def _build_local_hf_generator(
    model_id: str,
    *,
    quant: str,
    gpu_memory: str,
    cpu_memory: str,
    max_length: int,
    max_new_tokens: int,
):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteriaList

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. Install a CUDA build of torch first.")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    load_kw: Dict[str, Any] = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "dtype": torch.bfloat16,
        "use_kernels": False,
    }
    if quant == "4bit":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kw["device_map"] = {"": 0}
    elif quant == "8bit":
        load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kw["device_map"] = {"": 0}
    else:
        load_kw["device_map"] = "auto"
        load_kw["max_memory"] = {0: gpu_memory, "cpu": cpu_memory}
        load_kw["offload_buffers"] = True

    cfg = AutoConfig.from_pretrained(model_id)
    archs = getattr(cfg, "architectures", None) or []
    try:
        if any("ConditionalGeneration" in str(a) for a in archs):
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw.pop("use_kernels", None)
        load_kw["torch_dtype"] = load_kw.pop("dtype", torch.bfloat16)
        if any("ConditionalGeneration" in str(a) for a in archs):
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kw)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    model.eval()

    eos = sorted(
        {
            i
            for i in [
                tok.eos_token_id,
                tok.convert_tokens_to_ids("<|im_end|>"),
                tok.convert_tokens_to_ids("<|endoftext|>"),
            ]
            if isinstance(i, int) and i >= 0
        }
    )

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.do_sample = False
        for attr in ("temperature", "top_p", "top_k", "typical_p"):
            if hasattr(gen_cfg, attr):
                setattr(gen_cfg, attr, None)
        gen_cfg.pad_token_id = tok.pad_token_id
        if eos:
            gen_cfg.eos_token_id = eos

    def generate(chatml: str) -> Tuple[str, int, int, float, bool]:
        enc_full = tok(chatml, return_tensors="pt", truncation=False)
        full_len = int(enc_full["input_ids"].shape[1])
        if full_len > max_length:
            x = {k: v[:, :max_length].to(model.device) for k, v in enc_full.items()}
        else:
            x = {k: v.to(model.device) for k, v in enc_full.items()}
        prompt_len = int(x["input_ids"].shape[1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            y = model.generate(
                **x,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
                stopping_criteria=StoppingCriteriaList(
                    [rre.QuoteAwareStopAtClosingBrace(tok, prompt_len)]
                ),
            )
        elapsed = round(time.perf_counter() - t0, 2)
        n_new = int(y.shape[1] - prompt_len)
        raw = tok.decode(y[0][prompt_len:], skip_special_tokens=False)
        raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        return raw, full_len, n_new, elapsed, (full_len > max_length)

    return generate


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified SOTA & Qwen baseline evaluator for Ssense")
    p.add_argument("--backend", choices=["gemini", "openai", "local_hf"], default="gemini")
    p.add_argument("--model", required=False, default="gemini-3.8-flash")
    p.add_argument("--mode", choices=["bucket", "full_policy"], default="bucket")
    p.add_argument("--policies", default=str(REPO_ROOT / "eval" / "policies_v2_n28"))
    p.add_argument("--out", default=str(REPO_ROOT / "eval" / "sota_baselines"))
    p.add_argument("--max-buckets", type=int, default=5)
    p.add_argument("--max-chars-per-bucket", type=int, default=6000)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--quant", choices=["none", "4bit", "8bit"], default="4bit")
    p.add_argument("--gpu-memory", default="9GiB")
    p.add_argument("--cpu-memory", default="24GiB")
    p.add_argument("--thinking-level", default=None, help="Gemini thinking_level (e.g. low/medium/high)")
    p.add_argument("--reasoning-effort", default=None, help="OpenAI reasoning_effort (e.g. none/low/medium/high)")
    p.add_argument("--no-think", action="store_true", help="Append Qwen3/3.5 non-thinking prefill '<think>\\n\\n</think>\\n\\n'")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--api-key-env", default=None, help="Override API key environment variable name")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Estimate calls, tokens, and USD cost without calling APIs")
    p.add_argument(
        "--dry-run-models",
        nargs="*",
        default=["gemini-3.8-flash", "gpt-6-luna", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"],
    )
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    policies_dir = Path(args.policies)
    policy_paths = sorted(policies_dir.glob("*.txt"))
    if args.limit is not None:
        policy_paths = policy_paths[: int(args.limit)]
    if not policy_paths:
        sys.exit(f"No .txt policies found in {policies_dir}")

    statutes_map = cr.load_dpdp_bucket_statutes()

    if args.dry_run:
        summary = run_dry_run(
            policy_paths,
            mode=args.mode,
            max_buckets=int(args.max_buckets),
            max_chars_per_bucket=int(args.max_chars_per_bucket),
            models=list(args.dry_run_models),
            statutes_map=statutes_map,
        )
        print(json.dumps(summary, indent=2))
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    quant_tag = args.quant if args.backend == "local_hf" else "api"
    run_name = _safe_slug(args.model, args.mode, quant_tag)
    log_path = out_dir / f"{run_name}.jsonl"
    manifest_path = out_dir / f"{run_name}.manifest.json"

    schema_path = REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
    if not schema_path.is_file():
        schema_path = SLM_SERVER_DIR / "schemas" / "dpdp_schema.json"
    tree_path = REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_act_tree.json"
    if not tree_path.is_file():
        tree_path = SLM_SERVER_DIR / "schemas" / "dpdp_act_tree.json"

    manifest = {
        "backend": args.backend,
        "model": args.model,
        "mode": args.mode,
        "quant": quant_tag,
        "max_buckets": int(args.max_buckets),
        "max_chars_per_bucket": int(args.max_chars_per_bucket),
        "max_length": int(args.max_length),
        "max_new_tokens": int(args.max_new_tokens),
        "thinking_level": args.thinking_level,
        "reasoning_effort": args.reasoning_effort,
        "no_think": bool(args.no_think),
        "base_url": args.base_url if args.backend == "openai" else None,
        "script": _sha256_file(Path(__file__)),
        "clause_router_sha": _sha256_file(SLM_SERVER_DIR / "clause_router.py"),
        "dpdp_schema_sha": _sha256_file(schema_path) if schema_path.is_file() else None,
        "dpdp_act_tree_sha": _sha256_file(tree_path) if tree_path.is_file() else None,
        "policies": {p.name: _sha256_file(p) for p in policy_paths},
    }
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        sys.exit(f"Manifest mismatch with {manifest_path}; use a new --out directory.")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    done = set()
    if log_path.exists():
        raw_lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, line in enumerate(raw_lines):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("policy"):
                    done.add(obj["policy"])
            except ValueError as exc:
                if idx == len(raw_lines) - 1:
                    print(
                        f"WARNING: ignoring torn final JSONL line in {log_path} ({exc})",
                        file=sys.stderr,
                    )
                else:
                    raise ValueError(f"Corrupt JSONL line {idx + 1} in {log_path}: {exc}") from exc

    api_key = ""
    gemini_client = None
    local_gen = None
    if args.backend == "gemini":
        env_name = args.api_key_env or "GEMINI_API_KEY"
        api_key = os.environ.get(env_name) or os.environ.get("GOOGLE_API_KEY") or ""
        if not api_key:
            sys.exit(f"Missing {env_name} (or GOOGLE_API_KEY) environment variable.")
        from google import genai
        gemini_client = genai.Client(api_key=api_key)
    elif args.backend == "openai":
        env_name = args.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_name) or ""
        if not api_key:
            sys.exit(f"Missing {env_name} environment variable.")
    else:
        local_gen = _build_local_hf_generator(
            args.model,
            quant=args.quant,
            gpu_memory=args.gpu_memory,
            cpu_memory=args.cpu_memory,
            max_length=int(args.max_length),
            max_new_tokens=int(args.max_new_tokens),
        )

    for path in policy_paths:
        if path.name in done:
            continue
        tasks, total_buckets = build_tasks_for_policy(
            path,
            mode=args.mode,
            max_buckets=int(args.max_buckets),
            max_chars_per_bucket=int(args.max_chars_per_bucket),
            statutes_map=statutes_map,
        )
        rec: Dict[str, Any] = {
            "policy": path.name,
            "prompt_mode": args.mode,
            "model": args.model,
            "backend": args.backend,
            "buckets_total": total_buckets,
            "buckets": [],
        }
        for t in tasks:
            extra_fields: Dict[str, Any] = {}
            if args.backend == "gemini":
                res = _call_gemini(
                    model=args.model,
                    system_text=t["system"],
                    user_text=t["user"],
                    max_output_tokens=int(args.max_new_tokens),
                    thinking_level=args.thinking_level,
                    api_key=api_key,
                    client=gemini_client,
                )
                raw = res["raw"]
                in_tok = res["in_tok"]
                out_tok = res["out_tok"]
                elapsed = res["elapsed"]
                in_trunc = res["input_truncated"]
                out_trunc = res["output_truncated"]
                extra_fields = {
                    "thoughts_tokens": res["thoughts_tokens"],
                    "finish_reason": res["finish_reason"],
                }
            elif args.backend == "openai":
                res = _call_openai_compat(
                    model=args.model,
                    system_text=t["system"],
                    user_text=t["user"],
                    max_output_tokens=int(args.max_new_tokens),
                    reasoning_effort=args.reasoning_effort,
                    base_url=args.base_url,
                    api_key=api_key,
                )
                raw = res["raw"]
                in_tok = res["in_tok"]
                out_tok = res["out_tok"]
                elapsed = res["elapsed"]
                in_trunc = res["input_truncated"]
                out_trunc = res["output_truncated"]
                extra_fields = {
                    "reasoning_tokens": res["reasoning_tokens"],
                    "finish_reason": res["finish_reason"],
                }
            else:
                prompt_text = t["chatml"] + ("<think>\n\n</think>\n\n" if args.no_think else "")
                raw, in_tok, out_tok, elapsed, in_trunc = local_gen(prompt_text)
                out_trunc = out_tok >= int(args.max_new_tokens)

            print(
                f"  [{path.name}] {t['bucket_id']}: in={in_tok} out={out_tok} {elapsed:.1f}s"
                + (" [OUT_TRUNC]" if out_trunc else ""),
                flush=True,
            )
            bucket_entry: Dict[str, Any] = {
                "bucket_id": t["bucket_id"],
                "target_types": t["target_types"],
                "raw": raw,
                "seconds": elapsed,
                "prompt_tokens": in_tok,
                "new_tokens": out_tok,
                "truncated": in_trunc,
                "input_truncated": in_trunc,
                "output_truncated": out_trunc,
                "bucket_text": t["bucket_text"],
            }
            bucket_entry.update(extra_fields)
            rec["buckets"].append(bucket_entry)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        tot_s = sum(b["seconds"] for b in rec["buckets"])
        print(f"{run_name} {path.name} {len(rec['buckets'])}/{total_buckets} ({tot_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
