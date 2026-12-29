#!/usr/bin/env python3
"""Multi-layer neuro-symbolic evaluation harness for Ssense DPDP auditing.

Zero hardcoded metrics — every number is computed strictly from live
deterministic layers, saved SLM JSONL outputs, and the supplied gold labels.

Subcommands:
  run-slm  Run focused multi-bucket RAG-grounded GPU inference and write
           resume-safe streaming JSONL + SHA-256 manifest.
  score    Score every layer & combination side-by-side (or --no-slm for
           <1s deterministic-only benchmarking) and emit JSON + Markdown.
"""

import argparse
import contextlib
import copy
import importlib.util
import inspect
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_EVALS_DIR = REPO_ROOT / "ml" / "evals"
if str(ML_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(ML_EVALS_DIR))

import run_real_eval as rre  # noqa: E402

# Reuse canonical helpers & statistical routines directly from run_real_eval.py
extract_json_object = rre.extract_json_object
QuoteAwareStopAtClosingBrace = rre.QuoteAwareStopAtClosingBrace
exact_mcnemar = rre.exact_mcnemar
mcnemar_conditions = rre.mcnemar_conditions
metrics = rre.metrics
bootstrap = rre.bootstrap
wilson = rre.wilson
timing_summary = rre.timing_summary

FOREIGN = rre.FOREIGN
load_gold_full = rre.load_gold_full
load_server = rre.load_server
norm = rre.norm
read_policy = rre.read_policy
sha = rre.sha
_statute_root = rre._statute_root
validate_all_statute_refs = rre.validate_all_statute_refs
has_foreign_law_citation = rre.has_foreign_law_citation
quote_matches_gold = rre.quote_matches_gold
_unescape_json_str = rre._unescape_json_str


# ---------------------------------------------------------------------------
# Lazy module loaders (decoupled from FastAPI server startup)
# ---------------------------------------------------------------------------

def _load_py_module(module_name: str, file_path: Path) -> Any:
    """Dynamically load a standalone Python module from disk."""
    resolved = Path(file_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Required module not found: {resolved}")
    parent = str(resolved.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {resolved}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_audit_corrector(server_dir: Path) -> Any:
    return _load_py_module("ssense_audit_corrector", Path(server_dir) / "audit_corrector.py")


def load_statutory_engine(server_dir: Path) -> Any:
    return _load_py_module("ssense_statutory_engine", Path(server_dir) / "statutory_engine.py")


def load_clause_router(server_dir: Path) -> Any:
    return _load_py_module("ssense_clause_router", Path(server_dir) / "clause_router.py")


def _call_compat(fn: Callable[..., Any], positional: Sequence[Any] = (), **kwargs: Any) -> Any:
    """Call `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(*positional, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*positional, **filtered)


# ---------------------------------------------------------------------------
# Normalization & provenance helpers
# ---------------------------------------------------------------------------

def _violations_list(obj: Any) -> List[Dict[str, Any]]:
    """Extract violation dicts from either a report dict or a list of dicts."""
    if isinstance(obj, dict):
        raw = obj.get("violations")
        if isinstance(raw, list):
            return [v for v in raw if isinstance(v, dict)]
        return []
    if isinstance(obj, list):
        return [v for v in obj if isinstance(v, dict)]
    return []


def _types_of_violations(violations: Sequence[Dict[str, Any]]) -> Set[str]:
    out: Set[str] = set()
    for v in violations:
        vt = v.get("violation_type")
        if isinstance(vt, str) and vt.strip():
            out.add(vt.strip())
    return out


def _empty_report() -> Dict[str, Any]:
    return {"violations": [], "dpdp_trust_score": 100}


def merge_violations_with_provenance(
    layer_violations: Dict[str, List[Dict[str, Any]]],
    severity_deductions: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Set[str]]]:
    """Deterministically merge findings across layers while tracking provenance.

    Returns:
      (merged_report, type_to_sources) where `type_to_sources` maps each
      `violation_type` to the set of layer names that emitted it.
    """
    deductions = severity_deductions or {}
    merged: List[Dict[str, Any]] = []
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    type_to_sources: Dict[str, Set[str]] = {}

    for layer_name, vlist in layer_violations.items():
        for v in vlist:
            if not isinstance(v, dict):
                continue
            vt = str(v.get("violation_type") or "").strip()
            if not vt:
                continue
            type_to_sources.setdefault(vt, set()).add(layer_name)
            q_norm = norm(v.get("evidence_quote", ""))
            ref_norm = norm(v.get("statute_reference", ""))
            key = (vt, q_norm or ref_norm or str(len(merged)))
            if key in by_key:
                sources = by_key[key].setdefault("_sources", [])
                if layer_name not in sources:
                    sources.append(layer_name)
                continue
            item = dict(v)
            item["_sources"] = [layer_name]
            by_key[key] = item
            merged.append(item)

    if not merged:
        return {"violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}, type_to_sources

    deduction = sum(deductions.get(str(v.get("violation_type") or ""), 8) for v in merged)
    score_val = max(5, 100 - deduction)
    return (
        {
            "violations": merged,
            "dpdp_trust_score": score_val,
            "subtlety_score": 0,
        },
        type_to_sources,
    )


def compute_layer_attribution(
    provenance_by_policy: Dict[str, Dict[str, Set[str]]],
    gold: Dict[str, Set[str]],
    names: Sequence[str],
    layer_names: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Quantify unique vs. shared TP/FP contributions of each layer."""
    stats: Dict[str, Dict[str, Any]] = {
        ln: {
            "total_emitted": 0,
            "tp_total": 0,
            "fp_total": 0,
            "unique_tp": 0,
            "unique_fp": 0,
            "shared_tp": 0,
            "shared_fp": 0,
        }
        for ln in layer_names
    }
    layer_set = set(layer_names)
    for n in names:
        g_set = gold.get(n, set())
        t_map = provenance_by_policy.get(n, {})
        for vtype, sources in t_map.items():
            active = sources & layer_set
            if not active:
                continue
            is_tp = vtype in g_set
            is_unique = len(active) == 1
            for ln in active:
                s = stats[ln]
                s["total_emitted"] += 1
                if is_tp:
                    s["tp_total"] += 1
                    s["unique_tp" if is_unique else "shared_tp"] += 1
                else:
                    s["fp_total"] += 1
                    s["unique_fp" if is_unique else "shared_fp"] += 1
    return stats


def _sanitize_generation_config(model: Any, tok: Any, eos_ids: List[int]) -> None:
    """Clear conflicting sampling parameters for deterministic greedy decoding."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return
    gen_cfg.do_sample = False
    for attr in ("temperature", "top_p", "top_k", "typical_p"):
        if hasattr(gen_cfg, attr):
            setattr(gen_cfg, attr, None)
    gen_cfg.pad_token_id = tok.pad_token_id
    if eos_ids:
        gen_cfg.eos_token_id = eos_ids


def _normalize_bucket_item(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Normalize a router bucket entry (dict or object) to canonical keys."""
    if isinstance(item, dict):
        bucket_id = str(item.get("bucket_id") or item.get("id") or f"bucket_{idx}")
        target_types = list(
            item.get("target_types")
            or item.get("target_violation_types")
            or item.get("violation_types")
            or []
        )
        bucket_text = str(item.get("bucket_text") or item.get("text") or "")
        return {
            "bucket_id": bucket_id,
            "target_types": target_types,
            "bucket_text": bucket_text,
            "meta": {k: v for k, v in item.items() if k not in ("bucket_text", "text")},
        }
    return {
        "bucket_id": str(getattr(item, "bucket_id", getattr(item, "id", f"bucket_{idx}"))),
        "target_types": list(getattr(item, "target_types", getattr(item, "violation_types", [])) or []),
        "bucket_text": str(getattr(item, "bucket_text", getattr(item, "text", "")) or ""),
        "meta": {},
    }


def _policy_records_buckets(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Read buckets from a JSONL record, supporting legacy `chunks` logs."""
    raw_items = rec.get("buckets")
    if isinstance(raw_items, list):
        return raw_items
    legacy = rec.get("chunks")
    if isinstance(legacy, list):
        out = []
        for idx, ch in enumerate(legacy):
            out.append(
                {
                    "bucket_id": str(ch.get("bucket_id") or f"chunk_{idx}"),
                    "target_types": list(ch.get("target_types") or []),
                    "raw": ch.get("raw", ""),
                    "seconds": ch.get("seconds", 0.0),
                    "prompt_tokens": ch.get("prompt_tokens", 0),
                    "new_tokens": ch.get("new_tokens", 0),
                    "truncated": bool(ch.get("truncated", False)),
                    "bucket_text": ch.get("bucket_text", ch.get("text", "")),
                }
            )
        return out
    return []


def _to_timing_recs(recs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Adapt bucket-keyed JSONL records for `run_real_eval.timing_summary`."""
    adapted: Dict[str, Dict[str, Any]] = {}
    for pol, rec in recs.items():
        buckets = _policy_records_buckets(rec)
        adapted[pol] = {"chunks": buckets}
    return adapted


def _infer_max_new_tokens(log_path: Path, cli_override: Optional[int] = None) -> Tuple[Optional[int], str]:
    """Infer generation `max_new_tokens` cap from CLI, sibling manifest, or default 1024."""
    if cli_override is not None:
        return int(cli_override), "cli"
    candidates = [
        log_path.parent / f"{log_path.stem}.manifest.json",
        log_path.parent / "manifest.json",
    ]
    for mf in candidates:
        if mf.exists():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                val = data.get("max_new_tokens")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
                    return int(val), mf.name
            except (OSError, ValueError):
                continue
    return 1024, "default_1024"


def policy_timing_summary(recs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize end-to-end per-policy latency (sum of bucket seconds per policy)."""
    secs: List[float] = []
    in_toks: List[int] = []
    out_toks: List[int] = []
    bucket_counts: List[int] = []
    over45 = 0
    for rec in recs.values():
        buckets = _policy_records_buckets(rec)
        if not buckets:
            continue
        p_sec = sum(float(b.get("seconds", 0.0)) for b in buckets)
        secs.append(p_sec)
        in_toks.append(sum(int(b.get("prompt_tokens", 0)) for b in buckets))
        out_toks.append(sum(int(b.get("new_tokens", 0)) for b in buckets))
        bucket_counts.append(len(buckets))
        over45 += int(p_sec > 45.0)
    if not secs:
        return {"policies": 0}
    ss = sorted(secs)
    m = len(ss) // 2
    med = ss[m] if len(ss) % 2 else (ss[m - 1] + ss[m]) / 2.0
    return {
        "policies": len(secs),
        "sec_min": round(ss[0], 2),
        "sec_median": round(med, 2),
        "sec_mean": round(sum(ss) / len(ss), 2),
        "sec_p95": round(ss[min(len(ss) - 1, int(round(0.95 * (len(ss) - 1))))], 2),
        "sec_max": round(ss[-1], 2),
        "sec_total": round(sum(ss), 2),
        "in_tok_mean": round(sum(in_toks) / len(in_toks), 1),
        "out_tok_mean": round(sum(out_toks) / len(out_toks), 1),
        "buckets_mean": round(sum(bucket_counts) / len(bucket_counts), 2),
        "policies_over_45s": over45,
    }


def _format_schema_error(err: Any) -> str:
    """Format a JSONSchema ValidationError into a concise bucket key."""
    validator = str(getattr(err, "validator", "schema_error"))
    path_list = list(getattr(err, "path", ()))
    field = str(path_list[-1]) if path_list else "root"
    if validator == "required":
        m = re.search(r"'([^']+)'", str(getattr(err, "message", "")))
        if m:
            return f"missing '{m.group(1)}'"
        return f"missing required ({field})"
    if validator == "enum":
        return f"invalid enum '{field}'"
    if validator == "type":
        return f"wrong type '{field}'"
    if validator == "additionalProperties":
        return "additional properties not allowed"
    return f"{validator} '{field}'"


def _safe_sha(path: Path) -> Optional[str]:
    return sha(path) if Path(path).exists() else None


def build_run_manifest(
    *,
    variant: str,
    prompt_mode: str,
    base: str,
    adapter: Optional[str],
    merge_adapter: bool,
    max_buckets: int,
    max_chars_per_bucket: int,
    max_length: int,
    max_new_tokens: int,
    gpu_memory: str,
    cpu_memory: str,
    server_dir: Path,
    policies_dir: Path,
    script_path: Path,
    torch_version: str = "",
    gpu_name: str = "",
    quant: str = "none",
) -> Dict[str, Any]:
    """Build deterministic SHA-256 manifest for resume safety & reproducibility."""
    server_dir = Path(server_dir)
    policies_dir = Path(policies_dir)
    server_files = [
        "main.py",
        "security.py",
        "audit_corrector.py",
        "statutory_engine.py",
        "clause_router.py",
    ]
    server_hashes: Dict[str, str] = {}
    for fname in server_files:
        fp = server_dir / fname
        if fp.exists():
            server_hashes[fname] = sha(fp)
    schema_fp = server_dir.parent.parent / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
    if not schema_fp.exists():
        schema_fp = server_dir / "schemas" / "dpdp_schema.json"
    if schema_fp.exists():
        server_hashes[schema_fp.name] = sha(schema_fp)
    tree_fp = server_dir.parent.parent / "libs" / "contracts" / "schemas" / "dpdp_act_tree.json"
    if not tree_fp.exists():
        tree_fp = server_dir / "schemas" / "dpdp_act_tree.json"
    if tree_fp.exists():
        server_hashes[tree_fp.name] = sha(tree_fp)

    run_real_eval_fp = Path(script_path).resolve().parent.parent / "ml" / "evals" / "run_real_eval.py"
    if not run_real_eval_fp.exists():
        run_real_eval_fp = REPO_ROOT / "ml" / "evals" / "run_real_eval.py"

    manifest: Dict[str, Any] = {
        "variant": variant,
        "prompt_mode": prompt_mode,
        "base": base,
        "adapter": adapter,
        "merge_adapter": bool(merge_adapter),
        "max_buckets": int(max_buckets),
        "max_chars_per_bucket": int(max_chars_per_bucket),
        "max_length": int(max_length),
        "max_new_tokens": int(max_new_tokens),
        "gpu_memory": gpu_memory,
        "cpu_memory": cpu_memory,
        "script": sha(script_path),
        "run_real_eval_sha": _safe_sha(run_real_eval_fp),
        "server": server_hashes,
        "policies": {p.name: sha(p) for p in sorted(policies_dir.glob("*.txt"))},
    }
    if torch_version:
        manifest["torch"] = torch_version
    if gpu_name:
        manifest["gpu"] = gpu_name
    if quant and quant != "none":
        manifest["quant"] = quant
    if adapter and variant == "adapter":
        weights = Path(adapter) / "adapter_model.safetensors"
        if weights.exists():
            manifest["adapter_sha"] = sha(weights)
    return manifest


def _load_jsonl_records(path: Path) -> Dict[str, Dict[str, Any]]:
    recs: Dict[str, Dict[str, Any]] = {}
    raw_lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, line in enumerate(raw_lines):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            if idx == len(raw_lines) - 1:
                print(
                    f"WARNING: ignoring torn final JSONL line in {path} ({exc})",
                    file=sys.stderr,
                )
                continue
            raise ValueError(f"Corrupt JSONL line {idx + 1} in {path}: {exc}") from exc
        if isinstance(obj, dict) and obj.get("policy"):
            recs[obj["policy"]] = obj
    return recs


# ---------------------------------------------------------------------------
# Subcommand 1: run-slm
# ---------------------------------------------------------------------------

def _build_bucket_prompts(
    *,
    prompt_mode: str,
    domain: str,
    text: str,
    max_buckets: int,
    max_chars_per_bucket: int,
    srv: Dict[str, Any],
    router_mod: Any,
    statutes: Any,
) -> Tuple[List[Dict[str, Any]], int]:
    """Return list of `{bucket_id, target_types, bucket_text, prompt}` and total bucket count."""
    if prompt_mode == "bucket":
        if router_mod is None:
            raise RuntimeError("clause_router.py is required for --prompt-mode bucket")
        route_fn = router_mod.route_policy_buckets
        route_params = set(inspect.signature(route_fn).parameters.keys())
        route_kw = {
            k: v
            for k, v in {
                "policy_text": text,
                "text": text,
                "max_buckets": max_buckets,
                "max_chars_per_bucket": max_chars_per_bucket,
                "max_chars": max_chars_per_bucket,
            }.items()
            if k in route_params
        }
        if "policy_text" in route_kw or "text" in route_kw:
            raw_buckets = route_fn(**route_kw)
        else:
            raw_buckets = route_fn(text, **route_kw)
        total_buckets = len(raw_buckets)
        selected = raw_buckets[:max_buckets]
        items: List[Dict[str, Any]] = []
        for idx, b in enumerate(selected):
            norm_b = _normalize_bucket_item(b, idx)
            fn = router_mod.build_focused_bucket_prompt
            params = set(inspect.signature(fn).parameters.keys())
            cand_kw = {
                "domain": domain,
                "bucket": b,
                "bucket_id": norm_b["bucket_id"],
                "target_types": norm_b["target_types"],
                "bucket_text": norm_b["bucket_text"],
                "statutes": statutes,
                "statutes_map": statutes,
                "statute_map": statutes,
                "dpdp_statutes": statutes,
                "max_chars": max_chars_per_bucket,
            }
            matched_kw = {k: v for k, v in cand_kw.items() if k in params}
            if matched_kw:
                prompt = fn(**matched_kw)
            else:
                prompt = fn(domain, b, statutes)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Empty prompt generated for {domain} / {norm_b['bucket_id']}")
            items.append(
                {
                    "bucket_id": norm_b["bucket_id"],
                    "target_types": norm_b["target_types"],
                    "bucket_text": norm_b["bucket_text"],
                    "prompt": prompt,
                }
            )
        return items, total_buckets

    # structured or compact mode via server chunker & prompt builder
    all_chunks = srv["chunk_policy_text"](text, int(max_chars_per_bucket), 2)
    total_buckets = len(all_chunks)
    if max_buckets is not None and max_buckets > 0:
        selected_chunks = [c for _, c in srv["select_operative_chunks"](all_chunks, int(max_buckets))]
    else:
        selected_chunks = all_chunks
    items = []
    for idx, ch_text in enumerate(selected_chunks):
        prompt = srv["_build_audit_prompt"](domain, ch_text, prompt_mode=prompt_mode)
        items.append(
            {
                "bucket_id": f"{prompt_mode}_{idx}",
                "target_types": [],
                "bucket_text": ch_text,
                "prompt": prompt,
            }
        )
    return items, total_buckets


def run_slm(a: argparse.Namespace) -> None:
    server_dir = Path(a.server)
    policies_dir = Path(a.policies)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    srv = load_server(server_dir)
    router_mod = None
    statutes = None
    if a.prompt_mode == "bucket":
        router_mod = load_clause_router(server_dir)
        statutes = _call_compat(
            router_mod.load_dpdp_bucket_statutes,
            tree_path=a.statutes,
            statutes_path=a.statutes,
            path=a.statutes,
        ) if a.statutes else router_mod.load_dpdp_bucket_statutes()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. Install a CUDA build of torch first.")

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    quant = str(getattr(a, "quant", "none") or "none")
    load_kw: Dict[str, Any] = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
    }
    if quant in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig

        if a.variant == "adapter" and a.merge_adapter:
            sys.exit("--merge-adapter cannot be combined with --quant 4bit/8bit; drop --merge-adapter.")
        if quant == "4bit":
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        load_kw["device_map"] = {"": 0}
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        load_kw["torch_dtype"] = torch.bfloat16
        load_kw["device_map"] = "auto"
        load_kw["max_memory"] = {0: a.gpu_memory, "cpu": a.cpu_memory}
        load_kw["offload_buffers"] = True

    model = AutoModelForCausalLM.from_pretrained(a.base, **load_kw)
    lora_scale = float(getattr(a, "lora_scale", 1.0))
    if a.variant == "adapter":
        from peft import PeftModel

        if not a.adapter:
            sys.exit("--adapter is required for --variant adapter")
        model = PeftModel.from_pretrained(model, a.adapter)
        if abs(lora_scale - 1.0) > 1e-6:
            # IMPORTANT: PEFT 0.15.2 LoraLayer.set_scale() ignores use_rslora
            # and drops 1/sqrt(r)! Mutate module.scaling directly instead.
            scaled_modules = 0
            for mod in model.modules():
                sc = getattr(mod, "scaling", None)
                if isinstance(sc, dict):
                    for k in list(sc.keys()):
                        if isinstance(sc[k], (int, float)):
                            sc[k] = float(sc[k]) * lora_scale
                            scaled_modules += 1
            print(f"[INFO] Applied rsLoRA-safe lora_scale={lora_scale} across {scaled_modules} LoRA modules")
        if a.merge_adapter:
            model = model.merge_and_unload()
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
    _sanitize_generation_config(model, tok, eos)

    scale_tag = "" if abs(lora_scale - 1.0) <= 1e-6 else f"_scale{str(lora_scale).replace('.', 'p')}"
    run_name = (
        f"{a.variant}_{a.prompt_mode}{scale_tag}"
        if quant == "none"
        else f"{a.variant}_{a.prompt_mode}_{quant}{scale_tag}"
    )
    manifest = build_run_manifest(
        variant=a.variant,
        prompt_mode=a.prompt_mode,
        base=a.base,
        adapter=a.adapter,
        merge_adapter=bool(a.merge_adapter),
        max_buckets=int(a.max_buckets),
        max_chars_per_bucket=int(a.max_chars_per_bucket),
        max_length=int(a.max_length),
        max_new_tokens=int(a.max_new_tokens),
        gpu_memory=a.gpu_memory,
        cpu_memory=a.cpu_memory,
        server_dir=server_dir,
        policies_dir=policies_dir,
        script_path=Path(__file__),
        torch_version=torch.__version__,
        gpu_name=torch.cuda.get_device_name(0),
        quant=quant,
    )
    mf = out_dir / f"{run_name}.manifest.json"
    if mf.exists() and json.loads(mf.read_text(encoding="utf-8")) != manifest:
        sys.exit(f"Manifest mismatch with {mf}. Use a new --out directory to avoid mixing runs.")
    mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log_path = out_dir / f"{run_name}.jsonl"
    done: Set[str] = set()
    if log_path.exists():
        done = set(_load_jsonl_records(log_path).keys())

    policy_paths = sorted(policies_dir.glob("*.txt"))
    if a.limit is not None:
        policy_paths = policy_paths[: int(a.limit)]

    max_length = int(a.max_length)
    max_new_tokens = int(a.max_new_tokens)

    with torch.inference_mode():
        for path in policy_paths:
            if path.name in done:
                continue
            text = read_policy(path)
            prompt_items, total_buckets = _build_bucket_prompts(
                prompt_mode=a.prompt_mode,
                domain=path.stem,
                text=text,
                max_buckets=int(a.max_buckets),
                max_chars_per_bucket=int(a.max_chars_per_bucket),
                srv=srv,
                router_mod=router_mod,
                statutes=statutes,
            )
            rec: Dict[str, Any] = {
                "policy": path.name,
                "prompt_mode": a.prompt_mode,
                "buckets_total": total_buckets,
                "buckets": [],
            }
            for b_item in prompt_items:
                # Single tokenization pass
                enc_full = tok(b_item["prompt"], return_tensors="pt", truncation=False)
                full_len = int(enc_full["input_ids"].shape[1])
                if full_len > max_length:
                    x = {k: v[:, :max_length].to(model.device) for k, v in enc_full.items()}
                else:
                    x = {k: v.to(model.device) for k, v in enc_full.items()}
                prompt_len = int(x["input_ids"].shape[1])

                t0 = time.perf_counter()
                y = model.generate(
                    **x,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                    stopping_criteria=StoppingCriteriaList(
                        [QuoteAwareStopAtClosingBrace(tok, prompt_len)]
                    ),
                )
                elapsed = round(time.perf_counter() - t0, 2)
                n_new = int(y.shape[1] - prompt_len)
                raw = tok.decode(y[0][prompt_len:], skip_special_tokens=False)
                raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                tps = n_new / max(elapsed, 0.01)
                print(
                    f"  [{path.name}] {b_item['bucket_id']}: in={full_len} out={n_new} {elapsed:.1f}s ({tps:.1f} tok/s)",
                    flush=True,
                )
                rec["buckets"].append(
                    {
                        "bucket_id": b_item["bucket_id"],
                        "target_types": b_item["target_types"],
                        "raw": raw,
                        "seconds": elapsed,
                        "prompt_tokens": full_len,
                        "new_tokens": n_new,
                        "truncated": full_len > max_length,
                        "bucket_text": b_item["bucket_text"],
                    }
                )
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            total_s = sum(b["seconds"] for b in rec["buckets"])
            print(
                f"{run_name} {path.name} {len(rec['buckets'])}/{total_buckets} bucket(s) {total_s:.1f}s",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Subcommand 2: score
# ---------------------------------------------------------------------------

def _run_scl_only(ac_mod: Any, text: str, domain: str) -> List[Dict[str, Any]]:
    with contextlib.redirect_stdout(io.StringIO()):
        rep = ac_mod.apply_statutory_compliance_layer(_empty_report(), text, domain)
    return _violations_list(rep)


def _run_statutory_engine(stat_mod: Any, text: str, domain: str) -> List[Dict[str, Any]]:
    with contextlib.redirect_stdout(io.StringIO()):
        res = stat_mod.evaluate_statutory_compliance(text, domain=domain)
    return _violations_list(res)


_CANONICAL_REJECTION_KEYS = (
    "fabricated_quote",
    "invalid_enum",
    "invalid_statute",
    "foreign_bleed",
    "duplicate",
)


def _verify_slm_findings(
    router_mod: Any,
    policy_text: str,
    raw_violations: List[Dict[str, Any]],
    domain: str,
    bucket_reports: List[Dict[str, Any]],
    return_details: bool = False,
) -> Any:
    """Run clause_router.verify_and_merge_findings.

    By default returns `(verified, kept, dropped)` for backwards compatibility,
    where `dropped` excludes deduplicated duplicates when the verifier reports
    `rejected_counts`. Pass `return_details=True` to receive
    `(verified, kept, dropped, duplicates_merged, rejected_counts)`.
    """
    fn = router_mod.verify_and_merge_findings
    raw_count = len(raw_violations)
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())

    # Try matching the module's parameter conventions explicitly.
    kwargs: Dict[str, Any] = {}
    if "policy_text" in params:
        kwargs["policy_text"] = policy_text
    elif "full_text" in params:
        kwargs["full_text"] = policy_text
    elif "text" in params:
        kwargs["text"] = policy_text

    if "domain" in params:
        kwargs["domain"] = domain

    if "layer_reports" in params:
        if bucket_reports:
            prepared_reports: List[Dict[str, Any]] = []
            for br in bucket_reports:
                if isinstance(br, dict):
                    item = copy.deepcopy(br)
                    item.setdefault("source", "slm")
                    prepared_reports.append(item)
            kwargs["layer_reports"] = prepared_reports or [
                {"source": "slm", "violations": copy.deepcopy(raw_violations)}
            ]
        else:
            kwargs["layer_reports"] = [{"source": "slm", "violations": copy.deepcopy(raw_violations)}]
    elif "findings" in params:
        kwargs["findings"] = copy.deepcopy(raw_violations)
    elif "violations" in params:
        kwargs["violations"] = copy.deepcopy(raw_violations)
    elif "reports" in params:
        kwargs["reports"] = copy.deepcopy(bucket_reports)
    elif "bucket_reports" in params:
        kwargs["bucket_reports"] = copy.deepcopy(bucket_reports)
    elif "report" in params:
        kwargs["report"] = {"violations": copy.deepcopy(raw_violations), "dpdp_trust_score": 100}

    with contextlib.redirect_stdout(io.StringIO()):
        if kwargs:
            res = _call_compat(fn, **kwargs)
        else:
            res = fn(copy.deepcopy(bucket_reports), policy_text)

    if isinstance(res, tuple) and len(res) >= 1:
        verified_obj = res[0]
    else:
        verified_obj = res
    verified = _violations_list(verified_obj)
    kept = len(verified)

    rejected_counts: Dict[str, int] = {rk: 0 for rk in _CANONICAL_REJECTION_KEYS}
    if isinstance(verified_obj, dict) and isinstance(verified_obj.get("rejected_counts"), dict):
        for rk, rv in verified_obj["rejected_counts"].items():
            try:
                rejected_counts[str(rk)] = int(rv)
            except (TypeError, ValueError):
                continue
        duplicates_merged = int(rejected_counts.get("duplicate", 0))
        dropped = sum(v for rk, v in rejected_counts.items() if rk != "duplicate")
    else:
        duplicates_merged = 0
        dropped = max(0, raw_count - kept)

    if return_details:
        return verified, kept, dropped, duplicates_merged, rejected_counts
    return verified, kept, dropped


def _discover_jsonl_logs(a: argparse.Namespace) -> List[Path]:
    if a.no_slm:
        return []
    if a.jsonl:
        p = Path(a.jsonl)
        if not p.exists():
            sys.exit(f"--jsonl file not found: {p}")
        return [p]
    search_dir = Path(a.in_dir) if a.in_dir else Path(a.out_dir)
    if not search_dir.exists():
        return []
    return sorted(search_dir.glob("*.jsonl"))


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val:.3f}"


def _fmt_wilson(w: Dict[str, Any]) -> str:
    if not w or w.get("n", 0) == 0 or w.get("rate") is None:
        return "N/A (0/0)"
    ci = w.get("ci95") or [0.0, 0.0]
    return f"{w['rate']:.3f} ({w['k']}/{w['n']}, CI [{ci[0]:.3f}, {ci[1]:.3f}], UCB95 {w['ucb95']:.3f})"


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Ssense Multi-Layer Evaluation Report")
    lines.append("")
    lines.append(f"- **Policies evaluated:** {report['policies']}")
    lines.append(f"- **Mode:** {'Deterministic only (--no-slm)' if report.get('no_slm') else 'Full neuro-symbolic (deterministic + SLM)'}")
    det_t = report.get("deterministic_timing", {})
    if det_t:
        lines.append(
            f"- **Deterministic runtime:** scl_regex={det_t.get('scl_regex_seconds', 0):.3f}s, "
            f"statutory_engine={det_t.get('statutory_engine_seconds', 0):.3f}s"
        )
    lines.append("")

    # 1. Main comparison table
    lines.append("## 1. Layer-by-Layer Comparison")
    lines.append("")
    lines.append(
        "| Condition | TP | FP | FN | Precision | Recall | Micro-F1 [95% CI] | F1^ω | Macro-F1 (gold) [95% CI] | Bal Acc | MCC | Clean FA |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cond, m in report["conditions"].items():
        ci_mic = m["ci95_bootstrap_by_policy"]["micro_f1"]
        ci_mac = m["ci95_bootstrap_by_policy"]["macro_f1_types_in_gold"]
        fa = m["false_alarm_on_clean_policies"]
        fa_str = "N/A" if fa.get("rate") is None else f"{fa['rate']:.3f} ({fa['k']}/{fa['n']})"
        lines.append(
            f"| `{cond}` | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['micro_f1']:.3f} [{ci_mic[0]:.3f}, {ci_mic[1]:.3f}] | "
            f"{m.get('severity_weighted_f1', 0.0):.3f} | "
            f"{m['macro_f1_types_in_gold']:.3f} [{ci_mac[0]:.3f}, {ci_mac[1]:.3f}] | "
            f"{m['balanced_accuracy']:.3f} | {m['mcc']:.3f} | {fa_str} |"
        )
    lines.append("")

    # 2. Layer contribution attribution
    if report.get("layer_attribution"):
        lines.append("## 2. Per-Layer Contribution Attribution")
        lines.append("")
        for group_name, attr_map in report["layer_attribution"].items():
            lines.append(f"### `{group_name}`")
            lines.append("")
            lines.append("| Layer | Emitted | TP Total | Unique TP | Shared TP | FP Total | Unique FP | Shared FP |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for ln, s in attr_map.items():
                lines.append(
                    f"| `{ln}` | {s['total_emitted']} | {s['tp_total']} | {s['unique_tp']} | {s['shared_tp']} | "
                    f"{s['fp_total']} | {s['unique_fp']} | {s['shared_fp']} |"
                )
            lines.append("")

    # 3. Raw output & verifier integrity checks
    if report.get("raw_output_checks"):
        lines.append("## 3. Raw Output, Grounding & Verifier Checks (95% Wilson CIs)")
        lines.append("")
        for run_key, chk in report["raw_output_checks"].items():
            lines.append(f"### `{run_key}`")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|---|---|")
            for metric_name in (
                "valid_json",
                "extracted_json_valid",
                "schema_valid_raw",
                "schema_valid",
                "quotes_found_in_text",
                "statute_reference_valid_rate",
                "out_of_range_citations",
                "outputs_with_foreign_law_terms",
                "foreign_law_citations",
                "quote_to_gold_match",
                "gold_statute_reference_accuracy",
            ):
                if metric_name in chk:
                    lines.append(f"| `{metric_name}` | {_fmt_wilson(chk[metric_name])} |")
            for count_name in (
                "input_prompts_truncated",
                "prompts_truncated",
                "outputs_truncated",
                "buckets_over_45s",
                "rejected_reports",
                "repaired_from_keys_count",
                "verifier_raw_violations",
                "verifier_kept_violations",
                "verifier_dropped_violations",
                "verifier_duplicates_merged",
            ):
                if count_name in chk:
                    lines.append(f"| `{count_name}` | {chk[count_name]} |")
            if chk.get("verifier_rejected_breakdown"):
                lines.append(
                    f"| `verifier_rejected_breakdown` | `{json.dumps(chk['verifier_rejected_breakdown'])}` |"
                )
            if chk.get("schema_error_breakdown"):
                lines.append(
                    f"| `schema_error_breakdown` | `{json.dumps(chk['schema_error_breakdown'])}` |"
                )
            lines.append("")

    # 4. Exact McNemar tests
    if report.get("mcnemar_exact"):
        lines.append("## 4. Paired Exact Two-Sided McNemar Tests")
        lines.append("")
        lines.append("| Comparison | b (A only right) | c (B only right) | Discordant | Chi2_cc | p (two-sided) | Method |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for comp, res in report["mcnemar_exact"].items():
            lines.append(
                f"| `{comp}` | {res['b']} | {res['c']} | {res['n_discordant']} | "
                f"{res['chi2_cc']:.4f} | {res['p_two_sided']:.6g} | {res['method']} |"
            )
        lines.append("")

    # 5. Timing summary
    if report.get("timing_by_run"):
        lines.append("## 5. Inference Timing Summary (Per Bucket)")
        lines.append("")
        lines.append("| Run | Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | >45s | In Trunc | Out Trunc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rk, t in report["timing_by_run"].items():
            if t.get("sections", 0) == 0:
                lines.append(f"| `{rk}` | 0 | - | - | - | - | - | - | - | - | - | - | - |")
            else:
                lines.append(
                    f"| `{rk}` | {t['sections']} | {t['sec_min']:.2f} | {t['sec_median']:.2f} | "
                    f"{t['sec_mean']:.2f} | {t['sec_p95']:.2f} | {t['sec_max']:.2f} | {t['sec_total']:.2f} | "
                    f"{t['in_tok_mean']:.1f} | {t['out_tok_mean']:.1f} | {t['over_45s']} | "
                    f"{t.get('input_prompts_truncated', t['prompt_truncated'])} | {t.get('outputs_truncated', 0)} |"
                )
        lines.append("")

    if report.get("policy_timing_by_run"):
        lines.append("### End-to-End Per-Policy Timing Summary")
        lines.append("")
        lines.append("| Run | Policies | Avg Buckets | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | >45s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rk, pt in report["policy_timing_by_run"].items():
            if pt.get("policies", 0) == 0:
                lines.append(f"| `{rk}` | 0 | - | - | - | - | - | - | - | - |")
            else:
                lines.append(
                    f"| `{rk}` | {pt['policies']} | {pt['buckets_mean']:.2f} | {pt['sec_min']:.2f} | "
                    f"{pt['sec_median']:.2f} | {pt['sec_mean']:.2f} | {pt['sec_p95']:.2f} | "
                    f"{pt['sec_max']:.2f} | {pt['sec_total']:.2f} | {pt['policies_over_45s']} |"
                )
        lines.append("")

    # 6. Per-type F1 breakdown
    if report["conditions"]:
        lines.append("## 6. Per-Type F1 Breakdown (Types Present in Gold)")
        lines.append("")
        cond_keys = list(report["conditions"].keys())
        all_types: Set[str] = set()
        for m in report["conditions"].values():
            all_types.update(m.get("per_type", {}).keys())
        header = "| Violation Type | Gold Support | " + " | ".join(f"`{c}`" for c in cond_keys) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in cond_keys) + "|"
        lines.append(header)
        lines.append(sep)
        for vt in sorted(all_types):
            # Support = tp + fn (invariant across conditions)
            first_m = report["conditions"][cond_keys[0]]
            pt0 = first_m.get("per_type", {}).get(vt, {"tp": 0, "fn": 0})
            support = pt0["tp"] + pt0["fn"]
            row_cells = []
            for ck in cond_keys:
                pt = report["conditions"][ck].get("per_type", {}).get(vt)
                row_cells.append(f"{pt['f1']:.3f} ({pt['tp']}/{pt['fp']}/{pt['fn']})" if pt else "-")
            lines.append(f"| `{vt}` | {support} | " + " | ".join(row_cells) + " |")
        lines.append("")

    return "\n".join(lines)


def score(a: argparse.Namespace) -> Dict[str, Any]:
    import jsonschema

    server_dir = Path(a.server)
    policies_dir = Path(a.policies)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    srv = load_server(server_dir)
    ac_mod = load_audit_corrector(server_dir)
    stat_mod = load_statutory_engine(server_dir)
    severity_deductions = getattr(ac_mod, "_SEVERITY_DEDUCTIONS", {})

    schema = srv["get_dpdp_schema"]()
    validator_cls = jsonschema.validators.validator_for(schema)
    schema_validator = validator_cls(schema)
    types: List[str] = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    gold_full = load_gold_full(a.gold, types)
    gold: Dict[str, Set[str]] = {k: {v["type"] for v in items} for k, items in gold_full.items()}
    names = sorted(gold)
    clean_policies = [n for n in names if not gold[n]]
    texts = {n: read_policy(policies_dir / n) for n in names}

    has_gold_quotes = any(v.get("quote") for items in gold_full.values() for v in items)
    has_gold_sections = any(
        (v.get("section") or v.get("statute_reference"))
        for items in gold_full.values()
        for v in items
    )

    # --- Deterministic layers (always evaluated) ---
    scl_by_policy: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for n in names:
        scl_by_policy[n] = _run_scl_only(ac_mod, texts[n], n)
    t_scl = round(time.perf_counter() - t0, 4)

    stat_by_policy: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for n in names:
        stat_by_policy[n] = _run_statutory_engine(stat_mod, texts[n], n)
    t_stat = round(time.perf_counter() - t0, 4)

    stat_no_m06_by_policy: Dict[str, List[Dict[str, Any]]] = {
        n: [v for v in stat_by_policy[n] if v.get("rule_id") != "DPDP-M06"]
        for n in names
    }

    preds: Dict[str, Dict[str, Set[str]]] = {
        "scl_regex_only": {n: _types_of_violations(scl_by_policy[n]) for n in names},
        "statutory_engine_only": {n: _types_of_violations(stat_by_policy[n]) for n in names},
        "statutory_engine_no_m06": {n: _types_of_violations(stat_no_m06_by_policy[n]) for n in names},
    }

    det_combined_preds: Dict[str, Set[str]] = {}
    det_provenance: Dict[str, Dict[str, Set[str]]] = {}
    for n in names:
        _, prov = merge_violations_with_provenance(
            {
                "statutory_engine": stat_by_policy[n],
                "scl_regex": scl_by_policy[n],
            },
            severity_deductions=severity_deductions,
        )
        det_provenance[n] = prov
        det_combined_preds[n] = set(prov.keys())
    preds["deterministic_combined"] = det_combined_preds

    report: Dict[str, Any] = {
        "policies": len(names),
        "no_slm": bool(a.no_slm),
        "deterministic_timing": {
            "scl_regex_seconds": t_scl,
            "statutory_engine_seconds": t_stat,
        },
        "conditions": {},
        "raw_output_checks": {},
        "timing_by_run": {},
        "policy_timing_by_run": {},
        "layer_attribution": {
            "deterministic_combined": compute_layer_attribution(
                det_provenance, gold, names, ("statutory_engine", "scl_regex")
            )
        },
        "mcnemar_exact": {
            "deterministic_combined vs scl_regex_only": mcnemar_conditions(
                preds["deterministic_combined"], preds["scl_regex_only"], gold, names, types
            ),
            "deterministic_combined vs statutory_engine_only": mcnemar_conditions(
                preds["deterministic_combined"], preds["statutory_engine_only"], gold, names, types
            ),
            "statutory_engine_no_m06 vs statutory_engine_only": mcnemar_conditions(
                preds["statutory_engine_no_m06"], preds["statutory_engine_only"], gold, names, types
            ),
        },
    }

    # --- SLM layers (unless --no-slm) ---
    logs = _discover_jsonl_logs(a)
    if not a.no_slm and logs:
        router_mod = load_clause_router(server_dir)
        single_log = len(logs) == 1
        cli_max_new = getattr(a, "max_new_tokens", None)

        for log_path in logs:
            stem = log_path.stem
            prefix = "" if single_log else f"{stem}/"
            key_raw = f"{prefix}slm_raw"
            key_ver = f"{prefix}slm_verified"
            key_full = f"{prefix}ssense_full_neuro_symbolic"
            key_active_raw = f"{prefix}ssense_active_neuro_symbolic"
            key_active_ver = f"{prefix}ssense_active_neuro_symbolic_verified"
            run_label = stem

            max_new_thresh, max_new_source = _infer_max_new_tokens(log_path, cli_max_new)

            recs = _load_jsonl_records(log_path)
            missing = sorted(set(names) - set(recs))
            if missing:
                sys.exit(f"{log_path}: missing outputs for {missing[:5]} ({len(missing)} total).")

            slm_raw_preds: Dict[str, Set[str]] = {}
            slm_ver_preds: Dict[str, Set[str]] = {}
            full_preds: Dict[str, Set[str]] = {}
            full_provenance: Dict[str, Dict[str, Set[str]]] = {}
            active_raw_preds: Dict[str, Set[str]] = {}
            active_raw_provenance: Dict[str, Dict[str, Set[str]]] = {}
            active_ver_preds: Dict[str, Set[str]] = {}
            active_ver_provenance: Dict[str, Dict[str, Set[str]]] = {}

            schema_errors: Dict[str, int] = {}
            verifier_rejected_breakdown: Dict[str, int] = {rk: 0 for rk in _CANONICAL_REJECTION_KEYS}

            k = dict(
                buckets=0,
                json_ok=0,
                extracted_json_ok=0,
                schema_ok_raw=0,
                schema_ok=0,
                truncated=0,
                outputs_truncated=0,
                slow=0,
                failed=0,
                repaired_keys=0,
                quotes=0,
                grounded=0,
                refs=0,
                bad_refs=0,
                foreign=0,
                foreign_citations=0,
                verifier_raw=0,
                verifier_kept=0,
                verifier_dropped=0,
                verifier_duplicates_merged=0,
                gold_quote_checked=0,
                gold_quote_matched=0,
                gold_ref_checked=0,
                gold_ref_matched=0,
            )

            for n in names:
                buckets = _policy_records_buckets(recs[n])
                policy_text_norm = norm(texts[n])
                bucket_reports: List[Dict[str, Any]] = []
                raw_viols_all: List[Dict[str, Any]] = []

                for b in buckets:
                    k["buckets"] += 1
                    k["truncated"] += int(bool(b.get("truncated", False)))
                    new_tok = b.get("new_tokens")
                    is_out_trunc = bool(b.get("output_truncated", False))
                    if max_new_thresh is not None and isinstance(new_tok, (int, float)) and not isinstance(new_tok, bool):
                        is_out_trunc = is_out_trunc or (int(new_tok) >= max_new_thresh)
                    k["outputs_truncated"] += int(is_out_trunc)
                    k["slow"] += int(float(b.get("seconds", 0.0)) > 45.0)

                    raw_orig = str(b.get("raw", ""))
                    extracted = extract_json_object(raw_orig)
                    raw_cand = extracted if extracted else (raw_orig if raw_orig.startswith("{") else "{\n" + raw_orig)
                    k["foreign"] += int(bool(re.search(FOREIGN, raw_orig, re.I)))

                    # Strict pre-repair JSON & schema validity on raw_orig
                    try:
                        obj_raw = json.loads(raw_orig)
                        k["json_ok"] += 1
                        if schema_validator.is_valid(obj_raw):
                            k["schema_ok_raw"] += 1
                    except ValueError:
                        pass

                    # Extracted JSON & strict pre-repair schema validity + error breakdown on raw_cand
                    parsed_obj = None
                    try:
                        obj = json.loads(raw_cand)
                        parsed_obj = obj
                        k["extracted_json_ok"] += 1
                        errs = list(schema_validator.iter_errors(obj))
                        if not errs:
                            k["schema_ok"] += 1
                        else:
                            for err in errs:
                                ek = _format_schema_error(err)
                                schema_errors[ek] = schema_errors.get(ek, 0) + 1
                    except ValueError:
                        pass

                    k["foreign_citations"] += int(bool(has_foreign_law_citation(raw_cand, parsed_obj)))

                    b_text_norm = norm(b.get("bucket_text", "")) or policy_text_norm
                    for q_raw in re.findall(r'"evidence_quote"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_cand):
                        q = _unescape_json_str(q_raw)
                        k["quotes"] += 1
                        qn = norm(q)
                        k["grounded"] += int(bool(qn) and (qn in b_text_norm or qn in policy_text_norm))

                    for ref_raw in re.findall(r'"statute_reference"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_cand):
                        k["refs"] += 1
                        k["bad_refs"] += int(not validate_all_statute_refs(_unescape_json_str(ref_raw)))

                    # Non-silent key normalization & repair via security.py
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            rep = srv["validate_and_repair_report"](raw_cand)
                        if rep.get("_repaired_from_keys"):
                            k["repaired_keys"] += 1
                        rep_meta = dict(rep)
                        rep_meta.setdefault("source", "slm")
                        rep_meta.setdefault("bucket_id", str(b.get("bucket_id", "")))
                        rep_meta.setdefault("bucket_chars", len(str(b.get("bucket_text") or "")))
                        for span_key in ("bucket_spans", "spans", "bucket_start", "bucket_end"):
                            if span_key in b:
                                rep_meta[span_key] = b[span_key]
                        bucket_reports.append(rep_meta)
                        raw_viols_all.extend(_violations_list(rep))
                    except ValueError:
                        k["failed"] += 1

                slm_raw_preds[n] = _types_of_violations(raw_viols_all)

                # Verifier layer (verbatim quote + citation + foreign-law filter)
                verified_viols, kept, dropped, dup_merged, rej_counts = _verify_slm_findings(
                    router_mod=router_mod,
                    policy_text=texts[n],
                    raw_violations=raw_viols_all,
                    domain=n,
                    bucket_reports=bucket_reports,
                    return_details=True,
                )
                k["verifier_raw"] += len(raw_viols_all)
                k["verifier_kept"] += kept
                k["verifier_dropped"] += dropped
                k["verifier_duplicates_merged"] += dup_merged
                for rk, rv in rej_counts.items():
                    verifier_rejected_breakdown[rk] = verifier_rejected_breakdown.get(rk, 0) + int(rv)
                slm_ver_preds[n] = _types_of_violations(verified_viols)

                # Full neuro-symbolic merge with provenance
                _, prov = merge_violations_with_provenance(
                    {
                        "slm_verified": verified_viols,
                        "statutory_engine": stat_by_policy[n],
                        "scl_regex": scl_by_policy[n],
                    },
                    severity_deductions=severity_deductions,
                )
                full_provenance[n] = prov
                full_preds[n] = set(prov.keys())

                # Active-claim neuro-symbolic merges (excluding DPDP-M06 silence omission)
                _, prov_ar = merge_violations_with_provenance(
                    {
                        "slm_raw": raw_viols_all,
                        "statutory_engine_no_m06": stat_no_m06_by_policy[n],
                        "scl_regex": scl_by_policy[n],
                    },
                    severity_deductions=severity_deductions,
                )
                active_raw_provenance[n] = prov_ar
                active_raw_preds[n] = set(prov_ar.keys())

                _, prov_av = merge_violations_with_provenance(
                    {
                        "slm_verified": verified_viols,
                        "statutory_engine_no_m06": stat_no_m06_by_policy[n],
                        "scl_regex": scl_by_policy[n],
                    },
                    severity_deductions=severity_deductions,
                )
                active_ver_provenance[n] = prov_av
                active_ver_preds[n] = set(prov_av.keys())

                # Optional gold quote / section match on verified SLM predictions
                for gv in gold_full[n]:
                    g_type = gv["type"]
                    matching = [pv for pv in verified_viols if pv.get("violation_type") == g_type]
                    if not matching:
                        continue
                    if has_gold_quotes and gv.get("quote"):
                        g_qn = norm(gv["quote"])
                        if g_qn:
                            k["gold_quote_checked"] += 1
                            if any(
                                quote_matches_gold(pv.get("evidence_quote", ""), gv["quote"])
                                for pv in matching
                            ):
                                k["gold_quote_matched"] += 1
                    g_sec = gv.get("section") or gv.get("statute_reference")
                    if has_gold_sections and g_sec:
                        g_root = _statute_root(g_sec)
                        if g_root is not None:
                            k["gold_ref_checked"] += 1
                            if any(_statute_root(pv.get("statute_reference", "")) == g_root for pv in matching):
                                k["gold_ref_matched"] += 1

            preds[key_raw] = slm_raw_preds
            preds[key_ver] = slm_ver_preds
            preds[key_full] = full_preds
            preds[key_active_raw] = active_raw_preds
            preds[key_active_ver] = active_ver_preds

            b_cnt = k["buckets"]
            checks: Dict[str, Any] = {
                "valid_json": wilson(k["json_ok"], b_cnt),
                "extracted_json_valid": wilson(k["extracted_json_ok"], b_cnt),
                "schema_valid_raw": wilson(k["schema_ok_raw"], b_cnt),
                "schema_valid": wilson(k["schema_ok"], b_cnt),
                "schema_error_breakdown": dict(sorted(schema_errors.items(), key=lambda kv: (-kv[1], kv[0]))),
                "quotes_found_in_text": wilson(k["grounded"], k["quotes"]),
                "statute_reference_valid_rate": wilson(k["refs"] - k["bad_refs"], k["refs"]),
                "out_of_range_citations": wilson(k["bad_refs"], k["refs"]),
                "outputs_with_foreign_law_terms": wilson(k["foreign"], b_cnt),
                "foreign_law_citations": wilson(k["foreign_citations"], b_cnt),
                "input_prompts_truncated": k["truncated"],
                "prompts_truncated": k["truncated"],
                "outputs_truncated": k["outputs_truncated"],
                "max_new_tokens_threshold": max_new_thresh,
                "max_new_tokens_source": max_new_source,
                "buckets_over_45s": k["slow"],
                "rejected_reports": k["failed"],
                "repaired_from_keys_count": k["repaired_keys"],
                "verifier_raw_violations": k["verifier_raw"],
                "verifier_kept_violations": k["verifier_kept"],
                "verifier_dropped_violations": k["verifier_dropped"],
                "verifier_duplicates_merged": k["verifier_duplicates_merged"],
                "verifier_rejected_breakdown": verifier_rejected_breakdown,
            }
            if has_gold_quotes:
                checks["quote_to_gold_match"] = wilson(k["gold_quote_matched"], k["gold_quote_checked"])
            if has_gold_sections:
                checks["gold_statute_reference_accuracy"] = wilson(
                    k["gold_ref_matched"], k["gold_ref_checked"]
                )
            report["raw_output_checks"][run_label] = checks

            ts = timing_summary(_to_timing_recs(recs))
            ts["input_prompts_truncated"] = k["truncated"]
            ts["outputs_truncated"] = k["outputs_truncated"]
            ts["max_new_tokens_threshold"] = max_new_thresh
            report["timing_by_run"][run_label] = ts
            report["policy_timing_by_run"][run_label] = policy_timing_summary(recs)

            report["layer_attribution"][key_full] = compute_layer_attribution(
                full_provenance, gold, names, ("slm_verified", "statutory_engine", "scl_regex")
            )
            report["layer_attribution"][key_active_raw] = compute_layer_attribution(
                active_raw_provenance, gold, names, ("slm_raw", "statutory_engine_no_m06", "scl_regex")
            )
            report["layer_attribution"][key_active_ver] = compute_layer_attribution(
                active_ver_provenance, gold, names, ("slm_verified", "statutory_engine_no_m06", "scl_regex")
            )
            report["mcnemar_exact"][f"{key_full} vs {key_raw}"] = mcnemar_conditions(
                full_preds, slm_raw_preds, gold, names, types
            )
            report["mcnemar_exact"][f"{key_full} vs deterministic_combined"] = mcnemar_conditions(
                full_preds, preds["deterministic_combined"], gold, names, types
            )
            report["mcnemar_exact"][f"{key_ver} vs {key_raw}"] = mcnemar_conditions(
                slm_ver_preds, slm_raw_preds, gold, names, types
            )
            report["mcnemar_exact"][f"{key_active_raw} vs {key_full}"] = mcnemar_conditions(
                active_raw_preds, full_preds, gold, names, types
            )
            report["mcnemar_exact"][f"{key_active_ver} vs {key_full}"] = mcnemar_conditions(
                active_ver_preds, full_preds, gold, names, types
            )
            report["mcnemar_exact"][f"{key_active_ver} vs {key_active_raw}"] = mcnemar_conditions(
                active_ver_preds, active_raw_preds, gold, names, types
            )

    # --- Compute metrics & bootstrap CIs for every condition ---
    reps = int(a.bootstrap_reps)
    for cond, pred in preds.items():
        m = metrics(gold, pred, names, types)
        m["ci95_bootstrap_by_policy"] = bootstrap(gold, pred, names, types, reps=reps)
        m["false_alarm_on_clean_policies"] = wilson(
            sum(bool(pred.get(n)) for n in clean_policies), len(clean_policies)
        )
        m["predictions"] = {n: sorted(pred.get(n, set())) for n in names}
        report["conditions"][cond] = m

    json_path = out_dir / "multi_layer_metrics.json"
    md_path = out_dir / "multi_layer_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"{'condition':<40}{'P':>7}{'R':>7}{'micF1':>7}{'F1w':>7}{'macF1':>7}{'MCC':>7}")
    for cond, m in report["conditions"].items():
        print(
            f"{cond:<40}"
            + "".join(
                f"{m[x]:7.3f}"
                for x in ("precision", "recall", "micro_f1", "severity_weighted_f1", "macro_f1_types_in_gold", "mcc")
            )
        )
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ssense multi-layer neuro-symbolic evaluation harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run-slm", help="Run focused multi-bucket RAG-grounded SLM inference on GPU")
    r.add_argument("--server", default=str(REPO_ROOT / "apps" / "slm-server"))
    r.add_argument("--policies", required=True)
    r.add_argument("--base", required=True)
    r.add_argument("--adapter", default=None)
    r.add_argument("--variant", choices=["base", "adapter"], required=True)
    r.add_argument("--merge-adapter", action="store_true")
    r.add_argument("--lora-scale", type=float, default=1.0, help="rsLoRA-safe multiplier on effective adapter scaling (1.0 = default)")
    r.add_argument("--prompt-mode", choices=["bucket", "structured", "compact"], default="bucket")
    r.add_argument("--max-buckets", type=int, default=5)
    r.add_argument("--max-chars-per-bucket", type=int, default=6000)
    r.add_argument("--max-new-tokens", type=int, default=1024)
    r.add_argument("--max-length", type=int, default=4096)
    r.add_argument("--gpu-memory", default="9GiB")
    r.add_argument("--cpu-memory", default="24GiB")
    r.add_argument("--quant", choices=["none", "4bit", "8bit"], default="none")
    r.add_argument("--statutes", default=None, help="Optional path override for DPDP bucket statutes")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", default="eval/run3_multilayer")

    s = sub.add_parser("score", help="Score all layers and combinations side-by-side")
    s.add_argument("--server", default=str(REPO_ROOT / "apps" / "slm-server"))
    s.add_argument("--policies", required=True)
    s.add_argument("--gold", required=True)
    s.add_argument("--jsonl", default=None, help="Single saved SLM JSONL file to score")
    s.add_argument("--in-dir", default=None, help="Directory to discover *.jsonl SLM outputs")
    s.add_argument("--out-dir", required=True, help="Directory to write JSON + Markdown reports")
    s.add_argument("--no-slm", action="store_true", help="Benchmark deterministic layers only (<1s)")
    s.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens used for output-truncation detection")
    s.add_argument("--bootstrap-reps", type=int, default=2000)

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run-slm":
        run_slm(args)
    elif args.cmd == "score":
        score(args)
    else:
        parser.error(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
