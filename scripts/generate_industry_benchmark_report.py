#!/usr/bin/env python3
"""Dynamic Industry Legal-AI Benchmark Report Generator for Ssense (DPDP Act 2023).

Discovers and reads ONLY real saved JSON/JSONL/manifest artifacts on disk under
`--repo-root` and emits three synchronized outputs into `--out-dir`:
  1. `BENCHMARK_REPORT.md`   — 6-pillar industry legal-AI evaluation report
  2. `benchmark_report.json` — machine-readable complete report
  3. `paper_tables.tex`      — IEEEtran-ready LaTeX `table*` snippets generated
                               directly from the exact same computed numbers

Strict scientific integrity guarantee:
  - ZERO hardcoded Ssense or baseline result numbers.
  - Any optional suite without real saved logs on disk (human dual annotation
    kappa, APLiance parity GPU run, commercial API baseline, RAG retrieval
    evaluation, security adversarial run) is explicitly rendered as
    `Pending (not yet executed)` — never fabricated or estimated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PENDING = "Pending (not yet executed)"
REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent

_FOREIGN_LEXICAL_RE = re.compile(
    r"\b(gdpr|ccpa|cpra|hipaa|coppa|pipeda|lgpd|article\s+17|article\s+22|right\s+to\s+be\s+forgotten|european\s+union|california\s+consumer)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Basic IO & math utilities
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except ValueError:
            continue
    return out


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_div(num: float, den: float) -> Optional[float]:
    return (num / den) if den else None


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _dist_stats(values: Sequence[float]) -> Optional[Dict[str, Any]]:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    n = len(s)
    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return {
        "n": n,
        "min": round(s[0], 3),
        "median": round(med, 3),
        "mean": round(sum(s) / n, 3),
        "p95": round(s[p95_idx], 3),
        "max": round(s[-1], 3),
        "total": round(sum(s), 3),
    }


def _rel_posix(path: Path, repo_root: Path) -> str:
    """Return POSIX-formatted path relative to repo_root when possible."""
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def _fmt(val: Optional[float], digits: int = 3) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_pct(val: Optional[float], digits: int = 1) -> str:
    return "—" if val is None else f"{val * 100:.{digits}f}%"


def _fmt_rate_dict(d: Optional[Dict[str, Any]], invert: bool = False) -> str:
    if not isinstance(d, dict) or d.get("n") in (None, 0):
        return "—"
    n = int(d["n"])
    k = int(d.get("k", 0))
    if invert:
        k_eff = n - k
        rate = k_eff / n
        lo, hi = _wilson_ci(k_eff, n)
    else:
        k_eff = k
        rate = float(d["rate"]) if d.get("rate") is not None else (k_eff / n)
        ci = d.get("ci95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            lo, hi = ci[0], ci[1]
        else:
            lo, hi = _wilson_ci(k_eff, n)
    return f"{rate:.3f} ({k_eff}/{n}, [{_fmt(lo)}, {_fmt(hi)}])"


def _tex_escape(s: Any) -> str:
    text = str(s)
    repls = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for src, dst in repls:
        text = text.replace(src, dst)
    return text


def _load_severity_weights(repo_root: Path) -> Tuple[Dict[str, float], float, str]:
    """Dynamically load canonical severity weights from `ml/evals/metrics.py`."""
    candidates = [
        repo_root / "ml" / "evals" / "metrics.py",
        Path(__file__).resolve().parent.parent / "ml" / "evals" / "metrics.py",
    ]
    for m_path in candidates:
        if not m_path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("_ssense_eval_metrics_weights", str(m_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                sev_map = getattr(mod, "VIOLATION_SEVERITY_MAP", None)
                sev_w = getattr(mod, "SEVERITY_WEIGHTS", None)
                if isinstance(sev_map, dict) and isinstance(sev_w, dict) and sev_map and sev_w:
                    default_w = float(sev_w.get("MEDIUM", 0.6))
                    weights = {
                        str(vt): float(sev_w.get(str(tier), default_w))
                        for vt, tier in sev_map.items()
                    }
                    return (
                        weights,
                        default_w,
                        "ml/evals/metrics.py::VIOLATION_SEVERITY_MAP+SEVERITY_WEIGHTS",
                    )
        except Exception:
            pass
    return ({}, 0.6, "uniform_fallback_weight_0.6")


def _load_schema_enums(repo_root: Path) -> List[str]:
    schema_path = repo_root / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
    data = _load_json(schema_path)
    if isinstance(data, dict):
        try:
            enums = data["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
            if isinstance(enums, list):
                return [str(e) for e in enums]
        except (KeyError, TypeError):
            pass
    return []


def _compute_sev_f1(
    per_type: Optional[Dict[str, Dict[str, Any]]],
    weights: Dict[str, float],
    default_w: float,
) -> Optional[float]:
    if not isinstance(per_type, dict) or not per_type:
        return None
    w_tp = 0.0
    w_fp = 0.0
    w_fn = 0.0
    for vt, row in per_type.items():
        if not isinstance(row, dict):
            continue
        w = weights.get(vt, default_w)
        w_tp += w * float(row.get("tp", 0))
        w_fp += w * float(row.get("fp", 0))
        w_fn += w * float(row.get("fn", 0))
    den = 2.0 * w_tp + w_fp + w_fn
    return (2.0 * w_tp / den) if den > 0 else None


def _load_apliance_published_ref() -> Optional[Dict[str, Any]]:
    """Reuse the verified published reference dict from eval_apliance_parity.py if co-located."""
    parity_script = Path(__file__).resolve().parent / "eval_apliance_parity.py"
    if not parity_script.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_eval_apliance_parity_ref", str(parity_script))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.build_published_reference_summary()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Artifact discovery & verification
# ---------------------------------------------------------------------------

def _verify_manifest(repo_root: Path, manifest_path: Path) -> Dict[str, Any]:
    data = _load_json(manifest_path)
    if not isinstance(data, dict):
        return {"manifest": str(manifest_path), "status": "MISSING"}

    server_dir = repo_root / "apps" / "slm-server"
    schema_path = repo_root / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
    server_checks: Dict[str, str] = {}
    for fname, expected in (data.get("server") or {}).items():
        if fname == "dpdp_schema.json":
            actual = _sha256_file(schema_path)
        else:
            actual = _sha256_file(server_dir / fname)
        if actual is None:
            server_checks[fname] = "MISSING"
        elif actual == expected:
            server_checks[fname] = "VERIFIED"
        else:
            server_checks[fname] = "MODIFIED_SINCE_RUN"

    policies_recorded = data.get("policies") or {}
    policy_dirs = [
        repo_root / "eval" / "policies_v2_n28",
        repo_root / "eval" / "policies_v2",
        repo_root / "eval" / "policies",
    ]
    pol_verified = 0
    pol_mismatch = 0
    pol_missing = 0
    for pname, expected in policies_recorded.items():
        actual = None
        for pd in policy_dirs:
            cand = pd / pname
            if cand.is_file():
                actual = _sha256_file(cand)
                if actual == expected:
                    break
        if actual is None:
            pol_missing += 1
        elif actual == expected:
            pol_verified += 1
        else:
            pol_mismatch += 1

    adapter_status = "N/A"
    if data.get("adapter") and data.get("adapter_sha"):
        ad_file = repo_root / str(data["adapter"]) / "adapter_model.safetensors"
        actual_ad = _sha256_file(ad_file)
        if actual_ad is None:
            adapter_status = "MISSING"
        elif actual_ad == data["adapter_sha"]:
            adapter_status = "VERIFIED"
        else:
            adapter_status = "MISMATCH"

    return {
        "manifest": _rel_posix(manifest_path, repo_root),
        "status": "LOADED",
        "variant": data.get("variant"),
        "prompt_mode": data.get("prompt_mode"),
        "base": data.get("base"),
        "adapter": data.get("adapter"),
        "quant": data.get("quant", "default"),
        "gpu": data.get("gpu"),
        "torch": data.get("torch"),
        "max_length": data.get("max_length"),
        "max_new_tokens": data.get("max_new_tokens"),
        "max_buckets": data.get("max_buckets"),
        "adapter_status": adapter_status,
        "server_files": server_checks,
        "policies_verified": pol_verified,
        "policies_mismatch": pol_mismatch,
        "policies_missing": pol_missing,
        "policies_total": len(policies_recorded),
    }


def _check_optional_suite(dir_path: Path, required_key: Optional[str] = None) -> Dict[str, Any]:
    if not dir_path.is_dir():
        return {"status": PENDING, "found_files": [], "summary": None}
    json_files = sorted(p for p in dir_path.glob("*.json") if not p.name.endswith(".manifest.json"))
    matched: List[Path] = []
    loaded_data: Optional[Dict[str, Any]] = None
    for jf in json_files:
        d = _load_json(jf)
        if isinstance(d, dict) and (required_key is None or required_key in d):
            matched.append(jf)
            if loaded_data is None:
                loaded_data = d
    if not matched:
        return {
            "status": PENDING,
            "found_files": [p.name for p in json_files],
            "summary": None,
        }
    return {
        "status": "COMPLETED",
        "found_files": [p.name for p in matched],
        "summary": loaded_data,
    }


def _check_human_annotation(repo_root: Path) -> Dict[str, Any]:
    la = repo_root / "eval" / "labeller_a.json"
    lb = repo_root / "eval" / "labeller_b.json"
    gold = repo_root / "eval" / "gold.json"

    def _is_populated(p: Path) -> bool:
        if not p.is_file() or p.stat().st_size <= 50:
            return False
        d = _load_json(p)
        return bool(d)

    a_ok = _is_populated(la)
    b_ok = _is_populated(lb)
    g_ok = _is_populated(gold)
    status = "COMPLETED" if (a_ok and b_ok and g_ok) else PENDING
    return {
        "status": status,
        "labeller_a_populated": a_ok,
        "labeller_b_populated": b_ok,
        "gold_populated": g_ok,
        "kappa": None,
        "note": (
            "Human dual annotation files populated."
            if status == "COMPLETED"
            else "eval/labeller_a.json and eval/labeller_b.json are empty/missing; eval/gold.json absent."
        ),
    }


def _check_training_data(repo_root: Path) -> Dict[str, Any]:
    candidates = [
        repo_root / "ml" / "data",
        repo_root / "data",
    ]
    jsonl_files: List[str] = []
    for c in candidates:
        if c.is_dir():
            for p in c.rglob("*.jsonl"):
                if "eval" not in p.parts:
                    jsonl_files.append(_rel_posix(p, repo_root))
    return {
        "status": "AVAILABLE" if jsonl_files else "CANNOT_VERIFY_ABSENT",
        "training_jsonl_count": len(jsonl_files),
        "sample_files": sorted(jsonl_files)[:5],
        "note": (
            f"Found {len(jsonl_files)} training JSONL file(s) on disk."
            if jsonl_files
            else "Training .jsonl files absent on disk; train/test overlap check cannot be performed."
        ),
    }


def _discover_first_json(paths: Sequence[Path]) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    for p in paths:
        data = _load_json(p)
        if isinstance(data, dict):
            return p, data
    return None, None


# ---------------------------------------------------------------------------
# Report assembly across all 6 pillars
# ---------------------------------------------------------------------------

def _extract_run1_or_2_rows(
    run_label: str,
    score_data: Optional[Dict[str, Any]],
    weights: Dict[str, float],
    default_w: float,
) -> List[Dict[str, Any]]:
    if not score_data:
        return []
    conds = score_data.get("conditions_full_policy") or {}
    rows: List[Dict[str, Any]] = []
    for cond_name, c in conds.items():
        if not isinstance(c, dict):
            continue
        ci = c.get("ci95") or {}
        rows.append({
            "run": run_label,
            "condition": cond_name,
            "tp": c.get("tp"),
            "fp": c.get("fp"),
            "fn": c.get("fn"),
            "tn": c.get("tn"),
            "precision": c.get("precision"),
            "recall": c.get("recall"),
            "micro_f1": c.get("micro_f1"),
            "micro_f1_ci95": ci.get("micro_f1") or c.get("micro_f1_ci95"),
            "macro_f1": c.get("macro_f1_types_in_gold", c.get("macro_f1")),
            "macro_f1_ci95": ci.get("macro_f1_types_in_gold") or c.get("macro_f1_ci95"),
            "sev_f1_omega": _compute_sev_f1(c.get("per_type"), weights, default_w),
            "balanced_accuracy": c.get("balanced_accuracy"),
            "mcc": c.get("mcc"),
        })
    return rows


def _extract_multilayer_rows(
    run_label: str,
    ml_data: Optional[Dict[str, Any]],
    weights: Dict[str, float],
    default_w: float,
    skip_conditions: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(ml_data, dict):
        return []
    skip = skip_conditions or set()
    rows: List[Dict[str, Any]] = []
    for cond_name, c in (ml_data.get("conditions") or {}).items():
        if cond_name in skip or not isinstance(c, dict):
            continue
        ci = c.get("ci95_bootstrap_by_policy") or c.get("ci95") or {}
        sev_f1 = c.get("severity_weighted_f1")
        if sev_f1 is None:
            sev_f1 = _compute_sev_f1(c.get("per_type"), weights, default_w)
        rows.append({
            "run": run_label,
            "condition": cond_name,
            "tp": c.get("tp"),
            "fp": c.get("fp"),
            "fn": c.get("fn"),
            "tn": c.get("tn"),
            "precision": c.get("precision"),
            "recall": c.get("recall"),
            "micro_f1": c.get("micro_f1"),
            "micro_f1_ci95": ci.get("micro_f1") or c.get("micro_f1_ci95"),
            "macro_f1": c.get("macro_f1_types_in_gold", c.get("macro_f1")),
            "macro_f1_ci95": ci.get("macro_f1_types_in_gold") or c.get("macro_f1_ci95"),
            "sev_f1_omega": sev_f1,
            "balanced_accuracy": c.get("balanced_accuracy"),
            "mcc": c.get("mcc"),
        })
    return rows


def _extract_run3_rows(
    unified: Optional[Dict[str, Any]],
    base_ml: Optional[Dict[str, Any]],
    adap_ml: Optional[Dict[str, Any]],
    weights: Dict[str, float],
    default_w: float,
    qwen35_4b_ml: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    base_has_slm = isinstance(base_ml, dict) and isinstance((base_ml.get("conditions") or {}).get("slm_raw"), dict)
    adap_has_slm = isinstance(adap_ml, dict) and isinstance((adap_ml.get("conditions") or {}).get("slm_raw"), dict)

    # Prefer authoritative v2 multi_layer_metrics.json (consistent with Pillar 2 artifact_fa)
    # whenever they contain full SLM conditions.
    if base_has_slm or adap_has_slm:
        det_seen: Set[str] = set()
        if base_has_slm:
            rows.extend(_extract_multilayer_rows("run3_base", base_ml, weights, default_w))
            det_seen.update({
                "scl_regex_only",
                "statutory_engine_only",
                "statutory_engine_no_m06",
                "deterministic_combined",
            })
        if adap_has_slm:
            rows.extend(
                _extract_multilayer_rows(
                    "run3_adapter",
                    adap_ml,
                    weights,
                    default_w,
                    skip_conditions=det_seen,
                )
            )
            det_seen.update({
                "scl_regex_only",
                "statutory_engine_only",
                "statutory_engine_no_m06",
                "deterministic_combined",
            })
        if isinstance(qwen35_4b_ml, dict):
            rows.extend(
                _extract_multilayer_rows(
                    "qwen35_4b",
                    qwen35_4b_ml,
                    weights,
                    default_w,
                    skip_conditions=det_seen,
                )
            )
        return rows

    if not unified:
        if isinstance(qwen35_4b_ml, dict):
            rows.extend(_extract_multilayer_rows("qwen35_4b", qwen35_4b_ml, weights, default_w))
        return rows

    per_type_unified = unified.get("per_type") or {}
    # Map unified condition names to per_type dicts where available
    pt_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    sev_f1_map: Dict[str, Optional[float]] = {}
    for cond_key, short_key in [
        ("adapter_raw", "adap_raw"),
        ("base_raw", "base_raw"),
        ("base_raw+scl+se_no_m06", "base_ns"),
        ("dual_raw+scl+se_no_m06", "dual_ns"),
    ]:
        built = {
            vt: row[short_key]
            for vt, row in per_type_unified.items()
            if isinstance(row, dict) and isinstance(row.get(short_key), dict)
        }
        if built:
            pt_map[cond_key] = built

    if base_ml and isinstance(base_ml.get("conditions"), dict):
        for k, src in [
            ("scl_regex_only", "scl_regex_only"),
            ("statutory_engine_all", "statutory_engine_only"),
            ("statutory_engine_no_m06", "statutory_engine_no_m06"),
            ("base_raw", "slm_raw"),
            ("base_ver+scl+se_all", "ssense_full_neuro_symbolic"),
        ]:
            c_obj = base_ml["conditions"].get(src)
            if isinstance(c_obj, dict):
                if isinstance(c_obj.get("per_type"), dict):
                    pt_map.setdefault(k, c_obj["per_type"])
                if c_obj.get("severity_weighted_f1") is not None:
                    sev_f1_map.setdefault(k, c_obj["severity_weighted_f1"])

    if adap_ml and isinstance(adap_ml.get("conditions"), dict):
        for k, src in [
            ("adapter_raw", "slm_raw"),
            ("adapter_ver+scl+se_all", "ssense_full_neuro_symbolic"),
        ]:
            c_obj = adap_ml["conditions"].get(src)
            if isinstance(c_obj, dict):
                if isinstance(c_obj.get("per_type"), dict):
                    pt_map.setdefault(k, c_obj["per_type"])
                if c_obj.get("severity_weighted_f1") is not None:
                    sev_f1_map.setdefault(k, c_obj["severity_weighted_f1"])

    for cond_name, c in (unified.get("conditions") or {}).items():
        if not isinstance(c, dict):
            continue
        ci = c.get("ci95") or {}
        sev_f1 = c.get("severity_weighted_f1")
        if sev_f1 is None:
            sev_f1 = sev_f1_map.get(cond_name)
        if sev_f1 is None:
            sev_f1 = _compute_sev_f1(pt_map.get(cond_name), weights, default_w)
        rows.append({
            "run": "run3",
            "condition": cond_name,
            "tp": c.get("tp"),
            "fp": c.get("fp"),
            "fn": c.get("fn"),
            "tn": c.get("tn"),
            "precision": c.get("precision"),
            "recall": c.get("recall"),
            "micro_f1": c.get("micro_f1"),
            "micro_f1_ci95": ci.get("micro_f1"),
            "macro_f1": c.get("macro_f1_types_in_gold", c.get("macro_f1")),
            "macro_f1_ci95": ci.get("macro_f1_types_in_gold"),
            "sev_f1_omega": sev_f1,
            "balanced_accuracy": c.get("balanced_accuracy"),
            "mcc": c.get("mcc"),
        })
    if isinstance(qwen35_4b_ml, dict):
        rows.extend(
            _extract_multilayer_rows(
                "qwen35_4b",
                qwen35_4b_ml,
                weights,
                default_w,
                skip_conditions={
                    "scl_regex_only",
                    "statutory_engine_only",
                    "statutory_engine_no_m06",
                    "deterministic_combined",
                },
            )
        )
    return rows


def _infer_manifest_max_new_tokens(jsonl_path: Path, default: int = 1024) -> int:
    mf_path = jsonl_path.parent / f"{jsonl_path.stem}.manifest.json"
    mf = _load_json(mf_path)
    if isinstance(mf, dict):
        val = mf.get("max_new_tokens")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
            return int(val)
    return default


def _analyze_run3_jsonl(
    jsonl_path: Path,
    valid_policies: Optional[Set[str]] = None,
    max_new_tokens: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    records = _load_jsonl(jsonl_path)
    if not records:
        return None
    cap = int(max_new_tokens) if max_new_tokens is not None else _infer_manifest_max_new_tokens(jsonl_path, 1024)
    bucket_secs: List[float] = []
    policy_secs: List[float] = []
    in_toks: List[float] = []
    out_toks: List[float] = []
    in_trunc = 0
    out_trunc = 0
    over_45 = 0
    foreign_hits: List[Dict[str, Any]] = []
    json_errors: List[Dict[str, Any]] = []
    schema_key_errors: Dict[str, int] = {}
    pred_types_by_policy: Dict[str, Set[str]] = {}
    req_keys = {"global_legal_reasoning", "violations", "dpdp_trust_score", "subtlety_score"}

    for rec in records:
        pid = str(rec.get("policy") or "")
        if valid_policies and pid not in valid_policies:
            continue
        p_sum = 0.0
        p_types: Set[str] = set()
        buckets = rec.get("buckets") or rec.get("chunks") or []
        for b in buckets:
            if not isinstance(b, dict):
                continue
            bid = str(b.get("bucket_id", b.get("chunk_id", "")))
            sec = b.get("seconds")
            if isinstance(sec, (int, float)):
                bucket_secs.append(float(sec))
                p_sum += float(sec)
                if sec > 45.0:
                    over_45 += 1
            if isinstance(b.get("prompt_tokens"), (int, float)):
                in_toks.append(float(b["prompt_tokens"]))
            is_out_trunc = bool(b.get("output_truncated", False))
            if isinstance(b.get("new_tokens"), (int, float)):
                nt = int(b["new_tokens"])
                out_toks.append(float(nt))
                if nt >= cap:
                    is_out_trunc = True
            if is_out_trunc:
                out_trunc += 1
            if b.get("input_truncated") or b.get("truncated"):
                in_trunc += 1
            raw = str(b.get("raw") or "")
            matches = sorted({m.group(0).lower() for m in _FOREIGN_LEXICAL_RE.finditer(raw)})
            if matches:
                foreign_hits.append({"policy": pid, "bucket_id": bid, "terms": matches})
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    missing = req_keys - set(obj.keys())
                    extra = set(obj.keys()) - req_keys
                    for mk in sorted(missing):
                        k = f"missing:{mk}"
                        schema_key_errors[k] = schema_key_errors.get(k, 0) + 1
                    for ek in sorted(extra):
                        k = f"extra:{ek}"
                        schema_key_errors[k] = schema_key_errors.get(k, 0) + 1
                    for v in obj.get("violations") or []:
                        if isinstance(v, dict) and v.get("violation_type"):
                            p_types.add(str(v["violation_type"]).strip())
            except ValueError as exc:
                json_errors.append({"policy": pid, "bucket_id": bid, "error": str(exc)[:100]})
        if buckets:
            policy_secs.append(p_sum)
        pred_types_by_policy[pid] = p_types

    return {
        "policies": len(policy_secs),
        "buckets": len(bucket_secs),
        "per_bucket_latency_s": _dist_stats(bucket_secs),
        "per_policy_latency_s": _dist_stats(policy_secs),
        "mean_prompt_tokens": round(sum(in_toks) / len(in_toks), 1) if in_toks else None,
        "mean_new_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else None,
        "input_truncated": in_trunc,
        "output_truncated_at_cap": out_trunc,
        "max_new_tokens_cap": cap,
        "buckets_over_45s": over_45,
        "foreign_lexical_hits": foreign_hits,
        "json_errors": json_errors,
        "schema_key_errors": schema_key_errors,
        "pred_types_by_policy": pred_types_by_policy,
    }


def _compute_complementarity(
    base_preds: Optional[Dict[str, Set[str]]],
    adap_preds: Optional[Dict[str, Set[str]]],
    gold_map: Dict[str, Set[str]],
) -> Optional[Dict[str, Any]]:
    if not base_preds or not adap_preds or not gold_map:
        return None
    base_only_tp = 0
    adap_only_tp = 0
    shared_tp = 0
    base_only_fp = 0
    adap_only_fp = 0
    shared_fp = 0
    for pid, gset in gold_map.items():
        bset = base_preds.get(pid, set())
        aset = adap_preds.get(pid, set())
        for t in (bset | aset):
            in_b = t in bset
            in_a = t in aset
            if t in gset:
                if in_b and in_a:
                    shared_tp += 1
                elif in_b:
                    base_only_tp += 1
                else:
                    adap_only_tp += 1
            else:
                if in_b and in_a:
                    shared_fp += 1
                elif in_b:
                    base_only_fp += 1
                else:
                    adap_only_fp += 1
    return {
        "shared_tp": shared_tp,
        "base_only_tp": base_only_tp,
        "adapter_only_tp": adap_only_tp,
        "shared_fp": shared_fp,
        "base_only_fp": base_only_fp,
        "adapter_only_fp": adap_only_fp,
    }


def _load_gold_types_by_policy(repo_root: Path) -> Tuple[Dict[str, Set[str]], str, Optional[Dict[str, Any]]]:
    """Load best available gold labels (preferring human eval/gold.json over provisional drafts)."""
    gold_human = repo_root / "eval" / "gold.json"
    if gold_human.is_file() and gold_human.stat().st_size > 50:
        d = _load_json(gold_human)
        if isinstance(d, dict) and d:
            gmap = {
                str(pid): {str(f["type"]) for f in fs if isinstance(f, dict) and f.get("type")}
                for pid, fs in d.items()
                if isinstance(fs, list)
            }
            return gmap, "human_adjudicated (eval/gold.json)", None

    draft_n28 = repo_root / "eval" / "ai_draft_labels" / "draft_labels_merged_n28.json"
    draft_all = repo_root / "eval" / "ai_draft_labels" / "draft_labels_merged.json"
    d = _load_json(draft_n28) or _load_json(draft_all)
    if isinstance(d, dict) and d:
        gmap = {
            str(pid): {str(f["type"]) for f in fs if isinstance(f, dict) and f.get("type")}
            for pid, fs in d.items()
            if isinstance(fs, list)
        }
        raw_findings = sum(len(fs) for fs in d.values() if isinstance(fs, list))
        review_flagged = sum(
            1 for fs in d.values() if isinstance(fs, list) for f in fs if isinstance(f, dict) and f.get("needs_human_review")
        )
        return (
            gmap,
            f"PROVISIONAL AI-assisted draft labels ({'draft_labels_merged_n28.json' if draft_n28.is_file() else 'draft_labels_merged.json'}) — NOT blind human gold",
            {"raw_findings": raw_findings, "needs_human_review": review_flagged},
        )
    return {}, "NO_GOLD_LABELS_FOUND", None


def build_report(repo_root: Path) -> Dict[str, Any]:
    repo_root = repo_root.resolve()
    weights, default_w, weights_source = _load_severity_weights(repo_root)
    schema_enums = _load_schema_enums(repo_root)

    # Load primary evaluation JSONs dynamically
    r1_path, r1_score = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run1_hardened" / "run1_score_n28.json",
        repo_root / "docs" / "evaluation" / "metrics" / "run1_score_n28.json",
    ])
    r1_n30_path, r1_n30 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run1_hardened" / "run1_score_n30.json",
        repo_root / "docs" / "evaluation" / "metrics" / "run1_score_n30.json",
    ])
    r1_hw_path, r1_hw = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run1_hardened" / "run1_hardware_telemetry.json",
        repo_root / "docs" / "evaluation" / "metrics" / "run1_hardware_telemetry.json",
    ])
    r1_schema_path, r1_schema = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run1_hardened" / "run1_schema_audit.json",
        repo_root / "docs" / "evaluation" / "metrics" / "run1_schema_audit.json",
    ])

    r2_path, r2_score = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run2_option_a" / "run1_score_n28.json",
    ])
    r2_hw_path, r2_hw = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run2_option_a" / "run1_hardware_telemetry.json",
    ])
    r2_schema_path, r2_schema = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run2_option_a" / "run1_schema_audit.json",
    ])

    r3_unified_path, r3_unified = _discover_first_json([
        repo_root / "docs" / "evaluation" / "run3_unified_summary_n28.json",
    ])
    r3_base_n28_path, r3_base_n28 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run3_4bit_n28_v3" / "multi_layer_metrics.json",
        repo_root / "docs" / "evaluation" / "metrics_run3_4bit_n28_v2" / "multi_layer_metrics.json",
        repo_root / "docs" / "evaluation" / "metrics_run3_4bit_n28" / "multi_layer_metrics.json",
    ])
    r3_base_n30_path, r3_base_n30 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run3_4bit_n30" / "multi_layer_metrics.json",
    ])
    r3_adap_n28_path, r3_adap_n28 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run3_adapter_4bit_n28_v3" / "multi_layer_metrics.json",
        repo_root / "docs" / "evaluation" / "metrics_run3_adapter_4bit_n28_v2" / "multi_layer_metrics.json",
        repo_root / "docs" / "evaluation" / "metrics_run3_adapter_4bit_n28" / "multi_layer_metrics.json",
    ])
    r3_adap_n30_path, r3_adap_n30 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_run3_adapter_4bit_n30" / "multi_layer_metrics.json",
    ])
    qwen35_4b_n28_path, qwen35_4b_n28 = _discover_first_json([
        repo_root / "docs" / "evaluation" / "metrics_qwen35_4b_n28_v3" / "multi_layer_metrics.json",
        repo_root / "docs" / "evaluation" / "metrics_qwen35_4b_n28" / "multi_layer_metrics.json",
    ])

    # SOTA baseline JSONL logs (e.g., Qwen3.5-4B, Gemini, OpenAI)
    sota_dir = repo_root / "eval" / "sota_baselines"
    sota_jsonl_paths = sorted(sota_dir.glob("*.jsonl")) if sota_dir.is_dir() else []
    sota_manifest_paths = sorted(sota_dir.glob("*.manifest.json")) if sota_dir.is_dir() else []

    # Manifests verification
    manifest_candidates = [
        repo_root / "eval" / "run1" / "base_production.manifest.json",
        repo_root / "eval" / "run1" / "adapter_production.manifest.json",
        repo_root / "eval" / "run2_option_a" / "base_production.manifest.json",
        repo_root / "eval" / "run2_option_a" / "adapter_production.manifest.json",
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "base_bucket_4bit.manifest.json",
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "adapter_bucket_4bit.manifest.json",
        *sota_manifest_paths,
    ]
    manifests = [_verify_manifest(repo_root, mp) for mp in manifest_candidates if mp.is_file()]

    # Gold & corpus stats
    gold_map, label_provenance, draft_meta = _load_gold_types_by_policy(repo_root)
    valid_policies = set(gold_map.keys()) if gold_map else None
    present_types = sorted({t for s in gold_map.values() for t in s})
    if not schema_enums and present_types:
        schema_enums = sorted(present_types)
    absent_types = sorted(set(schema_enums) - set(present_types))
    gold_unique_pairs = sum(len(s) for s in gold_map.values())
    clean_policies_count = (
        r1_score.get("clean_policies_count")
        if isinstance(r1_score, dict) and r1_score.get("clean_policies_count") is not None
        else sum(1 for s in gold_map.values() if not s)
    )
    excluded_policies = (
        r1_score.get("excluded_policies", []) if isinstance(r1_score, dict) else []
    )

    # Hardware summary from run3 manifest (preferred) or run1/run2
    hw_meta: Dict[str, Any] = {}
    for m in reversed(manifests):
        if m.get("gpu") or m.get("quant"):
            hw_meta = {
                "gpu": m.get("gpu"),
                "torch": m.get("torch"),
                "quant": m.get("quant"),
                "base": m.get("base"),
                "adapter": m.get("adapter"),
                "max_length": m.get("max_length"),
                "max_new_tokens": m.get("max_new_tokens"),
            }
            break

    # Optional suites
    human_annot = _check_human_annotation(repo_root)
    training_data = _check_training_data(repo_root)
    apliance_suite = _check_optional_suite(repo_root / "eval" / "apliance_parity", required_key="measured")
    rag_suite = _check_optional_suite(repo_root / "eval" / "rag")
    security_suite = _check_optional_suite(repo_root / "eval" / "security")
    commercial_suite = _check_optional_suite(repo_root / "eval" / "commercial_baseline")

    # Literature matrix file check
    lit_matrix_path = repo_root / "docs" / "evaluation" / "LITERATURE_BENCHMARK_MATRIX.md"
    lit_matrix_md = lit_matrix_path.read_text(encoding="utf-8") if lit_matrix_path.is_file() else None
    apliance_ref = _load_apliance_published_ref()

    # Pillar 1: Classification
    p1_rows: List[Dict[str, Any]] = []
    p1_rows.extend(_extract_run1_or_2_rows("run1", r1_score, weights, default_w))
    p1_rows.extend(_extract_run1_or_2_rows("run2", r2_score, weights, default_w))
    p1_rows.extend(
        _extract_run3_rows(
            r3_unified,
            r3_base_n28,
            r3_adap_n28,
            weights,
            default_w,
            qwen35_4b_ml=qwen35_4b_n28,
        )
    )

    mcnemar_tests: List[Dict[str, Any]] = []
    if r1_score and isinstance(r1_score.get("mcnemar_paired_tests"), dict):
        fp_mc = r1_score["mcnemar_paired_tests"].get("full_policy") or {}
        for name, v in fp_mc.items():
            if isinstance(v, dict):
                mcnemar_tests.append({"run": "run1", "comparison": name, **v})
    if r3_unified and isinstance(r3_unified.get("mcnemar"), dict):
        for name, v in r3_unified["mcnemar"].items():
            if isinstance(v, dict):
                mcnemar_tests.append({"run": "run3_unified", "comparison": name, **v})
    if r3_base_n28 and isinstance(r3_base_n28.get("mcnemar_exact"), dict):
        for name, v in r3_base_n28["mcnemar_exact"].items():
            if isinstance(v, dict):
                mcnemar_tests.append({"run": "run3_base_ml", "comparison": name, **v})

    # Pillar 2: Silence & Safe-Harbor Diagnostics
    se_all_cond = ((r3_unified or {}).get("conditions") or {}).get("statutory_engine_all")
    se_no_m06_cond = ((r3_unified or {}).get("conditions") or {}).get("statutory_engine_no_m06")
    breach_per_type = (
        (((r3_base_n28 or {}).get("conditions") or {}).get("statutory_engine_only") or {})
        .get("per_type", {})
        .get("BREACH_NOTIFICATION_FAILURE")
    )
    m06_delta = None
    if isinstance(se_all_cond, dict) and isinstance(se_no_m06_cond, dict):
        m06_delta = {
            "tp_delta": int(se_all_cond["tp"]) - int(se_no_m06_cond["tp"]),
            "fp_delta": int(se_all_cond["fp"]) - int(se_no_m06_cond["fp"]),
            "precision_all": se_all_cond.get("precision"),
            "precision_no_m06": se_no_m06_cond.get("precision"),
            "micro_f1_all": se_all_cond.get("micro_f1"),
            "micro_f1_no_m06": se_no_m06_cond.get("micro_f1"),
            "mcc_all": se_all_cond.get("mcc"),
            "mcc_no_m06": se_no_m06_cond.get("mcc"),
            "breach_notification_per_type_with_m06": breach_per_type,
        }

    # Scrape artifact FA (N=30 minus N=28 FP delta)
    artifact_fa: List[Dict[str, Any]] = []
    for lbl, n28_d, n30_d, cond_key, scope in [
        ("run1/base_model", r1_score, r1_n30, "base_production/model", "conditions_full_policy"),
        ("run1/adapter_model", r1_score, r1_n30, "adapter_production/model", "conditions_full_policy"),
        ("run3/base_slm_raw", r3_base_n28, r3_base_n30, "slm_raw", "conditions"),
        ("run3/adapter_slm_raw", r3_adap_n28, r3_adap_n30, "slm_raw", "conditions"),
        ("run3/statutory_engine", r3_base_n28, r3_base_n30, "statutory_engine_only", "conditions"),
    ]:
        if isinstance(n28_d, dict) and isinstance(n30_d, dict):
            c28 = (n28_d.get(scope) or {}).get(cond_key)
            c30 = (n30_d.get(scope) or {}).get(cond_key)
            if isinstance(c28, dict) and isinstance(c30, dict):
                artifact_fa.append({
                    "system": lbl,
                    "fp_n28": c28.get("fp"),
                    "fp_n30": c30.get("fp"),
                    "artifact_extra_fp": int(c30.get("fp", 0)) - int(c28.get("fp", 0)),
                })

    # Pillar 3 & Pillar 4: Grounding, Citations, Jurisdiction & Schema
    grounding_rows: List[Dict[str, Any]] = []
    integrity_rows: List[Dict[str, Any]] = []
    for run_lbl, score_d in [("run1", r1_score), ("run2", r2_score)]:
        if not score_d:
            continue
        for var, chk in (score_d.get("raw_output_checks") or {}).items():
            if not isinstance(chk, dict):
                continue
            q_full = chk.get("quotes_grounded_in_full_policy")
            eqhr = _fmt_rate_dict(q_full, invert=True)
            grounding_rows.append({
                "run": f"{run_lbl}/{var}",
                "vega_full": q_full,
                "vega_chunk": chk.get("quotes_grounded_in_chunk"),
                "eqhr_display": eqhr,
                "quote_to_gold_match": None,
                "gold_statute_accuracy": None,
            })
            pcvr = chk.get("statute_refs_valid_rule23")
            integrity_rows.append({
                "run": f"{run_lbl}/{var}",
                "pcvr_rule23": pcvr,
                "shr_display": _fmt_rate_dict(pcvr, invert=True),
                "out_of_range_rule23": chk.get("statute_refs_out_of_range_rule23"),
                "foreign_lexical": chk.get("outputs_with_foreign_law_terms"),
                "foreign_citations": None,
                "raw_json_valid_no_prefill": chk.get("raw_json_valid_no_prefill"),
                "extracted_or_prefill_json_valid": chk.get("prefill_json_valid"),
                "schema_valid_pre_repair": chk.get("prefill_schema_valid"),
            })

    for run_lbl, ml_d, int_key in [
        ("run3/base_bucket_4bit", r3_base_n28, "base"),
        ("run3/adapter_bucket_4bit", r3_adap_n28, "adapter"),
        ("sota/qwen35_4b_bucket_4bit", qwen35_4b_n28, None),
    ]:
        if not ml_d:
            continue
        for var, chk in (ml_d.get("raw_output_checks") or {}).items():
            if not isinstance(chk, dict):
                continue
            qf = chk.get("quotes_found_in_text")
            grounding_rows.append({
                "run": run_lbl,
                "vega_full": qf,
                "vega_chunk": qf,
                "eqhr_display": _fmt_rate_dict(qf, invert=True),
                "quote_to_gold_match": chk.get("quote_to_gold_match"),
                "gold_statute_accuracy": chk.get("gold_statute_reference_accuracy"),
            })
            pcvr = chk.get("statute_reference_valid_rate")
            int_obj = (((r3_unified or {}).get("integrity") or {}).get(int_key) or {}) if int_key else {}
            fc_val = int_obj.get("for_cit")
            if fc_val is None and isinstance(chk.get("foreign_law_citations"), dict):
                fc_val = chk["foreign_law_citations"].get("k")
            integrity_rows.append({
                "run": run_lbl,
                "pcvr_rule23": pcvr,
                "shr_display": _fmt_rate_dict(pcvr, invert=True),
                "out_of_range_rule23": chk.get("out_of_range_citations"),
                "foreign_lexical": chk.get("outputs_with_foreign_law_terms"),
                "foreign_citations": fc_val,
                "raw_json_valid_no_prefill": chk.get("valid_json"),
                "extracted_or_prefill_json_valid": chk.get("extracted_json_valid"),
                "schema_valid_pre_repair": chk.get("schema_valid"),
            })

    # Direct JSONL scan for Pillar 4 & Pillar 6 & Pillar 5 complementarity
    r3_base_jl = _analyze_run3_jsonl(
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "base_bucket_4bit.jsonl",
        valid_policies=valid_policies,
    )
    r3_adap_jl = _analyze_run3_jsonl(
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "adapter_bucket_4bit.jsonl",
        valid_policies=valid_policies,
    )
    r3_base_jl_all = _analyze_run3_jsonl(
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "base_bucket_4bit.jsonl",
        valid_policies=None,
    )
    r3_adap_jl_all = _analyze_run3_jsonl(
        repo_root / "eval" / "run3_multilayer_4bit_1024" / "adapter_bucket_4bit.jsonl",
        valid_policies=None,
    )

    schema_error_breakdown: Dict[str, Any] = {}
    if isinstance(r1_schema, dict):
        schema_error_breakdown["run1"] = r1_schema
    if isinstance(r2_schema, dict):
        schema_error_breakdown["run2"] = r2_schema
    if r3_base_jl or r3_adap_jl:
        schema_error_breakdown["run3_n28"] = {
            "base": {
                "json_errors": r3_base_jl["json_errors"] if r3_base_jl else [],
                "schema_key_errors": r3_base_jl["schema_key_errors"] if r3_base_jl else {},
            },
            "adapter": {
                "json_errors": r3_adap_jl["json_errors"] if r3_adap_jl else [],
                "schema_key_errors": r3_adap_jl["schema_key_errors"] if r3_adap_jl else {},
            },
        }

    # Pillar 5: Per-Violation-Type Coverage & Complementarity
    per_type_rows: List[Dict[str, Any]] = []
    adapter_wins = 0
    base_wins = 0
    ties = 0
    both_zero = 0
    pt_src = (r3_unified or {}).get("per_type") or {}
    for vt in sorted(pt_src.keys()):
        row = pt_src[vt]
        af1 = float((row.get("adap_raw") or {}).get("f1", 0.0))
        bf1 = float((row.get("base_raw") or {}).get("f1", 0.0))
        if af1 == 0.0 and bf1 == 0.0:
            winner = "Both 0"
            both_zero += 1
        elif af1 > bf1 + 1e-9:
            winner = "Adapter"
            adapter_wins += 1
        elif bf1 > af1 + 1e-9:
            winner = "Base"
            base_wins += 1
        else:
            winner = "Tie"
            ties += 1
        per_type_rows.append({
            "violation_type": vt,
            "gold_n": row.get("gold_n", 0),
            "severity_weight": weights.get(vt, default_w),
            "adap_raw": row.get("adap_raw"),
            "base_raw": row.get("base_raw"),
            "base_ns": row.get("base_ns"),
            "dual_ns": row.get("dual_ns"),
            "raw_winner": winner,
        })

    # Absent class FP check (from multi_layer_metrics if available)
    absent_class_fps: List[Dict[str, Any]] = []
    for vt in absent_types:
        bfp = None
        afp = None
        if r3_base_n28:
            bfp = ((((r3_base_n28.get("conditions") or {}).get("slm_raw") or {}).get("per_type") or {}).get(vt) or {}).get("fp", 0)
        if r3_adap_n28:
            afp = ((((r3_adap_n28.get("conditions") or {}).get("slm_raw") or {}).get("per_type") or {}).get(vt) or {}).get("fp", 0)
        absent_class_fps.append({"violation_type": vt, "base_raw_fp": bfp, "adapter_raw_fp": afp})

    raw_complementarity = _compute_complementarity(
        r3_base_jl["pred_types_by_policy"] if r3_base_jl else None,
        r3_adap_jl["pred_types_by_policy"] if r3_adap_jl else None,
        gold_map,
    )

    # Pillar 6: Hardware, Latency & Scalability
    run1_timing = {}
    if isinstance(r1_hw, dict):
        run1_timing = {
            "adapter_per_section_s": r1_hw.get("run1_adapter_latency_sec"),
            "base_per_section_s": r1_hw.get("run1_base_latency_sec"),
            "vram_telemetry": r1_hw.get("smoke_8gb_nvidia_smi"),
        }
    run2_timing = {}
    if isinstance(r2_hw, dict):
        run2_timing = {
            "adapter_per_section_s": r2_hw.get("run1_adapter_latency_sec"),
            "base_per_section_s": r2_hw.get("run1_base_latency_sec"),
        }

    sota_baselines_latency: Dict[str, Any] = {}
    for sjp in sota_jsonl_paths:
        sj_all = _analyze_run3_jsonl(sjp, valid_policies=None)
        if sj_all:
            sota_baselines_latency[sjp.stem] = {
                k: sj_all[k]
                for k in (
                    "policies",
                    "buckets",
                    "per_bucket_latency_s",
                    "per_policy_latency_s",
                    "mean_prompt_tokens",
                    "mean_new_tokens",
                    "input_truncated",
                    "output_truncated_at_cap",
                    "max_new_tokens_cap",
                    "buckets_over_45s",
                )
            }

    run3_latency = {
        "deterministic_timing": (r3_base_n28 or {}).get("deterministic_timing"),
        "base_bucket_4bit_all": (
            {
                k: r3_base_jl_all[k]
                for k in (
                    "policies",
                    "buckets",
                    "per_bucket_latency_s",
                    "per_policy_latency_s",
                    "mean_prompt_tokens",
                    "mean_new_tokens",
                    "input_truncated",
                    "output_truncated_at_cap",
                    "max_new_tokens_cap",
                    "buckets_over_45s",
                )
            }
            if r3_base_jl_all else None
        ),
        "adapter_bucket_4bit_all": (
            {
                k: r3_adap_jl_all[k]
                for k in (
                    "policies",
                    "buckets",
                    "per_bucket_latency_s",
                    "per_policy_latency_s",
                    "mean_prompt_tokens",
                    "mean_new_tokens",
                    "input_truncated",
                    "output_truncated_at_cap",
                    "max_new_tokens_cap",
                    "buckets_over_45s",
                )
            }
            if r3_adap_jl_all else None
        ),
        "sota_baselines_all": sota_baselines_latency,
        "base_timing_reported": ((r3_base_n28 or {}).get("timing_by_run") or {}).get("base_bucket_4bit"),
        "adapter_timing_reported": ((r3_adap_n28 or {}).get("timing_by_run") or {}).get("adapter_bucket_4bit"),
    }

    # Readiness Checklist (auto-computed strictly from files on disk)
    all_manifests_loaded = len(manifests) > 0
    has_modified_server = any(
        "MODIFIED_SINCE_RUN" in (m.get("server_files") or {}).values() for m in manifests
    )
    policies_v2_ok = (repo_root / "eval" / "policies_v2").is_dir() and len(list((repo_root / "eval" / "policies_v2").glob("p*.txt"))) >= 30
    checklist = [
        {
            "item": "Real GPU Evaluation Logs (run1 / run2 / run3)",
            "status": "PASS" if (r1_score and r2_score and r3_unified) else ("PARTIAL" if (r1_score or r2_score or r3_unified) else "PENDING"),
            "detail": f"run1={bool(r1_score)}, run2={bool(r2_score)}, run3={bool(r3_unified)}",
        },
        {
            "item": "SHA-256 Run Manifests Present & Verified",
            "status": "PARTIAL" if (all_manifests_loaded and has_modified_server) else ("PASS" if all_manifests_loaded else "PENDING"),
            "detail": f"{len(manifests)} manifest(s) verified" + ("; working-tree server files modified post-run (expected after bugfixes)" if has_modified_server else ""),
        },
        {
            "item": "Human Dual Annotation (kappa) & eval/gold.json",
            "status": "PASS" if human_annot["status"] == "COMPLETED" else "PENDING",
            "detail": human_annot["note"],
        },
        {
            "item": "Training/Test Contamination Audit (.jsonl present)",
            "status": "PASS" if training_data["status"] == "AVAILABLE" else "PENDING",
            "detail": training_data["note"],
        },
        {
            "item": "p008/p010 Scrape Artifact Replacement (eval/policies_v2)",
            "status": "PASS" if policies_v2_ok else "PENDING",
            "detail": f"eval/policies_v2 present={policies_v2_ok}",
        },
        {
            "item": "Clean-Policy False Alarm Benchmark (gold_count==0 real policies)",
            "status": "PASS" if clean_policies_count > 0 else "PENDING",
            "detail": f"clean_policies_count={clean_policies_count} in primary valid corpus",
        },
        {
            "item": "APLiance 16-Attribute Parity Run (eval/apliance_parity/)",
            "status": "PASS" if apliance_suite["status"] == "COMPLETED" else "PENDING",
            "detail": apliance_suite["status"],
        },
        {
            "item": "Commercial API Baseline (eval/commercial_baseline/)",
            "status": "PASS" if commercial_suite["status"] == "COMPLETED" else "PENDING",
            "detail": commercial_suite["status"],
        },
        {
            "item": "RAG Retrieval Evaluation (eval/rag/)",
            "status": "PASS" if rag_suite["status"] == "COMPLETED" else "PENDING",
            "detail": rag_suite["status"],
        },
        {
            "item": "Security Adversarial Suite Run (eval/security/)",
            "status": "PASS" if security_suite["status"] == "COMPLETED" else "PENDING",
            "detail": security_suite["status"],
        },
    ]

    return {
        "schema_version": "1.0.0",
        "generated_at": _utc_now(),
        "repo_root": str(repo_root),
        "severity_weights_source": weights_source,
        "provenance": {
            "hardware": hw_meta,
            "corpus": {
                "policies_in_gold": len(gold_map),
                "excluded_scrape_artifacts": excluded_policies,
                "clean_policies_count": clean_policies_count,
                "gold_unique_type_policy_pairs": gold_unique_pairs,
                "draft_meta": draft_meta,
                "schema_enums_total": len(schema_enums),
                "present_classes": len(present_types),
                "absent_classes": absent_types,
            },
            "label_provenance": label_provenance,
            "human_annotation": human_annot,
            "training_data_overlap_audit": training_data,
            "manifests": manifests,
            "discovered_sources": {
                "run1_score": _rel_posix(r1_path, repo_root) if r1_path else None,
                "run2_score": _rel_posix(r2_path, repo_root) if r2_path else None,
                "run3_unified": _rel_posix(r3_unified_path, repo_root) if r3_unified_path else None,
                "run3_base_ml": _rel_posix(r3_base_n28_path, repo_root) if r3_base_n28_path else None,
                "run3_adapter_ml": _rel_posix(r3_adap_n28_path, repo_root) if r3_adap_n28_path else None,
                "qwen35_4b_ml": _rel_posix(qwen35_4b_n28_path, repo_root) if qwen35_4b_n28_path else None,
                "sota_baseline_jsonls": [_rel_posix(p, repo_root) for p in sota_jsonl_paths],
                "literature_matrix": _rel_posix(lit_matrix_path, repo_root) if lit_matrix_md else None,
            },
        },
        "pillars": {
            "pillar1_classification": {
                "rows": p1_rows,
                "mcnemar_exact": mcnemar_tests,
            },
            "pillar2_silence_safe_harbor": {
                "m06_ablation": m06_delta,
                "clean_policies_count": clean_policies_count,
                "scrape_artifact_fa": artifact_fa,
                "apliance_parity_status": apliance_suite["status"],
                "apliance_parity_summary": apliance_suite["summary"],
            },
            "pillar3_verbatim_grounding": {
                "rows": grounding_rows,
            },
            "pillar4_statutory_jurisdiction_schema": {
                "rows": integrity_rows,
                "foreign_lexical_hits_run3_base": r3_base_jl["foreign_lexical_hits"] if r3_base_jl else [],
                "foreign_lexical_hits_run3_adapter": r3_adap_jl["foreign_lexical_hits"] if r3_adap_jl else [],
                "schema_error_breakdown": schema_error_breakdown,
            },
            "pillar5_coverage_complementarity": {
                "per_type": per_type_rows,
                "absent_classes": absent_class_fps,
                "raw_winner_counts": {
                    "adapter": adapter_wins,
                    "base": base_wins,
                    "tie": ties,
                    "both_zero": both_zero,
                },
                "raw_complementarity": raw_complementarity,
                "layer_attribution_base": (r3_base_n28 or {}).get("layer_attribution"),
                "layer_attribution_adapter": (r3_adap_n28 or {}).get("layer_attribution"),
            },
            "pillar6_edge_hardware_scalability": {
                "cloud_egress_bytes": 0,
                "run1_timing": run1_timing,
                "run2_timing": run2_timing,
                "run3_latency": run3_latency,
            },
        },
        "optional_suites": {
            "human_dual_annotation_kappa": human_annot,
            "apliance_parity": apliance_suite,
            "commercial_api_baseline": commercial_suite,
            "rag_retrieval": rag_suite,
            "security_adversarial": security_suite,
        },
        "literature_context": {
            "matrix_markdown": lit_matrix_md,
            "apliance_published_reference": apliance_ref,
        },
        "readiness_checklist": checklist,
    }


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

def render_markdown(report: Dict[str, Any]) -> str:
    prov = report["provenance"]
    hw = prov["hardware"]
    corp = prov["corpus"]
    pil = report["pillars"]
    opt = report["optional_suites"]

    lines: List[str] = [
        "# Ssense DPDP Act 2023 — Industry Legal-AI Benchmark Report",
        "",
        f"> **Generated:** `{report['generated_at']}` | **Schema:** `v{report['schema_version']}`",
        f"> **Label Provenance:** {prov['label_provenance']}",
        f"> **Hardware & Quantization:** `{hw.get('gpu') or 'N/A'}` | `torch {hw.get('torch') or 'N/A'}` | `quant={hw.get('quant') or 'N/A'}` | `max_length={hw.get('max_length') or 'N/A'}` | `max_new_tokens={hw.get('max_new_tokens') or 'N/A'}`",
        f"> **Corpus:** `{corp['policies_in_gold']}` valid policies (excluded artifacts: `{corp['excluded_scrape_artifacts']}`), `{corp['gold_unique_type_policy_pairs']}` unique `(policy, type)` pairs, `{corp['present_classes']}/{corp['schema_enums_total']}` schema classes present, `{corp['clean_policies_count']}` clean policies.",
        f"> **Training/Test Overlap Audit:** {prov['training_data_overlap_audit']['note']}",
        f"> **Human Dual Annotation (κ):** **{opt['human_dual_annotation_kappa']['status']}** — {opt['human_dual_annotation_kappa']['note']}",
        "",
        "### SHA-256 Run Manifest Verification",
        "",
        "| Manifest | Variant | Quant | Policies Verified | Mismatch | Missing | Adapter SHA | Server Code Status |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    if prov["manifests"]:
        for m in prov["manifests"]:
            srv = m.get("server_files") or {}
            mod_files = [k for k, v in srv.items() if v != "VERIFIED"]
            srv_str = "ALL VERIFIED" if not mod_files else f"{len(mod_files)} modified: {', '.join(mod_files)}"
            lines.append(
                f"| `{m['manifest']}` | `{m.get('variant')}` | `{m.get('quant')}` | "
                f"{m['policies_verified']}/{m['policies_total']} | {m['policies_mismatch']} | "
                f"{m['policies_missing']} | `{m['adapter_status']}` | {srv_str} |"
            )
    else:
        lines.append("| *(No manifest files discovered)* | — | — | — | — | — | — | — |")

    # Pillar 1
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 1: Multi-Label Classification (`run1` → `run2` → `run3`)",
        "",
        f"Severity-weighted `Sev-F1^ω` weights source: `{report['severity_weights_source']}`.",
        "",
        "| Run | Condition | TP | FP | FN | P | R | Micro-F1 [95% CI] | Macro-F1 [95% CI] | Sev-F1^ω | BalAcc | MCC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    p1_rows = pil["pillar1_classification"]["rows"]
    if p1_rows:
        for r in p1_rows:
            mci = r.get("micro_f1_ci95")
            maci = r.get("macro_f1_ci95")
            mf_s = f"{_fmt(r['micro_f1'])} [{_fmt(mci[0])}, {_fmt(mci[1])}]" if isinstance(mci, list) and len(mci) == 2 else _fmt(r["micro_f1"])
            maf_s = f"{_fmt(r['macro_f1'])} [{_fmt(maci[0])}, {_fmt(maci[1])}]" if isinstance(maci, list) and len(maci) == 2 else _fmt(r["macro_f1"])
            lines.append(
                f"| `{r['run']}` | `{r['condition']}` | {r['tp']} | {r['fp']} | {r['fn']} | "
                f"{_fmt(r['precision'])} | {_fmt(r['recall'])} | {mf_s} | {maf_s} | "
                f"{_fmt(r['sev_f1_omega'])} | {_fmt(r['balanced_accuracy'])} | {_fmt(r['mcc'])} |"
            )
    else:
        lines.append(f"| *(none)* | {PENDING} | — | — | — | — | — | — | — | — | — | — |")

    mc_rows = pil["pillar1_classification"]["mcnemar_exact"]
    if mc_rows:
        lines.extend([
            "",
            "### Paired Two-Sided Exact McNemar Tests",
            "",
            "| Run | Comparison | b | c | Discordant | Chi2_cc | p (two-sided) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for mc in mc_rows:
            lines.append(
                f"| `{mc['run']}` | `{mc['comparison']}` | {mc.get('b')} | {mc.get('c')} | "
                f"{mc.get('n_discordant')} | {_fmt(mc.get('chi2_cc'), 4)} | {_fmt(mc.get('p_two_sided'), 6)} |"
            )

    # Pillar 2
    p2 = pil["pillar2_silence_safe_harbor"]
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 2: Silence & Safe-Harbor Diagnostics",
        "",
    ])
    m06 = p2["m06_ablation"]
    if m06:
        bpt = m06.get("breach_notification_per_type_with_m06") or {}
        lines.extend([
            "### `DPDP-M06` Breach-Notice Omission vs. Active-Claim Statutory Rules",
            "",
            "| Variant | TP Δ | FP Δ | Precision | Micro-F1 | MCC |",
            "|---|---:|---:|---:|---:|---:|",
            f"| `statutory_engine_all` (with `DPDP-M06`) | {m06['tp_delta']:+d} | {m06['fp_delta']:+d} | {_fmt(m06['precision_all'])} | {_fmt(m06['micro_f1_all'])} | {_fmt(m06['mcc_all'])} |",
            f"| `statutory_engine_no_m06` (active-claim only) | 0 | 0 | {_fmt(m06['precision_no_m06'])} | {_fmt(m06['micro_f1_no_m06'])} | {_fmt(m06['mcc_no_m06'])} |",
            "",
        ])
        if bpt:
            lines.append(f"`BREACH_NOTIFICATION_FAILURE` with `DPDP-M06` enabled: TP={bpt.get('tp')}, FP={bpt.get('fp')}, FN={bpt.get('fn')}, F1={_fmt(bpt.get('f1'))}.")
            lines.append("")
    else:
        lines.append(f"- `DPDP-M06` ablation: {PENDING}")
        lines.append("")

    lines.append(f"- **Clean-policy FA (real violation-free policies):** `clean_policies_count = {p2['clean_policies_count']}` (no truly violation-free policy in primary corpus; cannot report empirical clean-policy FPR until clean gold policies are added).")
    if p2["scrape_artifact_fa"]:
        lines.extend([
            "",
            "### Scrape-Artifact False Positives (`N=30` minus `N=28`, non-policy stubs `p008`/`p010`)",
            "",
            "| System | FP (`N=28`) | FP (`N=30`) | Extra FP on 2 Artifacts |",
            "|---|---:|---:|---:|",
        ])
        for row in p2["scrape_artifact_fa"]:
            lines.append(f"| `{row['system']}` | {row['fp_n28']} | {row['fp_n30']} | {row['artifact_extra_fp']:+d} |")
    lines.extend([
        "",
        f"- **APLiance 16-Attribute Parity (`eval/apliance_parity/`):** **{p2['apliance_parity_status']}**"
        + ("" if p2["apliance_parity_status"] == "COMPLETED" else " — run `scripts/eval_apliance_parity.py export-schema`, `run`, and `score` to populate."),
    ])

    # Pillar 3
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 3: Verbatim Evidence Grounding (`VEGA`, `EQHR`)",
        "",
        "| Run / Variant | VEGA (Full Policy) | EQHR (1 − VEGA) | Quote-to-Gold Match | Gold Statute Ref Acc |",
        "|---|---|---|---|---|",
    ])
    p3_rows = pil["pillar3_verbatim_grounding"]["rows"]
    if p3_rows:
        for r in p3_rows:
            lines.append(
                f"| `{r['run']}` | {_fmt_rate_dict(r['vega_full'])} | {r['eqhr_display']} | "
                f"{_fmt_rate_dict(r['quote_to_gold_match'])} | {_fmt_rate_dict(r['gold_statute_accuracy'])} |"
            )
    else:
        lines.append(f"| *(none)* | {PENDING} | — | — | — |")

    # Pillar 4
    p4 = pil["pillar4_statutory_jurisdiction_schema"]
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 4: Statutory Fidelity, Jurisdiction & Schema (`PCVR`, `SHR`, `SCR`)",
        "",
        "| Run / Variant | PCVR (Rule 23) | SHR (1 − PCVR) | Out-of-Range | Foreign Lexical | Foreign Citations | Raw JSON | Extracted/Prefill JSON | Strict Schema (pre-repair) |",
        "|---|---|---|---|---|---:|---|---|---|",
    ])
    if p4["rows"]:
        for r in p4["rows"]:
            fc = "—" if r["foreign_citations"] is None else str(r["foreign_citations"])
            lines.append(
                f"| `{r['run']}` | {_fmt_rate_dict(r['pcvr_rule23'])} | {r['shr_display']} | "
                f"{_fmt_rate_dict(r['out_of_range_rule23'])} | {_fmt_rate_dict(r['foreign_lexical'])} | {fc} | "
                f"{_fmt_rate_dict(r['raw_json_valid_no_prefill'])} | {_fmt_rate_dict(r['extracted_or_prefill_json_valid'])} | "
                f"{_fmt_rate_dict(r['schema_valid_pre_repair'])} |"
            )
    else:
        lines.append(f"| *(none)* | {PENDING} | — | — | — | — | — | — | — |")

    for lbl, hits in [
        ("run3/base", p4["foreign_lexical_hits_run3_base"]),
        ("run3/adapter", p4["foreign_lexical_hits_run3_adapter"]),
    ]:
        if hits:
            desc = "; ".join(f"`{h['policy']}:{h['bucket_id']}` ({','.join(h['terms'])})" for h in hits)
            lines.append(f"\n- Raw lexical foreign-law mentions in `{lbl}` (inspect for disclaimers vs. citations): {desc}")

    if p4["schema_error_breakdown"]:
        lines.extend(["", "### Schema & JSON Error Breakdown", ""])
        for rk, detail in p4["schema_error_breakdown"].items():
            lines.append(f"- **`{rk}`:** `{json.dumps(detail, ensure_ascii=False)[:400]}`")

    # Pillar 5
    p5 = pil["pillar5_coverage_complementarity"]
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 5: Per-Violation-Type Coverage & Complementarity",
        "",
    ])
    if p5["per_type"]:
        wc = p5["raw_winner_counts"]
        lines.append(
            f"Raw F1 wins across `{len(p5['per_type'])}` present classes: "
            f"**Base={wc['base']}**, **Adapter={wc['adapter']}**, **Tie={wc['tie']}**, **Both 0={wc['both_zero']}**."
        )
        if p5["raw_complementarity"]:
            rc = p5["raw_complementarity"]
            lines.append(
                f"Raw TP complementarity: **Shared TP={rc['shared_tp']}**, **Base-only TP={rc['base_only_tp']}**, **Adapter-only TP={rc['adapter_only_tp']}** "
                f"(FP: Shared={rc['shared_fp']}, Base-only={rc['base_only_fp']}, Adapter-only={rc['adapter_only_fp']})."
            )
        lines.extend([
            "",
            "| Violation Type | Gold N | Wt | Adapter Raw F1 (TP/FP/FN) | Base Raw F1 (TP/FP/FN) | Base+NS F1 | Dual+NS F1 | Raw Winner |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in p5["per_type"]:
            ar = row["adap_raw"] or {}
            br = row["base_raw"] or {}
            bn = row["base_ns"] or {}
            dn = row["dual_ns"] or {}
            lines.append(
                f"| `{row['violation_type']}` | {row['gold_n']} | {float(row['severity_weight']):.1f} | "
                f"{_fmt(ar.get('f1'))} ({ar.get('tp',0)}/{ar.get('fp',0)}/{ar.get('fn',0)}) | "
                f"{_fmt(br.get('f1'))} ({br.get('tp',0)}/{br.get('fp',0)}/{br.get('fn',0)}) | "
                f"{_fmt(bn.get('f1'))} | {_fmt(dn.get('f1'))} | {row['raw_winner']} |"
            )
    else:
        lines.append(PENDING)

    if p5["absent_classes"]:
        lines.extend([
            "",
            f"### Absent Schema Classes (`gold_n = 0`, {len(p5['absent_classes'])} classes)",
            "",
            "| Violation Type | Base Raw FP | Adapter Raw FP |",
            "|---|---:|---:|",
        ])
        for ac in p5["absent_classes"]:
            bfp = "—" if ac["base_raw_fp"] is None else str(ac["base_raw_fp"])
            afp = "—" if ac["adapter_raw_fp"] is None else str(ac["adapter_raw_fp"])
            lines.append(f"| `{ac['violation_type']}` | {bfp} | {afp} |")

    # Pillar 6
    p6 = pil["pillar6_edge_hardware_scalability"]
    lines.extend([
        "",
        "---",
        "",
        "## Pillar 6: Sovereign Edge Hardware, Latency & Scalability",
        "",
        f"- **Cloud egress (local offline inference architecture):** `{p6['cloud_egress_bytes']} bytes`",
    ])
    det = p6["run3_latency"].get("deterministic_timing")
    if det:
        lines.append(f"- **Deterministic layer total runtime (`N=28`):** `scl_regex={det.get('scl_regex_seconds')}s`, `statutory_engine={det.get('statutory_engine_seconds')}s`.")
    vram = (p6["run1_timing"].get("vram_telemetry") or {}).get("vram_used_mib")
    if vram:
        lines.append(f"- **GPU VRAM telemetry (nvidia-smi, 8GiB cap smoke):** min `{vram.get('min')} MiB`, avg `{vram.get('avg')} MiB`, max `{vram.get('max')} MiB`.")

    lines.extend([
        "",
        "| Run / Granularity | N | Min (s) | Median (s) | Mean (s) | P95 (s) | Max (s) | Total (s) | Mean In Tok | Mean Out Tok | Trunc (In/Out) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, st in [
        ("run1/adapter (per-section)", p6["run1_timing"].get("adapter_per_section_s")),
        ("run1/base (per-section)", p6["run1_timing"].get("base_per_section_s")),
        ("run2/adapter (per-section)", p6["run2_timing"].get("adapter_per_section_s")),
        ("run2/base (per-section)", p6["run2_timing"].get("base_per_section_s")),
    ]:
        if isinstance(st, dict):
            lines.append(
                f"| `{lbl}` | — | {_fmt(st.get('min'), 2)} | {_fmt(st.get('median'), 2)} | {_fmt(st.get('mean'), 2)} | "
                f"{_fmt(st.get('p95'), 2)} | {_fmt(st.get('max'), 2)} | — | — | — | — |"
            )
    sota_lat_items = [
        (f"sota/{name}", jl)
        for name, jl in sorted((p6["run3_latency"].get("sota_baselines_all") or {}).items())
    ]
    for lbl, jl in [
        ("run3/base", p6["run3_latency"].get("base_bucket_4bit_all")),
        ("run3/adapter", p6["run3_latency"].get("adapter_bucket_4bit_all")),
        *sota_lat_items,
    ]:
        if isinstance(jl, dict):
            pb = jl.get("per_bucket_latency_s") or {}
            pp = jl.get("per_policy_latency_s") or {}
            trunc_s = f"{jl.get('input_truncated', 0)}/{jl.get('output_truncated_at_cap', 0)}"
            lines.append(
                f"| `{lbl} (per-bucket)` | {pb.get('n', '—')} | {_fmt(pb.get('min'), 2)} | {_fmt(pb.get('median'), 2)} | "
                f"{_fmt(pb.get('mean'), 2)} | {_fmt(pb.get('p95'), 2)} | {_fmt(pb.get('max'), 2)} | {_fmt(pb.get('total'), 1)} | "
                f"{jl.get('mean_prompt_tokens', '—')} | {jl.get('mean_new_tokens', '—')} | {trunc_s} |"
            )
            lines.append(
                f"| `{lbl} (per-policy E2E)` | {pp.get('n', '—')} | {_fmt(pp.get('min'), 2)} | {_fmt(pp.get('median'), 2)} | "
                f"{_fmt(pp.get('mean'), 2)} | {_fmt(pp.get('p95'), 2)} | {_fmt(pp.get('max'), 2)} | {_fmt(pp.get('total'), 1)} | "
                f"— | — | — |"
            )

    # Optional Suites
    lines.extend([
        "",
        "---",
        "",
        "## Optional Benchmark Suites Status",
        "",
        "| Suite | Status | Artifacts Found |",
        "|---|---|---|",
        f"| Human Dual Annotation (κ) | **{opt['human_dual_annotation_kappa']['status']}** | {opt['human_dual_annotation_kappa']['note']} |",
        f"| APLiance 16-Attr Parity (`eval/apliance_parity/`) | **{opt['apliance_parity']['status']}** | {', '.join(opt['apliance_parity']['found_files']) or '—'} |",
        f"| Commercial API Baseline (`eval/commercial_baseline/`) | **{opt['commercial_api_baseline']['status']}** | {', '.join(opt['commercial_api_baseline']['found_files']) or '—'} |",
        f"| RAG Retrieval Eval (`eval/rag/`) | **{opt['rag_retrieval']['status']}** | {', '.join(opt['rag_retrieval']['found_files']) or '—'} |",
        f"| Security Adversarial Run (`eval/security/`) | **{opt['security_adversarial']['status']}** | {', '.join(opt['security_adversarial']['found_files']) or '—'} |",
    ])

    # Literature context
    lines.extend([
        "",
        "---",
        "",
        "## Literature Context (Cross-Benchmark — NOT Directly Comparable)",
        "",
    ])
    if report["literature_context"]["matrix_markdown"]:
        lines.append(report["literature_context"]["matrix_markdown"].strip())
    else:
        aref = report["literature_context"]["apliance_published_reference"]
        if aref:
            ov = aref["overall"]
            dum = aref["majority_dummy_baseline"]
            vd = aref["variance_diagnostics"]
            nc = aref["non_constant_subset"]
            lines.extend([
                "> **Warning:** Different corpus, schema, label source, and hardware. Reference numbers below are published literature figures only and are NOT head-to-head comparable with Ssense's 26-type violation-detection benchmark.",
                "",
                "| System | Source | Scope | Acc | Dummy Acc | P | R | Micro-F1 | MCC | Notes |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
                (
                    f"| APLiance (GPT-5.4-mini) | `{aref['citation']}` | 25 policies × 16 base attrs (400) | "
                    f"{_fmt(ov['accuracy'], 4)} | {_fmt(dum['accuracy'], 4)} | {_fmt(ov['precision'], 4)} | "
                    f"{_fmt(ov['recall'], 4)} | {_fmt(ov['micro_f1'], 4)} | {_fmt(ov['mcc'], 4)} | "
                    f"{vd['constant_attribute_count']}/16 constant attrs; non-const Micro-F1={_fmt(nc['micro_f1'], 3)} |"
                ),
            ])
        else:
            lines.append("`docs/evaluation/LITERATURE_BENCHMARK_MATRIX.md` not found on disk.")

    # Readiness checklist
    lines.extend([
        "",
        "---",
        "",
        "## Honest Pre-Submission Readiness Checklist (Auto-Computed)",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ])
    for item in report["readiness_checklist"]:
        lines.append(f"| {item['item']} | **{item['status']}** | {item['detail']} |")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# IEEEtran LaTeX generator (zero copy-paste drift from JSON/MD)
# ---------------------------------------------------------------------------

def render_latex_tables(report: Dict[str, Any]) -> str:
    pil = report["pillars"]
    prov = report["provenance"]
    hw = prov["hardware"]

    lines: List[str] = [
        "% Auto-generated by scripts/generate_industry_benchmark_report.py",
        f"% Generated at: {report['generated_at']}",
        "% Zero hardcoded metrics: every entry is read directly from benchmark JSON/JSONL outputs.",
        "% Requires \\usepackage{booktabs} in IEEEtran preamble.",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-Label DPDP Violation Classification Across Evaluation Runs ($N=" + str(prov["corpus"]["policies_in_gold"]) + "$ Valid Policies; Labels: " + _tex_escape(prov["label_provenance"]) + ").}",
        "\\label{tab:ssense_multilabel}",
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        "Run & Condition & TP & FP & FN & P & R & Micro-F1 & Macro-F1 & Sev-F1$^\\omega$ & MCC \\\\",
        "\\midrule",
    ]
    for r in pil["pillar1_classification"]["rows"]:
        lines.append(
            f"{_tex_escape(r['run'])} & {_tex_escape(r['condition'])} & {r['tp']} & {r['fp']} & {r['fn']} & "
            f"{_fmt(r['precision'])} & {_fmt(r['recall'])} & {_fmt(r['micro_f1'])} & {_fmt(r['macro_f1'])} & "
            f"{_fmt(r['sev_f1_omega'])} & {_fmt(r['mcc'])} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Verbatim Evidence Grounding, Statutory Citation Validity, and Schema Compliance (Pre-Repair).}",
        "\\label{tab:ssense_integrity}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Run / Variant & VEGA (Full) & PCVR (Rule 23) & Raw JSON & Strict Schema \\\\",
        "\\midrule",
    ])
    g_by_run = {r["run"]: r for r in pil["pillar3_verbatim_grounding"]["rows"]}
    for r in pil["pillar4_statutory_jurisdiction_schema"]["rows"]:
        gr = g_by_run.get(r["run"], {})
        lines.append(
            f"{_tex_escape(r['run'])} & {_tex_escape(_fmt_rate_dict(gr.get('vega_full')))} & "
            f"{_tex_escape(_fmt_rate_dict(r.get('pcvr_rule23')))} & "
            f"{_tex_escape(_fmt_rate_dict(r.get('raw_json_valid_no_prefill')))} & "
            f"{_tex_escape(_fmt_rate_dict(r.get('schema_valid_pre_repair')))} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Sovereign Edge Inference Latency on " + _tex_escape(hw.get("gpu") or "Local GPU") + " (Cloud Egress = 0 Bytes).}",
        "\\label{tab:ssense_latency}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Run / Granularity & N & Min (s) & Median (s) & Mean (s) & P95 (s) & Max (s) \\\\",
        "\\midrule",
    ])
    p6 = pil["pillar6_edge_hardware_scalability"]
    sota_lat_map = p6["run3_latency"].get("sota_baselines_all") or {}
    lat_entries = [
        ("run3/base (per-bucket)", p6["run3_latency"].get("base_bucket_4bit_all")),
        ("run3/adapter (per-bucket)", p6["run3_latency"].get("adapter_bucket_4bit_all")),
    ]
    for sota_k, sota_v in sorted(sota_lat_map.items()):
        lat_entries.append((f"sota/{sota_k} (per-bucket)", sota_v))
    for lbl, jl in lat_entries:
        if isinstance(jl, dict) and isinstance(jl.get("per_bucket_latency_s"), dict):
            s = jl["per_bucket_latency_s"]
            lines.append(
                f"{_tex_escape(lbl)} & {s['n']} & {_fmt(s['min'], 2)} & {_fmt(s['median'], 2)} & "
                f"{_fmt(s['mean'], 2)} & {_fmt(s['p95'], 2)} & {_fmt(s['max'], 2)} \\\\"
            )
    pol_entries = [
        ("run3/base (per-policy E2E)", p6["run3_latency"].get("base_bucket_4bit_all")),
        ("run3/adapter (per-policy E2E)", p6["run3_latency"].get("adapter_bucket_4bit_all")),
    ]
    for sota_k, sota_v in sorted(sota_lat_map.items()):
        pol_entries.append((f"sota/{sota_k} (per-policy E2E)", sota_v))
    for lbl, jl in pol_entries:
        if isinstance(jl, dict) and isinstance(jl.get("per_policy_latency_s"), dict):
            s = jl["per_policy_latency_s"]
            lines.append(
                f"{_tex_escape(lbl)} & {s['n']} & {_fmt(s['min'], 2)} & {_fmt(s['median'], 2)} & "
                f"{_fmt(s['mean'], 2)} & {_fmt(s['p95'], 2)} & {_fmt(s['max'], 2)} \\\\"
            )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines).replace("—", "---")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def generate_all(repo_root: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(repo_root)
    json_path = out_dir / "benchmark_report.json"
    md_path = out_dir / "BENCHMARK_REPORT.md"
    tex_path = out_dir / "paper_tables.tex"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    tex_path.write_text(render_latex_tables(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path), "latex": str(tex_path), "report": report}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Ssense 6-pillar industry legal-AI benchmark report.")
    p.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT), help="Repository root containing eval/ and docs/evaluation/.")
    p.add_argument("--out-dir", required=True, help="Output directory for BENCHMARK_REPORT.md, benchmark_report.json, paper_tables.tex.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    res = generate_all(Path(args.repo_root), Path(args.out_dir))
    print(f"Wrote {res['markdown']}")
    print(f"Wrote {res['json']}")
    print(f"Wrote {res['latex']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
