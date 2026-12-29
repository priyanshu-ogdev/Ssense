#!/usr/bin/env python3
"""Build a reproducible, zero-hardcoding evaluation summary from real Option B logs.

Reads ONLY measured artifacts on disk:
  - eval/run1/adapter_production.jsonl (+ .manifest.json)
  - eval/run1/base_production.jsonl    (+ .manifest.json)
  - eval/ai_draft_labels/draft_labels_merged.json (PROVISIONAL AI-assisted draft labels!)
  - eval/policies/p001.txt .. p030.txt
  - eval/policy_sources.csv
  - eval/smoke_8gb/nvidia_smi.csv & timing.txt

Does NOT modify eval/run1/, eval/policies/, or eval/ai_draft_labels/.
Writes clean JSON/CSV outputs under docs/evaluation/metrics/.
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT / "apps" / "slm-server"
POLICIES_DIR = ROOT / "eval" / "policies"
RUN1_DIR = ROOT / "eval" / "run1"
DRAFT_LABELS_PATH = ROOT / "eval" / "ai_draft_labels" / "draft_labels_merged.json"
SOURCES_CSV = ROOT / "eval" / "policy_sources.csv"
SMOKE_8GB_DIR = ROOT / "eval" / "smoke_8gb"
OUT_DIR = ROOT / "docs" / "evaluation" / "metrics"

# Scrape artifacts identified during independent QC (README_PROVENANCE.md)
SCRAPE_ARTIFACTS = {
    "p008.txt": "Groww landing/TOC stub (no policy body)",
    "p010.txt": "smallcase HTTP 404 Not Found page",
}

FOREIGN_RE = re.compile(
    r"\b(gdpr|ccpa|hipaa|coppa|copa|article 17|article 22|right to be forgotten|"
    r"california consumer|european union|general data protection regulation)\b",
    re.I,
)


def load_run_real_eval():
    spec = importlib.util.spec_from_file_location("run_real_eval", ROOT / "ml" / "evals" / "run_real_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wilson_ci(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None, "ucb95": None}
    p = k / n
    d = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / d
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    # One-sided 95% upper confidence bound (z_one_sided = 1.6448536269514722)
    z1 = 1.6448536269514722
    d1 = 1.0 + z1 * z1 / n
    mid1 = (p + z1 * z1 / (2.0 * n)) / d1
    half1 = z1 * math.sqrt(p * (1.0 - p) / n + z1 * z1 / (4.0 * n * n)) / d1
    return {
        "k": k,
        "n": n,
        "rate": round(p, 6),
        "ci95": [round(max(0.0, mid - half), 6), round(min(1.0, mid + half), 6)],
        "ucb95": round(min(1.0, mid1 + half1), 6),
    }


def mcnemar_exact(b: int, c: int) -> dict:
    """Two-sided exact McNemar p-value over discordant binary decisions (b, c)."""
    n = b + c
    if n == 0:
        return {"b_only_a_correct": b, "c_only_b_correct": c, "n_discordant": 0, "p_value": 1.0, "method": "trivial"}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p_val = min(1.0, 2.0 * tail)
    return {
        "b_only_a_correct": b,
        "c_only_b_correct": c,
        "n_discordant": n,
        "p_value": round(p_val, 8),
        "method": "exact_binomial_two_sided",
    }


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    m = len(s) // 2
    return round(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0, 3)


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def compute_score_bundle(rre, srv, schema, types, gold_full: dict, draft_raw: dict, texts: dict, logs: dict, names: list[str], label: str) -> dict:
    """Compute exact run_real_eval-compatible metrics plus rich raw diagnostics."""
    gold_types = {n: {v["type"] for v in gold_full[n]} for n in names}

    def finish(rep, n):
        with contextlib.redirect_stdout(io.StringIO()):
            return srv["scl"](rep, texts[n], n)

    def types_of(rep):
        return {v.get("violation_type") for v in rep.get("violations", [])}

    empty = {"violations": [], "dpdp_trust_score": 100}
    preds = {"rules_only": {n: types_of(finish(dict(empty), n)) for n in names}}
    raw_checks = {}
    trust_scores = {}

    # Also build chunk-scoped gold for each variant (identical chunk selected by production server)
    chunk_gold_by_variant = {}
    per_policy_model = {}

    for vname, recs in logs.items():
        model_preds, both_preds = {}, {}
        ts_model, ts_both = [], []
        chunk_gold = {}
        per_policy_model[vname] = {}

        k = dict(
            chunks=0,
            raw_json_ok=0,
            raw_schema_ok=0,
            prefill_json_ok=0,
            prefill_schema_ok=0,
            truncated=0,
            slow_45s=0,
            rejected_reports=0,
            quotes=0,
            grounded_in_chunk=0,
            grounded_in_policy=0,
            refs=0,
            valid_refs_r23=0,
            bad_refs_r23=0,
            bad_refs_r22=0,
            foreign_raw=0,
            empty_raw_violations=0,
            model_flagged_policies=0,
            both_flagged_policies=0,
            unknown_types_raw=0,
            raw_enum_total=0,
        )
        secs, in_toks, out_toks = [], [], []
        cov_ratios = []
        gold_total_items = 0
        gold_in_chunk_items = 0

        for n in names:
            rec = recs[n]
            reports = []
            audited_chars = 0
            audited_chunk_text_norm = ""

            for ch in rec["chunks"]:
                k["chunks"] += 1
                secs.append(float(ch["seconds"]))
                in_toks.append(int(ch["prompt_tokens"]))
                out_toks.append(int(ch["new_tokens"]))
                k["truncated"] += int(bool(ch["truncated"]))
                k["slow_45s"] += int(ch["seconds"] > 45.0)
                audited_chars += len(ch["text"])
                audited_chunk_text_norm += " " + norm_text(ch["text"])

                orig_raw = ch["raw"]
                prefill_raw = orig_raw if orig_raw.startswith("{") else "{\n" + orig_raw
                k["foreign_raw"] += int(bool(FOREIGN_RE.search(orig_raw)))

                # Strictly raw (no prefill `{`)
                try:
                    obj_r = json.loads(orig_raw)
                    k["raw_json_ok"] += 1
                    try:
                        import jsonschema
                        jsonschema.validate(obj_r, schema)
                        k["raw_schema_ok"] += 1
                    except Exception:
                        pass
                except ValueError:
                    pass

                # Prefill-prepended (matching run_real_eval.py score())
                try:
                    obj_p = json.loads(prefill_raw)
                    k["prefill_json_ok"] += 1
                    try:
                        import jsonschema
                        jsonschema.validate(obj_p, schema)
                        k["prefill_schema_ok"] += 1
                    except Exception:
                        pass
                except ValueError:
                    pass

                # Inspect raw extracted fields before repair
                for vt in re.findall(r'"violation_type"\s*:\s*"([^"]*)"', orig_raw):
                    k["raw_enum_total"] += 1
                    if vt not in types:
                        k["unknown_types_raw"] += 1
                for q in re.findall(r'"evidence_quote"\s*:\s*"((?:[^"\\]|\\.)*)"', orig_raw):
                    try:
                        q_dec = json.loads(f'"{q}"')
                    except ValueError:
                        q_dec = q
                    k["quotes"] += 1
                    nq = norm_text(q_dec)
                    if nq and nq in norm_text(ch["text"]):
                        k["grounded_in_chunk"] += 1
                    if nq and nq in norm_text(texts[n]):
                        k["grounded_in_policy"] += 1
                for ref in re.findall(r'"statute_reference"\s*:\s*"([^"]*)"', orig_raw):
                    k["refs"] += 1
                    m = re.match(r"\s*(?:section|sec\.?|rule|§)\s*(\d+)", ref, re.I)
                    if not m:
                        k["bad_refs_r23"] += 1
                        k["bad_refs_r22"] += 1
                    else:
                        is_rule = ref.strip().lower().startswith("rule")
                        num = int(m.group(1))
                        ok23 = 1 <= num <= (23 if is_rule else 44)
                        ok22 = 1 <= num <= (22 if is_rule else 44)
                        if ok23:
                            k["valid_refs_r23"] += 1
                        else:
                            k["bad_refs_r23"] += 1
                        if not ok22:
                            k["bad_refs_r22"] += 1

                try:
                    rep = srv["validate_and_repair_report"](prefill_raw)
                    reports.append(rep)
                except ValueError:
                    k["rejected_reports"] += 1

            # Check policy coverage ratio
            total_chars = max(1, len(texts[n]))
            cov_ratios.append(min(1.0, audited_chars / total_chars))

            # Which gold findings appear inside the audited chunk?
            in_chunk_types = set()
            for gf in gold_full[n]:
                gold_total_items += 1
                ngq = norm_text(gf["quote"])
                if ngq and ngq in audited_chunk_text_norm:
                    in_chunk_types.add(gf["type"])
                    gold_in_chunk_items += 1
            chunk_gold[n] = in_chunk_types

            flagged = [r for r in reports if r.get("dpdp_trust_score", 100) < 100 or r.get("violations")]
            with contextlib.redirect_stdout(io.StringIO()):
                merged = srv["recombine_audit_reports"](flagged, n) if flagged else dict(empty)
            model_ts = merged.get("dpdp_trust_score", 100)
            after_scl = finish(json.loads(json.dumps(merged)), n)
            both_ts = after_scl.get("dpdp_trust_score", 100)

            model_preds[n] = types_of(merged)
            both_preds[n] = types_of(after_scl)
            ts_model.append(model_ts)
            ts_both.append(both_ts)

            if not model_preds[n]:
                k["empty_raw_violations"] += 1
            else:
                k["model_flagged_policies"] += 1
            if both_preds[n]:
                k["both_flagged_policies"] += 1

            per_policy_model[vname][n] = {
                "audited_chars": audited_chars,
                "total_chars": len(texts[n]),
                "coverage_pct": round(100.0 * min(1.0, audited_chars / total_chars), 2),
                "seconds": round(sum(c["seconds"] for c in rec["chunks"]), 2),
                "prompt_tokens": sum(c["prompt_tokens"] for c in rec["chunks"]),
                "new_tokens": sum(c["new_tokens"] for c in rec["chunks"]),
                "truncated": any(c["truncated"] for c in rec["chunks"]),
                "model_trust_score": model_ts,
                "both_trust_score": both_ts,
                "model_preds": sorted(model_preds[n]),
                "both_preds": sorted(both_preds[n]),
                "gold_full_types": sorted(gold_types[n]),
                "gold_in_chunk_types": sorted(in_chunk_types),
                "raw_valid_json_prefill": all(
                    _is_valid_json(c["raw"] if c["raw"].startswith("{") else "{\n" + c["raw"])
                    for c in rec["chunks"]
                ),
            }

        preds[f"{vname}/model"] = model_preds
        preds[f"{vname}/model+rules"] = both_preds
        chunk_gold_by_variant[vname] = chunk_gold
        trust_scores[f"{vname}/model"] = {
            "mean": round(sum(ts_model) / len(ts_model), 2),
            "median": median(ts_model),
            "min": min(ts_model),
            "max": max(ts_model),
            "n_100": sum(1 for x in ts_model if x == 100),
        }
        trust_scores[f"{vname}/model+rules"] = {
            "mean": round(sum(ts_both) / len(ts_both), 2),
            "median": median(ts_both),
            "min": min(ts_both),
            "max": max(ts_both),
            "n_100": sum(1 for x in ts_both if x == 100),
        }

        c = k["chunks"]
        raw_checks[vname] = {
            "chunks_total": c,
            "raw_json_valid_no_prefill": wilson_ci(k["raw_json_ok"], c),
            "raw_schema_valid_no_prefill": wilson_ci(k["raw_schema_ok"], c),
            "prefill_json_valid": wilson_ci(k["prefill_json_ok"], c),
            "prefill_schema_valid": wilson_ci(k["prefill_schema_ok"], c),
            "unknown_violation_type_in_raw": wilson_ci(k["unknown_types_raw"], k["raw_enum_total"]),
            "quotes_grounded_in_chunk": wilson_ci(k["grounded_in_chunk"], k["quotes"]),
            "quotes_grounded_in_full_policy": wilson_ci(k["grounded_in_policy"], k["quotes"]),
            "statute_refs_valid_rule23": wilson_ci(k["valid_refs_r23"], k["refs"]),
            "statute_refs_out_of_range_rule23": wilson_ci(k["bad_refs_r23"], k["refs"]),
            "statute_refs_out_of_range_rule22": wilson_ci(k["bad_refs_r22"], k["refs"]),
            "outputs_with_foreign_law_terms": wilson_ci(k["foreign_raw"], c),
            "prompts_truncated": k["truncated"],
            "chunks_over_45s_timeout": k["slow_45s"],
            "rejected_reports_after_repair": k["rejected_reports"],
            "policies_with_zero_model_findings": k["empty_raw_violations"],
            "policies_flagged_model_only": k["model_flagged_policies"],
            "policies_flagged_model_plus_rules": k["both_flagged_policies"],
            "latency_sec": {
                "min": round(min(secs), 2),
                "median": median(secs),
                "mean": round(sum(secs) / len(secs), 2),
                "p95": percentile(secs, 95),
                "max": round(max(secs), 2),
            },
            "prompt_tokens": {
                "min": min(in_toks),
                "mean": round(sum(in_toks) / len(in_toks), 1),
                "max": max(in_toks),
            },
            "new_tokens": {
                "min": min(out_toks),
                "mean": round(sum(out_toks) / len(out_toks), 1),
                "max": max(out_toks),
            },
            "policy_char_coverage": {
                "mean_pct": round(100.0 * sum(cov_ratios) / len(cov_ratios), 2),
                "median_pct": round(100.0 * median(cov_ratios), 2),
                "min_pct": round(100.0 * min(cov_ratios), 2),
                "max_pct": round(100.0 * max(cov_ratios), 2),
                "full_100pct_policies": sum(1 for x in cov_ratios if x >= 0.9999),
            },
            "gold_items_total": gold_total_items,
            "gold_items_inside_audited_chunk": gold_in_chunk_items,
            "gold_item_coverage_pct": round(100.0 * gold_in_chunk_items / max(1, gold_total_items), 2),
        }

    # Evaluate full-policy conditions (exact parity with run_real_eval.py score())
    conditions = {}
    clean = [n for n in names if not gold_types[n]]
    for cond, pred in preds.items():
        m = rre.metrics(gold_types, pred, names, types)
        m["ci95_bootstrap_by_policy"] = rre.bootstrap(gold_types, pred, names, types)
        m["false_alarm_on_clean_policies"] = wilson_ci(sum(bool(pred[n]) for n in clean), len(clean))
        m["predictions"] = {n: sorted(pred[n]) for n in names}
        if cond in trust_scores:
            m["trust_score_summary"] = trust_scores[cond]
        conditions[cond] = m

    # Evaluate chunk-scoped conditions (only gold violations whose quote actually appeared in the audited chunk!)
    chunk_scoped = {}
    for vname, cgold in chunk_gold_by_variant.items():
        for suffix in ("model", "model+rules"):
            cond = f"{vname}/{suffix}"
            m = rre.metrics(cgold, preds[cond], names, types)
            m["ci95_bootstrap_by_policy"] = rre.bootstrap(cgold, preds[cond], names, types)
            # Also rules_only evaluated on the same chunk-scoped gold
            chunk_scoped[cond] = m
    # One shared chunk_gold (production server chooses identical chunk for both variants)
    first_v = next(iter(chunk_gold_by_variant))
    cgold_shared = chunk_gold_by_variant[first_v]
    chunk_scoped["rules_only"] = rre.metrics(cgold_shared, preds["rules_only"], names, types)

    # Paired McNemar tests (over all N * 26 binary (policy, violation_type) decisions)
    def correctness_pairs(pred_a, pred_b, g):
        return rre.mcnemar_conditions(pred_a, pred_b, g, names, types)

    mcnemar = {
        "full_policy": {
            "adapter_model_vs_base_model": correctness_pairs(
                preds["adapter_production/model"], preds["base_production/model"], gold_types
            ),
            "adapter_full_vs_base_full": correctness_pairs(
                preds["adapter_production/model+rules"], preds["base_production/model+rules"], gold_types
            ),
            "adapter_full_vs_rules_only": correctness_pairs(
                preds["adapter_production/model+rules"], preds["rules_only"], gold_types
            ),
            "adapter_full_vs_adapter_model": correctness_pairs(
                preds["adapter_production/model+rules"], preds["adapter_production/model"], gold_types
            ),
        },
        "chunk_scoped": {
            "adapter_model_vs_base_model": correctness_pairs(
                preds["adapter_production/model"], preds["base_production/model"], cgold_shared
            ),
            "adapter_full_vs_base_full": correctness_pairs(
                preds["adapter_production/model+rules"], preds["base_production/model+rules"], cgold_shared
            ),
        },
    }

    # Check chunk selection identity between adapter & base
    same_chunks = all(
        chunk_gold_by_variant["adapter_production"][n] == chunk_gold_by_variant["base_production"][n]
        for n in names
    )

    return {
        "subset_label": label,
        "label_provenance": "PROVISIONAL AI-assisted draft labels (eval/ai_draft_labels/draft_labels_merged.json) — NOT blind human gold labels",
        "policies": len(names),
        "clean_policies_count": len(clean),
        "excluded_policies": [p for p in sorted(SCRAPE_ARTIFACTS) if p not in names],
        "gold_unique_type_policy_pairs": sum(len(gold_types[n]) for n in names),
        "gold_raw_finding_rows": sum(len(gold_full[n]) for n in names),
        "chunk_selection_identical_between_variants": same_chunks,
        "raw_output_checks": raw_checks,
        "conditions_full_policy": conditions,
        "conditions_chunk_scoped": chunk_scoped,
        "mcnemar_paired_tests": mcnemar,
        "per_policy": per_policy_model,
    }


def _is_valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def parse_smoke_8gb_telemetry() -> dict:
    smi_path = SMOKE_8GB_DIR / "nvidia_smi.csv"
    timing_path = SMOKE_8GB_DIR / "timing.txt"
    timing_txt = timing_path.read_text(encoding="utf-8-sig").strip() if timing_path.exists() else None
    out = {"timing_txt": timing_txt}
    if not smi_path.exists():
        return out
    mem_used, mem_free, util_gpu = [], [], []
    with smi_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or len(row) < 4:
                continue
            try:
                util_gpu.append(float(row[1].strip().replace("%", "")))
                mem_used.append(float(row[2].strip().replace("MiB", "")))
                mem_free.append(float(row[3].strip().replace("MiB", "")))
            except ValueError:
                continue
    out["samples"] = len(mem_used)
    out["vram_used_mib"] = {
        "min": min(mem_used) if mem_used else None,
        "avg": round(sum(mem_used) / len(mem_used), 1) if mem_used else None,
        "max": max(mem_used) if mem_used else None,
    }
    out["vram_free_mib"] = {"min": min(mem_free) if mem_free else None}
    out["gpu_util_pct"] = {
        "avg": round(sum(util_gpu) / len(util_gpu), 1) if util_gpu else None,
        "max": max(util_gpu) if util_gpu else None,
    }
    return out


def compute_schema_error_breakdown(schema: dict, logs: dict) -> dict:
    from collections import Counter
    import jsonschema

    out = {}
    for vname, recs in logs.items():
        json_errs = Counter()
        schema_errs = Counter()
        prefill_needed = 0
        zero_violations_valid_json = 0
        for rec in recs.values():
            for ch in rec["chunks"]:
                raw = ch["raw"]
                if not raw.startswith("{"):
                    prefill_needed += 1
                pr = raw if raw.startswith("{") else "{\n" + raw
                try:
                    obj = json.loads(pr)
                except ValueError as e:
                    json_errs[f"{type(e).__name__}: {str(e)[:80]}"] += 1
                    continue
                if not obj.get("violations"):
                    zero_violations_valid_json += 1
                try:
                    jsonschema.validate(obj, schema)
                except jsonschema.ValidationError as e:
                    path = "/".join(str(x) for x in e.absolute_path) or "<root>"
                    schema_errs[f"{path}: {e.message}"] += 1
        out[vname] = {
            "total_chunks": sum(len(r["chunks"]) for r in recs.values()),
            "prefill_brace_needed": prefill_needed,
            "zero_violations_in_valid_json": zero_violations_valid_json,
            "json_decode_errors": dict(json_errs),
            "top_schema_validation_errors": dict(schema_errs.most_common(10)),
        }
    return out


def parse_smoke_9gb_telemetry() -> dict:
    p = ROOT / "eval" / "smoke" / "adapter_production.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(line) for line in p.open("r", encoding="utf-8") if line.strip()]
    return {
        "policies": len(rows),
        "details": [
            {
                "policy": r["policy"],
                "seconds": r["chunks"][0]["seconds"],
                "prompt_tokens": r["chunks"][0]["prompt_tokens"],
                "new_tokens": r["chunks"][0]["new_tokens"],
                "truncated": r["chunks"][0]["truncated"],
            }
            for r in rows
            if r.get("chunks")
        ],
    }


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Reproducible zero-hardcoding evaluation summary builder.")
    ap.add_argument("--run-dir", default=str(RUN1_DIR))
    ap.add_argument("--policies", default=str(POLICIES_DIR))
    ap.add_argument("--gold", default=str(DRAFT_LABELS_PATH))
    ap.add_argument("--sources-csv", default=str(SOURCES_CSV))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--exclude", nargs="*", default=sorted(SCRAPE_ARTIFACTS),
                    help="Policy filenames excluded from primary subset (default: p008.txt p010.txt)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    policies_dir = Path(args.policies)
    gold_path = Path(args.gold)
    sources_csv = Path(args.sources_csv)
    out_dir = Path(args.out_dir)
    excluded = set(args.exclude or [])

    out_dir.mkdir(parents=True, exist_ok=True)
    rre = load_run_real_eval()
    srv = rre.load_server(SERVER_DIR)
    schema = srv["get_dpdp_schema"]()
    types = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    server_sha256 = {
        fn: rre.sha(SERVER_DIR / fn)
        for fn in ("main.py", "security.py", "audit_corrector.py", "engine.py")
        if (SERVER_DIR / fn).exists()
    }

    draft_full = json.loads(gold_path.read_text(encoding="utf-8-sig"))
    all_names = sorted(draft_full.keys())
    clean_names = [n for n in all_names if n not in excluded]
    texts = {n: rre.read_policy(policies_dir / n) for n in all_names}

    logs = {}
    for p in sorted(run_dir.glob("*.jsonl")):
        recs = {r["policy"]: r for r in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())}
        logs[p.stem] = recs
    if not logs:
        sys.exit(f"No .jsonl log files found in {run_dir}")

    # Primary clean subset and full all-file appendix
    bundle_28 = compute_score_bundle(
        rre, srv, schema, types, draft_full, draft_full, texts, logs, clean_names,
        f"N={len(clean_names)} valid policies (excluding {sorted(excluded)})"
    )
    bundle_28["server_sha256"] = server_sha256
    bundle_28["gold_file"] = str(gold_path)
    bundle_30 = compute_score_bundle(
        rre, srv, schema, types, draft_full, draft_full, texts, logs, all_names,
        f"N={len(all_names)} all corpus files"
    )
    bundle_30["server_sha256"] = server_sha256
    bundle_30["gold_file"] = str(gold_path)

    (out_dir / "run1_score_n28.json").write_text(json.dumps(bundle_28, indent=2), encoding="utf-8")
    (out_dir / "run1_score_n30.json").write_text(json.dumps(bundle_30, indent=2), encoding="utf-8")
    schema_audit = compute_schema_error_breakdown(schema, logs)
    (out_dir / "run1_schema_audit.json").write_text(json.dumps(schema_audit, indent=2), encoding="utf-8")

    # Hardware & manifest telemetry
    hw = {
        "server_sha256": server_sha256,
        "adapter_manifest": json.loads((run_dir / "adapter_production.manifest.json").read_text(encoding="utf-8"))
        if (run_dir / "adapter_production.manifest.json").exists() else None,
        "base_manifest": json.loads((run_dir / "base_production.manifest.json").read_text(encoding="utf-8"))
        if (run_dir / "base_production.manifest.json").exists() else None,
        "smoke_9gb": parse_smoke_9gb_telemetry(),
        "smoke_8gb_nvidia_smi": parse_smoke_8gb_telemetry(),
    }
    if "adapter_production" in bundle_30["raw_output_checks"]:
        hw["run1_adapter_latency_sec"] = bundle_30["raw_output_checks"]["adapter_production"]["latency_sec"]
        hw["run1_adapter_tokens"] = {
            "prompt": bundle_30["raw_output_checks"]["adapter_production"]["prompt_tokens"],
            "new": bundle_30["raw_output_checks"]["adapter_production"]["new_tokens"],
        }
    if "base_production" in bundle_30["raw_output_checks"]:
        hw["run1_base_latency_sec"] = bundle_30["raw_output_checks"]["base_production"]["latency_sec"]
        hw["run1_base_tokens"] = {
            "prompt": bundle_30["raw_output_checks"]["base_production"]["prompt_tokens"],
            "new": bundle_30["raw_output_checks"]["base_production"]["new_tokens"],
        }
    (out_dir / "run1_hardware_telemetry.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")

    # Per-policy CSV (all 30 policies, flagged scrape_artifact column)
    sources = {}
    with sources_csv.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sources[row["file_id"]] = row

    csv_fields = [
        "file_id", "sector", "company", "company_size", "char_count", "is_scrape_artifact",
        "artifact_note", "audited_chars", "coverage_pct",
        "gold_full_types_n", "gold_in_chunk_types_n",
        "adapter_sec", "adapter_in_tok", "adapter_out_tok", "adapter_valid_json_prefill",
        "adapter_model_n", "adapter_both_n", "adapter_model_score", "adapter_both_score",
        "base_sec", "base_in_tok", "base_out_tok", "base_valid_json_prefill",
        "base_model_n", "base_both_n", "base_model_score", "base_both_score",
        "rules_only_n",
    ]
    with (out_dir / "run1_per_policy_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for n in all_names:
            src = sources.get(n, {})
            ap = bundle_30["per_policy"]["adapter_production"][n]
            bp = bundle_30["per_policy"]["base_production"][n]
            ro = bundle_30["conditions_full_policy"]["rules_only"]["predictions"][n]
            w.writerow({
                "file_id": n,
                "sector": src.get("sector", ""),
                "company": src.get("company", ""),
                "company_size": src.get("company_size", ""),
                "char_count": ap["total_chars"],
                "is_scrape_artifact": n in SCRAPE_ARTIFACTS,
                "artifact_note": SCRAPE_ARTIFACTS.get(n, ""),
                "audited_chars": ap["audited_chars"],
                "coverage_pct": ap["coverage_pct"],
                "gold_full_types_n": len(ap["gold_full_types"]),
                "gold_in_chunk_types_n": len(ap["gold_in_chunk_types"]),
                "adapter_sec": ap["seconds"],
                "adapter_in_tok": ap["prompt_tokens"],
                "adapter_out_tok": ap["new_tokens"],
                "adapter_valid_json_prefill": ap["raw_valid_json_prefill"],
                "adapter_model_n": len(ap["model_preds"]),
                "adapter_both_n": len(ap["both_preds"]),
                "adapter_model_score": ap["model_trust_score"],
                "adapter_both_score": ap["both_trust_score"],
                "base_sec": bp["seconds"],
                "base_in_tok": bp["prompt_tokens"],
                "base_out_tok": bp["new_tokens"],
                "base_valid_json_prefill": bp["raw_valid_json_prefill"],
                "base_model_n": len(bp["model_preds"]),
                "base_both_n": len(bp["both_preds"]),
                "base_model_score": bp["model_trust_score"],
                "base_both_score": bp["both_trust_score"],
                "rules_only_n": len(ro),
            })

    # Per-type breakdown CSV for N=28
    type_fields = [
        "violation_type", "gold_policies_n28", "gold_in_chunk_n28",
        "rules_only_tp", "rules_only_fp", "rules_only_fn", "rules_only_f1",
        "base_model_tp", "base_model_fp", "base_model_fn", "base_model_f1",
        "base_both_tp", "base_both_fp", "base_both_fn", "base_both_f1",
        "adapter_model_tp", "adapter_model_fp", "adapter_model_fn", "adapter_model_f1",
        "adapter_both_tp", "adapter_both_fp", "adapter_both_fn", "adapter_both_f1",
        "adapter_chunk_tp", "adapter_chunk_fp", "adapter_chunk_fn", "adapter_chunk_f1",
    ]
    with (out_dir / "run1_per_type_breakdown.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=type_fields)
        w.writeheader()
        cf = bundle_28["conditions_full_policy"]
        cc = bundle_28["conditions_chunk_scoped"]
        for t in sorted(types):
            def get_pt(d, cond, key):
                return d[cond]["per_type"].get(t, {"tp": 0, "fp": 0, "fn": 0, "f1": 0.0})[key]
            g_n = sum(1 for n in clean_names if any(v["type"] == t for v in draft_full[n]))
            # gold_in_chunk count
            gc_n = sum(
                1 for n in clean_names
                if t in bundle_28["per_policy"]["adapter_production"][n]["gold_in_chunk_types"]
            )
            w.writerow({
                "violation_type": t,
                "gold_policies_n28": g_n,
                "gold_in_chunk_n28": gc_n,
                "rules_only_tp": get_pt(cf, "rules_only", "tp"),
                "rules_only_fp": get_pt(cf, "rules_only", "fp"),
                "rules_only_fn": get_pt(cf, "rules_only", "fn"),
                "rules_only_f1": round(get_pt(cf, "rules_only", "f1"), 4),
                "base_model_tp": get_pt(cf, "base_production/model", "tp"),
                "base_model_fp": get_pt(cf, "base_production/model", "fp"),
                "base_model_fn": get_pt(cf, "base_production/model", "fn"),
                "base_model_f1": round(get_pt(cf, "base_production/model", "f1"), 4),
                "base_both_tp": get_pt(cf, "base_production/model+rules", "tp"),
                "base_both_fp": get_pt(cf, "base_production/model+rules", "fp"),
                "base_both_fn": get_pt(cf, "base_production/model+rules", "fn"),
                "base_both_f1": round(get_pt(cf, "base_production/model+rules", "f1"), 4),
                "adapter_model_tp": get_pt(cf, "adapter_production/model", "tp"),
                "adapter_model_fp": get_pt(cf, "adapter_production/model", "fp"),
                "adapter_model_fn": get_pt(cf, "adapter_production/model", "fn"),
                "adapter_model_f1": round(get_pt(cf, "adapter_production/model", "f1"), 4),
                "adapter_both_tp": get_pt(cf, "adapter_production/model+rules", "tp"),
                "adapter_both_fp": get_pt(cf, "adapter_production/model+rules", "fp"),
                "adapter_both_fn": get_pt(cf, "adapter_production/model+rules", "fn"),
                "adapter_both_f1": round(get_pt(cf, "adapter_production/model+rules", "f1"), 4),
                "adapter_chunk_tp": get_pt(cc, "adapter_production/model", "tp"),
                "adapter_chunk_fp": get_pt(cc, "adapter_production/model", "fp"),
                "adapter_chunk_fn": get_pt(cc, "adapter_production/model", "fn"),
                "adapter_chunk_f1": round(get_pt(cc, "adapter_production/model", "f1"), 4),
            })

    # Compact console report
    print("=== N=28 FULL POLICY (PROVISIONAL AI-DRAFT LABELS) ===")
    print(f"{'condition':<34}{'TP':>4}{'FP':>4}{'FN':>4}{'P':>7}{'R':>7}{'micF1':>7}{'macF1':>7}{'BalAcc':>8}{'MCC':>7}")
    for cond, m in bundle_28["conditions_full_policy"].items():
        print(
            f"{cond:<34}{m['tp']:>4}{m['fp']:>4}{m['fn']:>4}"
            f"{m['precision']:>7.3f}{m['recall']:>7.3f}{m['micro_f1']:>7.3f}"
            f"{m['macro_f1_types_in_gold']:>7.3f}{m['balanced_accuracy']:>8.3f}{m['mcc']:>7.3f}"
        )
    print("\n=== N=28 CHUNK-SCOPED (GOLD FINDINGS INSIDE AUDITED 2,800-CHAR CHUNK) ===")
    for cond, m in bundle_28["conditions_chunk_scoped"].items():
        print(
            f"{cond:<34}{m['tp']:>4}{m['fp']:>4}{m['fn']:>4}"
            f"{m['precision']:>7.3f}{m['recall']:>7.3f}{m['micro_f1']:>7.3f}"
            f"{m['macro_f1_types_in_gold']:>7.3f}{m['balanced_accuracy']:>8.3f}{m['mcc']:>7.3f}"
        )
    print("\n=== RAW OUTPUT CHECKS (N=28) ===")
    for v, rc in bundle_28["raw_output_checks"].items():
        print(v, "chunk_cov%=", rc["policy_char_coverage"], "gold_in_chunk%=", rc["gold_item_coverage_pct"])
        for key in ("raw_json_valid_no_prefill", "prefill_json_valid", "prefill_schema_valid",
                    "quotes_grounded_in_chunk", "quotes_grounded_in_full_policy",
                    "statute_refs_valid_rule23", "statute_refs_out_of_range_rule23",
                    "outputs_with_foreign_law_terms"):
            print(f"  {key}: {rc[key]}")
    print("\n=== MCNEMAR PAIRED TESTS (N=28) ===")
    print(json.dumps(bundle_28["mcnemar_paired_tests"], indent=2))
    print("\nWrote outputs to:", out_dir)


if __name__ == "__main__":
    main()
