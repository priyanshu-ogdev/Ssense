#!/usr/bin/env python3
"""Standalone read-only McNemar significance & per-section timing script.

Reads ONLY saved inference logs in eval/run1/ and a label file (default:
eval/ai_draft_labels/draft_labels_score_format.json). Never modifies eval/run1/
or any frozen server/eval file.

Usage:
  python scripts/mcnemar_and_timing.py
  python scripts/mcnemar_and_timing.py --gold eval/gold.json --out docs/evaluation/metrics/mcnemar_and_timing.json
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRAPE_ARTIFACTS = {"p008.txt", "p010.txt"}


def _load_rre():
    spec = importlib.util.spec_from_file_location("run_real_eval", ROOT / "ml" / "evals" / "run_real_eval.py")
    rre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rre)
    return rre


def load_preds(rre, run_dir: Path, server_dir: Path, policies_dir: Path, gold_path: Path):
    srv = rre.load_server(server_dir)
    schema = srv["get_dpdp_schema"]()
    types = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    gold = rre.load_gold(gold_path, types)
    texts = {n: rre.read_policy(policies_dir / n) for n in gold}

    def finish(rep, n):
        with contextlib.redirect_stdout(io.StringIO()):
            return srv["scl"](rep, texts[n], n)

    def types_of(rep):
        return {v.get("violation_type") for v in (rep.get("violations") or []) if isinstance(v, dict)}

    empty = {"violations": [], "dpdp_trust_score": 100}
    preds = {"rules_only": {n: types_of(finish(copy.deepcopy(empty), n)) for n in gold}}
    timings = {}

    for log in sorted(run_dir.glob("*.jsonl")):
        name = log.stem
        recs = {r["policy"]: r for r in (json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip())}
        model, both = {}, {}
        for n in sorted(gold):
            reports = []
            for ch in recs[n]["chunks"]:
                raw_orig = str(ch.get("raw", ""))
                extracted = rre.extract_json_object(raw_orig)
                raw = extracted if extracted else (raw_orig if raw_orig.startswith("{") else "{\n" + raw_orig)
                try:
                    reports.append(srv["validate_and_repair_report"](raw))
                except ValueError:
                    pass
            flagged = [r for r in reports if r.get("dpdp_trust_score", 100) < 100 or r.get("violations")]
            with contextlib.redirect_stdout(io.StringIO()):
                merged = srv["recombine_audit_reports"](flagged, n) if flagged else copy.deepcopy(empty)
            model[n] = types_of(merged)
            both[n] = types_of(finish(copy.deepcopy(merged), n))
        preds[f"{name}/model"] = model
        preds[f"{name}/model+rules"] = both
        timings[name] = rre.timing_summary(recs)
    return gold, types, preds, timings


def main():
    rre = _load_rre()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(ROOT / "eval" / "run1"))
    ap.add_argument("--server", default=str(ROOT / "apps" / "slm-server"))
    ap.add_argument("--policies", default=str(ROOT / "eval" / "policies"))
    ap.add_argument("--gold", default=str(ROOT / "eval" / "ai_draft_labels" / "draft_labels_score_format.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation" / "metrics" / "mcnemar_and_timing.json"))
    args = ap.parse_args()

    gold, types, preds, timings = load_preds(rre, Path(args.run_dir), Path(args.server), Path(args.policies), Path(args.gold))
    names_all = sorted(gold)
    names_n28 = [n for n in names_all if n not in SCRAPE_ARTIFACTS]

    pairs = [
        ("adapter_production/model", "base_production/model"),
        ("adapter_production/model+rules", "base_production/model+rules"),
        ("adapter_production/model+rules", "rules_only"),
        ("adapter_production/model+rules", "adapter_production/model"),
        ("base_production/model+rules", "base_production/model"),
    ]
    server_dir = Path(args.server)
    srv_hashes = {
        name: rre.sha(server_dir / name)
        for name in ("main.py", "security.py", "audit_corrector.py", "engine.py")
        if (server_dir / name).exists()
    }
    res = {
        "gold_file": str(args.gold),
        "server_sha256": srv_hashes,
        "note": "Re-scores saved JSONL outputs using the current working-tree apps/slm-server/ rules/repair code.",
        "n_all": len(names_all),
        "n_excluding_scrape_artifacts": len(names_n28),
        "timing_per_section_all": timings,
        "mcnemar_n28": {f"{a} vs {b}": rre.mcnemar_conditions(preds[a], preds[b], gold, names_n28, types) for a, b in pairs},
        "mcnemar_n30": {f"{a} vs {b}": rre.mcnemar_conditions(preds[a], preds[b], gold, names_all, types) for a, b in pairs},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("=== TIMING PER SECTION (FROZEN eval/run1/, ALL 30) ===")
    for k, v in timings.items():
        print(f"  {k:<22} n={v['sections']} min={v['sec_min']} med={v['sec_median']} mean={v['sec_mean']} max={v['sec_max']} total={v['sec_total']}s over45s={v['over_45s']}/{v['sections']}")
    print("\n=== MCNEMAR EXACT TWO-SIDED (N=28 REAL POLICIES) ===")
    for k, v in res["mcnemar_n28"].items():
        print(f"  {k:<64} b={v['b']:>2} c={v['c']:>2} chi2_cc={v['chi2_cc']:>6.3f} p={v['p_two_sided']:.6g}")
    print("\nSaved:", args.out)


if __name__ == "__main__":
    main()
