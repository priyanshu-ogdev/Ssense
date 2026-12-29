#!/usr/bin/env python3
"""
rescore_human_labels.py
=======================
One-command OFFLINE re-scorer (ZERO GPU runs needed!) after two real human
reviewers complete `eval/labeller_a.json` and `eval/labeller_b.json`.

Steps performed:
  1. Validates both JSON files contain valid `violation_type` enums and
     whitespace-exact quotes inside `eval/policies_v2_n27/` (excluding scrape
     artifacts `p008.txt`/`p010.txt` and contaminated `p027.txt`).
  2. Runs `ml/evals/run_real_eval.py agree` to compute real inter-annotator
     agreement (Cohen's kappa).
  3. If `--gold eval/gold.json` is provided (after resolving disagreements),
     re-scores ALL saved GPU logs (`run3` base, `run3` adapter, `Qwen3.5-4B`)
     via `scripts/eval_multi_layer.py` into `docs/evaluation/metrics_human_*`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _norm_ws(s: str) -> str:
    return " ".join(s.split()).strip()


def validate_label_file(path: Path, enums: set[str], policies: dict[str, str]) -> tuple[int, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    total = 0
    for k, items in sorted(data.items()):
        if k not in policies:
            errors.append(f"Unknown policy key: {k}")
            continue
        hay = _norm_ws(policies[k])
        for i, item in enumerate(items):
            total += 1
            t = item.get("type", "")
            q = item.get("quote", "")
            if t not in enums:
                errors.append(f"{k}[{i}]: invalid enum {t!r}")
            if not q or _norm_ws(q) not in hay:
                errors.append(f"{k}[{i}]: quote not found verbatim in {k}")
    return total, errors


def run_cmd(args: list[str], label: str) -> None:
    print(f"\n=== {label} ===")
    print(" ".join(str(a) for a in args))
    subprocess.run(args, cwd=ROOT, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate human labels, compute Cohen's kappa, and re-score saved GPU logs offline.")
    ap.add_argument("--labeller-a", type=Path, default=ROOT / "eval" / "labeller_a.json")
    ap.add_argument("--labeller-b", type=Path, default=ROOT / "eval" / "labeller_b.json")
    ap.add_argument("--gold", type=Path, default=None, help="Adjudicated human gold JSON (e.g. eval/gold.json)")
    args = ap.parse_args()

    schema = json.loads((ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json").read_text(encoding="utf-8"))
    enums = set(schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"])
    policies = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in sorted((ROOT / "eval" / "policies_v2_n27").glob("p*.txt"))}

    for label, path in [("Labeller A", args.labeller_a), ("Labeller B", args.labeller_b)]:
        if not path.is_file():
            print(f"[MISSING] {label}: {path}")
            return 2
        total, errs = validate_label_file(path, enums, policies)
        print(f"[VALID] {label}: {total} findings, {len(errs)} errors")
        for e in errs[:20]:
            print(f"  - {e}")
        if errs:
            return 1

    run_cmd([
        PY, "ml/evals/run_real_eval.py", "agree",
        "--server", "apps/slm-server",
        "--first", str(args.labeller_a),
        "--second", str(args.labeller_b),
    ], "Inter-Annotator Agreement (Cohen's kappa)")

    if args.gold is None or not args.gold.is_file():
        print("\nNext step: adjudicate disagreements into eval/gold.json, then re-run with --gold eval/gold.json.")
        return 0

    total, errs = validate_label_file(args.gold, enums, policies)
    print(f"\n[VALID] Gold: {total} findings, {len(errs)} errors")
    if errs:
        return 1

    runs = [
        ("run3_base_4bit", "eval/run3_multilayer_4bit_1024/base_bucket_4bit.jsonl", "docs/evaluation/metrics_human_run3_base_n27"),
        ("run3_adapter_4bit", "eval/run3_multilayer_4bit_1024/adapter_bucket_4bit.jsonl", "docs/evaluation/metrics_human_run3_adapter_n27"),
        ("qwen35_4b", "eval/sota_baselines/Qwen__Qwen3.5-4B_bucket_4bit.jsonl", "docs/evaluation/metrics_human_qwen35_4b_n27"),
    ]
    for name, raw_jsonl, out_dir in runs:
        run_cmd([
            PY, "scripts/eval_multi_layer.py", "score",
            "--server", "apps/slm-server",
            "--jsonl", raw_jsonl,
            "--policies", "eval/policies_v2_n27",
            "--gold", str(args.gold),
            "--out-dir", out_dir,
        ], f"Offline Re-Score (human gold): {name}")

    print("\nAll saved GPU logs re-scored offline against human-adjudicated gold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
