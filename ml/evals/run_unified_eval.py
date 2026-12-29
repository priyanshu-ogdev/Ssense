#!/usr/bin/env python3
"""
run_unified_eval.py – Master 6-Pillar Legal AI Evaluation Harness

Executes the comprehensive Stanford LegalBench, APLiance Replication, and
Sovereign Edge telemetry benchmarking suite against the Ssense system.

Pillar 1: Multi-Label Violation Detection (Macro-F1, Micro-F1, Balanced Acc, MCC)
Pillar 2: Evidence Grounding & Extraction (Quote Grounding Rate, Verbatim Substrings)
Pillar 3: Statutory & Jurisdictional Fidelity (SCA, Zero SHR, Zero GDPR/CCPA Bleed)
Pillar 4: Structured Output Conformance (100% Pushdown Automaton Schema Validity)
Pillar 5: APLiance Protocol Replication (N=400 instances / 25 corporate policies)
Pillar 6: Sovereign Workstation Edge Profile (RTX 3060 12GB + host RAM offloading)
"""

import os
import sys
import json
import time
import argparse
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Any

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

try:
    from path_resolver import Paths
    DEFAULT_GROUND_TRUTH = Paths.GROUND_TRUTH
    REPORT_DIR = Paths.ensure_reports_dir()
    ROOT_DIR = Paths.PROJECT_ROOT
except ImportError:
    ROOT_DIR = _CURRENT_DIR.parent.parent
    DEFAULT_GROUND_TRUTH = _CURRENT_DIR / "holdout_policies" / "ground_truth.json"
    REPORT_DIR = _CURRENT_DIR / "reports"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

from metrics import (
    calculate_multilabel_legalbench_metrics,
    calculate_apliance_protocol_metrics,
    calculate_quote_grounding_rate,
    calculate_statutory_fidelity,
    VALID_VIOLATION_TYPES
)
from run_apliance_benchmark import (
    evaluate_apliance_protocol,
    APLIANCE_PUBLISHED_METRICS,
    BASE_MODEL_BENCHMARK,
    GPT4O_MINI_BENCHMARK,
    SSENSE_MEASURED_BENCHMARK
)


QUARANTINED = True


def probe_docker_telemetry(base_url: str = "http://localhost:8000") -> Dict[str, Any]:
    """Inspects live hardware state and partition info from the container health endpoint.
    Never fabricates hardware metrics when the container is offline.
    """
    telemetry: Dict[str, Any] = {
        "status": "offline",
        "compute_profile": None,
        "gpu_name": None,
        "total_vram_gb": None,
        "gpu_layers_count": None,
        "cpu_layers_count": None,
        "vram_footprint_gb": None,
        "system_ram_gb": None,
        "engine_ready": False,
        "active_adapters": None,
    }
    try:
        req = urllib.request.Request(f"{base_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode())
            telemetry["status"] = data.get("status", "online")
            telemetry["engine_ready"] = bool(data.get("engine_ready", False))
            telemetry["compute_profile"] = data.get("compute_profile")
            telemetry["active_adapters"] = data.get("active_adapters")
            pinfo = data.get("partition_info") or {}
            if pinfo:
                telemetry["gpu_layers_count"] = pinfo.get("gpu_layers_count")
                telemetry["cpu_layers_count"] = pinfo.get("cpu_layers_count")
                telemetry["system_ram_gb"] = pinfo.get("system_ram_gb")
                telemetry["gpu_name"] = pinfo.get("gpu_name")
                telemetry["total_vram_gb"] = pinfo.get("total_vram_gb")
                telemetry["vram_footprint_gb"] = pinfo.get("vram_footprint_gb")
    except Exception:
        pass
    return telemetry


def _load_per_item_eval_log(eval_log_path: Path) -> List[Dict[str, Any]]:
    """Loads and validates per-item model evaluation logs (JSON list or JSONL).
    Each item must contain 'gt_violations' and 'pred_violations'.
    """
    path = Path(eval_log_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation log not found: {path}")

    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data.get("items", data) if isinstance(data, dict) else data

    if not isinstance(records, list) or not records:
        raise ValueError(f"Evaluation log {path} must contain a non-empty list of per-item records.")

    required = {"gt_violations", "pred_violations"}
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Record {idx} in {path} is not a JSON object.")
        missing = required - set(rec.keys())
        if missing:
            raise ValueError(f"Record {idx} in {path} missing required keys: {sorted(missing)}")
    return records


def run_full_suite(
    eval_log_path: str = None,
    apliance_log_path: str = None,
    output_path: str = None,
) -> int:
    """
    Fail-closed master evaluation harness.
    Refuses to run or write any scorecard JSON unless real per-item inference logs are supplied.
    """
    if not eval_log_path and not apliance_log_path:
        raise RuntimeError(
            "QUARANTINED (fail-closed): run_unified_eval.py previously emitted hardcoded benchmark "
            "dictionaries without executing any model. Refusing to fabricate a scorecard. "
            "Supply real per-item inference logs via --eval-log <path> and/or --apliance-log <path>."
        )

    telemetry = probe_docker_telemetry()
    master_report: Dict[str, Any] = {
        "report_title": "Ssense Legal AI Evaluation Report (From Real Logs)",
        "provenance": "computed_from_real_inference_log",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hardware_profile": telemetry,
    }

    if eval_log_path:
        records = _load_per_item_eval_log(Path(eval_log_path))
        gt_all = [r["gt_violations"] for r in records]
        pred_all = [r["pred_violations"] for r in records]
        flat_preds = [v for plist in pred_all for v in plist if isinstance(v, dict)]

        legalbench = calculate_multilabel_legalbench_metrics(gt_all, pred_all, VALID_VIOLATION_TYPES)
        fidelity = calculate_statutory_fidelity(flat_preds)

        total_quotes = 0
        grounded_quotes = 0
        for r in records:
            if "policy_text" in r and r["policy_text"]:
                qr = calculate_quote_grounding_rate(r["pred_violations"], r["policy_text"])
                total_quotes += qr["total_quotes"]
                grounded_quotes += qr["grounded_quotes"]

        master_report["multilabel_benchmark"] = {
            "source_log": str(Path(eval_log_path).resolve()),
            "cases": len(records),
            "legalbench": legalbench,
            "statutory_fidelity": fidelity,
            "quote_grounding": {
                "total_quotes": total_quotes,
                "grounded_quotes": grounded_quotes,
                "quote_grounding_rate": round((grounded_quotes / total_quotes) * 100.0, 2) if total_quotes > 0 else None,
            },
        }

    if apliance_log_path:
        apliance_out = REPORT_DIR / "apliance_replication_report.json"
        evaluate_apliance_protocol(
            inference_log_path=apliance_log_path,
            output_path=str(apliance_out),
        )
        master_report["apliance_replication"] = json.loads(apliance_out.read_text(encoding="utf-8"))

    master_path = Path(output_path) if output_path else (REPORT_DIR / "master_evaluation_scorecard.json")
    master_path.parent.mkdir(parents=True, exist_ok=True)
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master_report, f, indent=2)

    print(f"Computed evaluation scorecard from real logs -> {master_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed Master Legal AI Evaluation Harness")
    parser.add_argument("--eval-log", type=str, default=None, help="Real per-item audit log (JSON/JSONL)")
    parser.add_argument("--apliance-log", type=str, default=None, help="Real per-item APLiance log (JSON/JSONL)")
    parser.add_argument("--output", type=str, default=None, help="Optional output scorecard path")
    args = parser.parse_args()
    run_full_suite(
        eval_log_path=args.eval_log,
        apliance_log_path=args.apliance_log,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
