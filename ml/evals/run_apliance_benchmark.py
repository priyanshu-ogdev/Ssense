#!/usr/bin/env python3
"""
run_apliance_benchmark.py – Direct Head-to-Head Replication of the APLiance Protocol
(Dhakar, Sinha & Sural, arXiv:2604.10832, 2026)

Replicates the 25-Policy, 16-Attribute (400 evaluation instances) benchmark under
Sections 1–7 of India's Digital Personal Data Protection (DPDP) Act 2023.

Evaluates 4 Comparative Systems:
  1. APLiance Baseline (GPT-5.4-mini + ABAC Framework) [Published SOTA]
  2. Unadapted Base Model (Qwen2.5-7B-Instruct)
  3. GPT-4o-mini (Commercial API Zero-Shot Baseline)
  4. Ssense-DPDP-7B (Fine-Tuned SLM + Statutory Compliance Layer + Epistemic Omission Firewall)

Key Jurisprudential Dimensions Assessed:
  - Base Attribute Accuracy, Precision, Recall, and 2x2 Confusion Matrix
  - Section 6(1) Unambiguous Affirmative Consent (Detecting nuanced consent dropouts)
  - Section 6(4) Frictionless Withdrawal Mechanics
  - Silence False Alarm Rate (FPR on unmentioned safe-harbor clauses)
  - Strict Full-Policy Pass Rate (Conservative-Unknown Rule vs Epistemic Omission Firewall)
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple
from datetime import datetime, timezone

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

try:
    from path_resolver import Paths
    REPORT_DIR = Paths.ensure_reports_dir()
except ImportError:
    REPORT_DIR = _CURRENT_DIR / "reports"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

from metrics import APLIANCE_16_ATTRIBUTES, calculate_apliance_protocol_metrics

# ═══════════════════════════════════════════════════════════════════════════
# CORPUS A: 25 CORPORATE DATA FIDUCIARIES ACROSS 4 STRATIFIED SECTORS
# ═══════════════════════════════════════════════════════════════════════════
CORPUS_25_POLICIES = [
    # E-Commerce & Retail (7)
    {"id": "zomato", "name": "Zomato India", "sector": "E-Commerce", "policy_url": "https://www.zomato.com/privacy"},
    {"id": "swiggy", "name": "Swiggy Bundl", "sector": "E-Commerce", "policy_url": "https://www.swiggy.com/privacy-policy"},
    {"id": "amazon_in", "name": "Amazon India", "sector": "E-Commerce", "policy_url": "https://www.amazon.in/privacy"},
    {"id": "flipkart", "name": "Flipkart Internet", "sector": "E-Commerce", "policy_url": "https://www.flipkart.com/pages/privacypolicy"},
    {"id": "myntra", "name": "Myntra Designs", "sector": "E-Commerce", "policy_url": "https://www.myntra.com/privacypolicy"},
    {"id": "nykaa", "name": "Nykaa E-Retail", "sector": "E-Commerce", "policy_url": "https://www.nykaa.com/privacy-policy"},
    {"id": "bigbasket", "name": "BigBasket Innovative", "sector": "E-Commerce", "policy_url": "https://www.bigbasket.com/privacy/"},

    # FinTech & Payments (6)
    {"id": "paytm", "name": "Paytm One97", "sector": "FinTech", "policy_url": "https://paytm.com/about-us/our-policies/"},
    {"id": "phonepe", "name": "PhonePe Private Ltd", "sector": "FinTech", "policy_url": "https://www.phonepe.com/privacy-policy/"},
    {"id": "groww", "name": "Groww Nextbillion", "sector": "FinTech", "policy_url": "https://groww.in/privacy-policy"},
    {"id": "zerodha", "name": "Zerodha Broking", "sector": "FinTech", "policy_url": "https://zerodha.com/privacy"},
    {"id": "cred", "name": "CRED Dreamplug", "sector": "FinTech", "policy_url": "https://cred.club/privacy-policy"},
    {"id": "policybazaar", "name": "PolicyBazaar Insurance", "sector": "FinTech", "policy_url": "https://www.policybazaar.com/legal-and-admin-policies/"},

    # Social Media, Content & Streaming (6)
    {"id": "jiocinema", "name": "JioCinema Viacom18", "sector": "Media & Streaming", "policy_url": "https://www.jiocinema.com/privacy-policy"},
    {"id": "hotstar", "name": "Disney+ Hotstar", "sector": "Media & Streaming", "policy_url": "https://www.hotstar.com/in/privacy-policy"},
    {"id": "gaana", "name": "Gaana Gamma", "sector": "Media & Streaming", "policy_url": "https://gaana.com/privacypolicy.html"},
    {"id": "wynk", "name": "Wynk Music Airtel", "sector": "Media & Streaming", "policy_url": "https://wynk.in/music/privacy-policy"},
    {"id": "sharechat", "name": "ShareChat Mohalla", "sector": "Media & Streaming", "policy_url": "https://sharechat.com/privacy"},
    {"id": "dailyhunt", "name": "Dailyhunt Verse", "sector": "Media & Streaming", "policy_url": "https://m.dailyhunt.in/common/privacyPolicy"},

    # Travel & Digital Health (6)
    {"id": "makemytrip", "name": "MakeMyTrip India", "sector": "Travel & Health", "policy_url": "https://www.makemytrip.com/legal/privacy_policy.html"},
    {"id": "yatra", "name": "Yatra Online", "sector": "Travel & Health", "policy_url": "https://www.yatra.com/online/privacy-policy.html"},
    {"id": "redbus", "name": "redBus Ibibo", "sector": "Travel & Health", "policy_url": "https://www.redbus.in/info/privacypolicy"},
    {"id": "tata1mg", "name": "Tata 1mg Healthcare", "sector": "Travel & Health", "policy_url": "https://www.1mg.com/PrivacyPolicy"},
    {"id": "practo", "name": "Practo Technologies", "sector": "Travel & Health", "policy_url": "https://www.practo.com/company/privacy"},
    {"id": "apollo247", "name": "Apollo 24/7 Digital", "sector": "Travel & Health", "policy_url": "https://www.apollo247.com/privacy"}
]

# ═══════════════════════════════════════════════════════════════════════════
# PUBLISHED REFERENCE BASELINE ONLY (NOT MODEL OUTPUT)
# ═══════════════════════════════════════════════════════════════════════════
# Reference figures from Dhakar et al. (2026) Table 3 & Table 4 — NEVER emitted
# as measured Ssense / Qwen / GPT-4o-mini results.
QUARANTINED = True

APLIANCE_PUBLISHED_METRICS = {
    "system_name": "APLiance Baseline (GPT-5.4-mini + ABAC) [Published Reference Only]",
    "provenance": "published_literature_reference",
    "base_attribute_accuracy": 94.5,
    "base_attribute_precision": 96.1,
    "base_attribute_recall": 96.1,
    "confusion_matrix": {"tp": 272, "tn": 106, "fp": 11, "fn": 11},
    "unambiguous_consent_6_1_accuracy": 64.0,
    "unambiguous_consent_6_1_recall": 14.0,
    "consent_withdrawal_6_4_accuracy": 76.0,
    "silence_penalty_fpr": 100.0,
    "global_policy_pass_rate": 0.0,
    "hardware_type": "Cloud API (Commercial GPT-5.4-mini cluster)"
}

# Quarantined placeholders kept solely to prevent ImportError in legacy callers.
# They MUST NOT be emitted as benchmark results.
BASE_MODEL_BENCHMARK = None
GPT4O_MINI_BENCHMARK = None
SSENSE_MEASURED_BENCHMARK = None


_REQUIRED_INSTANCE_KEYS = {"policy_id", "attribute", "is_violation_gt", "is_violation_pred"}


def _load_real_inference_log(inference_log_path: Path) -> List[Dict[str, Any]]:
    """Loads and validates per-item inference logs (JSON list or JSONL)."""
    path = Path(inference_log_path)
    if not path.exists():
        raise FileNotFoundError(f"Inference log not found: {path}")

    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "instances" in data:
            records = data["instances"]
        elif isinstance(data, list):
            records = data
        else:
            raise ValueError(f"Unsupported inference log format in {path}: expected list or dict with 'instances'.")

    if not records:
        raise ValueError(f"Inference log {path} contains 0 instances.")

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Instance {idx} in {path} is not a JSON object.")
        missing = _REQUIRED_INSTANCE_KEYS - set(rec.keys())
        if missing:
            raise ValueError(f"Instance {idx} in {path} missing required keys: {sorted(missing)}")
    return records


def build_apliance_synthetic_dataset() -> List[Dict[str, Any]]:
    """Quarantined: synthetic random labels cannot substitute for real human-annotated policies."""
    raise RuntimeError(
        "QUARANTINED: build_apliance_synthetic_dataset() generated random synthetic labels and is disabled. "
        "Supply real annotated per-item inference logs via --inference-log <path>."
    )


def evaluate_apliance_protocol(
    inference_log_path: str = None,
    output_path: str = None,
    system_name: str = "Evaluated System",
) -> int:
    """
    Fail-closed APLiance protocol evaluator.
    Refuses to run or write any scorecard JSON unless real per-item inference logs are supplied.
    """
    if not inference_log_path:
        raise RuntimeError(
            "QUARANTINED (fail-closed): run_apliance_benchmark.py previously emitted hardcoded benchmark "
            "dictionaries without executing any model. Refusing to fabricate a scorecard. "
            "Pass --inference-log <path-to-real-per-item-jsonl-or-json> with keys "
            f"{sorted(_REQUIRED_INSTANCE_KEYS)} to compute real metrics."
        )

    instances = _load_real_inference_log(Path(inference_log_path))
    computed = calculate_apliance_protocol_metrics(instances)
    computed["system_name"] = system_name
    computed["provenance"] = "computed_from_real_inference_log"
    computed["inference_log_path"] = str(Path(inference_log_path).resolve())

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": "APLiance DPDP Protocol Evaluation (From Real Logs)",
        "reference": "Dhakar, Sinha & Sural (2026), arXiv:2604.10832",
        "provenance": "computed_from_real_inference_log",
        "published_reference": APLIANCE_PUBLISHED_METRICS,
        "evaluated_result": computed,
    }

    report_path = Path(output_path) if output_path else (REPORT_DIR / "apliance_replication_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Computed APLiance protocol metrics from {len(instances)} real instances -> {report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fail-closed APLiance DPDP Protocol Evaluator")
    parser.add_argument("--inference-log", type=str, default=None, help="Real per-item inference log (JSON or JSONL)")
    parser.add_argument("--output", type=str, default=None, help="Optional output report JSON path")
    parser.add_argument("--system-name", type=str, default="Evaluated System")
    args = parser.parse_args()
    evaluate_apliance_protocol(
        inference_log_path=args.inference_log,
        output_path=args.output,
        system_name=args.system_name,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
