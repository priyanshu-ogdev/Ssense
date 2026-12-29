#!/usr/bin/env python3
"""Fair, reproducible evaluator & runner for APLiance's 16-attribute DPDP schema.

Reference paper:
    Dhakar, Sinha & Sural (2026), "APLiance: Automated Privacy Policy Compliance
    Verification under India's DPDP Act", arXiv:2604.10832v1.

Subcommands:
    export-schema  Extract and deduplicate the 16 base (`attribute_type=="normal"`)
                   attributes with verbatim descriptions from APLiance's GitHub JSON.
    run            Run attribute inference using either a local HuggingFace model
                   (supports --quant {none,4bit,8bit} and optional --adapter) or an
                   OpenAI-compatible endpoint. Writes resume-safe streaming JSONL
                   plus a SHA-256 provenance manifest.
    score          Compute overall & per-attribute Acc/P/R/F1/MCC + Wilson 95% CIs,
                   zero-variance constant attribute counts, majority-class dummy
                   baselines + deltas, and non-constant subset metrics.

Strict integrity guarantee:
    `PUBLISHED_APLIANCE_REF` is emitted ONLY inside `reference_only` and is never
    mixed with measured outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_OUT = REPO_ROOT / "eval" / "apliance_parity" / "apliance_16_base_attributes.json"

# ---------------------------------------------------------------------------
# Published literature reference ONLY (NEVER mixed with measured outputs)
# Source: Dhakar, Sinha & Sural (2026), arXiv:2604.10832v1 Appendix Table 5
# 25 privacy policies x 16 base attributes = 400 evaluation instances.
# ---------------------------------------------------------------------------
PUBLISHED_APLIANCE_REF: Dict[str, Any] = {
    "citation": "Dhakar, Sinha & Sural (2026), arXiv:2604.10832v1 Appendix Table 5",
    "system_name": "APLiance (GPT-5.4-mini, zero-shot ABAC attribute extraction)",
    "is_measured_output": False,
    "n_policies": 25,
    "n_attributes": 16,
    "total_instances": 400,
    "notes": (
        "Published table reference only. Different corpus (25 policies) and cloud API "
        "model (gpt-5.4-mini). Included strictly for context and never merged with "
        "measured evaluation runs."
    ),
    "per_attribute_confusion": [
        {"attribute_name": "consent_is_freely_given", "tp": 24, "tn": 0, "fp": 1, "fn": 0},
        {"attribute_name": "consent_is_informed", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "consent_is_specific_to_purpose", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "consent_is_unambiguous", "tp": 1, "tn": 15, "fp": 3, "fn": 6},
        {"attribute_name": "consent_notice_how_to_complaint_to_board", "tp": 2, "tn": 22, "fp": 1, "fn": 0},
        {"attribute_name": "consent_notice_how_to_exercise_rights_sec13", "tp": 21, "tn": 2, "fp": 0, "fn": 2},
        {"attribute_name": "consent_notice_how_to_exercise_rights_sec6.4", "tp": 22, "tn": 0, "fp": 3, "fn": 0},
        {"attribute_name": "consent_notice_information_about_personal_data", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "consent_notice_purpose_of_processing", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "consent_request_contains_contact_details_of_dpo_or_equivalent", "tp": 23, "tn": 2, "fp": 0, "fn": 0},
        {"attribute_name": "consent_request_language_all_eighth_schedule", "tp": 0, "tn": 25, "fp": 0, "fn": 0},
        {"attribute_name": "easy_consent_withdrawal", "tp": 4, "tn": 15, "fp": 3, "fn": 3},
        {"attribute_name": "lawful_purpose", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "notice_languages_all_eighth_schedule", "tp": 0, "tn": 25, "fp": 0, "fn": 0},
        {"attribute_name": "offering_service_to_data_principal_within_india", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
        {"attribute_name": "purpose_of_processing", "tp": 25, "tn": 0, "fp": 0, "fn": 0},
    ],
}

# Exact Appendix 0.A.1 prompt template from arXiv:2604.10832v1
APLIANCE_APPENDIX_0A1_TEMPLATE = """Role:

You are an expert in Privacy Law (specifically the Digital Personal Data Protection Act of India) and in Attribute-Based Access Control (ABAC) systems.
Task Overview:

Analyze a given privacy policy and infer the values of predefined attributes used in an Attribute-based Model.
Input:
1. Privacy Policy

A block of text containing the privacy policy of a company.
2. Attribute Definitions (JSON)

A JSON array where each element contains:
- attribute_name
- values
- description
Example:
[{{
 "attribute_name": "law_applicable",
 "values": ["true", "false"],
 "description": "Whether the DPDP Act applies to this data processing activity"}},
 {{
 "attribute_name": "consent_status",
 "possible_values": ["not_given", "active", "withdrawn"],
 "description": "Status of consent from the data principal"
}}]

Instructions:

1. Carefully read the privacy policy.
2. Determine whether the policy explicitly or implicitly provides information related to each attribute.
3. If explicitly stated, assign the corresponding value.
4. If logically inferable, assign the inferred value.
5. Strictly choose values only from the provided possible_values.

Output Format:
[{{
 "attribute_name": "law_applicable",
 "inferred_value": "true",
 "justification": "The policy states that services are offered to users in India, which brings the processing under the DPDP Act."
 }},{{
 "attribute_name": "consent_status",
 "inferred_value": "active",
 "justification": "The policy states that personal data is processed after obtaining user consent during registration."
 }}]

Constraints:

- Do NOT introduce new attributes.
- Do NOT invent attribute values not listed in possible_values.

Privacy Policy:

{policy_text}

Attribute Definitions:

{attribute_json}"""

SSENSE_GROUNDING_ADDENDUM = """

Additional Statutory Grounding Instructions (Ssense DPDP Ablation):
- Apply India's Digital Personal Data Protection (DPDP) Act 2023 and DPDP Rules 2025 strictly; do not import GDPR, CCPA, HIPAA, or other foreign-law criteria.
- Doctrine of Affirmative Duty: distinguish active, printed clauses from silence/omission. For attributes permitting "unknown" (`consent_is_unambiguous`, `easy_consent_withdrawal`), output "unknown" when the policy does not describe the mechanism rather than guessing "true".
- Include a short verbatim `evidence_quote` copied directly from the Privacy Policy text (or empty string if absent) alongside `justification` inside each JSON object.
- Emit ONLY the JSON array with no surrounding markdown commentary."""


# ---------------------------------------------------------------------------
# Hashing & IO utilities
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_div(num: float, den: float) -> Optional[float]:
    return (num / den) if den else None


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    """Two-sided Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (None, None)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def confusion_metrics(tp: int, tn: int, fp: int, fn: int) -> Dict[str, Any]:
    """Compute binary classification metrics with mathematically clean None on undefined denominators."""
    n = tp + tn + fp + fn
    pos = tp + fn
    neg = tn + fp
    acc = _safe_div(tp + tn, n)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, pos)
    spec = _safe_div(tn, neg)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    bal_acc = ((rec + spec) / 2.0) if (rec is not None and spec is not None) else None
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / mcc_den) if mcc_den > 0 else None
    acc_ci = wilson_ci(tp + tn, n)
    prec_ci = wilson_ci(tp, tp + fp)
    rec_ci = wilson_ci(tp, pos)
    return {
        "n": n,
        "pos": pos,
        "neg": neg,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "accuracy_ci95": list(acc_ci),
        "precision": prec,
        "precision_ci95": list(prec_ci),
        "recall": rec,
        "recall_ci95": list(rec_ci),
        "specificity": spec,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "is_constant": (pos == 0 or neg == 0),
    }


def _summarize_attribute_table(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-attribute confusion counts into overall, dummy, and non-constant summaries."""
    tot_tp = sum(int(r["tp"]) for r in rows)
    tot_tn = sum(int(r["tn"]) for r in rows)
    tot_fp = sum(int(r["fp"]) for r in rows)
    tot_fn = sum(int(r["fn"]) for r in rows)
    tot_n = tot_tp + tot_tn + tot_fp + tot_fn

    overall = confusion_metrics(tot_tp, tot_tn, tot_fp, tot_fn)
    overall["micro_f1"] = overall["f1"]

    per_attr: List[Dict[str, Any]] = []
    dummy_correct_total = 0
    constant_count = 0
    constant_instances = 0
    nonconst_rows: List[Dict[str, Any]] = []

    for r in rows:
        name = str(r["attribute_name"])
        tp, tn, fp, fn = int(r["tp"]), int(r["tn"]), int(r["fp"]), int(r["fn"])
        m = confusion_metrics(tp, tn, fp, fn)
        maj_count = max(m["pos"], m["neg"])
        maj_acc = _safe_div(maj_count, m["n"])
        dummy_correct_total += maj_count
        delta_vs_dummy = (
            (m["accuracy"] - maj_acc) if (m["accuracy"] is not None and maj_acc is not None) else None
        )
        if m["is_constant"]:
            constant_count += 1
            constant_instances += m["n"]
            status_vs_dummy = "CONSTANT_ZERO_VARIANCE"
        elif delta_vs_dummy is None:
            status_vs_dummy = "UNDEFINED"
        elif delta_vs_dummy < -1e-12:
            status_vs_dummy = "BELOW_DUMMY"
        elif abs(delta_vs_dummy) <= 1e-12:
            status_vs_dummy = "TIED_DUMMY"
        else:
            status_vs_dummy = "ABOVE_DUMMY"

        entry = {
            "attribute_name": name,
            **m,
            "majority_class_label": "positive" if m["pos"] >= m["neg"] else "negative",
            "majority_dummy_correct": maj_count,
            "majority_dummy_accuracy": maj_acc,
            "delta_over_dummy": delta_vs_dummy,
            "status_vs_dummy": status_vs_dummy,
        }
        per_attr.append(entry)
        if not m["is_constant"]:
            nonconst_rows.append(entry)

    dummy_acc = _safe_div(dummy_correct_total, tot_n)
    overall_delta_dummy = (
        (overall["accuracy"] - dummy_acc)
        if (overall["accuracy"] is not None and dummy_acc is not None)
        else None
    )

    nc_tp = sum(r["tp"] for r in nonconst_rows)
    nc_tn = sum(r["tn"] for r in nonconst_rows)
    nc_fp = sum(r["fp"] for r in nonconst_rows)
    nc_fn = sum(r["fn"] for r in nonconst_rows)
    nc_n = nc_tp + nc_tn + nc_fp + nc_fn
    nc_dummy_correct = sum(r["majority_dummy_correct"] for r in nonconst_rows)
    nc_metrics = confusion_metrics(nc_tp, nc_tn, nc_fp, nc_fn)
    nc_metrics["micro_f1"] = nc_metrics["f1"]
    nc_dummy_acc = _safe_div(nc_dummy_correct, nc_n)
    nc_delta_dummy = (
        (nc_metrics["accuracy"] - nc_dummy_acc)
        if (nc_metrics["accuracy"] is not None and nc_dummy_acc is not None)
        else None
    )
    nc_f1_vals = [r["f1"] for r in nonconst_rows if r["f1"] is not None]
    nc_mcc_vals = [r["mcc"] for r in nonconst_rows if r["mcc"] is not None]

    return {
        "overall": overall,
        "majority_dummy_baseline": {
            "correct": dummy_correct_total,
            "total": tot_n,
            "accuracy": dummy_acc,
            "delta_over_dummy": overall_delta_dummy,
        },
        "variance_diagnostics": {
            "total_attributes": len(per_attr),
            "constant_attribute_count": constant_count,
            "constant_attribute_instances": constant_instances,
            "constant_instance_fraction": _safe_div(constant_instances, tot_n),
            "non_constant_attribute_count": len(nonconst_rows),
            "non_constant_attribute_instances": nc_n,
        },
        "non_constant_subset": {
            **nc_metrics,
            "attribute_count": len(nonconst_rows),
            "majority_dummy_correct": nc_dummy_correct,
            "majority_dummy_accuracy": nc_dummy_acc,
            "delta_over_dummy": nc_delta_dummy,
            "mean_f1": _safe_div(sum(nc_f1_vals), len(nc_f1_vals)) if nc_f1_vals else None,
            "mean_mcc_defined": _safe_div(sum(nc_mcc_vals), len(nc_mcc_vals)) if nc_mcc_vals else None,
            "mcc_defined_count": len(nc_mcc_vals),
        },
        "per_attribute": per_attr,
    }


def build_published_reference_summary() -> Dict[str, Any]:
    """Compute summary statistics strictly inside the isolated `reference_only` block."""
    stats = _summarize_attribute_table(PUBLISHED_APLIANCE_REF["per_attribute_confusion"])
    return {
        "citation": PUBLISHED_APLIANCE_REF["citation"],
        "system_name": PUBLISHED_APLIANCE_REF["system_name"],
        "is_measured_output": False,
        "n_policies": PUBLISHED_APLIANCE_REF["n_policies"],
        "n_attributes": PUBLISHED_APLIANCE_REF["n_attributes"],
        "notes": PUBLISHED_APLIANCE_REF["notes"],
        **stats,
    }


# ---------------------------------------------------------------------------
# Subcommand 1: export-schema
# ---------------------------------------------------------------------------

def deduplicate_base_attributes(raw_items: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Keep only unique `attribute_type == 'normal'` base attributes with exact descriptions."""
    seen: set[str] = set()
    kept: List[Dict[str, Any]] = []
    duplicate_names: List[str] = []
    all_duplicate_names: List[str] = []
    all_seen: set[str] = set()
    non_base_counts: Dict[str, int] = {}

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("attribute_name", "")).strip()
        atype = str(item.get("attribute_type", "")).strip()
        if name in all_seen:
            all_duplicate_names.append(name)
        else:
            all_seen.add(name)

        if atype != "normal":
            non_base_counts[atype or "missing"] = non_base_counts.get(atype or "missing", 0) + 1
            continue

        if name in seen:
            duplicate_names.append(name)
            continue

        seen.add(name)
        kept.append(
            {
                "attribute_name": name,
                "values": list(item.get("values", [])),
                "description": item.get("description", ""),
                "attribute_type": atype,
            }
        )

    audit = {
        "raw_item_count": len(raw_items),
        "base_attribute_count": len(kept),
        "duplicate_base_removed": duplicate_names,
        "duplicate_entries_in_source": all_duplicate_names,
        "non_base_excluded_by_type": non_base_counts,
    }
    return kept, audit


def cmd_export_schema(args: argparse.Namespace) -> int:
    source_path = Path(args.source)
    if not source_path.is_file():
        raise FileNotFoundError(f"APLiance source attribute JSON not found: {source_path}")
    raw_items = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected JSON array in {source_path}, got {type(raw_items).__name__}")

    base_attrs, audit = deduplicate_base_attributes(raw_items)
    if len(base_attrs) != 16 and not args.allow_non_16:
        raise ValueError(
            f"Expected 16 deduplicated base attributes, got {len(base_attrs)}. "
            "Pass --allow-non-16 to override."
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_name": "APLiance 16 Base Attributes (DPDP Act 2023)",
        "reference": "Dhakar, Sinha & Sural (2026), arXiv:2604.10832v1",
        "exported_at": _utc_now(),
        "source_path": str(source_path.resolve()),
        "source_sha256": sha256_file(source_path),
        "audit": audit,
        "attributes": base_attrs,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Exported {len(base_attrs)} unique base attributes -> {out_path}")
    if audit["duplicate_entries_in_source"]:
        print(f"Source duplicates noted: {audit['duplicate_entries_in_source']}")
    return 0


# ---------------------------------------------------------------------------
# Prompting & JSON array extraction
# ---------------------------------------------------------------------------

def load_schema_attributes(schema_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("attributes"), list):
        return data["attributes"]
    if isinstance(data, list):
        base_attrs, _ = deduplicate_base_attributes(data)
        return base_attrs
    raise ValueError(f"Unsupported schema JSON format in {schema_path}")


def build_prompt(policy_text: str, attributes: Sequence[Dict[str, Any]], mode: str = "apliance_zeroshot") -> str:
    """Build either strict Appendix 0.A.1 zero-shot prompt or Ssense DPDP-grounded ablation prompt."""
    slim_attrs = [
        {
            "attribute_name": a["attribute_name"],
            "values": a.get("values", []),
            "description": a.get("description", ""),
        }
        for a in attributes
    ]
    attr_json = json.dumps(slim_attrs, indent=2, ensure_ascii=False)
    prompt = APLIANCE_APPENDIX_0A1_TEMPLATE.format(
        policy_text=policy_text,
        attribute_json=attr_json,
    )
    if mode == "ssense_grounded":
        prompt += SSENSE_GROUNDING_ADDENDUM
    elif mode != "apliance_zeroshot":
        raise ValueError(f"Unsupported mode: {mode}")
    return prompt


def _strip_trailing_commas_outside_strings(text: str) -> str:
    """Remove trailing commas before '}' or ']' strictly outside JSON string literals."""
    out: List[str] = []
    in_str = False
    esc = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if esc:
            out.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            esc = True
            i += 1
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            i += 1
            continue
        if not in_str and ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_json_array(text: str) -> Optional[List[Dict[str, Any]]]:
    """Quote- and escape-aware extraction of the first valid balanced JSON array from model output."""
    if not text or not text.strip():
        return None
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()

    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except ValueError:
        pass

    start = -1
    depth = 0
    in_str = False
    esc = False
    for idx, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "[":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0 and start != -1:
                    cand = s[start : idx + 1]
                    try:
                        parsed = json.loads(cand)
                        if isinstance(parsed, list):
                            return [x for x in parsed if isinstance(x, dict)]
                    except ValueError:
                        # Remove trailing commas strictly outside strings
                        cleaned = _strip_trailing_commas_outside_strings(cand)
                        try:
                            parsed = json.loads(cleaned)
                            if isinstance(parsed, list):
                                return [x for x in parsed if isinstance(x, dict)]
                        except ValueError:
                            # Keep scanning for a subsequent valid balanced array
                            start = -1
                            continue
                elif depth < 0:
                    depth = 0
                    start = -1
    return None


def parse_predictions_map(
    raw_output: str,
    valid_attrs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, str], bool, List[str]]:
    """Parse model output into `{attribute_name: inferred_value}` plus parse status and errors."""
    arr = extract_json_array(raw_output)
    if arr is None:
        return {}, False, ["json_array_extract_failed"]

    allowed_values: Dict[str, set[str]] = {}
    if valid_attrs:
        for a in valid_attrs:
            allowed_values[a["attribute_name"]] = {str(v).strip().lower() for v in a.get("values", [])}

    out: Dict[str, str] = {}
    errors: List[str] = []
    for item in arr:
        name = str(item.get("attribute_name", "")).strip()
        val = item.get("inferred_value", item.get("value", ""))
        if not name:
            errors.append("missing_attribute_name")
            continue
        if isinstance(val, bool):
            val_str = "true" if val else "false"
        else:
            val_str = str(val).strip().lower()
        if allowed_values:
            if name not in allowed_values:
                errors.append(f"unknown_attribute:{name}")
                continue
            if val_str not in allowed_values[name]:
                errors.append(f"invalid_value:{name}={val_str}")
                continue
        out[name] = val_str
    return out, True, errors


# ---------------------------------------------------------------------------
# Backends for `run` subcommand (lazy imports keep CPU-only scoring clean)
# ---------------------------------------------------------------------------

def _run_local_hf(args: argparse.Namespace, policies: List[Path], attrs: List[Dict[str, Any]], done: set[str], out_path: Path) -> Dict[str, Any]:
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    load_kwargs: Dict[str, Any] = {}
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig  # type: ignore
        load_kwargs["device_map"] = {"": 0}
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        )
    elif args.quant == "8bit":
        from transformers import BitsAndBytesConfig  # type: ignore
        load_kwargs["device_map"] = {"": 0}
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["device_map"] = "auto"
        load_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        if args.gpu_memory and args.cpu_memory:
            load_kwargs["max_memory"] = {0: args.gpu_memory, "cpu": args.cpu_memory}

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)

    adapter_sha = None
    if args.adapter:
        from peft import PeftModel  # type: ignore
        adapter_path = Path(args.adapter)
        model = PeftModel.from_pretrained(model, str(adapter_path))
        if args.merge_adapter:
            model = model.merge_and_unload()
        safetensors_path = adapter_path / "adapter_model.safetensors"
        if safetensors_path.is_file():
            adapter_sha = sha256_file(safetensors_path)
    model.eval()

    device = next(model.parameters()).device
    with open(out_path, "a", encoding="utf-8") as fout:
        for p in policies:
            if p.name in done:
                continue
            policy_text = p.read_text(encoding="utf-8", errors="replace")[: args.max_chars]
            prompt = build_prompt(policy_text, attrs, mode=args.mode)
            messages = [{"role": "user", "content": prompt}]
            if hasattr(tokenizer, "apply_chat_template"):
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                rendered = prompt
            enc = tokenizer(rendered, return_tensors="pt", truncation=True, max_length=args.max_length)
            prompt_tokens = int(enc["input_ids"].shape[1])
            enc = {k: v.to(device) for k, v in enc.items()}

            t0 = time.perf_counter()
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0.0,
            }
            if args.temperature > 0.0:
                gen_kwargs["temperature"] = args.temperature
            with torch.inference_mode():
                out_ids = model.generate(**enc, **gen_kwargs)
            elapsed = round(time.perf_counter() - t0, 3)

            gen_only = out_ids[0][prompt_tokens:]
            new_tokens = int(gen_only.shape[0])
            raw = tokenizer.decode(gen_only, skip_special_tokens=True)
            parsed, parse_ok, parse_errors = parse_predictions_map(raw, attrs)
            rec = {
                "policy": p.name,
                "mode": args.mode,
                "backend": "local_hf",
                "model": args.model,
                "adapter": args.adapter,
                "quant": args.quant,
                "raw": raw,
                "parsed_attributes": parsed,
                "parse_ok": parse_ok,
                "parse_errors": parse_errors,
                "seconds": elapsed,
                "prompt_tokens": prompt_tokens,
                "new_tokens": new_tokens,
                "truncated": new_tokens >= args.max_new_tokens,
                "prompt_truncated": prompt_tokens >= args.max_length,
                "error": None,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{p.name}] ok={parse_ok} attrs={len(parsed)}/{len(attrs)} {elapsed:.2f}s")

    return {
        "torch": getattr(torch, "__version__", None),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "adapter_sha": adapter_sha,
    }


def _run_openai_compat(args: argparse.Namespace, policies: List[Path], attrs: List[Dict[str, Any]], done: set[str], out_path: Path) -> Dict[str, Any]:
    import urllib.error
    import urllib.request

    base_url = args.base_url.rstrip("/")
    endpoint = f"{base_url}/chat/completions"
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    max_retries = 4
    with open(out_path, "a", encoding="utf-8") as fout:
        for p in policies:
            if p.name in done:
                continue
            policy_text = p.read_text(encoding="utf-8", errors="replace")[: args.max_chars]
            prompt = build_prompt(policy_text, attrs, mode=args.mode)
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": args.temperature,
                "max_tokens": args.max_new_tokens,
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            t0 = time.perf_counter()
            err = None
            raw = ""
            prompt_tokens = 0
            new_tokens = 0
            truncated = False
            for attempt in range(max_retries):
                try:
                    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    choice = (data.get("choices") or [{}])[0]
                    raw = str((choice.get("message") or {}).get("content") or "")
                    truncated = choice.get("finish_reason") == "length"
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    new_tokens = int(usage.get("completion_tokens") or 0)
                    err = None
                    break
                except urllib.error.HTTPError as exc:  # pragma: no cover - network path
                    err = f"HTTPError {exc.code}: {exc.reason}"
                    is_transient = exc.code == 429 or 500 <= exc.code < 600
                    if not is_transient or attempt + 1 >= max_retries:
                        break
                    time.sleep(min(30, 2 ** (attempt + 1)))
                except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:  # pragma: no cover - network path
                    err = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 >= max_retries:
                        break
                    time.sleep(min(30, 2 ** (attempt + 1)))
                except Exception as exc:  # pragma: no cover - non-retryable error
                    err = f"{type(exc).__name__}: {exc}"
                    break
            elapsed = round(time.perf_counter() - t0, 3)
            parsed, parse_ok, parse_errors = parse_predictions_map(raw, attrs) if not err else ({}, False, [err])
            rec = {
                "policy": p.name,
                "mode": args.mode,
                "backend": "openai_compat",
                "model": args.model,
                "adapter": None,
                "quant": "none",
                "raw": raw,
                "parsed_attributes": parsed,
                "parse_ok": parse_ok,
                "parse_errors": parse_errors,
                "seconds": elapsed,
                "prompt_tokens": prompt_tokens,
                "new_tokens": new_tokens,
                "truncated": truncated,
                "prompt_truncated": False,
                "error": err,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"[{p.name}] ok={parse_ok} attrs={len(parsed)}/{len(attrs)} {elapsed:.2f}s err={err}")

    return {"endpoint": endpoint, "api_key_env": args.api_key_env}


def cmd_run(args: argparse.Namespace) -> int:
    schema_path = Path(args.schema)
    attrs = load_schema_attributes(schema_path)
    policies_dir = Path(args.policies_dir)
    if not policies_dir.is_dir():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")
    policies = sorted(p for p in policies_dir.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".md"})
    if args.limit is not None:
        policies = policies[: args.limit]
    if not policies:
        raise ValueError(f"No .txt/.md policy files found in {policies_dir}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path.with_suffix(".manifest.json")

    expected_config = {
        "backend": args.backend,
        "mode": args.mode,
        "model": args.model,
        "adapter": args.adapter,
        "quant": args.quant,
        "max_chars": args.max_chars,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "schema_sha256": sha256_file(schema_path),
        "policies": {p.name: sha256_file(p) for p in policies},
    }
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = [
            k for k, v in expected_config.items() if existing_manifest.get(k) != v
        ]
        if mismatches:
            raise ValueError(
                f"Manifest mismatch with {manifest_path} on key(s) {mismatches}; "
                "use a new --output path to avoid mixing runs."
            )
    manifest = {
        "created_at": _utc_now(),
        **expected_config,
        "output_sha256": sha256_file(out_path) if out_path.is_file() else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    done: set[str] = set()
    if args.resume and out_path.is_file():
        raw_lines = [ln for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, line in enumerate(raw_lines):
            try:
                obj = json.loads(line)
                if obj.get("policy") and not obj.get("error"):
                    done.add(str(obj["policy"]))
            except ValueError as exc:
                if idx == len(raw_lines) - 1:
                    print(
                        f"WARNING: ignoring torn final JSONL line in {out_path} ({exc})",
                        file=sys.stderr,
                    )
                else:
                    raise ValueError(f"Corrupt JSONL line {idx + 1} in {out_path}: {exc}") from exc

    if args.backend == "local_hf":
        backend_meta = _run_local_hf(args, policies, attrs, done, out_path)
    else:
        backend_meta = _run_openai_compat(args, policies, attrs, done, out_path)

    manifest.update(backend_meta)
    manifest["output_sha256"] = sha256_file(out_path) if out_path.is_file() else None
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest -> {manifest_path}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: score
# ---------------------------------------------------------------------------

def _normalize_label(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip().lower()
    if s in {"1", "yes", "compliant", "present"}:
        return "true"
    if s in {"0", "no", "non_compliant", "non-compliant", "absent"}:
        return "false"
    return s


def _load_gold_labels(gold_path: Path) -> Dict[str, Dict[str, str]]:
    """Load gold labels formatted as `{policy: {attr: val}}` or list of `{policy, attribute, value}` rows."""
    raw = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {
            str(pid): {str(k): _normalize_label(v) for k, v in attrs.items()}
            for pid, attrs in raw.items()
            if isinstance(attrs, dict)
        }
    if isinstance(raw, list):
        grouped: Dict[str, Dict[str, str]] = {}
        for row in raw:
            if not isinstance(row, dict):
                continue
            pid = str(row.get("policy") or row.get("policy_id") or "").strip()
            attr = str(row.get("attribute_name") or row.get("attribute") or "").strip()
            val = row.get("gold_value", row.get("label", row.get("value")))
            if pid and attr and val is not None:
                grouped.setdefault(pid, {})[attr] = _normalize_label(val)
        return grouped
    raise ValueError(f"Unsupported gold label format in {gold_path}")


def _to_binary_pair(
    gold_val: str,
    pred_val: str,
    attr_name: str,
    unknown_as: str,
) -> Optional[Tuple[int, int]]:
    """Map (gold_val, pred_val) to (y_true, y_pred) binary pair.

    For `purpose_of_processing`, exact label match (or non-empty specified purpose
    when gold is `true`/`false`) is evaluated cleanly. For binary/tri-state attrs,
    `"unknown"` is handled according to `unknown_as` (`negative`, `positive`, or `exclude`).
    """
    g = _normalize_label(gold_val)
    p = _normalize_label(pred_val)

    if unknown_as == "exclude" and (g == "unknown" or p == "unknown"):
        return None

    def _map_bool(v: str) -> int:
        if v == "true":
            return 1
        if v == "false":
            return 0
        if v == "unknown":
            return 1 if unknown_as == "positive" else 0
        # Multi-value attributes (e.g., purpose_of_processing): treat explicit valid value as positive
        if attr_name == "purpose_of_processing":
            return 1 if (v and v not in {"none", "null", "missing"}) else 0
        return 0

    if attr_name == "purpose_of_processing" and g not in {"true", "false"}:
        # Match multi-value purpose strictly: positive if gold has a purpose, TP only if exact match
        return (1, 1 if p == g else 0)

    return (_map_bool(g), _map_bool(p))


def score_predictions(
    pred_records: Sequence[Dict[str, Any]],
    gold_map: Dict[str, Dict[str, str]],
    attr_names: Sequence[str],
    unknown_as: str = "negative",
) -> Dict[str, Any]:
    """Score per-policy attribute predictions strictly against gold labels."""
    by_policy: Dict[str, Dict[str, Any]] = {}
    duplicate_policies: List[str] = []
    for r in pred_records:
        if not isinstance(r, dict) or not r.get("policy"):
            continue
        pid = str(r["policy"])
        if pid in by_policy:
            duplicate_policies.append(pid)
        by_policy[pid] = r
    if duplicate_policies:
        print(
            f"WARNING: {len(duplicate_policies)} duplicate policy row(s) detected in predictions "
            f"(last row retained): {sorted(set(duplicate_policies))[:10]}",
            file=sys.stderr,
        )
    common_policies = sorted(set(by_policy.keys()) & set(gold_map.keys()))
    if not common_policies:
        raise ValueError("No overlapping policies between predictions and gold labels.")

    counts: Dict[str, Dict[str, int]] = {
        a: {"tp": 0, "tn": 0, "fp": 0, "fn": 0} for a in attr_names
    }
    missing_preds = 0
    excluded_unknown = 0
    parse_ok_count = 0
    latencies: List[float] = []
    truncated_count = 0

    for pid in common_policies:
        rec = by_policy[pid]
        if rec.get("parse_ok"):
            parse_ok_count += 1
        if isinstance(rec.get("seconds"), (int, float)):
            latencies.append(float(rec["seconds"]))
        if rec.get("truncated"):
            truncated_count += 1
        pred_attrs = rec.get("parsed_attributes")
        if not isinstance(pred_attrs, dict):
            pred_attrs, _, _ = parse_predictions_map(str(rec.get("raw") or ""))
        gold_attrs = gold_map[pid]

        for a in attr_names:
            if a not in gold_attrs:
                continue
            g_val = gold_attrs[a]
            if a not in pred_attrs:
                missing_preds += 1
                p_val = "unknown"
            else:
                p_val = str(pred_attrs[a])
            pair = _to_binary_pair(g_val, p_val, a, unknown_as=unknown_as)
            if pair is None:
                excluded_unknown += 1
                continue
            yt, yp = pair
            if yt == 1 and yp == 1:
                counts[a]["tp"] += 1
            elif yt == 0 and yp == 0:
                counts[a]["tn"] += 1
            elif yt == 0 and yp == 1:
                counts[a]["fp"] += 1
            else:
                counts[a]["fn"] += 1

    table_rows = [{"attribute_name": a, **counts[a]} for a in attr_names]
    measured = _summarize_attribute_table(table_rows)

    latency_summary = None
    if latencies:
        s_lat = sorted(latencies)
        n_lat = len(s_lat)
        mid = n_lat // 2
        median_lat = s_lat[mid] if n_lat % 2 == 1 else (s_lat[mid - 1] + s_lat[mid]) / 2.0
        p95_idx = min(n_lat - 1, max(0, int(math.ceil(0.95 * n_lat)) - 1))
        latency_summary = {
            "n": n_lat,
            "min_s": round(s_lat[0], 3),
            "median_s": round(median_lat, 3),
            "mean_s": round(sum(s_lat) / n_lat, 3),
            "p95_s": round(s_lat[p95_idx], 3),
            "max_s": round(s_lat[-1], 3),
            "total_s": round(sum(s_lat), 3),
        }

    return {
        "provenance": "computed_from_real_inference_log",
        "is_measured_output": True,
        "scored_at": _utc_now(),
        "n_policies_scored": len(common_policies),
        "duplicate_policy_rows": len(duplicate_policies),
        "duplicate_policies": sorted(set(duplicate_policies)),
        "unknown_as": unknown_as,
        "missing_attribute_predictions": missing_preds,
        "excluded_unknown_instances": excluded_unknown,
        "parse_ok_policies": parse_ok_count,
        "truncated_policies": truncated_count,
        "latency": latency_summary,
        "measured": measured,
        "reference_only": build_published_reference_summary(),
    }


def _fmt_opt(val: Optional[float], digits: int = 3) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def render_score_markdown(report: Dict[str, Any]) -> str:
    m = report["measured"]
    ov = m["overall"]
    dum = m["majority_dummy_baseline"]
    vd = m["variance_diagnostics"]
    nc = m["non_constant_subset"]
    ref = report["reference_only"]

    lines = [
        "# APLiance 16-Attribute Parity Evaluation",
        "",
        f"- **Policies scored:** {report['n_policies_scored']} | **Unknown handling:** `{report['unknown_as']}`",
        f"- **Parse OK:** {report['parse_ok_policies']}/{report['n_policies_scored']} | **Missing attrs:** {report['missing_attribute_predictions']}",
        "",
        "## Overall Measured Metrics",
        "",
        "| Scope | n | Acc | Maj Dummy Acc | Delta vs Dummy | P | R | Micro-F1 | BalAcc | MCC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| All 16 attrs | {ov['n']} | {_fmt_opt(ov['accuracy'])} | {_fmt_opt(dum['accuracy'])} | "
            f"{_fmt_opt(dum['delta_over_dummy'])} | {_fmt_opt(ov['precision'])} | {_fmt_opt(ov['recall'])} | "
            f"{_fmt_opt(ov['micro_f1'])} | {_fmt_opt(ov['balanced_accuracy'])} | {_fmt_opt(ov['mcc'])} |"
        ),
        (
            f"| Non-constant ({vd['non_constant_attribute_count']} attrs) | {nc['n']} | {_fmt_opt(nc['accuracy'])} | "
            f"{_fmt_opt(nc['majority_dummy_accuracy'])} | {_fmt_opt(nc['delta_over_dummy'])} | "
            f"{_fmt_opt(nc['precision'])} | {_fmt_opt(nc['recall'])} | {_fmt_opt(nc['micro_f1'])} | "
            f"{_fmt_opt(nc['balanced_accuracy'])} | {_fmt_opt(nc['mcc'])} |"
        ),
        "",
        f"Constant (zero-variance) attributes: **{vd['constant_attribute_count']}/{vd['total_attributes']}** "
        f"({vd['constant_attribute_instances']}/{ov['n']} instances).",
        "",
        "## Per-Attribute Breakdown (Measured)",
        "",
        "| Attribute | Pos | Neg | Acc [95% CI] | Dummy Acc | Delta | P | R | F1 | MCC | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in m["per_attribute"]:
        lo, hi = r["accuracy_ci95"]
        acc_str = f"{_fmt_opt(r['accuracy'])} [{_fmt_opt(lo)}, {_fmt_opt(hi)}]"
        lines.append(
            f"| `{r['attribute_name']}` | {r['pos']} | {r['neg']} | {acc_str} | "
            f"{_fmt_opt(r['majority_dummy_accuracy'])} | {_fmt_opt(r['delta_over_dummy'])} | "
            f"{_fmt_opt(r['precision'])} | {_fmt_opt(r['recall'])} | {_fmt_opt(r['f1'])} | "
            f"{_fmt_opt(r['mcc'])} | {r['status_vs_dummy']} |"
        )

    ref_ov = ref["overall"]
    ref_dum = ref["majority_dummy_baseline"]
    ref_vd = ref["variance_diagnostics"]
    lines.extend([
        "",
        "## Published Reference Only (NOT Measured Output)",
        "",
        f"> Source: **{ref['citation']}** — {ref['system_name']}. Different corpus/model; included for context only.",
        "",
        (
            f"- Reported 400 instances: Acc `{_fmt_opt(ref_ov['accuracy'], 4)}` "
            f"(TP={ref_ov['tp']}, TN={ref_ov['tn']}, FP={ref_ov['fp']}, FN={ref_ov['fn']}), "
            f"P `{_fmt_opt(ref_ov['precision'], 4)}`, R `{_fmt_opt(ref_ov['recall'], 4)}`, "
            f"Micro-F1 `{_fmt_opt(ref_ov['micro_f1'], 4)}`, MCC `{_fmt_opt(ref_ov['mcc'], 4)}`."
        ),
        (
            f"- Majority-class dummy baseline: `{ref_dum['correct']}/{ref_dum['total']}` = "
            f"`{_fmt_opt(ref_dum['accuracy'], 4)}` (delta = `{_fmt_opt(ref_dum['delta_over_dummy'], 4)}`)."
        ),
        (
            f"- Zero-variance constant attributes: **{ref_vd['constant_attribute_count']}/{ref_vd['total_attributes']}** "
            f"({ref_vd['constant_attribute_instances']}/{ref_ov['n']} instances)."
        ),
    ])
    return "\n".join(lines) + "\n"


def cmd_score(args: argparse.Namespace) -> int:
    pred_path = Path(args.pred)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction JSONL not found: {pred_path}")
    pred_records = [
        json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    gold_map = _load_gold_labels(Path(args.gold))

    if args.schema:
        attrs = load_schema_attributes(Path(args.schema))
        attr_names = [a["attribute_name"] for a in attrs]
    else:
        attr_names = sorted({k for v in gold_map.values() for k in v.keys()})

    report = score_predictions(pred_records, gold_map, attr_names, unknown_as=args.unknown_as)
    report["pred_path"] = str(pred_path.resolve())
    report["gold_path"] = str(Path(args.gold).resolve())
    if pred_path.is_file():
        report["pred_sha256"] = sha256_file(pred_path)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON score report -> {out_path}")

    md = render_score_markdown(report)
    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown score report -> {md_path}")
    else:
        print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fair, reproducible APLiance 16-attribute parity runner and scorer."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-schema", help="Export deduplicated 16 base attributes JSON.")
    p_exp.add_argument("--source", required=True, help="Path to APLiance raw 31-item attribute JSON.")
    p_exp.add_argument("--output", default=str(DEFAULT_SCHEMA_OUT), help="Output path for 16-attr JSON.")
    p_exp.add_argument("--allow-non-16", action="store_true", help="Allow exporting a count other than 16.")
    p_exp.set_defaults(func=cmd_export_schema)

    p_run = sub.add_parser("run", help="Run APLiance 16-attribute inference (resume-safe JSONL).")
    p_run.add_argument("--backend", choices=["local_hf", "openai_compat"], required=True)
    p_run.add_argument("--model", required=True, help="HF model path/id or OpenAI-compat model name.")
    p_run.add_argument("--adapter", default=None, help="Optional LoRA adapter dir (local_hf only).")
    p_run.add_argument("--merge-adapter", action="store_true", help="Merge LoRA weights before decoding.")
    p_run.add_argument("--quant", choices=["none", "4bit", "8bit"], default="4bit")
    p_run.add_argument("--gpu-memory", default=None, help="Optional max GPU memory e.g. 9GiB.")
    p_run.add_argument("--cpu-memory", default=None, help="Optional max CPU memory e.g. 24GiB.")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compat base URL.")
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key.")
    p_run.add_argument("--timeout", type=int, default=180, help="HTTP timeout in seconds.")
    p_run.add_argument("--mode", choices=["apliance_zeroshot", "ssense_grounded"], default="apliance_zeroshot")
    p_run.add_argument("--schema", default=str(DEFAULT_SCHEMA_OUT))
    p_run.add_argument("--policies-dir", required=True)
    p_run.add_argument("--output", required=True, help="Streaming JSONL output path.")
    p_run.add_argument("--max-chars", type=int, default=32000)
    p_run.add_argument("--max-length", type=int, default=8192)
    p_run.add_argument("--max-new-tokens", type=int, default=2048)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--no-resume", dest="resume", action="store_false")
    p_run.set_defaults(resume=True, func=cmd_run)

    p_score = sub.add_parser("score", help="Score prediction JSONL against gold attribute labels.")
    p_score.add_argument("--pred", required=True, help="Prediction JSONL written by `run`.")
    p_score.add_argument("--gold", required=True, help="Gold labels JSON ({policy: {attr: val}} or list).")
    p_score.add_argument("--schema", default=None, help="Optional 16-attr schema JSON to lock attribute order.")
    p_score.add_argument("--unknown-as", choices=["negative", "positive", "exclude"], default="negative")
    p_score.add_argument("--output", default=None, help="Optional output JSON report path.")
    p_score.add_argument("--markdown", default=None, help="Optional output Markdown report path.")
    p_score.set_defaults(func=cmd_score)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
