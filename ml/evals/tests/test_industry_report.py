#!/usr/bin/env python3
"""Unit tests for eval_apliance_parity.py and generate_industry_benchmark_report.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
APLIANCE_SCRIPT = REPO_ROOT / "scripts" / "eval_apliance_parity.py"
REPORT_SCRIPT = REPO_ROOT / "scripts" / "generate_industry_benchmark_report.py"
REF_ATTRS_PATH = Path(
    r"C:\Users\anubh\.gemini\antigravity\brain\319c87c3-1a34-48f4-9978-e0adbd3fe833\scratch\apliance_attrs.json"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ap = _load_module("eval_apliance_parity_testmod", APLIANCE_SCRIPT)
gr = _load_module("generate_industry_benchmark_report_testmod", REPORT_SCRIPT)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestEvalAplianceParity(unittest.TestCase):
    def test_schema_deduplication_synthetic(self):
        raw = [
            {"attribute_name": "a1", "values": ["true", "false"], "description": "Desc 1", "attribute_type": "normal"},
            {"attribute_name": "a1", "values": ["true", "false"], "description": "Dup 1", "attribute_type": "normal"},
            {"attribute_name": "a2", "values": ["true", "false", "unknown"], "description": "Desc 2", "attribute_type": "normal"},
            {"attribute_name": "dep1", "values": ["true", "false"], "description": "", "attribute_type": "dependent"},
            {"attribute_name": "dep1", "values": ["true", "false"], "description": "", "attribute_type": "dependent"},
            {"attribute_name": "unk1", "values": ["true", "false"], "description": "", "attribute_type": "unknown"},
        ]
        base, audit = ap.deduplicate_base_attributes(raw)
        self.assertEqual(len(base), 2)
        self.assertEqual([b["attribute_name"] for b in base], ["a1", "a2"])
        self.assertEqual(base[0]["description"], "Desc 1")
        self.assertEqual(audit["duplicate_base_removed"], ["a1"])
        self.assertIn("dep1", audit["duplicate_entries_in_source"])
        self.assertEqual(audit["non_base_excluded_by_type"], {"dependent": 2, "unknown": 1})

    @unittest.skipUnless(REF_ATTRS_PATH.is_file(), "APLiance reference JSON not present on this machine")
    def test_export_schema_from_reference_16_attrs(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "apliance_16_base_attributes.json"
            rc = ap.main(["export-schema", "--source", str(REF_ATTRS_PATH), "--output", str(out_path)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["attributes"]), 16)
            names = [a["attribute_name"] for a in payload["attributes"]]
            self.assertEqual(len(set(names)), 16)
            self.assertTrue(all(a["attribute_type"] == "normal" for a in payload["attributes"]))
            self.assertTrue(all(a["description"].strip() for a in payload["attributes"]))
            self.assertIn("option_for_consent_withdrawal", payload["audit"]["duplicate_entries_in_source"])
            self.assertNotIn("option_for_consent_withdrawal", names)

    def test_published_reference_math_and_isolation(self):
        ref = ap.build_published_reference_summary()
        self.assertFalse(ref["is_measured_output"])
        self.assertIn("arXiv:2604.10832v1 Appendix Table 5", ref["citation"])
        ov = ref["overall"]
        self.assertEqual((ov["tp"], ov["tn"], ov["fp"], ov["fn"]), (272, 106, 11, 11))
        self.assertAlmostEqual(ov["accuracy"], 378 / 400, places=6)
        self.assertAlmostEqual(ov["precision"], 272 / 283, places=6)
        self.assertAlmostEqual(ov["recall"], 272 / 283, places=6)
        self.assertEqual(ref["variance_diagnostics"]["constant_attribute_count"], 9)
        self.assertEqual(ref["variance_diagnostics"]["non_constant_attribute_count"], 7)
        self.assertEqual(ref["majority_dummy_baseline"]["correct"], 376)
        self.assertAlmostEqual(ref["majority_dummy_baseline"]["accuracy"], 376 / 400, places=6)
        self.assertAlmostEqual(ref["majority_dummy_baseline"]["delta_over_dummy"], 2 / 400, places=6)
        self.assertEqual(ref["non_constant_subset"]["n"], 175)

    def test_zero_variance_and_edge_cases(self):
        # All positive gold, all predicted positive -> zero variance => MCC is None
        m = ap.confusion_metrics(tp=10, tn=0, fp=0, fn=0)
        self.assertTrue(m["is_constant"])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["f1"], 1.0)
        self.assertIsNone(m["mcc"])
        self.assertIsNone(m["balanced_accuracy"])

        # All negative gold, all predicted negative -> F1 is None, MCC is None
        m_neg = ap.confusion_metrics(tp=0, tn=10, fp=0, fn=0)
        self.assertTrue(m_neg["is_constant"])
        self.assertIsNone(m_neg["precision"])
        self.assertIsNone(m_neg["recall"])
        self.assertIsNone(m_neg["f1"])
        self.assertIsNone(m_neg["mcc"])

        # Empty confusion matrix
        m_empty = ap.confusion_metrics(tp=0, tn=0, fp=0, fn=0)
        self.assertIsNone(m_empty["accuracy"])
        self.assertEqual(ap.wilson_ci(0, 0), (None, None))

        # Dummy baseline & delta math when beating vs losing to dummy
        rows = [
            {"attribute_name": "always_true", "tp": 4, "tn": 0, "fp": 0, "fn": 0},
            {"attribute_name": "hard_attr", "tp": 1, "tn": 2, "fp": 1, "fn": 0},  # pos=1, neg=3 -> maj=3/4=0.75, acc=3/4=0.75 (tied)
            {"attribute_name": "bad_attr", "tp": 0, "tn": 1, "fp": 2, "fn": 1},   # pos=1, neg=3 -> maj=0.75, acc=0.25 (below by -0.50)
        ]
        summary = ap._summarize_attribute_table(rows)
        self.assertEqual(summary["variance_diagnostics"]["constant_attribute_count"], 1)
        self.assertEqual(summary["variance_diagnostics"]["non_constant_attribute_count"], 2)
        self.assertEqual(summary["majority_dummy_baseline"]["correct"], 10)
        self.assertEqual(summary["majority_dummy_baseline"]["total"], 12)
        by_name = {r["attribute_name"]: r for r in summary["per_attribute"]}
        self.assertEqual(by_name["always_true"]["status_vs_dummy"], "CONSTANT_ZERO_VARIANCE")
        self.assertEqual(by_name["hard_attr"]["status_vs_dummy"], "TIED_DUMMY")
        self.assertEqual(by_name["bad_attr"]["status_vs_dummy"], "BELOW_DUMMY")
        self.assertAlmostEqual(by_name["bad_attr"]["delta_over_dummy"], -0.5, places=6)

    def test_prompt_builders_and_end_to_end_score(self):
        attrs = [
            {"attribute_name": "lawful_purpose", "values": ["true", "false"], "description": "Check lawful"},
            {"attribute_name": "consent_is_unambiguous", "values": ["true", "false", "unknown"], "description": "Check opt-in"},
            {"attribute_name": "purpose_of_processing", "values": ["specified_purpose", "state_benefits"], "description": "Check purpose"},
        ]
        p_zero = ap.build_prompt("Sample policy text.", attrs, mode="apliance_zeroshot")
        self.assertIn("Attribute-Based Access Control (ABAC)", p_zero)
        self.assertIn("Sample policy text.", p_zero)
        self.assertNotIn("Doctrine of Affirmative Duty", p_zero)

        p_ground = ap.build_prompt("Sample policy text.", attrs, mode="ssense_grounded")
        self.assertIn("Doctrine of Affirmative Duty", p_ground)
        self.assertIn("DPDP Rules 2025", p_ground)

        pred_records = [
            {
                "policy": "p1.txt",
                "parse_ok": True,
                "seconds": 2.5,
                "truncated": False,
                "raw": json.dumps([
                    {"attribute_name": "lawful_purpose", "inferred_value": "true", "justification": "ok"},
                    {"attribute_name": "consent_is_unambiguous", "inferred_value": "false", "justification": "implied"},
                    {"attribute_name": "purpose_of_processing", "inferred_value": "specified_purpose", "justification": "ok"},
                ]),
            },
            {
                "policy": "p2.txt",
                "parse_ok": True,
                "seconds": 3.5,
                "truncated": False,
                "raw": json.dumps([
                    {"attribute_name": "lawful_purpose", "inferred_value": "true", "justification": "ok"},
                    {"attribute_name": "consent_is_unambiguous", "inferred_value": "unknown", "justification": "silent"},
                    {"attribute_name": "purpose_of_processing", "inferred_value": "state_benefits", "justification": "mismatch"},
                ]),
            },
        ]
        gold_map = {
            "p1.txt": {"lawful_purpose": "true", "consent_is_unambiguous": "false", "purpose_of_processing": "specified_purpose"},
            "p2.txt": {"lawful_purpose": "true", "consent_is_unambiguous": "true", "purpose_of_processing": "specified_purpose"},
        }
        with tempfile.TemporaryDirectory() as td:
            pred_p = Path(td) / "preds.jsonl"
            gold_p = Path(td) / "gold.json"
            out_j = Path(td) / "score.json"
            out_m = Path(td) / "score.md"
            pred_p.write_text("\n".join(json.dumps(r) for r in pred_records) + "\n", encoding="utf-8")
            gold_p.write_text(json.dumps(gold_map), encoding="utf-8")

            rc = ap.main(["score", "--pred", str(pred_p), "--gold", str(gold_p), "--unknown-as", "negative", "--output", str(out_j), "--markdown", str(out_m)])
            self.assertEqual(rc, 0)
            scored = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertTrue(scored["is_measured_output"])
            self.assertFalse(scored["reference_only"]["is_measured_output"])
            # 6 total instances: lawful(2 TP), unambiguous(1 TN, 1 FN), purpose(1 TP, 1 FN)
            ov = scored["measured"]["overall"]
            self.assertEqual((ov["tp"], ov["tn"], ov["fp"], ov["fn"]), (3, 1, 0, 2))
            self.assertIn("Published Reference Only", out_m.read_text(encoding="utf-8"))

            # unknown_as=exclude drops p2's consent_is_unambiguous
            scored_ex = ap.score_predictions(pred_records, gold_map, list(gold_map["p1.txt"].keys()), unknown_as="exclude")
            self.assertEqual(scored_ex["excluded_unknown_instances"], 1)
            self.assertEqual(scored_ex["measured"]["overall"]["n"], 5)

            # Even-n median check: [2.5, 3.5] -> 3.0
            self.assertAlmostEqual(scored["latency"]["median_s"], 3.0, places=6)

    def test_extract_json_array_and_enum_validation(self):
        # Trailing comma inside string literal must be preserved; trailing comma outside removed;
        # invalid first balanced array must not stop scanning for a valid second array.
        noisy = (
            'Note [not json] then '
            '[{"attribute_name": "lawful_purpose", "inferred_value": "true", "justification": "foo, }",},]'
        )
        arr = ap.extract_json_array(noisy)
        self.assertIsNotNone(arr)
        self.assertEqual(arr[0]["justification"], "foo, }")

        # Invalid enum values must NOT be inserted into out
        attrs = [{"attribute_name": "lawful_purpose", "values": ["true", "false"], "description": "d"}]
        parsed, ok, errs = ap.parse_predictions_map(
            json.dumps([{"attribute_name": "lawful_purpose", "inferred_value": "maybe"}]),
            valid_attrs=attrs,
        )
        self.assertTrue(ok)
        self.assertEqual(parsed, {})
        self.assertTrue(any("invalid_value" in e for e in errs))

        # Duplicate policy rows flagged
        gold_map = {"p1.txt": {"lawful_purpose": "true"}}
        dup_preds = [
            {"policy": "p1.txt", "parse_ok": True, "seconds": 1.0, "parsed_attributes": {"lawful_purpose": "false"}},
            {"policy": "p1.txt", "parse_ok": True, "seconds": 3.0, "parsed_attributes": {"lawful_purpose": "true"}},
        ]
        with tempfile.TemporaryDirectory():
            rep = ap.score_predictions(dup_preds, gold_map, ["lawful_purpose"])
        self.assertEqual(rep["duplicate_policy_rows"], 1)
        self.assertEqual(rep["duplicate_policies"], ["p1.txt"])


class TestGenerateIndustryBenchmarkReport(unittest.TestCase):
    def _build_synthetic_workspace(self, root: Path) -> None:
        (root / "libs" / "contracts" / "schemas").mkdir(parents=True)
        schema = {
            "properties": {
                "violations": {
                    "items": {
                        "properties": {
                            "violation_type": {
                                "enum": [
                                    "NOTICE_INADEQUATE",
                                    "CONSENT_MECHANICS_VIOLATION",
                                    "SDF_OBLIGATIONS_MISSING",
                                    "BREACH_NOTIFICATION_FAILURE",
                                ]
                            }
                        }
                    }
                }
            }
        }
        (root / "libs" / "contracts" / "schemas" / "dpdp_schema.json").write_text(json.dumps(schema), encoding="utf-8")

        # Server file for SHA manifest verification
        srv = root / "apps" / "slm-server"
        srv.mkdir(parents=True)
        se_file = srv / "statutory_engine.py"
        se_file.write_text(
            "SEVERITY_DEDUCTIONS = {'NOTICE_INADEQUATE': 10, 'CONSENT_MECHANICS_VIOLATION': 15}\n"
            "DEFAULT_SEVERITY_DEDUCTION = 8\n",
            encoding="utf-8",
        )
        main_file = srv / "main.py"
        main_file.write_text("# modified post run\n", encoding="utf-8")

        # Policies & provisional draft gold (2 policies, 3 findings, 2 present classes)
        pol_dir = root / "eval" / "policies_v2"
        pol_dir.mkdir(parents=True)
        (pol_dir / "p001.txt").write_text("Synthetic policy one text.", encoding="utf-8")
        (pol_dir / "p002.txt").write_text("Synthetic policy two text.", encoding="utf-8")

        draft_dir = root / "eval" / "ai_draft_labels"
        draft_dir.mkdir(parents=True)
        draft_n28 = {
            "p001.txt": [
                {"type": "NOTICE_INADEQUATE", "quote": "one", "needs_human_review": True},
                {"type": "CONSENT_MECHANICS_VIOLATION", "quote": "one", "needs_human_review": False},
            ],
            "p002.txt": [
                {"type": "NOTICE_INADEQUATE", "quote": "two", "needs_human_review": False},
            ],
        }
        (draft_dir / "draft_labels_merged_n28.json").write_text(json.dumps(draft_n28), encoding="utf-8")

        # Empty labeller stubs (should be detected as Pending)
        (root / "eval" / "labeller_a.json").write_text("{}\n", encoding="utf-8")
        (root / "eval" / "labeller_b.json").write_text("{}\n", encoding="utf-8")

        # Run3 JSONL + manifest (one matching server file hash, one modified)
        r3_dir = root / "eval" / "run3_multilayer_4bit_1024"
        r3_dir.mkdir(parents=True)
        base_recs = [
            {
                "policy": "p001.txt",
                "buckets": [
                    {
                        "bucket_id": "b1",
                        "seconds": 12.5,
                        "prompt_tokens": 500,
                        "new_tokens": 120,
                        "truncated": False,
                        "raw": json.dumps({
                            "global_legal_reasoning": "ok",
                            "violations": [{"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5(1)", "evidence_quote": "one"}],
                            "dpdp_trust_score": 90,
                            "subtlety_score": 10,
                        }),
                    },
                    {
                        "bucket_id": "b2",
                        "seconds": 7.5,
                        "prompt_tokens": 400,
                        "new_tokens": 80,
                        "truncated": False,
                        "raw": json.dumps({
                            "global_legal_reasoning": "mentions GDPR disclaimer",
                            "violations": [],
                            "dpdp_trust_score": 100,
                            "subtlety_score": 0,
                        }),
                    },
                ],
            },
            {
                "policy": "p002.txt",
                "buckets": [
                    {
                        "bucket_id": "b1",
                        "seconds": 10.0,
                        "prompt_tokens": 450,
                        "new_tokens": 90,
                        "truncated": False,
                        "raw": json.dumps({
                            "global_legal_reasoning": "ok",
                            "violations": [{"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5(1)", "evidence_quote": "two"}],
                            "dpdp_trust_score": 90,
                            "subtlety_score": 10,
                        }),
                    },
                ],
            },
        ]
        adap_recs = [
            {
                "policy": "p001.txt",
                "buckets": [
                    {
                        "bucket_id": "b1",
                        "seconds": 9.0,
                        "prompt_tokens": 500,
                        "new_tokens": 100,
                        "truncated": False,
                        "raw": json.dumps({
                            "global_legal_reasoning": "ok",
                            "violations": [{"violation_type": "CONSENT_MECHANICS_VIOLATION", "statute_reference": "Section 6(4)", "evidence_quote": "one"}],
                            "dpdp_trust_score": 85,
                            "subtlety_score": 15,
                        }),
                    },
                ],
            },
            {
                "policy": "p002.txt",
                "buckets": [
                    {
                        "bucket_id": "b1",
                        "seconds": 11.0,
                        "prompt_tokens": 450,
                        "new_tokens": 60,
                        "truncated": False,
                        "raw": json.dumps({
                            "global_legal_reasoning": "ok",
                            "violations": [],
                            "dpdp_trust_score": 100,
                            "subtlety_score": 0,
                        }),
                    },
                ],
            },
        ]
        (r3_dir / "base_bucket_4bit.jsonl").write_text("\n".join(json.dumps(r) for r in base_recs) + "\n", encoding="utf-8")
        (r3_dir / "adapter_bucket_4bit.jsonl").write_text("\n".join(json.dumps(r) for r in adap_recs) + "\n", encoding="utf-8")
        manifest = {
            "variant": "base",
            "quant": "4bit",
            "gpu": "Synthetic Test GPU",
            "torch": "9.9.9",
            "max_length": 4096,
            "max_new_tokens": 1024,
            "server": {
                "statutory_engine.py": _sha(se_file),
                "main.py": "0" * 64,  # intentionally mismatched
            },
            "policies": {
                "p001.txt": _sha(pol_dir / "p001.txt"),
                "p002.txt": _sha(pol_dir / "p002.txt"),
            },
        }
        (r3_dir / "base_bucket_4bit.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        # Synthetic docs/evaluation metrics JSONs (distinct numbers: 0.777, 0.888, etc.)
        de = root / "docs" / "evaluation"
        (de / "metrics_run1_hardened").mkdir(parents=True)
        (de / "metrics_run1_hardened" / "run1_score_n28.json").write_text(json.dumps({
            "clean_policies_count": 0,
            "excluded_policies": ["p999.txt"],
            "conditions_full_policy": {
                "base_production/model": {
                    "tp": 1, "fp": 0, "fn": 2, "tn": 5,
                    "precision": 1.0, "recall": 0.333, "micro_f1": 0.5,
                    "macro_f1_types_in_gold": 0.4, "balanced_accuracy": 0.667, "mcc": 0.447,
                    "per_type": {"NOTICE_INADEQUATE": {"tp": 1, "fp": 0, "fn": 1}, "CONSENT_MECHANICS_VIOLATION": {"tp": 0, "fp": 0, "fn": 1}},
                }
            },
            "raw_output_checks": {
                "base_production": {
                    "quotes_grounded_in_full_policy": {"k": 1, "n": 2, "rate": 0.5, "ci95": [0.095, 0.905]},
                    "quotes_grounded_in_chunk": {"k": 1, "n": 2, "rate": 0.5, "ci95": [0.095, 0.905]},
                    "statute_refs_valid_rule23": {"k": 2, "n": 2, "rate": 1.0, "ci95": [0.342, 1.0]},
                    "statute_refs_out_of_range_rule23": {"k": 0, "n": 2, "rate": 0.0, "ci95": [0.0, 0.658]},
                    "outputs_with_foreign_law_terms": {"k": 0, "n": 2, "rate": 0.0, "ci95": [0.0, 0.658]},
                    "raw_json_valid_no_prefill": {"k": 0, "n": 2, "rate": 0.0, "ci95": [0.0, 0.658]},
                    "prefill_json_valid": {"k": 2, "n": 2, "rate": 1.0, "ci95": [0.342, 1.0]},
                    "prefill_schema_valid": {"k": 0, "n": 2, "rate": 0.0, "ci95": [0.0, 0.658]},
                }
            },
        }), encoding="utf-8")

        (de / "run3_unified_summary_n28.json").write_text(json.dumps({
            "n": 2,
            "conditions": {
                "statutory_engine_all": {"tp": 2, "fp": 1, "fn": 1, "tn": 4, "precision": 0.667, "recall": 0.667, "micro_f1": 0.667, "macro_f1_types_in_gold": 0.5, "balanced_accuracy": 0.733, "mcc": 0.467},
                "statutory_engine_no_m06": {"tp": 2, "fp": 0, "fn": 1, "tn": 5, "precision": 1.0, "recall": 0.667, "micro_f1": 0.8, "macro_f1_types_in_gold": 0.6, "balanced_accuracy": 0.833, "mcc": 0.745},
                "base_raw": {"tp": 2, "fp": 0, "fn": 1, "tn": 5, "precision": 1.0, "recall": 0.667, "micro_f1": 0.777, "macro_f1_types_in_gold": 0.555, "balanced_accuracy": 0.833, "mcc": 0.745, "ci95": {"micro_f1": [0.5, 0.95], "macro_f1_types_in_gold": [0.3, 0.8]}},
            },
            "mcnemar": {
                "base_raw vs statutory_engine_all": {"b": 1, "c": 0, "n_discordant": 1, "chi2_cc": 0.0, "p_two_sided": 1.0},
            },
            "integrity": {
                "base": {"for_cit": 0},
                "adapter": {"for_cit": 0},
            },
            "per_type": {
                "NOTICE_INADEQUATE": {
                    "gold_n": 2,
                    "adap_raw": {"tp": 0, "fp": 0, "fn": 2, "f1": 0.0},
                    "base_raw": {"tp": 2, "fp": 0, "fn": 0, "f1": 1.0},
                    "base_ns": {"tp": 2, "fp": 0, "fn": 0, "f1": 1.0},
                    "dual_ns": {"tp": 2, "fp": 0, "fn": 0, "f1": 1.0},
                },
                "CONSENT_MECHANICS_VIOLATION": {
                    "gold_n": 1,
                    "adap_raw": {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0},
                    "base_raw": {"tp": 0, "fp": 0, "fn": 1, "f1": 0.0},
                    "base_ns": {"tp": 0, "fp": 0, "fn": 1, "f1": 0.0},
                    "dual_ns": {"tp": 1, "fp": 0, "fn": 0, "f1": 1.0},
                },
            },
        }), encoding="utf-8")

        (de / "metrics_run3_4bit_n28").mkdir(parents=True)
        (de / "metrics_run3_4bit_n28" / "multi_layer_metrics.json").write_text(json.dumps({
            "deterministic_timing": {"scl_regex_seconds": 0.12, "statutory_engine_seconds": 0.34},
            "conditions": {
                "statutory_engine_only": {
                    "per_type": {"BREACH_NOTIFICATION_FAILURE": {"tp": 0, "fp": 1, "fn": 0, "f1": 0.0}}
                }
            },
            "raw_output_checks": {
                "base_bucket_4bit": {
                    "quotes_found_in_text": {"k": 2, "n": 2, "rate": 1.0, "ci95": [0.342, 1.0]},
                    "statute_reference_valid_rate": {"k": 2, "n": 2, "rate": 1.0, "ci95": [0.342, 1.0]},
                    "out_of_range_citations": {"k": 0, "n": 2, "rate": 0.0, "ci95": [0.0, 0.658]},
                    "outputs_with_foreign_law_terms": {"k": 1, "n": 3, "rate": 0.333, "ci95": [0.061, 0.792]},
                    "valid_json": {"k": 3, "n": 3, "rate": 1.0, "ci95": [0.439, 1.0]},
                    "extracted_json_valid": {"k": 3, "n": 3, "rate": 1.0, "ci95": [0.439, 1.0]},
                    "schema_valid": {"k": 3, "n": 3, "rate": 1.0, "ci95": [0.439, 1.0]},
                    "quote_to_gold_match": {"k": 1, "n": 2, "rate": 0.5, "ci95": [0.095, 0.905]},
                    "gold_statute_reference_accuracy": {"k": 2, "n": 2, "rate": 1.0, "ci95": [0.342, 1.0]},
                }
            },
        }), encoding="utf-8")

    def test_end_to_end_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            out = Path(td) / "out"
            self._build_synthetic_workspace(root)

            res = gr.generate_all(root, out)
            md = Path(res["markdown"]).read_text(encoding="utf-8")
            tex = Path(res["latex"]).read_text(encoding="utf-8")
            data = json.loads(Path(res["json"]).read_text(encoding="utf-8"))

            # Zero hardcoded real-repo numbers (0.649, 0.617, 0.568 must NOT appear)
            for forbidden in ("0.649504", "0.617021", "0.568281", "NVIDIA GeForce RTX 3060"):
                self.assertNotIn(forbidden, md)
                self.assertNotIn(forbidden, tex)

            # Synthetic numbers MUST appear accurately across MD, JSON, and LaTeX
            self.assertIn("0.777", md)
            self.assertIn("0.777", tex)
            self.assertIn("Synthetic Test GPU", md)
            self.assertIn("Synthetic Test GPU", tex)

            # Complementarity computed dynamically from JSONL: base-only TP=2, adapter-only TP=1
            comp = data["pillars"]["pillar5_coverage_complementarity"]["raw_complementarity"]
            self.assertEqual(comp["base_only_tp"], 2)
            self.assertEqual(comp["adapter_only_tp"], 1)
            self.assertEqual(comp["shared_tp"], 0)

            # Per-policy latency computed from JSONL (p001: 12.5+7.5=20.0, p002: 10.0)
            pp = data["pillars"]["pillar6_edge_hardware_scalability"]["run3_latency"]["base_bucket_4bit_all"]["per_policy_latency_s"]
            self.assertEqual(pp["n"], 2)
            self.assertEqual(pp["min"], 10.0)
            self.assertEqual(pp["max"], 20.0)
            self.assertEqual(pp["mean"], 15.0)

            # Manifest verification flagged modified main.py and verified statutory_engine.py
            m = data["provenance"]["manifests"][0]
            self.assertEqual(m["server_files"]["statutory_engine.py"], "VERIFIED")
            self.assertEqual(m["server_files"]["main.py"], "MODIFIED_SINCE_RUN")
            self.assertEqual(m["policies_verified"], 2)

            # Pending markers for absent optional suites
            self.assertIn("Pending (not yet executed)", md)
            self.assertEqual(data["optional_suites"]["human_dual_annotation_kappa"]["status"], gr.PENDING)
            self.assertEqual(data["optional_suites"]["apliance_parity"]["status"], gr.PENDING)
            self.assertEqual(data["optional_suites"]["rag_retrieval"]["status"], gr.PENDING)
            self.assertEqual(data["optional_suites"]["security_adversarial"]["status"], gr.PENDING)
            self.assertEqual(data["optional_suites"]["commercial_api_baseline"]["status"], gr.PENDING)

            # Foreign lexical hit detected dynamically
            self.assertEqual(len(data["pillars"]["pillar4_statutory_jurisdiction_schema"]["foreign_lexical_hits_run3_base"]), 1)

            # LaTeX sanity checks (no raw Unicode em-dash)
            self.assertEqual(tex.count("\\begin{table*}[t]"), 3)
            self.assertEqual(tex.count("\\end{table*}"), 3)
            self.assertNotIn("—", tex)
            self.assertIn("base\\_raw", tex)
            self.assertIn("tab:ssense_multilabel", tex)
            self.assertIn("tab:ssense_integrity", tex)
            self.assertIn("tab:ssense_latency", tex)
            # Unified canonical severity weights source
            self.assertEqual(
                data["severity_weights_source"],
                "ml/evals/metrics.py::VIOLATION_SEVERITY_MAP+SEVERITY_WEIGHTS",
            )
            # POSIX paths in manifest & discovered_sources
            self.assertNotIn("\\", m["manifest"])

            # Adding an optional suite result flips its status to COMPLETED / PASS
            (root / "eval" / "rag").mkdir(parents=True)
            (root / "eval" / "rag" / "rag_eval.json").write_text(json.dumps({"recall_at_5": 0.9}), encoding="utf-8")
            (root / "eval" / "apliance_parity").mkdir(parents=True)
            (root / "eval" / "apliance_parity" / "score.json").write_text(json.dumps({"measured": {"overall": {"accuracy": 0.8}}}), encoding="utf-8")
            data2 = gr.build_report(root)
            self.assertEqual(data2["optional_suites"]["rag_retrieval"]["status"], "COMPLETED")
            self.assertEqual(data2["optional_suites"]["apliance_parity"]["status"], "COMPLETED")
            by_item = {c["item"]: c["status"] for c in data2["readiness_checklist"]}
            self.assertEqual(by_item["RAG Retrieval Evaluation (eval/rag/)"], "PASS")
            self.assertEqual(by_item["APLiance 16-Attribute Parity Run (eval/apliance_parity/)"], "PASS")

    def test_empty_repo_graceful_pending(self):
        with tempfile.TemporaryDirectory() as td:
            empty_root = Path(td) / "empty"
            empty_root.mkdir()
            out = Path(td) / "out"
            res = gr.generate_all(empty_root, out)
            md = Path(res["markdown"]).read_text(encoding="utf-8")
            data = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
            self.assertEqual(data["pillars"]["pillar1_classification"]["rows"], [])
            self.assertIn("Pending (not yet executed)", md)
            self.assertTrue(all(c["status"] == "PENDING" for c in data["readiness_checklist"]))


if __name__ == "__main__":
    unittest.main()
