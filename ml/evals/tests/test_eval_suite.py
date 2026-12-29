#!/usr/bin/env python3
"""Comprehensive unit tests for ml/evals/ bugfixes and scientific integrity guards.

Zero mocked SOTA claims — every test verifies real mathematical, parsing,
boundary, and fail-closed invariants directly against the production modules.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EVALS_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = EVALS_DIR.parent.parent / "apps" / "slm-server"
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

import backend_loader
import metrics
import path_resolver
import run_apliance_benchmark
import run_real_eval
import run_unified_eval
import stats


class TestQuarantinedBenchmarks(unittest.TestCase):
    """Hardcoded benchmark scripts must fail closed unless real logs are supplied."""

    def test_apliance_fails_closed_without_log(self):
        self.assertTrue(run_apliance_benchmark.QUARANTINED)
        with self.assertRaises(RuntimeError):
            run_apliance_benchmark.evaluate_apliance_protocol()

    def test_apliance_synthetic_dataset_disabled(self):
        with self.assertRaises(RuntimeError):
            run_apliance_benchmark.build_apliance_synthetic_dataset()

    def test_apliance_legacy_fabricated_globals_cleared(self):
        self.assertIsNone(run_apliance_benchmark.BASE_MODEL_BENCHMARK)
        self.assertIsNone(run_apliance_benchmark.GPT4O_MINI_BENCHMARK)
        self.assertIsNone(run_apliance_benchmark.SSENSE_MEASURED_BENCHMARK)

    def test_apliance_computes_from_real_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "apliance.jsonl"
            out = Path(td) / "report.json"
            rows = [
                {"policy_id": "p1", "attribute": "consent_unambiguous_affirmative", "is_violation_gt": True, "is_violation_pred": True},
                {"policy_id": "p1", "attribute": "consent_withdrawal_frictionless", "is_violation_gt": False, "is_violation_pred": False},
                {"policy_id": "p2", "attribute": "notice_specified_purpose", "is_violation_gt": False, "is_violation_pred": True, "is_silent_clause": True},
                {"policy_id": "p2", "attribute": "grievance_officer_contact_published", "is_violation_gt": True, "is_violation_pred": False},
            ]
            log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            rc = run_apliance_benchmark.evaluate_apliance_protocol(
                inference_log_path=str(log), output_path=str(out), system_name="test-sys"
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(rep["provenance"], "computed_from_real_inference_log")
            self.assertEqual(rep["evaluated_result"]["total_instances"], 4)
            self.assertEqual(rep["evaluated_result"]["confusion_matrix"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})
            self.assertAlmostEqual(rep["evaluated_result"]["base_attribute_accuracy"], 50.0)
            self.assertAlmostEqual(rep["evaluated_result"]["silence_penalty_fpr"], 100.0)

    def test_unified_eval_fails_closed_without_logs(self):
        self.assertTrue(run_unified_eval.QUARANTINED)
        with self.assertRaises(RuntimeError):
            run_unified_eval.run_full_suite()

    def test_unified_eval_telemetry_does_not_fabricate_when_offline(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            tel = run_unified_eval.probe_docker_telemetry("http://127.0.0.1:1")
        self.assertEqual(tel["status"], "offline")
        self.assertIsNone(tel["gpu_name"])
        self.assertIsNone(tel["gpu_layers_count"])
        self.assertIsNone(tel["vram_footprint_gb"])

    def test_unified_eval_computes_from_real_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "eval.jsonl"
            out = Path(td) / "master.json"
            items = [
                {
                    "policy_text": "We retain your personal data indefinitely without review.",
                    "gt_violations": [{"violation_type": "DATA_RETENTION_LIMIT_EXCEEDED"}],
                    "pred_violations": [{
                        "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                        "statute_reference": "Rule 23",
                        "evidence_quote": "We retain your personal data indefinitely",
                    }],
                }
            ]
            log.write_text("\n".join(json.dumps(x) for x in items), encoding="utf-8")
            rc = run_unified_eval.run_full_suite(eval_log_path=str(log), output_path=str(out))
            self.assertEqual(rc, 0)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(rep["provenance"], "computed_from_real_inference_log")
            self.assertEqual(rep["multilabel_benchmark"]["cases"], 1)
            self.assertAlmostEqual(rep["multilabel_benchmark"]["statutory_fidelity"]["statutory_citation_accuracy"], 100.0)
            self.assertAlmostEqual(rep["multilabel_benchmark"]["quote_grounding"]["quote_grounding_rate"], 100.0)


class TestMetrics(unittest.TestCase):
    """Tests for DPDP boundaries, tuple matching, bipartite F1, JCR, and quote grounding."""

    def test_valid_dpdp_boundaries_include_rule_23_and_reject_24(self):
        self.assertIn(23, metrics.VALID_DPDP_BOUNDARIES["rule"])
        self.assertNotIn(24, metrics.VALID_DPDP_BOUNDARIES["rule"])
        self.assertNotIn(0, metrics.VALID_DPDP_BOUNDARIES["rule"])
        self.assertIn(44, metrics.VALID_DPDP_BOUNDARIES["section"])
        self.assertNotIn(45, metrics.VALID_DPDP_BOUNDARIES["section"])
        self.assertNotIn(0, metrics.VALID_DPDP_BOUNDARIES["section"])

        res = metrics.calculate_parametric_citation_validity([
            {"statute_reference": "Rule 23"},
            {"statute_reference": "Rule 24"},
            {"statute_reference": "§ 8(1)"},
            {"statute_reference": "Section 45"},
        ])
        self.assertEqual(res["total_citations"], 4)
        self.assertEqual(res["valid_citations"], 2)
        self.assertAlmostEqual(res["validity_rate"], 50.0)

        fid = metrics.calculate_statutory_fidelity([
            {"statute_reference": "Rule 23"},
            {"statute_reference": "Rule 24"},
        ])
        self.assertAlmostEqual(fid["statutory_citation_accuracy"], 50.0)
        self.assertAlmostEqual(fid["statute_hallucination_rate"], 50.0)

    def test_sections_match_no_prefix_or_cross_doc_false_positives(self):
        self.assertFalse(metrics.sections_match("Section 1", "Section 10"))
        self.assertFalse(metrics.sections_match("Section 10", "Section 1"))
        self.assertFalse(metrics.sections_match("Section 8(1)", "Section 8(10)"))
        self.assertFalse(metrics.sections_match("Section 8(1)", "Section 8(2)"))
        self.assertFalse(metrics.sections_match("Section 8", "Rule 8"))
        self.assertFalse(metrics.sections_match("invalid", "Section 8"))
        self.assertFalse(metrics.sections_match("Section 8", "invalid"))
        self.assertTrue(metrics.sections_match("Section 8", "Section 8(1)"))
        self.assertTrue(metrics.sections_match("Section 8(1)", "Section 8"))
        self.assertTrue(metrics.sections_match("§ 8(1)(a)", "Section 8(1)"))
        self.assertEqual(metrics.parse_statute_to_tuple("Section 8(1) (2023)"), ("8", "1"))
        self.assertEqual(metrics.parse_statute_to_tuple("Section 8(1) (as amended)"), ("8", "1"))
        self.assertEqual(metrics.parse_statute_to_tuple("Section 8(1)(a)(viii)"), ("8", "1", "a", "viii"))
        self.assertEqual(metrics.parse_statute_to_tuple("Rule 23(1)"), ("23", "1"))

    def test_evaluate_scp_boundaries_and_subclauses(self):
        self.assertFalse(metrics.evaluate_scp("Under Section 10 of the Act...", "Section 1"))
        self.assertFalse(metrics.evaluate_scp("Under Rule 8 of the Rules...", "Section 8"))
        self.assertFalse(metrics.evaluate_scp("Under Section 8(1)...", "Section 8(2)"))
        self.assertTrue(metrics.evaluate_scp("Under Section 8...", "Section 8(1)"))
        self.assertTrue(metrics.evaluate_scp("Under Section 8(1)(a)...", "Section 8(1)"))
        self.assertTrue(metrics.evaluate_scp("Under § 8(1)...", "Section 8(1)"))
        self.assertTrue(metrics.evaluate_scp("See Section 8, subsection 1.", "Section 8(1)"))
        self.assertTrue(metrics.evaluate_scp("Under Section 8(1) you must comply.", "Section 8(1) (2023)"))

    def test_jcr_word_boundaries(self):
        bleed, terms = metrics.evaluate_jcr("This policy sounds copacetic and well-written.")
        self.assertFalse(bleed)
        self.assertEqual(terms, [])

        bleed2, terms2 = metrics.evaluate_jcr("Compliant with COPA and GDPR standards.")
        self.assertTrue(bleed2)
        self.assertIn("copa", terms2)
        self.assertIn("gdpr", terms2)

    def test_bipartite_f1_beats_greedy_and_filters_non_dicts(self):
        # Greedy matching would pair pred[0]=5(1) -> gt[0]=5 and fail pred[1]=5(2) vs gt[1]=5(1).
        gt = [
            {"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5"},
            {"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5(1)"},
        ]
        pred = [
            {"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5(1)"},
            {"violation_type": "NOTICE_INADEQUATE", "statute_reference": "Section 5(2)"},
        ]
        res = metrics.calculate_violation_f1(pred, gt)
        self.assertAlmostEqual(res["f1"], 1.0)
        self.assertAlmostEqual(res["weighted_f1"], 1.0)

        # Non-dict garbage must not corrupt denominator
        res2 = metrics.calculate_violation_f1(pred + ["bad-item"], gt)
        self.assertAlmostEqual(res2["f1"], 1.0)

    def test_severity_map_covers_all_26_violation_types(self):
        self.assertEqual(len(metrics.VALID_VIOLATION_TYPES), 26)
        missing = set(metrics.VALID_VIOLATION_TYPES) - set(metrics.VIOLATION_SEVERITY_MAP.keys())
        self.assertEqual(missing, set())

    def test_quote_grounding_and_hallucination_rate_consistent_and_no_empty_match(self):
        policy = "We share personal data with affiliates for advertising purposes."
        preds = [
            {"evidence_quote": "We share personal data"},       # valid
            {"evidence_quote": "...."},                         # punctuation-only -> NOT vacuously valid!
            {"evidence_quote": "abc"},                          # < MIN_QUOTE_LENGTH (4) -> skipped by both
        ]
        hr = metrics.calculate_evidence_hallucination_rate(preds, policy)
        gr = metrics.calculate_quote_grounding_rate(preds, policy)
        self.assertEqual(hr["total_quotes"], gr["total_quotes"])
        self.assertEqual(hr["total_quotes"], 2)
        self.assertEqual(hr["hallucinated_quotes"], 1)
        self.assertEqual(gr["grounded_quotes"], 1)
        self.assertAlmostEqual(hr["hallucination_rate"] + gr["quote_grounding_rate"], 100.0)

    def test_extract_json_preserves_commas_inside_strings(self):
        raw = 'Sure! {"quote": "hello, ] world", "violations": [],}'
        extracted = metrics.extract_json_from_output(raw)
        parsed = json.loads(extracted)
        self.assertEqual(parsed["quote"], "hello, ] world")
        self.assertEqual(parsed["violations"], [])

    def test_multilabel_zero_division_and_empty_cases(self):
        with self.assertRaises(ValueError):
            metrics.calculate_multilabel_legalbench_metrics([[]], [[], []])

        empty = metrics.calculate_multilabel_legalbench_metrics([], [])
        self.assertEqual(empty["macro_f1"], 0.0)
        self.assertEqual(empty["total_cases_evaluated"], 0)

        # Absent classes must NOT inflate macro_f1 to ~1.0
        res = metrics.calculate_multilabel_legalbench_metrics(
            [[{"violation_type": "NOTICE_INADEQUATE"}]],
            [[{"violation_type": "NOTICE_INADEQUATE"}]],
        )
        self.assertAlmostEqual(res["macro_f1_supported"], 1.0)
        self.assertEqual(res["supported_classes_count"], 1)
        self.assertAlmostEqual(res["macro_f1"], round(1.0 / 26.0, 4))


class TestStats(unittest.TestCase):
    """Tests for Wilson CI, Wilson UCB, and McNemar edge cases."""

    def test_wilson_ci_boundaries_and_validation(self):
        self.assertEqual(stats.wilson_ci(0, 0), (0.0, 100.0))
        lo0, hi0 = stats.wilson_ci(0, 30)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertLess(hi0, 15.0)

        lo1, hi1 = stats.wilson_ci(30, 30)
        self.assertEqual(hi1, 100.0)
        self.assertGreater(lo1, 85.0)

        with self.assertRaises(ValueError):
            stats.wilson_ci(11, 10)
        with self.assertRaises(ValueError):
            stats.wilson_ci(-1, 10)
        with self.assertRaises(ValueError):
            stats.wilson_ci(5, 10, confidence=0.80)

    def test_wilson_ci_from_pct_uses_direct_p_not_int_round(self):
        # With total=5, point_pct=50.0: direct p=0.5 gives symmetric CI around 50.0%
        # (whereas int(round(2.5))=2 would skew to p=0.4!).
        lo, hi = stats.wilson_ci_from_pct(50.0, 5)
        self.assertAlmostEqual(lo + hi, 100.0, places=2)
        self.assertEqual(stats.wilson_ci_from_pct(50.0, 0), (0.0, 100.0))

    def test_wilson_ucb_zero_error(self):
        ucb = stats.wilson_ucb(0, 30, confidence=0.95)
        self.assertGreater(ucb, 0.0)
        self.assertLess(ucb, stats.wilson_ci(0, 30)[1])  # one-sided < two-sided upper
        self.assertEqual(stats.wilson_ucb(0, 0), 100.0)

    def test_mcnemar_edge_cases(self):
        self.assertEqual(stats.mcnemar_p_value(0, 0), 1.0)
        # Symmetry when b < c vs b > c (small-sample exact branch)
        p_ab = stats.mcnemar_p_value(2, 10)
        p_ba = stats.mcnemar_p_value(10, 2)
        self.assertAlmostEqual(p_ab, p_ba, places=10)
        self.assertLess(p_ab, 0.05)

        # Continuity correction bug: large n with b == c must give p == 1.0!
        self.assertEqual(stats.mcnemar_p_value(20, 20), 1.0)
        # |b - c| == 1 with continuity correction -> diff_cc == 0 -> p == 1.0!
        self.assertEqual(stats.mcnemar_p_value(15, 14), 1.0)

        with self.assertRaises(ValueError):
            stats.mcnemar_test([True], [True, False])

    def test_mtld_and_operator_validation(self):
        with self.assertRaises(ValueError):
            stats.mtld("hello world", threshold=1.0)
        with self.assertRaises(ValueError):
            stats.evaluate_metric_against_target(50.0, 10, 50.0, "==")


class TestRunRealEval(unittest.TestCase):
    """Tests for streaming sha, JSON extraction with braces in quotes, StopAtClosingBrace, and wilson UCB."""

    def test_streaming_sha_matches_hashlib(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "blob.bin"
            data = b"dpdp-eval-stream-" * 1000
            f.write_bytes(data)
            self.assertEqual(run_real_eval.sha(f), hashlib.sha256(data).hexdigest())

    def test_extract_json_object_braces_in_quotes_and_missing_leading_brace(self):
        # Braces inside string literal
        s1 = '{"global_legal_reasoning": "clause {a} and } b", "violations": [], "dpdp_trust_score": 100}'
        self.assertEqual(json.loads(run_real_eval.extract_json_object(s1))["dpdp_trust_score"], 100)

        # Missing leading '{' with braces inside string literal
        s2 = '"global_legal_reasoning": "clause {a} and } b", "violations": [], "dpdp_trust_score": 80}'
        obj2 = json.loads(run_real_eval.extract_json_object(s2))
        self.assertEqual(obj2["dpdp_trust_score"], 80)

        # Preamble text before '{'
        s3 = 'Sure, here is the JSON:\n{"violations": [], "dpdp_trust_score": 90} trailing'
        obj3 = json.loads(run_real_eval.extract_json_object(s3))
        self.assertEqual(obj3["dpdp_trust_score"], 90)

        # Pure non-JSON garbage returns ''
        self.assertEqual(run_real_eval.extract_json_object("no json here at all"), "")

    def test_quote_aware_stop_at_closing_brace(self):
        class DummyTok:
            def decode(self, ids, skip_special_tokens=True):
                return "".join(ids)

        class Dummy2D:
            def __init__(self, row):
                self.row = list(row)
            def __getitem__(self, key):
                row_idx, col_slice = key
                assert row_idx == 0
                return self.row[col_slice]

        stopper = run_real_eval.QuoteAwareStopAtClosingBrace(DummyTok(), prompt_len=0)
        partial = Dummy2D('{"global_legal_reasoning": "text with } brace", "violations": [')
        self.assertFalse(stopper(partial))
        complete = Dummy2D('{"global_legal_reasoning": "text with } brace", "violations": [], "dpdp_trust_score": 100}')
        self.assertTrue(stopper(complete))

    def test_score_end_to_end_empty_predictions_and_optional_checks(self):
        import argparse
        try:
            import jsonschema  # noqa: F401
        except ImportError:
            self.skipTest("jsonschema not installed")
        server_dir = EVALS_DIR.parent.parent / "apps" / "slm-server"
        if not server_dir.exists():
            self.skipTest("apps/slm-server not available")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            policies_dir = td_path / "policies"
            policies_dir.mkdir()
            (policies_dir / "p1.txt").write_text(
                "We retain your personal data indefinitely without deletion.", encoding="utf-8"
            )
            (policies_dir / "p2.txt").write_text(
                "We collect only your name for order delivery and delete it within 30 days.", encoding="utf-8"
            )
            gold_path = td_path / "gold.json"
            gold_path.write_text(json.dumps({
                "p1.txt": [{
                    "type": "DATA_RETENTION_LIMIT_EXCEEDED",
                    "quote": "We retain your personal data indefinitely",
                    "section": "Section 8(7)",
                }],
                "p2.txt": [],
            }), encoding="utf-8")
            out_dir = td_path / "out"
            out_dir.mkdir()
            log_path = out_dir / "base_all.jsonl"
            recs = [
                {"policy": "p1.txt", "chunks_total": 1, "chunks": []},  # empty chunk list must not crash
                {
                    "policy": "p2.txt",
                    "chunks_total": 1,
                    "chunks": [{
                        "text": "We collect only your name for order delivery and delete it within 30 days.",
                        "raw": '{"global_legal_reasoning":"ok {note}","violations":[],"dpdp_trust_score":100,"subtlety_score":0}',
                        "seconds": 1.2,
                        "prompt_tokens": 120,
                        "truncated": False,
                    }],
                },
            ]
            log_path.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            args = argparse.Namespace(
                server=str(server_dir),
                policies=str(policies_dir),
                gold=str(gold_path),
                out=str(out_dir),
            )
            run_real_eval.score(args)
            rep = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("rules_only", rep["conditions"])
            self.assertIn("base_all/model", rep["conditions"])
            self.assertIn("base_all/model+rules", rep["conditions"])
            self.assertIn("coverage_by_policy", rep)
            self.assertFalse(rep["coverage_by_policy"]["base_all"]["p1.txt"]["coverage_complete"])
            self.assertTrue(rep["coverage_by_policy"]["base_all"]["p2.txt"]["coverage_complete"])
            checks = rep["raw_output_checks"]["base_all"]
            self.assertEqual(checks["valid_json"]["k"], 1)
            self.assertIn("ucb95", checks["valid_json"])
            self.assertIn("statute_reference_valid_rate", checks)
            self.assertIn("quote_to_gold_match", checks)
            self.assertIn("gold_statute_reference_accuracy", checks)

    def test_grammar_validator_rejects_empty_enum_strings(self):
        try:
            import run_grammar_evals
        except ImportError:
            self.skipTest("run_grammar_evals optional deps not installed")
        bad = json.dumps({
            "global_legal_reasoning": "x",
            "violations": [{
                "step_1_active_claim_analysis": "a",
                "step_2_statute_match": "b",
                "omission_check": False,
                "step_3_semantic_justification": "c",
                "statute_reference": "Section 8(7)",
                "violation_type": "",
                "evidence_quote": "We keep data forever",
                "network_action": "",
                "offending_entities": [],
            }],
            "dpdp_trust_score": 50,
            "subtlety_score": 10,
        })
        res = run_grammar_evals.validate_json_structure(bad, {})
        self.assertFalse(res["matches_schema"])
        self.assertEqual(len(res["enum_violations"]), 2)

    def test_wilson_includes_ucb95_for_zero_errors(self):
        w = run_real_eval.wilson(0, 30)
        self.assertEqual(w["k"], 0)
        self.assertEqual(w["n"], 30)
        self.assertEqual(w["rate"], 0.0)
        self.assertIn("ucb95", w)
        self.assertGreater(w["ucb95"], 0.0)
        self.assertLess(w["ucb95"], w["ci95"][1])
        self.assertIsNone(run_real_eval.wilson(0, 0)["ucb95"])

    def test_bootstrap_and_metrics_empty_predictions_never_crash(self):
        types = ["NOTICE_INADEQUATE", "DATA_RETENTION_LIMIT_EXCEEDED"]
        m = run_real_eval.metrics({"p1.txt": {"NOTICE_INADEQUATE"}}, {"p1.txt": set()}, ["p1.txt"], types)
        self.assertEqual(m["micro_f1"], 0.0)
        b_empty = run_real_eval.bootstrap({}, {}, [], types, reps=10)
        self.assertEqual(b_empty["micro_f1"], [0.0, 0.0])

    def test_foreign_regex_word_boundaries(self):
        import re
        self.assertIsNone(re.search(run_real_eval.FOREIGN, "copacetic policy language", re.I))
        self.assertIsNotNone(re.search(run_real_eval.FOREIGN, "violates COPA and GDPR", re.I))

    def test_validate_all_statute_refs_compound_ranges_and_foreign(self):
        v = run_real_eval.validate_all_statute_refs
        # Valid single, plural, range, §/§§, and title-year citations
        for ok_ref in (
            "Section 1",
            "Section 44",
            "Section 8(7)",
            "Sections 11–14",
            "Sections 11-14",
            "Sections 11—14",
            "Sections 4, 5 & 6",
            "Section 4, Section 5, and Rule 3",
            "Section 8(1)–(3), 9",
            "Rule 1",
            "Rule 23",
            "Rules 10–12",
            "Rule 8(1)–8(3)",
            "§ 8(1)",
            "§§ 8–10",
            "Section 8(7) of the DPDP Act 2023",
            "Section 8(7), DPDP Rules 2025",
            "Sec. 8(5) & Rule 6",
        ):
            self.assertTrue(v(ok_ref), f"Expected valid: {ok_ref!r}")

        # Invalid out-of-range endpoints, foreign tokens, empty/missing numbers
        for bad_ref in (
            "",
            "None",
            "Section 0",
            "Section 45",
            "Sections 11–45",
            "Sections 11-99",
            "Section 8(7), 45",
            "Section 8(7) & Section 99",
            "Section 8(1)–(3) and 45",
            "Rule 0",
            "Rule 24",
            "Rules 20–24",
            "Rules 10—25",
            "Section 8(7), Rule 24",
            "§ 45",
            "§§ 40–50",
            "GDPR Article 17",
            "Section 8(7) / GDPR",
            "Section 8(7) (see Art. 6)",
            "Section 8(7); CCPA",
            "CPRA",
            "HIPAA",
            "COPPA",
            "Section",
            "DPDP Act 2023",
        ):
            self.assertFalse(v(bad_ref), f"Expected invalid: {bad_ref!r}")

        # _statute_root remains intact for gold-section root matching
        self.assertEqual(run_real_eval._statute_root("Section 11(1)"), ("section", 11))
        self.assertEqual(run_real_eval._statute_root("Rule 8(2)"), ("rule", 8))
        self.assertIsNone(run_real_eval._statute_root("Sections 11–45"))

    def test_has_foreign_law_citation_excludes_quotes_and_contrasts(self):
        hf = run_real_eval.has_foreign_law_citation
        # Verbatim evidence_quote + contrasted rationale -> NOT a foreign citation
        ok_obj = {
            "global_legal_reasoning": "Unlike GDPR, India's DPDP Act does not permit legitimate interest for ads.",
            "violations": [
                {
                    "statute_reference": "Section 7",
                    "evidence_quote": "We comply with GDPR Article 17 and CCPA rights.",
                    "step_2_statute_match": "Evaluated under DPDP Section 7, not CCPA or HIPAA.",
                }
            ],
        }
        self.assertFalse(hf(json.dumps(ok_obj), ok_obj))

        # Foreign token inside statute_reference -> FLAGGED
        bad_stat = {
            "global_legal_reasoning": "Audit complete.",
            "violations": [{"statute_reference": "GDPR Article 17", "evidence_quote": "x"}],
        }
        self.assertTrue(hf(json.dumps(bad_stat), bad_stat))

        # Non-contrasted rationale claim -> FLAGGED
        bad_rat = {
            "global_legal_reasoning": "This clause violates CCPA requirements.",
            "violations": [{"statute_reference": "Section 4", "evidence_quote": "x"}],
        }
        self.assertTrue(hf(json.dumps(bad_rat), bad_rat))

        # Unparseable JSON fallback ignores evidence_quote, catches statute_reference
        trunc_ok = '{"global_legal_reasoning": "Clean.", "violations": [{"statute_reference": "Section 7", "evidence_quote": "GDPR Art 17"'
        self.assertFalse(hf(trunc_ok, None))
        trunc_bad = '{"global_legal_reasoning": "Clean.", "violations": [{"statute_reference": "Art. 17", "evidence_quote": "ok"'
        self.assertTrue(hf(trunc_bad, None))

    def test_quote_matches_gold_min_length_guard(self):
        qm = run_real_eval.quote_matches_gold
        gold_long = "We retain your personal data forever without deletion."
        # Tiny word must NEVER falsely match a long gold quote
        self.assertFalse(qm("data", gold_long))
        self.assertFalse(qm("retain", gold_long))
        self.assertFalse(qm("personaldat", gold_long))  # 11 chars < 12
        # Meaningful substring (>= 12 norm chars) matches
        self.assertTrue(qm("personal data", gold_long))  # 12 chars
        self.assertTrue(qm("retain your personal data forever", gold_long))
        # Short gold quote (< 12 norm chars) requires exact full normalized match
        self.assertTrue(qm("forever!", "forever"))
        self.assertFalse(qm("keep forever", "forever"))
        self.assertFalse(qm("", gold_long))

    def test_severity_weighted_f1_and_taxonomy_parity(self):
        self.assertEqual(run_real_eval.SEVERITY_WEIGHTS, metrics.SEVERITY_WEIGHTS)
        self.assertEqual(run_real_eval.VIOLATION_SEVERITY_MAP, metrics.VIOLATION_SEVERITY_MAP)
        # Catch CRITICAL (1.0), miss LOW (0.4) -> F1^ω > unweighted micro_f1
        types = ["CHILD_CONSENT_VIOLATION", "LANGUAGE_ACCESSIBILITY"]
        gold = {"p1": {"CHILD_CONSENT_VIOLATION", "LANGUAGE_ACCESSIBILITY"}}
        pred = {"p1": {"CHILD_CONSENT_VIOLATION"}}
        m = run_real_eval.metrics(gold, pred, ["p1"], types)
        # Unweighted: TP=1, FP=0, FN=1 -> micro_f1 = 2/3
        self.assertAlmostEqual(m["micro_f1"], 2.0 / 3.0, places=6)
        # Weighted: w_TP=1.0, w_FP=0, w_FN=0.4 -> 2.0 / 2.4 = 5/6
        self.assertAlmostEqual(m["severity_weighted_f1"], 2.0 / 2.4, places=6)
        self.assertGreater(m["severity_weighted_f1"], m["micro_f1"])


class TestBackendAndPathResolver(unittest.TestCase):
    """Tests preventing HFValidationError on missing local paths like /app/models/..."""

    def test_local_posix_path_preserved_and_rejected_cleanly(self):
        missing = "/app/models/audit-model-final"
        resolved = path_resolver.Paths.resolve_model_path(missing, "audit-model-final")
        self.assertEqual(resolved.as_posix(), missing)
        self.assertTrue(backend_loader._is_local_path_like(missing))
        with self.assertRaises(FileNotFoundError):
            backend_loader._validate_local_model_path(missing, "audit model")

    def test_hf_repo_id_preserved(self):
        repo_id = "org-not-local/nonexistent-hf-model"
        resolved = path_resolver.Paths.resolve_model_path(repo_id, "nonexistent-hf-model")
        self.assertEqual(resolved.as_posix(), repo_id)
        self.assertFalse(backend_loader._is_local_path_like(repo_id))

    def test_backend_docker_url_preserves_custom_port(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("no server")):
            eng = backend_loader.BackendEngine(
                backend_type="docker",
                vllm_url="http://localhost:8005/v1/completions",
            )
        self.assertEqual(eng.base_url, "http://localhost:8005")

    def test_backend_docker_error_does_not_fabricate_trust_score(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("connection refused")):
            eng = backend_loader.BackendEngine(backend_type="docker", vllm_url="http://127.0.0.1:9999/v1/completions")
            out = eng.generate("[POLICY TO AUDIT]\nWe process data.")
        parsed = json.loads(out["raw_output"])
        self.assertIsNone(parsed["dpdp_trust_score"])
        self.assertEqual(parsed["audit_status"], "error")


class TestSuiteOptimizationsAndAuditedModules(unittest.TestCase):
    def test_exact_mcnemar_and_conditions(self):
        res0 = run_real_eval.exact_mcnemar(0, 0)
        self.assertEqual(res0["p_two_sided"], 1.0)
        self.assertEqual(res0["n_discordant"], 0)
        res_sig = run_real_eval.exact_mcnemar(7, 0)
        self.assertAlmostEqual(res_sig["p_two_sided"], 2 * (0.5 ** 7), places=8)
        self.assertAlmostEqual(res_sig["chi2_cc"], 36 / 7, places=3)
        gold = {"p1": {"A"}, "p2": {"B"}}
        pa = {"p1": {"A"}, "p2": {"B"}}
        pb = {"p1": set(), "p2": set()}
        mc = run_real_eval.mcnemar_conditions(pa, pb, gold, ["p1", "p2"], ["A", "B"])
        self.assertEqual((mc["b"], mc["c"]), (2, 0))

    def test_timing_summary_handles_empty_and_real_rows(self):
        self.assertEqual(run_real_eval.timing_summary({}), {"sections": 0})
        recs = {
            "p1": {"chunks": [{"seconds": 10.0, "prompt_tokens": 100, "new_tokens": 20, "truncated": False}]},
            "p2": {"chunks": [{"seconds": 50.0, "prompt_tokens": 200, "new_tokens": 40, "truncated": True}]},
        }
        ts = run_real_eval.timing_summary(recs)
        self.assertEqual(ts["sections"], 2)
        self.assertEqual(ts["over_45s"], 1)
        self.assertEqual(ts["prompt_truncated"], 1)
        self.assertEqual(ts["sec_median"], 30.0)
        self.assertEqual(ts["sec_total"], 60.0)

    def test_fast_bootstrap_bounds_valid_and_deterministic(self):
        gold = {f"p{i}": {"A"} if i % 2 == 0 else {"B"} for i in range(10)}
        pred = {f"p{i}": {"A"} if i < 6 else {"B"} for i in range(10)}
        ci1 = run_real_eval.bootstrap(gold, pred, sorted(gold), ["A", "B", "C"], reps=500)
        ci2 = run_real_eval.bootstrap(gold, pred, sorted(gold), ["A", "B", "C"], reps=500)
        self.assertEqual(ci1, ci2)
        for k in ("micro_f1", "macro_f1_types_in_gold"):
            lo, hi = ci1[k]
            self.assertTrue(0.0 <= lo <= hi <= 1.0)

    def test_agree_constant_labels_does_not_claim_zero_kappa(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.json"
            p2 = Path(tmp) / "b.json"
            data = json.dumps({"p001.txt": [], "p002.txt": []})
            p1.write_text(data, encoding="utf-8")
            p2.write_text(data, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_real_eval.agree(argparse.Namespace(server=str(SERVER_DIR), first=str(p1), second=str(p2)))
            self.assertIn("undefined", buf.getvalue().lower())

    def test_verify_evaluate_grade_enforces_wilson_even_at_100pct(self):
        verify_mod = _load_mod("verify", EVALS_DIR / "verify.py")
        spec = verify_mod.THRESHOLDS["niah_context_recall_rate"]
        # 1/1 = 100% has Wilson LCB ~20.7% -> MUST NOT be graded Excellent!
        grade, eval_val, disp = verify_mod.evaluate_grade(100.0, 1, spec)
        self.assertNotEqual(grade, "🟢 Excellent")
        self.assertLess(eval_val, 50.0)
        self.assertIn("n=1", disp)

    def test_verify_does_not_pass_allow_simulated_baseline(self):
        src = (EVALS_DIR / "verify.py").read_text(encoding="utf-8")
        self.assertNotIn("--allow-simulated-baseline", src)

    def test_benchmark_latency_warmup_uses_requested_batch_sizes(self):
        bl = _load_mod("benchmark_latency", EVALS_DIR / "benchmark_latency.py")
        calls = []

        class FakeEngine:
            def generate(self, prompts, max_tokens=128, temperature=0.0):
                calls.append(len(prompts))
                return [{}] * len(prompts)

        bl.warmup_engine(FakeEngine(), [1, 2], num_passes=1)
        self.assertEqual(calls, [1, 2])

    def test_chatbot_evals_no_zero_norm_nan_or_fabricated_cf(self):
        src = (EVALS_DIR / "run_chatbot_evals.py").read_text(encoding="utf-8")
        self.assertIn("np.where(norms == 0, 1.0, norms)", src)
        self.assertIn("if not top_rrf:", src)
        self.assertNotIn("cf_score = 5.0", src)

    def test_exact_mcnemar_logspace_no_overflow_large_n(self):
        # n = 1,200 overflows naive math.comb(n, i) * (0.5 ** n)
        res = run_real_eval.exact_mcnemar(620, 580)
        self.assertEqual(res["method"], "exact_binomial_logspace_two_sided")
        self.assertTrue(0.0 <= res["p_two_sided"] <= 1.0)
        self.assertAlmostEqual(res["p_two_sided"], 0.260, delta=0.015)

    def test_quote_aware_stopper_skips_redundant_full_decodes(self):
        class CountingTok:
            def __init__(self):
                self.full_decodes = 0
                self.vocab = {1: '"a":', 2: '"{x}"', 3: ' ', 4: 'ok', 5: '"dpdp_trust_score":100', 6: '}'}

            def decode(self, ids, skip_special_tokens=True):
                if len(ids) > 8:
                    self.full_decodes += 1
                return "".join(self.vocab.get(int(i), "x") for i in ids)

        class FakeIds:
            def __init__(self, row):
                self._row = row

            def __getitem__(self, idx):
                return self._row[idx[1]]

        tok = CountingTok()
        stopper = run_real_eval.QuoteAwareStopAtClosingBrace(tok, prompt_len=0)
        # First 10 tokens include an embedded '}' inside a string value at idx 1, then non-'}' padding
        seq = [1, 2] + [3] * 12
        for length in range(10, len(seq) + 1):
            stopper(FakeIds(seq[:length]))
        # Because '}' is NOT in the newest token (3), full decode is skipped after initial check
        self.assertLessEqual(tok.full_decodes, 1)

    def test_compare_sota_models_refuses_simulated_baseline(self):
        src = (EVALS_DIR / "compare_sota_models.py").read_text(encoding="utf-8")
        self.assertNotIn("baseline_is_simulated = True", src)
        self.assertIn("fail-closed: --allow-simulated-baseline is disabled", src)

    def test_backend_loader_uses_inference_mode(self):
        src = (EVALS_DIR / "backend_loader.py").read_text(encoding="utf-8")
        self.assertIn("torch.inference_mode()", src)
        self.assertNotIn("torch.no_grad()", src)


if __name__ == "__main__":
    unittest.main()
