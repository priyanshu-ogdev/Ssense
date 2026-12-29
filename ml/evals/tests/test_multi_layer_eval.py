#!/usr/bin/env python3
"""Unit tests for scripts/eval_multi_layer.py.

Tests cover:
  - score --no-slm end-to-end on temporary fixture policies
  - Full neuro-symbolic score with saved JSONL (raw, verified, merged)
  - Layer-contribution attribution (unique vs. shared TP/FP)
  - Empty predictions & unparseable outputs (zero division-by-zero)
  - Manifest SHA-256 determinism & mutation detection
  - Legacy `chunks` JSONL compatibility
  - CLI parser defaults & required arguments
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "eval_multi_layer.py"
SERVER_DIR = REPO_ROOT / "apps" / "slm-server"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_multi_layer", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eml = _load_eval_module()


class _FakeStatutoryEngine:
    """Deterministic stub for statutory_engine.evaluate_statutory_compliance."""

    @staticmethod
    def evaluate_statutory_compliance(text: str, domain: str = "") -> dict:
        viols = []
        if "shared secret signal" in text.lower():
            viols.append(
                {
                    "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                    "statute_reference": "Section 4(1)",
                    "evidence_quote": "shared secret signal for unrelated ad resale",
                    "omission_check": False,
                    "network_action": "WARN_USER_ONLY",
                }
            )
        if "stat_only_violation" in text.lower():
            viols.append(
                {
                    "violation_type": "CONSENT_MANAGER_OBSTRUCTION",
                    "statute_reference": "Section 6(7)",
                    "evidence_quote": "stat_only_violation blocking consent manager requests",
                    "omission_check": False,
                    "network_action": "WARN_USER_ONLY",
                }
            )
        if "stat_false_positive" in text.lower():
            viols.append(
                {
                    "violation_type": "LANGUAGE_ACCESSIBILITY",
                    "statute_reference": "Section 5(3)",
                    "evidence_quote": "stat_false_positive placeholder",
                    "omission_check": False,
                    "network_action": "WARN_USER_ONLY",
                }
            )
        return {"violations": viols, "dpdp_trust_score": 100 if not viols else 70}


class _FakeClauseRouter:
    """Deterministic stub for clause_router.verify_and_merge_findings."""

    @staticmethod
    def verify_and_merge_findings(policy_text: str, findings: list, domain: str = "") -> dict:
        # Keep only findings whose normalized quote is grounded verbatim in policy_text
        p_norm = eml.norm(policy_text)
        kept = [
            f
            for f in findings
            if eml.norm(f.get("evidence_quote", ""))
            and eml.norm(f.get("evidence_quote", "")) in p_norm
        ]
        return {"violations": kept, "dpdp_trust_score": 100 if not kept else 75}


def _make_fixture_workspace(td: Path):
    policies = td / "policies"
    policies.mkdir()
    # p001: triggers real SCL (DATA_RETENTION_LIMIT_EXCEEDED) + fake statutory_engine (PURPOSE_LIMITATION_VIOLATION, CONSENT_MANAGER_OBSTRUCTION)
    (policies / "p001.txt").write_text(
        "We retain your personal data forever without any deletion schedule. "
        "We also use shared secret signal for unrelated ad resale. "
        "Additionally stat_only_violation blocking consent manager requests. "
        "And note stat_false_positive placeholder text.",
        encoding="utf-8",
    )
    # p002: clean policy with zero violations
    (policies / "p002.txt").write_text(
        "We process personal data solely for order delivery with explicit itemized opt-in consent. "
        "You may contact our Grievance Officer in India at privacy@example.in.",
        encoding="utf-8",
    )
    gold = {
        "p001.txt": [
            {
                "type": "DATA_RETENTION_LIMIT_EXCEEDED",
                "quote": "We retain your personal data forever without any deletion schedule.",
                "section": "Section 8(7)",
            },
            {
                "type": "PURPOSE_LIMITATION_VIOLATION",
                "quote": "shared secret signal for unrelated ad resale",
                "section": "Section 4(1)",
            },
            {
                "type": "CONSENT_MANAGER_OBSTRUCTION",
                "quote": "stat_only_violation blocking consent manager requests",
                "section": "Section 6(7)",
            },
            {
                "type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                "quote": "no grievance officer appointed",
                "section": "Section 13(1)",
            },
        ],
        "p002.txt": [],
    }
    gold_path = td / "gold.json"
    gold_path.write_text(json.dumps(gold, indent=2), encoding="utf-8")
    out_dir = td / "out"
    return policies, gold_path, out_dir


class TestMultiLayerEval(unittest.TestCase):
    def test_score_no_slm_end_to_end(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            policies, gold_path, out_dir = _make_fixture_workspace(td)
            args = eml.build_parser().parse_args(
                [
                    "score",
                    "--server",
                    str(SERVER_DIR),
                    "--policies",
                    str(policies),
                    "--gold",
                    str(gold_path),
                    "--out-dir",
                    str(out_dir),
                    "--no-slm",
                    "--bootstrap-reps",
                    "100",
                ]
            )
            with mock.patch.object(eml, "load_statutory_engine", return_value=_FakeStatutoryEngine):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = eml.score(args)

            self.assertTrue(report["no_slm"])
            self.assertEqual(report["policies"], 2)
            self.assertEqual(
                set(report["conditions"].keys()),
                {
                    "scl_regex_only",
                    "statutory_engine_only",
                    "statutory_engine_no_m06",
                    "deterministic_combined",
                },
            )

            # SCL finds DATA_RETENTION_LIMIT_EXCEEDED (TP=1, FP=0, FN=3)
            scl_m = report["conditions"]["scl_regex_only"]
            self.assertEqual((scl_m["tp"], scl_m["fp"], scl_m["fn"]), (1, 0, 3))

            # Statutory engine finds PURPOSE_LIMITATION_VIOLATION (TP), CONSENT_MANAGER_OBSTRUCTION (TP), LANGUAGE_ACCESSIBILITY (FP)
            stat_m = report["conditions"]["statutory_engine_only"]
            self.assertEqual((stat_m["tp"], stat_m["fp"], stat_m["fn"]), (2, 1, 2))

            # Combined finds 3 TPs, 1 FP, 1 FN
            comb_m = report["conditions"]["deterministic_combined"]
            self.assertEqual((comb_m["tp"], comb_m["fp"], comb_m["fn"]), (3, 1, 1))
            self.assertAlmostEqual(comb_m["precision"], 0.75, places=6)
            self.assertAlmostEqual(comb_m["recall"], 0.75, places=6)
            self.assertAlmostEqual(comb_m["micro_f1"], 0.75, places=6)

            # Clean policy false alarm rate is 0/1 = 0.0
            self.assertEqual(comb_m["false_alarm_on_clean_policies"]["k"], 0)
            self.assertEqual(comb_m["false_alarm_on_clean_policies"]["n"], 1)

            # Output files created and parseable
            json_out = out_dir / "multi_layer_metrics.json"
            md_out = out_dir / "multi_layer_report.md"
            self.assertTrue(json_out.exists())
            self.assertTrue(md_out.exists())
            parsed = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(parsed["conditions"]["deterministic_combined"]["tp"], 3)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("deterministic_combined", md_text)
            self.assertIn("Per-Layer Contribution Attribution", md_text)

            # McNemar exact tests populated
            self.assertIn(
                "deterministic_combined vs scl_regex_only",
                report["mcnemar_exact"],
            )

    def test_score_full_neuro_symbolic_with_verifier_and_attribution(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            policies, gold_path, out_dir = _make_fixture_workspace(td)
            jsonl_path = td / "adapter_bucket.jsonl"
            records = [
                {
                    "policy": "p001.txt",
                    "prompt_mode": "bucket",
                    "buckets_total": 1,
                    "buckets": [
                        {
                            "bucket_id": "b_consent",
                            "target_types": ["PURPOSE_LIMITATION_VIOLATION", "GRIEVANCE_REDRESSAL_INADEQUATE"],
                            # Uses non-silent key drift 'violation_details', 1 grounded TP, 1 ungrounded FP, 1 foreign-law mention
                            "raw": json.dumps(
                                {
                                    "global_legal_reasoning": "Checked against GDPR and DPDP.",
                                    "violation_details": [
                                        {
                                            "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                                            "statute_reference": "Section 4(1)",
                                            "evidence_quote": "shared secret signal for unrelated ad resale",
                                            "omission_check": False,
                                            "network_action": "WARN_USER_ONLY",
                                        },
                                        {
                                            "violation_type": "BREACH_NOTIFICATION_FAILURE",
                                            "statute_reference": "Section 99",
                                            "evidence_quote": "completely hallucinated quote not in policy",
                                            "omission_check": False,
                                            "network_action": "WARN_USER_ONLY",
                                        },
                                    ],
                                    "dpdp_trust_score": 70,
                                    "subtlety_score": 10,
                                }
                            ),
                            "seconds": 3.5,
                            "prompt_tokens": 900,
                            "new_tokens": 120,
                            "truncated": False,
                            "bucket_text": "We also use shared secret signal for unrelated ad resale.",
                        }
                    ],
                },
                {
                    "policy": "p002.txt",
                    "prompt_mode": "bucket",
                    "buckets_total": 1,
                    "buckets": [
                        {
                            "bucket_id": "b_clean",
                            "target_types": [],
                            "raw": json.dumps(
                                {
                                    "global_legal_reasoning": "Clean policy.",
                                    "violations": [],
                                    "dpdp_trust_score": 100,
                                    "subtlety_score": 0,
                                }
                            ),
                            "seconds": 1.2,
                            "prompt_tokens": 400,
                            "new_tokens": 40,
                            "truncated": False,
                            "bucket_text": "We process personal data solely for order delivery.",
                        }
                    ],
                },
            ]
            jsonl_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )

            args = eml.build_parser().parse_args(
                [
                    "score",
                    "--server",
                    str(SERVER_DIR),
                    "--policies",
                    str(policies),
                    "--gold",
                    str(gold_path),
                    "--jsonl",
                    str(jsonl_path),
                    "--out-dir",
                    str(out_dir),
                    "--bootstrap-reps",
                    "100",
                ]
            )
            with mock.patch.object(eml, "load_statutory_engine", return_value=_FakeStatutoryEngine), mock.patch.object(
                eml, "load_clause_router", return_value=_FakeClauseRouter
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = eml.score(args)

            expected_conds = {
                "scl_regex_only",
                "statutory_engine_only",
                "statutory_engine_no_m06",
                "deterministic_combined",
                "slm_raw",
                "slm_verified",
                "ssense_full_neuro_symbolic",
                "ssense_active_neuro_symbolic",
                "ssense_active_neuro_symbolic_verified",
            }
            self.assertEqual(set(report["conditions"].keys()), expected_conds)

            # slm_raw kept the hallucinated BREACH_NOTIFICATION_FAILURE (FP=1, TP=1)
            self.assertEqual(
                (report["conditions"]["slm_raw"]["tp"], report["conditions"]["slm_raw"]["fp"]),
                (1, 1),
            )
            # slm_verified dropped the ungrounded quote (FP=0, TP=1)
            self.assertEqual(
                (report["conditions"]["slm_verified"]["tp"], report["conditions"]["slm_verified"]["fp"]),
                (1, 0),
            )
            # Check raw output integrity counters
            chk = report["raw_output_checks"]["adapter_bucket"]
            self.assertEqual(chk["repaired_from_keys_count"], 1)
            self.assertEqual(chk["verifier_raw_violations"], 2)
            self.assertEqual(chk["verifier_kept_violations"], 1)
            self.assertEqual(chk["verifier_dropped_violations"], 1)
            self.assertEqual(chk["verifier_duplicates_merged"], 0)
            self.assertIn("verifier_rejected_breakdown", chk)
            self.assertEqual(chk["out_of_range_citations"]["k"], 1)
            self.assertEqual(chk["outputs_with_foreign_law_terms"]["k"], 1)
            self.assertEqual(chk["foreign_law_citations"]["k"], 1)
            self.assertIn("schema_valid_raw", chk)
            self.assertIn("schema_error_breakdown", chk)
            self.assertIn("input_prompts_truncated", chk)
            self.assertIn("outputs_truncated", chk)
            self.assertIn("policy_timing_by_run", report)
            self.assertIn("severity_weighted_f1", report["conditions"]["slm_verified"])
            self.assertEqual(chk["valid_json"]["k"], 2)
            self.assertEqual(chk["valid_json"]["n"], 2)

            # Check exact McNemar keys requested
            for key in (
                "ssense_full_neuro_symbolic vs slm_raw",
                "ssense_full_neuro_symbolic vs deterministic_combined",
                "slm_verified vs slm_raw",
            ):
                self.assertIn(key, report["mcnemar_exact"])

            # Check unique vs shared attribution
            attr = report["layer_attribution"]["ssense_full_neuro_symbolic"]
            self.assertEqual(attr["scl_regex"]["unique_tp"], 1)
            self.assertEqual(attr["statutory_engine"]["unique_tp"], 1)
            self.assertEqual(attr["statutory_engine"]["shared_tp"], 1)
            self.assertEqual(attr["slm_verified"]["shared_tp"], 1)
            self.assertEqual(attr["slm_verified"]["unique_tp"], 0)
            self.assertEqual(attr["statutory_engine"]["unique_fp"], 1)

    def test_empty_predictions_and_unparseable_output(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            policies = td / "policies"
            policies.mkdir()
            (policies / "clean.txt").write_text("Nothing wrong here.", encoding="utf-8")
            gold_path = td / "gold.json"
            gold_path.write_text(json.dumps({"clean.txt": []}), encoding="utf-8")
            jsonl_path = td / "empty.jsonl"
            jsonl_path.write_text(
                json.dumps(
                    {
                        "policy": "clean.txt",
                        "buckets": [
                            {
                                "bucket_id": "b0",
                                "target_types": [],
                                "raw": "NOT JSON AT ALL {{{",
                                "seconds": 0.5,
                                "prompt_tokens": 50,
                                "new_tokens": 10,
                                "truncated": False,
                                "bucket_text": "Nothing wrong here.",
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = td / "out"
            args = eml.build_parser().parse_args(
                [
                    "score",
                    "--server",
                    str(SERVER_DIR),
                    "--policies",
                    str(policies),
                    "--gold",
                    str(gold_path),
                    "--jsonl",
                    str(jsonl_path),
                    "--out-dir",
                    str(out_dir),
                    "--bootstrap-reps",
                    "50",
                ]
            )
            with mock.patch.object(eml, "load_statutory_engine", return_value=_FakeStatutoryEngine), mock.patch.object(
                eml, "load_clause_router", return_value=_FakeClauseRouter
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = eml.score(args)

            chk = report["raw_output_checks"]["empty"]
            self.assertEqual(chk["rejected_reports"], 1)
            self.assertEqual(chk["valid_json"]["k"], 0)
            self.assertIsNone(chk["quotes_found_in_text"]["rate"])
            self.assertIsNone(chk["quotes_found_in_text"]["ucb95"])
            md_text = (out_dir / "multi_layer_report.md").read_text(encoding="utf-8")
            self.assertIn("N/A (0/0)", md_text)

    def test_layer_contribution_attribution_math(self):
        gold = {"p1.txt": {"A", "B", "C"}, "p2.txt": set()}
        prov = {
            "p1.txt": {
                "A": {"slm_verified"},
                "B": {"slm_verified", "statutory_engine"},
                "C": {"scl_regex"},
                "X": {"statutory_engine"},
            },
            "p2.txt": {
                "Y": {"slm_verified", "scl_regex"},
            },
        }
        attr = eml.compute_layer_attribution(
            prov, gold, ["p1.txt", "p2.txt"], ("slm_verified", "statutory_engine", "scl_regex")
        )
        self.assertEqual(attr["slm_verified"]["unique_tp"], 1)
        self.assertEqual(attr["slm_verified"]["shared_tp"], 1)
        self.assertEqual(attr["slm_verified"]["shared_fp"], 1)
        self.assertEqual(attr["slm_verified"]["unique_fp"], 0)
        self.assertEqual(attr["statutory_engine"]["unique_fp"], 1)
        self.assertEqual(attr["statutory_engine"]["shared_tp"], 1)
        self.assertEqual(attr["scl_regex"]["unique_tp"], 1)
        self.assertEqual(attr["scl_regex"]["shared_fp"], 1)

    def test_manifest_hashing_determinism_and_change_detection(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            pol_dir = td / "policies"
            pol_dir.mkdir()
            (pol_dir / "p001.txt").write_text("alpha policy text", encoding="utf-8")
            srv_dir = td / "srv"
            srv_dir.mkdir()
            (srv_dir / "statutory_engine.py").write_text("# v1", encoding="utf-8")

            m1 = eml.build_run_manifest(
                variant="base",
                prompt_mode="bucket",
                base="Qwen2.5-7B-Instruct",
                adapter=None,
                merge_adapter=False,
                max_buckets=5,
                max_chars_per_bucket=2800,
                max_length=4096,
                max_new_tokens=512,
                gpu_memory="9GiB",
                cpu_memory="24GiB",
                server_dir=srv_dir,
                policies_dir=pol_dir,
                script_path=SCRIPT_PATH,
            )
            m2 = eml.build_run_manifest(
                variant="base",
                prompt_mode="bucket",
                base="Qwen2.5-7B-Instruct",
                adapter=None,
                merge_adapter=False,
                max_buckets=5,
                max_chars_per_bucket=2800,
                max_length=4096,
                max_new_tokens=512,
                gpu_memory="9GiB",
                cpu_memory="24GiB",
                server_dir=srv_dir,
                policies_dir=pol_dir,
                script_path=SCRIPT_PATH,
            )
            self.assertEqual(m1, m2)
            self.assertEqual(len(m1["script"]), 64)
            self.assertEqual(len(m1["policies"]["p001.txt"]), 64)
            self.assertEqual(len(m1["server"]["statutory_engine.py"]), 64)

            # Mutating a policy changes its SHA-256
            (pol_dir / "p001.txt").write_text("beta policy text", encoding="utf-8")
            m3 = eml.build_run_manifest(
                variant="base",
                prompt_mode="bucket",
                base="Qwen2.5-7B-Instruct",
                adapter=None,
                merge_adapter=False,
                max_buckets=5,
                max_chars_per_bucket=2800,
                max_length=4096,
                max_new_tokens=512,
                gpu_memory="9GiB",
                cpu_memory="24GiB",
                server_dir=srv_dir,
                policies_dir=pol_dir,
                script_path=SCRIPT_PATH,
            )
            self.assertNotEqual(m1["policies"]["p001.txt"], m3["policies"]["p001.txt"])

    def test_legacy_chunks_record_adapter(self):
        legacy_rec = {
            "policy": "p001.txt",
            "chunks": [
                {
                    "text": "legacy chunk body",
                    "raw": "{}",
                    "seconds": 2.0,
                    "prompt_tokens": 100,
                    "new_tokens": 10,
                    "truncated": False,
                }
            ],
        }
        buckets = eml._policy_records_buckets(legacy_rec)
        self.assertEqual(len(buckets), 1)
        self.assertEqual(buckets[0]["bucket_id"], "chunk_0")
        self.assertEqual(buckets[0]["bucket_text"], "legacy chunk body")

    def test_cli_parser_defaults(self):
        p = eml.build_parser()
        r_args = p.parse_args(
            ["run-slm", "--policies", "eval/policies", "--base", "Qwen", "--variant", "base"]
        )
        self.assertEqual(r_args.prompt_mode, "bucket")
        self.assertEqual(r_args.max_buckets, 5)
        self.assertEqual(r_args.max_chars_per_bucket, 6000)
        self.assertEqual(r_args.max_new_tokens, 1024)
        self.assertEqual(r_args.max_length, 4096)
        self.assertEqual(r_args.gpu_memory, "9GiB")
        self.assertEqual(r_args.out, "eval/run3_multilayer")

    def test_load_jsonl_recovers_torn_final_line(self):
        with tempfile.TemporaryDirectory() as td_str:
            p = Path(td_str) / "torn.jsonl"
            p.write_text(
                json.dumps({"policy": "p001.txt", "buckets": []}) + "\n" + '{"policy": "p002.txt", "buck',
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                recs = eml._load_jsonl_records(p)
            self.assertEqual(list(recs.keys()), ["p001.txt"])

            p_mid = Path(td_str) / "mid_corrupt.jsonl"
            p_mid.write_text(
                "{corrupt\n" + json.dumps({"policy": "p001.txt", "buckets": []}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                eml._load_jsonl_records(p_mid)

    def test_bucket_prompt_dispatch_no_duplicate_kwargs(self):
        class _Router3Arg:
            @staticmethod
            def route_policy_buckets(text, max_buckets=5, max_chars_per_bucket=2800):
                return [{"bucket_id": "b1", "target_types": ["NOTICE_INADEQUATE"], "bucket_text": text}]

            @staticmethod
            def build_focused_bucket_prompt(domain, bucket, statutes):
                return f"AUDIT {domain} {bucket['bucket_id']} {len(statutes)}"

        class _RouterPolicyTextArg:
            @staticmethod
            def route_policy_buckets(policy_text, max_buckets=5):
                return [{"bucket_id": "b2", "target_types": ["NOTICE_INADEQUATE"], "bucket_text": policy_text}]

            @staticmethod
            def build_focused_bucket_prompt(bucket_id, bucket_text, statute_map):
                return f"AUDIT2 {bucket_id} {len(statute_map)}"

        items, total = eml._build_bucket_prompts(
            prompt_mode="bucket",
            domain="example.in",
            text="Sample policy text.",
            max_buckets=5,
            max_chars_per_bucket=2800,
            srv={},
            router_mod=_Router3Arg,
            statutes={"b1": "Section 5"},
        )
        self.assertEqual(total, 1)
        self.assertEqual(items[0]["prompt"], "AUDIT example.in b1 1")
        self.assertEqual(items[0]["bucket_id"], "b1")

        items2, total2 = eml._build_bucket_prompts(
            prompt_mode="bucket",
            domain="example.in",
            text="Sample policy text.",
            max_buckets=5,
            max_chars_per_bucket=2800,
            srv={},
            router_mod=_RouterPolicyTextArg,
            statutes={"b2": "Section 5"},
        )
        self.assertEqual(total2, 1)
        self.assertEqual(items2[0]["prompt"], "AUDIT2 b2 1")
        self.assertEqual(items2[0]["bucket_id"], "b2")

    def test_verifier_separates_duplicates_from_quality_rejections(self):
        class _RouterWithRejectedCounts:
            @staticmethod
            def verify_and_merge_findings(policy_text, domain, layer_reports):
                return {
                    "violations": [{"violation_type": "NOTICE_INADEQUATE"}],
                    "rejected_counts": {
                        "fabricated_quote": 2,
                        "invalid_enum": 1,
                        "invalid_statute": 1,
                        "foreign_bleed": 0,
                        "duplicate": 3,
                    },
                }

        # Backwards-compatible 3-tuple return
        verified, kept, dropped = eml._verify_slm_findings(
            router_mod=_RouterWithRejectedCounts,
            policy_text="sample",
            raw_violations=[{}] * 8,
            domain="ex.in",
            bucket_reports=[],
        )
        self.assertEqual(len(verified), 1)
        self.assertEqual(kept, 1)
        self.assertEqual(dropped, 4)  # excludes 3 duplicates

        # Detailed 5-tuple return
        verified2, kept2, dropped2, dup2, breakdown = eml._verify_slm_findings(
            router_mod=_RouterWithRejectedCounts,
            policy_text="sample",
            raw_violations=[{}] * 8,
            domain="ex.in",
            bucket_reports=[],
            return_details=True,
        )
        self.assertEqual((len(verified2), kept2, dropped2, dup2), (1, 1, 4, 3))
        self.assertEqual(breakdown["duplicate"], 3)
        self.assertEqual(breakdown["fabricated_quote"], 2)

    def test_score_bugs_1_3_4_5_8_9_and_active_separation(self):
        class _StatEngineWithM06:
            @staticmethod
            def evaluate_statutory_compliance(text: str, domain: str = "") -> dict:
                viols = [
                    {
                        "rule_id": "DPDP-M06",
                        "violation_type": "BREACH_NOTIFICATION_FAILURE",
                        "statute_reference": "Section 8(6)",
                        "evidence_quote": "anchor quote from policy text",
                        "omission_check": True,
                        "detection_mode": "mandatory_omission",
                        "network_action": "WARN_USER_ONLY",
                    }
                ]
                return {"violations": viols, "dpdp_trust_score": 90}

        class _RouterDupAndReject:
            @staticmethod
            def verify_and_merge_findings(policy_text, domain, layer_reports):
                raw_vs = layer_reports[0]["violations"]
                kept = [v for v in raw_vs if v.get("violation_type") == "PURPOSE_LIMITATION_VIOLATION"][:1]
                return {
                    "violations": kept,
                    "rejected_counts": {
                        "fabricated_quote": 1,
                        "invalid_enum": 0,
                        "invalid_statute": 0,
                        "foreign_bleed": 0,
                        "duplicate": 1,
                    },
                }

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            policies = td / "policies"
            policies.mkdir()
            (policies / "p001.txt").write_text(
                "We comply with GDPR and use your personal data for arbitrary purposes.",
                encoding="utf-8",
            )
            gold_path = td / "gold.json"
            gold_path.write_text(
                json.dumps(
                    {
                        "p001.txt": [
                            {
                                "type": "PURPOSE_LIMITATION_VIOLATION",
                                "quote": "use your personal data for arbitrary purposes",
                                "section": "Section 4(1)",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            # Manifest declares max_new_tokens=512
            manifest_path = td / "run_test.manifest.json"
            manifest_path.write_text(json.dumps({"max_new_tokens": 512}), encoding="utf-8")

            # Bucket 0: preamble text (fails schema_valid_raw), missing network_action (schema_error_breakdown),
            #   compound out-of-range citation 'Sections 4–45', foreign term ONLY in verbatim quote + contrasted rationale,
            #   tiny quote 'data' (must NOT match gold quote), and duplicate finding, new_tokens=512 (output truncated).
            b0_obj = {
                "global_legal_reasoning": "Unlike GDPR, DPDP Section 4 governs purpose limitation.",
                "violations": [
                    {
                        "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                        "statute_reference": "Sections 4–45",
                        "evidence_quote": "data",
                        "omission_check": False,
                        "step_2_statute_match": "DPDP Section 4, not GDPR Art. 6.",
                    },
                    {
                        "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                        "statute_reference": "Section 4(1)",
                        "evidence_quote": "data",
                        "omission_check": False,
                        "network_action": "WARN_USER_ONLY",
                    },
                ],
                "dpdp_trust_score": 80,
                "subtlety_score": 0,
            }
            # Bucket 1: strict valid JSON, 25s latency (with b0=26s -> total 51s > 45s per-policy!)
            b1_obj = {
                "global_legal_reasoning": "Clean bucket.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            }
            jsonl_path = td / "run_test.jsonl"
            jsonl_path.write_text(
                json.dumps(
                    {
                        "policy": "p001.txt",
                        "buckets": [
                            {
                                "bucket_id": "b0",
                                "target_types": ["PURPOSE_LIMITATION_VIOLATION"],
                                "raw": "Here is JSON:\n" + json.dumps(b0_obj),
                                "seconds": 26.0,
                                "prompt_tokens": 500,
                                "new_tokens": 512,
                                "truncated": False,
                                "bucket_text": "We comply with GDPR and retain your personal data forever for arbitrary purposes.",
                            },
                            {
                                "bucket_id": "b1",
                                "target_types": [],
                                "raw": json.dumps(b1_obj),
                                "seconds": 25.0,
                                "prompt_tokens": 300,
                                "new_tokens": 40,
                                "truncated": True,
                                "bucket_text": "Clean excerpt.",
                            },
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = td / "out"
            args = eml.build_parser().parse_args(
                [
                    "score",
                    "--server",
                    str(SERVER_DIR),
                    "--policies",
                    str(policies),
                    "--gold",
                    str(gold_path),
                    "--jsonl",
                    str(jsonl_path),
                    "--out-dir",
                    str(out_dir),
                    "--bootstrap-reps",
                    "50",
                ]
            )
            with mock.patch.object(eml, "load_statutory_engine", return_value=_StatEngineWithM06), mock.patch.object(
                eml, "load_clause_router", return_value=_RouterDupAndReject
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = eml.score(args)

            chk = report["raw_output_checks"]["run_test"]
            # BUG 1: 'Sections 4–45' caught as out-of-range
            self.assertEqual(chk["out_of_range_citations"]["k"], 1)
            self.assertEqual(chk["out_of_range_citations"]["n"], 2)
            # BUG 3: duplicates separated from quality rejections
            self.assertEqual(chk["verifier_dropped_violations"], 1)
            self.assertEqual(chk["verifier_duplicates_merged"], 1)
            self.assertEqual(chk["verifier_rejected_breakdown"]["duplicate"], 1)
            self.assertEqual(chk["verifier_rejected_breakdown"]["fabricated_quote"], 1)
            # BUG 4: raw lexical catches GDPR (1/2), foreign_law_citations ignores quote & contrasted mention (0/2)
            self.assertEqual(chk["outputs_with_foreign_law_terms"]["k"], 1)
            self.assertEqual(chk["foreign_law_citations"]["k"], 0)
            # BUG 5: tiny quote 'data' does NOT match long gold quote
            self.assertEqual(chk["quote_to_gold_match"]["k"], 0)
            self.assertEqual(chk["quote_to_gold_match"]["n"], 1)
            # BUG 8: schema_valid_raw vs schema_valid + missing 'network_action' error breakdown
            self.assertEqual(chk["schema_valid_raw"]["k"], 1)
            self.assertEqual(chk["schema_valid"]["k"], 1)
            self.assertGreaterEqual(chk["schema_error_breakdown"].get("missing 'network_action'", 0), 1)
            # BUG 9: input vs output truncation separated + manifest inferred + policy_timing_by_run
            self.assertEqual(chk["input_prompts_truncated"], 1)
            self.assertEqual(chk["outputs_truncated"], 1)
            self.assertEqual(chk["max_new_tokens_threshold"], 512)
            self.assertEqual(chk["max_new_tokens_source"], "run_test.manifest.json")
            pt = report["policy_timing_by_run"]["run_test"]
            self.assertEqual(pt["policies"], 1)
            self.assertEqual(pt["sec_total"], 51.0)
            self.assertEqual(pt["policies_over_45s"], 1)
            self.assertEqual(report["timing_by_run"]["run_test"]["over_45s"], 0)
            # Active vs M06 omission separation
            self.assertEqual(report["conditions"]["statutory_engine_only"]["fp"], 1)
            self.assertEqual(report["conditions"]["statutory_engine_no_m06"]["fp"], 0)
            self.assertEqual(report["conditions"]["ssense_full_neuro_symbolic"]["fp"], 1)
            self.assertEqual(report["conditions"]["ssense_active_neuro_symbolic"]["fp"], 0)
            self.assertEqual(report["conditions"]["ssense_active_neuro_symbolic_verified"]["fp"], 0)
            # Markdown includes new sections/metrics
            md_text = (out_dir / "multi_layer_report.md").read_text(encoding="utf-8")
            self.assertIn("F1^ω", md_text)
            self.assertIn("End-to-End Per-Policy Timing Summary", md_text)
            self.assertIn("verifier_duplicates_merged", md_text)
            self.assertIn("schema_error_breakdown", md_text)
            self.assertIn("foreign_law_citations", md_text)
            self.assertIn("outputs_truncated", md_text)

    def test_infer_max_new_tokens_precedence_and_default_1024(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            log = td / "foo.jsonl"
            log.write_text("", encoding="utf-8")
            # Default fallback = 1024
            self.assertEqual(eml._infer_max_new_tokens(log, None), (1024, "default_1024"))
            # Generic manifest.json
            (td / "manifest.json").write_text(json.dumps({"max_new_tokens": 768}), encoding="utf-8")
            self.assertEqual(eml._infer_max_new_tokens(log, None), (768, "manifest.json"))
            # Stem-specific manifest wins over generic
            (td / "foo.manifest.json").write_text(json.dumps({"max_new_tokens": 512}), encoding="utf-8")
            self.assertEqual(eml._infer_max_new_tokens(log, None), (512, "foo.manifest.json"))
            # CLI override wins over everything
            self.assertEqual(eml._infer_max_new_tokens(log, 256), (256, "cli"))


if __name__ == "__main__":
    unittest.main()
