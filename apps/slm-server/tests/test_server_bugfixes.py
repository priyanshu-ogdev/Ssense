#!/usr/bin/env python3
"""
test_server_bugfixes.py — Targeted unit tests for Option A slm-server bugfixes.

Designed to run with zero GPU / vLLM requirement (works with both pytest and
`python -m unittest`). Uses AST extraction mirroring ml/evals/run_real_eval.py
so production functions are tested directly AND their eval-harness AST-pull
compatibility is simultaneously verified.
"""

import ast
import asyncio
import importlib.util
import ipaddress
import json
import logging
import re
import sys
import types
import typing
import unittest
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVER_DIR.parent.parent
SCHEMA_PATH = REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json"

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _pull(path: Path, names: List[str], env: Dict[str, Any]) -> Dict[str, Any]:
    """Execute only the named top-level definitions of a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keep, found = [], set()
    for node in tree.body:
        ids = (
            [node.name]
            if hasattr(node, "name")
            else [
                t.id
                for t in getattr(node, "targets", [getattr(node, "target", None)])
                if isinstance(t, ast.Name)
            ]
        )
        if set(ids) & set(names):
            keep.append(node)
            found |= set(ids)
    missing = set(names) - found
    if missing:
        raise AssertionError(f"{path}: missing definitions {sorted(missing)}")
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), env)
    return env


def _load_schema() -> Dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _load_audit_corrector():
    spec = importlib.util.spec_from_file_location("audit_corrector_test", SERVER_DIR / "audit_corrector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_main_parts(profile: str = "hybrid") -> Dict[str, Any]:
    """Load main.py functions using the exact globals run_real_eval.py provides."""
    env: Dict[str, Any] = {
        "__name__": "main_parts",
        "re": re,
        "json": json,
        "uuid": uuid,
        "asyncio": asyncio,
        "Path": Path,
        "logger": logging.getLogger("srv_test"),
        "COMPUTE_PROFILE": profile,
        **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")},
    }
    _pull(
        SERVER_DIR / "main.py",
        [
            "_DPDP_KEYWORD_PATTERNS",
            "_SENTENCE_ABBREVIATIONS",
            "_split_into_sentences",
            "chunk_policy_text",
            "select_operative_chunks",
            "recombine_audit_reports",
            "_DPDP_VIOLATION_TAXONOMY",
            "_build_audit_prompt",
            "translate_audit_for_prompt",
            "_run_inference",
        ],
        env,
    )
    return env


def _load_security_parts() -> Dict[str, Any]:
    import jsonschema

    env: Dict[str, Any] = {
        "__name__": "security_parts",
        "re": re,
        "json": json,
        "math": __import__("math"),
        "Counter": __import__("collections").Counter,
        "Path": Path,
        "jsonschema": jsonschema,
        "SCHEMA_PATH": SCHEMA_PATH,
        "_SCHEMA_CACHE": None,
        "MAX_POLICY_CHARS": 64000,
        "MAX_PROMPT_CHARS": 1024,
        **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")},
    }
    _pull(
        SERVER_DIR / "security.py",
        [
            "DISTILLATION_KEYWORDS",
            "JAILBREAK_PATTERNS",
            "DELIMITER_HIJACK",
            "COMBINED_THREAT_REGEX",
            "_calculate_shannon_entropy",
            "get_dpdp_schema",
            "repair_json_string",
            "validate_and_repair_report",
        ],
        env,
    )
    return env


def _load_stop_and_validator():
    """AST-pull StopAtClosingBrace (exact eval contract: only torch & json)
    and ProductionAsyncEngine._validate_audit_json."""
    fake_torch = types.SimpleNamespace(LongTensor=object, FloatTensor=object)
    stop_env: Dict[str, Any] = {"torch": fake_torch, "json": json}
    _pull(SERVER_DIR / "engine.py", ["StopAtClosingBrace"], stop_env)

    # Extract _validate_audit_json method from ProductionAsyncEngine without importing torch/peft
    tree = ast.parse((SERVER_DIR / "engine.py").read_text(encoding="utf-8"))
    val_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ProductionAsyncEngine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_validate_audit_json":
                    # Drop @staticmethod decorator to call as plain function
                    item_copy = ast.FunctionDef(
                        name=item.name,
                        args=item.args,
                        body=item.body,
                        decorator_list=[],
                        returns=item.returns,
                    )
                    ast.fix_missing_locations(item_copy)
                    val_node = item_copy
                    break
    if val_node is None:
        raise AssertionError("ProductionAsyncEngine._validate_audit_json not found")
    val_env: Dict[str, Any] = {
        "json": json,
        "Optional": Optional,
        "Dict": Dict,
        "Any": Any,
        "StopAtClosingBrace": stop_env["StopAtClosingBrace"],
    }
    exec(compile(ast.Module(body=[val_node], type_ignores=[]), str(SERVER_DIR / "engine.py"), "exec"), val_env)
    return stop_env["StopAtClosingBrace"], val_env["_validate_audit_json"]


class _FakeTokenizer:
    """Character-level toy tokenizer for deterministic StopAtClosingBrace testing."""

    def __init__(self, text: str):
        self.text = text

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.text[i] for i in ids if 0 <= i < len(self.text))


def _make_fake_input_ids(prompt_len: int, text: str):
    class _Seq:
        def __init__(self, data):
            self._data = data

        def __len__(self):
            return len(self._data)

        def __getitem__(self, item):
            return _Seq(self._data[item]) if isinstance(item, slice) else self._data[item]

        def tolist(self):
            return list(self._data)

    class _Batch:
        def __init__(self, seq):
            self._seq = seq

        def __getitem__(self, key):
            _, sl = key
            return _Seq(self._seq[sl])

    return _Batch(list(range(prompt_len)) + list(range(len(text))))


# ═══════════════════════════════════════════════════════════════════
# 1. 26-TYPE TAXONOMY & PROMPT CONTRACT
# ═══════════════════════════════════════════════════════════════════
class TestTaxonomyAndPrompt(unittest.TestCase):
    def test_taxonomy_contains_all_26_schema_enums(self):
        schema = _load_schema()
        expected = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
        self.assertEqual(len(expected), 26)
        srv = _load_main_parts("hybrid")
        taxonomy = srv["_DPDP_VIOLATION_TAXONOMY"]
        missing = [vt for vt in expected if vt not in taxonomy]
        self.assertEqual(missing, [], f"Missing enums in _DPDP_VIOLATION_TAXONOMY: {missing}")

        prompt = srv["_build_audit_prompt"]("example.com", "We retain personal data indefinitely.", prompt_mode="structured")
        for vt in expected:
            self.assertIn(vt, prompt)
        # Ensure all 5 network_action enums appear
        net_actions = schema["properties"]["violations"]["items"]["properties"]["network_action"]["enum"]
        for na in net_actions:
            self.assertIn(na, taxonomy)

    def test_build_audit_prompt_preserves_full_chunk_without_premature_clip(self):
        srv = _load_main_parts("hybrid")
        marker = "END_CLAUSE_MARKER_DPDP_SECTION_16"
        policy = ("We process user data responsibly. " * 90) + marker  # ~3100 chars
        self.assertLess(len(policy), 3600)
        prompt = srv["_build_audit_prompt"]("example.com", policy)
        self.assertIn(marker, prompt)


# ═══════════════════════════════════════════════════════════════════
# 2. STOP AT CLOSING BRACE & HYBRID JSON VALIDATION
# ═══════════════════════════════════════════════════════════════════
class TestStopAtClosingBraceAndValidation(unittest.TestCase):
    def test_stops_ignoring_braces_inside_string_literals(self):
        StopAtClosingBrace, _ = _load_stop_and_validator()
        payload = json.dumps({
            "global_legal_reasoning": "Template uses {user_id} and {unclosed_brace and }} markers.",
            "violations": [],
            "dpdp_trust_score": 100,
            "subtlety_score": 0,
        })
        tok = _FakeTokenizer(payload)
        stopper = StopAtClosingBrace(tok, prompt_len=10)
        # Stop BEFORE the final brace (even though string contains '}}')
        mid_brace = payload.index("}}") + 2
        self.assertFalse(stopper(_make_fake_input_ids(10, payload[:mid_brace]), None))
        # Now feed full JSON object
        self.assertTrue(stopper(_make_fake_input_ids(10, payload), None))

    def test_handles_escaped_quotes_and_trailing_escaped_backslash(self):
        StopAtClosingBrace, _ = _load_stop_and_validator()
        payload = (
            '{"global_legal_reasoning": "Path C:\\\\users\\\\} and quote \\"}\\" tested.", '
            '"violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}'
        )
        tok = _FakeTokenizer(payload)
        stopper = StopAtClosingBrace(tok, prompt_len=5)
        self.assertTrue(stopper(_make_fake_input_ids(5, payload), None))

    def test_handles_prefill_continuation_with_brace_in_first_string(self):
        StopAtClosingBrace, validate_audit_json = _load_stop_and_validator()
        # Prompt ended with '{\n', so model output omits the leading '{'
        continuation = (
            '"global_legal_reasoning": "Uses template {session_id}", '
            '"violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}'
        )
        tok = _FakeTokenizer(continuation)
        stopper = StopAtClosingBrace(tok, prompt_len=5)
        self.assertTrue(stopper(_make_fake_input_ids(5, continuation), None))

        ok, normalized, err = validate_audit_json(continuation, schema=_load_schema())
        self.assertTrue(ok, err)
        parsed = json.loads(normalized)
        self.assertEqual(parsed["global_legal_reasoning"], "Uses template {session_id}")
        self.assertEqual(parsed["dpdp_trust_score"], 100)

    def test_handles_markdown_fence_and_trailing_garbage(self):
        StopAtClosingBrace, validate_audit_json = _load_stop_and_validator()
        raw = (
            '```json\n'
            '{"global_legal_reasoning": "Clean policy.", "violations": [], '
            '"dpdp_trust_score": 100, "subtlety_score": 0}\n'
            '```\nExtra trailing {broken text'
        )
        ok, normalized, err = validate_audit_json(raw, schema=_load_schema())
        self.assertTrue(ok, err)
        self.assertEqual(json.loads(normalized)["dpdp_trust_score"], 100)

        # Fenced prefill continuation omitting leading '{'
        fenced_prefill = (
            '```json\n'
            '"global_legal_reasoning": "Clean {id}.", "violations": [], '
            '"dpdp_trust_score": 100, "subtlety_score": 0}\n'
            '```'
        )
        tok = _FakeTokenizer(fenced_prefill)
        stopper = StopAtClosingBrace(tok, prompt_len=5)
        self.assertTrue(stopper(_make_fake_input_ids(5, fenced_prefill), None))
        ok2, norm2, err2 = validate_audit_json(fenced_prefill, schema=_load_schema())
        self.assertTrue(ok2, err2)
        self.assertEqual(json.loads(norm2)["global_legal_reasoning"], "Clean {id}.")

    def test_does_not_stop_on_unrelated_json_dict(self):
        StopAtClosingBrace, validate_audit_json = _load_stop_and_validator()
        unrelated = '{"status": "ok", "unrelated_key": "value with padding here"}'
        tok = _FakeTokenizer(unrelated)
        stopper = StopAtClosingBrace(tok, prompt_len=5)
        self.assertFalse(stopper(_make_fake_input_ids(5, unrelated), None))

        ok, _, err = validate_audit_json(unrelated, schema=_load_schema())
        self.assertFalse(ok)
        self.assertIn("Schema validation failed", err)

    def test_validate_audit_json_rejects_truncated_output(self):
        _, validate_audit_json = _load_stop_and_validator()
        truncated = '{"global_legal_reasoning": "Analysis started", "violations": [{"violation_type": "NOTICE_INADEQUATE"'
        ok, _, err = validate_audit_json(truncated, schema=_load_schema())
        self.assertFalse(ok)
        self.assertIn("Truncated", err)


# ═══════════════════════════════════════════════════════════════════
# 3. SECURITY.PY REPAIR & HONEST VALIDATION
# ═══════════════════════════════════════════════════════════════════
class TestSecurityRepairAndValidation(unittest.TestCase):
    def test_unparseable_garbage_raises_instead_of_fake_score_50(self):
        sec = _load_security_parts()
        with self.assertRaises(ValueError):
            sec["validate_and_repair_report"]("not valid json at all <<<")

    def test_empty_json_object_raises_instead_of_fake_score_100(self):
        sec = _load_security_parts()
        with self.assertRaises(ValueError):
            sec["validate_and_repair_report"]("{}")

    def test_empty_evidence_quote_drops_violation_instead_of_fabricating(self):
        sec = _load_security_parts()
        raw = json.dumps({
            "global_legal_reasoning": "Checked policy.",
            "violations": [
                {
                    "violation_type": "NOTICE_INADEQUATE",
                    "statute_reference": "Section 5(1)",
                    "evidence_quote": "   ",
                    "network_action": "WARN_USER_ONLY",
                }
            ],
            "dpdp_trust_score": 80,
            "subtlety_score": 10,
        })
        report = sec["validate_and_repair_report"](raw)
        self.assertEqual(report["violations"], [])

    def test_null_and_non_string_evidence_quote_dropped(self):
        sec = _load_security_parts()
        raw = json.dumps({
            "global_legal_reasoning": "Checked policy.",
            "violations": [
                {
                    "violation_type": "NOTICE_INADEQUATE",
                    "statute_reference": "Section 5(1)",
                    "evidence_quote": None,
                    "network_action": "WARN_USER_ONLY",
                },
                {
                    "violation_type": "NOTICE_INADEQUATE",
                    "statute_reference": "Section 5(1)",
                    "evidence_quote": 12345,
                    "network_action": "WARN_USER_ONLY",
                },
            ],
            "dpdp_trust_score": 80,
            "subtlety_score": 10,
        })
        report = sec["validate_and_repair_report"](raw)
        self.assertEqual(report["violations"], [])

    def test_trailing_stray_brace_and_fenced_prefill_continuation(self):
        sec = _load_security_parts()
        with_stray = (
            '{"global_legal_reasoning":"ok","violations":[],"dpdp_trust_score":100,"subtlety_score":0} extra }'
        )
        parsed = sec["validate_and_repair_report"](with_stray)
        self.assertEqual(parsed["dpdp_trust_score"], 100)
        self.assertEqual(parsed["global_legal_reasoning"], "ok")

        fenced_prefill = (
            '```json\n"global_legal_reasoning":"ok {x}","violations":[],"dpdp_trust_score":100,"subtlety_score":0}\n```'
        )
        parsed_fp = sec["validate_and_repair_report"](fenced_prefill)
        self.assertEqual(parsed_fp["dpdp_trust_score"], 100)
        self.assertEqual(parsed_fp["global_legal_reasoning"], "ok {x}")

    def test_unknown_violation_type_is_dropped_not_remapped_to_purpose_limitation(self):
        sec = _load_security_parts()
        raw = json.dumps({
            "global_legal_reasoning": "Checked policy.",
            "violations": [
                {
                    "violation_type": "TOTALLY_HALLUCINATED_TYPE",
                    "statute_reference": "Section 99",
                    "evidence_quote": "We collect your preferences for ordering.",
                    "network_action": "WARN_USER_ONLY",
                }
            ],
            "dpdp_trust_score": 90,
            "subtlety_score": 0,
        })
        report = sec["validate_and_repair_report"](raw)
        self.assertEqual(report["violations"], [])

    def test_omission_dropped_before_hallucination_gate(self):
        sec = _load_security_parts()
        raw = json.dumps({
            "global_legal_reasoning": "Checked policy.",
            "violations": [
                {
                    "violation_type": "NOTICE_INADEQUATE",
                    "statute_reference": "Section 5(1)",
                    "omission_check": True,
                    "evidence_quote": "Does not mention itemized notice.",
                    "network_action": "WARN_USER_ONLY",
                }
            ],
            "dpdp_trust_score": 100,
            "subtlety_score": 0,
        })
        report = sec["validate_and_repair_report"](raw)
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["dpdp_trust_score"], 100)

    def test_repair_json_handles_trailing_backslash_and_dangling_colon(self):
        sec = _load_security_parts()
        # Trailing backslash inside an open string
        repaired_bs = sec["repair_json_string"]('{"a": "foo\\')
        self.assertEqual(json.loads(repaired_bs)["a"], "foo")

        # Dangling colon after key
        repaired_col = sec["repair_json_string"]('{"a": "ok", "b":')
        parsed_col = json.loads(repaired_col)
        self.assertEqual(parsed_col["a"], "ok")
        self.assertIsNone(parsed_col["b"])

        # Prefill continuation with brace inside string value
        cont = '"global_legal_reasoning": "Has {token}", "violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}'
        parsed_cont = sec["validate_and_repair_report"](cont)
        self.assertEqual(parsed_cont["global_legal_reasoning"], "Has {token}")


# ═══════════════════════════════════════════════════════════════════
# 4. AUDIT_CORRECTOR.PY NEGATION, SAFE HARBORS & INCOMPLETE REPORTS
# ═══════════════════════════════════════════════════════════════════
class TestAuditCorrector(unittest.TestCase):
    def setUp(self):
        self.scl = _load_audit_corrector()
        self.clean = {
            "global_legal_reasoning": "Clean policy.",
            "violations": [],
            "dpdp_trust_score": 100,
            "subtlety_score": 0,
        }

    def test_negations_do_not_trigger_false_positives(self):
        benign_texts = [
            "We do not knowingly track children or minors without verifiable parental consent.",
            "We never retain your personal data indefinitely after purpose completion.",
            "We do not, under any circumstances, retain your information permanently.",
            "We are prohibited from collecting biometric facial data without explicit opt-in.",
            "We do not say that by continuing to browse, you agree to all terms.",
        ]
        for text in benign_texts:
            with self.subTest(text=text):
                res = self.scl.apply_statutory_compliance_layer(dict(self.clean), text, "safe.com")
                self.assertEqual(res["violations"], [], f"False positive on: {text}")
                self.assertEqual(res["dpdp_trust_score"], 100)

    def test_statutory_safe_harbors_respected(self):
        safe_harbor_texts = [
            "We retain transaction records permanently as required under PMLA and RBI regulations.",
            "Financial records are retained indefinitely to comply with SEBI and Income Tax Act obligations.",
            "We do not delete your records while a statutory obligation or court order applies.",
            "We may store anonymised and aggregated statistical data indefinitely for analytics.",
            "If we learn we collected data from a child without parental consent, we will promptly delete it.",
        ]
        for text in safe_harbor_texts:
            with self.subTest(text=text):
                res = self.scl.apply_statutory_compliance_layer(dict(self.clean), text, "bank.in")
                self.assertEqual(res["violations"], [], f"Safe harbor falsely flagged: {text}")

    def test_cross_border_negative_list_model(self):
        # Routine international transfer is permitted under DPDP Sec 16 unless restricted
        benign = "We transfer your personal data to international cloud service providers under standard safeguards."
        res_b = self.scl.apply_statutory_compliance_layer(dict(self.clean), benign, "cloud.in")
        self.assertEqual(res_b["violations"], [])

        # Restricted / non-notified or indefinite broker transfer IS flagged
        bad_1 = "We transfer your personal data to non-notified jurisdictions."
        res_1 = self.scl.apply_statutory_compliance_layer(dict(self.clean), bad_1, "bad1.com")
        self.assertEqual([v["violation_type"] for v in res_1["violations"]], ["CROSS_BORDER_TRANSFER_VIOLATION"])

        bad_2 = "We transfer your personal data indefinitely to foreign marketing brokers."
        res_2 = self.scl.apply_statutory_compliance_layer(dict(self.clean), bad_2, "bad2.com")
        self.assertEqual([v["violation_type"] for v in res_2["violations"]], ["CROSS_BORDER_TRANSFER_VIOLATION"])

    def test_in_the_event_that_does_not_mask_retention_violation(self):
        text = "In the event that you close your account, we retain your personal data indefinitely."
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), text, "sticky.com")
        self.assertEqual([v["violation_type"] for v in res["violations"]], ["DATA_RETENTION_LIMIT_EXCEEDED"])

    def test_multi_paragraph_does_not_create_false_child_match(self):
        text = (
            "We collect your personal data for orders.\n\n"
            "Children\n"
            "We prohibit tracking without verifiable parental consent."
        )
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), text, "shop.in")
        self.assertEqual(res["violations"], [])

    def test_evidence_quote_is_verbatim_and_word_aligned(self):
        text = "As part of normal operations, we retain your personal data indefinitely for internal archives."
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), text, "quote.com")
        self.assertEqual(len(res["violations"]), 1)
        q = res["violations"][0]["evidence_quote"]
        self.assertIn(q, text)
        self.assertNotIn("...", q)

    def test_incomplete_report_preserves_none_score_while_surfacing_evidence(self):
        timeout_report = {
            "audit_status": "timeout",
            "audit_error": "timed out",
            "global_legal_reasoning": "Audit did not complete.",
            "violations": [],
            "dpdp_trust_score": None,
            "subtlety_score": None,
        }
        text = "We retain your personal data indefinitely."
        res = self.scl.apply_statutory_compliance_layer(timeout_report, text, "slow.com")
        self.assertEqual(res["audit_status"], "timeout")
        self.assertIsNone(res["dpdp_trust_score"])
        self.assertEqual(len(res["violations"]), 1)
        self.assertEqual(res["violations"][0]["violation_type"], "DATA_RETENTION_LIMIT_EXCEEDED")

    def test_severity_deductions_match_recombine_audit_reports(self):
        src = (SERVER_DIR / "main.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        recombine_dict = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "recombine_audit_reports":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            if isinstance(t, ast.Name) and t.id == "SEVERITY_DEDUCTIONS":
                                recombine_dict = ast.literal_eval(sub.value)
        self.assertEqual(self.scl._SEVERITY_DEDUCTIONS, recombine_dict)


# ═══════════════════════════════════════════════════════════════════
# 5. RECOMBINE, COVERAGE METADATA & TIMEOUT/ERROR HONESTY
# ═══════════════════════════════════════════════════════════════════
class TestRecombineAndRunInference(unittest.TestCase):
    def test_recombine_dedups_same_quote_and_preserves_distinct_quotes(self):
        srv = _load_main_parts("hybrid")
        chunks = [
            {
                "global_legal_reasoning": "Found child issue.",
                "dpdp_trust_score": 85,
                "subtlety_score": 0,
                "violations": [
                    {
                        "violation_type": "CHILD_CONSENT_VIOLATION",
                        "statute_reference": "Section 9",
                        "evidence_quote": "We track children without parental consent.",
                        "omission_check": False,
                    },
                    {
                        "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                        "statute_reference": "Section 4",
                        "evidence_quote": "We sell user profiles to data brokers.",
                        "omission_check": False,
                    },
                ],
            },
            {
                "global_legal_reasoning": "Overlap caught same child issue + new purpose issue.",
                "dpdp_trust_score": 70,
                "subtlety_score": None,  # must not crash max()
                "violations": [
                    {
                        "violation_type": "CHILD_CONSENT_VIOLATION",
                        "statute_reference": "Section 9(1)",
                        "evidence_quote": "We track children without parental consent!",
                        "omission_check": False,
                    },
                    {
                        "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                        "statute_reference": "Section 4",
                        "evidence_quote": "We reuse health records for unrelated ads.",
                        "omission_check": False,
                    },
                ],
            },
        ]
        merged = srv["recombine_audit_reports"](chunks, "test.com")
        self.assertEqual(len(merged["violations"]), 3)
        # Must NOT fabricate subtlety_score=75 when max is 0
        self.assertEqual(merged["subtlety_score"], 0)
        # 100 - (15 + 15 + 15) = 55
        self.assertEqual(merged["dpdp_trust_score"], 55)

    def test_translate_audit_for_prompt_is_honest_on_incomplete_reports(self):
        srv = _load_main_parts("hybrid")
        msg = srv["translate_audit_for_prompt"]({
            "audit_status": "timeout",
            "audit_error": "timed out after 120s",
            "dpdp_trust_score": None,
            "violations": [],
        })
        self.assertIn("incomplete", msg.lower())
        self.assertIn("timeout", msg.lower())
        self.assertNotIn("None/100", msg)
        self.assertNotIn("50/100", msg)

    def _run_with_mock_engine(self, text: str, max_chunks: int, fake_generate):
        scl = _load_audit_corrector()
        sec = _load_security_parts()
        srv = _load_main_parts("hybrid")
        srv.update({
            "AUDIT_MAX_TOKENS": 1024,
            "AUDIT_CHUNK_TIMEOUT_S": 1.0,
            "_audit_max_chunks_for_profile": lambda: max_chunks,
            "_get_audit_chunk_semaphore": lambda: asyncio.Semaphore(4),
            "get_dpdp_schema": sec["get_dpdp_schema"],
            "validate_and_repair_report": sec["validate_and_repair_report"],
            "apply_statutory_compliance_layer": scl.apply_statutory_compliance_layer,
            "llm_engine": types.SimpleNamespace(generate_audit=fake_generate),
        })
        return asyncio.run(srv["_run_inference"]("example.com", text, raw_policy_for_scl=text))

    def test_timeout_returns_explicit_timeout_status_and_none_score(self):
        async def _slow(**kwargs):
            await asyncio.sleep(5.0)
            return "{}"

        report = self._run_with_mock_engine("We process your personal data for orders.", 1, _slow)
        self.assertEqual(report["audit_status"], "timeout")
        self.assertIsNone(report["dpdp_trust_score"])
        self.assertIsNone(report["subtlety_score"])
        self.assertEqual(report["coverage"]["chunks_timed_out"], 1)
        self.assertFalse(report["coverage_complete"])

    def test_engine_error_returns_explicit_error_status_and_none_score(self):
        async def _boom(**kwargs):
            raise RuntimeError("CUDA OOM")

        report = self._run_with_mock_engine("We process your personal data for orders.", 1, _boom)
        self.assertEqual(report["audit_status"], "error")
        self.assertIsNone(report["dpdp_trust_score"])
        self.assertIn("CUDA OOM", report["audit_error"])
        self.assertEqual(report["coverage"]["chunks_failed"], 1)

    def test_partial_coverage_exposes_truncated_metadata(self):
        async def _clean(**kwargs):
            return json.dumps({
                "global_legal_reasoning": "Clean section.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            })

        long_policy = "\n\n".join(
            [f"Section {i}. " + ("We collect order data with explicit consent. " * 40) for i in range(4)]
        )
        report = self._run_with_mock_engine(long_policy, 1, _clean)
        self.assertEqual(report["audit_status"], "partial")
        self.assertGreater(report["chunks_total"], 1)
        self.assertEqual(report["chunks_audited"], 1)
        self.assertFalse(report["coverage_complete"])
        self.assertTrue(report["truncated"])
        self.assertEqual(report["coverage"]["chunks_skipped"], report["chunks_total"] - 1)

    def test_partial_chunk_failure_returns_incomplete_status(self):
        calls = {"n": 0}

        async def _flaky(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("second chunk failed")
            return json.dumps({
                "global_legal_reasoning": "Clean section.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            })

        two_chunks = "\n\n".join(
            [f"Section {i}. " + ("We collect order data with explicit consent. " * 80) for i in range(2)]
        )
        report = self._run_with_mock_engine(two_chunks, 5, _flaky)
        self.assertEqual(report["audit_status"], "incomplete")
        self.assertGreaterEqual(report["coverage"]["chunks_succeeded"], 1)
        self.assertEqual(report["coverage"]["chunks_succeeded"], report["chunks_total"] - 1)
        self.assertEqual(report["coverage"]["chunks_failed"], 1)
        self.assertFalse(report["coverage_complete"])

    def test_empty_policy_returns_incomplete_without_fake_score_100(self):
        async def _never(**kwargs):
            raise AssertionError("Should not invoke model on empty text")

        report = self._run_with_mock_engine("", 1, _never)
        self.assertEqual(report["audit_status"], "incomplete")
        self.assertIsNone(report["dpdp_trust_score"])

    def test_main_imports_secrets_and_no_bogus_await_on_sync_user_store(self):
        src = (SERVER_DIR / "main.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = {
            alias.name
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertIn("secrets", imported)
        for node in ast.walk(tree):
            if isinstance(node, ast.Await) and isinstance(node.value, ast.Call):
                func = node.value.func
                if isinstance(func, ast.Attribute) and func.attr == "get_user_by_api_key":
                    self.fail("Found bogus `await` on synchronous user_store.get_user_by_api_key")


# ═══════════════════════════════════════════════════════════════════
# 6. RAG_ENGINE & POLICY_FETCHER EDGE CASES
# ═══════════════════════════════════════════════════════════════════
class TestRagAndPolicyFetcherEdgeCases(unittest.TestCase):
    def test_fast_top_k_handles_zero_and_empty(self):
        import numpy as np

        env: Dict[str, Any] = {"np": np}
        _pull(SERVER_DIR / "rag_engine.py", ["fast_top_k"], env)
        fast_top_k = env["fast_top_k"]
        self.assertEqual(len(fast_top_k(np.array([1.0, 2.0, 3.0]), 0)), 0)
        self.assertEqual(len(fast_top_k(np.array([1.0, 2.0, 3.0]), -2)), 0)
        self.assertEqual(len(fast_top_k(np.array([]), 5)), 0)
        self.assertEqual(list(fast_top_k(np.array([0.2, 0.9, 0.5]), 2)), [1, 2])

    def test_is_blocked_ip_handles_ipv4_mapped_ipv6(self):
        env: Dict[str, Any] = {"ipaddress": ipaddress}
        _pull(SERVER_DIR / "policy_fetcher.py", ["_is_blocked_ip"], env)
        _is_blocked_ip = env["_is_blocked_ip"]
        self.assertTrue(_is_blocked_ip(ipaddress.ip_address("::ffff:127.0.0.1")))
        self.assertTrue(_is_blocked_ip(ipaddress.ip_address("::ffff:169.254.169.254")))
        self.assertTrue(_is_blocked_ip(ipaddress.ip_address("::ffff:10.0.0.1")))
        self.assertFalse(_is_blocked_ip(ipaddress.ip_address("93.184.216.34")))


if __name__ == "__main__":
    unittest.main()
