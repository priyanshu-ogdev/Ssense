#!/usr/bin/env python3
"""
test_backend_hardening.py — Targeted tests for backend security, neuro-symbolic
SCL rules, policy_fetcher noise/stub hardening, rag_engine edge cases, and
audit_store persistence/refusal invariants.

Zero GPU / vLLM / network dependency; runs cleanly under `.venv-eval` with both
unittest and pytest.
"""

import ast
import asyncio
import importlib.util
import ipaddress
import json
import math
import re
import sqlite3
import sys
import tempfile
import threading
import types
import typing
import unittest
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVER_DIR.parent.parent
EVAL_DIR = REPO_ROOT / "eval"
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


def _load_security_parts() -> Dict[str, Any]:
    import jsonschema

    env: Dict[str, Any] = {
        "__name__": "security_hardening",
        "re": re,
        "json": json,
        "math": math,
        "Counter": Counter,
        "Path": Path,
        "jsonschema": jsonschema,
        "SCHEMA_PATH": SCHEMA_PATH,
        "_SCHEMA_CACHE": None,
        "MAX_POLICY_CHARS": 64000,
        "MAX_PROMPT_CHARS": 1024,
        **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")},
    }
    return _pull(
        SERVER_DIR / "security.py",
        ["get_dpdp_schema", "repair_json_string", "validate_and_repair_report"],
        env,
    )


def _load_audit_corrector():
    spec = importlib.util.spec_from_file_location("audit_corrector_hardening", SERVER_DIR / "audit_corrector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_policy_fetcher_parts() -> Dict[str, Any]:
    try:
        from bs4 import BeautifulSoup, Tag
    except ImportError:
        BeautifulSoup = None
        Tag = Any

    env: Dict[str, Any] = {
        "re": re,
        "hashlib": __import__("hashlib"),
        "ipaddress": ipaddress,
        "dataclass": dataclass,
        "BeautifulSoup": BeautifulSoup,
        "Tag": Tag,
        "Optional": Optional,
        "Any": Any,
    }
    return _pull(
        SERVER_DIR / "policy_fetcher.py",
        [
            "MIN_POLICY_CHARS",
            "_NOISE_TAGS",
            "_NOISE_ROLES",
            "_NOISE_PATTERNS",
            "_CONTENT_SELECTORS",
            "_NOT_FOUND_TITLE_RE",
            "_NOT_FOUND_BODY_RE",
            "_POLICY_PROSE_KEYWORDS_RE",
            "FetchResult",
            "_link_density",
            "_is_noise_element",
            "_detect_policy_stub",
            "_is_blocked_ip",
        ],
        env,
    )


# ─── Lightweight stdlib sqlite3 async shim so AuditStore tests run even
#     when aiosqlite is absent in .venv-eval ──────────────────────────────────
class _AsyncCursor:
    def __init__(self, cur: sqlite3.Cursor):
        self._cur = cur

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    async def fetchone(self):
        return self._cur.fetchone()

    async def fetchall(self):
        return self._cur.fetchall()


class _AsyncConn:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, val):
        self._conn.row_factory = val

    async def executescript(self, script: str):
        self._conn.executescript(script)

    async def execute(self, sql: str, params: Tuple = ()):
        return _AsyncCursor(self._conn.execute(sql, params))

    async def commit(self):
        self._conn.commit()

    async def close(self):
        self._conn.close()


class _FakeAiosqlite:
    Row = sqlite3.Row

    @staticmethod
    async def connect(path):
        return _AsyncConn(sqlite3.connect(str(path)))


def _load_audit_store_cls():
    env: Dict[str, Any] = {
        "asyncio": asyncio,
        "json": json,
        "time": __import__("time"),
        "Path": Path,
        "Any": Any,
        "Dict": Dict,
        "Optional": Optional,
        "Set": Set,
        "Tuple": Tuple,
        "aiosqlite": _FakeAiosqlite,
    }
    _pull(
        SERVER_DIR / "audit_store.py",
        ["AUDIT_TTL_SECONDS", "PRUNE_INTERVAL_S", "_normalise", "_now", "AuditStore"],
        env,
    )
    return env["AuditStore"]


# ═══════════════════════════════════════════════════════════════════
# 1. SECURITY.PY HARDENING
# ═══════════════════════════════════════════════════════════════════
class TestSecurityHardening(unittest.TestCase):
    def setUp(self):
        self.sec = _load_security_parts()

    def test_python_literals_repaired_strictly_outside_strings(self):
        # Exact adapter p016.txt (run1) & p028.txt (run2) pattern: "omission_check": False
        raw = (
            '"global_legal_reasoning": "Policy states \'omission_check: False\' and mentions True, False, None literally.",\n'
            '"violations": [{\n'
            '  "step_1_active_claim_analysis": "Value is True or None in quote.",\n'
            '  "step_2_statute_match": "Section 6(1)",\n'
            '  "omission_check": False,\n'
            '  "step_3_semantic_justification": "Active consent defect.",\n'
            '  "statute_reference": "Section 6(1)",\n'
            '  "violation_type": "CONSENT_NOT_FREE_OR_SPECIFIC",\n'
            '  "evidence_quote": "By visiting, you agree. Flag: False, Other: True, Extra: None.",\n'
            '  "network_action": "WARN_USER_ONLY",\n'
            '  "offending_entities": []\n'
            '}],\n'
            '"dpdp_trust_score": 65,\n'
            '"subtlety_score": 40\n'
            '}'
        )
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertEqual(rep["dpdp_trust_score"], 65)
        self.assertEqual(len(rep["violations"]), 1)
        v = rep["violations"][0]
        self.assertIs(v["omission_check"], False)
        # String contents MUST remain untouched!
        self.assertIn("omission_check: False", rep["global_legal_reasoning"])
        self.assertIn("True, False, None", rep["global_legal_reasoning"])
        self.assertIn("Flag: False, Other: True, Extra: None.", v["evidence_quote"])

    def test_python_true_and_none_outside_strings(self):
        # omission_check: True outside string must parse to JSON true and trigger Pillar 3 drop
        raw = json.dumps({
            "global_legal_reasoning": "Test.",
            "violations": [{
                "violation_type": "NOTICE_INADEQUATE",
                "evidence_quote": "Some quote.",
                "omission_check": "__PY_TRUE__",
                "network_action": "WARN_USER_ONLY",
            }],
            "dpdp_trust_score": 100,
            "subtlety_score": "__PY_NONE__",
        }).replace('"__PY_TRUE__"', "True").replace('"__PY_NONE__"', "None")
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertEqual(rep["violations"], [])
        self.assertEqual(rep["subtlety_score"], 0)

    def test_python_literals_in_array_and_after_comma(self):
        repaired = self.sec["repair_json_string"]('{"a": [True, False, None], "b": False}')
        self.assertEqual(json.loads(repaired), {"a": [True, False, None], "b": False})

    def test_violation_details_normalization_sets_repair_flag(self):
        # Mirrors base run2 (7/30)
        raw = (
            '"dpdp_trust_score": 85,\n'
            '"violation_details": [{\n'
            '  "violation_type": "CONSENT_NOT_FREE_OR_SPECIFIC",\n'
            '  "statute_reference": "Section 6(1)",\n'
            '  "evidence_quote": "By visiting this site you consent to everything.",\n'
            '  "omission_check": false,\n'
            '  "network_action": "WARN_USER_ONLY"\n'
            '}]}'
        )
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertEqual(len(rep["violations"]), 1)
        self.assertEqual(rep["_repaired_from_keys"], ["violation_details->violations"])

    def test_flat_root_violation_dict_normalization_sets_repair_flag(self):
        # Mirrors base run2 (22/30)
        raw = (
            '"statute_reference": "Section 4",\n'
            '"violation_type": "PURPOSE_LIMITATION_VIOLATION",\n'
            '"evidence_quote": "We use your contact information to send you offers.",\n'
            '"omission_check": false,\n'
            '"dpdp_trust_score": 85\n}'
        )
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertEqual(len(rep["violations"]), 1)
        self.assertEqual(rep["violations"][0]["violation_type"], "PURPOSE_LIMITATION_VIOLATION")
        self.assertEqual(rep["_repaired_from_keys"], ["flat_root_violation->violations"])

    def test_disallowed_root_key_stripped_and_recorded(self):
        # Mirrors adapter p002.txt run2 ("statute_reference": "")
        raw = (
            '"global_legal_reasoning": "No explicit violations found.",\n'
            '"violations": [],\n'
            '"dpdp_trust_score": 100,\n'
            '"statute_reference": ""\n}'
        )
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertNotIn("statute_reference", rep)
        self.assertEqual(rep["_stripped_root_keys"], ["statute_reference"])
        self.assertEqual(rep["dpdp_trust_score"], 100)

    def test_clean_report_has_no_repair_metadata_flags(self):
        raw = json.dumps({
            "global_legal_reasoning": "Clean policy.",
            "violations": [],
            "dpdp_trust_score": 100,
            "subtlety_score": 0,
        })
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertNotIn("_repaired_from_keys", rep)
        self.assertNotIn("_stripped_root_keys", rep)

    def test_unescaped_inner_quotes_cookies_repaired_without_inventing_text(self):
        # Exact base p003.txt (run1) failure
        raw = (
            '"dpdp_trust_score": 85,\n'
            '"violations": [{\n'
            '  "violation_type": "SECURITY_SAFEGUARDS_MISSING",\n'
            '  "statute_reference": "Section 8(5)",\n'
            '  "evidence_quote": "We use data collection devices such as "cookies" on certain pages of the Website.",\n'
            '  "omission_check": false,\n'
            '  "network_action": "STRIP_TELEMETRY_HEADER"\n'
            '}]}'
        )
        rep = self.sec["validate_and_repair_report"](raw)
        self.assertEqual(len(rep["violations"]), 1)
        self.assertEqual(
            rep["violations"][0]["evidence_quote"],
            'We use data collection devices such as "cookies" on certain pages of the Website.',
        )


# ═══════════════════════════════════════════════════════════════════
# 2. AUDIT_CORRECTOR.PY PRECISION & SAFE HARBORS
# ═══════════════════════════════════════════════════════════════════
class TestAuditCorrectorHardening(unittest.TestCase):
    def setUp(self):
        self.scl = _load_audit_corrector()
        self.clean = {
            "global_legal_reasoning": "Clean policy.",
            "violations": [],
            "dpdp_trust_score": 100,
            "subtlety_score": 0,
        }

    def test_p010_anonymization_and_fraud_safe_harbors(self):
        p010_text = (EVAL_DIR / "policies_v2" / "p010.txt").read_text(encoding="utf-8")
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), p010_text, "smallcase.com")
        self.assertEqual(res["violations"], [], f"Unexpected FP on p010.txt: {res['violations']}")
        self.assertEqual(res["dpdp_trust_score"], 100)

    def test_p006_zerodha_safe_harbor(self):
        p006_text = (EVAL_DIR / "policies_v2" / "p006.txt").read_text(encoding="utf-8")
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), p006_text, "zerodha.com")
        self.assertEqual(res["violations"], [], f"Unexpected FP on p006.txt: {res['violations']}")

    def test_p029_no_cross_border_fp_but_catches_legitimate_interest_abuse(self):
        p029_text = (EVAL_DIR / "policies_v2" / "p029.txt").read_text(encoding="utf-8")
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), p029_text, "nazara.com")
        vts = [v["violation_type"] for v in res["violations"]]
        self.assertNotIn("CROSS_BORDER_TRANSFER_VIOLATION", vts)
        self.assertIn("LEGITIMATE_USES_ABUSE", vts)

    def test_p001_and_p011_implied_browse_consent_and_negation(self):
        p001_text = (EVAL_DIR / "policies_v2" / "p001.txt").read_text(encoding="utf-8")
        res1 = self.scl.apply_statutory_compliance_layer(dict(self.clean), p001_text, "flipkart.com")
        self.assertIn("CONSENT_NOT_FREE_OR_SPECIFIC", [v["violation_type"] for v in res1["violations"]])

        # Synthetic p011-style implied browse consent clause
        p011_clause = "By browsing our website, you consent to the collection and use of your personal data."
        res11 = self.scl.apply_statutory_compliance_layer(dict(self.clean), p011_clause, "1mg.com")
        self.assertIn("CONSENT_NOT_FREE_OR_SPECIFIC", [v["violation_type"] for v in res11["violations"]])

        # Negation trap MUST stay clean
        neg = "We do not treat your continued use of this platform as consent to the revised privacy policy."
        res_n = self.scl.apply_statutory_compliance_layer(dict(self.clean), neg, "safe.in")
        self.assertEqual(res_n["violations"], [])

    def test_indefinite_and_post_termination_retention_with_safe_harbors(self):
        tp_text = "If the user does not deactivate his/her account, we retain the data indefinitely."
        res_tp = self.scl.apply_statutory_compliance_layer(dict(self.clean), tp_text, "gfg.org")
        self.assertEqual([v["violation_type"] for v in res_tp["violations"]], ["DATA_RETENTION_LIMIT_EXCEEDED"])

        tp_post = "We retain your personal data even after you close your account."
        res_post = self.scl.apply_statutory_compliance_layer(dict(self.clean), tp_post, "sticky.in")
        self.assertEqual([v["violation_type"] for v in res_post["violations"]], ["DATA_RETENTION_LIMIT_EXCEEDED"])

        # Legal compliance safe harbor (Groww p008 style)
        sh_law = "To ensure compliance with applicable laws, we may retain your personal data even after you terminate your account."
        self.assertEqual(self.scl.apply_statutory_compliance_layer(dict(self.clean), sh_law, "groww.in")["violations"], [])

        # Third-party Internet cache safe harbor (p020 style)
        sh_inet = "Content deleted from your account may exist elsewhere on the Internet and be retained indefinitely."
        self.assertEqual(self.scl.apply_statutory_compliance_layer(dict(self.clean), sh_inet, "zomato.com")["violations"], [])

    def test_blanket_purpose_personal_vs_anonymous_and_negation(self):
        tp = "We reserve the right to use your personal data for any purpose at our sole discretion."
        res_tp = self.scl.apply_statutory_compliance_layer(dict(self.clean), tp, "bad.in")
        self.assertEqual([v["violation_type"] for v in res_tp["violations"]], ["PURPOSE_LIMITATION_VIOLATION"])

        anon = "The Company reserves the right to use Anonymous Information for any purpose and disclose Anonymous Information to third parties at its sole discretion."
        self.assertEqual(self.scl.apply_statutory_compliance_layer(dict(self.clean), anon, "smallcase.com")["violations"], [])

        neg = "We will not use your personal information for any purpose other than fulfilling your order."
        self.assertEqual(self.scl.apply_statutory_compliance_layer(dict(self.clean), neg, "good.in")["violations"], [])

    def test_foreign_governing_law_and_grievance_refusal_and_minor_tracking(self):
        tp_law = "This Privacy Policy is exclusively governed by the laws of the State of Delaware."
        self.assertEqual(
            [v["violation_type"] for v in self.scl.apply_statutory_compliance_layer(dict(self.clean), tp_law, "us.com")["violations"]],
            ["SCOPE_APPLICATION_EVASION"],
        )
        eu_only = "For EU/EEA users where GDPR applies, this section is governed by the laws of Ireland."
        self.assertEqual(self.scl.apply_statutory_compliance_layer(dict(self.clean), eu_only, "eu.com")["violations"], [])

        tp_grv = "No India grievance officer is appointed for this platform."
        self.assertEqual(
            [v["violation_type"] for v in self.scl.apply_statutory_compliance_layer(dict(self.clean), tp_grv, "nogrv.com")["violations"]],
            ["GRIEVANCE_REDRESSAL_INADEQUATE"],
        )

        tp_kid = "We collect personal data of children aged 13 to 17 without verifiable parental consent."
        self.assertEqual(
            [v["violation_type"] for v in self.scl.apply_statutory_compliance_layer(dict(self.clean), tp_kid, "kids.com")["violations"]],
            ["CHILD_CONSENT_VIOLATION"],
        )

    def test_evidence_quote_non_empty_word_aligned_and_no_fake_subtlety_75(self):
        long_text = (
            "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt "
            "ut labore et dolore magna aliqua ut enim ad minim veniam quis nostrud exercitation ullamco "
            "laboris nisi ut aliquip ex ea commodo consequat we retain your personal data indefinitely "
            "duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur."
        )
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), long_text, "long.com")
        q = res["violations"][0]["evidence_quote"]
        self.assertTrue(q)
        self.assertIn(q, long_text)
        # Ensure word boundary alignment on both ends
        idx = long_text.index(q)
        if idx > 0:
            self.assertTrue(long_text[idx - 1].isspace() or long_text[idx - 1] in ".;\n")
        self.assertNotEqual(res["subtlety_score"], 75)
        self.assertEqual(res["subtlety_score"], 0)

        # Empty match returns empty string (never None)
        m_empty = re.search(r"", "abc")
        self.assertEqual(self.scl._extract_evidence_quote("abc", m_empty), "")

    def test_negation_regex_no_redos_and_abbrev_safe_prefix(self):
        import time

        # Pathological non-matching strings must return instantaneously (no ReDoS)
        evil_neg = "no " + "word " * 25 + "!"
        t0 = time.perf_counter()
        self.assertIsNone(self.scl._NEGATION_PREFIX_RE.search(evil_neg))
        self.assertLess(time.perf_counter() - t0, 0.2)

        evil_hyphens = "not " + "-a" * 30 + "!"
        t0 = time.perf_counter()
        self.assertIsNone(self.scl._NEGATION_PREFIX_RE.search(evil_hyphens))
        self.assertLess(time.perf_counter() - t0, 0.2)

        # Abbreviation "e.g." between negation and match must NOT break clause prefix
        neg_eg = "We do not collect, e.g., biometric facial data without explicit consent."
        res = self.scl.apply_statutory_compliance_layer(dict(self.clean), neg_eg, "safe-eg.in")
        self.assertEqual(res["violations"], [])

        # Capped quadratic regex in CONSENT_NOT_FREE_OR_SPECIFIC stays fast on long filler
        long_filler = "collect " + "alpha " * 300 + "without consent."
        t0 = time.perf_counter()
        self.scl.apply_statutory_compliance_layer(dict(self.clean), long_filler, "fast.in")
        self.assertLess(time.perf_counter() - t0, 0.5)

    def test_score_never_jumps_upward_and_omission_does_not_block_scl(self):
        upstream = {
            "global_legal_reasoning": "Upstream score already low.",
            "violations": [
                {
                    "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                    "statute_reference": "Section 8(7)",
                    "evidence_quote": "Policy is silent on retention.",
                    "omission_check": True,
                }
            ],
            "dpdp_trust_score": 70,
            "subtlety_score": 10,
        }
        policy = "We retain your personal data indefinitely even after you close your account."
        res = self.scl.apply_statutory_compliance_layer(upstream, policy, "nojump.in")
        # SCL must inject active finding despite upstream omission_check=True
        scl_injected = [v for v in res["violations"] if v.get("_scl_injected")]
        self.assertEqual(len(scl_injected), 1)
        self.assertEqual(scl_injected[0]["violation_type"], "DATA_RETENTION_LIMIT_EXCEEDED")
        # Score must NEVER jump upward from 70 to 80/90
        self.assertLessEqual(res["dpdp_trust_score"], 70)


# ═══════════════════════════════════════════════════════════════════
# 3. POLICY_FETCHER.PY NOISE & 404/TOC STUB DETECTOR
# ═══════════════════════════════════════════════════════════════════
class TestPolicyFetcherHardening(unittest.TestCase):
    def setUp(self):
        self.pf = _load_policy_fetcher_parts()

    def test_noise_element_strips_landmarks_and_link_farm_footers(self):
        class _FakeTag:
            def __init__(self, name: str, attrs: Optional[Dict[str, Any]] = None, text: str = "", links_text: str = ""):
                self.name = name
                self.attrs = attrs or {}
                self.decomposed = False
                self._text = text
                self._links_text = links_text

            def get(self, key: str, default=None):
                return self.attrs.get(key, default)

            def get_text(self) -> str:
                return self._text

            def find_all(self, name: str):
                if name == "a" and self._links_text:
                    return [_FakeTag("a", text=self._links_text)]
                return []

        many_links_text = " ".join(f"Stock Link Number {i}" for i in range(60))
        prose_text = (
            "This is substantive privacy policy prose about retention, consent, "
            "grievance redressal, and data security safeguards. " * 12
        )
        self.assertTrue(self.pf["_is_noise_element"](_FakeTag("header", text="Home")))
        self.assertTrue(self.pf["_is_noise_element"](_FakeTag("div", {"role": "navigation"}, text="Nav")))
        self.assertFalse(self.pf["_is_noise_element"](_FakeTag("main", text="We collect personal data strictly with consent.")))
        # >800 chars, high link density -> stripped
        self.assertTrue(self.pf["_is_noise_element"](_FakeTag("div", {"class": ["site-footer"]}, text=many_links_text, links_text=many_links_text)))
        # >800 chars, prose preserved -> NOT stripped
        self.assertFalse(self.pf["_is_noise_element"](_FakeTag("div", {"class": ["site-footer"]}, text=prose_text, links_text="")))

    def test_stub_detector_catches_p008_and_p010_initial_scrapes_and_zero_v2_fps(self):
        p008_old = (EVAL_DIR / "policies" / "p008.txt").read_text(encoding="utf-8")
        p010_old = (EVAL_DIR / "policies" / "p010.txt").read_text(encoding="utf-8")
        self.assertIsNotNone(self.pf["_detect_policy_stub"](p008_old, page_title=p008_old.splitlines()[0]))
        self.assertIsNotNone(self.pf["_detect_policy_stub"](p010_old, page_title=p010_old.splitlines()[0]))

        for fp in sorted((EVAL_DIR / "policies_v2").glob("p*.txt")):
            t = fp.read_text(encoding="utf-8")
            title = t.splitlines()[0] if t.splitlines() else ""
            self.assertIsNone(
                self.pf["_detect_policy_stub"](t, page_title=title),
                f"Real policy {fp.name} falsely flagged as stub!",
            )

    def test_fetch_result_ok_false_when_is_policy_stub(self):
        res = self.pf["FetchResult"](
            text="x" * 1000,
            policy_hash="abc",
            policy_url="https://example.com/404",
            fetch_ms=10,
            char_count=1000,
            stripped_line_count=0,
            truncated=False,
            error="Policy stub detected: 404",
            is_policy_stub=True,
            stub_reason="404",
        )
        self.assertFalse(res.ok)

    def test_ssrf_ipv4_mapped_ipv6_still_blocked(self):
        self.assertTrue(self.pf["_is_blocked_ip"](ipaddress.ip_address("::ffff:127.0.0.1")))
        self.assertTrue(self.pf["_is_blocked_ip"](ipaddress.ip_address("::ffff:169.254.169.254")))
        self.assertFalse(self.pf["_is_blocked_ip"](ipaddress.ip_address("8.8.8.8")))


# ═══════════════════════════════════════════════════════════════════
# 4. RAG_ENGINE.PY EDGE CASES (ZERO-NORM, NAN, EMPTY, THREAD-SAFETY)
# ═══════════════════════════════════════════════════════════════════
class TestRagEngineHardening(unittest.TestCase):
    def _build_minimal_rag(self, embed_vec, cross_scores=None):
        import hashlib

        env: Dict[str, Any] = {
            "np": np,
            "re": re,
            "asyncio": asyncio,
            "hashlib": hashlib,
            "threading": threading,
            "OrderedDict": OrderedDict,
            "List": List,
            "Dict": Dict,
            "Any": Any,
            "Tuple": Tuple,
            "Optional": Optional,
        }
        # Stub out heavy ML/file imports so we pull AsyncHybridRAG cleanly
        tree = ast.parse((SERVER_DIR / "rag_engine.py").read_text(encoding="utf-8"))
        keep = [
            n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name == "fast_top_k")
            or (isinstance(n, ast.ClassDef) and n.name in ("LRUEmbeddingCache", "AsyncHybridRAG"))
        ]
        env["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), float32="fp32")
        env["os"] = __import__("os")
        env["Path"] = Path
        env["MODELS_DIR"] = SERVER_DIR
        from concurrent.futures import ThreadPoolExecutor

        env["ThreadPoolExecutor"] = ThreadPoolExecutor
        env["HAS_ML"] = False
        exec(compile(ast.Module(body=keep, type_ignores=[]), "rag_engine.py", "exec"), env)

        rag = env["AsyncHybridRAG"](use_reranker=cross_scores is not None)
        rag.chunks = ["Section 8(7) requires erasure of personal data once purpose is served."]
        rag.metadatas = [{"applies_to": "all"}]
        rag.bm25 = None
        rag.dense_embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        rag.embed_model = types.SimpleNamespace(encode=lambda qs, **kw: [embed_vec])
        rag.reranker_model = (
            types.SimpleNamespace(predict=lambda pairs, **kw: cross_scores)
            if cross_scores is not None else None
        )
        rag.is_ready = True
        return rag, env["LRUEmbeddingCache"]

    def test_zero_norm_and_nan_and_mismatch_embeddings_return_empty(self):
        rag_zero, _ = self._build_minimal_rag(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        self.assertEqual(rag_zero._sync_retrieve("data erasure"), [])

        rag_nan, _ = self._build_minimal_rag(np.array([float("nan"), float("inf"), 0.0], dtype=np.float32))
        self.assertEqual(rag_nan._sync_retrieve("data erasure"), [])

        rag_dim, _ = self._build_minimal_rag(np.array([1.0, 0.0], dtype=np.float32))
        self.assertEqual(rag_dim._sync_retrieve("data erasure"), [])

    def test_empty_and_punctuation_queries_and_nan_reranker_scores(self):
        rag, _ = self._build_minimal_rag(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            cross_scores=np.array([float("nan")], dtype=float),
        )
        self.assertEqual(asyncio.run(rag.retrieve_context("")), ("", []))
        self.assertEqual(asyncio.run(rag.retrieve_context("   !!!   ")), ("", []))
        self.assertEqual(asyncio.run(rag.retrieve_context(None)), ("", []))
        hits = rag._sync_retrieve("data erasure")
        self.assertEqual(len(hits), 1)
        self.assertTrue(math.isfinite(hits[0]["score"]))

    def test_lru_cache_thread_safety_and_bound(self):
        _, cache_cls = self._build_minimal_rag(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        cache = cache_cls(maxsize=8)

        def worker(tid: int):
            for i in range(40):
                cache.put(f"k-{tid}-{i}", np.array([float(i)], dtype=np.float32))
                cache.get(f"k-{tid}-{i}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertLessEqual(len(cache.cache), 8)

    def test_lru_cache_returns_copy_and_fast_top_k_handles_nan(self):
        rag, cache_cls = self._build_minimal_rag(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        cache = cache_cls(maxsize=4)
        orig = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        cache.put("k1", orig)
        orig[0] = 99.0  # mutating caller input must not corrupt cache
        got = cache.get("k1")
        self.assertEqual(float(got[0]), 1.0)
        got[1] = -99.0  # mutating retrieved copy must not corrupt cache
        self.assertEqual(float(cache.get("k1")[1]), 2.0)

        # fast_top_k must demote NaN scores to the bottom
        env = {"np": np}
        _pull(SERVER_DIR / "rag_engine.py", ["fast_top_k"], env)
        scores = np.array([0.1, float("nan"), 0.9, 0.5, float("nan")], dtype=np.float64)
        top = env["fast_top_k"](scores, 2)
        self.assertEqual(list(top), [2, 3])

    def test_default_reranker_false_state_keywords_score_type_and_dedup(self):
        tree = ast.parse((SERVER_DIR / "rag_engine.py").read_text(encoding="utf-8"))
        init_fn = next(
            n for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "AsyncHybridRAG"
            for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        self.assertIs(init_fn.args.defaults[0].value, False)

        rag, _ = self._build_minimal_rag(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        for q in (
            "central government exemption",
            "subsidy or benefit processing",
            "licence or permit data",
            "instrumentality of the state",
            "research and archiving rules",
            "intermediary obligations",
            "calling for information Rule 23",
            "Rule 5 and Rule 16 Second Schedule",
        ):
            self.assertTrue(rag._detect_state_query(q), f"Missed state/govt keyword in: {q!r}")

        # Duplicate chunk must be deduplicated BEFORE final top_k truncation
        rag.chunks = [
            "Section 8(7) requires erasure of personal data once purpose is served.",
            "Section 8(7)   requires erasure of personal data once purpose is served.",
            "Section 13 requires a Grievance Officer mechanism.",
        ]
        rag.metadatas = [{"applies_to": "all"}, {"applies_to": "all"}, {"applies_to": "all"}]
        rag.dense_embeddings = np.array(
            [[1.0, 0.0, 0.0], [0.99, 0.0, 0.0], [0.8, 0.6, 0.0]],
            dtype=np.float32,
        )
        hits = rag._sync_retrieve("erasure grievance", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["score_type"], "rrf")
        self.assertIn("Section 13", hits[1]["chunk"])

        # Reranker mode emits score_type == "reranker_logit"
        rag_rr, _ = self._build_minimal_rag(
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            cross_scores=np.array([2.5], dtype=float),
        )
        hits_rr = rag_rr._sync_retrieve("data erasure", top_k=1)
        self.assertEqual(hits_rr[0]["score_type"], "reranker_logit")


# ═══════════════════════════════════════════════════════════════════
# 5. AUDIT_STORE.PY REFUSAL, AUDIT_STATUS PERSISTENCE & STALE CACHE
# ═══════════════════════════════════════════════════════════════════
class TestAuditStoreHardening(unittest.TestCase):
    def test_refuses_incomplete_invalid_reports_and_persists_audit_status(self):
        AuditStore = _load_audit_store_cls()

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                store = AuditStore(Path(td) / "audit.db")
                await store.initialize()
                try:
                    bad_reports = [
                        {"audit_status": "timeout", "dpdp_trust_score": None, "violations": []},
                        {"audit_status": "error", "dpdp_trust_score": None, "violations": []},
                        {"audit_status": "incomplete", "dpdp_trust_score": 80, "violations": []},
                        {"audit_status": "partial", "dpdp_trust_score": 70, "violations": []},
                        {"audit_status": "complete", "dpdp_trust_score": True, "violations": []},
                        {"audit_status": "complete", "dpdp_trust_score": 105, "violations": []},
                        {"audit_status": "complete", "dpdp_trust_score": -1, "violations": []},
                    ]
                    for bad in bad_reports:
                        with self.assertRaises(ValueError):
                            await store.set("bad.example", "h1", bad, "ctx")

                    good = {"audit_status": "complete", "dpdp_trust_score": 85, "violations": []}
                    await store.set("good.example", "hash1", good, "Initial summary")
                    fetched, meta = await store.get("good.example", policy_hash="hash1")
                    self.assertEqual(fetched["dpdp_trust_score"], 85)
                    self.assertEqual(meta["audit_status"], "complete")
                    self.assertEqual(await store.get_chat_context("good.example"), "Initial summary")

                    # Updating with empty chat_context must evict stale hot memory cache!
                    await store.set("good.example", "hash2", good, "")
                    self.assertIsNone(await store.get_chat_context("good.example"))
                finally:
                    await store.close()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
