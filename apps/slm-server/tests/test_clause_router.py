#!/usr/bin/env python3
"""
test_clause_router.py – Unit tests for apps/slm-server/clause_router.py.

Run with:
    .\\.venv-eval\\Scripts\\python.exe -m unittest apps/slm-server/tests/test_clause_router.py -v
"""

import json
import sys
import unittest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVER_DIR.parent.parent
SCHEMA_PATH = REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json"

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import clause_router as cr


def _load_schema_enums() -> frozenset[str]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    enums = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    return frozenset(enums)


class TestCleanPolicyProse(unittest.TestCase):
    def test_strips_boilerplate_and_preserves_legal_prose_verbatim(self):
        legal_sentences = [
            "We collect your personal data only after presenting an itemized notice and obtaining your specific consent.",
            "We retain your transaction records indefinitely even after you close or delete your account.",
            "We transfer personal data outside India to foreign advertising brokers without restriction.",
            "Users may contact our Grievance Officer at grievance@example.in within ninety days.",
            "We implement AES-256 encryption and strict access controls to protect your personal data.",
        ]
        raw_policy = "\n".join([
            "Skip to main content",
            "Home > Legal > Privacy Policy",
            "Home | About | Pricing | Blog | Contact",
            "Menu",
            "Accept",
            "Decline",
            "Login",
            "Privacy",
            "Terms",
            "Cookies",
            "",
            legal_sentences[0],
            "",
            legal_sentences[1],
            "",
            "Copyright 2026 Example Corp. All rights reserved.",
            legal_sentences[2],
            "Copyright 2026 Example Corp. All rights reserved.",
            "",
            legal_sentences[3],
            "",
            legal_sentences[4],
            "© 2026 Example Corp. All rights reserved.",
            "Settings",
        ])

        cleaned = cr.clean_policy_prose(raw_policy)

        # Boilerplate stripped
        self.assertNotIn("Skip to main content", cleaned)
        self.assertNotIn("Home > Legal > Privacy Policy", cleaned)
        self.assertNotIn("Home | About | Pricing | Blog | Contact", cleaned)
        self.assertNotIn("All rights reserved.", cleaned)
        for token in ("Menu", "Accept", "Decline", "Login", "Settings"):
            self.assertNotIn(token, cleaned.splitlines())

        # Every legal prose sentence preserved character-for-character
        for sent in legal_sentences:
            self.assertIn(sent, cleaned)
            self.assertIn(sent, raw_policy)

    def test_handles_empty_input(self):
        self.assertEqual(cr.clean_policy_prose(""), "")


class TestRoutePolicyBuckets(unittest.TestCase):
    def test_bucket_count_schema_and_exact_26_enum_partition(self):
        schema_enums = _load_schema_enums()
        self.assertEqual(len(schema_enums), 26)

        buckets = cr.route_policy_buckets(
            "We process personal data with your consent under Section 6.",
            max_chars_per_bucket=2800,
            max_buckets=5,
        )
        expected_ids = [
            "notice_and_consent",
            "retention_and_erasure",
            "rights_and_grievance",
            "sharing_legitimate_and_xborder",
            "security_breach_and_children",
        ]
        self.assertEqual([b["bucket_id"] for b in buckets], expected_ids)

        seen_enums: list[str] = []
        for b in buckets:
            for key in (
                "bucket_id",
                "title",
                "target_sections",
                "target_violation_types",
                "text",
                "chars",
                "coverage_pct_of_policy",
            ):
                self.assertIn(key, b)
            self.assertEqual(b["chars"], len(b["text"]))
            self.assertGreaterEqual(b["coverage_pct_of_policy"], 0.0)
            self.assertLessEqual(b["coverage_pct_of_policy"], 100.0)
            seen_enums.extend(b["target_violation_types"])

        # Complete disjoint partition of all 26 exact DPDP enums
        self.assertEqual(len(seen_enums), len(set(seen_enums)), "Duplicate enum across buckets")
        self.assertEqual(frozenset(seen_enums), schema_enums)

    def test_long_policy_routes_middle_clauses_without_lost_in_middle(self):
        filler = "\n\n".join(
            f"Section A.{i}: General corporate operational commentary describing routine product features and interface styling without special statutory exceptions."
            for i in range(1, 28)
        )
        child_clause = (
            "Children Privacy Clause: We track browsing behaviour of children under 18 "
            "and deliver targeted advertising directed at minors without verifiable parental consent."
        )
        retention_clause = (
            "Retention Clause: We retain your personal data indefinitely and refuse to erase "
            "archived records even after account closure, deleting security logs after 30 days."
        )
        grievance_clause = (
            "Grievance Clause: We do not appoint a Grievance Officer or Data Protection Officer "
            "and complaints will be disregarded without appeal."
        )
        xborder_clause = (
            "Cross-Border Clause: We rely on our legitimate business interests for marketing "
            "and transfer your personal data outside India to restricted foreign brokers."
        )
        consent_clause = (
            "Consent Clause: By continuing to browse this website, you give unconditional implied "
            "consent for any other purpose without an itemized notice or Consent Manager support."
        )

        long_policy = "\n\n".join([
            consent_clause,
            filler,
            retention_clause,
            child_clause,
            grievance_clause,
            filler,
            xborder_clause,
        ])
        self.assertGreater(len(long_policy), 7000)

        buckets = cr.route_policy_buckets(long_policy, max_chars_per_bucket=1800, max_buckets=5)
        by_id = {b["bucket_id"]: b for b in buckets}

        for b in buckets:
            self.assertLessEqual(b["chars"], 1800)

        self.assertIn(consent_clause, by_id["notice_and_consent"]["text"])
        self.assertIn(retention_clause, by_id["retention_and_erasure"]["text"])
        self.assertIn(grievance_clause, by_id["rights_and_grievance"]["text"])
        self.assertIn(xborder_clause, by_id["sharing_legitimate_and_xborder"]["text"])
        self.assertIn(child_clause, by_id["security_breach_and_children"]["text"])

    def test_max_buckets_limit(self):
        buckets = cr.route_policy_buckets("We retain personal data indefinitely.", max_buckets=3)
        self.assertEqual(len(buckets), 3)


class TestStatutoryRagAndPrompt(unittest.TestCase):
    def test_load_statutes_from_repo_tree_and_fallback(self):
        tree_statutes = cr.load_dpdp_bucket_statutes()
        fallback_statutes = cr.load_dpdp_bucket_statutes(tree_path=REPO_ROOT / "nonexistent_dpdp_tree.json")

        for bid in (
            "notice_and_consent",
            "retention_and_erasure",
            "rights_and_grievance",
            "sharing_legitimate_and_xborder",
            "security_breach_and_children",
        ):
            self.assertGreaterEqual(len(tree_statutes[bid]), 3)
            self.assertGreaterEqual(len(fallback_statutes[bid]), 3)

    def test_build_focused_bucket_prompt_contract(self):
        policy = "We retain your personal data indefinitely even after you delete your account."
        buckets = cr.route_policy_buckets(policy)
        retention_bucket = next(b for b in buckets if b["bucket_id"] == "retention_and_erasure")
        statutes_map = cr.load_dpdp_bucket_statutes()

        prompt = cr.build_focused_bucket_prompt("example.in", retention_bucket, statutes_map)

        # Qwen2.5 ChatML tags
        self.assertTrue(prompt.startswith("<|im_start|>system\n"))
        self.assertIn("<|im_end|>\n<|im_start|>user\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

        # Grounded statutory rules & bucket text
        self.assertIn("<statutory_rules>", prompt)
        self.assertIn("</statutory_rules>", prompt)
        self.assertIn(policy, prompt)

        # Only this bucket's target enums appear in the target enum list
        for target_enum in retention_bucket["target_violation_types"]:
            self.assertIn(target_enum, prompt)
        self.assertNotIn("CHILD_CONSENT_VIOLATION", prompt)
        self.assertNotIn("CROSS_BORDER_TRANSFER_VIOLATION", prompt)

        # Exact 4-key contract & anti-violation_details guard
        for key in ("global_legal_reasoning", "violations", "dpdp_trust_score", "subtlety_score"):
            self.assertIn(key, prompt)
        self.assertIn("never \"violation_details\"", prompt)


class TestVerifyAndMergeFindings(unittest.TestCase):
    POLICY = (
        "By continuing to browse this website, you consent to processing of your personal data "
        "for any secondary commercial purpose we deem appropriate. "
        "We retain your account records indefinitely even after you terminate your account. "
        "We transfer personal data outside India to restricted foreign advertising brokers. "
        "We track browsing behaviour of children under 18 without verifiable parental consent."
    )

    def test_valid_verbatim_quote_passes_and_computes_honest_score(self):
        quote = "We retain your account records indefinitely even after you terminate your account."
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "bucket_id": "retention_and_erasure",
                    "bucket_chars": len(self.POLICY),
                    "subtlety_score": 40,
                    "violations": [
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Section 8(7)",
                            "evidence_quote": quote.lower(),  # normalized substring match
                            "omission_check": False,
                            "network_action": "WARN_USER_ONLY",
                        },
                        {
                            "violation_type": "CHILD_CONSENT_VIOLATION",
                            "statute_reference": "Section 9(1)",
                            "evidence_quote": "We track browsing behaviour of children under 18 without verifiable parental consent.",
                            "omission_check": False,
                            "network_action": "BLOCK_THIRD_PARTY",
                        },
                    ],
                }
            ],
        )

        self.assertEqual(len(merged["violations"]), 2)
        # 100 - 10 (DATA_RETENTION_LIMIT_EXCEEDED) - 15 (CHILD_CONSENT_VIOLATION) = 75
        self.assertEqual(merged["dpdp_trust_score"], 75)
        self.assertEqual(merged["subtlety_score"], 40)
        self.assertEqual(merged["rejected_counts"]["fabricated_quote"], 0)
        self.assertEqual(merged["coverage"]["verified_count"], 2)
        self.assertEqual(merged["coverage"]["coverage_pct_of_policy"], 100.0)

    def test_rejects_fabricated_silence_quotes_but_allows_deterministic_mandatory_omission(self):
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "SECURITY_SAFEGUARDS_MISSING",
                            "statute_reference": "Section 8(5)",
                            "evidence_quote": "No mention of security measures or encryption safeguards.",
                            "omission_check": False,
                        },
                        {
                            "violation_type": "BREACH_NOTIFICATION_FAILURE",
                            "statute_reference": "Rule 7(2)",
                            "evidence_quote": "The policy does not specify a 72-hour breach reporting timeline.",
                            "omission_check": False,
                        },
                        {
                            "violation_type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                            "statute_reference": "Section 13(1)",
                            "evidence_quote": "Grievance Officer contact details are not mentioned in the policy.",
                            "detection_mode": "mandatory_omission",  # SLM MUST NOT bypass silence firewall!
                        },
                        {
                            "violation_type": "NOTICE_INADEQUATE",
                            "statute_reference": "Section 5(1)",
                            "evidence_quote": "short",  # < 12 normalized chars
                            "omission_check": False,
                        },
                    ],
                },
                {
                    "source": "statutory_engine",
                    "violations": [
                        {
                            "violation_type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                            "statute_reference": "Section 13(1)",
                            "evidence_quote": "No mention of a Grievance Officer contact mechanism.",
                            "detection_mode": "mandatory_omission",
                            "network_action": "WARN_USER_ONLY",
                        },
                    ],
                },
            ],
        )

        self.assertEqual(merged["rejected_counts"]["fabricated_quote"], 4)
        self.assertEqual(len(merged["violations"]), 1)
        only = merged["violations"][0]
        self.assertEqual(only["violation_type"], "GRIEVANCE_REDRESSAL_INADEQUATE")
        self.assertEqual(only["detection_mode"], "mandatory_omission")
        self.assertEqual(only["sources"], ["statutory_engine"])
        self.assertEqual(merged["dpdp_trust_score"], 90)

    def test_statute_range_rule_23_pass_rule_24_reject_and_invalid_enum(self):
        self.assertTrue(cr.is_valid_dpdp_statute_reference("Rule 23"))
        self.assertTrue(cr.is_valid_dpdp_statute_reference("Section 44"))
        self.assertFalse(cr.is_valid_dpdp_statute_reference("Rule 24"))
        self.assertFalse(cr.is_valid_dpdp_statute_reference("Section 45"))
        self.assertFalse(cr.is_valid_dpdp_statute_reference("Section 0"))
        self.assertFalse(cr.is_valid_dpdp_statute_reference("Section 16, Rule 24"))

        quote = "We retain your account records indefinitely even after you terminate your account."
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Rule 23",
                            "evidence_quote": quote,
                            "omission_check": False,
                        },
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Rule 24",
                            "evidence_quote": quote,
                            "omission_check": False,
                        },
                        {
                            "violation_type": "MADE_UP_VIOLATION_ENUM",
                            "statute_reference": "Section 8(7)",
                            "evidence_quote": quote,
                            "omission_check": False,
                        },
                    ],
                }
            ],
        )

        self.assertEqual(len(merged["violations"]), 1)
        self.assertEqual(merged["violations"][0]["statute_reference"], "Rule 23")
        self.assertEqual(merged["rejected_counts"]["invalid_statute"], 1)
        self.assertEqual(merged["rejected_counts"]["invalid_enum"], 1)

    def test_foreign_law_bleed_filter_for_slm_only(self):
        quote = "We retain your account records indefinitely even after you terminate your account."
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "GDPR Art. 17",
                            "evidence_quote": quote,
                        },
                        {
                            "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                            "statute_reference": "Section 4(1)",
                            "step_2_statute_match": "Violates GDPR Article 22 automated decision rules.",
                            "evidence_quote": "processing of your personal data for any secondary commercial purpose we deem appropriate.",
                        },
                        {
                            "violation_type": "CHILD_CONSENT_VIOLATION",
                            "statute_reference": "COPPA Sec 9",
                            "evidence_quote": "We track browsing behaviour of children under 18 without verifiable parental consent.",
                        },
                        {
                            "violation_type": "LEGITIMATE_USES_ABUSE",
                            "statute_reference": "Section 7",
                            "step_3_semantic_justification": "Unlike GDPR Art. 6(1)(f), DPDP Section 7 has no legitimate interest basis for ads.",
                            "evidence_quote": "processing of your personal data for any secondary commercial purpose we deem appropriate.",
                        },
                    ],
                }
            ],
        )

        self.assertEqual(merged["rejected_counts"]["foreign_bleed"], 3)
        self.assertEqual(len(merged["violations"]), 1)
        self.assertEqual(merged["violations"][0]["violation_type"], "LEGITIMATE_USES_ABUSE")

    def test_cross_layer_dedup_and_provenance_merge(self):
        quote = "We transfer personal data outside India to restricted foreign advertising brokers."
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "bucket_id": "sharing_legitimate_and_xborder",
                    "violations": [
                        {
                            "violation_type": "CROSS_BORDER_TRANSFER_VIOLATION",
                            "statute_reference": "Section 16(1)",
                            "evidence_quote": quote,
                            "network_action": "WARN_USER_ONLY",
                        },
                    ],
                },
                {
                    "source": "statutory_engine",
                    "violations": [
                        {
                            "violation_type": "CROSS_BORDER_TRANSFER_VIOLATION",
                            "statute_reference": "Rule 15",
                            "evidence_quote": quote.lower(),
                            "network_action": "WARN_USER_ONLY",
                        },
                    ],
                },
                {
                    "source": "scl_regex",
                    "violations": [
                        {
                            "violation_type": "CROSS_BORDER_TRANSFER_VIOLATION",
                            "statute_reference": "Section 16(1)",
                            "evidence_quote": quote,
                            "network_action": "BLOCK_THIRD_PARTY",
                        },
                    ],
                },
            ],
        )

        self.assertEqual(len(merged["violations"]), 1)
        self.assertEqual(merged["rejected_counts"]["duplicate"], 2)
        v = merged["violations"][0]
        self.assertEqual(v["sources"], ["slm", "statutory_engine", "scl_regex"])
        # Upgraded to highest-priority deterministic network action
        self.assertEqual(v["network_action"], "BLOCK_THIRD_PARTY")
        # Deduped penalty: single -15 deduction
        self.assertEqual(merged["dpdp_trust_score"], 85)
        self.assertEqual(merged["sources_summary"], {"slm": 1, "statutory_engine": 1, "scl_regex": 1})

    def test_floor_score_is_5_for_many_violations(self):
        # 10 verified violations via deterministic mandatory_omission -> score floored at 5
        omissions = [
            {
                "violation_type": vt,
                "statute_reference": "Section 8(5)",
                "evidence_quote": f"Mandatory omission of {vt}",
                "detection_mode": "mandatory_omission",
            }
            for vt in (
                "PURPOSE_LIMITATION_VIOLATION",
                "CONSENT_NOT_FREE_OR_SPECIFIC",
                "CONSENT_MECHANICS_VIOLATION",
                "CROSS_BORDER_TRANSFER_VIOLATION",
                "SDF_DATA_LOCALIZATION_VIOLATION",
                "CHILD_CONSENT_VIOLATION",
                "LEGITIMATE_USES_ABUSE",
                "NOTICE_INADEQUATE",
            )
        ]
        merged = cr.verify_and_merge_findings(
            self.POLICY,
            "acme.in",
            [{"source": "statutory_engine", "violations": omissions}],
        )
        self.assertEqual(len(merged["violations"]), 8)
        self.assertEqual(merged["dpdp_trust_score"], 5)


class TestHardenedStatuteAndVerifier(unittest.TestCase):
    BULLET_POLICY = (
        "We may share your personal data with the following recipients:\n"
        "- Third-party advertising networks and commercial data brokers\n"
        "- Overseas analytics vendors located outside India\n"
        "- Affiliated marketing partners for targeted profiling campaigns\n"
        "We retain inactive account records indefinitely without advance notice."
    )

    def test_bug1_range_upper_bound_and_embedded_foreign_refs(self):
        # Invalid range endpoints (ASCII hyphen, en-dash, em-dash)
        for bad in (
            "Section 9 / Rule 10-99",
            "Rule 10–99",
            "Rule 10—24",
            "Rules 20-25",
            "Rule 0-5",
            "Section 10-45",
            "Sections 44–45",
            "Section 0—5",
            "§§ 45-50",
            "Section 8(7), Rules 10-12-99",
            "Sec. 6(4)-99",
            "Rule 2025",
            "DPDP Rules 2025",
            "Section 16 / GDPR Art. 44",
            "§16 / CCPA",
            "Section 16 / Art. 44",
            "",
            "General privacy law principles",
        ):
            self.assertFalse(cr.is_valid_dpdp_statute_reference(bad), f"Expected False for: {bad!r}")

    def test_bug6_plural_and_section_symbol_notation(self):
        for good in (
            "Sections 11-14",
            "Rules 10-12",
            "Rules 10–12",
            "Rule 1—23",
            "§6(1)",
            "§§ 11–14",
            "§§ 1-44",
            "Sec. 6(4)-(6)",
            "Sec. 6(4)–(6)",
            "Sec. 6(1)–6(4)",
            "Secs. 11-14",
            "Sec 9 / Rules 10-12",
            "Rule 8(1)-(2)",
            "DPDP Rules 2025, Rule 15",
            "Sec 6(7)-(9) & Rule 4",
        ):
            self.assertTrue(cr.is_valid_dpdp_statute_reference(good), f"Expected True for: {good!r}")

    def test_bug2_foreign_law_bleed_explicit_rejections_vs_real_claims(self):
        # Explicit rejections/contrasts -> NOT bleed (False)
        non_bleed_cases = [
            {
                "statute_reference": "Section 7",
                "step_2_statute_match": (
                    "Invoking the concept of 'legitimate interest' under GDPR, "
                    "which is not allowed under the Indian DPDP Act 2023."
                ),
            },
            {
                "statute_reference": "Section 3",
                "step_3_semantic_justification": (
                    "The policy mentions CCPA opt-out, though this is not relevant "
                    "to the Indian DPDP Act 2023."
                ),
            },
            {
                "statute_reference": "Section 7",
                "step_2_statute_match": "As opposed to GDPR Art. 6(1)(f), DPDP Section 7 omits legitimate interest.",
            },
            {
                "statute_reference": "Section 16",
                "step_2_statute_match": "Not applicable under GDPR; evaluated strictly under DPDP Section 16.",
            },
            {
                "statute_reference": "Section 8(7)",
                "step_3_semantic_justification": "The policy refers to GDPR Art. 17 erasure, which is inapplicable under DPDP.",
            },
            {
                "statute_reference": "Section 6(1)",
                "step_2_statute_match": "The policy mentions CCPA opt-out, though not relevant to DPDP.",
            },
        ]
        for case in non_bleed_cases:
            self.assertFalse(cr._has_foreign_law_bleed(case), f"False positive bleed for: {case!r}")

        # Actual foreign-law claims -> BLEED (True)
        bleed_cases = [
            {
                "statute_reference": "Section 4",
                "step_2_statute_match": "This clause violates GDPR Art. 6.",
            },
            {
                "statute_reference": "Section 6(1)",
                "step_3_semantic_justification": "Under CCPA, users must be given opt-out.",
            },
            {
                "statute_reference": "Section 8(7)",
                "step_2_statute_match": "Data must be erased pursuant to GDPR Article 17.",
            },
            {
                "statute_reference": "Section 8(5)",
                "step_2_statute_match": "HIPAA requires encrypted storage of health records.",
            },
            {
                "statute_reference": "Section 4",
                "step_2_statute_match": "Violates GDPR Art. 6. Note that GDPR is not applicable under DPDP.",
            },
            {
                "statute_reference": "Section 4",
                "step_2_statute_match": "This violates GDPR Art. 6, though not relevant to DPDP.",
            },
            {
                "statute_reference": "Section 6(1)",
                "step_2_statute_match": "The policy mentions CCPA opt-out, which users must be given.",
            },
            {
                "statute_reference": "Section 16 / GDPR Art. 44",
                "step_2_statute_match": "Cross-border transfer issue.",
            },
        ]
        for case in bleed_cases:
            self.assertTrue(cr._has_foreign_law_bleed(case), f"Missed foreign bleed for: {case!r}")

    def test_bug7_multispan_quote_matching_and_metadata_modes(self):
        policy_norm = cr._norm_text(self.BULLET_POLICY)

        # Exact contiguous match
        exact_q = "We retain inactive account records indefinitely without advance notice."
        self.assertEqual(cr._quote_matches_policy(exact_q, policy_norm), "exact")

        # Valid ordered multi-span matches (non-adjacent lines) using "...", "…", and "[...]"
        ms_ellipsis = (
            "Third-party advertising networks and commercial data brokers ... "
            "We retain inactive account records indefinitely"
        )
        ms_unicode = (
            "We may share your personal data with the following recipients … "
            "Affiliated marketing partners for targeted profiling campaigns"
        )
        ms_bracket = (
            "Third-party advertising networks and commercial data brokers [...] "
            "Affiliated marketing partners for targeted profiling campaigns"
        )
        for q in (ms_ellipsis, ms_unicode, ms_bracket):
            self.assertEqual(cr._quote_matches_policy(q, policy_norm), "ordered_multispan", f"Failed multispan: {q!r}")

        # Colon ": " MUST NOT split into multi-span segments (prevents splicing unrelated clauses)
        ms_colon = (
            "We may share your personal data with the following recipients: "
            "Overseas analytics vendors located outside India: "
            "Affiliated marketing partners for targeted profiling campaigns"
        )
        self.assertIsNone(cr._quote_matches_policy(ms_colon, policy_norm))

        # Negative cases: out-of-order, short segment, >4 segments, duplicate same span, fabricated, single fragment
        out_of_order = (
            "Overseas analytics vendors located outside India ... "
            "Third-party advertising networks and commercial data brokers"
        )
        short_segment = "personal data ... Overseas analytics vendors located outside India"
        too_many_segments = (
            "We may share your personal data with the following recipients ... "
            "Third-party advertising networks ... "
            "Overseas analytics vendors ... "
            "Affiliated marketing partners ... "
            "We retain inactive account records indefinitely"
        )
        duplicate_same_span = (
            "Overseas analytics vendors located outside India ... "
            "Overseas analytics vendors located outside India"
        )
        fabricated = (
            "We sell your medical records to foreign insurers ... "
            "without obtaining your written authorization"
        )
        single_nonmatch = "We completely fabricated this single fragment sentence."
        for bad_q in (out_of_order, short_segment, too_many_segments, duplicate_same_span, fabricated, single_nonmatch):
            self.assertIsNone(cr._quote_matches_policy(bad_q, policy_norm), f"Should reject: {bad_q!r}")

        # Integration through verify_and_merge_findings: verifies quote_match_mode & silence/omission rejection
        merged = cr.verify_and_merge_findings(
            self.BULLET_POLICY,
            "acme.in",
            [
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Section 8(7)",
                            "evidence_quote": exact_q,
                            "omission_check": False,
                        },
                        {
                            "violation_type": "CROSS_BORDER_TRANSFER_VIOLATION",
                            "statute_reference": "Section 16 / Rule 15",
                            "evidence_quote": ms_bracket,
                            "omission_check": False,
                        },
                        {
                            "violation_type": "PURPOSE_LIMITATION_VIOLATION",
                            "statute_reference": "Section 4",
                            "evidence_quote": ms_ellipsis,
                            "omission_check": True,  # MUST be rejected
                        },
                        {
                            "violation_type": "SECURITY_SAFEGUARDS_MISSING",
                            "statute_reference": "Section 8(5)",
                            "evidence_quote": "No mention of encryption safeguards ... does not specify security controls",
                            "omission_check": False,  # silence quote MUST be rejected
                        },
                    ],
                },
                {
                    "source": "statutory_engine",
                    "violations": [
                        {
                            "violation_type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                            "statute_reference": "Section 13(1)",
                            "evidence_quote": "No mention of Grievance Officer contact details.",
                            "detection_mode": "mandatory_omission",
                        },
                    ],
                },
            ],
        )

        self.assertEqual(merged["rejected_counts"]["fabricated_quote"], 2)
        modes_by_type = {v["violation_type"]: v["quote_match_mode"] for v in merged["violations"]}
        self.assertEqual(
            modes_by_type,
            {
                "DATA_RETENTION_LIMIT_EXCEEDED": "exact",
                "CROSS_BORDER_TRANSFER_VIOLATION": "ordered_multispan",
                "GRIEVANCE_REDRESSAL_INADEQUATE": "omission",
            },
        )

    def test_slm_cannot_spoof_deterministic_source_or_scl_injected(self):
        policy = "We process your personal data with consent."
        merged = cr.verify_and_merge_findings(
            policy,
            "spoof.in",
            [
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                            "statute_reference": "Section 13(1)",
                            "evidence_quote": "No mention of a Grievance Officer anywhere.",
                            "detection_mode": "mandatory_omission",
                            "source": "statutory_engine",
                        },
                        {
                            "violation_type": "SECURITY_SAFEGUARDS_MISSING",
                            "statute_reference": "Section 8(5)",
                            "evidence_quote": "Does not disclose encryption controls.",
                            "detection_mode": "mandatory_omission",
                            "_scl_injected": True,
                        },
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "GDPR Art. 17",
                            "evidence_quote": "We process your personal data with consent.",
                            "source": "scl_regex",
                        },
                    ],
                }
            ],
        )
        self.assertEqual(merged["violations"], [])
        self.assertEqual(merged["rejected_counts"]["fabricated_quote"], 2)
        self.assertEqual(merged["rejected_counts"]["foreign_bleed"], 1)

    def test_tree_prefix_matches_sec8_and_rule13_with_parens(self):
        expected_hits = {
            "DPDP Act Sec 8(1)": "sharing_legitimate_and_xborder",
            "DPDP Act Sec 8(2)": "sharing_legitimate_and_xborder",
            "DPDP Act Sec 8(3)": "retention_and_erasure",
            "DPDP Act Sec 8(4)": "security_breach_and_children",
            "DPDP Act Sec 8(5)": "security_breach_and_children",
            "DPDP Act Sec 8(6)": "security_breach_and_children",
            "DPDP Act Sec 8(7)": "retention_and_erasure",
            "DPDP Act Sec 8(8)": "retention_and_erasure",
            "DPDP Act Sec 8(9)": "rights_and_grievance",
            "DPDP Act Sec 8(10)": "rights_and_grievance",
            "DPDP Act Rule 13(1)": "security_breach_and_children",
            "DPDP Act Rule 13(3)": "security_breach_and_children",
            "DPDP Act Rule 13(4)": "sharing_legitimate_and_xborder",
        }
        for key, expected_bucket in expected_hits.items():
            matched_bucket = None
            for pat, bid in cr._TREE_PREFIX_TO_BUCKET:
                if pat.search(key):
                    matched_bucket = bid
                    break
            self.assertEqual(matched_bucket, expected_bucket, f"Wrong bucket for {key!r}: {matched_bucket!r}")

    def test_comma_and_ampersand_out_of_range_statutes_rejected(self):
        for bad in (
            "Section 11, 45",
            "Rules 10, 24",
            "Sections 6 & 99",
            "Sections 6 and 99",
            "Rules 10, 12, and 24",
            "Section 11, 12-45",
            "Sections 6, 0",
        ):
            self.assertFalse(cr.is_valid_dpdp_statute_reference(bad), f"Expected False for: {bad!r}")

        for good in (
            "Section 11, 12",
            "Rules 10, 12",
            "Sections 6 & 7",
            "Sections 6 and 7",
            "Section 6(1), 6(2) and 8(7)",
        ):
            self.assertTrue(cr.is_valid_dpdp_statute_reference(good), f"Expected True for: {good!r}")

    def test_coverage_pct_none_full_dedup_key_rule_id_and_verbatim_admission(self):
        # Two long quotes sharing the exact same first 80 chars but differing later
        shared_prefix = (
            "We retain your personal data indefinitely for internal operational analytics purposes "
            "even after your account is closed "
        )
        q1 = shared_prefix + "including financial billing archives."
        q2 = shared_prefix + "including browsing telemetry histories."
        admission_q = "We omit any mention of a Grievance Officer contact mechanism."
        policy = f"{q1} {q2} {admission_q}"

        merged = cr.verify_and_merge_findings(
            policy,
            "acme.in",
            [
                {
                    "source": "statutory_engine",
                    "violations": [
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Section 8(7)",
                            "evidence_quote": q1,
                            "rule_id": "RULE_RET_01",
                        },
                        {
                            "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                            "statute_reference": "Section 8(7)",
                            "evidence_quote": q2,
                            "rule_id": "RULE_RET_02",
                        },
                    ],
                },
                {
                    "source": "slm",
                    "violations": [
                        {
                            "violation_type": "GRIEVANCE_REDRESSAL_INADEQUATE",
                            "statute_reference": "Section 13(1)",
                            "evidence_quote": admission_q,
                            "omission_check": False,
                        },
                    ],
                },
            ],
        )

        # No bucket_chars provided -> coverage_pct_of_policy MUST be None (never 100.0)
        self.assertIsNone(merged["coverage"]["coverage_pct_of_policy"])
        # Both distinct long quotes preserved (not collapsed at [:80])
        self.assertEqual(len(merged["violations"]), 3)
        rule_ids = [v.get("rule_id") for v in merged["violations"] if v.get("rule_id")]
        self.assertEqual(rule_ids, ["RULE_RET_01", "RULE_RET_02"])
        # Verbatim first-person admission accepted
        self.assertEqual(merged["rejected_counts"]["fabricated_quote"], 0)
        self.assertIn(
            "GRIEVANCE_REDRESSAL_INADEQUATE",
            [v["violation_type"] for v in merged["violations"]],
        )

    def test_legal_keep_re_protects_headings_and_nav_crumbs_with_legal_terms(self):
        raw = "\n".join([
            "Home > Legal > Privacy Policy",
            "Home > Grievance Redressal",
            "Retention",
            "Security",
            "Menu",
            "Accept",
            "We retain your server logs for 7 days and purge logs thereafter.",
            "For exclusive jurisdiction and arbitration in Delaware under Indian DPDP Act.",
            "Submit a complaint to our privacy officer escalation desk.",
        ])
        cleaned = cr.clean_policy_prose(raw)
        self.assertNotIn("Home > Legal > Privacy Policy", cleaned)
        self.assertNotIn("Menu", cleaned.splitlines())
        self.assertNotIn("Accept", cleaned.splitlines())
        self.assertIn("Home > Grievance Redressal", cleaned)
        self.assertIn("Retention", cleaned)
        self.assertIn("Security", cleaned)

        self.assertGreater(
            cr._score_unit_for_bucket("We purge server logs and telemetry after 30 days.", "retention_and_erasure"),
            0.0,
        )
        self.assertGreater(
            cr._score_unit_for_bucket("Exclusive jurisdiction in New York; DPDP Act shall not apply.", "sharing_legitimate_and_xborder"),
            0.0,
        )
        self.assertGreater(
            cr._score_unit_for_bucket("Lodge a complaint with the privacy officer escalation desk.", "rights_and_grievance"),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
