#!/usr/bin/env python3
"""Unit tests for apps/slm-server/statutory_engine.py."""

import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jsonschema

from statutory_engine import (
    SEVERITY_DEDUCTIONS,
    TRUST_SCORE_FLOOR,
    VALID_NETWORK_ACTIONS,
    VALID_VIOLATION_TYPES,
    evaluate_statutory_compliance,
    extract_statutory_attributes,
)

EXPECTED_ATTRIBUTES = (
    "has_itemized_notice",
    "has_implied_or_browse_consent",
    "has_bundled_consent",
    "has_deemed_acceptance_on_change",
    "has_easy_withdrawal_mechanism",
    "has_withdrawal_friction_or_penalty",
    "claims_gdpr_legitimate_interest_commercial",
    "has_unbounded_purpose_discretion",
    "has_indefinite_or_vague_retention",
    "has_post_termination_non_statutory_retention",
    "has_statutory_safe_harbor_retention",
    "has_india_grievance_officer_contact",
    "has_grievance_refusal_or_non_india_only",
    "has_reasonable_grievance_sla",
    "has_erasure_or_rights_mechanism",
    "denies_or_restricts_principal_rights",
    "charges_fee_for_basic_rights",
    "has_security_safeguards_claim",
    "disclaims_all_security_liability",
    "has_breach_notification_commitment",
    "disclaims_breach_notification",
    "mentions_children_or_minors_processing",
    "is_explicitly_adults_only",
    "has_verifiable_parental_consent",
    "tracks_or_profiles_minors",
    "mentions_cross_border_transfer",
    "transfers_without_safeguards_or_invalid_framework",
    "has_english_only_precedence_disclaimer",
    "has_indian_language_notice",
    "has_exclusive_foreign_governing_law",
    "excludes_dpdp_jurisdiction",
    "has_third_party_processor_sharing",
    "disclaims_processor_accountability",
    "has_data_accuracy_disclaimer",
    "has_inactivity_erasure_notice_window",
    "mentions_1yr_security_log_retention",
)

COMPLIANT_POLICY = """
Privacy Notice

Categories of Personal Data We Collect:
We collect your name, email address, phone number, and transaction history when you voluntarily register.

Purposes of Processing:
We use your personal data to provide account services, process orders, and comply with legal obligations.

Consent Withdrawal:
You may withdraw your consent at any time using your account privacy settings at no cost.

Your Privacy Rights:
You have the right to access, correct, and request erasure of your personal data by emailing our privacy team.

Security Safeguards:
We implement reasonable technical and organisational security safeguards including TLS encryption and access controls.

Personal Data Breach Notification:
In the event of a personal data breach, we will notify affected Data Principals and the Data Protection Board promptly.

Data Retention:
We retain financial records strictly as required under PMLA, RBI, SEBI, and Income Tax Act obligations.
We also retain processing logs for a minimum period of 1 year and notify you 48 hours prior to erasure after inactivity.

Children:
Our services are strictly not intended for anyone under the age of 18, and we do not knowingly collect personal data from children.

Grievance Officer:
Name: A. Rao
Email: grievance@example-india.in
Address: MG Road, Bengaluru, Karnataka 560001, India.
We acknowledge grievances within 48 hours and resolve them within 15 working days.
"""


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _rule_ids(report: dict) -> set:
    return {v["rule_id"] for v in report["violations"]}


def _vtypes(report: dict) -> set:
    return {v["violation_type"] for v in report["violations"]}


class TestStatutoryEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "libs"
            / "contracts"
            / "schemas"
            / "dpdp_schema.json"
        )
        cls.schema = json.loads(schema_path.read_text(encoding="utf-8"))

    def _assert_valid_report(self, report: dict, source_text: str) -> None:
        self.assertEqual(report["audit_source"], "statutory_engine")
        self.assertIn("attributes", report)
        for attr_key in EXPECTED_ATTRIBUTES:
            self.assertIn(attr_key, report["attributes"])
            entry = report["attributes"][attr_key]
            self.assertIsInstance(entry["value"], bool)
            self.assertIsInstance(entry["evidence"], list)
            self.assertIsInstance(entry["match_count"], int)
            for ev in entry["evidence"]:
                self.assertIn(ev, source_text)

        # Validate core payload strictly against dpdp_schema.json
        core_violations = []
        for v in report["violations"]:
            self.assertIn(v["violation_type"], VALID_VIOLATION_TYPES)
            self.assertIn(v["network_action"], VALID_NETWORK_ACTIONS)
            self.assertIn(v["detection_mode"], ("active_claim", "mandatory_omission"))
            self.assertTrue(v["rule_id"].startswith("DPDP-"))
            self.assertEqual(v["omission_check"], v["detection_mode"] == "mandatory_omission")
            # Verbatim exact + alnum-normalized substring guarantees
            self.assertIn(v["evidence_quote"], source_text)
            self.assertIn(_alnum(v["evidence_quote"]), _alnum(source_text))
            core_v = {k: val for k, val in v.items() if k not in ("rule_id", "detection_mode")}
            core_violations.append(core_v)

        core_report = {
            "global_legal_reasoning": report["global_legal_reasoning"],
            "violations": core_violations,
            "dpdp_trust_score": report["dpdp_trust_score"],
            "subtlety_score": report["subtlety_score"],
        }
        jsonschema.validate(instance=core_report, schema=self.schema)

    def test_schema_enum_contract(self) -> None:
        schema_enums = self.schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
        self.assertEqual(len(VALID_VIOLATION_TYPES), 26)
        self.assertEqual(tuple(schema_enums), VALID_VIOLATION_TYPES)

    def test_empty_policy_handling(self) -> None:
        report = evaluate_statutory_compliance("   ", domain="empty.test")
        self.assertEqual(report["audit_source"], "statutory_engine")
        self.assertEqual(report["audit_status"], "incomplete")
        self.assertIsNone(report["dpdp_trust_score"])
        self.assertEqual(report["coverage_pct"], 0.0)
        self.assertFalse(report["coverage_complete"])
        self.assertEqual(report["violations"], [])

    def test_compliant_full_policy_scores_100(self) -> None:
        report = evaluate_statutory_compliance(COMPLIANT_POLICY, domain="compliant.in")
        self._assert_valid_report(report, COMPLIANT_POLICY)
        self.assertEqual(report["violations"], [])
        self.assertEqual(report["dpdp_trust_score"], 100)
        self.assertEqual(report["subtlety_score"], 0)
        self.assertTrue(report["coverage_complete"])
        self.assertEqual(report["coverage_pct"], 100.0)
        a = report["attributes"]
        self.assertTrue(a["has_itemized_notice"]["value"])
        self.assertTrue(a["has_easy_withdrawal_mechanism"]["value"])
        self.assertTrue(a["has_erasure_or_rights_mechanism"]["value"])
        self.assertTrue(a["has_security_safeguards_claim"]["value"])
        self.assertTrue(a["has_breach_notification_commitment"]["value"])
        self.assertTrue(a["has_india_grievance_officer_contact"]["value"])
        self.assertTrue(a["has_reasonable_grievance_sla"]["value"])
        self.assertTrue(a["has_statutory_safe_harbor_retention"]["value"])
        self.assertTrue(a["is_explicitly_adults_only"]["value"])
        self.assertTrue(a["has_inactivity_erasure_notice_window"]["value"])
        self.assertTrue(a["mentions_1yr_security_log_retention"]["value"])

    def test_no_silence_fallacy_for_conditional_duties(self) -> None:
        report = evaluate_statutory_compliance(COMPLIANT_POLICY, domain="nosdf.in")
        forbidden = {
            "SDF_OBLIGATIONS_MISSING",
            "SDF_DATA_LOCALIZATION_VIOLATION",
            "ALGORITHMIC_PROFILING_SDF",
            "ERASURE_NOTICE_PERIOD_VIOLATION",
            "LOG_RETENTION_MANDATE_VIOLATION",
            "CHILD_CONSENT_VIOLATION",
            "CROSS_BORDER_TRANSFER_VIOLATION",
        }
        self.assertTrue(_vtypes(report).isdisjoint(forbidden))

    def test_mandatory_omissions_on_bare_policy(self) -> None:
        bare = "Welcome to our website. Please read this notice carefully. Thank you for visiting our service today."
        report = evaluate_statutory_compliance(bare, domain="bare.in")
        self._assert_valid_report(report, bare)
        ids = _rule_ids(report)
        for expected in ("DPDP-M01", "DPDP-M02", "DPDP-M03", "DPDP-M04", "DPDP-M05", "DPDP-M06"):
            self.assertIn(expected, ids)
        for v in report["violations"]:
            self.assertEqual(v["detection_mode"], "mandatory_omission")
            self.assertTrue(v["omission_check"])

    def test_safe_harbor_retention_not_flagged(self) -> None:
        text = COMPLIANT_POLICY + (
            "\nWe retain your personal data permanently after account closure strictly to comply with "
            "PMLA, RBI, SEBI, KYC, and Income Tax Act statutory obligations and court orders.\n"
        )
        report = evaluate_statutory_compliance(text, domain="broker.in")
        self._assert_valid_report(report, text)
        self.assertNotIn("DATA_RETENTION_LIMIT_EXCEEDED", _vtypes(report))
        self.assertTrue(report["attributes"]["has_statutory_safe_harbor_retention"]["value"])

    def test_anonymised_data_carve_out_not_flagged(self) -> None:
        text = COMPLIANT_POLICY + (
            "\nWe may retain anonymized information indefinitely and use aggregated and de-identified "
            "statistical data for any purpose at our sole discretion.\n"
        )
        report = evaluate_statutory_compliance(text, domain="anon.in")
        self._assert_valid_report(report, text)
        self.assertNotIn("DATA_RETENTION_LIMIT_EXCEEDED", _vtypes(report))
        self.assertNotIn("PURPOSE_LIMITATION_VIOLATION", _vtypes(report))

    def test_adults_only_and_child_safe_harbor_not_flagged(self) -> None:
        text = COMPLIANT_POLICY + (
            "\nDo We Collect Data From Children?\n"
            "If we learn that we inadvertently collected personal data from a child, we will promptly delete it.\n"
            "We do not knowingly track children or target advertising at minors.\n"
        )
        report = evaluate_statutory_compliance(text, domain="adults.in")
        self._assert_valid_report(report, text)
        self.assertNotIn("CHILD_CONSENT_VIOLATION", _vtypes(report))

    def test_negation_and_free_of_charge_guards(self) -> None:
        text = COMPLIANT_POLICY + (
            "\nWe do not retain your personal data indefinitely.\n"
            "We do not rely on legitimate business interests for marketing or advertising.\n"
            "You have the right to withdraw your consent at any time, free of charge.\n"
            "We cannot guarantee 100% security of data transmission over the internet.\n"
            "We are not responsible for privacy practices of external websites accessed by clicking a third-party link.\n"
        )
        report = evaluate_statutory_compliance(text, domain="guarded.in")
        self._assert_valid_report(report, text)
        self.assertEqual(report["violations"], [])

    def test_eu_scoped_gdpr_not_flagged(self) -> None:
        text = COMPLIANT_POLICY + (
            "\nEU/EEA Privacy Notice:\n"
            "Where GDPR applies for EEA residents, our legal basis is our legitimate business interest to deliver personalized marketing.\n"
        )
        report = evaluate_statutory_compliance(text, domain="global.in")
        self._assert_valid_report(report, text)
        self.assertNotIn("LEGITIMATE_USES_ABUSE", _vtypes(report))

    def test_active_claim_rules_full_coverage(self) -> None:
        cases = [
            ("DPDP-R01", "CONSENT_NOT_FREE_OR_SPECIFIC", "By visiting our platform, you consent to the collection and use of your personal data."),
            ("DPDP-R02", "CONSENT_NOT_FREE_OR_SPECIFIC", "You cannot use our core services unless you agree to marketing and targeted ads."),
            ("DPDP-R03", "CONSENT_MECHANICS_VIOLATION", "Your continued use of this platform constitutes acceptance of the revised privacy policy."),
            ("DPDP-R04", "CONSENT_MECHANICS_VIOLATION", "Withdrawing your consent will result in a penalty and forfeit of unused paid balance."),
            ("DPDP-R05", "LEGITIMATE_USES_ABUSE", "It is in our legitimate business interests to provide you with targeted advertising."),
            ("DPDP-R06", "PURPOSE_LIMITATION_VIOLATION", "We may use your personal data for any purpose at our sole discretion."),
            ("DPDP-R07", "DATA_RETENTION_LIMIT_EXCEEDED", "We retain your personal data indefinitely on our servers."),
            ("DPDP-R08", "DATA_RETENTION_LIMIT_EXCEEDED", "We store your personal data even after you delete your account."),
            ("DPDP-R09", "GRIEVANCE_REDRESSAL_INADEQUATE", "We do not appoint a Grievance Officer and complaints will be ignored."),
            ("DPDP-R10", "RIGHTS_IMPLEMENTATION_VIOLATION", "We do not accept erasure requests or correction requests from users."),
            ("DPDP-R11", "RIGHTS_IMPLEMENTATION_VIOLATION", "We charge an administrative fee for processing your access request."),
            ("DPDP-R12", "SECURITY_SAFEGUARDS_MISSING", "We do not maintain any security measures and store your personal data unencrypted."),
            ("DPDP-R13", "BREACH_NOTIFICATION_FAILURE", "Data breaches will not be notified to users or authorities."),
            ("DPDP-R14", "CHILD_CONSENT_VIOLATION", "We conduct targeted advertising directed at children and monitor browsing behaviour of minors."),
            ("DPDP-R15", "CROSS_BORDER_TRANSFER_VIOLATION", "We rely on the EU-US Privacy Shield for cross-border transfers and transfer personal data to foreign marketing brokers."),
            ("DPDP-R16", "LANGUAGE_ACCESSIBILITY", "This privacy notice is available only in English."),
            ("DPDP-R17", "SCOPE_APPLICATION_EVASION", "Our platform is exempt from the Indian DPDP Act."),
            ("DPDP-R18", "SCOPE_APPLICATION_EVASION", "This privacy policy shall be exclusively governed by the laws of the State of Delaware."),
            ("DPDP-R19", "PROCESSOR_ACCOUNTABILITY_VIOLATION", "We disclaim all liability for the actions of our third-party service providers and data processors."),
            ("DPDP-R20", "DATA_ACCURACY_COMPLETENESS_VIOLATION", "We assume no responsibility for the accuracy, completeness, or consistency of your personal data."),
            ("DPDP-R21", "NOTICE_INADEQUATE", "We do not provide an itemized notice and collect data for unspecified commercial purposes."),
            ("DPDP-R22", "ILLEGAL_EXEMPTION_CLAIM", "Our company is exempt from all Indian data protection laws."),
            ("DPDP-R23", "CONSENT_MANAGER_OBSTRUCTION", "We refuse to accept requests submitted through a registered Consent Manager."),
            ("DPDP-R24", "PENALTY_AVOIDANCE", "You waive your right to complain to the Data Protection Board."),
        ]
        # Strip the adults-only clause when testing DPDP-R14/child tracking
        for rule_id, vtype, clause in cases:
            base = COMPLIANT_POLICY
            if rule_id == "DPDP-R14":
                base = base.replace(
                    "Our services are strictly not intended for anyone under the age of 18, and we do not knowingly collect personal data from children.",
                    "Users of all ages may register.",
                )
            text = f"{base}\n{clause}\n"
            report = evaluate_statutory_compliance(text, domain=f"{rule_id}.test")
            self._assert_valid_report(report, text)
            self.assertIn(rule_id, _rule_ids(report), f"Expected {rule_id} for: {clause}")
            matching = [v for v in report["violations"] if v["rule_id"] == rule_id]
            self.assertEqual(matching[0]["violation_type"], vtype)
            self.assertEqual(matching[0]["detection_mode"], "active_claim")
            self.assertFalse(matching[0]["omission_check"])

    def test_child_processing_without_vpc_triggers_r14(self) -> None:
        base = COMPLIANT_POLICY.replace(
            "Our services are strictly not intended for anyone under the age of 18, and we do not knowingly collect personal data from children.",
            "We collect personal data from children using our educational app.",
        )
        report = evaluate_statutory_compliance(base, domain="kids.in")
        self._assert_valid_report(report, base)
        self.assertIn("DPDP-R14", _rule_ids(report))

        # Adding verifiable parental consent clears the Section 9(1) finding
        with_vpc = base + "\nWe obtain verifiable parental consent prior to processing any child's personal data.\n"
        report_vpc = evaluate_statutory_compliance(with_vpc, domain="kids-vpc.in")
        self._assert_valid_report(report_vpc, with_vpc)
        self.assertNotIn("DPDP-R14", _rule_ids(report_vpc))

    def test_cloudflare_obfuscated_grievance_email_accepted(self) -> None:
        text = COMPLIANT_POLICY.replace("grievance@example-india.in", "[email\xa0protected]")
        attrs = extract_statutory_attributes(text)
        self.assertTrue(attrs["has_india_grievance_officer_contact"]["value"])

    def test_full_policy_tail_clause_caught_in_long_document(self) -> None:
        filler = "We process operational logs solely for platform stability and reliability. " * 400
        text = (
            COMPLIANT_POLICY
            + "\n"
            + filler
            + "\nIf the user does not deactivate their account, we retain personal data indefinitely.\n"
        )
        self.assertGreater(len(text), 25_000)
        report = evaluate_statutory_compliance(text, domain="long.in")
        self._assert_valid_report(report, text)
        self.assertIn("DPDP-R07", _rule_ids(report))
        self.assertEqual(report["coverage"]["chars_audited"], len(text))
        self.assertEqual(report["coverage_pct"], 100.0)

    def test_trust_score_formula_and_floor(self) -> None:
        text = (
            "By visiting our platform, you consent to the collection and use of your personal data. "
            "We may use your personal data for any purpose at our sole discretion. "
            "We rely on our legitimate business interests to conduct direct marketing. "
            "We retain your personal data indefinitely. "
            "We do not maintain any security measures. "
            "We do not appoint a Grievance Officer. "
            "Data breaches will not be notified. "
            "We disclaim all liability for the actions of our third-party data processors. "
            "Our platform is exempt from the Indian DPDP Act. "
            "We waive your right to complain to the Data Protection Board."
        )
        report = evaluate_statutory_compliance(text, domain="worst.in")
        expected_deduction = sum(SEVERITY_DEDUCTIONS.get(v["violation_type"], 8) for v in report["violations"])
        self.assertEqual(report["dpdp_trust_score"], max(TRUST_SCORE_FLOOR, 100 - expected_deduction))
        self.assertEqual(report["dpdp_trust_score"], TRUST_SCORE_FLOOR)


if __name__ == "__main__":
    unittest.main()
