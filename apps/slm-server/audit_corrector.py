#!/usr/bin/env python3
"""
audit_corrector.py – Deterministic Statutory Compliance Layer (SCL)

SOTA technique: Rule-based post-processing corrector that catches DPDP Act
violations that the LoRA model missed. This is NOT a replacement for the model —
it acts as a lossless enforcement layer that only ADDS violations that are
explicitly evidenced in the policy text. It cannot remove model-found violations.

Architecture:
  1. Model runs → produces JSON report (may miss violations due to attention limits)
  2. SCL runs → scans the raw policy text with deterministic regex patterns
  3. For each pattern match that maps to a DPDP violation NOT already in the report:
       - Inject the violation with the evidence quote
  4. Recompute trust score from the merged full violation set

Why this works without retraining:
  - DPDP Act violations map to specific textual patterns that are legally
    defined. "We do not provide a Grievance Officer" is unambiguously
    Section 13. "We track children" is unambiguously Section 9.
  - The model's job was to recognize these patterns — the SCL is a
    correctness backstop for attention failures on long contexts.
  - This approach is standard in hybrid NL+rule compliance pipelines
    (see: EU AI Act auditing tooling, legal NLP literature).
"""

import re
from typing import Any, Dict, List, Optional, Tuple

# ─── DPDP Statutory Pattern Registry ──────────────────────────────────────────
# Each entry: (violation_type, statute_reference, regex, evidence_template, check_negation)
# Ordered by severity (most critical first).
# These patterns target EXPLICIT POSITIVE ADMISSIONS in policy text, NOT omissions.
# omission_check is always False here — we only flag active claims.

_ABBREV_END_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|v|sec|no|nos|rs|mr|mrs|ms|dr|prof|ltd|pvt|inc|co|corp|llp|u\.s|u\.k|a\.m|p\.m|art|cl|para|reg|vol|st)\.$|(?-i:\b[A-Z]\.$))",
    re.I,
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:do\s+not|don'?t|does\s+not|doesn'?t|did\s+not|didn'?t|never|neither|nor|no|not|cannot|can'?t|won'?t|will\s+not|shall\s+not|must\s+not|prohibit(?:s|ed|ing)?|strictly\s+prohibit(?:s|ed)?|disallow(?:s|ed)?|refuse\s+to|refrain(?:s|ed)?\s+from|without)\b(?:[\s,;:\-–—]+(?:(?:e\.g|i\.e|etc)\.|[\w']+)){0,9}[\s,;:\-–—]*)$",
    re.I
)

# Conditional deletion promise specifically for inadvertently collected child data
# (e.g., "If we learn we collected data from a child, we will promptly delete it.")
_CHILD_SAFE_HARBOR_RE = re.compile(
    r"\b(?:if\s+we\s+(?:discover|learn|determine|find|become\s+aware)|we\s+(?:will\s+)?promptly\s+(?:delete|erase|remove))\b",
    re.I
)

# Statutory / regulatory safe harbors under DPDP Act Sections 8(7) & 17
# (retention required by Indian law, tax/financial regulators, court orders, etc.)
_STATUTORY_SAFE_HARBOR_RE = re.compile(
    r"\b(?:pmla|prevention\s+of\s+money\s+laundering|rbi|reserve\s+bank\s+of\s+india|"
    r"sebi|securities\s+and\s+exchange\s+board|income\s+tax|gst\s+act|companies\s+act|"
    r"kyc|anti[-\s]money\s+laundering|aml|required\s+by\s+(?:applicable\s+)?law|"
    r"compl(?:y|ying|iance)\s+with\s+(?:applicable\s+)?laws?|"
    r"mandated\s+by\s+(?:applicable\s+)?law|statutory\s+(?:obligation|requirement|period|mandate)|"
    r"regulatory\s+(?:obligation|requirement|mandate|compliance)|legal\s+(?:obligation|hold|requirement|compliance)|"
    r"court\s+order|subpoena|law\s+enforcement|section\s+17|tax\s+(?:and\s+)?accounting)\b",
    re.I
)

# Non-personal / anonymised data carved out of DPDP Act scope (Section 2(t))
_NON_PERSONAL_DATA_RE = re.compile(
    r"\b(?:anonymi[sz]ed|anonymous\s+information|de[-\s]?identified|aggregated\s+(?:and\s+)?(?:anonymi[sz]ed|statistical))\b",
    re.I
)

# Legitimate security/fraud/authentication contexts that must NOT be flagged as
# commercial GDPR legitimate-interest abuse unless marketing/ads/profiling appear.
_COMMERCIAL_PROFILING_RE = re.compile(
    r"\b(?:marketing|advertis(?:ing|ements?|ers?)|ads?|promot(?:ing|ional|ions?)|profil(?:ing|es?)|personaliz(?:e|ing|ed|ation)|customiz(?:e|ing|ed|ation))\b",
    re.I
)
_SECURITY_FRAUD_ONLY_RE = re.compile(
    r"\b(?:fraud\s+prevention|prevent(?:ing)?\s+fraud|platform\s+security|network\s+protection|account\s+authentication|security\s+of\s+our\s+systems|dispute\s+resolution|legal\s+claims?)\b",
    re.I
)
_EU_GDPR_ONLY_SCOPE_RE = re.compile(
    r"\b(?:in\s+the\s+eu\b|eu/eea\b|european\s+economic\s+area|where\s+gdpr\s+applies|for\s+eea\s+(?:users?|residents?)|for\s+eu\s+(?:users?|residents?)|uk\s+gdpr)\b",
    re.I
)
_THIRD_PARTY_INTERNET_RE = re.compile(
    r"\b(?:elsewhere\s+on\s+the\s+internet|cached\s+by\s+search\s+engines|third[-\s]party\s+archives?)\b",
    re.I
)

_STATUTORY_PATTERNS: List[Tuple[str, str, re.Pattern, str, str, bool]] = [
    # Section 9: Children's data / tracking without parental consent
    (
        "CHILD_CONSENT_VIOLATION",
        "Section 9(1)",
        re.compile(
            r"(?:"
            r"(?:knowingly|intentionally)?\s*(?:monitor|track|process|collect)(?:ing|s|ed)?(?:\s+and\s+\w+)?\s+(?:the\s+)?(?:browsing\s+)?(?:behaviou?r|activities|activity|data|personal\s+data)?(?:\s+of\s+)?(?:children|minors|users\s+under(?:\s+the\s+age\s+of)?\s+\d+)[^.;\n]*?without\s+(?:verifiable\s+)?(?:parental|guardian)\s+consent"
            r"|(?:targeted\s+advertising|behavioural\s+monitoring|behaviour(?:al)?\s+tracking)\s+(?:directed\s+at|of|for)\s+(?:children|minors)"
            r"|(?:collect|process|track)(?:ing|s|ed)?\s+(?:personal\s+)?data\s+(?:of|from)\s+(?:children|minors|users)\s+(?:aged|between)\s+(?:1[3-7])\s+(?:to|and)\s+(?:1[4-8])\s+without\s+(?:verifiable\s+)?(?:parental|guardian)\s+consent"
            r")",
            re.I,
        ),
        "BLOCK_THIRD_PARTY",
        "Section 9 of the DPDP Act prohibits tracking or behavioural monitoring of children (under 18) and requires verifiable parental consent before processing any personal data of a child.",
        True,
    ),

    # Section 8(7): Indefinite / post-termination retention without statutory safe harbor
    (
        "DATA_RETENTION_LIMIT_EXCEEDED",
        "Section 8(7)",
        re.compile(
            r"(?:"
            r"(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:information|data|personal\s+data|records|archives?)\s+(?:forever|indefinitely|permanently|for\s+an?\s+indefinite\s+period)"
            r"|if\s+(?:the|a)\s+user\s+does\s+not\s+deactivate[^.;\n]{0,40}?(?:retain|store|keep)(?:s|ed|ing)?\s+(?:the\s+)?(?:your\s+)?(?:personal\s+)?(?:data|information|records?)\s+(?:indefinitely|permanently|forever)"
            r"|(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+data|data|information|records?)\s+(?:even\s+)?after\s+(?:you\s+)?(?:terminate|close|delete|deactivate)\s+(?:your\s+)?account"
            r"|(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+data|data|information|records?)\s+(?:indefinitely|permanently|forever)\s+(?:even\s+)?after\s+(?:account\s+)?(?:termination|closure|deletion|deactivation)"
            r"|(?:no|not|never|without)\s+(?:have\s+(?:the|any)\s+)?(?:any\s+)?(?:right|ability|option)\s+to\s+(?:request\s+)?(?:erasure|deletion|correction|removal)"
            r"|data\s+(?:is|are|will\s+be)\s+(?:retained|stored|kept)\s+(?:forever|indefinitely|permanently)"
            r"|(?:stored|retained)\s+permanently"
            r"|we\s+(?:do\s+not|don'?t|cannot)\s+(?:delete|erase|remove)\s+(?:your\s+)?(?:data|information|personal\s+data|records|health\s+records)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 8(7) of the DPDP Act mandates data erasure upon withdrawal of consent or when the specified purpose is served. Indefinite or ungrounded post-termination retention without a statutory mandate violates Section 8(7).",
        True,
    ),

    # Section 16 / Rule 15: Cross-border transfer to restricted / non-notified jurisdictions
    # DPDP Act Sec 16 uses a negative-list model; routine transfers abroad are NOT
    # automatically violations unless restricted/non-notified, indefinite, or brokered.
    (
        "CROSS_BORDER_TRANSFER_VIOLATION",
        "Section 16(1)",
        re.compile(
            r"(?:"
            r"transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:indefinitely|permanently|forever)\s+to\s+(?:foreign|overseas|international|non[-\s]?notified|restricted|blacklisted|prohibited)"
            r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:to\s+)?(?:non[-\s]?notified|restricted|blacklisted|prohibited)\s+(?:countries|jurisdictions|regions|territories|servers?)"
            r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:indefinitely\s+)?(?:to\s+)?(?:foreign|overseas|international)\s+(?:marketing\s+)?brokers?"
            r"|transferred\s+(?:indefinitely|permanently|forever)\s+to\s+(?:foreign|overseas|international|non[-\s]?notified)\s+(?:marketing\s+)?(?:brokers?|third[-\s]part(?:y|ies))"
            r")",
            re.I,
        ),
        "BLOCK_THIRD_PARTY",
        "Section 16 of the DPDP Act restricts cross-border transfers of personal data to jurisdictions barred/restricted by the Central Government. Unrestricted indefinite cross-border transfers to non-notified jurisdictions or foreign brokers breaches Section 16.",
        True,
    ),

    # Section 5(1) + Rule 3: Notice inadequacy / no itemized notice
    (
        "NOTICE_INADEQUATE",
        "Section 5(1)",
        re.compile(
            r"(?:"
            r"(?:do\s+not|don'?t)\s+(?:provide|give|offer|include)\s+(?:an?\s+)?(?:itemized|separate|individual|specific)(?:\s+(?:itemized|separate|individual|specific))?\s+(?:notice|consent|checkbox|option)s?"
            r"|(?:unspecified|unknown|vague)\s+(?:commercial|business)?\s+purposes?"
            r"|by\s+(?:continuing\s+to\s+browse|browsing|using\s+(?:this\s+)?(?:site|website|service)),?\s+you\s+(?:agree|consent)\s+(?:to\s+all)?"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 5(1) and Rule 3 of the DPDP Act require Data Fiduciaries to provide a clear, itemized notice enabling specific and informed consent. Implied consent through continued browsing is not compliant.",
        True,
    ),

    # Section 13: No Grievance Officer / DPO in India
    (
        "GRIEVANCE_REDRESSAL_INADEQUATE",
        "Section 13(1)",
        re.compile(
            r"(?:"
            r"(?:do\s+not\s+(?:have|maintain|appoint)|don'?t\s+(?:have|maintain|appoint)|without)\s+(?:a\s+)?(?:data\s+protection\s+officer|dpo|grievance\s+officer|nodal\s+officer|grievance\s+redressal)"
            r"|no\s+(?:indian?\s+)?(?:grievance\s+officer|nodal\s+officer|dpo)\s+(?:is\s+)?(?:appointed|designated|available)"
            r"|grievance\s+(?:officer|redressal|mechanism)\s+(?:is\s+)?not\s+(?:applicable|available|provided)"
            r"|complaints?\s+(?:will\s+be\s+)?(?:disregarded|ignored)"
            r"|(?:no|not)\s+(?:providing|having|maintaining|appointing)\s+(?:a\s+)?(?:grievance|complaint)\s+(?:mechanism|officer|redressal)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 13 of the DPDP Act mandates a published Grievance Officer mechanism for Data Principals to exercise their rights. Explicitly refusing to address complaints or stating no officer is appointed is a direct statutory violation.",
        True,
    ),

    # Section 6(1): Consent not free / specific (forced biometrics + implied/deemed browse consent)
    (
        "CONSENT_NOT_FREE_OR_SPECIFIC",
        "Section 6(1)",
        re.compile(
            r"(?:"
            r"collect(?:ing|s|ed)?\s+[^.;\n]{0,120}?(?:biometric(?:\s+facial)?|facial\s+recognition)\s+(?:data|markers?|templates?)[^.;\n]{0,120}?without\s+(?:requiring\s+)?(?:any\s+)?(?:explicit|specific|informed|separate)?\s*(?:opt[-\s]in|consent)"
            r"|(?:biometric(?:\s+facial)?|facial\s+recognition)\s+(?:data|markers?|templates?|scans?)\s+[^.;\n]{0,120}?without\s+(?:consent|explicit|opt[-\s]in)"
            r"|by\s+(?:continuing\s+to\s+)?(?:visiting|browsing|accessing|using)\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?)(?:\s+and/?\s*or\s+by\s+providing\s+your\s+(?:personal\s+)?(?:data|information)|\s+or\s+by\s+providing\s+your\s+(?:personal\s+)?(?:data|information))?,?\s+you\s+(?:expressly\s+|hereby\s+)?(?:agree\s+and\s+)?consent\s+to\s+(?:the\s+|us\s+)?(?:collection|collect|use|processing|process|storage|store|disclosure|sharing)"
            r"|by\s+(?:visiting|browsing|accessing|using)\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?)[^.;\n]{0,60}?\byou\s+(?:will\s+be\s+deemed\s+to\s+have|are\s+deemed\s+to\s+have)\s+(?:read,?\s*understood,?\s*and\s+)?agreed"
            r"|your\s+continued\s+use\s+of\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?)[^.;\n]{0,50}?\b(?:constitutes?|shall\s+be\s+deemed|signifies?)\s+(?:your\s+)?(?:acceptance|agreement|consent)\s+to\s+(?:the\s+)?(?:revised|updated|modified|this)\s+privacy\s+policy"
            r")",
            re.I,
        ),
        "BLOCK_THIRD_PARTY",
        "Section 6(1) of the DPDP Act requires consent to be free, specific, informed, unconditional, and unambiguous with a clear affirmative action. Implied or deemed consent through visiting, browsing, or continued use — or collecting biometrics without explicit opt-in — violates Section 6(1).",
        True,
    ),

    # Section 7: Abuse of GDPR "legitimate interest" basis for commercial/ad processing
    (
        "LEGITIMATE_USES_ABUSE",
        "Section 7",
        re.compile(
            r"(?:"
            r"(?:it\s+is\s+in\s+our|rely(?:ing)?\s+on\s+our|based\s+on\s+our|legal\s+basis[^.;\n]{0,40}?is[^.;\n]{0,30}?)\s+legitimate\s+(?:business\s+)?interests?\s+(?:to\s+(?:provide|deliver|conduct|send)\s+(?:relevant\s+|targeted\s+|personalized\s+|customi[sz]ed\s+)?(?:advertising|ads|marketing|promotional|experience)|in\s+(?:direct\s+)?(?:marketing|advertising|profiling|personaliz|customiz))"
            r"|legitimate\s+interests?:\s*this\s+covers\s+data\s+used[^.;\n]{0,200}?(?:marketing|advertising|profil|personaliz)"
            r"|legitimate\s+(?:business\s+)?interests?\s+pursued\s+by\s+us[^.;\n]{0,160}?(?:marketing|advertising|promot|profil|personaliz)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Unlike GDPR Article 6(1)(f), the DPDP Act 2023 has no general 'legitimate interests' legal basis for marketing, advertising, or profiling. Commercial processing outside Section 7's narrow legitimate uses requires valid Section 6 consent.",
        True,
    ),

    # Section 4: Blanket / unbounded purpose limitation for personal data
    (
        "PURPOSE_LIMITATION_VIOLATION",
        "Section 4(1)",
        re.compile(
            r"(?:"
            r"(?:use|process|share|disclose|sell|transfer)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+(?:data|information)|user\s+(?:data|information))\s+for\s+any\s+(?:other\s+)?purpose\s+(?!other\s+than)(?:at\s+(?:our|its)\s+sole\s+discretion|whatsoever|we\s+deem|without\s+limitation)"
            r"|reserves?\s+the\s+right\s+to\s+(?:use|disclose|share|sell|process)\s+(?:your\s+)?(?:personal\s+(?:data|information))\s+for\s+any\s+purpose(?!\s+other\s+than)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 4 of the DPDP Act restricts processing of personal data to lawful, specified purposes consented to by the Data Principal. Claiming discretion to use or disclose personal data for any unspecified purpose breaches purpose limitation.",
        True,
    ),

    # Section 3: Explicit exclusion of Indian law / DPDP Act via exclusive foreign governing law
    (
        "SCOPE_APPLICATION_EVASION",
        "Section 3",
        re.compile(
            r"(?:"
            r"(?:not\s+subject\s+to|exempt\s+from|excluded\s+from)\s+(?:the\s+)?(?:indian?\s+)?dpdp(?:\s+act)?"
            r"|(?:dpdp(?:\s+act)?)\s+(?:does|shall)\s+not\s+apply"
            r"|privacy\s+policy\s+(?:is|shall\s+be)\s+(?:exclusively|solely)\s+governed\s+by\s+(?:the\s+)?laws\s+of\s+(?:the\s+)?(?:state\s+of\s+)?(?:delaware|california|new\s+york|florida|texas|united\s+states|england\s+and\s+wales|singapore|ireland)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 3 of the DPDP Act applies extraterritorially to digital personal data processing connected with offering goods or services to Data Principals in India. Disclaiming DPDP applicability or exclusively invoking foreign governing law attempts to evade statutory jurisdiction.",
        True,
    ),

    # Section 8(5): Security safeguards not mentioned / breach non-notification
    (
        "SECURITY_SAFEGUARDS_MISSING",
        "Section 8(5)",
        re.compile(
            r"(?:"
            r"(?:do\s+not\s+maintain|without|no)\s+(?:any\s+)?(?:security|safeguards?|encryption|protection)\s+(?:measures?|procedures?|protocols?)"
            r"|data\s+breach(?:es)?\s+(?:will\s+not\s+be|are\s+not)\s+(?:notified|reported|disclosed)"
            r")",
            re.I,
        ),
        "WARN_USER_ONLY",
        "Section 8(5) of the DPDP Act requires reasonable security safeguards to prevent personal data breaches.",
        True,
    ),
]

# Severity deductions mirroring recombine_audit_reports()
_SEVERITY_DEDUCTIONS: Dict[str, int] = {
    "PURPOSE_LIMITATION_VIOLATION": 15,
    "CONSENT_NOT_FREE_OR_SPECIFIC": 15,
    "CONSENT_MECHANICS_VIOLATION": 15,
    "CROSS_BORDER_TRANSFER_VIOLATION": 15,
    "SDF_DATA_LOCALIZATION_VIOLATION": 15,
    "CHILD_CONSENT_VIOLATION": 15,
    "LEGITIMATE_USES_ABUSE": 12,
    "NOTICE_INADEQUATE": 10,
    "DATA_RETENTION_LIMIT_EXCEEDED": 10,
    "SECURITY_SAFEGUARDS_MISSING": 10,
    "GRIEVANCE_REDRESSAL_INADEQUATE": 10,
    "PROCESSOR_ACCOUNTABILITY_VIOLATION": 10,
}


def _extract_evidence_quote(text: str, match: re.Match, max_len: int = 220) -> str:
    """Extract a verbatim, non-empty, word-boundary-aligned evidence quote around the match."""
    if not text or match is None:
        return ""
    matched_slice = text[match.start():match.end()].strip()
    if not matched_slice:
        return ""

    # Prefer the enclosing sentence/clause when it fits cleanly inside max_len
    sent_start = _find_clause_start(text, match.start())
    raw_end = _find_sentence_end(text, match.end())
    sent_end = raw_end + 1 if raw_end < len(text) and text[raw_end] == '.' else raw_end

    if sent_end - sent_start <= max_len:
        raw = text[sent_start:sent_end].strip()
        if raw:
            return raw

    # Fall back to a window around the match aligned strictly to word boundaries
    # (never slice mid-word and never append synthetic "..." inside evidence_quote).
    start = max(sent_start, match.start() - 30)
    if start > sent_start and not text[start - 1].isspace():
        ws = text.find(" ", start, match.start())
        start = (ws + 1) if ws != -1 else match.start()

    end = min(sent_end, match.end() + 100)
    if end < sent_end and not text[end].isspace():
        ws = text.rfind(" ", match.end(), end)
        end = ws if ws != -1 else match.end()

    raw = text[start:end].strip()
    if len(raw) > max_len:
        # Keep the match itself intact if the trimmed window would drop it
        if match.end() - start <= max_len:
            cut = raw[:max_len].rfind(" ")
            raw = (raw[:cut] if cut > 0 else matched_slice).strip()
        else:
            raw = matched_slice
    return raw or matched_slice


def _find_clause_start(text: str, pos: int) -> int:
    """Walk backwards to the last non-abbreviation sentence/clause delimiter before pos."""
    cursor = pos
    while cursor > 0:
        idx = max(text.rfind('.', 0, cursor), text.rfind('\n', 0, cursor), text.rfind(';', 0, cursor))
        if idx == -1:
            return 0
        if text[idx] == '.':
            win_start = max(0, idx - 12)
            m = _ABBREV_END_RE.search(text[win_start:idx + 1])
            if m is not None:
                cursor = win_start + m.start()
                continue
        return idx + 1
    return 0


def _find_sentence_end(text: str, pos: int) -> int:
    """Walk forwards to the first non-abbreviation sentence/clause delimiter at or after pos."""
    n = len(text)
    cursor = pos
    while cursor < n:
        cands = [i for i in (text.find('.', cursor), text.find('\n', cursor), text.find(';', cursor)) if i != -1]
        if not cands:
            return n
        idx = min(cands)
        if text[idx] == '.':
            if (
                re.search(r"\b(?:e|i|u|a|p)$", text[max(0, idx - 2):idx], re.I)
                and re.match(r"\.(?:g|e|s|k|m)\.", text[idx:idx + 3], re.I)
            ):
                cursor = idx + 1
                continue
            if _ABBREV_END_RE.search(text[max(0, idx - 12):idx + 1]):
                cursor = idx + 1
                continue
        return idx
    return n


def _is_valid_violation_match(
    policy_text: str,
    match: re.Match,
    check_negation: bool,
    violation_type: str = "",
) -> bool:
    """Verifies that the matched statutory pattern is an active violation and not
    negated, conditioned on inadvertent child-data deletion, anonymised, or
    covered by a statutory safe harbor (e.g., PMLA/RBI/SEBI/tax law)."""
    start_pos = match.start()
    clause_start = _find_clause_start(policy_text, start_pos)
    clause_prefix = policy_text[clause_start:start_pos]

    sentence_end = _find_sentence_end(policy_text, match.end())
    full_sentence = policy_text[clause_start:sentence_end]

    if violation_type == "CHILD_CONSENT_VIOLATION" and _CHILD_SAFE_HARBOR_RE.search(full_sentence):
        return False

    if violation_type == "DATA_RETENTION_LIMIT_EXCEEDED":
        if _STATUTORY_SAFE_HARBOR_RE.search(full_sentence):
            return False
        if _NON_PERSONAL_DATA_RE.search(full_sentence):
            return False
        if _THIRD_PARTY_INTERNET_RE.search(full_sentence):
            return False

    if violation_type == "CROSS_BORDER_TRANSFER_VIOLATION":
        if _STATUTORY_SAFE_HARBOR_RE.search(full_sentence):
            return False

    if violation_type == "PURPOSE_LIMITATION_VIOLATION":
        if _NON_PERSONAL_DATA_RE.search(full_sentence):
            return False
        if _STATUTORY_SAFE_HARBOR_RE.search(full_sentence):
            return False

    if violation_type == "LEGITIMATE_USES_ABUSE":
        if _STATUTORY_SAFE_HARBOR_RE.search(full_sentence):
            return False
        if _EU_GDPR_ONLY_SCOPE_RE.search(full_sentence):
            return False
        if _SECURITY_FRAUD_ONLY_RE.search(full_sentence) and not _COMMERCIAL_PROFILING_RE.search(full_sentence):
            return False

    if violation_type == "SCOPE_APPLICATION_EVASION":
        if _EU_GDPR_ONLY_SCOPE_RE.search(full_sentence):
            return False

    if check_negation and _NEGATION_PREFIX_RE.search(clause_prefix):
        return False

    return True


def apply_statutory_compliance_layer(
    report: Dict[str, Any],
    policy_text: str,
    domain: str = "",
) -> Dict[str, Any]:
    """
    Post-processes the model's audit report by scanning the raw policy text
    for explicit statutory violations. Any violation evidenced in the text
    that the model did not flag is injected into the report.

    This function is LOSSLESS:
      - It never removes a violation the model found
      - It only adds violations with direct textual evidence
      - The trust score is recomputed from the merged set

    Args:
        report: The model's validated audit report dict
        policy_text: The raw (sanitized) policy text that was audited
        domain: The site domain for logging

    Returns:
        Updated report dict with merged violations and recomputed score
    """
    if not policy_text or not isinstance(report, dict):
        return report

    existing_violations = report.get("violations", [])
    if not isinstance(existing_violations, list):
        existing_violations = []

    # Build set of already-flagged active violation types to avoid duplicates;
    # ignore upstream omission_check=True silence complaints so real active SCL
    # injections are not blocked.
    existing_types: set = {
        v.get("violation_type", "") for v in existing_violations
        if isinstance(v, dict) and v.get("omission_check") is not True
    }

    injected: List[Dict[str, Any]] = []
    for vtype, statute, pattern, network_action, reasoning, check_negation in _STATUTORY_PATTERNS:
        if vtype in existing_types:
            continue  # Already caught by model
        for match in pattern.finditer(policy_text):
            if not _is_valid_violation_match(policy_text, match, check_negation, violation_type=vtype):
                continue
            evidence = _extract_evidence_quote(policy_text, match)
            if not evidence:
                continue
            injected_violation = {
                "step_1_active_claim_analysis": f"Regex pattern matched explicit admission in policy text.",
                "step_2_statute_match": f"Matched against {statute} requirements via Statutory Compliance Layer.",
                "omission_check": False,
                "step_3_semantic_justification": reasoning,
                "statute_reference": statute,
                "violation_type": vtype,
                "evidence_quote": evidence,
                "network_action": network_action,
                "offending_entities": [],
                "_scl_injected": True,  # Audit trail: marks SCL-injected violations
            }
            injected.append(injected_violation)
            print(
                f"[SCL] {domain}: Injecting missed violation {vtype} ({statute}) "
                f"-- evidence: \"{evidence[:60]}...\""
            )
            break

    if not injected:
        return report  # Model got everything right; no changes needed

    # Merge violations. If the upstream model audit did not complete (status !=
    # "complete" or dpdp_trust_score is None), surface the regex-evidenced
    # violations for transparency WITHOUT fabricating a numeric trust score.
    merged_violations = existing_violations + injected
    updated_report = dict(report)
    updated_report["violations"] = merged_violations

    is_incomplete_report = (
        report.get("dpdp_trust_score") is None
        or report.get("audit_status") in ("timeout", "error", "incomplete")
    )
    if is_incomplete_report:
        scl_names = ", ".join(v["violation_type"].replace("_", " ").title() for v in injected)
        base_reasoning = report.get("global_legal_reasoning", "").strip()
        updated_report["global_legal_reasoning"] = (
            f"{base_reasoning} Statutory Compliance Layer additionally detected "
            f"{len(injected)} explicit textual violation(s): {scl_names}."
        ).strip()
        updated_report["scl_injected_count"] = len(injected)
        return updated_report

    deduction = sum(
        _SEVERITY_DEDUCTIONS.get(v.get("violation_type", ""), 8)
        for v in merged_violations
        if isinstance(v, dict)
    )
    computed_score = max(5, 100 - deduction)
    upstream_score = report.get("dpdp_trust_score")
    if (
        isinstance(upstream_score, int)
        and not isinstance(upstream_score, bool)
        and 0 <= upstream_score <= 100
    ):
        new_score = min(upstream_score, computed_score)
    else:
        new_score = computed_score

    # Rebuild global reasoning
    vnames = ", ".join(
        v.get("violation_type", "").replace("_", " ").title()
        for v in merged_violations if isinstance(v, dict)
    )
    scl_note = (
        f" Statutory Compliance Layer additionally detected "
        f"{len(injected)} violation(s) via explicit textual evidence: "
        + ", ".join(v["violation_type"].replace("_", " ").title() for v in injected) + "."
    )
    global_reasoning = (
        f"Forensic audit of {domain} across operative legal sections identified "
        f"{len(merged_violations)} statutory violation(s) under the DPDP Act 2023: "
        f"{vnames}.{scl_note}"
    )

    updated_report["dpdp_trust_score"] = new_score
    updated_report["global_legal_reasoning"] = global_reasoning
    if "subtlety_score" not in updated_report or updated_report["subtlety_score"] is None:
        updated_report["subtlety_score"] = 0

    print(
        f"[SCL] {domain}: Score updated {report.get('dpdp_trust_score', '?')} -> {new_score} "
        f"| Violations: {len(existing_violations)} model + {len(injected)} SCL = {len(merged_violations)} total"
    )
    return updated_report
