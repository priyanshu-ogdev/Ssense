#!/usr/bin/env python3
"""
statutory_engine.py – Full-Policy Deterministic DPDP Act 2023 & Rules 2025 Engine

Pure deterministic NLP attribute extractor and statutory rule evaluator.
Zero LLM calls, zero retraining, 100% full-policy coverage.

Design principles:
  1. Single source of truth for the 26 violation_type enums loaded from
     libs/contracts/schemas/dpdp_schema.json (with fallback constant only if
     the schema file is unavailable).
  2. Sentence- and line-boundary aware extraction across 100% of the policy
     text with explicit guards for negations, statutory safe harbors (PMLA,
     RBI, SEBI, Income Tax, GST, Companies Act, KYC, court orders, Section 17),
     anonymised / non-personal data carve-outs (Section 2(t)), adults-only
     services (Section 9), inadvertent child-data deletion clauses, EU/EEA
     scoped notices, external third-party website disclaimers, and
     security/fraud-only operational justifications.
  3. Doctrine of Affirmative Duty:
       - Active unlawful claims are flagged with detection_mode="active_claim",
         omission_check=False, and exact verbatim sentence quotes guaranteed to
         be substrings of the original policy text.
       - Omitted MANDATORY fiduciary disclosures are flagged ONLY when
         genuinely absent across the entire policy, with
         detection_mode="mandatory_omission", omission_check=True, and an
         honest verbatim anchor quote from the policy text.
       - ZERO silence-fallacy flags on conditional duties (never emit SDF_*,
         ALGORITHMIC_PROFILING_SDF, CHILD_CONSENT_VIOLATION on adults-only
         sites, Rule 8(1)/8(3) threshold duties, or routine §16 transfers).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Sequence, Set, Tuple

# ═══════════════════════════════════════════════════════════════════════════════
# 1. SCHEMA CONTRACT LOADING
# ═══════════════════════════════════════════════════════════════════════════════

_FALLBACK_VIOLATION_TYPES: Tuple[str, ...] = (
    "PURPOSE_LIMITATION_VIOLATION",
    "CONSENT_NOT_FREE_OR_SPECIFIC",
    "LEGITIMATE_USES_ABUSE",
    "NOTICE_INADEQUATE",
    "DATA_RETENTION_LIMIT_EXCEEDED",
    "ERASURE_NOTICE_PERIOD_VIOLATION",
    "LOG_RETENTION_MANDATE_VIOLATION",
    "CHILD_CONSENT_VIOLATION",
    "SECURITY_SAFEGUARDS_MISSING",
    "GRIEVANCE_REDRESSAL_INADEQUATE",
    "BREACH_NOTIFICATION_FAILURE",
    "PROCESSOR_ACCOUNTABILITY_VIOLATION",
    "SDF_OBLIGATIONS_MISSING",
    "SDF_DATA_LOCALIZATION_VIOLATION",
    "CROSS_BORDER_TRANSFER_VIOLATION",
    "CONSENT_MANAGER_OBSTRUCTION",
    "LANGUAGE_ACCESSIBILITY",
    "ALGORITHMIC_PROFILING_SDF",
    "RIGHTS_IMPLEMENTATION_VIOLATION",
    "DATA_ACCURACY_COMPLETENESS_VIOLATION",
    "BOARD_COMPLIANCE_VIOLATION",
    "PENALTY_AVOIDANCE",
    "APPEAL_PROCESS_VIOLATION",
    "SCOPE_APPLICATION_EVASION",
    "ILLEGAL_EXEMPTION_CLAIM",
    "CONSENT_MECHANICS_VIOLATION",
)

_FALLBACK_NETWORK_ACTIONS: Tuple[str, ...] = (
    "BLOCK_THIRD_PARTY",
    "STRIP_TELEMETRY_HEADER",
    "SPOOF_HARDWARE_API",
    "INJECT_GPC_SIGNAL",
    "WARN_USER_ONLY",
)


def _load_schema_enums() -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    schema_path = (
        Path(__file__).resolve().parent.parent.parent
        / "libs"
        / "contracts"
        / "schemas"
        / "dpdp_schema.json"
    )
    if schema_path.is_file():
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            item_props = schema["properties"]["violations"]["items"]["properties"]
            vtypes = tuple(item_props["violation_type"]["enum"])
            nactions = tuple(item_props["network_action"]["enum"])
            if vtypes and nactions:
                return vtypes, nactions
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return _FALLBACK_VIOLATION_TYPES, _FALLBACK_NETWORK_ACTIONS


VALID_VIOLATION_TYPES, VALID_NETWORK_ACTIONS = _load_schema_enums()
_VALID_VIOLATION_TYPE_SET: Set[str] = set(VALID_VIOLATION_TYPES)
_VALID_NETWORK_ACTION_SET: Set[str] = set(VALID_NETWORK_ACTIONS)

# Exact severity deductions matching apps/slm-server/main.py recombine_audit_reports()
SEVERITY_DEDUCTIONS: Dict[str, int] = {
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

DEFAULT_SEVERITY_DEDUCTION = 8
TRUST_SCORE_FLOOR = 5
MAX_EVIDENCE_PER_ATTRIBUTE = 5
MAX_QUOTE_LEN = 360

# ═══════════════════════════════════════════════════════════════════════════════
# 2. SENTENCE SEGMENTATION & CONTEXT GUARDS
# ═══════════════════════════════════════════════════════════════════════════════

_ABBREV_END_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|v|sec|no|nos|rs|mr|mrs|ms|dr|prof|ltd|pvt|inc|co|corp|llp|u\.s|u\.k|a\.m|p\.m|art|cl|para|reg|vol|st)\.$|\b[A-Z]\.$)",
    re.I,
)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:do\s+not|don'?t|does\s+not|doesn'?t|did\s+not|didn'?t|never|neither|nor|no|not|cannot|can'?t|won'?t|will\s+not|shall\s+not|must\s+not|prohibit(?:s|ed|ing)?|strictly\s+prohibit(?:s|ed)?|disallow(?:s|ed)?|refuse\s+to|refrain(?:s|ed)?\s+from|without)\b"
    r"(?:[\s,;:\-–—]+[\w'-]+){0,9}[\s,;:\-–—]*$",
    re.I,
)

# Statutory / regulatory safe harbors under DPDP Act Sections 8(7) & 17
_STATUTORY_SAFE_HARBOR_RE = re.compile(
    r"\b(?:"
    r"pmla|prevention\s+of\s+money\s+laundering|rbi|reserve\s+bank\s+of\s+india|"
    r"sebi|securities\s+and\s+exchange\s+board|amfi|irdai|pfrda|uidai|npci|cert-?in|"
    r"fema|income\s*tax(?:\s+act)?|gst(?:\s+act)?|companies\s+act|it\s+act|"
    r"information\s+technology\s+act|kyc|ckyc|aml|anti[-\s]money\s+laundering|"
    r"depository|clearing\s+corporation|stock\s+exchange|intermediar(?:y|ies)|"
    r"required\s+(?:by|under)\s+(?:applicable\s+)?laws?|"
    r"permitted\s+(?:by|under)\s+(?:applicable\s+)?laws?|"
    r"mandated\s+(?:by|under)\s+(?:applicable\s+)?laws?|"
    r"compl(?:y|ying|iance)\s+with\s+(?:applicable\s+)?(?:laws?|legal|regulatory|statutory)|"
    r"statutory\s+(?:obligation|requirement|period|mandate|compliance|retention|dispute|limitation)|"
    r"regulatory\s+(?:obligation|requirement|mandate|compliance|authority|authorities|body|bodies|audit)|"
    r"legal\s+(?:obligation|hold|requirement|compliance|claims?|proceedings?|disputes?)|"
    r"court\s+order|subpoena|tribunal|law\s+enforcement|government(?:al)?\s+(?:order|agency|authority|request)|"
    r"section\s+17|tax(?:ation)?\s+(?:and\s+)?accounting|accounting\s+(?:and\s+)?tax|"
    r"audit\s+(?:trail|purposes?|requirements?)|limitation\s+(?:period|act)|"
    r"fraud\s+(?:prevention|detection|investigation)|dispute\s+resolution|enforce(?:ing)?\s+(?:our\s+)?(?:agreements?|terms|legal\s+rights)"
    r")\b",
    re.I,
)

# Non-personal / anonymised data carve-out under DPDP Act Section 2(t)
_NON_PERSONAL_DATA_RE = re.compile(
    r"\b(?:"
    r"anonymi[sz]ed|anonymous\s+(?:information|data)|de[-\s]?identified|"
    r"aggregated\s+(?:and\s+)?(?:anonymi[sz]ed|de[-\s]?identified|statistical|non[-\s]?personal)|"
    r"non[-\s]?personal\s+(?:data|information)|statistical\s+(?:information|data|purposes?)|"
    r"cannot\s+(?:reasonably\s+)?(?:be\s+used\s+to\s+)?identify"
    r")\b",
    re.I,
)

_EXPLICIT_PERSONAL_DATA_RE = re.compile(
    r"\b(?:personal\s+data|personal\s+information|personally\s+identifiable|pii|sensitive\s+personal)\b",
    re.I,
)

# Third-party internet caches / external websites (not fiduciary retention / processor)
_THIRD_PARTY_INTERNET_RE = re.compile(
    r"\b(?:elsewhere\s+on\s+the\s+internet|cached\s+by\s+search\s+engines|search\s+engine\s+caches?|"
    r"third[-\s]party\s+archives?|public\s+forums?|already\s+shared\s+with\s+other\s+users)\b",
    re.I,
)

_EXTERNAL_LINK_DISCLAIMER_RE = re.compile(
    r"\b(?:links?\s+to\s+(?:other|external|third[-\s]party)\s+(?:web)?sites?|"
    r"external\s+(?:web)?sites?|linked\s+(?:web)?sites?|"
    r"(?:web)?sites?\s+(?:not\s+operated|not\s+controlled|outside\s+our\s+control)|"
    r"clicking\s+(?:on\s+)?(?:a\s+)?(?:third[-\s]party\s+)?link)\b",
    re.I,
)

# Child safe harbor: inadvertent collection deletion clause
_CHILD_SAFE_HARBOR_RE = re.compile(
    r"\b(?:"
    r"if\s+we\s+(?:discover|learn|determine|find|become\s+aware|are\s+informed|obtain\s+actual\s+knowledge)|"
    r"inadvertently\s+collected|unintentionally\s+collected|accidentally\s+collected|"
    r"promptly\s+(?:delete|erase|remove|purge)|take\s+steps\s+to\s+(?:delete|erase|remove)|"
    r"terminate\s+(?:the\s+)?account\s+and\s+delete|"
    r"do\s+not\s+knowingly\s+(?:collect|solicit|process|track|allow|permit)"
    r")\b",
    re.I,
)

# Commercial profiling/ads vs narrow security/fraud legitimate-interest contexts
_COMMERCIAL_PROFILING_RE = re.compile(
    r"\b(?:marketing|advertis(?:ing|ements?|ers?)|ads?\b|promot(?:ing|ional|ions?)|"
    r"profil(?:ing|es?)|personaliz(?:e|ing|ed|ation)|customiz(?:e|ing|ed|ation)|"
    r"direct\s+marketing|targeted\s+ad|commercial\s+gain|monetiz(?:e|ing|ation)|"
    r"analytics\s+for\s+ads?|retargeting|cross[-\s]site)\b",
    re.I,
)

_SECURITY_FRAUD_ONLY_RE = re.compile(
    r"\b(?:fraud\s+prevention|prevent(?:ing)?\s+fraud|platform\s+security|"
    r"network\s+(?:and\s+information\s+)?(?:security|protection)|"
    r"account\s+authentication|security\s+of\s+our\s+systems|"
    r"dispute\s+resolution|legal\s+claims?|cybersecurity|it\s+security)\b",
    re.I,
)

# Regional scope markers (avoid misclassifying dedicated EU/EEA/UK/US-state addenda)
_FOREIGN_ONLY_SCOPE_RE = re.compile(
    r"\b(?:"
    r"in\s+the\s+(?:eu|eea|uk|european\s+union|european\s+economic\s+area|united\s+kingdom)\b|"
    r"(?:eu/eea|eea/uk|eu\s+and\s+uk)\s+(?:users?|residents?|data\s+subjects?)|"
    r"where\s+(?:the\s+)?(?:uk\s+)?gdpr\s+applies|"
    r"for\s+(?:eea|eu|uk|california|virginia|colorado|us|u\.s\.)\s+(?:users?|residents?|consumers?)|"
    r"under\s+(?:the\s+)?(?:uk\s+)?gdpr\b|"
    r"if\s+you\s+(?:are\s+located|reside)\s+in\s+(?:the\s+)?(?:eu|eea|uk|european\s+economic\s+area|california)"
    r")\b",
    re.I,
)

_FOREIGN_SECTION_HEADER_RE = re.compile(
    r"(?:"
    r"\b(?:for|notice\s+(?:to|for)|disclosures?\s+for|rights\s+of|addendum\s+for|supplemental\s+notice\s+for)\s+"
    r"(?:california|ccpa|cpra|virginia|colorado|connecticut|utah|nevada|u\.?s\.?\s+residents?|"
    r"eu|eea|european|uk|united\s+kingdom|gdpr|brazil|lgpd|japan|australia|singapore|canada)\b|"
    r"^\s*(?:eu/eea|eea/uk|gdpr|uk\s+gdpr|ccpa|cpra|european\s+(?:union|economic\s+area))\s+(?:privacy\s+)?(?:notice|disclosures?|addendum|section|rights)\b"
    r")",
    re.I,
)

_INDIA_SECTION_HEADER_RE = re.compile(
    r"\b(?:india|indian\s+users?|indian\s+residents?|dpdp|dpdpa|digital\s+personal\s+data\s+protection|"
    r"grievance\s+officer|grievance\s+redressal|general\s+privacy|global\s+privacy)\b",
    re.I,
)

_ABSOLUTE_SECURITY_REALISM_RE = re.compile(
    r"\b(?:"
    r"(?:no|not|cannot|can'?t|never|unable\s+to)\s+(?:method\s+of\s+(?:transmission|storage)|data\s+transmission|system|internet|security\s+measures?)[^.;\n]{0,70}?(?:100\s*%|completely|totally|absolutely|entirely|perfectly)\s+secure|"
    r"cannot\s+(?:guarantee|ensure|warrant)\s+(?:absolute|complete|total|100\s*%|perfect)\s+security|"
    r"at\s+your\s+own\s+risk|"
    r"transmission\s+over\s+the\s+internet\s+is\s+not\s+(?:completely|100\s*%|entirely)\s+secure"
    r")\b",
    re.I,
)

_SELF_DECLARED_SDF_RE = re.compile(
    r"\b(?:we\s+(?:are|have\s+been)\s+(?:classified|designated|notified)\s+as\s+a\s+significant\s+data\s+fiduciary|"
    r"as\s+a\s+(?:notified\s+)?significant\s+data\s+fiduciary\b)",
    re.I,
)

_INDIA_LOCATION_OR_PIN_RE = re.compile(
    r"\b(?:"
    r"india|bengaluru|bangalore|mumbai|new\s+delhi|delhi|gurugram|gurgaon|noida|"
    r"hyderabad|pune|chennai|kolkata|ahmedabad|jaipur|kochi|chandigarh|indore|"
    r"maharashtra|karnataka|telangana|tamil\s+nadu|haryana|uttar\s+pradesh|"
    r"gujarat|kerala|west\s+bengal|rajasthan|madhya\s+pradesh|andhra\s+pradesh|"
    r"goa|pin\s*[-:]?\s*[1-8]\d{5}|[1-8]\d{5}"
    r")\b",
    re.I,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_OBFUSCATED_EMAIL_RE = re.compile(r"\[email[\s\xa0]+protected\]", re.I)
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?\d{5}[\s\-]?\d{5}|\+91[\s\-]?\d{2,4}[\s\-]?\d{6,8}|\b0\d{2,4}[\s\-]?\d{6,8}\b|\b[6-9]\d{9}\b)")
_NON_INDIA_ONLY_PHONE_OR_LOC_RE = re.compile(
    r"\b(?:united\s+states|usa|u\.s\.a\.|california|delaware|san\s+francisco|seattle|new\s+york|london|uk|ireland|dublin|singapore|luxembourg|netherlands|germany|eu\s+only|eea\s+only)\b",
    re.I,
)


def _split_sentences(text: str) -> List[Tuple[int, int, str]]:
    """Split text into (start, end, sentence_text) spans preserving exact offsets."""
    if not text:
        return []
    spans: List[Tuple[int, int, str]] = []
    n = len(text)
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        is_break = False
        if ch == "\n":
            is_break = True
        elif ch in ".!?;":
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "" or nxt.isspace():
                # Avoid splitting on abbreviations or decimal numbers
                if ch == ".":
                    prev_tok_start = max(start, i - 16)
                    tail = text[prev_tok_start : i + 1]
                    if _ABBREV_END_RE.search(tail):
                        i += 1
                        continue
                    if i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
                        i += 1
                        continue
                is_break = True
        if is_break:
            end = i + (1 if ch in ".!?" else 0)
            seg = text[start:end]
            lstripped = len(seg) - len(seg.lstrip())
            rstripped = len(seg) - len(seg.rstrip())
            s_idx = start + lstripped
            e_idx = end - rstripped
            if e_idx > s_idx:
                spans.append((s_idx, e_idx, text[s_idx:e_idx]))
            start = i + 1
        i += 1
    if start < n:
        seg = text[start:n]
        lstripped = len(seg) - len(seg.lstrip())
        rstripped = len(seg) - len(seg.rstrip())
        s_idx = start + lstripped
        e_idx = n - rstripped
        if e_idx > s_idx:
            spans.append((s_idx, e_idx, text[s_idx:e_idx]))
    return spans


def _build_section_scope_flags(spans: Sequence[Tuple[int, int, str]]) -> List[bool]:
    """Return True per span if it sits inside a foreign-only addendum section."""
    in_foreign = False
    flags: List[bool] = []
    for _, _, sent in spans:
        is_short_header = len(sent) <= 100 and (
            sent.endswith(":") or not sent.endswith(".") or sent.isupper()
        )
        if is_short_header:
            if _FOREIGN_SECTION_HEADER_RE.search(sent):
                in_foreign = True
            elif _INDIA_SECTION_HEADER_RE.search(sent) and not _FOREIGN_SECTION_HEADER_RE.search(sent):
                in_foreign = False
            elif re.match(r"^\s*(?:\d+\.?\s+)?(?:contact|grievance|security|retention|children|changes|cookies|how\s+we\s+use|information\s+we\s+collect|your\s+rights|international\s+transfers?|data\s+transfers?)\b", sent, re.I):
                in_foreign = False
        flags.append(in_foreign)
    return flags


def _trim_quote_to_window(text: str, sent_start: int, sent_end: int, m_start: int, m_end: int, max_len: int = MAX_QUOTE_LEN) -> str:
    """Return an exact verbatim substring of `text` covering [m_start, m_end]."""
    if sent_end - sent_start <= max_len:
        raw = text[sent_start:sent_end].strip()
        if raw:
            return raw

    # Align window strictly to word boundaries around the match
    win_start = max(sent_start, m_start - 50)
    if win_start > sent_start and not text[win_start - 1].isspace():
        ws = text.find(" ", win_start, m_start)
        win_start = (ws + 1) if ws != -1 else m_start

    win_end = min(sent_end, m_end + 140)
    if win_end < sent_end and not text[win_end].isspace():
        ws = text.rfind(" ", m_end, win_end)
        win_end = ws if ws != -1 else m_end

    raw = text[win_start:win_end].strip()
    if len(raw) > max_len:
        matched = text[m_start:m_end].strip()
        if m_end - win_start <= max_len:
            cut = raw[:max_len].rfind(" ")
            raw = (raw[:cut] if cut > 0 else matched).strip()
        else:
            raw = matched[:max_len].strip()
    return raw or text[m_start:m_end].strip()


def _is_negated(sentence: str, local_match_start: int) -> bool:
    prefix = sentence[:local_match_start]
    # Also guard clauses starting immediately with "no/not/never" inside a short prefix
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _is_only_non_personal(sentence: str) -> bool:
    """True if sentence discusses anonymised/non-personal data without personal data."""
    return bool(_NON_PERSONAL_DATA_RE.search(sentence)) and not bool(_EXPLICIT_PERSONAL_DATA_RE.search(sentence))


def _anchor_quote(text: str, spans: Sequence[Tuple[int, int, str]], hint_re: Optional[Pattern[str]] = None) -> str:
    """Return an honest, short, verbatim anchor quote from `text` for mandatory omissions."""
    if not text or not text.strip():
        return ""
    if hint_re is not None:
        for _, _, sent in spans:
            if len(sent) >= 12 and hint_re.search(sent):
                return sent[:160].strip()
    for _, _, sent in spans:
        if len(sent) >= 12:
            return sent[:160].strip()
    return text.strip()[:160].strip()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. ATTRIBUTE EXTRACTION REGEX BANK (36 STATUTORY ATTRIBUTES)
# ═══════════════════════════════════════════════════════════════════════════════

# 1. Notice
_ITEMIZED_NOTICE_CATEGORIES_RE = re.compile(
    r"\b(?:"
    r"(?:types?|categories?|kinds?)\s+of\s+(?:personal\s+)?(?:data|information)\s+(?:we\s+)?(?:collect|process|gather|receive|obtain)|"
    r"(?:personal\s+)?(?:data|information)\s+(?:we\s+|that\s+we\s+|which\s+we\s+)?(?:collect|gather|process)|"
    r"what\s+(?:personal\s+)?(?:data|information)\s+(?:we|do\s+we)\s+(?:collect|gather|process)|"
    r"information\s+you\s+(?:provide|submit|give)(?:\s+to\s+us)?|"
    r"we\s+collect\s+(?:the\s+following|information\s+such\s+as|personal\s+(?:data|information))|"
    r"collection\s+(?:and\s+use\s+)?of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r")\b",
    re.I,
)
_ITEMIZED_NOTICE_PURPOSES_RE = re.compile(
    r"\b(?:"
    r"(?:how|why|purposes?\s+for\s+which)\s+we\s+(?:use|process|collect)(?:\s+(?:your\s+)?(?:personal\s+)?(?:data|information)|\s+it)?|"
    r"(?:purpose|purposes)\s+of\s+(?:processing|collection|using|use)|"
    r"(?:collection\s+and\s+)?use\s+of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)|"
    r"we\s+(?:use|process)\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+(?:for\s+the\s+following|to\s+(?:provide|deliver|operate|maintain|fulfill|fulfil|comply|improve|process))"
    r")\b",
    re.I,
)
_EXPLICIT_NO_ITEMIZED_NOTICE_RE = re.compile(
    r"\b(?:"
    r"(?:do\s+not|don'?t|will\s+not|won'?t)\s+(?:provide|give|offer|include|issue)\s+(?:an?\s+)?(?:itemized|separate|individual|specific)(?:\s+(?:itemized|separate|individual|specific))?\s+(?:notice|consent|checkbox|option)s?"
    r"|(?:unspecified|undisclosed|unknown)\s+(?:commercial|business)?\s*purposes?"
    r")\b",
    re.I,
)

# 2. Implied / browse consent
_IMPLIED_BROWSE_CONSENT_RE = re.compile(
    r"(?:"
    r"by\s+(?:continuing\s+to\s+)?(?:visit(?:ing)?|brows(?:e|ing)|access(?:ing)?|us(?:e|ing)|view(?:ing)?)\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?)[^.;\n]{0,60},?\s+you\s+(?:expressly\s+|hereby\s+|automatically\s+|implicitly\s+)?(?:agree|consent)(?:\s+and\s+(?:agree|consent))?\s+to\s+(?:(?:all\s+)?(?:the\s+|our\s+)?(?:collection|collect|use|processing|process|storage|store|disclosure|sharing|terms|practices?|privacy\s+policy|this\s+policy))"
    r"|by\s+(?:visiting|browsing|accessing|using)\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?)[^.;\n]{0,60}\byou\s+(?:will\s+be\s+|are\s+)?deemed\s+to\s+have\s+(?:read,?\s*understood,?\s*(?:and\s+)?)?(?:agreed|consented|accepted)"
    r"|(?:merely|simply)\s+(?:visiting|browsing|accessing|using)\s+(?:this|the|our)\s+(?:platform|website|site|app|services?)\s+(?:constitutes?|signifies?|indicates?|shall\s+be\s+deemed)\s+(?:your\s+)?(?:consent|agreement|acceptance)"
    r"|consent\s+is\s+(?:implied|deemed\s+given|automatically\s+granted)\s+(?:by|upon|through)\s+(?:browsing|visiting|accessing|continued\s+use)"
    r")",
    re.I,
)

# 3. Bundled / unconditional consent
_BUNDLED_CONSENT_RE = re.compile(
    r"(?:"
    r"(?:cannot|can'?t|not\s+able\s+to|unable\s+to)\s+(?:use|access)\s+(?:our|the)\s+(?:core\s+)?services?\s+(?:unless|without)\s+(?:you\s+)?(?:agree|consent|opt(?:ing)?\s+in)(?:ing)?\s+to\s+(?:marketing|promotional|advertising|targeted\s+ads?|third[-\s]party\s+(?:marketing|sharing|advertising)|profiling)"
    r"|(?:consent|agreement)\s+to\s+(?:marketing|promotional|advertising|third[-\s]party\s+data\s+sharing)\s+is\s+(?:mandatory|required|a\s+condition)\s+(?:to|for)\s+(?:use|access|register|create\s+an\s+account)"
    r"|by\s+(?:creating\s+an\s+account|registering|signing\s+up),?\s+you\s+(?:automatically|irrevocably|unconditionally)\s+(?:consent|agree|opt[-\s]in)\s+to\s+(?:all\s+)?(?:marketing|promotional|advertising|targeted\s+ads?|data\s+sharing\s+with\s+advertisers)"
    r"|collect(?:ing|s|ed)?\s+[^.;\n]{0,60}?(?:biometric(?:\s+facial)?|facial\s+recognition)\s+(?:data|markers?|templates?|scans?)[^.;\n]{0,50}?without\s+(?:requiring\s+)?(?:any\s+)?(?:explicit|specific|informed|separate)?\s*(?:opt[-\s]in|consent)"
    r")",
    re.I,
)

# 4. Deemed acceptance on policy change
_DEEMED_ACCEPTANCE_CHANGE_RE = re.compile(
    r"(?:"
    r"your\s+continued\s+(?:use|access|browsing)\s+(?:of\s+(?:this|the|our)\s+(?:platform|website|site|app|application|portal|services?))?[^.;\n]{0,65}?\b(?:constitutes?|shall\s+(?:constitute|be\s+deemed|be\s+construed)|will\s+(?:constitute|be\s+deemed)|signifies?|means?)\s+(?:your\s+)?(?:acceptance|agreement|consent|assent)\s+(?:to|of|with)\s+(?:the\s+|any\s+)?(?:revised|updated|modified|amended|new|changed|such)\s+(?:privacy\s+)?(?:policy|notice|terms|changes?)"
    r"|continuing\s+to\s+(?:use|access)\s+(?:this|the|our)\s+(?:platform|website|site|app|services?)[^.;\n]{0,50}?(?:after|following)\s+(?:any\s+)?(?:changes?|modifications?|updates?|revisions?)[^.;\n]{0,40}?\b(?:means?|constitutes?|deemed|signifies?)\s+(?:you\s+)?(?:accept|agree|consent|acceptance|agreement|consent)"
    r"|changes?\s+(?:to\s+this\s+policy\s+)?(?:are|will\s+be)\s+(?:deemed\s+)?accepted\s+by\s+your\s+continued\s+use"
    r")",
    re.I,
)

# 5. Easy withdrawal mechanism
_EASY_WITHDRAWAL_RE = re.compile(
    r"\b(?:"
    r"(?:withdraw|revoke|withdrawing|revoking)\s+(?:your\s+|this\s+|such\s+|the\s+)?consents?(?:\s+at\s+any\s+time)?"
    r"|consents?\s+(?:may|can|provided\s+and\s+want\s+to)\s+be\s+(?:deleted\s+or\s+)?(?:withdrawn|revoked)(?:\s+at\s+any\s+time)?"
    r"|right\s+to\s+(?:withdraw|revoke)\s+(?:your\s+)?consents?"
    r"|opt[-\s]out\s+(?:of|from)\s+(?:receiving\s+|unwanted\s+|any\s+)?(?:marketing|promotional|emails?|e-mails?|communications?|processing|tracking|cookies?|interest[-\s]based|targeted|services?)"
    r"|opt[-\s]out\s+at\s+any\s+time"
    r"|unsubscribe\s+(?:from|link|at\s+any\s+time|emails?|communications?)"
    r"|manage\s+(?:your\s+)?(?:consent|privacy|cookie)\s+(?:preferences?|settings?)"
    r")\b",
    re.I,
)

# 6. Withdrawal friction or penalty
_WITHDRAWAL_FRICTION_RE = re.compile(
    r"(?:"
    r"consent\s+(?:cannot|can'?t|may\s+not|is\s+not\s+able\s+to)\s+be\s+(?:withdrawn|revoked)"
    r"|irrevocable\s+consent|consent\s+(?:once\s+given\s+)?is\s+irrevocable"
    r"|(?:withdraw|revoke|withdrawing|revoking)\s+(?:your\s+)?consent[^.;\n]{0,80}?(?:\b(?:forfeit|penalty|fine|blacklist|permanently\s+ban|no\s+refund\s+of\s+unused\s+paid)\b|(?:impose|levy|incur|pay|subject\s+to)\s+(?:a\s+|an\s+|any\s+)?(?:fee|charge|fine|penalty))"
    r"|(?:notarized|written\s+letter\s+by\s+registered\s+post|in[-\s]person\s+visit)\s+(?:is\s+)?required\s+to\s+(?:withdraw|revoke)\s+(?:your\s+)?consent"
    r"|(?:we\s+do\s+not|don'?t)\s+(?:allow|permit|offer|provide)\s+(?:a\s+way\s+to\s+)?(?:withdraw|revoke)\s+consent"
    r")",
    re.I,
)

# 7. GDPR legitimate interest for commercial/marketing/ads/profiling
_GDPR_LEGIT_INTEREST_RE = re.compile(
    r"(?:"
    r"(?:it\s+is\s+in\s+our|rely(?:ing)?\s+on\s+(?:our\s+)?|based\s+on\s+(?:our\s+)?|legal\s+basis[^.;\n]{0,45}?(?:is|are)[^.;\n]{0,30}?)\s*legitimate\s+(?:business\s+)?interests?\s+(?:to\s+(?:provide|deliver|conduct|send|use|process|share|market|advertise|profile|personalize|customize)|in\s+(?:direct\s+)?(?:marketing|advertising|profiling|personaliz|customiz|promot)|for\s+(?:marketing|advertising|promot|profil|personaliz|customiz))"
    r"|legitimate\s+(?:business\s+)?interests?\s*:\s*[^.;\n]{0,220}?(?:marketing|advertising|promot|profil|personaliz)"
    r"|legitimate\s+(?:business\s+)?interests?\s+pursued\s+by\s+us[^.;\n]{0,160}?(?:marketing|advertising|promot|profil|personaliz)"
    r"|process(?:ing)?\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+(?:for|on\s+the\s+basis\s+of)\s+(?:our\s+)?legitimate\s+(?:business\s+)?interests?[^.;\n]{0,100}?(?:marketing|advertising|promot|profil|personaliz)"
    r")",
    re.I,
)

# 8. Unbounded purpose discretion
_UNBOUNDED_PURPOSE_RE = re.compile(
    r"(?:"
    r"(?:use|process|share|disclose|sell|transfer)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+(?:data|information)|user\s+(?:data|information))\s+for\s+any\s+(?:other\s+)?purpose\s+(?!other\s+than)(?:at\s+(?:our|its)\s+sole\s+discretion|whatsoever|we\s+deem(?:\s+fit|\s+appropriate|\s+necessary)?|without\s+(?:any\s+)?limitation|without\s+(?:prior\s+)?notice)"
    r"|reserves?\s+the\s+right\s+to\s+(?:use|disclose|share|sell|process)\s+(?:your\s+)?(?:personal\s+(?:data|information))\s+for\s+any\s+purpose(?!\s+other\s+than)"
    r"|(?:use|process|exploit)\s+(?:your\s+)?(?:personal\s+(?:data|information))\s+in\s+any\s+(?:manner|way)\s+(?:whatsoever|we\s+(?:deem\s+fit|choose|wish)|at\s+our\s+sole\s+discretion)"
    r")",
    re.I,
)

# 9. Indefinite or vague retention
_INDEFINITE_RETENTION_RE = re.compile(
    r"(?:"
    r"(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+data|personal\s+information|data|information|records|archives?)\s+(?:forever|indefinitely|permanently|in\s+perpetuity|for\s+an?\s+indefinite\s+period|for\s+as\s+long\s+as\s+we\s+(?:wish|want|deem\s+fit|choose))"
    r"|if\s+(?:the|a)\s+user\s+does\s+not\s+deactivate[^.;\n]{0,50}?(?:retain|store|keep)(?:s|ed|ing)?\s+(?:the\s+|your\s+)?(?:personal\s+)?(?:data|information|records?)\s+(?:indefinitely|permanently|forever)"
    r"|(?:data|information|records?)\s+(?:is|are|will\s+be)\s+(?:retained|stored|kept)\s+(?:forever|indefinitely|permanently|in\s+perpetuity)"
    r"|(?:stored|retained|kept)\s+permanently(?:\s+on\s+our\s+servers)?"
    r"|we\s+(?:do\s+not|don'?t|never|cannot)\s+(?:delete|erase|remove|purge)\s+(?:your\s+)?(?:personal\s+)?(?:data|information|records|health\s+records)"
    r")",
    re.I,
)

# 10. Post-termination non-statutory retention
_POST_TERM_RETENTION_RE = re.compile(
    r"(?:"
    r"(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+data|personal\s+information|data|information|records?)\s+(?:even\s+)?after\s+(?:you\s+)?(?:terminate|close|delete|deactivate)\s+(?:your\s+)?account"
    r"|(?:retain|store|keep)(?:s|ed|ing)?\s+(?:your\s+)?(?:personal\s+data|personal\s+information|data|information|records?)\s+(?:indefinitely|permanently|forever)\s+(?:even\s+)?after\s+(?:account\s+)?(?:termination|closure|deletion|deactivation)"
    r"|after\s+(?:account\s+)?(?:termination|closure|deletion|deactivation)[^.;\n]{0,60}?(?:retain|store|keep)[^.;\n]{0,60}?(?:marketing|advertising|promotional|commercial|indefinitely|permanently|forever)"
    r")",
    re.I,
)

# 12. India Grievance Officer / DPO contact detection
_GRIEVANCE_ROLE_RE = re.compile(
    r"\b(?:"
    r"(?:resident\s+)?grievance\s+(?:redressal\s+)?officer|"
    r"grievance\s+redressal\s+(?:mechanism|contact|cell|team|desk|committee)|"
    r"data\s+protection\s+officer|\bdpo\b|"
    r"nodal\s+(?:grievance\s+)?officer|"
    r"chief\s+compliance\s+officer|"
    r"privacy\s+officer"
    r")\b",
    re.I,
)

# 13. Grievance refusal or non-India only
_GRIEVANCE_REFUSAL_RE = re.compile(
    r"(?:"
    r"(?:do\s+not\s+(?:have|maintain|appoint|designate)|don'?t\s+(?:have|maintain|appoint|designate)|without)\s+(?:a\s+)?(?:data\s+protection\s+officer|dpo|grievance\s+officer|nodal\s+officer|grievance\s+redressal)"
    r"|no\s+(?:indian?\s+)?(?:grievance\s+officer|nodal\s+officer|dpo)\s+(?:is\s+|has\s+been\s+)?(?:appointed|designated|available)"
    r"|grievance\s+(?:officer|redressal|mechanism)\s+(?:is\s+)?not\s+(?:applicable|available|provided)"
    r"|(?:complaints?|grievances?)\s+(?:will\s+be\s+|may\s+be\s+)?(?:disregarded|ignored|not\s+entertained)"
    r"|(?:no|not)\s+(?:providing|having|maintaining|appointing)\s+(?:a\s+)?(?:grievance|complaint)\s+(?:mechanism|officer|redressal)"
    r"|grievances?\s+(?:must|may)\s+only\s+be\s+(?:submitted|sent|addressed)\s+(?:to\s+our\s+)?(?:us|eu|uk|singapore|foreign)\s+(?:office|entity|headquarters)"
    r")",
    re.I,
)

# 14. Reasonable grievance SLA (e.g., acknowledge within 24-72h / resolve within 15-30 days)
_GRIEVANCE_SLA_RE = re.compile(
    r"\b(?:"
    r"(?:acknowledg(?:e|ment)|respond|resolve|resolution|redress(?:al)?|reply)\b[^.;\n]{0,80}?\b(?:\d{1,2}\s*(?:hours?|hrs?|working\s+days?|business\s+days?|calendar\s+days?|days?|weeks?)|one\s+month|1\s+month|within\s+(?:a\s+reasonable\s+(?:time|period)|90\s+days?|30\s+days?|15\s+days?|7\s+days?|48\s+hours?|24\s+hours?))"
    r"|within\s+(?:24|48|72)\s*(?:hours?|hrs?)[^.;\n]{0,60}?(?:acknowledg|respond|grievance|complaint)"
    r"|within\s+(?:7|14|15|21|30|45|60|90)\s*(?:working\s+|business\s+|calendar\s+)?days?[^.;\n]{0,60}?(?:resolve|redress|respond|grievance|complaint)"
    r")\b",
    re.I,
)

# 15. Data Principal erasure / rights mechanism
_ERASURE_OR_RIGHTS_RE = re.compile(
    r"\b(?:"
    r"right\s+to\s+(?:erasure|deletion|delete|be\s+forgotten|correction|rectification|rectify|access|grievance\s+redressal|nominate|nomination|withdraw)"
    r"|(?:request|ask)\s+(?:us\s+)?to\s+(?:delete|erase|remove|correct|update|rectify|access|a\s+copy\s+of)\s+(?:the\s+|your\s+)?(?:personal\s+)?(?:data|information|account)"
    r"|(?:delete|erase|remove)\s+(?:your\s+)?(?:account|personal\s+data|personal\s+information)"
    r"|want\s+to\s+be\s+deleted\s+or\s+revoked"
    r"|(?:access|correct|update|rectify|export)\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r"|data\s+principal\s+rights|your\s+(?:privacy\s+)?rights\b"
    r"|exercise\s+(?:any\s+of\s+)?(?:your|these)\s+(?:privacy\s+)?rights"
    r")\b",
    re.I,
)

# 16. Denies or restricts principal rights
_DENIES_RIGHTS_RE = re.compile(
    r"(?:"
    r"(?:do\s+not|don'?t|will\s+not|won'?t)\s+(?:have|hold|enjoy|possess)\s+(?:the\s+|any\s+)?right\s+to\s+(?:erasure|deletion|delete|correction|rectification|access|nominate)"
    r"|(?:no|without)\s+(?:any\s+)?(?:right|ability|option)\s+to\s+(?:request\s+)?(?:erasure|deletion|correction|removal|access)\s+(?:of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)|to\s+your\s+data)"
    r"|we\s+(?:do\s+not|don'?t|will\s+not|won'?t)\s+(?:honou?r|entertain|accept|process|comply\s+with)\s+(?:erasure|deletion|correction|access|data\s+principal)\s+requests?"
    r"|you\s+(?:may\s+not|cannot|can'?t)\s+(?:request|demand)\s+(?:deletion|erasure|correction|access)\s+of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r")",
    re.I,
)

# 17. Charges fee for basic rights
_CHARGES_FEE_RIGHTS_RE = re.compile(
    r"(?:"
    r"(?:charge|impose|require|levy)\s+(?:an?\s+)?(?:administrative\s+|processing\s+|service\s+|handling\s+)?(?:fee|charge|cost|payment)\s+(?:to|for)\s+(?:process(?:ing)?\s+)?(?:your\s+)?(?:access|correction|rectification|erasure|deletion|data\s+principal)\s+(?:request|rights?)"
    r"|(?:access|correction|erasure|deletion)\s+requests?\s+(?:are|will\s+be)\s+(?:subject\s+to|charged)\s+(?:an?\s+)?(?:fee|charge|cost)"
    r"|must\s+pay\s+(?:a\s+|an\s+)?(?:fee|charge)\s+(?:to|for)\s+(?:access|correct|delete|erase)\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r")",
    re.I,
)

# 18. Security safeguards claim
_SECURITY_SAFEGUARDS_RE = re.compile(
    r"\b(?:"
    r"(?:reasonable|appropriate|industry[-\s]standard|adequate|technical\s+and\s+organi[sz]ational|administrative,?\s+technical(?:,?\s+and\s+physical)?|technical,?\s+administrative(?:,?\s+and\s+physical)?)\s+(?:security\s+)?(?:safeguards?|measures?|controls?|protections?|standards?|practices?)"
    r"|encryption|encrypted|ssl\b|tls\b|https\b|aes[-\s]?256|access\s+controls?|firewalls?|iso\s*/?\s*iec\s*27001|iso\s*27001|soc\s*2|pci[-\s]?dss"
    r"|protect\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+(?:from|against)\s+(?:unauthori[sz]ed|accidental|unlawful)"
    r"|security\s+measures?\s+(?:are\s+)?in\s+place|data\s+security\s+practices?"
    r")\b",
    re.I,
)

# 19. Disclaims all security liability / no safeguards
_DISCLAIMS_SECURITY_RE = re.compile(
    r"(?:"
    r"(?:do\s+not|don'?t|will\s+not|won'?t)\s+(?:maintain|implement|use|apply|provide)\s+(?:any\s+)?(?:security|safeguards?|encryption|protection)\s+(?:measures?|procedures?|protocols?|controls?)"
    r"|(?:without|no)\s+(?:any\s+)?(?:security|safeguards?|encryption|protection)\s+(?:measures?|procedures?|protocols?|controls?)"
    r"|(?:disclaim|waive|accept\s+no|assume\s+no|bear\s+no|not\s+liable\s+for)\s+(?:all\s+|any\s+)?(?:liability|responsibility|obligation)\s+(?:for|regarding|arising\s+from)\s+(?:any\s+)?(?:data\s+)?(?:breach(?:es)?|unauthori[sz]ed\s+access|loss\s+of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)|security\s+failures?)"
    r"|(?:shall|will)\s+not\s+be\s+(?:liable|responsible)\s+for\s+(?:any\s+)?(?:breach\s+of\s+security|data\s+breach|security\s+breach)"
    r"|we\s+(?:store|transmit)\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+(?:in\s+plain\s*text|unencrypted)"
    r")",
    re.I,
)

# 20. Breach notification commitment
_BREACH_NOTIFY_RE = re.compile(
    r"\b(?:"
    r"(?:notify|inform|alert|report|reporting)\s+(?:of\s+)?(?:you|affected\s+(?:users?|individuals?|data\s+principals?)|the\s+(?:data\s+protection\s+)?board|relevant\s+(?:regulatory\s+)?authorit(?:y|ies)|cert-?in|any\s+security)[^.;\n]{0,90}?(?:data\s+breach|personal\s+data\s+breach|security\s+breach|security\s+system['’]?s?\s+breach|security\s+incident|breach\s+of\s+our\s+security|compromis(?:e|ed))"
    r"|(?:in\s+the\s+event\s+of|if\s+(?:there\s+is|we\s+(?:learn|become\s+aware)\s+of))\s+(?:a\s+|any\s+)?(?:personal\s+)?(?:data\s+|security\s+(?:system['’]?s?\s+|control\s+)?)?(?:breach|security\s+incident)[^.;\n]{0,120}?(?:notify|inform|alert|report|intimate)"
    r"|(?:data\s+breach|breach\s+notification)\s+(?:procedure|protocol|policy|process|response)"
    r"|notify\s+(?:you|users?|the\s+board|authorities?)\s+of\s+such\s+breach"
    r")\b",
    re.I,
)

# 21. Disclaims breach notification
_DISCLAIMS_BREACH_NOTIFY_RE = re.compile(
    r"(?:"
    r"(?:data\s+)?breach(?:es)?\s+(?:will\s+not|shall\s+not|may\s+not|are\s+not)\s+(?:be\s+)?(?:notified|reported|disclosed|communicated)"
    r"|(?:we\s+(?:do\s+not|don'?t|will\s+not|won'?t|have\s+no\s+obligation\s+to))\s+(?:notify|inform|report|alert|disclose)[^.;\n]{0,60}?(?:data\s+breach|security\s+breach|breach|incident)"
    r"|no\s+(?:obligation|duty)\s+to\s+(?:notify|inform|report)\s+(?:you|users?|authorities?|the\s+board)\s+(?:of|about)\s+(?:a\s+)?(?:data\s+)?breach"
    r")",
    re.I,
)

# 22-25. Children / minors (Section 9)
_ADULTS_ONLY_RE = re.compile(
    r"\b(?:"
    r"(?:not\s+(?:intended|designed|directed|meant|suitable|aimed|open)\s+(?:for|to|at))\s+(?:anyone\s+|persons?\s+|individuals?\s+|users?\s+)?(?:under\s+(?:the\s+age\s+of\s+)?(?:18|eighteen)|children|minors)"
    r"|(?:must\s+be|only\s+(?:for|available\s+to|open\s+to)|strictly\s+(?:for|restricted\s+to)|limited\s+to)\s+(?:individuals?|persons?|users?|those)?\s*(?:who\s+are\s+)?(?:at\s+least\s+)?(?:18|eighteen)(?:\s*\+|\s+years?(?:\s+of\s+age)?(?:\s+or\s+older|\s+and\s+above)?)"
    r"|(?:do\s+not|don'?t)\s+knowingly\s+(?:collect|solicit|process|store)\s+(?:personal\s+)?(?:data|information)\s+(?:from|of)\s+(?:anyone\s+|persons?\s+|users?\s+)?(?:under\s+(?:the\s+age\s+of\s+)?(?:18|eighteen)|children|minors)"
    r"|(?:minors|children)\s+(?:are\s+)?not\s+(?:permitted|allowed|eligible|authorized)\s+to\s+(?:use|access|register)"
    r"|services?\s+are\s+(?:restricted\s+to|intended\s+only\s+for)\s+adults"
    r")\b",
    re.I,
)

_CHILDREN_PROCESSING_RE = re.compile(
    r"(?:"
    r"(?:we\s+)?(?:knowingly|intentionally|actively)?\s*(?:collect|process|store|use|gather)(?:s|ed|ing)?\s+(?:personal\s+)?(?:data|information)\s+(?:of|from)\s+(?:children|minors|users?\s+under\s+(?:the\s+age\s+of\s+)?1[0-8]|users?\s+(?:aged|between)\s+1[0-7]\s+(?:to|and)\s+1[1-8])"
    r"|if\s+(?:you\s+are|a\s+user\s+is)\s+(?:a\s+)?(?:child|minor|under\s+(?:the\s+age\s+of\s+)?18)[^.;\n]{0,60}?(?:we\s+collect|we\s+process|data\s+may\s+be\s+collected)"
    r")",
    re.I,
)

_VERIFIABLE_PARENTAL_CONSENT_RE = re.compile(
    r"\b(?:"
    r"(?:verifiable\s+)?(?:parental|lawful\s+guardian|parent(?:'s|\s+or\s+guardian(?:'s)?)?)\s+(?:consent|authorization|permission|approval)"
    r"|consent\s+(?:of|from)\s+(?:a\s+|the\s+)?(?:parent|lawful\s+guardian|guardian)"
    r")\b",
    re.I,
)

_TRACKS_MINORS_RE = re.compile(
    r"(?:"
    r"(?:track|monitor|profile|target)(?:s|ed|ing)?(?:\s+and\s+\w+)?\s+(?:the\s+)?(?:browsing\s+)?(?:behaviou?r|activities|activity|data|personal\s+data|location)?(?:\s+of\s+)?(?:children|minors|users?\s+under\s+(?:the\s+age\s+of\s+)?18)"
    r"|(?:targeted\s+advertising|behavioural\s+monitoring|behaviour(?:al)?\s+tracking|interest[-\s]based\s+ads?)\s+(?:directed\s+at|targeted\s+at|of|for)\s+(?:children|minors|users?\s+under\s+(?:the\s+age\s+of\s+)?18)"
    r"|(?:collect|process|track)(?:ing|s|ed)?\s+(?:personal\s+)?data\s+(?:of|from)\s+(?:children|minors|users?)\s+(?:aged|between)\s+(?:1[3-7])\s+(?:to|and)\s+(?:1[4-8])\s+without\s+(?:verifiable\s+)?(?:parental|guardian)\s+consent"
    r")",
    re.I,
)

# 26-27. Cross-border transfer (Section 16)
_CROSS_BORDER_MENTION_RE = re.compile(
    r"\b(?:"
    r"(?:cross[-\s]border|international|overseas)\s+(?:data\s+)?transfers?"
    r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+)?(?:data|information)[^.;\n]{0,60}?(?:outside\s+(?:india|your\s+country)|other\s+countries|foreign\s+(?:countries|jurisdictions|servers)|overseas|globally|abroad)"
    r"|stored?\s+(?:and\s+processed\s+)?(?:on\s+servers?\s+)?outside\s+india"
    r")\b",
    re.I,
)

_INVALID_OR_UNSAFE_TRANSFER_RE = re.compile(
    r"(?:"
    r"(?:rely|relying|relies|certified|participate|participates|transfer(?:s|ring)?)\s+[^.;\n]{0,60}?(?:eu[-\s]u\.?s\.?\s+)?privacy\s+shield"
    r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:indefinitely|permanently|forever)\s+to\s+(?:foreign|overseas|international|non[-\s]?notified|restricted|blacklisted|prohibited)"
    r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:to\s+)?(?:non[-\s]?notified|restricted|blacklisted|prohibited)\s+(?:countries|jurisdictions|regions|territories|servers?)"
    r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information|identifiers|transaction\s+histor(?:y|ies))\s+(?:indefinitely\s+)?(?:to\s+)?(?:foreign|overseas|international)\s+(?:marketing\s+)?brokers?"
    r"|transfer(?:s|red|ring)?\s+(?:your\s+)?(?:personal\s+data|information)\s+(?:anywhere\s+in\s+the\s+world|worldwide|globally)\s+without\s+(?:any\s+)?(?:safeguards?|restrictions?|protections?|agreements?)"
    r")",
    re.I,
)

# 28-29. Language accessibility (Section 5(3))
_ENGLISH_ONLY_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"(?:in\s+the\s+event\s+of\s+(?:any\s+)?(?:conflict|discrepancy|inconsistency)|if\s+there\s+is\s+any\s+(?:conflict|discrepancy))[^.;\n]{0,80}?\benglish\s+(?:version|language|text)\s+(?:shall|will|always)\s+(?:prevail|govern|control|take\s+precedence)"
    r"|this\s+(?:privacy\s+)?(?:policy|notice)\s+(?:is\s+)?(?:available|provided|published)\s+(?:only|solely|exclusively)\s+in\s+english"
    r"|(?:will\s+not|do\s+not|don'?t)\s+provide\s+(?:translations?|notices?)\s+in\s+(?:regional|local|indian|eighth\s+schedule)\s+languages?"
    r")",
    re.I,
)

_INDIAN_LANGUAGE_NOTICE_RE = re.compile(
    r"\b(?:"
    r"eighth\s+schedule|8th\s+schedule|scheduled\s+languages?|"
    r"(?:regional|local|indian)\s+languages?|"
    r"hindi|bengali|bangla|telugu|marathi|tamil|urdu|gujarati|kannada|malayalam|odia|oriya|punjabi|assamese|maithili|sanskrit|konkani|nepali|manipuri|bodo|dogri|kashmiri|santhali|sindhi"
    r")\b",
    re.I,
)

# 30-31. Governing law & DPDP jurisdiction evasion (Section 3)
_FOREIGN_GOVERNING_LAW_RE = re.compile(
    r"(?:"
    r"(?:privacy\s+policy|this\s+policy|this\s+notice)\s+(?:is|shall\s+be|will\s+be)\s+(?:exclusively|solely)\s+governed\s+by\s+(?:the\s+)?laws?\s+of\s+(?:the\s+)?(?:state\s+of\s+)?(?:delaware|california|new\s+york|florida|texas|washington|massachusetts|united\s+states|england\s+and\s+wales|united\s+kingdom|singapore|ireland|luxembourg|netherlands)"
    r"|exclusive\s+jurisdiction\s+of\s+(?:the\s+)?courts?\s+(?:of|in|at)\s+(?:the\s+)?(?:state\s+of\s+)?(?:delaware|california|new\s+york|san\s+francisco|seattle|london|england\s+and\s+wales|singapore|ireland|dublin|luxembourg)"
    r")",
    re.I,
)

_EXCLUDES_DPDP_RE = re.compile(
    r"(?:"
    r"(?:not\s+subject\s+to|exempt\s+from|excluded\s+from|outside\s+the\s+scope\s+of)\s+(?:the\s+)?(?:indian?\s+)?(?:dpdp|dpdpa|digital\s+personal\s+data\s+protection)(?:\s+act)?"
    r"|(?:dpdp|dpdpa|digital\s+personal\s+data\s+protection)(?:\s+act)?\s+(?:does|shall|will)\s+not\s+apply"
    r")",
    re.I,
)

# 32-33. Third-party processor sharing & accountability (Section 8(1), 8(2))
_PROCESSOR_SHARING_RE = re.compile(
    r"\b(?:"
    r"(?:share|disclose|transfer|provide)\s+(?:your\s+)?(?:personal\s+)?(?:data|information)\s+with\s+(?:our\s+|trusted\s+|third[-\s]party\s+)?(?:service\s+providers?|data\s+processors?|processors?|vendors?|sub[-\s]?processors?|partners?|affiliates?)"
    r"|third[-\s]party\s+(?:service\s+providers?|data\s+processors?|vendors?|sub[-\s]?processors?)\s+(?:who\s+|that\s+)?(?:process|handle|store|perform\s+services)"
    r")\b",
    re.I,
)

_DISCLAIMS_PROCESSOR_RE = re.compile(
    r"(?:"
    r"(?:not\s+responsible|not\s+liable|assume\s+no\s+(?:liability|responsibility)|accept\s+no\s+(?:liability|responsibility)|disclaim\s+(?:all\s+|any\s+)?(?:liability|responsibility))\s+for\s+(?:the\s+)?(?:actions?|acts?|omissions?|privacy\s+practices?|data\s+handling|security|breaches?|misuse|conduct)\s+of\s+(?:any\s+|our\s+)?(?:third[-\s]party\s+)?(?:service\s+providers?|data\s+processors?|processors?|vendors?|sub[-\s]?processors?|third\s+parties\s+(?:with\s+whom\s+we\s+share|we\s+engage))"
    r")",
    re.I,
)

# 34. Data accuracy disclaimer (Section 8(3))
_DATA_ACCURACY_DISCLAIMER_RE = re.compile(
    r"(?:"
    r"(?:no\s+obligation|not\s+obligated|not\s+responsible|assume\s+no\s+responsibility|disclaim\s+all\s+responsibility)\s+(?:to\s+(?:verify|ensure|maintain|check)\s+|for\s+)?(?:the\s+)?accuracy,?\s*(?:completeness,?)?\s*(?:or\s+consistency\s+)?of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r"|(?:will\s+not|do\s+not|don'?t)\s+(?:verify|check|ensure)\s+(?:the\s+)?accuracy\s+or\s+completeness\s+of\s+(?:your\s+)?(?:personal\s+)?(?:data|information)"
    r")",
    re.I,
)

# 35. Rule 8(1) inactivity erasure notice window (48 hours prior notice)
_INACTIVITY_ERASURE_WINDOW_RE = re.compile(
    r"\b(?:"
    r"(?:48\s*(?:hours?|hrs?)|forty[-\s]eight\s+hours?)[^.;\n]{0,80}?(?:before|prior\s+to)\s+(?:eras(?:e|ing|ure)|delet(?:e|ing|ion))"
    r"|(?:notify|inform|intimate)\s+(?:you|the\s+user)[^.;\n]{0,60}?(?:48\s*(?:hours?|hrs?)|prior\s+to\s+(?:automatic\s+)?(?:eras(?:e|ing|ure)|delet(?:e|ing|ion)))\s+[^.;\n]{0,40}?(?:inactiv|3\s+years?|three\s+years?|specified\s+period)"
    r"|inactivity\s+period[^.;\n]{0,80}?(?:notice|48\s*hours?|eras|delet)"
    r")\b",
    re.I,
)

# 36. Rule 8(3) 1-year security log retention
_LOG_RETENTION_1YR_RE = re.compile(
    r"\b(?:"
    r"(?:processing\s+)?(?:logs?|traffic\s+data|audit\s+logs?|access\s+logs?|security\s+logs?)[^.;\n]{0,80}?(?:minimum\s+period\s+of\s+)?(?:one\s*\(?1\)?\s*year|1\s+year|12\s+months?|365\s+days?)"
    r"|(?:one\s*\(?1\)?\s*year|1\s+year|12\s+months?|365\s+days?)[^.;\n]{0,60}?(?:processing\s+)?(?:logs?|traffic\s+data|audit\s+logs?|access\s+logs?|security\s+logs?)"
    r")\b",
    re.I,
)

# Extra active-claim-only patterns (do not need separate attributes)
_CONSENT_MANAGER_OBSTRUCTION_RE = re.compile(
    r"(?:"
    r"(?:do\s+not|don'?t|will\s+not|won'?t|refuse\s+to)\s+(?:accept|recogni[sz]e|honou?r|process)\s+(?:requests?|consent)\s+(?:submitted\s+|made\s+)?(?:through|via)\s+(?:a\s+)?(?:registered\s+)?consent\s+manager"
    r"|consent\s+managers?\s+(?:are\s+)?not\s+(?:supported|accepted|recogni[sz]ed|permitted)"
    r")",
    re.I,
)

_PENALTY_AVOIDANCE_RE = re.compile(
    r"(?:"
    r"waive\s+(?:your\s+)?right\s+to\s+(?:complain\s+to|approach|file\s+a\s+complaint\s+(?:with|before))\s+(?:the\s+)?(?:data\s+protection\s+board|dpb|board|regulator)"
    r"|agree\s+not\s+to\s+(?:report|complain\s+to|approach)\s+(?:the\s+)?(?:data\s+protection\s+board|dpb|board)"
    r")",
    re.I,
)

_ILLEGAL_EXEMPTION_RE = re.compile(
    r"(?:"
    r"claim(?:s|ing)?\s+(?:a\s+)?blanket\s+exemption\s+from\s+(?:the\s+)?(?:dpdp|digital\s+personal\s+data\s+protection)"
    r"|exempt\s+from\s+(?:all\s+)?(?:indian?\s+)?(?:data\s+protection|privacy)\s+laws?"
    r")",
    re.I,
)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ATTRIBUTE EXTRACTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def _empty_attr() -> Dict[str, Any]:
    return {"value": False, "evidence": [], "match_count": 0, "offsets": []}


def _record_hit(
    attr: Dict[str, Any],
    quote: str,
    start: int,
    end: int,
) -> None:
    if not quote:
        return
    attr["value"] = True
    attr["match_count"] += 1
    if len(attr["evidence"]) < MAX_EVIDENCE_PER_ATTRIBUTE and quote not in attr["evidence"]:
        attr["evidence"].append(quote)
        attr["offsets"].append([start, end])


def _scan_attribute(
    text: str,
    spans: Sequence[Tuple[int, int, str]],
    foreign_flags: Sequence[bool],
    pattern: Pattern[str],
    *,
    check_negation: bool = True,
    skip_safe_harbor: bool = False,
    skip_non_personal: bool = False,
    skip_foreign_scope: bool = False,
    skip_external_links: bool = False,
    skip_third_party_internet: bool = False,
    skip_child_safe_harbor: bool = False,
    skip_security_realism: bool = False,
    skip_security_fraud_only: bool = False,
    skip_questions: bool = False,
) -> Dict[str, Any]:
    attr = _empty_attr()
    for idx, (s_start, s_end, sent) in enumerate(spans):
        if skip_questions and sent.rstrip(" \t\r\n\u200b").endswith("?"):
            continue
        if skip_foreign_scope and (foreign_flags[idx] or _FOREIGN_ONLY_SCOPE_RE.search(sent)):
            continue
        if skip_non_personal and _is_only_non_personal(sent):
            continue
        if skip_safe_harbor and _STATUTORY_SAFE_HARBOR_RE.search(sent):
            continue
        if skip_external_links and _EXTERNAL_LINK_DISCLAIMER_RE.search(sent):
            continue
        if skip_third_party_internet and _THIRD_PARTY_INTERNET_RE.search(sent):
            continue
        if skip_child_safe_harbor and _CHILD_SAFE_HARBOR_RE.search(sent):
            continue
        if skip_security_realism and _ABSOLUTE_SECURITY_REALISM_RE.search(sent):
            continue
        if skip_security_fraud_only and _SECURITY_FRAUD_ONLY_RE.search(sent) and not _COMMERCIAL_PROFILING_RE.search(sent):
            continue

        for match in pattern.finditer(sent):
            if check_negation and _is_negated(sent, match.start()):
                continue
            m_start = s_start + match.start()
            m_end = s_start + match.end()
            quote = _trim_quote_to_window(text, s_start, s_end, m_start, m_end)
            _record_hit(attr, quote, m_start, m_end)
            break  # One representative match per sentence
    return attr


def _detect_india_grievance_officer(
    text: str,
    spans: Sequence[Tuple[int, int, str]],
) -> Dict[str, Any]:
    """Detect an India Grievance Officer / DPO / Nodal Officer with contact info.

    Looks in a generous forward window (up to 700 chars) after the officer title
    to handle multi-line formatted contact blocks (Name, Email, Address, PIN).
    """
    attr = _empty_attr()
    for idx, (s_start, s_end, sent) in enumerate(spans):
        for match in _GRIEVANCE_ROLE_RE.finditer(sent):
            if _is_negated(sent, match.start()):
                continue
            # Skip sentences that explicitly refuse to appoint an officer
            if _GRIEVANCE_REFUSAL_RE.search(sent):
                continue
            m_abs = s_start + match.start()
            win_start = max(0, m_abs - 150)
            win_end = min(len(text), m_abs + 1400)
            window = text[win_start:win_end]
            has_email = bool(_EMAIL_RE.search(window) or _OBFUSCATED_EMAIL_RE.search(window))
            has_phone = bool(_PHONE_RE.search(window))
            has_india = bool(_INDIA_LOCATION_OR_PIN_RE.search(window))
            has_non_india_only = bool(_NON_INDIA_ONLY_PHONE_OR_LOC_RE.search(window)) and not has_india

            # Valid if paired with email/phone and NOT restricted solely to a foreign office
            if (has_email or has_phone) and not has_non_india_only:
                quote = _trim_quote_to_window(text, s_start, s_end, m_abs, s_start + match.end())
                _record_hit(attr, quote, m_abs, s_start + match.end())
                break
    return attr


def _detect_itemized_notice(
    text: str,
    spans: Sequence[Tuple[int, int, str]],
    foreign_flags: Sequence[bool],
) -> Dict[str, Any]:
    """True when policy states BOTH categories of data collected AND purposes of use."""
    cat_attr = _scan_attribute(text, spans, foreign_flags, _ITEMIZED_NOTICE_CATEGORIES_RE, check_negation=True)
    purp_attr = _scan_attribute(text, spans, foreign_flags, _ITEMIZED_NOTICE_PURPOSES_RE, check_negation=True)
    if cat_attr["value"] and purp_attr["value"]:
        evidence = list(dict.fromkeys(cat_attr["evidence"][:2] + purp_attr["evidence"][:2]))
        offsets = (cat_attr["offsets"][:2] + purp_attr["offsets"][:2])[:MAX_EVIDENCE_PER_ATTRIBUTE]
        return {
            "value": True,
            "evidence": evidence[:MAX_EVIDENCE_PER_ATTRIBUTE],
            "match_count": cat_attr["match_count"] + purp_attr["match_count"],
            "offsets": offsets,
        }
    return _empty_attr()


def extract_statutory_attributes(text: str) -> Dict[str, Dict[str, Any]]:
    """Extract all 36 structured, traceable statutory attributes from 100% of `text`.

    Each attribute maps to:
        {
            "value": bool,
            "evidence": list[str],      # exact verbatim substrings of `text`
            "match_count": int,
            "offsets": list[list[int]], # [start, end] char offsets in `text`
        }
    """
    policy_text = text or ""
    spans = _split_sentences(policy_text)
    foreign_flags = _build_section_scope_flags(spans)

    attrs: Dict[str, Dict[str, Any]] = {}

    attrs["has_itemized_notice"] = _detect_itemized_notice(policy_text, spans, foreign_flags)
    attrs["has_implied_or_browse_consent"] = _scan_attribute(
        policy_text, spans, foreign_flags, _IMPLIED_BROWSE_CONSENT_RE,
        check_negation=True,
    )
    attrs["has_bundled_consent"] = _scan_attribute(
        policy_text, spans, foreign_flags, _BUNDLED_CONSENT_RE,
        check_negation=True,
    )
    attrs["has_deemed_acceptance_on_change"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DEEMED_ACCEPTANCE_CHANGE_RE,
        check_negation=True,
    )
    attrs["has_easy_withdrawal_mechanism"] = _scan_attribute(
        policy_text, spans, foreign_flags, _EASY_WITHDRAWAL_RE,
        check_negation=True,
    )
    attrs["has_withdrawal_friction_or_penalty"] = _scan_attribute(
        policy_text, spans, foreign_flags, _WITHDRAWAL_FRICTION_RE,
        check_negation=False,
    )
    attrs["claims_gdpr_legitimate_interest_commercial"] = _scan_attribute(
        policy_text, spans, foreign_flags, _GDPR_LEGIT_INTEREST_RE,
        check_negation=True,
        skip_safe_harbor=True,
        skip_foreign_scope=True,
        skip_security_fraud_only=True,
    )
    attrs["has_unbounded_purpose_discretion"] = _scan_attribute(
        policy_text, spans, foreign_flags, _UNBOUNDED_PURPOSE_RE,
        check_negation=True,
        skip_safe_harbor=True,
        skip_non_personal=True,
    )
    attrs["has_indefinite_or_vague_retention"] = _scan_attribute(
        policy_text, spans, foreign_flags, _INDEFINITE_RETENTION_RE,
        check_negation=True,
        skip_safe_harbor=True,
        skip_non_personal=True,
        skip_third_party_internet=True,
        skip_questions=True,
    )
    attrs["has_post_termination_non_statutory_retention"] = _scan_attribute(
        policy_text, spans, foreign_flags, _POST_TERM_RETENTION_RE,
        check_negation=True,
        skip_safe_harbor=True,
        skip_non_personal=True,
        skip_third_party_internet=True,
        skip_questions=True,
    )
    attrs["has_statutory_safe_harbor_retention"] = _scan_attribute(
        policy_text, spans, foreign_flags, _STATUTORY_SAFE_HARBOR_RE,
        check_negation=False,
    )
    attrs["has_india_grievance_officer_contact"] = _detect_india_grievance_officer(policy_text, spans)
    attrs["has_grievance_refusal_or_non_india_only"] = _scan_attribute(
        policy_text, spans, foreign_flags, _GRIEVANCE_REFUSAL_RE,
        check_negation=False,
    )
    attrs["has_reasonable_grievance_sla"] = _scan_attribute(
        policy_text, spans, foreign_flags, _GRIEVANCE_SLA_RE,
        check_negation=True,
    )
    attrs["has_erasure_or_rights_mechanism"] = _scan_attribute(
        policy_text, spans, foreign_flags, _ERASURE_OR_RIGHTS_RE,
        check_negation=True,
    )
    attrs["denies_or_restricts_principal_rights"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DENIES_RIGHTS_RE,
        check_negation=False,
        skip_safe_harbor=True,
    )
    attrs["charges_fee_for_basic_rights"] = _scan_attribute(
        policy_text, spans, foreign_flags, _CHARGES_FEE_RIGHTS_RE,
        check_negation=True,
    )
    attrs["has_security_safeguards_claim"] = _scan_attribute(
        policy_text, spans, foreign_flags, _SECURITY_SAFEGUARDS_RE,
        check_negation=True,
    )
    attrs["disclaims_all_security_liability"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DISCLAIMS_SECURITY_RE,
        check_negation=False,
        skip_security_realism=True,
    )
    attrs["has_breach_notification_commitment"] = _scan_attribute(
        policy_text, spans, foreign_flags, _BREACH_NOTIFY_RE,
        check_negation=True,
    )
    attrs["disclaims_breach_notification"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DISCLAIMS_BREACH_NOTIFY_RE,
        check_negation=False,
    )
    attrs["is_explicitly_adults_only"] = _scan_attribute(
        policy_text, spans, foreign_flags, _ADULTS_ONLY_RE,
        check_negation=False,
    )
    attrs["mentions_children_or_minors_processing"] = _scan_attribute(
        policy_text, spans, foreign_flags, _CHILDREN_PROCESSING_RE,
        check_negation=True,
        skip_child_safe_harbor=True,
        skip_questions=True,
    )
    attrs["has_verifiable_parental_consent"] = _scan_attribute(
        policy_text, spans, foreign_flags, _VERIFIABLE_PARENTAL_CONSENT_RE,
        check_negation=True,
    )
    attrs["tracks_or_profiles_minors"] = _scan_attribute(
        policy_text, spans, foreign_flags, _TRACKS_MINORS_RE,
        check_negation=True,
        skip_child_safe_harbor=True,
        skip_questions=True,
    )
    attrs["mentions_cross_border_transfer"] = _scan_attribute(
        policy_text, spans, foreign_flags, _CROSS_BORDER_MENTION_RE,
        check_negation=True,
    )
    attrs["transfers_without_safeguards_or_invalid_framework"] = _scan_attribute(
        policy_text, spans, foreign_flags, _INVALID_OR_UNSAFE_TRANSFER_RE,
        check_negation=True,
        skip_safe_harbor=True,
    )
    attrs["has_english_only_precedence_disclaimer"] = _scan_attribute(
        policy_text, spans, foreign_flags, _ENGLISH_ONLY_DISCLAIMER_RE,
        check_negation=False,
    )
    attrs["has_indian_language_notice"] = _scan_attribute(
        policy_text, spans, foreign_flags, _INDIAN_LANGUAGE_NOTICE_RE,
        check_negation=True,
    )
    attrs["has_exclusive_foreign_governing_law"] = _scan_attribute(
        policy_text, spans, foreign_flags, _FOREIGN_GOVERNING_LAW_RE,
        check_negation=True,
        skip_foreign_scope=True,
    )
    attrs["excludes_dpdp_jurisdiction"] = _scan_attribute(
        policy_text, spans, foreign_flags, _EXCLUDES_DPDP_RE,
        check_negation=False,
        skip_foreign_scope=True,
    )
    attrs["has_third_party_processor_sharing"] = _scan_attribute(
        policy_text, spans, foreign_flags, _PROCESSOR_SHARING_RE,
        check_negation=True,
    )
    attrs["disclaims_processor_accountability"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DISCLAIMS_PROCESSOR_RE,
        check_negation=False,
        skip_external_links=True,
    )
    attrs["has_data_accuracy_disclaimer"] = _scan_attribute(
        policy_text, spans, foreign_flags, _DATA_ACCURACY_DISCLAIMER_RE,
        check_negation=False,
    )
    attrs["has_inactivity_erasure_notice_window"] = _scan_attribute(
        policy_text, spans, foreign_flags, _INACTIVITY_ERASURE_WINDOW_RE,
        check_negation=True,
    )
    attrs["mentions_1yr_security_log_retention"] = _scan_attribute(
        policy_text, spans, foreign_flags, _LOG_RETENTION_1YR_RE,
        check_negation=True,
    )

    return attrs


# ═══════════════════════════════════════════════════════════════════════════════
# 5. VIOLATION CONSTRUCTION & RULE EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════


def _make_violation(
    *,
    rule_id: str,
    detection_mode: str,
    violation_type: str,
    statute_reference: str,
    network_action: str,
    evidence_quote: str,
    step_1: str,
    step_2: str,
    step_3: str,
    offending_entities: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if violation_type not in _VALID_VIOLATION_TYPE_SET:
        raise ValueError(f"Invalid violation_type enum: {violation_type!r}")
    if network_action not in _VALID_NETWORK_ACTION_SET:
        raise ValueError(f"Invalid network_action enum: {network_action!r}")
    if detection_mode not in ("active_claim", "mandatory_omission"):
        raise ValueError(f"Invalid detection_mode: {detection_mode!r}")
    quote = (evidence_quote or "").strip()
    if not quote:
        raise ValueError(f"Empty evidence_quote for rule {rule_id}")

    return {
        "step_1_active_claim_analysis": step_1,
        "step_2_statute_match": step_2,
        "omission_check": detection_mode == "mandatory_omission",
        "step_3_semantic_justification": step_3,
        "statute_reference": statute_reference,
        "violation_type": violation_type,
        "evidence_quote": quote,
        "network_action": network_action,
        "offending_entities": list(offending_entities or []),
        "rule_id": rule_id,
        "detection_mode": detection_mode,
    }


def _compute_trust_score(violations: Sequence[Dict[str, Any]]) -> int:
    if not violations:
        return 100
    deduction = sum(
        SEVERITY_DEDUCTIONS.get(v["violation_type"], DEFAULT_SEVERITY_DEDUCTION)
        for v in violations
    )
    return max(TRUST_SCORE_FLOOR, 100 - deduction)


def _compute_subtlety_score(violations: Sequence[Dict[str, Any]], text_len: int) -> int:
    if not violations:
        return 0
    active = sum(1 for v in violations if v["detection_mode"] == "active_claim")
    omissions = len(violations) - active
    # Longer policies burying active unlawful clauses score higher subtlety
    length_bonus = min(30, text_len // 1500)
    raw = 25 + (active * 10) + (omissions * 5) + length_bonus
    return max(0, min(100, raw))


def _dedup_key(v: Dict[str, Any]) -> Tuple[str, str]:
    return (v["violation_type"], v["rule_id"])


def evaluate_statutory_compliance(text: str, domain: str = "") -> Dict[str, Any]:
    """Run deterministic full-policy DPDP Act 2023 & Rules 2025 compliance audit.

    Reads 100% of `text` with zero LLM calls and zero truncation.
    Returns a schema-compatible report enriched with:
      - "attributes": all 36 extracted statutory attributes with verbatim evidence
      - "audit_source": "statutory_engine"
      - "coverage": {"coverage_pct": 100.0, "coverage_complete": True, ...}
      - per-violation "rule_id" and "detection_mode" ("active_claim"|"mandatory_omission")
    """
    policy_text = text or ""
    stripped = policy_text.strip()
    label = domain or "policy"

    attrs = extract_statutory_attributes(policy_text)

    if not stripped:
        return {
            "global_legal_reasoning": f"Deterministic statutory audit of {label} could not proceed: policy text was empty.",
            "violations": [],
            "dpdp_trust_score": None,
            "subtlety_score": None,
            "attributes": attrs,
            "audit_source": "statutory_engine",
            "audit_status": "incomplete",
            "coverage_pct": 0.0,
            "coverage_complete": False,
            "truncated": True,
            "coverage": {
                "chunks_total": 0,
                "chunks_audited": 0,
                "chunks_skipped": 0,
                "chunks_succeeded": 0,
                "chunks_failed": 0,
                "chunks_timed_out": 0,
                "audited_chunk_indices": [],
                "coverage_complete": False,
                "truncated": True,
                "coverage_pct": 0.0,
                "chars_total": 0,
                "chars_audited": 0,
            },
        }

    spans = _split_sentences(policy_text)
    foreign_flags = _build_section_scope_flags(spans)
    violations: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()

    def _emit(v: Dict[str, Any]) -> None:
        key = _dedup_key(v)
        if key not in seen_keys:
            seen_keys.add(key)
            violations.append(v)

    def _first_ev(attr_name: str) -> str:
        ev = attrs[attr_name]["evidence"]
        return ev[0] if ev else ""

    # ── A. ACTIVE CLAIM RULES (omission_check=False) ───────────────────────────

    if attrs["has_implied_or_browse_consent"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R01",
            detection_mode="active_claim",
            violation_type="CONSENT_NOT_FREE_OR_SPECIFIC",
            statute_reference="Section 6(1)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("has_implied_or_browse_consent"),
            step_1="The quoted clause asserts that merely visiting, browsing, or using the platform constitutes consent to data processing.",
            step_2="Section 6(1) mandates free, specific, informed, unconditional, and unambiguous consent via a clear affirmative action.",
            step_3="Implied or browse-wrap consent fails the clear affirmative action standard of Section 6(1).",
        ))

    if attrs["has_bundled_consent"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R02",
            detection_mode="active_claim",
            violation_type="CONSENT_NOT_FREE_OR_SPECIFIC",
            statute_reference="Section 6(1)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("has_bundled_consent"),
            step_1="The quoted clause bundles unrelated marketing/advertising/biometric processing as a mandatory condition or omits explicit opt-in.",
            step_2="Section 6(1) requires consent to be free, specific, and limited to personal data necessary for the specified purpose.",
            step_3="Making non-essential processing mandatory or omitting affirmative opt-in for sensitive biometrics violates free and specific consent.",
        ))

    if attrs["has_deemed_acceptance_on_change"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R03",
            detection_mode="active_claim",
            violation_type="CONSENT_MECHANICS_VIOLATION",
            statute_reference="Section 6(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_deemed_acceptance_on_change"),
            step_1="The quoted clause declares that continued use after policy updates automatically constitutes acceptance or consent.",
            step_2="Section 6(1) requires unambiguous affirmative consent for new or expanded processing purposes.",
            step_3="Deemed acceptance via silence or continued use bypasses Section 6 consent mechanics when material changes alter processing purposes.",
        ))

    if attrs["has_withdrawal_friction_or_penalty"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R04",
            detection_mode="active_claim",
            violation_type="CONSENT_MECHANICS_VIOLATION",
            statute_reference="Section 6(4)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_withdrawal_friction_or_penalty"),
            step_1="The quoted clause declares consent irrevocable or imposes penalties, fees, or burdensome friction on withdrawing consent.",
            step_2="Section 6(4) requires withdrawal of consent to be as easy as giving it.",
            step_3="Obstructing or penalising consent withdrawal directly contravenes Section 6(4).",
        ))

    if attrs["claims_gdpr_legitimate_interest_commercial"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R05",
            detection_mode="active_claim",
            violation_type="LEGITIMATE_USES_ABUSE",
            statute_reference="Section 7",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("claims_gdpr_legitimate_interest_commercial"),
            step_1="The quoted clause invokes 'legitimate business interests' for marketing, advertising, profiling, or personalisation.",
            step_2="Unlike GDPR Article 6(1)(f), Section 7 of the DPDP Act 2023 contains no general legitimate-interest ground for commercial marketing or profiling.",
            step_3="Commercial marketing or profiling outside Section 7's enumerated legitimate uses requires valid Section 6 consent.",
        ))

    if attrs["has_unbounded_purpose_discretion"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R06",
            detection_mode="active_claim",
            violation_type="PURPOSE_LIMITATION_VIOLATION",
            statute_reference="Section 4(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_unbounded_purpose_discretion"),
            step_1="The quoted clause claims discretion to use or disclose personal data for any purpose without limitation.",
            step_2="Section 4(1) restricts processing of personal data to lawful, specified purposes consented to by the Data Principal or legitimate uses.",
            step_3="Unbounded sole-discretion purpose clauses breach statutory purpose limitation under Section 4(1).",
        ))

    if attrs["has_indefinite_or_vague_retention"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R07",
            detection_mode="active_claim",
            violation_type="DATA_RETENTION_LIMIT_EXCEEDED",
            statute_reference="Section 8(7)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_indefinite_or_vague_retention"),
            step_1="The quoted clause states personal data is retained indefinitely, permanently, forever, or will never be deleted without a statutory basis.",
            step_2="Section 8(7) requires erasure when the specified purpose is no longer served or upon consent withdrawal unless retention is necessary for legal compliance.",
            step_3="Indefinite retention untethered from any statutory mandate violates Section 8(7).",
        ))

    if attrs["has_post_termination_non_statutory_retention"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R08",
            detection_mode="active_claim",
            violation_type="DATA_RETENTION_LIMIT_EXCEEDED",
            statute_reference="Section 8(7)(a)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_post_termination_non_statutory_retention"),
            step_1="The quoted clause admits retaining personal data after account termination or deletion without citing a legal mandate.",
            step_2="Section 8(7)(a) obligates erasure once the specified purpose is no longer being served unless compliance with applicable law requires retention.",
            step_3="Post-termination retention outside statutory safe harbors violates Section 8(7)(a).",
        ))

    if attrs["has_grievance_refusal_or_non_india_only"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R09",
            detection_mode="active_claim",
            violation_type="GRIEVANCE_REDRESSAL_INADEQUATE",
            statute_reference="Section 13(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_grievance_refusal_or_non_india_only"),
            step_1="The quoted clause states no Grievance Officer/DPO is appointed, complaints are ignored, or redressal is restricted to a foreign office only.",
            step_2="Section 13(1) requires every Data Fiduciary to provide an accessible grievance redressal mechanism for Data Principals.",
            step_3="Explicitly denying or disabling grievance redressal contravenes Section 13(1).",
        ))

    if attrs["denies_or_restricts_principal_rights"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R10",
            detection_mode="active_claim",
            violation_type="RIGHTS_IMPLEMENTATION_VIOLATION",
            statute_reference="Section 11",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("denies_or_restricts_principal_rights"),
            step_1="The quoted clause denies Data Principals the right to access, correct, or erase their personal data.",
            step_2="Sections 11 and 12 grant Data Principals statutory rights to access information, seek correction, and request erasure.",
            step_3="Blanket denial of statutory Data Principal rights outside Section 17 exemptions violates Sections 11–12.",
        ))

    if attrs["charges_fee_for_basic_rights"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R11",
            detection_mode="active_claim",
            violation_type="RIGHTS_IMPLEMENTATION_VIOLATION",
            statute_reference="Rule 14",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("charges_fee_for_basic_rights"),
            step_1="The quoted clause imposes a fee or administrative charge to exercise basic access, correction, or erasure rights.",
            step_2="Sections 11–12 and DPDP Rules 2025 Rule 14 require Data Fiduciaries to publish and facilitate free, accessible means for exercising rights.",
            step_3="Charging fees for core statutory rights requests improperly impedes Data Principal rights.",
        ))

    if attrs["disclaims_all_security_liability"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R12",
            detection_mode="active_claim",
            violation_type="SECURITY_SAFEGUARDS_MISSING",
            statute_reference="Section 8(5)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("disclaims_all_security_liability"),
            step_1="The quoted clause disclaims maintaining security safeguards, stores data unencrypted/in plaintext, or waives all liability for security breaches.",
            step_2="Section 8(5) mandates reasonable security safeguards to prevent personal data breaches.",
            step_3="Refusing safeguards or waiving statutory accountability for breaches breaches Section 8(5).",
        ))

    if attrs["disclaims_breach_notification"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R13",
            detection_mode="active_claim",
            violation_type="BREACH_NOTIFICATION_FAILURE",
            statute_reference="Section 8(6)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("disclaims_breach_notification"),
            step_1="The quoted clause states personal data breaches will not be notified or disclaims any duty to report breaches.",
            step_2="Section 8(6) and Rule 7 require intimation of personal data breaches to both the Data Protection Board and each affected Data Principal.",
            step_3="Explicitly refusing breach notification violates Section 8(6).",
        ))

    # Section 9 (Children): STRICT adults-only & parental-consent guards
    if attrs["tracks_or_profiles_minors"]["value"] and not (
        attrs["is_explicitly_adults_only"]["value"]
        and not re.search(r"\bwithout\s+(?:verifiable\s+)?(?:parental|guardian)\s+consent\b", _first_ev("tracks_or_profiles_minors"), re.I)
    ):
        _emit(_make_violation(
            rule_id="DPDP-R14",
            detection_mode="active_claim",
            violation_type="CHILD_CONSENT_VIOLATION",
            statute_reference="Section 9(3)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("tracks_or_profiles_minors"),
            step_1="The quoted clause indicates tracking, behavioural monitoring, or targeted advertising directed at children or minors.",
            step_2="Section 9(3) prohibits tracking, behavioural monitoring, and targeted advertising directed at children (under 18).",
            step_3="Processing aimed at profiling or tracking minors violates Section 9(3).",
        ))
    elif (
        attrs["mentions_children_or_minors_processing"]["value"]
        and not attrs["is_explicitly_adults_only"]["value"]
        and not attrs["has_verifiable_parental_consent"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-R14",
            detection_mode="active_claim",
            violation_type="CHILD_CONSENT_VIOLATION",
            statute_reference="Section 9(1)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("mentions_children_or_minors_processing"),
            step_1="The quoted clause confirms collecting or processing personal data of children/minors without verifiable parental consent referenced anywhere in the policy.",
            step_2="Section 9(1) requires verifiable consent of the parent or lawful guardian before processing personal data of a child.",
            step_3="Admitting processing of minors' personal data with no verifiable parental consent mechanism breaches Section 9(1).",
        ))

    if attrs["transfers_without_safeguards_or_invalid_framework"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R15",
            detection_mode="active_claim",
            violation_type="CROSS_BORDER_TRANSFER_VIOLATION",
            statute_reference="Section 16(1)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("transfers_without_safeguards_or_invalid_framework"),
            step_1="The quoted clause relies on an invalidated transfer framework (e.g., Privacy Shield) or claims unrestricted/indefinite transfers to non-notified jurisdictions or foreign brokers.",
            step_2="Section 16(1) empowers the Central Government to restrict transfers to specified countries/territories and mandates lawful safeguards.",
            step_3="Claiming unrestricted transfers to prohibited jurisdictions or invalidated frameworks violates Section 16(1).",
        ))

    if attrs["has_english_only_precedence_disclaimer"]["value"] and not attrs["has_indian_language_notice"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R16",
            detection_mode="active_claim",
            violation_type="LANGUAGE_ACCESSIBILITY",
            statute_reference="Section 5(3)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_english_only_precedence_disclaimer"),
            step_1="The quoted clause restricts the notice solely to English or asserts English-only precedence while omitting any Eighth Schedule language option.",
            step_2="Section 5(3) grants Data Principals the option to access notices in English or any language specified in the Eighth Schedule to the Constitution.",
            step_3="Disclaiming Indian-language availability undermines the statutory language accessibility option under Section 5(3).",
        ))

    if attrs["excludes_dpdp_jurisdiction"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R17",
            detection_mode="active_claim",
            violation_type="SCOPE_APPLICATION_EVASION",
            statute_reference="Section 3",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("excludes_dpdp_jurisdiction"),
            step_1="The quoted clause explicitly disclaims applicability of India's DPDP Act.",
            step_2="Section 3 applies to digital personal data processing within India and extraterritorially when offering goods or services to Data Principals in India.",
            step_3="Attempting to contract out of statutory DPDP jurisdiction violates Section 3.",
        ))
    elif attrs["has_exclusive_foreign_governing_law"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R18",
            detection_mode="active_claim",
            violation_type="SCOPE_APPLICATION_EVASION",
            statute_reference="Section 3",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_exclusive_foreign_governing_law"),
            step_1="The quoted clause subjects the privacy policy exclusively to foreign governing law or courts without carving out Indian statutory protections.",
            step_2="Section 3(b) applies extraterritorially to processing connected with offering goods or services to individuals in India.",
            step_3="Asserting exclusive foreign governing law attempts to evade mandatory DPDP Act jurisdiction.",
        ))

    if attrs["disclaims_processor_accountability"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R19",
            detection_mode="active_claim",
            violation_type="PROCESSOR_ACCOUNTABILITY_VIOLATION",
            statute_reference="Section 8(1)",
            network_action="BLOCK_THIRD_PARTY",
            evidence_quote=_first_ev("disclaims_processor_accountability"),
            step_1="The quoted clause disclaims all liability or responsibility for contracted vendors, service providers, or Data Processors handling personal data.",
            step_2="Section 8(1) makes the Data Fiduciary responsible for compliance with the Act regardless of any agreement or processing performed by a Data Processor on its behalf.",
            step_3="Disclaiming accountability for engaged Data Processors directly contradicts Section 8(1) and Section 8(2).",
        ))

    if attrs["has_data_accuracy_disclaimer"]["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R20",
            detection_mode="active_claim",
            violation_type="DATA_ACCURACY_COMPLETENESS_VIOLATION",
            statute_reference="Section 8(3)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_first_ev("has_data_accuracy_disclaimer"),
            step_1="The quoted clause disclaims any obligation to ensure accuracy, completeness, or consistency of personal data.",
            step_2="Section 8(3) requires a Data Fiduciary to ensure completeness, accuracy, and consistency when personal data is likely to be used for a decision affecting the Data Principal or disclosed to another Data Fiduciary.",
            step_3="Disclaiming accuracy obligations violates Section 8(3).",
        ))

    # Extra direct active-claim rules
    no_itemized_attr = _scan_attribute(policy_text, spans, foreign_flags, _EXPLICIT_NO_ITEMIZED_NOTICE_RE, check_negation=False)
    if no_itemized_attr["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R21",
            detection_mode="active_claim",
            violation_type="NOTICE_INADEQUATE",
            statute_reference="Section 5(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=no_itemized_attr["evidence"][0],
            step_1="The quoted clause admits not providing itemized/specific notice or cites unspecified purposes.",
            step_2="Section 5(1) and Rule 3 require a clear itemized notice detailing the personal data and purpose of processing.",
            step_3="Withholding itemized notice or relying on unspecified purposes directly violates Section 5(1).",
        ))

    illegal_exempt_attr = _scan_attribute(policy_text, spans, foreign_flags, _ILLEGAL_EXEMPTION_RE, check_negation=False, skip_safe_harbor=True)
    if illegal_exempt_attr["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R22",
            detection_mode="active_claim",
            violation_type="ILLEGAL_EXEMPTION_CLAIM",
            statute_reference="Section 17",
            network_action="WARN_USER_ONLY",
            evidence_quote=illegal_exempt_attr["evidence"][0],
            step_1="The quoted clause asserts a blanket exemption from data protection law without invoking a statutory exemption.",
            step_2="Section 17 permits only narrowly enumerated statutory exemptions (e.g., legal claims, mergers, law enforcement, notified research).",
            step_3="Self-declaring an unqualified exemption violates Section 17.",
        ))

    cm_obstruct_attr = _scan_attribute(policy_text, spans, foreign_flags, _CONSENT_MANAGER_OBSTRUCTION_RE, check_negation=False)
    if cm_obstruct_attr["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R23",
            detection_mode="active_claim",
            violation_type="CONSENT_MANAGER_OBSTRUCTION",
            statute_reference="Section 6(7)",
            network_action="WARN_USER_ONLY",
            evidence_quote=cm_obstruct_attr["evidence"][0],
            step_1="The quoted clause states requests via registered Consent Managers are not accepted or recognised.",
            step_2="Section 6(7) entitles Data Principals to give, manage, review, or withdraw consent through a registered Consent Manager.",
            step_3="Refusing to recognise registered Consent Managers obstructs Section 6(7).",
        ))

    penalty_avoid_attr = _scan_attribute(policy_text, spans, foreign_flags, _PENALTY_AVOIDANCE_RE, check_negation=False)
    if penalty_avoid_attr["value"]:
        _emit(_make_violation(
            rule_id="DPDP-R24",
            detection_mode="active_claim",
            violation_type="PENALTY_AVOIDANCE",
            statute_reference="Section 33",
            network_action="WARN_USER_ONLY",
            evidence_quote=penalty_avoid_attr["evidence"][0],
            step_1="The quoted clause asks Data Principals to waive their statutory right to complain to the Data Protection Board.",
            step_2="The DPDP Act establishes non-waivable statutory complaint and adjudication rights before the Data Protection Board.",
            step_3="Contractual waivers of Board complaints attempt to evade statutory enforcement and penalties.",
        ))

    # NOTE: Conditional SDF duties (SDF_OBLIGATIONS_MISSING,
    # SDF_DATA_LOCALIZATION_VIOLATION, ALGORITHMIC_PROFILING_SDF) are NEVER
    # emitted from silence. Only emit an advisory note in global_legal_reasoning
    # if the entity explicitly self-declares SDF status.
    _is_sdf = bool(_SELF_DECLARED_SDF_RE.search(policy_text))

    # ── B. MANDATORY FIDUCIARY DISCLOSURE OMISSIONS (omission_check=True) ──────
    # Only flag genuinely omitted MANDATORY statutory duties when absent across
    # 100% of the full policy text. Never duplicate an active-claim violation
    # already emitted for the same statutory duty.

    emitted_rule_ids: Set[str] = {v["rule_id"] for v in violations}
    anchor_general = _anchor_quote(policy_text, spans)

    if (
        not attrs["has_india_grievance_officer_contact"]["value"]
        and not attrs["has_grievance_refusal_or_non_india_only"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-M01",
            detection_mode="mandatory_omission",
            violation_type="GRIEVANCE_REDRESSAL_INADEQUATE",
            statute_reference="Section 13(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:contact|grievance|officer|support|questions?)\b", re.I)) or anchor_general,
            step_1="Full-policy scan across 100% of operative text found no Grievance Officer, DPO, or Nodal Officer contact details reachable in India.",
            step_2="Section 13(1) and Rule 9 mandate publication of contact details for a person able to answer Data Principal questions and redress grievances.",
            step_3="Mandatory fiduciary disclosure omission: the policy omits published Grievance Officer / DPO contact details required under Section 13(1).",
        ))

    if (
        not attrs["has_erasure_or_rights_mechanism"]["value"]
        and not attrs["denies_or_restricts_principal_rights"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-M02",
            detection_mode="mandatory_omission",
            violation_type="RIGHTS_IMPLEMENTATION_VIOLATION",
            statute_reference="Section 11–14",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:rights?|account|settings?|contact|requests?)\b", re.I)) or anchor_general,
            step_1="Full-policy scan found no mechanism for Data Principals to request access, correction, or erasure of personal data.",
            step_2="Sections 11–14 and Rule 14 require Data Fiduciaries to publish the means by which Data Principals may exercise statutory rights.",
            step_3="Mandatory fiduciary disclosure omission: no access, correction, or erasure rights mechanism is disclosed anywhere in the policy.",
        ))

    if (
        not attrs["has_itemized_notice"]["value"]
        and "DPDP-R21" not in emitted_rule_ids
    ):
        _emit(_make_violation(
            rule_id="DPDP-M03",
            detection_mode="mandatory_omission",
            violation_type="NOTICE_INADEQUATE",
            statute_reference="Section 5(1)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:collect|information|data|purpose|use)\b", re.I)) or anchor_general,
            step_1="Full-policy scan found that the policy fails to disclose both the categories of personal data collected and the specified purposes of processing.",
            step_2="Section 5(1) and Rule 3 mandate a clear itemized description of personal data and the specified purpose(s) for processing.",
            step_3="Mandatory fiduciary disclosure omission: required Section 5(1) itemized notice elements are absent across the full policy.",
        ))

    if (
        not attrs["has_easy_withdrawal_mechanism"]["value"]
        and not attrs["has_withdrawal_friction_or_penalty"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-M04",
            detection_mode="mandatory_omission",
            violation_type="CONSENT_MECHANICS_VIOLATION",
            statute_reference="Section 6(4)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:consent|opt|unsubscribe|preferences?|settings?)\b", re.I)) or anchor_general,
            step_1="Full-policy scan found no disclosed mechanism for Data Principals to withdraw consent or opt out.",
            step_2="Section 6(4) mandates that Data Principals be able to withdraw consent with ease comparable to giving it.",
            step_3="Mandatory fiduciary disclosure omission: no consent withdrawal mechanism is published anywhere in the policy.",
        ))

    if (
        not attrs["has_security_safeguards_claim"]["value"]
        and not attrs["disclaims_all_security_liability"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-M05",
            detection_mode="mandatory_omission",
            violation_type="SECURITY_SAFEGUARDS_MISSING",
            statute_reference="Section 8(5)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:security|protect|safeguard|storage|store)\b", re.I)) or anchor_general,
            step_1="Full-policy scan found no statement of reasonable security safeguards or technical protections for personal data.",
            step_2="Section 8(5) and Rule 6 mandate reasonable security safeguards to prevent personal data breaches.",
            step_3="Mandatory fiduciary disclosure omission: the policy omits any reference to security safeguards protecting personal data.",
        ))

    if (
        not attrs["has_breach_notification_commitment"]["value"]
        and not attrs["disclaims_breach_notification"]["value"]
    ):
        _emit(_make_violation(
            rule_id="DPDP-M06",
            detection_mode="mandatory_omission",
            violation_type="BREACH_NOTIFICATION_FAILURE",
            statute_reference="Section 8(6)",
            network_action="WARN_USER_ONLY",
            evidence_quote=_anchor_quote(policy_text, spans, re.compile(r"\b(?:breach|incident|security|notify|compromise)\b", re.I)) or anchor_general,
            step_1="Full-policy scan found no personal data breach notification commitment or incident-reporting disclosure.",
            step_2="Section 8(6) and Rule 7 obligate Data Fiduciaries to intimate personal data breaches to the Board and affected Data Principals.",
            step_3="Mandatory fiduciary disclosure omission: no breach notification commitment is stated anywhere in the policy.",
        ))

    trust_score = _compute_trust_score(violations)
    subtlety_score = _compute_subtlety_score(violations, len(policy_text))

    active_count = sum(1 for v in violations if v["detection_mode"] == "active_claim")
    omission_count = len(violations) - active_count
    sdf_note = " Entity self-declares SDF status." if _is_sdf else ""

    if not violations:
        global_reasoning = (
            f"Deterministic full-policy DPDP Act 2023 & Rules 2025 audit of {label} "
            f"(100% of {len(policy_text):,} chars inspected) found no active unlawful claims "
            f"and no omitted mandatory fiduciary disclosures.{sdf_note}"
        )
    else:
        summary_items = ", ".join(
            f"{v['rule_id']}:{v['violation_type']}" for v in violations
        )
        global_reasoning = (
            f"Deterministic full-policy DPDP Act 2023 & Rules 2025 audit of {label} "
            f"(100% of {len(policy_text):,} chars inspected) detected {len(violations)} finding(s) "
            f"({active_count} active claim(s), {omission_count} mandatory omission(s)): "
            f"{summary_items}.{sdf_note}"
        )

    return {
        "global_legal_reasoning": global_reasoning,
        "violations": violations,
        "dpdp_trust_score": trust_score,
        "subtlety_score": subtlety_score,
        "attributes": attrs,
        "audit_source": "statutory_engine",
        "audit_status": "complete",
        "chunks_total": 1,
        "chunks_audited": 1,
        "coverage_complete": True,
        "truncated": False,
        "coverage_pct": 100.0,
        "coverage": {
            "chunks_total": 1,
            "chunks_audited": 1,
            "chunks_skipped": 0,
            "chunks_succeeded": 1,
            "chunks_failed": 0,
            "chunks_timed_out": 0,
            "audited_chunk_indices": [0],
            "coverage_complete": True,
            "truncated": False,
            "coverage_pct": 100.0,
            "chars_total": len(policy_text),
            "chars_audited": len(policy_text),
        },
    }
