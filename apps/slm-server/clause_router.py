#!/usr/bin/env python3
"""
clause_router.py – Deterministic Multi-Stage Clause Router, Statutory RAG
Grounder, Verbatim Evidence Verifier, and Cross-Layer Merger.

Designed to upgrade unadapted/frozen 7B models WITHOUT retraining:
  1. clean_policy_prose(text)        – Strips nav/footer/UI noise while
                                       preserving legal prose verbatim.
  2. route_policy_buckets(text, ...) – Routes clauses into 5 focused DPDP
                                       statutory buckets covering all 26 enums.
  3. load_dpdp_bucket_statutes(...)  – Loads compact DPDP Act/Rules excerpts
                                       from dpdp_act_tree.json with fallback.
  4. build_focused_bucket_prompt(...)– Emits a compact Qwen2.5 ChatML prompt
                                       grounded in <statutory_rules> with the
                                       exact 4-key JSON contract.
  5. verify_and_merge_findings(...)  – Enforces verbatim quote verification,
                                       silence-quote rejection, 26-enum check,
                                       Sec 1–44 / Rule 1–23 validation, foreign-
                                       law bleed filtering, cross-layer dedup
                                       with provenance, and honest trust scoring.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ─── Repo Paths & Schema Loading ──────────────────────────────────────────────

_MODULE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _MODULE_DIR.parent.parent
_DEFAULT_SCHEMA_PATHS: Tuple[Path, ...] = (
    _REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_slm_output_schema.json",
    _REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json",
    Path("/app/schemas/dpdp_slm_output_schema.json"),
    Path("/app/schemas/dpdp_schema.json"),
)
_DEFAULT_TREE_PATHS: Tuple[Path, ...] = (
    _REPO_ROOT / "libs" / "contracts" / "schemas" / "dpdp_act_tree.json",
    _REPO_ROOT / "ml" / "data-forge" / "dpdp_act_tree.json",
    _MODULE_DIR / "schemas" / "dpdp_act_tree.json",
)

# Exact 26 DPDP violation enums (fallback mirrors libs/contracts/schemas/dpdp_schema.json)
_FALLBACK_VIOLATION_ENUMS: Tuple[str, ...] = (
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

_VALID_NETWORK_ACTIONS: frozenset[str] = frozenset({
    "BLOCK_THIRD_PARTY",
    "STRIP_TELEMETRY_HEADER",
    "SPOOF_HARDWARE_API",
    "INJECT_GPC_SIGNAL",
    "WARN_USER_ONLY",
})

_NETWORK_ACTION_PRIORITY: Dict[str, int] = {
    "BLOCK_THIRD_PARTY": 5,
    "STRIP_TELEMETRY_HEADER": 4,
    "SPOOF_HARDWARE_API": 3,
    "INJECT_GPC_SIGNAL": 2,
    "WARN_USER_ONLY": 1,
}

# Discrete trust-score deductions (aligned with main.py / audit_corrector.py; floor 5)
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
_DEFAULT_DEDUCTION = 8


def load_valid_violation_enums(schema_path: Optional[Union[str, Path]] = None) -> frozenset[str]:
    """Loads the exact DPDP violation_type enum set from dpdp_schema.json."""
    candidates: List[Path] = []
    if schema_path is not None:
        candidates.append(Path(schema_path))
    candidates.extend(_DEFAULT_SCHEMA_PATHS)

    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                enums = (
                    data.get("properties", {})
                    .get("violations", {})
                    .get("items", {})
                    .get("properties", {})
                    .get("violation_type", {})
                    .get("enum", [])
                )
                if isinstance(enums, list) and enums:
                    return frozenset(str(e) for e in enums)
            except (OSError, json.JSONDecodeError, ValueError):
                continue
    return frozenset(_FALLBACK_VIOLATION_ENUMS)


VALID_VIOLATION_ENUMS: frozenset[str] = load_valid_violation_enums()


# ─── 1. Boilerplate & Noise Scrubber ──────────────────────────────────────────

_NAV_CRUMB_RE = re.compile(
    r"^\s*(?:home|index|start|welcome|main)\s*(?:[>»›/\|]|->)\s*.{1,120}$",
    re.I,
)
_SKIP_LINK_RE = re.compile(
    r"^\s*(?:skip\s+to\s+(?:main\s+)?content|skip\s+navigation|jump\s+to\s+(?:content|navigation|main)|back\s+to\s+top|scroll\s+to\s+top)\s*$",
    re.I,
)
_COPYRIGHT_LINE_RE = re.compile(
    r"^\s*(?:©|\(c\)|copyright\b).{0,160}\b(?:all\s+rights\s+reserved|inc\.?|ltd\.?|llc\.?|corp\.?|pvt\.?\s*ltd\.?|20\d{2})\b.*$",
    re.I,
)
_UI_BUTTON_LABELS: frozenset[str] = frozenset({
    "accept", "accept all", "decline", "reject", "reject all", "close", "dismiss",
    "cancel", "confirm", "continue", "submit", "send", "save", "reset", "clear",
    "menu", "navigation", "nav", "search", "login", "log in", "logout", "log out",
    "signin", "sign in", "signup", "sign up", "register", "subscribe", "unsubscribe",
    "home", "about", "contact", "pricing", "blog", "news", "careers", "help", "faq",
    "support", "terms", "privacy", "cookies", "cookie", "settings", "preferences",
    "back", "next", "previous", "prev", "more", "less", "expand", "collapse",
    "share", "print", "download", "copy", "ok", "okay", "yes", "no", "got it",
    "learn more", "read more", "view all", "see all", "english", "toggle",
})
_DELIMITED_LINK_RE = re.compile(r"\s*(?:\||•|·|»|›|\s/\s)\s*")
_SENTENCE_END_PUNCT_RE = re.compile(r"[.!?](?:\s|$)")
_SHORT_LABEL_MAX_WORDS = 3
_FOOTER_LEGAL_KEEP_RE = re.compile(
    r"\b(?:personal\s+data|data\s+principal|data\s+fiduciary|dpdp|grievance(?:\s+officer|\s+redressal)?|"
    r"data\s+protection\s+officer|dpo|nodal\s+officer|retain|retention|erasure|eras(?:e|ed)|delet(?:e|ed|ion)|"
    r"consent|breach|encrypt(?:ed|ion)?|safeguards?|process(?:ing|ed)|processor|third[\s-]?part(?:y|ies)|"
    r"transfer|cross[\s-]?border|children|minor|parental|guardian|log(?:s|ging)?|nominat(?:e|ion)|"
    r"governing\s+law|jurisdiction|exempt(?:ion|ed)?|disclos(?:e|ure)|indefinite(?:ly)?|security|"
    r"legitimate\s+(?:use|interest)|arbitration|liability|penalt(?:y|ies)|appeal|board|audit|dpia|sdf)\b",
    re.I,
)


def _is_short_link_list(line: str) -> bool:
    """True when a line looks like a delimited navigation/footer link bar."""
    if _FOOTER_LEGAL_KEEP_RE.search(line) and _SENTENCE_END_PUNCT_RE.search(line):
        return False
    parts = [p.strip() for p in _DELIMITED_LINK_RE.split(line) if p.strip()]
    if len(parts) < 3:
        return False
    avg_words = sum(len(p.split()) for p in parts) / len(parts)
    if avg_words <= 3.5 and not _SENTENCE_END_PUNCT_RE.search(line):
        return True
    # Pure nav bar even with trailing period on an abbreviation
    if len(parts) >= 4 and all(len(p.split()) <= 3 for p in parts):
        return True
    return False


def _is_boilerplate_line(line: str) -> bool:
    """Detects nav crumbs, repeated copyright footers, UI button labels, and link bars."""
    stripped = line.strip()
    if not stripped:
        return False

    # Never drop lines containing operative legal sentences with DPDP signals
    words = stripped.split()
    word_count = len(words)
    has_legal_signal = bool(_FOOTER_LEGAL_KEEP_RE.search(stripped))
    if word_count >= 12 and has_legal_signal:
        return False

    if _SKIP_LINK_RE.match(stripped):
        return True

    if has_legal_signal:
        # Preserve operative headings/labels carrying DPDP legal keywords
        # even if they look like breadcrumbs or single-word headings.
        return False

    if _NAV_CRUMB_RE.match(stripped) and not _SENTENCE_END_PUNCT_RE.search(stripped):
        return True

    if _COPYRIGHT_LINE_RE.match(stripped):
        return True

    # Normalized single-word or trivial UI button label (with optional punctuation/symbol)
    norm_label = re.sub(r"[^a-z0-9 ]+", "", stripped.lower()).strip()
    if norm_label in _UI_BUTTON_LABELS:
        return True

    # Single-word non-sentence token (e.g., button labels, icon names, bullets)
    if word_count == 1 and len(stripped) <= 28 and not stripped.endswith((".", ":")):
        if not re.match(r"^(?:section|rule|schedule|chapter)\b", stripped, re.I):
            return True

    if _is_short_link_list(stripped):
        return True

    return False


_CONTACT_LINE_RE = re.compile(
    r"(?:@|\[email\s+protected\]|\[at\]|\bhttps?://|\bwww\.|\+?\d[\d\s\-()]{7,}\d|\b[A-Z]{1,2}\d[A-Z\d]?\s+\d[A-Z]{2}\b|\b\d{6}\b)",
    re.I,
)
_CONTACT_HEADER_RE = re.compile(
    r"\b(?:contact\s+(?:us|information|details)|grievance\s+officer|data\s+protection\s+officer|dpo\b|nodal\s+officer|registered\s+office|mailing\s+address|postal\s+address)\b",
    re.I,
)


def _is_contact_protected(s: str) -> bool:
    return bool(_CONTACT_LINE_RE.search(s) or _CONTACT_HEADER_RE.search(s))


def clean_policy_prose(text: str) -> str:
    """Removes navigation crumbs, footer copyright boilerplate, button labels,
    and short link lists while keeping 100% of legal prose sentences verbatim.

    Every retained sentence preserves its exact original characters so verbatim
    `evidence_quote` substring checks against the raw policy continue to pass.
    """
    if not text or not isinstance(text, str):
        return ""

    raw_lines = text.splitlines()
    copyright_seen: set[str] = set()
    kept_lines: List[str] = []

    # First pass: drop obvious boilerplate and duplicate short non-legal lines
    non_legal_line_counts: Dict[str, int] = {}
    for line in raw_lines:
        s = line.strip()
        if s and len(s.split()) <= 8 and not _SENTENCE_END_PUNCT_RE.search(s):
            key = re.sub(r"\s+", " ", s.lower())
            non_legal_line_counts[key] = non_legal_line_counts.get(key, 0) + 1

    # Protect Grievance/DPO/address blocks (emails, postal codes, short address lines)
    n = len(raw_lines)
    in_contact_block = [False] * n
    contact_ttl = 0
    for idx, line in enumerate(raw_lines):
        s = line.strip()
        if not s:
            if contact_ttl > 0:
                in_contact_block[idx] = True
                contact_ttl -= 1
            continue
        if _CONTACT_HEADER_RE.search(s):
            contact_ttl = 8
            in_contact_block[idx] = True
        elif _CONTACT_LINE_RE.search(s):
            in_contact_block[idx] = True
            contact_ttl = max(contact_ttl, 3)
        elif contact_ttl > 0:
            in_contact_block[idx] = True
            contact_ttl -= 1

    # Detect short consecutive link-list runs (e.g., 3+ consecutive 1-3 word lines with no prose)
    def _is_bare_link_line(s: str, protected: bool = False) -> bool:
        if not s or protected:
            return False
        w = s.split()
        if len(w) > _SHORT_LABEL_MAX_WORDS or len(s) > 40:
            return False
        if s.endswith((".", ":", "?", "!")) or _FOOTER_LEGAL_KEEP_RE.search(s) or _is_contact_protected(s):
            return False
        return True

    in_link_run = [False] * n
    i = 0
    while i < n:
        if _is_bare_link_line(raw_lines[i].strip(), in_contact_block[i]):
            j = i
            while j < n and (not raw_lines[j].strip() or _is_bare_link_line(raw_lines[j].strip(), in_contact_block[j])):
                j += 1
            non_empty_count = sum(1 for k in range(i, j) if raw_lines[k].strip())
            if non_empty_count >= 3:
                for k in range(i, j):
                    if raw_lines[k].strip():
                        in_link_run[k] = True
            i = j
        else:
            i += 1

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped:
            # Collapse consecutive blank lines to a single paragraph break
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue

        if in_link_run[idx] and not in_contact_block[idx]:
            continue
        if _is_contact_protected(stripped):
            kept_lines.append(stripped)
            continue
        if in_contact_block[idx] and not _COPYRIGHT_LINE_RE.match(stripped):
            norm_lbl = re.sub(r"[^a-z0-9 ]+", "", stripped.lower()).strip()
            if norm_lbl not in _UI_BUTTON_LABELS and not _NAV_CRUMB_RE.match(stripped):
                kept_lines.append(stripped)
                continue

        # Always deduplicate repeated copyright lines (even if marginally longer)
        if _COPYRIGHT_LINE_RE.match(stripped):
            norm_cp = re.sub(r"\s+", " ", stripped.lower())
            if norm_cp in copyright_seen or not _FOOTER_LEGAL_KEEP_RE.search(stripped):
                copyright_seen.add(norm_cp)
                continue
            copyright_seen.add(norm_cp)

        if _is_boilerplate_line(stripped):
            continue

        # Drop repeated short chrome lines (nav/footer items appearing >= 3 times)
        if len(stripped.split()) <= 8 and not _SENTENCE_END_PUNCT_RE.search(stripped):
            key = re.sub(r"\s+", " ", stripped.lower())
            if non_legal_line_counts.get(key, 0) >= 3 and not _FOOTER_LEGAL_KEEP_RE.search(stripped):
                continue

        # Keep line verbatim (only outer line-break whitespace trimmed)
        kept_lines.append(stripped)

    while kept_lines and kept_lines[-1] == "":
        kept_lines.pop()

    return "\n".join(kept_lines)


# ─── 2. Semantic Statutory Bucket Router ──────────────────────────────────────

# Complete, disjoint partition of ALL 26 DPDP schema enums across 5 buckets.
# Bucket order matches canonical DPDP chapter audit order.
BUCKET_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "bucket_id": "notice_and_consent",
        "title": "Notice, Purpose Limitation & Consent Mechanics",
        "target_sections": ["Section 4", "Section 5", "Section 6", "Rule 3", "Rule 4", "Rule 5", "Rule 6", "Rule 7"],
        "target_violation_types": [
            "PURPOSE_LIMITATION_VIOLATION",
            "CONSENT_NOT_FREE_OR_SPECIFIC",
            "NOTICE_INADEQUATE",
            "CONSENT_MANAGER_OBSTRUCTION",
            "LANGUAGE_ACCESSIBILITY",
            "CONSENT_MECHANICS_VIOLATION",
        ],
        "keywords": (
            r"\bconsent(?:s|ed|ing)?\b",
            r"\bwithdraw(?:al|ing|n)?\b",
            r"\bopt[\s-]?(?:in|out)\b",
            r"\bpre[\s-]?tick(?:ed|ing)?\b",
            r"\bbundl(?:e|ed|ing)\b",
            r"\bimplied\b|\bdeemed\b|\bcontinued\s+use\b|\bcontinuing\s+to\s+browse\b",
            r"\bnotice\b|\bitemiz(?:e|ed)\b|\bpurpose(?:s)?\b",
            r"\bconsent\s+manager\b",
            r"\beighth\s+schedule\b|\blanguage(?:s)?\b|\bvernacular\b|\bhindi\b|\benglish\b",
            r"\bunconditional\b|\baffirmative\s+action\b|\bspecific\b|\binformed\b",
            r"\bcollect(?:s|ed|ing|ion)?\b",
            r"\buse\s+your\s+(?:personal\s+)?(?:data|information)\b",
            r"\bany\s+(?:other\s+)?purpose\b|\bsecondary\s+purpose\b",
            r"\bbiometric(?:s)?\b|\bfacial\s+recognition\b",
            r"\bcookie(?:s)?\b|\btracking\b|\bpreferences?\b",
        ),
    },
    {
        "bucket_id": "retention_and_erasure",
        "title": "Data Retention, Erasure, Logs & Accuracy",
        "target_sections": ["Section 8(3)", "Section 8(7)", "Section 12", "Rule 8"],
        "target_violation_types": [
            "DATA_RETENTION_LIMIT_EXCEEDED",
            "ERASURE_NOTICE_PERIOD_VIOLATION",
            "LOG_RETENTION_MANDATE_VIOLATION",
            "DATA_ACCURACY_COMPLETENESS_VIOLATION",
        ],
        "keywords": (
            r"\bretain(?:s|ed|ing)?\b|\bretention\b",
            r"\bindefinite(?:ly)?\b|\bforever\b|\bpermanent(?:ly)?\b",
            r"\beras(?:e|ed|ing|ure)\b|\bdelet(?:e|ed|ing|ion)\b|\bpurg(?:e|ed|ing)\b",
            r"\barchiv(?:e|es|ed|ing)\b|\bbackup(?:s)?\b",
            r"\binactive\s+account(?:s)?\b|\b48[\s-]?hour(?:s)?\b|\bforty[\s-]?eight\s+hour(?:s)?\b",
            r"\blog(?:s|ging)?\b|\btraffic\s+data\b|\bone\s+year\b|\b1\s+year\b|\b365\s+days\b",
            r"\b(?:access|audit|server|activity|security|system|session)\s+logs?\b|\blog\s+retention\b",
            r"\bcall\s+detail\s+records?\b|\bip\s+address(?:es)?\b|\btelemetry\b|\bmetadata\b",
            r"\b(?:90|30|7)\s+days?\b|\bpurge\s+logs?\b|\boverwrite\s+logs?\b",
            r"\bthree\s+years?\b|\b3\s+years?\b|\bthird\s+schedule\b",
            r"\baccount\s+(?:closure|termination|deletion|deactivation)\b",
            r"\baccura(?:cy|te)\b|\bcomplete(?:ness)?\b|\bconsisten(?:cy|t)\b|\bup[\s-]?to[\s-]?date\b",
            r"\bstorage\s+period\b|\bhow\s+long\b|\bkeep\s+your\b|\bstore\s+your\b",
            r"\bpmla\b|\brbi\b|\bsebi\b|\btax\b|\bstatutory\s+(?:period|obligation|requirement)\b",
        ),
    },
    {
        "bucket_id": "rights_and_grievance",
        "title": "Data Principal Rights, Grievance Redressal & Enforcement",
        "target_sections": ["Section 11", "Section 12", "Section 13", "Section 14", "Rule 14"],
        "target_violation_types": [
            "RIGHTS_IMPLEMENTATION_VIOLATION",
            "GRIEVANCE_REDRESSAL_INADEQUATE",
            "BOARD_COMPLIANCE_VIOLATION",
            "PENALTY_AVOIDANCE",
            "APPEAL_PROCESS_VIOLATION",
        ],
        "keywords": (
            r"\bgrievance(?:\s+officer|\s+redressal|\s+mechanism)?\b",
            r"\bdata\s+protection\s+officer\b|\bdpo\b|\bnodal\s+officer\b",
            r"\bcomplaint(?:s)?\b|\bredress(?:al)?\b|\bdispute(?:s)?\b|\bresolve\b",
            r"\bescalation\b|\bombudsman\b|\bprivacy\s+officer\b|\bgrievance\s+desk\b|\bcontact\s+officer\b",
            r"\b(?:lodge|submit)\s+a\s+complaint\b|\bdisregard(?:ed)?\b|\bignored\b|\bno\s+response\b",
            r"\byour\s+rights\b|\bdata\s+principal\s+rights\b",
            r"\baccess\b|\bcorrect(?:ion)?\b|\bupdate\b|\bportability\b|\bnominat(?:e|ion|ee)\b",
            r"\b90\s+days\b|\bninety\s+days\b|\bresponse\s+time\b|\btimeline\b",
            r"\bdata\s+protection\s+board\b|\bboard\s+inquir(?:y|ies)\b|\bregulator(?:y|s)?\b",
            r"\bappeal(?:s)?\b|\bwaiv(?:e|er)\b|\bliabilit(?:y|ies)\b|\bindemnif(?:y|ication)\b",
            r"\bpenalt(?:y|ies)\b|\bfine(?:s)?\b|\blimit(?:ation)?\s+of\s+liability\b",
            r"\bcontact\s+us\b|\bemail\b|\baddress\b|\bhow\s+to\s+exercise\b",
            r"\bfee(?:s)?\b|\bcharge(?:s)?\b|\bno\s+right\s+to\b",
        ),
    },
    {
        "bucket_id": "sharing_legitimate_and_xborder",
        "title": "Sharing, Legitimate Uses, Processors, Exemptions & Cross-Border Transfers",
        "target_sections": ["Section 3", "Section 7", "Section 8(2)", "Section 16", "Section 17", "Rule 15"],
        "target_violation_types": [
            "LEGITIMATE_USES_ABUSE",
            "PROCESSOR_ACCOUNTABILITY_VIOLATION",
            "CROSS_BORDER_TRANSFER_VIOLATION",
            "SDF_DATA_LOCALIZATION_VIOLATION",
            "SCOPE_APPLICATION_EVASION",
            "ILLEGAL_EXEMPTION_CLAIM",
        ],
        "keywords": (
            r"\blegitimate\s+(?:business\s+)?interest(?:s)?\b|\blegitimate\s+use(?:s)?\b",
            r"\bthird[\s-]?part(?:y|ies)\b|\bdata\s+processor(?:s)?\b|\bvendor(?:s)?\b|\bsub[\s-]?processor(?:s)?\b",
            r"\bpartner(?:s)?\b|\baffiliate(?:s)?\b|\badvertis(?:er|ers|ing|ement|ements)\b|\bbroker(?:s)?\b",
            r"\bshar(?:e|ed|ing)\b|\bdisclos(?:e|ed|ure)\b|\bsell\b|\bmonetiz(?:e|ation)\b",
            r"\bcross[\s-]?border\b|\binternational\s+transfer\b|\boutside\s+india\b",
            r"\boverseas\b|\bforeign\b|\brestricted\s+(?:countr|jurisdiction)\b|\bnon[\s-]?notified\b",
            r"\blocaliz(?:e|ation)\b|\bservers?\s+(?:in|outside)\s+india\b|\bdata\s+residency\b",
            r"\bcontract(?:s|ual)?\b|\bdpa\b|\bliability\s+for\s+third\b",
            r"\bexempt(?:ion|ed|ions)?\b|\bnot\s+subject\s+to\b|\bdoes\s+not\s+apply\b",
            r"\bexcluded\s+from\b|\bshall\s+not\s+apply\b|\bextra[\s-]?territorial\b|\bdpdp(?:\s+act)?\b",
            r"\bgoverning\s+law\b|\bjurisdiction\b|\bexclusive\s+jurisdiction\b|\barbitration\b",
            r"\bdelaware\b|\bcalifornia\b|\bnew\s+york\b|\btexas\b|\bflorida\b|\bsingapore\b|\bireland\b|\bengland\s+and\s+wales\b|\bunited\s+states\b",
            r"\bmarketing\b|\btargeted\s+ad(?:s|vertising)?\b|\bprofiling\b",
        ),
    },
    {
        "bucket_id": "security_breach_and_children",
        "title": "Security Safeguards, Breach Notification, Children & SDF Governance",
        "target_sections": ["Section 8(5)", "Section 8(6)", "Section 9", "Section 10", "Rule 6", "Rule 7", "Rule 10", "Rule 11", "Rule 12", "Rule 13"],
        "target_violation_types": [
            "SECURITY_SAFEGUARDS_MISSING",
            "BREACH_NOTIFICATION_FAILURE",
            "CHILD_CONSENT_VIOLATION",
            "SDF_OBLIGATIONS_MISSING",
            "ALGORITHMIC_PROFILING_SDF",
        ],
        "keywords": (
            r"\bsecur(?:e|ity)\b|\bsafeguard(?:s)?\b|\bencrypt(?:ed|ion|ing)?\b",
            r"\bobfuscat(?:e|ion)\b|\bmask(?:ed|ing)\b|\btokeniz(?:e|ation)\b|\bpseudonymiz(?:e|ation)\b",
            r"\baccess\s+control(?:s)?\b|\bvulnerabilit(?:y|ies)\b|\bunauthorized\s+access\b",
            r"\bbreach(?:es)?\b|\bincident(?:s)?\b|\bnotif(?:y|ication)\b|\b72[\s-]?hour(?:s)?\b|\bcompromise\b",
            r"\bchild(?:ren)?\b|\bminor(?:s)?\b|\bunder\s+(?:the\s+age\s+of\s+)?1[3-8]\b|\bparent(?:al|s)?\b|\bguardian(?:s)?\b",
            r"\bbehaviou?ral\s+monitoring\b|\bdirected\s+at\s+children\b|\bage\s+(?:gate|verification)\b",
            r"\bperson\s+with\s+disabilit(?:y|ies)\b|\blawful\s+guardian\b",
            r"\bsignificant\s+data\s+fiduciary\b|\bsdf\b|\bdpia\b|\bimpact\s+assessment\b",
            r"\bindependent\s+(?:data\s+)?audit(?:or)?\b|\balgorithm(?:ic|s)?\b|\bautomated\s+decision\b",
            r"\bprotect(?:ion|ing)?\s+(?:your\s+)?(?:personal\s+)?data\b|\bas\s+is\b|\bno\s+guarantee\b",
        ),
    },
)

_COMPILED_BUCKET_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    b["bucket_id"]: tuple(re.compile(pat, re.I) for pat in b["keywords"])
    for b in BUCKET_DEFINITIONS
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _split_into_paragraphs(text: str, max_unit_chars: int = 900) -> List[Tuple[int, str]]:
    """Splits text into (original_order_index, verbatim_unit) segments.

    Preserves every character inside each segment so verbatim quote matching
    against the source policy remains exact.
    """
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    if len(raw_blocks) <= 1 and "\n" in text:
        # Single-newline formatted policy
        raw_blocks = [b.strip() for b in text.splitlines() if b.strip()]

    units: List[Tuple[int, str]] = []
    idx = 0
    for block in raw_blocks:
        if len(block) <= max_unit_chars:
            units.append((idx, block))
            idx += 1
            continue
        # Split oversized block on sentence boundaries without dropping characters
        sentences = _SENTENCE_SPLIT_RE.split(block)
        buf: List[str] = []
        buf_len = 0
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            if buf and buf_len + 1 + len(s) > max_unit_chars:
                units.append((idx, " ".join(buf)))
                idx += 1
                buf = [s]
                buf_len = len(s)
            else:
                buf.append(s)
                buf_len += len(s) + (1 if len(buf) > 1 else 0)
        if buf:
            units.append((idx, " ".join(buf)))
            idx += 1
    return units


def _score_unit_for_bucket(unit_text: str, bucket_id: str) -> float:
    """Computes keyword hit + heading boost score for a text unit in a bucket."""
    patterns = _COMPILED_BUCKET_PATTERNS[bucket_id]
    hits = 0
    total_matches = 0
    for pat in patterns:
        matches = pat.findall(unit_text)
        if matches:
            hits += 1
            total_matches += min(len(matches), 3)
    if hits == 0:
        return 0.0
    # Slight boost for concise high-density legal clauses & headings
    length_norm = max(1.0, len(unit_text) / 400.0)
    density = (hits * 2.0 + total_matches * 0.5) / (length_norm ** 0.35)
    # Boost explicit section/rule citations
    if re.search(r"\b(?:section|sec\.?|rule)\s+\d+", unit_text, re.I):
        density += 1.0
    return density


def route_policy_buckets(
    text: str,
    max_chars_per_bucket: int = 2800,
    max_buckets: int = 5,
) -> List[Dict[str, Any]]:
    """Routes a privacy policy into up to 5 focused DPDP statutory audit buckets.

    Each returned bucket dict contains:
      - bucket_id: str
      - title: str
      - target_sections: list[str]
      - target_violation_types: list[str] (exact subset of the 26 DPDP enums)
      - text: str (verbatim highest-signal paragraphs, <= max_chars_per_bucket)
      - chars: int
      - coverage_pct_of_policy: float
    """
    if max_buckets <= 0:
        return []

    cleaned = clean_policy_prose(text or "")
    total_chars = len(cleaned)
    units = _split_into_paragraphs(cleaned, max_unit_chars=min(900, max(300, max_chars_per_bucket // 2)))

    buckets: List[Dict[str, Any]] = []
    bucket_scores_total: List[Tuple[float, int, Dict[str, Any]]] = []

    for order_idx, bdef in enumerate(BUCKET_DEFINITIONS):
        bid = bdef["bucket_id"]
        if total_chars == 0:
            bucket_dict = {
                "bucket_id": bid,
                "title": bdef["title"],
                "target_sections": list(bdef["target_sections"]),
                "target_violation_types": list(bdef["target_violation_types"]),
                "text": "",
                "chars": 0,
                "coverage_pct_of_policy": 0.0,
            }
            bucket_scores_total.append((0.0, order_idx, bucket_dict))
            continue

        # Short policies fit completely inside every bucket (zero lost context)
        if total_chars <= max_chars_per_bucket:
            selected_text = cleaned
            signal_sum = sum(_score_unit_for_bucket(u, bid) for _, u in units)
        else:
            scored: List[Tuple[float, int, str]] = []
            for u_idx, u_text in units:
                sc = _score_unit_for_bucket(u_text, bid)
                if sc > 0.0:
                    scored.append((sc, u_idx, u_text))

            # Pick highest-signal paragraphs first, respecting budget
            scored.sort(key=lambda item: (-item[0], item[1]))
            chosen: List[Tuple[int, str]] = []
            used_chars = 0
            signal_sum = 0.0

            for sc, u_idx, u_text in scored:
                sep = 2 if chosen else 0
                if used_chars + sep + len(u_text) <= max_chars_per_bucket:
                    chosen.append((u_idx, u_text))
                    used_chars += sep + len(u_text)
                    signal_sum += sc
                elif not chosen:
                    # Guarantee at least a word-boundary-trimmed slice of the top hit
                    cut = u_text[:max_chars_per_bucket].rfind(" ")
                    snippet = (u_text[:cut] if cut > max_chars_per_bucket // 2 else u_text[:max_chars_per_bucket]).strip()
                    if snippet:
                        chosen.append((u_idx, snippet))
                        used_chars = len(snippet)
                        signal_sum += sc
                    break

            # Fallback for sparse policies where no keyword fired for this bucket:
            # include the leading operative paragraphs so the bucket is never blindly blank.
            if not chosen:
                for u_idx, u_text in units:
                    sep = 2 if chosen else 0
                    if used_chars + sep + len(u_text) <= max_chars_per_bucket:
                        chosen.append((u_idx, u_text))
                        used_chars += sep + len(u_text)
                    else:
                        if not chosen:
                            cut = u_text[:max_chars_per_bucket].rfind(" ")
                            snippet = (u_text[:cut] if cut > max_chars_per_bucket // 2 else u_text[:max_chars_per_bucket]).strip()
                            if snippet:
                                chosen.append((u_idx, snippet))
                        break

            # Restore original document order so pronoun/clause context reads naturally
            chosen.sort(key=lambda item: item[0])
            selected_text = "\n\n".join(u_text for _, u_text in chosen)

        cov_pct = round(min(100.0, (len(selected_text) / total_chars) * 100.0), 2) if total_chars > 0 else 0.0
        bucket_dict = {
            "bucket_id": bid,
            "title": bdef["title"],
            "target_sections": list(bdef["target_sections"]),
            "target_violation_types": list(bdef["target_violation_types"]),
            "text": selected_text,
            "chars": len(selected_text),
            "coverage_pct_of_policy": cov_pct,
        }
        bucket_scores_total.append((signal_sum, order_idx, bucket_dict))

    if max_buckets < len(bucket_scores_total):
        # Select highest-signal buckets, then restore canonical order
        top = sorted(bucket_scores_total, key=lambda x: (-x[0], x[1]))[:max_buckets]
        top.sort(key=lambda x: x[1])
        buckets = [item[2] for item in top]
    else:
        buckets = [item[2] for item in bucket_scores_total]

    return buckets


# ─── 3. Compact Statutory Context Injector & Prompt Builder ──────────────────

_FALLBACK_BUCKET_STATUTES: Dict[str, List[str]] = {
    "notice_and_consent": [
        "Sec 4: Personal data may be processed only for a lawful purpose with consent or legitimate use.",
        "Sec 5 & Rule 3: Consent requests require a clear, itemized notice listing data categories and purposes, available in English or Eighth Schedule languages.",
        "Sec 6(1): Consent must be free, specific, informed, unconditional, and unambiguous via clear affirmative action (no implied/browsing consent).",
        "Sec 6(4)-(6): Withdrawal of consent must be as easy as giving it; processing must cease upon withdrawal unless required by law.",
        "Sec 6(7)-(9) & Rule 4: Data Principals may manage consent through a registered Consent Manager.",
    ],
    "retention_and_erasure": [
        "Sec 8(3): Ensure personal data used for decisions or disclosed to others is accurate, complete, and consistent.",
        "Sec 8(7): Erase personal data upon consent withdrawal or once the specified purpose is no longer served, unless retention is mandated by law.",
        "Rule 8(1)-(2): Class-based erasure timelines (Third Schedule) apply, with at least 48 hours' advance notice before erasure.",
        "Rule 8(3): Retain personal data, traffic data, and access logs for at least 1 year for security/compliance purposes unless law requires longer.",
        "Sec 12: Honour Data Principal rights to correction, completion, updating, and erasure.",
    ],
    "rights_and_grievance": [
        "Sec 11: Right to access a summary of personal data processed, processing activities, and identities of fiduciaries/processors with whom data is shared.",
        "Sec 12: Right to correction and erasure of personal data.",
        "Sec 13 & Rule 14(3): Provide a readily available, effective grievance redressal mechanism (respond within prescribed period, up to 90 days).",
        "Sec 14 & Rule 14(4): Right to nominate another individual to exercise rights upon death or incapacity.",
        "Sec 27-29 & Sec 33: Data Fiduciaries must cooperate with Data Protection Board inquiries; statutory appeal rights and liability/penalties cannot be waived.",
    ],
    "sharing_legitimate_and_xborder": [
        "Sec 3: Applies extraterritorially to digital personal data processing connected with offering goods/services to Data Principals in India.",
        "Sec 7: Legitimate uses are strictly enumerated statutory grounds—there is NO GDPR-style 'legitimate interest' basis for ads, marketing, or profiling.",
        "Sec 8(2): Data Fiduciaries may engage Data Processors only under a valid contract and remain accountable for compliance.",
        "Sec 16 & Rule 15: Cross-border transfers are prohibited to jurisdictions restricted/notified by the Central Government (negative-list model).",
        "Sec 17: Exemptions apply only to strictly listed statutory/legal/State grounds; unauthorized exemption claims are invalid.",
    ],
    "security_breach_and_children": [
        "Sec 8(5) & Rule 6: Implement reasonable security safeguards (encryption/masking/tokenization, access controls, logging, continuity, processor contracts).",
        "Sec 8(6) & Rule 7: Notify affected Data Principals without delay and report breaches to the Data Protection Board (detailed report within 72 hours).",
        "Sec 9 & Rules 10-12: Verifiable parental/guardian consent required for children (<18); tracking, behavioural monitoring, and targeted ads at children are prohibited.",
        "Sec 10 & Rule 13: Significant Data Fiduciaries (SDFs) only—must appoint India-based DPO, independent auditor, conduct annual DPIA, and mitigate algorithmic risks.",
    ],
}

# Maps dpdp_act_tree.json key prefixes to bucket IDs
_TREE_PREFIX_TO_BUCKET: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^DPDP Act Sec (?:4|5|6)(?=$|\s|\()|^DPDP Act Rule (?:3|4|5)(?=$|\s|\()", re.I), "notice_and_consent"),
    (re.compile(r"^DPDP Act Sec 8\((?:3|7|8)\)(?=$|\s|\()|^DPDP Act Rule 8(?=$|\s|\()|^THIRD SCHEDULE Rule 8(?=$|\s|\()", re.I), "retention_and_erasure"),
    (re.compile(r"^DPDP Act Sec (?:8\(9\)|8\(10\)|11|12|13|14)(?=$|\s|\()|^DPDP Act Rule (?:9|14)(?=$|\s|\()", re.I), "rights_and_grievance"),
    (re.compile(r"^DPDP Act Sec (?:3|7|8\(1\)|8\(2\)|16|17)(?=$|\s|\()|^DPDP Act Rule (?:13\(4\)|15|16)(?=$|\s|\()", re.I), "sharing_legitimate_and_xborder"),
    (re.compile(r"^DPDP Act Sec (?:8\(4\)|8\(5\)|8\(6\)|9|10)(?=$|\s|\()|^DPDP Act Rule (?:6|7|10|11|12|13\(1\)|13\(3\))(?=$|\s|\()", re.I), "security_breach_and_children"),
)

_MAX_STATUTES_PER_BUCKET = 12
_MAX_EXCERPT_CHARS = 220


def _statute_sort_key(key: str) -> Tuple[int, int, int, int, str]:
    """Natural statutory sort: Act Secs before Rules, numeric order, core before (Part N)."""
    is_part = 1 if "(Part " in key else 0
    m = re.search(r"\b(Sec|Rule)\s+(\d+)(?:\((\d+)\))?", key, re.I)
    if m:
        kind_rank = 0 if m.group(1).lower() == "sec" else 1
        main_num = int(m.group(2))
        sub_num = int(m.group(3)) if m.group(3) else 0
        return (is_part, kind_rank, main_num, sub_num, key)
    return (is_part, 2, 999, 0, key)


def _compact_excerpt(key: str, desc: str) -> str:
    """Shortens a dpdp_act_tree.json entry to a crisp statutory rule line."""
    clean_key = re.sub(r"^DPDP Act\s+", "", key).strip()
    clean_key = re.sub(r"\s*\(Part\s+\d+\)\s*$", "", clean_key).strip()
    text = re.sub(r"\s+", " ", str(desc or "")).strip()
    text = re.sub(r"^The interceptor should\s+", "Must ", text, flags=re.I)
    if len(text) > _MAX_EXCERPT_CHARS:
        cut = text[:_MAX_EXCERPT_CHARS].rfind(" ")
        text = (text[:cut] if cut > _MAX_EXCERPT_CHARS // 2 else text[:_MAX_EXCERPT_CHARS]).rstrip(" ,;") + "."
    return f"{clean_key}: {text}"


def load_dpdp_bucket_statutes(tree_path: Optional[Union[str, Path]] = None) -> Dict[str, List[str]]:
    """Loads concise statutory excerpts per bucket from dpdp_act_tree.json.

    Falls back cleanly to compact built-in DPDP Act §§3–17 & Rules 3–15
    summaries if the JSON tree file is absent or unreadable.
    """
    candidates: List[Path] = []
    if tree_path is not None:
        candidates.append(Path(tree_path))
    else:
        candidates.extend(_DEFAULT_TREE_PATHS)

    tree_data: Optional[Dict[str, Any]] = None
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded:
                    tree_data = loaded
                    break
            except (OSError, json.JSONDecodeError, ValueError):
                continue

    if tree_data is None:
        return {bid: list(lines) for bid, lines in _FALLBACK_BUCKET_STATUTES.items()}

    grouped: Dict[str, List[str]] = {
        b["bucket_id"]: list(_FALLBACK_BUCKET_STATUTES.get(b["bucket_id"], []))
        for b in BUCKET_DEFINITIONS
    }
    seen_per_bucket: Dict[str, set[str]] = {
        bid: {re.sub(r"[^a-z0-9]", "", ln.lower())[:60] for ln in lines}
        for bid, lines in grouped.items()
    }

    # Always preserve authoritative core Act/Rule summaries above, then supplement
    # with naturally ordered tree entries (Act Sections before Rules, numeric order)
    # so core provisions (e.g. Sec 5, 6, 7, 8, 9, 13, Rule 6, Rule 7) are never starved.
    ordered_keys = sorted(tree_data.keys(), key=_statute_sort_key)
    for key in ordered_keys:
        entry = tree_data.get(key)
        if not isinstance(entry, dict):
            continue
        desc = entry.get("description", "")
        if not desc:
            continue
        for pat, bid in _TREE_PREFIX_TO_BUCKET:
            if pat.search(key):
                if len(grouped[bid]) >= _MAX_STATUTES_PER_BUCKET:
                    break
                line = _compact_excerpt(key, desc)
                norm_line = re.sub(r"[^a-z0-9]", "", line.lower())[:60]
                if norm_line not in seen_per_bucket[bid]:
                    seen_per_bucket[bid].add(norm_line)
                    grouped[bid].append(line)
                break

    return grouped


_ENUM_CRITERIA: Dict[str, str] = {
    "PURPOSE_LIMITATION_VIOLATION": "Sec 4 — vague/unbounded/unrelated secondary processing beyond stated lawful purpose",
    "CONSENT_NOT_FREE_OR_SPECIFIC": "Sec 6(1) — bundled, coerced, pre-ticked, implied-by-browsing, or forced consent",
    "CONSENT_MECHANICS_VIOLATION": "Sec 6(4)-(6) — makes consent withdrawal harder than granting it, penalizes, or refuses withdrawal",
    "CONSENT_MANAGER_OBSTRUCTION": "Sec 6(7)-(9) / Rule 4 — blocks or refuses requests routed through registered Consent Managers",
    "NOTICE_INADEQUATE": "Sec 5 / Rule 3 — processes data without clear itemized notice of data categories and purposes",
    "LANGUAGE_ACCESSIBILITY": "Sec 5(3) / Rule 3 — refuses notice availability in English or Eighth Schedule languages",
    "DATA_RETENTION_LIMIT_EXCEEDED": "Sec 8(7) / Rule 8 — indefinite/permanent retention or refusal to erase after purpose ends (respect PMLA/RBI/SEBI/tax mandates)",
    "ERASURE_NOTICE_PERIOD_VIOLATION": "Rule 8(2) — deletes inactive accounts without required 48-hour advance notice",
    "LOG_RETENTION_MANDATE_VIOLATION": "Rule 8(3) — deletes required logs/traffic data before the 1-year statutory retention floor",
    "DATA_ACCURACY_COMPLETENESS_VIOLATION": "Sec 8(3) — disclaims accuracy/completeness obligations for data used in decisions or disclosures",
    "RIGHTS_IMPLEMENTATION_VIOLATION": "Sec 11-12 / Rule 14 — blocks or imposes unreasonable barriers on access, correction, erasure, or nomination rights",
    "GRIEVANCE_REDRESSAL_INADEQUATE": "Sec 13 / Rule 9 — denies Grievance Officer/contact mechanism or ignores complaints",
    "BOARD_COMPLIANCE_VIOLATION": "Sec 27-28 / Sec 33 — refuses to cooperate with Data Protection Board inquiries or directions",
    "PENALTY_AVOIDANCE": "Sec 33 / Sec 14 — shifts fiduciary statutory liability/penalties onto users or waives obligations",
    "APPEAL_PROCESS_VIOLATION": "Sec 29 — waives or blocks statutory appeal rights against Board orders",
    "LEGITIMATE_USES_ABUSE": "Sec 7 — invokes GDPR 'legitimate interest' or misuses statutory legitimate uses for ads/marketing/profiling",
    "PROCESSOR_ACCOUNTABILITY_VIOLATION": "Sec 8(2) — disclaims liability or valid contract safeguards for third-party Data Processors",
    "CROSS_BORDER_TRANSFER_VIOLATION": "Sec 16 / Rule 15 — transfers data to restricted/non-notified jurisdictions or indefinitely to foreign brokers",
    "SDF_DATA_LOCALIZATION_VIOLATION": "Sec 10(2) / Rule 13(4) — ONLY if policy indicates SDF status: violates India data-localization orders",
    "SCOPE_APPLICATION_EVASION": "Sec 3 — disclaims DPDP applicability despite serving India or claims exclusive foreign governing law",
    "ILLEGAL_EXEMPTION_CLAIM": "Sec 17 — claims an unauthorized statutory exemption without legal basis",
    "SECURITY_SAFEGUARDS_MISSING": "Sec 8(5) / Rule 6 — disclaims or refuses reasonable technical/organizational security safeguards",
    "BREACH_NOTIFICATION_FAILURE": "Sec 8(6) / Rule 7 — refuses or delays mandatory breach notice to Board (72h) and affected users",
    "CHILD_CONSENT_VIOLATION": "Sec 9 / Rules 10-12 — tracks, monitors, targets, or collects data from children (<18) without verifiable parental consent",
    "SDF_OBLIGATIONS_MISSING": "Sec 10 / Rule 13 — ONLY if policy indicates SDF status: disclaims India DPO, audit, or DPIA duties",
    "ALGORITHMIC_PROFILING_SDF": "Sec 10(2) / Rule 13 — ONLY if policy indicates SDF status: opaque/unassessed algorithmic profiling posing harm",
}


def build_focused_bucket_prompt(
    domain: str,
    bucket: Dict[str, Any],
    statutes_map: Optional[Dict[str, List[str]]] = None,
) -> str:
    """Builds a compact Qwen2.5 ChatML prompt focused on ONE statutory bucket.

    Asks the frozen 7B model to check ONLY that bucket's targeted violation
    types, grounded in `<statutory_rules>`, and ending with the exact 4-key
    JSON contract (`global_legal_reasoning`, `violations`, `dpdp_trust_score`,
    `subtlety_score` — strictly `"violations": [...]`, never `"violation_details"`).
    """
    bid = str(bucket.get("bucket_id") or "")
    title = str(bucket.get("title") or bid or "DPDP Statutory Audit")
    target_enums = [str(e) for e in bucket.get("target_violation_types", []) if e in VALID_VIOLATION_ENUMS]
    policy_slice = str(bucket.get("text") or "").strip()

    if statutes_map is None:
        statutes_map = _FALLBACK_BUCKET_STATUTES
    statute_lines = statutes_map.get(bid) or _FALLBACK_BUCKET_STATUTES.get(bid) or []
    rules_block = "\n".join(f"- {line}" for line in statute_lines)

    enum_block = "\n".join(
        f"- {enum_name}: {_ENUM_CRITERIA.get(enum_name, enum_name)}"
        for enum_name in target_enums
    )

    sys_msg = (
        "You are an expert Indian DPDP Act 2023 forensic legal auditor. "
        "Audit ONLY the targeted violation types below against the attached <statutory_rules> "
        "and the provided privacy policy excerpt.\n"
        "RULES:\n"
        "1. Flag ONLY active, affirmative claims printed in the policy text (`omission_check`: false). "
        "Do NOT complain about silence or missing statements.\n"
        "2. Copy every `evidence_quote` verbatim (exact substring, >= 12 alphanumeric chars) from the policy excerpt.\n"
        "3. Cite ONLY Indian DPDP Act 2023 (Sections 1-44) or DPDP Rules 2025 (Rules 1-23). "
        "Never cite GDPR, CCPA, HIPAA, or COPPA.\n"
        "4. Use ONLY the exact target `violation_type` enums listed for this bucket.\n"
        "5. Output ONLY a single valid JSON object with EXACTLY these 4 top-level keys "
        "(strictly use \"violations\": [...], never \"violation_details\" or flat root keys; no markdown):\n"
        '{"global_legal_reasoning": "...", "violations": [{"violation_type": "...", "statute_reference": "Section X", "evidence_quote": "...", "omission_check": false, "step_1_active_claim_analysis": "...", "step_2_statute_match": "...", "step_3_semantic_justification": "...", "network_action": "WARN_USER_ONLY", "offending_entities": []}], "dpdp_trust_score": 100, "subtlety_score": 0}'
    )

    user_msg = (
        f"Domain: {domain or 'unknown'}\n"
        f"Audit Bucket: {title} ({bid})\n\n"
        f"<statutory_rules>\n{rules_block}\n</statutory_rules>\n\n"
        f"TARGET VIOLATION TYPES (check ONLY these {len(target_enums)} enums):\n{enum_block}\n\n"
        f"Valid `network_action` enums: BLOCK_THIRD_PARTY, STRIP_TELEMETRY_HEADER, "
        f"SPOOF_HARDWARE_API, INJECT_GPC_SIGNAL, WARN_USER_ONLY.\n\n"
        f"## Policy Excerpt\n{policy_slice}\n\n"
        "Return ONLY valid JSON with top-level keys "
        "\"global_legal_reasoning\", \"violations\", \"dpdp_trust_score\", \"subtlety_score\" "
        "(use \"violations\": [], never \"violation_details\" or flat keys)."
    )

    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ─── 4. Strict Verbatim Evidence Verifier & Cross-Layer Merger ────────────────

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_MIN_QUOTE_NORM_LEN = 12

# Rejects fabricated silence/absence quotes emitted by unadapted SLMs
_FIRST_PERSON_ADMISSION_RE = re.compile(
    r"\b(?:we|our\s+(?:company|platform|app|service|policy|notice)|the\s+company)\s+"
    r"(?:omit|omits|make(?:s)?\s+no\s+mention|do(?:es)?\s+not\s+(?:specify|mention|state|provide|disclose|include|contain|address|explain|detail|offer|have|outline)|"
    r"fail(?:s)?\s+to\s+(?:mention|specify|state|provide|disclose|include|address|outline)|"
    r"lack(?:s)?\s+(?:any\s+)?(?:mention|reference|details?|disclosure|statement)|"
    r"have\s+no\s+(?:mention|reference|provision|disclosure|details?))\b",
    re.I,
)
_SILENCE_QUOTE_RE = re.compile(
    r"(?:"
    r"\bno\s+mention\s+of\b"
    r"|\bdoes\s+not\s+(?:specify|mention|state|provide|disclose|include|contain|address|explain|detail|offer|have|outline)\b"
    r"|\bdoesn'?t\s+(?:specify|mention|state|provide|disclose|include|contain|address|explain|detail|offer|have|outline)\b"
    r"|\bnot\s+(?:mentioned|specified|stated|provided|disclosed|included|addressed|found|present)\s+in\s+(?:the|this)\s+(?:policy|text|excerpt|document|notice)\b"
    r"|\bfails?\s+to\s+(?:mention|specify|state|provide|disclose|include|address|outline)\b"
    r"|\bomits?\s+(?:any|all|the|details|information|mention|notice|safeguards?)\b"
    r"|\bsilent\s+(?:on|about|regarding)\b"
    r"|\babsent\s+from\s+(?:the|this)\s+(?:policy|text|excerpt|document)\b"
    r"|\bnothing\s+(?:is\s+)?(?:stated|mentioned|specified|disclosed)\s+(?:about|regarding)\b"
    r"|\blacks?\s+(?:any\s+)?(?:mention|reference|details?|disclosure|statement)\s+(?:of|regarding|about)\b"
    r"|\bno\s+(?:evidence|indication|reference|disclosure|provision|details?)\s+(?:of|regarding|about)\b"
    r"|\bpolicy\s+(?:is\s+silent|makes\s+no\s+mention|lacks\s+any)\b"
    r"|\bnot\s+explicitly\s+(?:mentioned|stated|specified|disclosed)\b"
    r")",
    re.I,
)

# Foreign-law bleed detectors (applied to SLM-sourced findings)
_FOREIGN_STATUTE_REF_RE = re.compile(
    r"\b(?:gdpr|uk[\s-]+gdpr|ccpa|cpra|hipaa|coppa|lgpd|pipeda|caloppa|eprivacy|ferpa|glba|article\s+\d+|art\.?\s*\d+)\b",
    re.I,
)
_FOREIGN_CLAIM_TEXT_RE = re.compile(
    r"(?<!unlike\s)(?<!not\s)(?:\b(?:violat(?:es|ing|ion\s+of)|under|pursuant\s+to|breach(?:es|ing)?|non[\s-]?compliant\s+with)\s+(?:the\s+)?(?:gdpr(?:\s+art(?:icle)?\.?\s*\d+)?|ccpa|cpra|hipaa|coppa|art(?:icle)?\.?\s*(?:17|22|6|7|13|14|32|33)\b))",
    re.I,
)
_FOREIGN_EXPLICIT_ART_RE = re.compile(
    r"\b(?:gdpr\s+art(?:icle)?\.?\s*\d+|ccpa\b|cpra\b|hipaa\b|coppa\b)\b",
    re.I,
)
_HARD_FOREIGN_CLAIM_VERB_RE = re.compile(
    r"^(?:violat|breach|non[\s-]?compliant)",
    re.I,
)
_CONTRAST_PREFIX_RE = re.compile(
    r"\b(?:unlike|whereas|compared\s+to|in\s+contrast\s+to|as\s+opposed\s+to|not\s+(?:applicable|governed|covered)(?:\s+(?:under|by|to))?|not\s+a|no)\s+(?:the\s+)?$",
    re.I,
)
_CONTRAST_SUFFIX_RE = re.compile(
    r"^(?:[^.;!?,]{0,40})?"
    r"(?:,\s*(?:which\s+(?:is|are)|though|although|but|however|yet)\s+(?:(?:this|it|that)\s+(?:is|are)\s+)?|,\s*|\s+(?:is|are)\s+)"
    r"(?:not\s+(?:allowed|permitted|applicable|valid|relevant|recogni[sz]ed|available|binding|enforceable|a\s+valid\s+basis|a\s+basis|part\s+of)"
    r"|inapplicable|irrelevant|invalid|unrecogni[sz]ed)\b"
    r"[^.;!?]{0,30}\b(?:under|to|in|for|by|of)\s+(?:the\s+)?(?:indian\s+)?dpdp\b",
    re.I,
)

# Multi-span verbatim quote matching thresholds (Bug 7)
_MULTISPAN_SPLIT_RE = re.compile(r"\[\s*(?:\.{3}|…)\s*\]|\.{3}|…")
_MIN_MULTISPAN_SEGMENTS = 2
_MAX_MULTISPAN_SEGMENTS = 4
_MIN_MULTISPAN_SEG_NORM_LEN = 15
_MIN_MULTISPAN_TOTAL_NORM_LEN = 30

# DPDP Act Sections 1–44 and DPDP Rules 1–23 validator (Bugs 1 & 6)
_DPDP_RULES_TITLE_RE = re.compile(
    r"\b(?:dpdp|digital\s+personal\s+data\s+protection)\s+rules?,?\s+20\d{2}\b",
    re.I,
)
_STATUTE_LIST_TAIL = (
    r"((?:\s*\([0-9a-zA-Z]+\))*"
    r"(?:(?:\s*,\s*(?:(?:and|&)\s+)?|\s*[-–—&]\s*|\s+and\s+)"
    r"(?:\([0-9a-zA-Z]+\)(?:\s*\([0-9a-zA-Z]+\))*|\d+(?:\s*\([0-9a-zA-Z]+\))*))*)"
)
_SECTION_REF_RE = re.compile(
    r"(?:\bsections?\b|\bsecs?\.(?!\w)|\bsecs?(?!\w)|§§?)\s*(\d+)" + _STATUTE_LIST_TAIL,
    re.I,
)
_RULE_REF_RE = re.compile(
    r"\brules?\b\s*(\d+)" + _STATUTE_LIST_TAIL,
    re.I,
)
_RANGE_END_NUM_RE = re.compile(r"(?:[-–—,&]|\band\b)\s*(\d+)", re.I)


def _norm_text(value: Any) -> str:
    """Lowercase alphanumeric normalization for robust verbatim substring checks."""
    return _NON_ALNUM_RE.sub("", str(value or "").lower())


def _extract_statute_numbers(pattern: re.Pattern[str], ref: str) -> List[int]:
    """Extracts start and all range-endpoint integers from section/rule citations."""
    nums: List[int] = []
    for m in pattern.finditer(ref):
        nums.append(int(m.group(1)))
        tail = m.group(2) or ""
        for end_num in _RANGE_END_NUM_RE.findall(tail):
            nums.append(int(end_num))
    return nums


def is_valid_dpdp_statute_reference(statute_reference: str) -> bool:
    """Validates that every cited Section is in 1–44 and every Rule is in 1–23.

    Supports singular/plural (`Section`/`Sections`, `Rule`/`Rules`), `Sec.`/`Secs.`,
    `§`/`§§` symbols, subsection ranges (`Sec. 6(4)-(6)`), and full numeric ranges
    across `-`, `–`, and `—` (`Rules 10-12`, `§§ 11–14`), while rejecting any
    out-of-range endpoint and any embedded foreign statute reference.
    """
    ref = str(statute_reference or "").strip()
    if not ref:
        return False
    if _FOREIGN_STATUTE_REF_RE.search(ref):
        return False

    ref_for_rules = _DPDP_RULES_TITLE_RE.sub("", ref)
    sec_matches = _extract_statute_numbers(_SECTION_REF_RE, ref)
    rule_matches = _extract_statute_numbers(_RULE_REF_RE, ref_for_rules)

    if not sec_matches and not rule_matches:
        return False

    if any(s < 1 or s > 44 for s in sec_matches):
        return False
    if any(r < 1 or r > 23 for r in rule_matches):
        return False
    return True


def _is_contrasted_foreign_mention(text: str, start: int, end: int, allow_suffix: bool = True) -> bool:
    """True when a foreign-law mention is explicitly contrasted or rejected under DPDP."""
    prefix = text[max(0, start - 36):start]
    if _CONTRAST_PREFIX_RE.search(prefix):
        return True
    if allow_suffix:
        suffix = text[end:end + 140]
        if _CONTRAST_SUFFIX_RE.search(suffix):
            return True
    return False


def _has_foreign_law_bleed(violation: Dict[str, Any]) -> bool:
    """Detects GDPR/CCPA/HIPAA/COPPA statute bleed in SLM-generated findings."""
    statute = str(violation.get("statute_reference") or "")
    if _FOREIGN_STATUTE_REF_RE.search(statute):
        return True

    for field in ("step_2_statute_match", "step_3_semantic_justification"):
        text = str(violation.get(field) or "")
        if not text:
            continue
        for m in _FOREIGN_CLAIM_TEXT_RE.finditer(text):
            is_hard_claim = bool(_HARD_FOREIGN_CLAIM_VERB_RE.match(m.group(0)))
            if not _is_contrasted_foreign_mention(text, m.start(), m.end(), allow_suffix=not is_hard_claim):
                return True
        # Catch direct mentions like "GDPR Art. 17 requires..." unless contrasted or rejected under DPDP
        for m in _FOREIGN_EXPLICIT_ART_RE.finditer(text):
            if not _is_contrasted_foreign_mention(text, m.start(), m.end(), allow_suffix=True):
                return True
    return False


def _quote_matches_policy(quote: str, policy_norm: str) -> Optional[str]:
    """Checks whether `quote` is grounded in `policy_norm`.

    Returns:
      - `"exact"`: contiguous normalized substring (`len >= _MIN_QUOTE_NORM_LEN`).
      - `"ordered_multispan"`: 2–4 segments split on `...`, `…`, or `[...]`,
        each `>= 15` normalized chars, combined `>= 30` chars, appearing in
        strictly non-decreasing non-overlapping order inside `policy_norm`.
      - `None`: quote is not grounded.
    """
    quote_norm = _norm_text(quote)
    if not policy_norm or len(quote_norm) < _MIN_QUOTE_NORM_LEN:
        return None
    if quote_norm in policy_norm:
        return "exact"

    raw_segments = _MULTISPAN_SPLIT_RE.split(str(quote or ""))
    seg_norms = [sn for seg in raw_segments if (sn := _norm_text(seg))]
    if not (_MIN_MULTISPAN_SEGMENTS <= len(seg_norms) <= _MAX_MULTISPAN_SEGMENTS):
        return None
    if any(len(sn) < _MIN_MULTISPAN_SEG_NORM_LEN for sn in seg_norms):
        return None
    if sum(len(sn) for sn in seg_norms) < _MIN_MULTISPAN_TOTAL_NORM_LEN:
        return None

    cursor = 0
    for sn in seg_norms:
        found_idx = policy_norm.find(sn, cursor)
        if found_idx == -1:
            return None
        cursor = found_idx + len(sn)
    return "ordered_multispan"


def _is_fabricated_silence_quote(quote: str, policy_norm: str = "") -> bool:
    """Returns True if the quote reads like a fabricated omission complaint.

    Any sentence that appears verbatim as an exact contiguous substring inside
    `policy_norm` (e.g., first-person admissions like "We make no mention..." or
    conditional policy clauses like "...who does not provide a valid power of
    attorney...") is treated as genuine policy text rather than a fabricated
    silence complaint.
    """
    q = str(quote or "").strip()
    if not q:
        return True
    if not _SILENCE_QUOTE_RE.search(q):
        return False
    if policy_norm:
        q_norm = _norm_text(q)
        if len(q_norm) >= _MIN_QUOTE_NORM_LEN and q_norm in policy_norm:
            return False
    return True


def _infer_layer_source(report: Dict[str, Any]) -> str:
    """Determines normalized provenance label for a layer report dict."""
    raw = str(report.get("source") or report.get("layer") or "slm").strip().lower()
    if raw in ("scl", "scl_regex", "regex"):
        return "scl_regex"
    if raw in ("statutory", "statutory_engine", "deterministic", "rules_engine"):
        return "statutory_engine"
    return raw or "slm"


def _compute_trust_score(violations: Sequence[Dict[str, Any]]) -> int:
    """Computes honest discrete DPDP trust score (15/12/10/8 deductions, floor 5)."""
    if not violations:
        return 100
    deduction = sum(
        SEVERITY_DEDUCTIONS.get(str(v.get("violation_type") or ""), _DEFAULT_DEDUCTION)
        for v in violations
    )
    return max(5, 100 - deduction)


def _normalize_layer_inputs(layer_reports: Union[Sequence[Dict[str, Any]], Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Accepts either a list of layer report dicts or a mapping {source: report}."""
    if isinstance(layer_reports, dict):
        # Single report dict vs {source_name: report_dict}
        if "violations" in layer_reports and not all(isinstance(v, dict) for v in layer_reports.values()):
            return [layer_reports]
        normalized: List[Dict[str, Any]] = []
        for source_name, rep in layer_reports.items():
            if isinstance(rep, dict):
                copy = dict(rep)
                copy.setdefault("source", source_name)
                normalized.append(copy)
        return normalized
    if isinstance(layer_reports, (list, tuple)):
        return [r for r in layer_reports if isinstance(r, dict)]
    return []


def verify_and_merge_findings(
    policy_text: str,
    domain: str,
    layer_reports: Union[Sequence[Dict[str, Any]], Dict[str, Any]],
    valid_enums: Optional[frozenset[str]] = None,
) -> Dict[str, Any]:
    """Verifies findings across SLM, statutory_engine, and scl_regex layers,
    deduplicates with provenance, and computes an honest DPDP trust score.

    Checks performed per finding:
      - Foreign-law bleed rejection when source == 'slm'
      - Exact 26-enum violation_type validation
      - DPDP Act Sec 1–44 / Rule 1–23 statute_reference validation
      - Verbatim normalized substring match (len >= 12) + fabricated silence
        quote rejection (bypassed ONLY when detection_mode == 'mandatory_omission'
        from a non-SLM deterministic engine)
      - Deduplication by (violation_type, norm(evidence_quote)[:80]) preserving
        merged `sources: [...]` provenance
    """
    allowed_enums = valid_enums if valid_enums is not None else VALID_VIOLATION_ENUMS
    policy_norm = _norm_text(policy_text)
    cleaned_chars = len(clean_policy_prose(policy_text or ""))

    rejected_counts: Dict[str, int] = {
        "fabricated_quote": 0,
        "invalid_enum": 0,
        "invalid_statute": 0,
        "foreign_bleed": 0,
        "duplicate": 0,
    }

    layers = _normalize_layer_inputs(layer_reports)
    merged: List[Dict[str, Any]] = []
    index_by_key: Dict[Tuple[str, str], int] = {}
    layers_seen: List[str] = []
    buckets_seen: List[str] = []
    reasonings: List[str] = []
    subtlety_vals: List[int] = []
    bucket_chars_union: List[int] = []

    for report in layers:
        layer_source = _infer_layer_source(report)
        if layer_source not in layers_seen:
            layers_seen.append(layer_source)

        bucket_id = str(report.get("bucket_id") or "").strip()
        if bucket_id and bucket_id not in buckets_seen:
            buckets_seen.append(bucket_id)

        if isinstance(report.get("bucket_chars"), int):
            bucket_chars_union.append(max(0, report["bucket_chars"]))

        reasoning = str(report.get("global_legal_reasoning") or "").strip()
        if reasoning and reasoning not in reasonings:
            reasonings.append(reasoning)

        raw_sub = report.get("subtlety_score")
        if raw_sub is not None and not isinstance(raw_sub, bool):
            try:
                subtlety_vals.append(max(0, min(100, int(raw_sub))))
            except (TypeError, ValueError):
                pass

        violations = report.get("violations")
        if not isinstance(violations, list):
            continue

        for raw_v in violations:
            if not isinstance(raw_v, dict):
                continue

            if layer_source == "slm":
                # Never allow an SLM finding to spoof a deterministic source via
                # raw_v["source"] or raw_v["_scl_injected"].
                finding_source = "slm"
            else:
                finding_source = str(raw_v.get("source") or "").strip().lower() or layer_source
                if finding_source in ("scl", "regex"):
                    finding_source = "scl_regex"
                elif finding_source in ("statutory", "deterministic", "rules_engine"):
                    finding_source = "statutory_engine"
                elif raw_v.get("_scl_injected") is True:
                    finding_source = "scl_regex"

            vtype = str(raw_v.get("violation_type") or "").strip()
            statute = str(raw_v.get("statute_reference") or "").strip()
            quote = str(raw_v.get("evidence_quote") or "").strip()
            detection_mode = str(raw_v.get("detection_mode") or "").strip().lower()
            is_mandatory_omission = (
                detection_mode == "mandatory_omission" and finding_source != "slm"
            )

            # 1. Foreign-law bleed check for SLM findings
            if finding_source == "slm" and _has_foreign_law_bleed(raw_v):
                rejected_counts["foreign_bleed"] += 1
                continue

            # 2. Exact 26-enum validation
            if vtype not in allowed_enums:
                rejected_counts["invalid_enum"] += 1
                continue

            # 3. DPDP Act Sec 1–44 / Rule 1–23 validation
            if not is_valid_dpdp_statute_reference(statute):
                rejected_counts["invalid_statute"] += 1
                continue

            # 4. Strict verbatim evidence verification (unless deterministic mandatory_omission)
            quote_norm = _norm_text(quote)
            quote_match_mode = "omission"
            if not is_mandatory_omission:
                if raw_v.get("omission_check") is True:
                    rejected_counts["fabricated_quote"] += 1
                    continue
                if _is_fabricated_silence_quote(quote, policy_norm=policy_norm):
                    rejected_counts["fabricated_quote"] += 1
                    continue
                match_mode = _quote_matches_policy(quote, policy_norm)
                if match_mode is None:
                    rejected_counts["fabricated_quote"] += 1
                    continue
                quote_match_mode = match_mode

            # 5. Dedup & cross-layer provenance merge
            dedup_tail = quote_norm if quote_norm else _norm_text(statute)
            dedup_key = (vtype, dedup_tail)

            net_action = str(raw_v.get("network_action") or "WARN_USER_ONLY").strip()
            if net_action not in _VALID_NETWORK_ACTIONS:
                net_action = "WARN_USER_ONLY"

            if dedup_key in index_by_key:
                rejected_counts["duplicate"] += 1
                existing = merged[index_by_key[dedup_key]]
                if finding_source not in existing["sources"]:
                    existing["sources"].append(finding_source)
                if bucket_id and bucket_id not in existing.get("bucket_ids", []):
                    existing.setdefault("bucket_ids", []).append(bucket_id)
                if _NETWORK_ACTION_PRIORITY.get(net_action, 0) > _NETWORK_ACTION_PRIORITY.get(
                    existing.get("network_action", "WARN_USER_ONLY"), 0
                ):
                    existing["network_action"] = net_action
                continue

            clean_finding: Dict[str, Any] = {
                "step_1_active_claim_analysis": str(raw_v.get("step_1_active_claim_analysis") or "").strip(),
                "step_2_statute_match": str(raw_v.get("step_2_statute_match") or "").strip(),
                "omission_check": bool(is_mandatory_omission),
                "step_3_semantic_justification": str(raw_v.get("step_3_semantic_justification") or "").strip(),
                "statute_reference": statute,
                "violation_type": vtype,
                "evidence_quote": quote,
                "quote_match_mode": quote_match_mode,
                "network_action": net_action,
                "offending_entities": list(raw_v.get("offending_entities") or [])
                if isinstance(raw_v.get("offending_entities"), list)
                else [],
                "sources": [finding_source],
            }
            if is_mandatory_omission:
                clean_finding["detection_mode"] = "mandatory_omission"
            if raw_v.get("rule_id"):
                clean_finding["rule_id"] = str(raw_v["rule_id"]).strip()
            if bucket_id:
                clean_finding["bucket_ids"] = [bucket_id]

            index_by_key[dedup_key] = len(merged)
            merged.append(clean_finding)

    dpdp_trust_score = _compute_trust_score(merged)
    subtlety_score = max(subtlety_vals, default=0) if merged else 0

    if not merged:
        global_reasoning = (
            f"Multi-stage DPDP forensic audit of {domain or 'unknown'} verified 0 active "
            f"violations across {len(layers_seen)} layer(s)."
        )
    else:
        vnames = ", ".join(
            f"{v['violation_type'].replace('_', ' ').title()} ({v['statute_reference']})"
            for v in merged
        )
        lead = reasonings[0] if reasonings else ""
        global_reasoning = (
            f"Multi-stage DPDP forensic audit of {domain or 'unknown'} verified {len(merged)} "
            f"finding(s) across {len(layers_seen)} layer(s): {vnames}."
            + (f" {lead}" if lead else "")
        ).strip()

    sources_summary: Dict[str, int] = {}
    for v in merged:
        for src in v.get("sources", []):
            sources_summary[src] = sources_summary.get(src, 0) + 1

    policy_chars = len(policy_text or "")
    cov_pct: Optional[float] = (
        round(min(100.0, (sum(bucket_chars_union) / cleaned_chars) * 100.0), 2)
        if bucket_chars_union and cleaned_chars > 0
        else None
    )

    return {
        "global_legal_reasoning": global_reasoning,
        "violations": merged,
        "dpdp_trust_score": dpdp_trust_score,
        "subtlety_score": subtlety_score,
        "domain": domain,
        "rejected_counts": rejected_counts,
        "sources_summary": sources_summary,
        "coverage": {
            "policy_chars": policy_chars,
            "cleaned_chars": cleaned_chars,
            "layers_seen": layers_seen,
            "buckets_seen": buckets_seen,
            "verified_count": len(merged),
            "rejected_total": sum(rejected_counts.values()),
            "unique_violation_types": sorted({v["violation_type"] for v in merged}),
            "coverage_pct_of_policy": cov_pct,
        },
    }
