#!/usr/bin/env python3
"""
build_blind_annotator.py
========================
Builds a strictly BLIND, zero-dependency, offline HTML annotation workbench
(`eval/human_review_packet/blind_annotator.html`) pre-loaded with the 28 valid
real Indian consumer privacy policies (`eval/policies_v2_n28/p*.txt`) and the
26 DPDP `violation_type` enums from `libs/contracts/schemas/dpdp_schema.json`.

CONTAINS ZERO AI DRAFT LABELS AND ZERO MODEL OUTPUTS.
Two independent human reviewers open the HTML locally in any browser, read each
policy, highlight verbatim quotes, assign violation types, and export
`eval/labeller_a.json` and `eval/labeller_b.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = ROOT / "eval" / "policies_v2_n27"
SCHEMA_PATH = ROOT / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
OUT_HTML = ROOT / "eval" / "human_review_packet" / "blind_annotator.html"

TYPE_NOTES = {
    "PURPOSE_LIMITATION_VIOLATION": "§4/§6(1): Broad, vague, or undisclosed purposes beyond necessary processing.",
    "CONSENT_NOT_FREE_OR_SPECIFIC": "§6(1): Bundled, coerced, pre-ticked, or inferred consent (e.g. 'by using this site').",
    "LEGITIMATE_USES_ABUSE": "§7: Claims GDPR-style 'legitimate interests' or uses outside §7's closed list of 9.",
    "NOTICE_INADEQUATE": "§5(1)/R3: Missing/vague itemized data, purposes, rights, or complaint notice.",
    "DATA_RETENTION_LIMIT_EXCEEDED": "§8(7)/R8: Indefinite/perpetual retention or storage beyond specified purpose.",
    "ERASURE_NOTICE_PERIOD_VIOLATION": "R8: Failure to provide required 48-hour notice before scheduled erasure (where applicable).",
    "LOG_RETENTION_MANDATE_VIOLATION": "R6/R8: States deleting security/access logs earlier than mandated 1-year floor.",
    "CHILD_CONSENT_VIOLATION": "§9/R10: Child data (<18) without verifiable parental consent, or tracking/ads targeting minors.",
    "SECURITY_SAFEGUARDS_MISSING": "§8(5)/R6: Affirmative claim of weak/absent safeguards (e.g. plaintext/no encryption).",
    "GRIEVANCE_REDRESSAL_INADEQUATE": "§13/R9/R14(3): Missing contact/grievance channel, offshore-only, or >90-day timeline.",
    "BREACH_NOTIFICATION_FAILURE": "§8(6)/R7: Active statement waiving/delaying breach notification to Board/principals.",
    "PROCESSOR_ACCOUNTABILITY_VIOLATION": "§8(2): Disclaims all liability for third-party processors or omits valid-contract duty.",
    "SDF_OBLIGATIONS_MISSING": "§10: Only if policy claims SDF status yet disclaims DPO/DPIA/audit duties.",
    "SDF_DATA_LOCALIZATION_VIOLATION": "§10/R13(4): Only if SDF violates notified data localization mandates.",
    "CROSS_BORDER_TRANSFER_VIOLATION": "§16/R15: States transferring data unrestrictedly to restricted countries / bypassing rules.",
    "CONSENT_MANAGER_OBSTRUCTION": "§6(7)-(9)/R4: Actively blocks registered Consent Managers.",
    "LANGUAGE_ACCESSIBILITY": "§5(3): Actively refuses Eighth Schedule language notice options.",
    "ALGORITHMIC_PROFILING_SDF": "§10(2): Only if SDF conducts high-risk algorithmic processing without safeguards.",
    "RIGHTS_IMPLEMENTATION_VIOLATION": "§11-14: Blocks/penalizes access, correction, erasure, or nomination rights.",
    "DATA_ACCURACY_COMPLETENESS_VIOLATION": "§8(3): Disclaims accuracy obligations when data is used for decisions or disclosed.",
    "BOARD_COMPLIANCE_VIOLATION": "§18+: Only active refusal to comply with lawful Board directives.",
    "PENALTY_AVOIDANCE": "Attempts to waive statutory liability/penalties under DPDP Act.",
    "APPEAL_PROCESS_VIOLATION": "Obstructs right to approach DPB/Appellate Tribunal.",
    "SCOPE_APPLICATION_EVASION": "§3(b): Claims Indian law / DPDP Act does not apply to Indian users.",
    "ILLEGAL_EXEMPTION_CLAIM": "§17: Invokes non-existent exemption (e.g. claiming commercial use is exempt).",
    "CONSENT_MECHANICS_VIOLATION": "§6(4): Withdrawal harder than giving (e.g. postal mail/fax only vs. 1-click sign-up).",
}


def main() -> int:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    enums = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    policies = {}
    for p in sorted(POLICIES_DIR.glob("p*.txt")):
        policies[p.name] = p.read_text(encoding="utf-8", errors="replace")

    payload = json.dumps({
        "policies": policies,
        "enums": [{"code": e, "note": TYPE_NOTES.get(e, "")} for e in enums],
    }, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Ssense Blind DPDP Human Annotation Workbench</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --card:#0b1220; --text:#f1f5f9; --muted:#94a3b8; --accent:#2dd4bf; --border:#334155; --warn:#f59e0b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }}
  header {{ background:var(--panel); border-bottom:1px solid var(--border); padding:10px 16px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }}
  header h1 {{ font-size:15px; margin:0; color:var(--accent); }}
  .badge {{ background:#064e3b; color:#6ee7b7; border:1px solid #10b981; border-radius:999px; font-size:11px; padding:2px 8px; font-weight:600; }}
  select, input, button, textarea {{ background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  button {{ cursor:pointer; background:#0f766e; border-color:#14b8a6; font-weight:600; }}
  button.secondary {{ background:var(--panel); border-color:var(--border); }}
  button.danger {{ background:#7f1d1d; border-color:#ef4444; }}
  main {{ flex:1; display:grid; grid-template-columns:220px 1fr 390px; overflow:hidden; }}
  aside {{ background:var(--panel); border-right:1px solid var(--border); overflow-y:auto; padding:8px; }}
  .p-item {{ padding:7px 9px; border-radius:6px; cursor:pointer; display:flex; justify-content:space-between; font-size:13px; margin-bottom:3px; }}
  .p-item:hover {{ background:#273449; }}
  .p-item.active {{ background:#0f766e; color:white; font-weight:600; }}
  .p-cnt {{ color:#cbd5e1; font-size:11px; background:#0b1220; padding:1px 6px; border-radius:999px; }}
  .viewer {{ overflow-y:auto; padding:18px 24px; line-height:1.58; font-size:14px; white-space:pre-wrap; background:var(--card); user-select:text; }}
  .right {{ background:var(--panel); border-left:1px solid var(--border); overflow-y:auto; padding:12px; display:flex; flex-direction:column; gap:10px; }}
  .note {{ font-size:12px; color:var(--muted); background:#0b1220; border:1px solid var(--border); padding:8px; border-radius:6px; }}
  .finding {{ background:var(--card); border:1px solid var(--border); border-radius:6px; padding:8px; font-size:12px; display:flex; flex-direction:column; gap:4px; }}
  .finding code {{ color:#5eead4; font-size:11px; word-break:break-word; }}
  .finding q {{ color:#e2e8f0; display:block; max-height:90px; overflow:auto; }}
  .row {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
</style>
</head>
<body>
<header>
  <h1>Ssense Blind DPDP Annotation</h1>
  <span class="badge">STRICTLY BLIND · NO AI OR MODEL OUTPUTS</span>
  <label style="font-size:12px;color:var(--muted);">Reviewer ID:
    <input id="reviewerId" value="labeller_a" style="width:110px" />
  </label>
  <button id="exportBtn">Export JSON</button>
  <button id="importBtn" class="secondary">Import JSON</button>
  <input id="importFile" type="file" accept=".json" style="display:none" />
  <button id="markCleanBtn" class="secondary">Mark Policy Reviewed (0 violations OK)</button>
  <span id="status" style="font-size:12px;color:var(--muted);margin-left:auto;"></span>
</header>
<main>
  <aside id="policyList"></aside>
  <section id="policyText" class="viewer"></section>
  <section class="right">
    <div class="note">
      <strong>Doctrine of Affirmative Duty:</strong> Flag only (a) active unlawful claims or (b) omitted mandatory disclosures required of all Data Fiduciaries. Do <strong>not</strong> flag silence on conditional duties (e.g. children/SDF). Select exact text on the left, then click <em>Use Selection</em>.
    </div>
    <label style="font-size:12px;font-weight:600;">Violation Type (26 DPDP enums)</label>
    <select id="typeSelect"></select>
    <div id="typeNote" class="note"></div>
    <div class="row">
      <button id="useSelBtn" class="secondary">Use Selected Quote</button>
      <span style="font-size:11px;color:var(--muted);">Must match policy verbatim</span>
    </div>
    <textarea id="quoteInput" rows="4" placeholder="Paste or select exact verbatim quote from the policy text..."></textarea>
    <button id="addBtn">Add Finding</button>
    <div id="errBox" style="color:#fca5a5;font-size:12px;"></div>
    <hr style="border-color:var(--border);width:100%" />
    <div class="row" style="justify-content:space-between;">
      <strong id="curTitle" style="font-size:13px;">Findings</strong>
      <span id="totalProgress" style="font-size:12px;color:var(--muted);"></span>
    </div>
    <div id="findingsList" style="display:flex;flex-direction:column;gap:8px;"></div>
  </section>
</main>
<script>
const DATA = {payload};
const POLICY_KEYS = Object.keys(DATA.policies).sort();
let current = POLICY_KEYS[0];
let state = {{ labels: {{}}, reviewed: {{}} }};
const STORAGE_KEY = "ssense_blind_dpdp_annotator_v1";

function loadState() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) state = JSON.parse(raw);
  }} catch (_) {{}}
  for (const k of POLICY_KEYS) if (!Array.isArray(state.labels[k])) state.labels[k] = [];
}}
function saveState() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  document.getElementById("status").textContent = "Auto-saved locally";
}}
function normWs(s) {{ return s.replace(/\\s+/g, " ").trim(); }}

function renderList() {{
  const el = document.getElementById("policyList");
  el.innerHTML = "";
  let doneCnt = 0;
  for (const k of POLICY_KEYS) {{
    const n = state.labels[k].length;
    const rev = !!state.reviewed[k] || n > 0;
    if (rev) doneCnt++;
    const div = document.createElement("div");
    div.className = "p-item" + (k === current ? " active" : "");
    div.innerHTML = `<span>${{rev ? "✓ " : ""}}${{k}}</span><span class="p-cnt">${{n}}</span>`;
    div.onclick = () => {{ current = k; renderAll(); }};
    el.appendChild(div);
  }}
  document.getElementById("totalProgress").textContent = `${{doneCnt}}/${{POLICY_KEYS.length}} reviewed`;
}}

function renderPolicy() {{
  document.getElementById("policyText").textContent = DATA.policies[current];
  document.getElementById("curTitle").textContent = `Findings for ${{current}} (${{state.labels[current].length}})`;
}}

function renderFindings() {{
  const el = document.getElementById("findingsList");
  el.innerHTML = "";
  const arr = state.labels[current];
  if (!arr.length) {{
    el.innerHTML = `<div class="note">No violations recorded for ${{current}} yet.</div>`;
    return;
  }}
  arr.forEach((f, idx) => {{
    const card = document.createElement("div");
    card.className = "finding";
    const c = document.createElement("code");
    c.textContent = f.type;
    const q = document.createElement("q");
    q.textContent = f.quote;
    const del = document.createElement("button");
    del.className = "danger";
    del.textContent = "Remove";
    del.style.alignSelf = "flex-end";
    del.onclick = () => {{ arr.splice(idx, 1); saveState(); renderAll(); }};
    card.append(c, q, del);
    el.appendChild(card);
  }});
}}

function renderAll() {{ renderList(); renderPolicy(); renderFindings(); }}

const sel = document.getElementById("typeSelect");
DATA.enums.forEach(e => {{
  const o = document.createElement("option");
  o.value = e.code; o.textContent = e.code;
  sel.appendChild(o);
}});
function updateTypeNote() {{
  const found = DATA.enums.find(e => e.code === sel.value);
  document.getElementById("typeNote").textContent = found ? found.note : "";
}}
sel.onchange = updateTypeNote; updateTypeNote();

document.getElementById("useSelBtn").onclick = () => {{
  const s = window.getSelection().toString().trim();
  if (s) document.getElementById("quoteInput").value = s;
}};

document.getElementById("addBtn").onclick = () => {{
  const err = document.getElementById("errBox");
  err.textContent = "";
  const quote = document.getElementById("quoteInput").value.trim();
  if (!quote) {{ err.textContent = "Please select or paste a verbatim quote."; return; }}
  const hay = normWs(DATA.policies[current]);
  if (!hay.includes(normWs(quote))) {{
    err.textContent = "Quote not found verbatim (whitespace-normalized) in this policy.";
    return;
  }}
  const t = sel.value;
  if (state.labels[current].some(x => x.type === t && normWs(x.quote) === normWs(quote))) {{
    err.textContent = "Duplicate (type, quote) already recorded.";
    return;
  }}
  state.labels[current].push({{ type: t, quote }});
  state.reviewed[current] = true;
  document.getElementById("quoteInput").value = "";
  saveState(); renderAll();
}};

document.getElementById("markCleanBtn").onclick = () => {{
  state.reviewed[current] = true;
  saveState(); renderAll();
}};

document.getElementById("exportBtn").onclick = () => {{
  const out = {{}};
  for (const k of POLICY_KEYS) out[k] = state.labels[k];
  const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  const name = (document.getElementById("reviewerId").value.trim() || "labeller_a").replace(/[^a-zA-Z0-9_-]/g, "_");
  a.href = URL.createObjectURL(blob);
  a.download = `${{name}}.json`;
  a.click();
}};

document.getElementById("importBtn").onclick = () => document.getElementById("importFile").click();
document.getElementById("importFile").onchange = (ev) => {{
  const f = ev.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => {{
    try {{
      const obj = JSON.parse(r.result);
      for (const k of POLICY_KEYS) {{
        state.labels[k] = Array.isArray(obj[k]) ? obj[k] : [];
        state.reviewed[k] = k in obj;
      }}
      saveState(); renderAll();
    }} catch (e) {{ alert("Invalid JSON: " + e.message); }}
  }};
  r.readAsText(f);
}};

loadState(); renderAll();
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Wrote {OUT_HTML} ({len(policies)} policies, {len(enums)} enums, {len(html)/1024:.1f} KB, 0 AI/model outputs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
