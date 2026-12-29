#!/usr/bin/env python3
"""Evaluate Ssense from real model outputs. No result values are stored in this file.

  run    generate outputs on your GPU and save every raw one to JSONL (no labels needed)
  agree  agreement between two independent labellers
  score  compute metrics from the saved outputs and your gold labels

Prompting, chunking, repair, merging and regex rules are read from your server code,
so what is tested is what the server does. See README.md for commands.
"""
import argparse, ast, hashlib, importlib.util, json, logging, math, random, re, sys, time, uuid
from pathlib import Path

PRODUCTION = dict(chunk=2800, overlap=2, max_chunks=1)   # server defaults, 'hybrid' profile
FOREIGN = r"\b(gdpr|ccpa|hipaa|coppa|copa|article 17|article 22|right to be forgotten|california consumer|european union|general data protection regulation)\b"

_FOREIGN_STATUTE_CITATION_RE = re.compile(
    r"\b(?:(?:uk\s+)?gdpr(?:\s+(?:article|art\.?)\s*\d+)?|ccpa|cpra|hipaa|coppa|copa|lgpd|pipeda|caloppa|eprivacy|ferpa|glba|(?:article|art\.?)\s*\d+)\b",
    re.I,
)
_FOREIGN_CONTRAST_PREFIX_RE = re.compile(
    r"(?:\b(?:unlike|whereas|compared\s+to|in\s+contrast\s+to|as\s+opposed\s+to|"
    r"rather\s+than|instead\s+of|differs?\s+from|distinct\s+from|excludes?|excluding|"
    r"never\s+cite|do(?:es)?\s+not\s+(?:cite|rely\s+on|apply)|"
    r"not\s+(?:a|an|the|under|governed\s+by|subject\s+to|applicable\s+under)|"
    r"not|no\s+equivalent\s+(?:of|to)|no|without\s+(?:citing|relying\s+on))\s+"
    r"(?:(?:the|a|an|india'?s?)\s+)?"
    r"(?:(?:gdpr|uk\s+gdpr|ccpa|cpra|hipaa|coppa|copa|lgpd|pipeda|caloppa|eprivacy|ferpa|glba|article\s*\d+|art\.?\s*\d+)\s*(?:,\s*(?:and|or|nor)\b|,|/|and|or|nor)\s+)*)$",
    re.I,
)
_RATIONALE_FIELDS = (
    "global_legal_reasoning",
    "step_1_active_claim_analysis",
    "step_2_statute_match",
    "step_3_semantic_justification",
)

# Severity taxonomy & weights (aligned with paper taxonomy & ml/evals/metrics.py)
VIOLATION_SEVERITY_MAP = {
    "CHILD_CONSENT_VIOLATION": "CRITICAL",
    "BREACH_NOTIFICATION_FAILURE": "CRITICAL",
    "CROSS_BORDER_TRANSFER_VIOLATION": "HIGH",
    "CONSENT_NOT_FREE_OR_SPECIFIC": "HIGH",
    "CONSENT_MECHANICS_VIOLATION": "HIGH",
    "DATA_RETENTION_LIMIT_EXCEEDED": "HIGH",
    "PURPOSE_LIMITATION_VIOLATION": "HIGH",
    "SECURITY_SAFEGUARDS_MISSING": "HIGH",
    "SDF_DATA_LOCALIZATION_VIOLATION": "HIGH",
    "ILLEGAL_EXEMPTION_CLAIM": "HIGH",
    "SCOPE_APPLICATION_EVASION": "HIGH",
    "LEGITIMATE_USES_ABUSE": "HIGH",
    "PENALTY_AVOIDANCE": "HIGH",
    "CONSENT_MANAGER_OBSTRUCTION": "MEDIUM",
    "NOTICE_INADEQUATE": "MEDIUM",
    "GRIEVANCE_REDRESSAL_INADEQUATE": "MEDIUM",
    "SDF_OBLIGATIONS_MISSING": "MEDIUM",
    "ERASURE_NOTICE_PERIOD_VIOLATION": "MEDIUM",
    "LOG_RETENTION_MANDATE_VIOLATION": "MEDIUM",
    "PROCESSOR_ACCOUNTABILITY_VIOLATION": "MEDIUM",
    "RIGHTS_IMPLEMENTATION_VIOLATION": "MEDIUM",
    "ALGORITHMIC_PROFILING_SDF": "MEDIUM",
    "DATA_ACCURACY_COMPLETENESS_VIOLATION": "MEDIUM",
    "BOARD_COMPLIANCE_VIOLATION": "MEDIUM",
    "APPEAL_PROCESS_VIOLATION": "LOW",
    "LANGUAGE_ACCESSIBILITY": "LOW",
}
SEVERITY_WEIGHTS = {"CRITICAL": 1.0, "HIGH": 0.8, "MEDIUM": 0.6, "LOW": 0.4}


def pull(path, names, env):
    """Execute only the named top-level definitions of a source file (no server start-up)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    keep, found = [], set()
    for n in tree.body:
        ids = [n.name] if hasattr(n, "name") else [
            t.id for t in getattr(n, "targets", [getattr(n, "target", None)]) if isinstance(t, ast.Name)]
        if set(ids) & set(names):
            keep.append(n)
            found |= set(ids)
    if set(names) - found:
        sys.exit(f"{path}: cannot find {sorted(set(names) - found)}")
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), env)


def load_server(server):
    server = Path(server).resolve()
    import typing, jsonschema
    env = {"__name__": "server_parts", "re": re, "json": json, "uuid": uuid, "jsonschema": jsonschema,
           "Path": Path, "logger": logging.getLogger("srv"), "COMPUTE_PROFILE": "hybrid",
           **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")}}
    pull(server / "main.py", ["_DPDP_KEYWORD_PATTERNS", "_SENTENCE_ABBREVIATIONS", "_split_into_sentences",
                              "chunk_policy_text", "select_operative_chunks", "recombine_audit_reports",
                              "_DPDP_VIOLATION_TAXONOMY", "_build_audit_prompt"], env)
    pull(server / "security.py", ["repair_json_string", "validate_and_repair_report", "get_dpdp_schema"], env)
    shared = server.parent.parent / "libs" / "contracts" / "schemas" / "dpdp_schema.json"
    env["SCHEMA_PATH"] = shared if shared.exists() else server / "schemas" / "dpdp_schema.json"
    env["_SCHEMA_CACHE"] = None
    spec = importlib.util.spec_from_file_location("audit_corrector", server / "audit_corrector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env["scl"] = mod.apply_statutory_compliance_layer
    env["files"] = [server / "main.py", server / "security.py", server / "audit_corrector.py",
                    server / "engine.py", env["SCHEMA_PATH"]]
    return env


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_json_object(raw: str) -> str:
    """Extracts the first balanced JSON object from raw model output.
    Handles:
      - braces ('{' / '}') inside JSON string literals and escaped quotes
      - preamble text before the opening '{'
      - missing leading '{' (only when raw looks like a bare JSON body starting with a quoted key)
    Returns '' if no balanced object can be formed.
    """
    if not raw or not raw.strip():
        return ""
    s = raw.strip()
    if s.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()

    start = s.find("{")
    if start == -1:
        # Missing leading '{': only prepend if output begins like a JSON object body ("key": ...)
        if re.match(r'^"\s*[A-Za-z0-9_]+\s*"\s*:', s):
            s = "{\n" + s
            start = 0
        else:
            return ""
    elif start > 0:
        # Could be preamble text before '{', OR a missing leading '{' before '"key": {'
        prefix = s[:start].strip()
        if re.match(r'^"\s*[A-Za-z0-9_]+\s*"\s*:', prefix):
            s = "{\n" + s
            start = 0

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    return ""


class QuoteAwareStopAtClosingBrace:
    """Stops generation once a balanced top-level JSON audit object closes.
    Quote- and escape-aware so '{' / '}' inside JSON string values never trigger
    false stops or block stopping. Fast-path checks only the newest token(s) to
    avoid O(T^2) repeated full decoding when '}' appears earlier inside a string.
    """
    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stopped = False
        self._last_checked_len = -1

    def __call__(self, input_ids, scores=None, **kwargs) -> bool:
        if self.stopped:
            return True
        gen_tokens = input_ids[0, self.prompt_len:]
        gen_len = len(gen_tokens)
        if gen_len < 10 or gen_len == self._last_checked_len:
            return False
        # Only decode the newest token (plus 1-token fallback if multi-byte/first check)
        window = gen_tokens[-1:] if self._last_checked_len >= 0 else gen_tokens[-8:]
        tail_ids = window.tolist() if hasattr(window, "tolist") else window
        tail = self.tokenizer.decode(tail_ids, skip_special_tokens=True)
        if "}" not in tail:
            self._last_checked_len = gen_len
            return False
        self._last_checked_len = gen_len
        all_ids = gen_tokens.tolist() if hasattr(gen_tokens, "tolist") else gen_tokens
        raw_text = self.tokenizer.decode(all_ids, skip_special_tokens=True).strip()
        candidate = extract_json_object(raw_text)
        if candidate:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict) and (
                    "dpdp_trust_score" in obj or "global_legal_reasoning" in obj or "violations" in obj
                ):
                    self.stopped = True
                    return True
            except ValueError:
                pass
        return False


def read_policy(path):
    return Path(path).read_text(encoding="utf-8-sig")[:64000].strip()


# ---------------------------------------------------------------- run
def run(a):
    srv = load_server(a.server)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. Install a CUDA build of torch first.")

    tok = AutoTokenizer.from_pretrained(a.base)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
        max_memory={0: a.gpu_memory, "cpu": a.cpu_memory}, low_cpu_mem_usage=True)
    if a.variant == "adapter":
        from peft import PeftModel
        if not a.adapter:
            sys.exit("--adapter is required for --variant adapter")
        model = PeftModel.from_pretrained(model, a.adapter)
        if a.merge_adapter:
            model = model.merge_and_unload()
    model.eval()
    eos = list({i for i in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                            tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(i, int)})

    max_length = int(a.max_length)
    max_new_tokens = int(a.max_new_tokens)
    max_chunks = a.max_chunks if a.max_chunks is not None else (
        PRODUCTION["max_chunks"] if a.coverage == "production" else None
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.variant}_{a.coverage}"
    manifest = {"variant": a.variant, "coverage": a.coverage, "base": a.base, "adapter": a.adapter,
                "merge_adapter": bool(a.merge_adapter), "max_length": max_length,
                "max_new_tokens": max_new_tokens, "max_chunks": max_chunks,
                "chunk_size": int(a.chunk_size), "chunk_overlap": int(a.chunk_overlap),
                "script": sha(__file__), "server": {p.name: sha(p) for p in srv["files"]},
                "policies": {p.name: sha(p) for p in sorted(Path(a.policies).glob("*.txt"))},
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    if a.adapter and a.variant == "adapter":
        manifest["adapter_sha"] = sha(Path(a.adapter) / "adapter_model.safetensors")
    mf = out / f"{name}.manifest.json"
    if mf.exists() and json.loads(mf.read_text(encoding="utf-8")) != manifest:
        sys.exit(f"Code, model, config or policies changed since {mf} was written. Use a new --out folder.")
    mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    log = out / f"{name}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(l)["policy"] for l in log.read_text(encoding="utf-8").splitlines() if l.strip()}
    policy_paths = sorted(Path(a.policies).glob("*.txt"))
    if a.limit is not None:
        policy_paths = policy_paths[:a.limit]

    with torch.inference_mode():
        for path in policy_paths:
            if path.name in done:
                continue
            text = read_policy(path)
            all_chunks = srv["chunk_policy_text"](text, int(a.chunk_size), int(a.chunk_overlap))
            if max_chunks is not None:
                chunks = [c for _, c in srv["select_operative_chunks"](all_chunks, max_chunks)]
            else:
                chunks = all_chunks
            rec = {"policy": path.name, "chunks_total": len(all_chunks), "chunks": []}
            for chunk in chunks:
                prompt = srv["_build_audit_prompt"](path.stem, chunk)
                # Single tokenization pass (avoids double-tokenizing long legal prompts)
                enc_full = tok(prompt, return_tensors="pt", truncation=False)
                full = int(enc_full["input_ids"].shape[1])
                if full > max_length:
                    x = {k: v[:, :max_length].to(model.device) for k, v in enc_full.items()}
                else:
                    x = {k: v.to(model.device) for k, v in enc_full.items()}
                n = int(x["input_ids"].shape[1])
                t = time.perf_counter()
                y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos,
                                   pad_token_id=tok.pad_token_id, use_cache=True,
                                   stopping_criteria=StoppingCriteriaList([QuoteAwareStopAtClosingBrace(tok, n)]))
                raw = tok.decode(y[0][n:], skip_special_tokens=False)
                raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                rec["chunks"].append({"text": chunk, "raw": raw, "seconds": round(time.perf_counter() - t, 2),
                                      "prompt_tokens": full, "truncated": full > max_length,
                                      "new_tokens": int(y.shape[1] - n)})
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            print(name, path.name, f"{len(chunks)}/{len(all_chunks)} chunk(s)",
                  f"{sum(c['seconds'] for c in rec['chunks']):.1f}s", flush=True)


# ---------------------------------------------------------------- metrics
def load_gold_full(path, types):
    gold = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    for name, items in gold.items():
        for v in items:
            if v["type"] not in types:
                sys.exit(f"{path}: {name}: unknown violation type {v['type']}")
    return gold


def load_gold(path, types):
    gold = load_gold_full(path, types)
    return {k: {v["type"] for v in items} for k, items in gold.items()}


def div(a, b):
    return a / b if b else 0.0


def metrics(gold, pred, names, types):
    c = {t: [0, 0, 0, 0] for t in types}                 # tp fp fn tn
    for n in names:
        g_set = gold.get(n, set())
        p_set = pred.get(n, set())
        for t in types:
            g, p = t in g_set, t in p_set
            c[t][0 if g and p else 1 if p else 2 if g else 3] += 1
    tp, fp, fn, tn = (sum(v[i] for v in c.values()) for i in range(4))
    w_tp = w_fp = w_fn = 0.0
    for t, v in c.items():
        w = SEVERITY_WEIGHTS.get(VIOLATION_SEVERITY_MAP.get(t, "MEDIUM"), 0.6)
        w_tp += w * v[0]
        w_fp += w * v[1]
        w_fn += w * v[2]
    f1 = {t: div(2 * v[0], 2 * v[0] + v[1] + v[2]) for t, v in c.items()}
    seen = [t for t in types if c[t][0] + c[t][2]]
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "micro_f1": div(2 * tp, 2 * tp + fp + fn),
            "severity_weighted_f1": div(2 * w_tp, 2 * w_tp + w_fp + w_fn),
            "macro_f1_types_in_gold": div(sum(f1[t] for t in seen), len(seen)),
            "types_in_gold": len(seen),
            "balanced_accuracy": (div(tp, tp + fn) + div(tn, tn + fp)) / 2,
            "mcc": div(tp * tn - fp * fn, den),
            "per_type": {t: {"tp": c[t][0], "fp": c[t][1], "fn": c[t][2], "f1": f1[t]} for t in seen}}


def exact_mcnemar(b: int, c: int) -> dict:
    """Two-sided exact binomial McNemar test (overflow-safe log-space for n >= 500)
    plus continuity-corrected chi2.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "chi2_cc": 0.0, "p_two_sided": 1.0, "method": "trivial"}
    k = min(b, c)
    if n < 500:
        tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
        method = "exact_binomial_two_sided"
    else:
        log_denom = math.lgamma(n + 1) - n * math.log(2.0)
        tail = sum(
            math.exp(log_denom - math.lgamma(i + 1) - math.lgamma(n - i + 1))
            for i in range(k + 1)
        )
        method = "exact_binomial_logspace_two_sided"
    p_val = min(1.0, 2.0 * tail)
    chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / n
    return {
        "b": b,
        "c": c,
        "n_discordant": n,
        "chi2_cc": round(chi2_cc, 4),
        "p_two_sided": p_val,
        "method": method,
    }


def mcnemar_conditions(pred_a: dict, pred_b: dict, gold: dict, names: list, types: list) -> dict:
    """Compute paired McNemar test over all (policy, violation_type) binary decisions."""
    b = c = 0
    for n in names:
        g_set = gold.get(n, set())
        pa = pred_a.get(n, set())
        pb = pred_b.get(n, set())
        for t in types:
            g = t in g_set
            ca = (t in pa) == g
            cb = (t in pb) == g
            if ca and not cb:
                b += 1
            elif cb and not ca:
                c += 1
    return exact_mcnemar(b, c)


def timing_summary(recs: dict) -> dict:
    """Summarize per-section generation latency and token counts from raw logs."""
    secs, in_toks, out_toks = [], [], []
    over45 = truncated = 0
    for r in recs.values():
        for ch in r.get("chunks") or []:
            s = float(ch.get("seconds", 0.0))
            secs.append(s)
            in_toks.append(int(ch.get("prompt_tokens", 0)))
            out_toks.append(int(ch.get("new_tokens", 0)))
            over45 += int(s > 45.0)
            truncated += int(bool(ch.get("truncated", False)))
    if not secs:
        return {"sections": 0}
    ss = sorted(secs)
    m = len(ss) // 2
    med = ss[m] if len(ss) % 2 else (ss[m - 1] + ss[m]) / 2.0
    return {
        "sections": len(secs),
        "sec_min": round(ss[0], 2),
        "sec_median": round(med, 2),
        "sec_mean": round(sum(ss) / len(ss), 2),
        "sec_p95": round(ss[min(len(ss) - 1, int(round(0.95 * (len(ss) - 1))))], 2),
        "sec_max": round(ss[-1], 2),
        "sec_total": round(sum(ss), 2),
        "in_tok_mean": round(sum(in_toks) / len(in_toks), 1),
        "out_tok_mean": round(sum(out_toks) / len(out_toks), 1),
        "over_45s": over45,
        "prompt_truncated": truncated,
    }


def bootstrap(gold, pred, names, types, reps=2000):
    """Fast policy-level bootstrap 95% CIs using precomputed per-policy confusion counts."""
    if not names or not types:
        return {"micro_f1": [0.0, 0.0], "macro_f1_types_in_gold": [0.0, 0.0]}
    n_pol = len(names)
    n_typ = len(types)
    # Precompute per-policy (tp, fp, fn) per type once -> ~25x faster than repeated set lookups
    p_tp = [[0] * n_typ for _ in range(n_pol)]
    p_fp = [[0] * n_typ for _ in range(n_pol)]
    p_fn = [[0] * n_typ for _ in range(n_pol)]
    for i, name in enumerate(names):
        g_set = gold.get(name, set())
        p_set = pred.get(name, set())
        for j, t in enumerate(types):
            g = t in g_set
            p = t in p_set
            if g and p:
                p_tp[i][j] = 1
            elif p:
                p_fp[i][j] = 1
            elif g:
                p_fn[i][j] = 1

    rng = random.Random(0)
    micro_vals = []
    macro_vals = []
    choice = rng.randrange
    for _ in range(reps):
        idxs = [choice(n_pol) for _ in range(n_pol)]
        tot_tp = tot_fp = tot_fn = 0
        f1_sum = 0.0
        seen = 0
        for j in range(n_typ):
            tp = fp = fn = 0
            for i in idxs:
                tp += p_tp[i][j]
                fp += p_fp[i][j]
                fn += p_fn[i][j]
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            if tp + fn:
                seen += 1
                denom = 2 * tp + fp + fn
                f1_sum += (2 * tp / denom) if denom else 0.0
        mic_denom = 2 * tot_tp + tot_fp + tot_fn
        micro_vals.append((2 * tot_tp / mic_denom) if mic_denom else 0.0)
        macro_vals.append((f1_sum / seen) if seen else 0.0)

    micro_vals.sort()
    macro_vals.sort()
    lo_i = int(0.025 * reps)
    hi_i = min(reps - 1, int(0.975 * reps))
    return {
        "micro_f1": [micro_vals[lo_i], micro_vals[hi_i]],
        "macro_f1_types_in_gold": [macro_vals[lo_i], macro_vals[hi_i]],
    }


def wilson(k, n, z=1.96):
    if not n:
        return {"k": 0, "n": 0, "rate": None, "ucb95": None}
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n))) / d
    z_one = 1.6448536269514722
    d1 = 1 + z_one * z_one / n
    mid1 = (p + z_one * z_one / (2 * n)) / d1
    half1 = z_one * math.sqrt(max(0.0, p * (1 - p) / n + z_one * z_one / (4 * n * n))) / d1
    return {"k": k, "n": n, "rate": p,
            "ci95": [max(0.0, mid - half), min(1.0, mid + half)],
            "ucb95": min(1.0, mid1 + half1)}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _unescape_json_str(raw_inner: str) -> str:
    try:
        return json.loads(f'"{raw_inner}"')
    except ValueError:
        return raw_inner


def _statute_root(ref: str):
    m = re.match(r"\s*(section|sec\.?|rule|§)\s*(\d+)", str(ref), re.I)
    if not m:
        return None
    doc_type = "rule" if m.group(1).lower() == "rule" else "section"
    return (doc_type, int(m.group(2)))


_STATUTE_KEYWORD_RE = re.compile(r"(?:\b(?:sections?|rules?)\b|\bsec\.(?!\w)|\bsec\b|§§?)", re.I)
_DPDP_TITLE_YEAR_RE = re.compile(r"\bDPDP\s+(?:Act|Rules?)(?:,?\s+20\d{2})\b", re.I)
_RANGE_TAIL_RE = re.compile(r"\s*(?:[-–—]|\bto\b)\s*(\d+)", re.I)
_LIST_TAIL_RE = re.compile(r"\s*(?:,\s*(?:and|or)\b|,|&|/|\band\b|\bor\b)\s*(\d+)", re.I)
_STOP_CLAUSE_RE = re.compile(r"\b(?:of|under|in)\b", re.I)


def validate_all_statute_refs(ref: str) -> bool:
    """Validate EVERY DPDP Act section (1-44) and rule (1-23) cited in `ref`.

    Handles compound citations, plural 'Sections'/'Rules', '§'/'§§' symbols,
    and range endpoints ('-', '–', '—'). Rejects embedded foreign statute tokens
    (GDPR, CCPA, CPRA, HIPAA, COPPA, Article/Art. N).
    """
    text = str(ref or "").strip()
    if not text:
        return False
    if _FOREIGN_STATUTE_CITATION_RE.search(text):
        return False

    # Remove statutory title-year phrases (e.g., "DPDP Rules 2025") so years
    # are not misparsed as rule/section numbers.
    cleaned = _DPDP_TITLE_YEAR_RE.sub(" ", text)
    matches = list(_STATUTE_KEYWORD_RE.finditer(cleaned))
    if not matches:
        return False

    checked_any = False
    for idx, m in enumerate(matches):
        kw = m.group(0).lower()
        limit = 23 if kw.startswith("rule") else 44
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        seg = cleaned[m.end():seg_end]

        # Stop before trailing "of the DPDP Act 2023" / "under..." prose
        stop_m = _STOP_CLAUSE_RE.search(seg)
        if stop_m:
            seg = seg[:stop_m.start()]

        # Strip subsection/subclause parenthetical ranges (e.g. "(1)–(3)") then parens
        seg = re.sub(r"\s*(?:[-–—]|\bto\b)\s*\([^)]*\)", "", seg, flags=re.I)
        seg = re.sub(r"\([^)]*\)", "", seg)

        first = re.match(r"^\s*(\d+)", seg)
        if not first:
            return False

        nums = [int(first.group(1))]
        pos = first.end()
        while pos < len(seg):
            rm = _RANGE_TAIL_RE.match(seg[pos:])
            if rm:
                nums.append(int(rm.group(1)))
                pos += rm.end()
                continue
            lm = _LIST_TAIL_RE.match(seg[pos:])
            if lm:
                nums.append(int(lm.group(1)))
                pos += lm.end()
                continue
            break

        checked_any = True
        if any(num < 1 or num > limit for num in nums):
            return False

    return checked_any


def _has_non_contrasted_foreign_claim(text: str) -> bool:
    if not text:
        return False
    for m in _FOREIGN_STATUTE_CITATION_RE.finditer(text):
        prefix = text[max(0, m.start() - 45):m.start()]
        if _FOREIGN_CONTRAST_PREFIX_RE.search(prefix) and not re.search(r"\bwith\s*$", prefix, re.I):
            continue
        return True
    return False


def has_foreign_law_citation(raw_text: str, parsed_obj=None) -> bool:
    """Detect actual foreign-law citations strictly in `statute_reference` and
    non-contrasted rationale claims — excluding verbatim `evidence_quote`.
    """
    obj = parsed_obj
    if obj is None and raw_text:
        cand = extract_json_object(raw_text)
        if cand:
            try:
                obj = json.loads(cand)
            except ValueError:
                obj = None

    if isinstance(obj, dict):
        for field in _RATIONALE_FIELDS:
            val = obj.get(field)
            if isinstance(val, str) and _has_non_contrasted_foreign_claim(val):
                return True
        if isinstance(obj.get("statute_reference"), str):
            if _FOREIGN_STATUTE_CITATION_RE.search(obj["statute_reference"]):
                return True
        for list_key in ("violations", "violation_details"):
            items = obj.get(list_key)
            if not isinstance(items, list):
                continue
            for v in items:
                if not isinstance(v, dict):
                    continue
                stat_ref = str(v.get("statute_reference") or "")
                if stat_ref and _FOREIGN_STATUTE_CITATION_RE.search(stat_ref):
                    return True
                for field in _RATIONALE_FIELDS:
                    val = v.get(field)
                    if isinstance(val, str) and _has_non_contrasted_foreign_claim(val):
                        return True
        return False

    # Fallback for unparseable/truncated JSON: scan extracted field values, excluding evidence_quote
    if not raw_text:
        return False
    for ref_raw in re.findall(r'"statute_reference"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_text):
        if _FOREIGN_STATUTE_CITATION_RE.search(_unescape_json_str(ref_raw)):
            return True
    for field in _RATIONALE_FIELDS:
        pat = rf'"{field}"\s*:\s*"((?:[^"\\]|\\.)*)"'
        for val_raw in re.findall(pat, raw_text):
            if _has_non_contrasted_foreign_claim(_unescape_json_str(val_raw)):
                return True
    return False


def quote_matches_gold(pred_quote: str, gold_quote: str, min_len: int = 12) -> bool:
    """True when normalized predicted quote meaningfully matches gold quote.

    Requires len(pv_qn) >= min_len (default 12), unless the gold quote itself
    is shorter than min_len and matches exactly (pv_qn == g_qn).
    """
    g_qn = norm(gold_quote)
    pv_qn = norm(pred_quote)
    if not g_qn or not pv_qn:
        return False
    if len(g_qn) < min_len:
        return pv_qn == g_qn
    if len(pv_qn) < min_len:
        return False
    return g_qn in pv_qn or pv_qn in g_qn


def score(a):
    import contextlib, io, jsonschema
    srv = load_server(a.server)
    schema = srv["get_dpdp_schema"]()
    types = schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    gold_full = load_gold_full(a.gold, types)
    gold = {k: {v["type"] for v in items} for k, items in gold_full.items()}
    texts = {n: read_policy(Path(a.policies) / n) for n in gold}
    has_gold_quotes = any(v.get("quote") for items in gold_full.values() for v in items)
    has_gold_sections = any((v.get("section") or v.get("statute_reference")) for items in gold_full.values() for v in items)
    report, preds = {"policies": len(gold), "conditions": {}, "coverage_by_policy": {}}, {}

    def finish(rep, n):
        with contextlib.redirect_stdout(io.StringIO()):
            return srv["scl"](rep, texts[n], n)

    def types_of(rep):
        return {v.get("violation_type") for v in (rep.get("violations") or []) if isinstance(v, dict)}

    def new_empty():
        return {"violations": [], "dpdp_trust_score": 100}

    preds["rules_only"] = {n: types_of(finish(new_empty(), n)) for n in gold}

    for log in sorted(Path(a.out).glob("*.jsonl")):
        name = log.stem
        recs = {r["policy"]: r for r in map(json.loads, filter(None, log.read_text(encoding="utf-8").split("\n")))}
        if set(gold) - set(recs):
            sys.exit(f"{log}: no output for {sorted(set(gold) - set(recs))[:5]}. Finish the run first.")
        model, both = {}, {}
        per_policy_cov = {}
        k = dict(chunks=0, json_ok=0, extracted_json_ok=0, schema_ok=0, truncated=0, slow=0, failed=0,
                 quotes=0, grounded=0, refs=0, bad_refs=0, foreign=0, foreign_citations=0,
                 gold_quote_checked=0, gold_quote_matched=0,
                 gold_ref_checked=0, gold_ref_matched=0)
        for n in gold:
            reports = []
            chunks_list = recs[n].get("chunks") or []
            expected_chunks = len(srv["chunk_policy_text"](texts[n], PRODUCTION["chunk"], PRODUCTION["overlap"]))
            p_trunc = 0
            p_slow = 0
            p_failed = 0
            p_max_tok = 0
            for ch in chunks_list:
                k["chunks"] += 1
                is_trunc = bool(ch.get("truncated", False))
                is_slow = float(ch.get("seconds", 0.0)) > 45
                k["truncated"] += is_trunc
                k["slow"] += is_slow
                p_trunc += is_trunc
                p_slow += is_slow
                p_max_tok = max(p_max_tok, int(ch.get("prompt_tokens", 0)))
                raw_orig = str(ch.get("raw", ""))
                extracted = extract_json_object(raw_orig)
                raw = extracted if extracted else (raw_orig if raw_orig.startswith("{") else "{\n" + raw_orig)
                k["foreign"] += bool(re.search(FOREIGN, raw_orig, re.I))
                parsed_obj = None
                try:                                  # strict raw JSON validity BEFORE extraction/repair
                    json.loads(raw_orig)
                    k["json_ok"] += 1
                except ValueError:
                    pass
                try:                                  # extracted/balanced JSON validity BEFORE repair
                    obj = json.loads(raw)
                    parsed_obj = obj
                    k["extracted_json_ok"] += 1
                    jsonschema.validate(obj, schema)
                    k["schema_ok"] += 1
                except (ValueError, jsonschema.ValidationError):
                    pass
                k["foreign_citations"] += bool(has_foreign_law_citation(raw, parsed_obj))
                for q_raw in re.findall(r'"evidence_quote"\s*:\s*"((?:[^"\\]|\\.)*)"', raw):
                    q = _unescape_json_str(q_raw)
                    k["quotes"] += 1
                    k["grounded"] += bool(norm(q)) and norm(q) in norm(ch.get("text", ""))
                for ref_raw in re.findall(r'"statute_reference"\s*:\s*"((?:[^"\\]|\\.)*)"', raw):
                    k["refs"] += 1
                    k["bad_refs"] += int(not validate_all_statute_refs(_unescape_json_str(ref_raw)))
                try:
                    reports.append(srv["validate_and_repair_report"](raw))
                except ValueError:
                    k["failed"] += 1
                    p_failed += 1
            flagged = [r for r in reports if r.get("dpdp_trust_score", 100) < 100 or r.get("violations")]
            with contextlib.redirect_stdout(io.StringIO()):
                merged = srv["recombine_audit_reports"](flagged, n) if flagged else new_empty()
            model[n] = types_of(merged)
            import copy
            both[n] = types_of(finish(copy.deepcopy(merged), n))

            per_policy_cov[n] = {
                "chunks_evaluated": len(chunks_list),
                "chunks_total_expected": int(recs[n].get("chunks_total", expected_chunks)),
                "coverage_complete": len(chunks_list) >= int(recs[n].get("chunks_total", expected_chunks)) and p_trunc == 0,
                "any_chunk_truncated": p_trunc > 0,
                "truncated_chunks": p_trunc,
                "max_prompt_tokens": p_max_tok,
                "slow_chunks": p_slow,
                "rejected_chunks": p_failed,
            }

            # Optional verbatim quote-to-gold and gold statute-reference accuracy
            pred_viols = [v for v in (merged.get("violations") or []) if isinstance(v, dict)]
            for gv in gold_full[n]:
                g_type = gv["type"]
                matching_preds = [pv for pv in pred_viols if pv.get("violation_type") == g_type]
                if not matching_preds:
                    continue
                if has_gold_quotes and gv.get("quote"):
                    g_qn = norm(gv["quote"])
                    if g_qn:
                        k["gold_quote_checked"] += 1
                        if any(
                            quote_matches_gold(pv.get("evidence_quote", ""), gv["quote"])
                            for pv in matching_preds
                        ):
                            k["gold_quote_matched"] += 1
                g_sec = gv.get("section") or gv.get("statute_reference")
                if has_gold_sections and g_sec:
                    g_root = _statute_root(g_sec)
                    if g_root is not None:
                        k["gold_ref_checked"] += 1
                        if any(_statute_root(pv.get("statute_reference", "")) == g_root for pv in matching_preds):
                            k["gold_ref_matched"] += 1

        preds[name + "/model"], preds[name + "/model+rules"] = model, both
        c = k["chunks"]
        report["coverage_by_policy"][name] = per_policy_cov
        checks = {
            "valid_json": wilson(k["json_ok"], c),
            "extracted_json_valid": wilson(k["extracted_json_ok"], c),
            "schema_valid": wilson(k["schema_ok"], c),
            "quotes_found_in_text": wilson(k["grounded"], k["quotes"]),
            "statute_reference_valid_rate": wilson(k["refs"] - k["bad_refs"], k["refs"]),
            "out_of_range_citations": wilson(k["bad_refs"], k["refs"]),
            "outputs_with_foreign_law_terms": wilson(k["foreign"], c),
            "foreign_law_citations": wilson(k["foreign_citations"], c),
            "prompts_truncated": k["truncated"],
            "chunks_over_45s": k["slow"],
            "rejected_reports": k["failed"],
            "policies_full_coverage": sum(1 for v in per_policy_cov.values() if v["coverage_complete"]),
            "policies_total": len(per_policy_cov),
        }
        if has_gold_quotes:
            checks["quote_to_gold_match"] = wilson(k["gold_quote_matched"], k["gold_quote_checked"])
        if has_gold_sections:
            checks["gold_statute_reference_accuracy"] = wilson(k["gold_ref_matched"], k["gold_ref_checked"])
        report.setdefault("raw_output_checks", {})[name] = checks

    names = sorted(gold)
    clean = [n for n in names if not gold[n]]
    for cond, pred in preds.items():
        m = metrics(gold, pred, names, types)
        m["ci95_bootstrap_by_policy"] = bootstrap(gold, pred, names, types)
        m["false_alarm_on_clean_policies"] = wilson(sum(bool(pred[n]) for n in clean), len(clean))
        m["predictions"] = {n: sorted(pred[n]) for n in names}
        report["conditions"][cond] = m

    # Add timing summary and paired exact McNemar tests directly into metrics.json
    timing_by_run = {}
    for log in sorted(Path(a.out).glob("*.jsonl")):
        recs = {r["policy"]: r for r in map(json.loads, filter(None, log.read_text(encoding="utf-8").split("\n")))}
        timing_by_run[log.stem] = timing_summary(recs)
    report["timing_by_run"] = timing_by_run

    mcnemar = {}
    cond_keys = sorted(preds.keys())
    model_keys = [k for k in cond_keys if k.endswith("/model")]
    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            a_k, b_k = model_keys[i], model_keys[j]
            mcnemar[f"{a_k} vs {b_k}"] = mcnemar_conditions(preds[a_k], preds[b_k], gold, names, types)
    for k_mod in model_keys:
        k_both = k_mod + "+rules"
        if k_both in preds:
            mcnemar[f"{k_both} vs {k_mod}"] = mcnemar_conditions(preds[k_both], preds[k_mod], gold, names, types)
            mcnemar[f"{k_both} vs rules_only"] = mcnemar_conditions(preds[k_both], preds["rules_only"], gold, names, types)
    report["mcnemar_exact"] = mcnemar

    Path(a.out, "metrics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{'condition':<34}{'P':>7}{'R':>7}{'micF1':>7}{'macF1':>7}{'MCC':>7}")
    for cond, m in report["conditions"].items():
        print(f"{cond:<34}" + "".join(f"{m[x]:7.3f}" for x in
              ("precision", "recall", "micro_f1", "macro_f1_types_in_gold", "mcc")))
    print("Full results:", Path(a.out, "metrics.json"))


def agree(a):
    srv = load_server(a.server)
    types = srv["get_dpdp_schema"]()["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]
    x, y = load_gold(a.first, types), load_gold(a.second, types)
    if set(x) != set(y):
        sys.exit("The two files must label the same policies.")
    if not x:
        sys.exit("Both label files are empty.")
    pairs = [(t in x[n], t in y[n]) for n in x for t in types]
    po = sum(i == j for i, j in pairs) / len(pairs)
    p1, p2 = sum(i for i, _ in pairs) / len(pairs), sum(j for _, j in pairs) / len(pairs)
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    if abs(1.0 - pe) < 1e-12:
        print(f"Cohen's kappa = undefined (constant labels: po={po:.3f}, pe={pe:.3f}) over {len(pairs)} decisions ({len(x)} policies)")
    else:
        print(f"Cohen's kappa = {div(po - pe, 1 - pe):.3f} (po={po:.3f}, pe={pe:.3f}) over {len(pairs)} decisions ({len(x)} policies)")
    for n in sorted(x):
        if x[n] != y[n]:
            print(" resolve", n, "| only first:", sorted(x[n] - y[n]), "| only second:", sorted(y[n] - x[n]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("run")
    for f in ("--server", "--policies", "--base", "--out"):
        r.add_argument(f, required=True)
    r.add_argument("--adapter")
    r.add_argument("--variant", choices=["base", "adapter"], required=True)
    r.add_argument("--coverage", choices=["all", "production"], default="all")
    r.add_argument("--gpu-memory", default="10GiB")
    r.add_argument("--cpu-memory", default="24GiB")
    r.add_argument("--merge-adapter", action="store_true",
                   help="Merge LoRA adapter weights into base before inference (faster on CPU offload)")
    r.add_argument("--max-length", type=int, default=2048)
    r.add_argument("--max-new-tokens", type=int, default=384)
    r.add_argument("--max-chunks", type=int, default=None,
                   help="Override chunk cap per policy (None = server default for production, unlimited for all)")
    r.add_argument("--chunk-size", type=int, default=PRODUCTION["chunk"])
    r.add_argument("--chunk-overlap", type=int, default=PRODUCTION["overlap"])
    r.add_argument("--limit", type=int, default=None, help="Only run the first N policies (smoke testing)")
    g = s.add_parser("agree")
    for f in ("--server", "--first", "--second"):
        g.add_argument(f, required=True)
    c = s.add_parser("score")
    for f in ("--server", "--policies", "--gold", "--out"):
        c.add_argument(f, required=True)
    args = p.parse_args()
    {"run": run, "agree": agree, "score": score}[args.cmd](args)
