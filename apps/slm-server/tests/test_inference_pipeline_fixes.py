#!/usr/bin/env python3
"""
test_inference_pipeline_fixes.py — Targeted unit tests for inference pipeline fixes.

Covers:
  1. SSENSE_AUDIT_PROMPT_MODE ('structured' default vs 'compact' trained 1-line contract)
  2. engine.py generation config hygiene (temperature/top_p/top_k cleared on do_sample=False),
     offload_buffers=True, torch.inference_mode(), SSENSE_USE_ADAPTER, SSENSE_MERGE_ADAPTER,
     retry nudge fix, cancel-on-timeout, and fallback schema validation
  3. StopAtClosingBrace O(1) newest-token ID fast-path (zero decode calls on non-brace tokens)
  4. Multi-chunk coverage & diversity selection across 8 DPDP statutory categories
     (word-boundary hygiene, overlap cap, banner stripping, env-configurable max_chunks)
  5. recombine_audit_reports edge cases & honest coverage_pct / partial-failure scoring
"""

import ast
import asyncio
import importlib.util
import json
import logging
import os
import re
import sys
import tempfile
import threading
import types
import typing
import unittest
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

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
    """Execute only named top-level definitions from a source file."""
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
    spec = importlib.util.spec_from_file_location("audit_corrector_inf_test", SERVER_DIR / "audit_corrector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
            "get_dpdp_schema",
            "repair_json_string",
            "validate_and_repair_report",
        ],
        env,
    )
    return env


def _load_main_parts(profile: str = "hybrid", include_os: bool = False) -> Dict[str, Any]:
    """Load main.py functions matching run_real_eval.py AST-pull globals by default."""
    env: Dict[str, Any] = {
        "__name__": "main_parts",
        "re": re,
        "json": json,
        "uuid": uuid,
        "asyncio": asyncio,
        "Path": Path,
        "logger": logging.getLogger("inf_test"),
        "COMPUTE_PROFILE": profile,
        **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")},
    }
    names = [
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
    ]
    if include_os:
        env["os"] = os
        names.append("_audit_max_chunks_for_profile")
    _pull(SERVER_DIR / "main.py", names, env)
    return env


def _load_engine_class_and_helpers():
    """Import engine.py directly or fall back to AST-pull if heavy deps unavailable."""
    fake_torch = types.SimpleNamespace(
        LongTensor=object,
        FloatTensor=object,
        device=object,
        inference_mode=nullcontext,
        no_grad=nullcontext,
    )
    env: Dict[str, Any] = {
        "torch": fake_torch,
        "json": json,
        "os": os,
        "re": re,
        "time": __import__("time"),
        "asyncio": asyncio,
        "threading": threading,
        "nullcontext": nullcontext,
        "Path": Path,
        **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple", "Union", "AsyncGenerator")},
    }
    _pull(
        SERVER_DIR / "engine.py",
        [
            "_parse_env_bool",
            "_strip_think_blocks",
            "_resolve_quant_mode",
            "_sanitize_generation_config",
            "StopAtClosingBrace",
            "CancelOnEvent",
            "ProductionAsyncEngine",
        ],
        env,
    )
    return env


class _VocabTokenizer:
    """Tokenizer with get_vocab/encode that counts decode() calls."""

    def __init__(self, tokens: List[str]):
        self._id_to_tok = list(tokens)
        self._tok_to_id = {tok: i for i, tok in enumerate(tokens)}
        self.decode_calls = 0
        self.eos_token_id = 0
        self.pad_token_id = 0

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._tok_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if text in self._tok_to_id:
            return [self._tok_to_id[text]]
        out = []
        for ch in text:
            if ch in self._tok_to_id:
                out.append(self._tok_to_id[ch])
        return out

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        self.decode_calls += 1
        return "".join(self._id_to_tok[int(i)] for i in ids if 0 <= int(i) < len(self._id_to_tok))

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok_to_id.get(tok, -1)


class _FakeSeq:
    def __init__(self, data: List[int]):
        self._data = data

    def __len__(self):
        return len(self._data)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeSeq(self._data[item])
        return self._data[item]

    def tolist(self):
        return list(self._data)


class _FakeBatch:
    def __init__(self, data: List[int]):
        self._data = data

    def __getitem__(self, key):
        _, sl = key
        return _FakeSeq(self._data[sl])


# ═══════════════════════════════════════════════════════════════════
# 1. PROMPT MODES (STRUCTURED VS COMPACT TRAINED CONTRACT)
# ═══════════════════════════════════════════════════════════════════
class TestPromptModes(unittest.TestCase):
    def test_structured_mode_default_has_template_and_all_26_enums(self):
        # Note: include_os=False verifies AST-pull compatibility without os global.
        srv = _load_main_parts("hybrid", include_os=False)
        with mock.patch.dict(os.environ, {"SSENSE_USE_ADAPTER": "0"}, clear=False):
            os.environ.pop("SSENSE_AUDIT_PROMPT_MODE", None)
            prompt = srv["_build_audit_prompt"]("example.com", "We retain data indefinitely.")
        self.assertIn("global_legal_reasoning", prompt)
        self.assertIn("violations", prompt)
        self.assertIn("dpdp_trust_score", prompt)
        self.assertIn("subtlety_score", prompt)
        self.assertIn("never 'violation_details'", prompt)
        for req_field in (
            "step_1_active_claim_analysis",
            "step_2_statute_match",
            "omission_check",
            "step_3_semantic_justification",
            "statute_reference",
            "violation_type",
            "evidence_quote",
            "network_action",
            "offending_entities",
        ):
            self.assertIn(req_field, prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n{\n"))
        schema = _load_schema()
        for vt in schema["properties"]["violations"]["items"]["properties"]["violation_type"]["enum"]:
            self.assertIn(vt, prompt)

    def test_prompt_mode_defaults_to_compact_when_adapter_enabled(self):
        srv = _load_main_parts("hybrid", include_os=False)
        with mock.patch.dict(os.environ, {"SSENSE_USE_ADAPTER": "1"}, clear=False):
            os.environ.pop("SSENSE_AUDIT_PROMPT_MODE", None)
            prompt = srv["_build_audit_prompt"]("example.com", "We retain data indefinitely.")
        self.assertIn("You are an expert Indian legal AI auditor.", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))

    def test_compact_mode_matches_gan_forge_trained_prompt(self):
        srv = _load_main_parts("hybrid", include_os=False)
        policy = "We collect cookies for analytics."
        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_PROMPT_MODE": "compact"}):
            prompt = srv["_build_audit_prompt"]("example.com", policy)
        expected_sys = (
            "You are an expert Indian legal AI auditor. "
            "Output ONLY valid JSON matching the DPDP schema."
        )
        expected_user = (
            "Perform a forensic legal audit of the following Privacy Policy text under the "
            "Digital Personal Data Protection (DPDP) Act 2023 and DPDP Rules 2025. "
            "Output strictly valid JSON matching the schema.\n\n"
            f"## Privacy Policy\n{policy}"
        )
        self.assertIn(f"<|im_start|>system\n{expected_sys}<|im_end|>\n", prompt)
        self.assertIn(f"<|im_start|>user\n{expected_user}<|im_end|>\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        # Must NOT contain the amplifying multi-rule conservatism warning
        self.assertNotIn("Only flag ACTIVE, AFFIRMATIVE claims", prompt)
        self.assertNotIn("VIOLATION TYPES", prompt)

    def test_invalid_prompt_mode_falls_back_to_structured(self):
        srv = _load_main_parts("hybrid", include_os=False)
        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_PROMPT_MODE": "unknown_mode"}):
            prompt = srv["_build_audit_prompt"]("example.com", "Sample text.")
        self.assertIn("VIOLATION TYPES", prompt)
        self.assertIn("never 'violation_details'", prompt)

    def test_explicit_prompt_mode_kwarg_overrides_env(self):
        srv = _load_main_parts("hybrid", include_os=False)
        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_PROMPT_MODE": "structured"}):
            prompt = srv["_build_audit_prompt"]("example.com", "Sample text.", prompt_mode="compact")
        self.assertIn("You are an expert Indian legal AI auditor.", prompt)
        self.assertNotIn("VIOLATION TYPES", prompt)


# ═══════════════════════════════════════════════════════════════════
# 2. ENGINE HYGIENE, ADAPTER FLAGS, RETRY, TIMEOUT, STOPPER
# ═══════════════════════════════════════════════════════════════════
class TestEngineHygieneAndAdapters(unittest.TestCase):
    def test_sanitize_generation_config_clears_sampling_flags(self):
        eng = _load_engine_class_and_helpers()
        inner_cfg = types.SimpleNamespace(temperature=0.7, top_p=0.8, top_k=20)
        outer_cfg = types.SimpleNamespace(temperature=0.7, top_p=0.9, top_k=40)
        model = types.SimpleNamespace(
            generation_config=outer_cfg,
            base_model=types.SimpleNamespace(model=types.SimpleNamespace(generation_config=inner_cfg)),
        )
        eng["_sanitize_generation_config"](model)
        for cfg in (outer_cfg, inner_cfg):
            self.assertIsNone(cfg.temperature)
            self.assertIsNone(cfg.top_p)
            self.assertIsNone(cfg.top_k)

    def test_parse_env_bool(self):
        eng = _load_engine_class_and_helpers()
        parse = eng["_parse_env_bool"]
        for val in ("1", "true", "TRUE", "yes", "on"):
            with mock.patch.dict(os.environ, {"TEST_FLAG": val}):
                self.assertTrue(parse("TEST_FLAG", False))
        for val in ("0", "false", "FALSE", "no", "off"):
            with mock.patch.dict(os.environ, {"TEST_FLAG": val}):
                self.assertFalse(parse("TEST_FLAG", True))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TEST_FLAG", None)
            self.assertTrue(parse("TEST_FLAG", True))
            self.assertFalse(parse("TEST_FLAG", False))

    def test_mount_adapters_merge_and_unload(self):
        eng = _load_engine_class_and_helpers()
        cls = eng["ProductionAsyncEngine"]
        inst = object.__new__(cls)
        inst.compute_profile = "hybrid"
        inst.audit_adapter_path = "/models/audit"
        inst.chatbot_adapter_path = "/models/chatbot"
        inst.use_audit_adapter = True
        inst.merge_adapter = True
        inst.merge_adapter_name = "audit"

        merged_base = types.SimpleNamespace(
            config=types.SimpleNamespace(use_cache=False),
            generation_config=types.SimpleNamespace(temperature=0.7, top_p=0.8, top_k=20),
            eval=lambda: None,
        )
        calls = []

        class _FakePeft:
            @staticmethod
            def from_pretrained(base, path, adapter_name=None):
                calls.append(("from_pretrained", path, adapter_name))

                def _merge_and_unload():
                    calls.append(("merge_and_unload", adapter_name))
                    return merged_base

                return types.SimpleNamespace(merge_and_unload=_merge_and_unload)

        inst._mount_adapters(merged_base, _FakePeft)
        self.assertTrue(inst._adapter_merged)
        self.assertEqual(inst._merged_adapter_name, "audit")
        self.assertIs(inst.model, merged_base)
        self.assertIsNone(merged_base.generation_config.temperature)
        self.assertEqual(calls, [("from_pretrained", "/models/audit", "audit"), ("merge_and_unload", "audit")])
        # Chatbot context must refuse cleanly when only 'audit' is merged.
        with self.assertRaises(RuntimeError):
            inst._select_adapter_context("chatbot")
        # Audit context succeeds cleanly with nullcontext.
        with inst._select_adapter_context("audit"):
            pass

    def test_mount_adapters_use_adapter_false_runs_base_model(self):
        eng = _load_engine_class_and_helpers()
        cls = eng["ProductionAsyncEngine"]
        inst = object.__new__(cls)
        inst.compute_profile = "hybrid"
        inst.audit_adapter_path = "/models/audit"
        inst.use_audit_adapter = False
        inst.merge_adapter = False
        inst.merge_adapter_name = "audit"

        disabled_entered = {"flag": False}

        class _FakeDisableCtx:
            def __enter__(self):
                disabled_entered["flag"] = True
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as tmpdir:
            inst.chatbot_adapter_path = tmpdir
            base_model = types.SimpleNamespace(
                config=types.SimpleNamespace(use_cache=False),
                generation_config=types.SimpleNamespace(temperature=0.6, top_p=0.9, top_k=50),
                eval=lambda: None,
            )
            loaded = []

            class _FakePeft:
                @staticmethod
                def from_pretrained(base, path, adapter_name=None):
                    loaded.append((path, adapter_name))
                    return types.SimpleNamespace(
                        config=types.SimpleNamespace(use_cache=False),
                        generation_config=base.generation_config,
                        eval=lambda: None,
                        set_adapter=lambda name: loaded.append(("set_adapter", name)),
                        disable_adapter=lambda: _FakeDisableCtx(),
                    )

            inst._mount_adapters(base_model, _FakePeft)
            # Only chatbot mounted — audit adapter completely skipped.
            self.assertEqual(loaded, [(tmpdir, "chatbot")])
            self.assertEqual(inst._loaded_adapters, ["chatbot"])
            with inst._select_adapter_context("audit"):
                self.assertTrue(disabled_entered["flag"])

    def test_engine_source_uses_offload_buffers_and_inference_mode(self):
        src = (SERVER_DIR / "engine.py").read_text(encoding="utf-8")
        self.assertIn('load_kwargs["offload_buffers"] = True', src)
        self.assertGreaterEqual(src.count("torch.inference_mode()"), 2)
        self.assertIn('lora_request=self.lora_requests["audit"] if self.use_audit_adapter else None', src)
        # Old silent no-op retry replace string must be gone.
        self.assertNotIn('prompt.replace(\n                            "No markdown, no extra text.",', src)

    def test_generate_audit_passes_none_sampling_kwargs_and_retries_with_nudge(self):
        eng = _load_engine_class_and_helpers()
        cls = eng["ProductionAsyncEngine"]
        inst = object.__new__(cls)
        inst.backend = "transformers"
        inst.compute_profile = "hybrid"
        inst.use_audit_adapter = True
        inst._adapter_merged = False
        inst._merged_adapter_name = None
        inst._loaded_adapters = ["audit"]
        inst._primary_device = "cpu"
        inst._lock = threading.Lock()
        inst._StoppingCriteriaList = list

        seen_prompts = []
        seen_kwargs = []
        outputs_seq = [
            "broken json output",
            json.dumps({
                "global_legal_reasoning": "Clean.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            }),
        ]

        class _FakeTensor:
            def __init__(self, data):
                self.data = data
                self.shape = (1, len(data))

            def to(self, dev):
                return self

            def __getitem__(self, idx):
                return self.data

        class _FakeTok:
            eos_token_id = 1
            pad_token_id = 0

            def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
                seen_prompts.append(text)
                return {"input_ids": _FakeTensor([10, 11, 12])}

            def convert_tokens_to_ids(self, tok):
                return 2

            def decode(self, ids, skip_special_tokens=False):
                return outputs_seq[len(seen_kwargs) - 1]

        class _FakeModel:
            def set_adapter(self, name):
                assert name == "audit"

            def generate(self, **kwargs):
                seen_kwargs.append(kwargs)
                return [[10, 11, 12, 20, 21, 22]]

        inst.tokenizer = _FakeTok()
        inst.model = _FakeModel()

        prompt = (
            "<|im_start|>system\nYou are an expert Indian legal AI auditor.<|im_end|>\n"
            "<|im_start|>user\nAudit this.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_JSON_RETRIES": "1"}):
            res = asyncio.run(inst.generate_audit("req-1", prompt, schema=_load_schema(), max_tokens=512))

        self.assertEqual(json.loads(res)["dpdp_trust_score"], 100)
        self.assertEqual(len(seen_kwargs), 2)
        for kw in seen_kwargs:
            self.assertFalse(kw["do_sample"])
            # Sampling-only kwargs are omitted when do_sample=False (_sanitize_generation_config clears them).
            self.assertNotIn("temperature", kw)
            self.assertNotIn("top_p", kw)
            self.assertNotIn("top_k", kw)
            # Both CancelOnEvent and StopAtClosingBrace attached
            self.assertEqual(len(kw["stopping_criteria"]), 2)
        # Retry prompt MUST actually contain the injected nudge (even in compact mode!)
        self.assertIn("Return ONLY one complete, strictly valid JSON object", seen_prompts[-1])

    def test_validate_audit_json_without_jsonschema(self):
        eng = _load_engine_class_and_helpers()
        validate = eng["ProductionAsyncEngine"]._validate_audit_json

        orig_import = __import__

        def _block_jsonschema(name, *args, **kwargs):
            if name == "jsonschema":
                raise ImportError("blocked for test")
            return orig_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_block_jsonschema):
            ok, _, err = validate('{"foo": "bar"}', schema={"type": "object"})
            self.assertFalse(ok)
            self.assertIn("missing required keys", err)

            ok2, _, err2 = validate(
                '{"global_legal_reasoning":"ok","violations":[],"dpdp_trust_score":true,"subtlety_score":0}',
                schema={"type": "object"},
            )
            self.assertFalse(ok2)
            self.assertIn("dpdp_trust_score", err2)

            ok3, _, err3 = validate(
                '{"global_legal_reasoning":"ok","violations":[],"dpdp_trust_score":100,"subtlety_score":0}',
                schema={"type": "object"},
            )
            self.assertTrue(ok3, err3)

    def test_stop_at_closing_brace_o1_fast_path_skips_decode_on_non_brace_tokens(self):
        # Strictly AST-pull with ONLY torch & json (matching eval harness contract)
        fake_torch = types.SimpleNamespace(LongTensor=object, FloatTensor=object)
        stop_env: Dict[str, Any] = {"torch": fake_torch, "json": json}
        _pull(SERVER_DIR / "engine.py", ["StopAtClosingBrace"], stop_env)
        StopAtClosingBrace = stop_env["StopAtClosingBrace"]

        payload = '{"global_legal_reasoning": "Clean policy.", "violations": [], "dpdp_trust_score": 100, "subtlety_score": 0}'
        chars = sorted(set(payload))
        tok = _VocabTokenizer(chars)
        stopper = StopAtClosingBrace(tok, prompt_len=5)
        self.assertIn(tok._tok_to_id["}"], stopper._close_brace_ids)

        ids = [0, 0, 0, 0, 0] + [tok._tok_to_id[ch] for ch in payload]
        stopped_at = None
        for step in range(1, len(payload) + 1):
            batch = _FakeBatch(ids[:5 + step])
            if stopper(batch, None):
                stopped_at = step
                break
        self.assertEqual(stopped_at, len(payload))
        # Must decode ONLY once (when the final '}' token arrived), NOT on every step!
        self.assertEqual(tok.decode_calls, 1)

    def test_stop_at_closing_brace_handles_sequence_reset(self):
        fake_torch = types.SimpleNamespace(LongTensor=object, FloatTensor=object)
        stop_env: Dict[str, Any] = {"torch": fake_torch, "json": json}
        _pull(SERVER_DIR / "engine.py", ["StopAtClosingBrace"], stop_env)
        StopAtClosingBrace = stop_env["StopAtClosingBrace"]

        p1 = '{"global_legal_reasoning": "First long incomplete string padding padding'
        p2 = '{"global_legal_reasoning":"ok","violations":[],"dpdp_trust_score":100,"subtlety_score":0}'
        tok = _VocabTokenizer(sorted(set(p1 + p2)))
        stopper = StopAtClosingBrace(tok, prompt_len=2)
        self.assertFalse(stopper(_FakeBatch([0, 0] + [tok._tok_to_id[c] for c in p1]), None))
        # Shorter complete buffer simulates reused stopper reset
        self.assertTrue(stopper(_FakeBatch([0, 0] + [tok._tok_to_id[c] for c in p2]), None))


# ═══════════════════════════════════════════════════════════════════
# 3. CHUNK COVERAGE, WORD BOUNDARIES & DIVERSITY SELECTION
# ═══════════════════════════════════════════════════════════════════
class TestChunkCoverageAndSelection(unittest.TestCase):
    def test_keyword_patterns_cover_8_categories_with_word_boundaries(self):
        srv = _load_main_parts("hybrid", include_os=False)
        pats = srv["_DPDP_KEYWORD_PATTERNS"]
        expected = {"notice", "consent", "retention", "erasure", "children", "grievance", "cross_border", "security"}
        self.assertEqual(set(pats.keys()), expected)
        # 'age' inside 'usage'/'storage'/'page'/'language' must NOT match children
        self.assertIsNone(pats["children"].search("Our storage page explains usage in plain language and average damage."))
        # Real child terms DO match
        self.assertIsNotNone(pats["children"].search("We obtain verifiable parental consent for children under 18."))
        # 'board' inside 'dashboard' must NOT match grievance
        self.assertIsNone(pats["grievance"].search("Visit your user dashboard for settings."))

    def test_overlap_is_capped_below_hybrid_prompt_clip(self):
        srv = _load_main_parts("hybrid", include_os=False)
        long_sent = "We process your account data for delivery updates and invoice records " * 15 + "."
        text = ("Section 1. " + ("Order processing details. " * 90) + long_sent + "\n\n"
                + "Section 2. " + ("We preserve your rights clearly. " * 70) + "FINAL_END_MARKER_99.")
        chunks = srv["chunk_policy_text"](text, max_chunk_chars=2800, overlap_sentences=2)
        self.assertGreaterEqual(len(chunks), 2)
        # Overlapped chunk must stay inside _build_audit_prompt's 3600-char hybrid slice!
        self.assertLessEqual(len(chunks[-1]), 3600)
        prompt = srv["_build_audit_prompt"]("shop.in", chunks[-1])
        self.assertIn("FINAL_END_MARKER_99", prompt)

    def test_select_operative_chunks_prefers_diverse_legal_sections_over_duplicates(self):
        srv = _load_main_parts("hybrid", include_os=False)
        cookie_dup_1 = (
            "Third-party cookie tracker pixel sdk advertising broker disclosure sharing "
            "security breach safeguard encrypt processor incident " * 3
        )
        cookie_dup_2 = (
            "Third-party cookie tracker pixel sdk advertising broker disclosure sharing "
            "security breach safeguard encrypt processor incident " * 3
        ) + " extra"
        children_grievance = (
            "Children minor parental verifiable consent under 18. "
            "Grievance officer DPO nodal complaint appeal redressal data protection board."
        )
        retention_erasure_xb = (
            "Notice itemized privacy notice section 5 rule 3 eighth schedule language. "
            "Retention indefinitely storage period log retention. "
            "Erasure deletion inactive account correction nomination. "
            "Cross-border international overseas non-notified restricted jurisdiction localization data transfer."
        )
        chunks = [cookie_dup_1, cookie_dup_2, children_grievance, retention_erasure_xb]
        selected = srv["select_operative_chunks"](chunks, max_chunks=3)
        sel_indices = [idx for idx, _ in selected]
        # Sorted in original document order
        self.assertEqual(sel_indices, sorted(sel_indices))
        # Must include BOTH distinct legal sections (2 and 3) plus only ONE cookie/security chunk
        self.assertIn(2, sel_indices)
        self.assertIn(3, sel_indices)
        self.assertEqual(len([i for i in sel_indices if i in (0, 1)]), 1)

    def test_select_operative_chunks_strips_overlap_banner_before_scoring(self):
        srv = _load_main_parts("hybrid", include_os=False)
        banner = '[...continued from previous section, for context: "children minor parental grievance officer dpo notice retention erasure cross-border"]\n\n'
        # Chunk 1 only looks high-density because of the carried-over overlap banner.
        chunks = [
            "Generic intro text without legal keywords.",
            banner + "Generic boilerplate paragraph about website styling and typography.",
            "We retain personal data indefinitely and deny erasure requests and grievance complaints.",
        ]
        selected = srv["select_operative_chunks"](chunks, max_chunks=1)
        self.assertEqual(selected[0][0], 2)

    def test_audit_max_chunks_env_override_and_defaults(self):
        srv_h = _load_main_parts("hybrid", include_os=True)
        srv_c = _load_main_parts("cpu", include_os=True)
        srv_g = _load_main_parts("gpu", include_os=True)

        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("SSENSE_AUDIT_MAX_CHUNKS", "SSENSE_AUDIT_MAX_CHUNKS_CPU", "SSENSE_AUDIT_MAX_CHUNKS_HYBRID", "SSENSE_AUDIT_MAX_CHUNKS_GPU"):
                os.environ.pop(k, None)
            self.assertEqual(srv_c["_audit_max_chunks_for_profile"](), 2)
            self.assertEqual(srv_h["_audit_max_chunks_for_profile"](), 3)
            self.assertEqual(srv_g["_audit_max_chunks_for_profile"](), 20)

        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_MAX_CHUNKS": "5", "SSENSE_AUDIT_MAX_CHUNKS_HYBRID": "1"}):
            self.assertEqual(srv_h["_audit_max_chunks_for_profile"](), 5)

        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_MAX_CHUNKS": "invalid"}):
            self.assertEqual(srv_h["_audit_max_chunks_for_profile"](), 3)

        with mock.patch.dict(os.environ, {"SSENSE_AUDIT_MAX_CHUNKS": "-4"}):
            self.assertEqual(srv_h["_audit_max_chunks_for_profile"](), 0)


# ═══════════════════════════════════════════════════════════════════
# 4. RECOMBINATION & HONEST COVERAGE_PCT / PARTIAL FAILURE HANDLING
# ═══════════════════════════════════════════════════════════════════
class TestRecombineAndCoverageHonesty(unittest.TestCase):
    def test_recombine_handles_none_reasoning_bad_subtlety_and_blank_keys(self):
        srv = _load_main_parts("hybrid", include_os=False)
        chunks = [
            "not-a-dict",
            {
                "global_legal_reasoning": None,
                "subtlety_score": True,  # bool must be ignored
                "violations": [
                    {
                        "violation_type": "NOTICE_INADEQUATE",
                        "evidence_quote": "",
                        "statute_reference": "",
                        "step_3_semantic_justification": "First distinct notice issue.",
                        "omission_check": False,
                    },
                    {
                        "violation_type": "NOTICE_INADEQUATE",
                        "evidence_quote": "",
                        "statute_reference": "",
                        "step_3_semantic_justification": "Second distinct notice issue.",
                        "omission_check": False,
                    },
                ],
                "explainability": {"method": "SHAP", "features": [{"feature": None}, "bad"]},
            },
            {
                "global_legal_reasoning": "Valid reasoning.",
                "subtlety_score": "bad_int",
                "violations": "not-a-list",
            },
        ]
        merged = srv["recombine_audit_reports"](chunks, "edge.com")
        self.assertEqual(len(merged["violations"]), 2)
        self.assertEqual(merged["subtlety_score"], 0)
        self.assertNotIn("statute_reference", merged)
        self.assertNotIn("explainability", merged)

    def test_recombine_compliant_edge_case_has_no_empty_statute_reference(self):
        srv = _load_main_parts("hybrid", include_os=False)
        merged = srv["recombine_audit_reports"](
            [{"global_legal_reasoning": "All omitted.", "violations": [{"omission_check": True}]}],
            "clean.com",
        )
        self.assertEqual(merged["violations"], [])
        self.assertEqual(merged["dpdp_trust_score"], 100)
        self.assertEqual(merged["subtlety_score"], 0)
        self.assertNotIn("statute_reference", merged)

    def _run_with_mock(self, text: str, max_chunks: int, fake_generate):
        scl = _load_audit_corrector()
        sec = _load_security_parts()
        srv = _load_main_parts("hybrid", include_os=False)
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

    def test_coverage_pct_is_honest_for_truncated_and_complete_runs(self):
        async def _clean(**kwargs):
            return json.dumps({
                "global_legal_reasoning": "Clean section.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            })

        text = "\n\n".join(
            [f"Section {i}. " + ("We collect data with explicit consent. " * 45) for i in range(4)]
        )
        truncated = self._run_with_mock(text, 2, _clean)
        self.assertEqual(truncated["chunks_audited"], 2)
        self.assertEqual(truncated["chunks_total"], 4)
        self.assertTrue(truncated["truncated"])
        self.assertFalse(truncated["coverage_complete"])
        self.assertEqual(truncated["audit_status"], "partial")
        self.assertEqual(truncated["coverage_pct"], 50.0)
        self.assertEqual(truncated["coverage"]["coverage_pct"], 50.0)

        full = self._run_with_mock(text, 10, _clean)
        self.assertEqual(full["audit_status"], "complete")
        self.assertTrue(full["coverage_complete"])
        self.assertFalse(full["truncated"])
        self.assertEqual(full["coverage_pct"], 100.0)
        self.assertEqual(full["coverage"]["coverage_pct"], 100.0)

    def test_partial_failure_does_not_fabricate_score_100_or_final_score(self):
        calls = {"n": 0}

        async def _half_fail_clean(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("GPU hiccup")
            return json.dumps({
                "global_legal_reasoning": "Clean section.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            })

        two_chunks = "\n\n".join(
            [f"Section {i}. " + ("We collect data with explicit consent. " * 45) for i in range(2)]
        )
        report = self._run_with_mock(two_chunks, 4, _half_fail_clean)
        self.assertEqual(report["audit_status"], "incomplete")
        self.assertIsNone(report["dpdp_trust_score"])
        self.assertIsNone(report["subtlety_score"])
        self.assertEqual(report["coverage_pct"], 50.0)
        self.assertFalse(report["coverage_complete"])
        self.assertFalse(report["truncated"])  # both attempted, 1 failed

    def test_partial_failure_with_violation_preserves_violation_and_none_score(self):
        calls = {"n": 0}

        async def _half_fail_flagged(**kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("timeout-like error")
            return json.dumps({
                "global_legal_reasoning": "Found retention violation.",
                "violations": [{
                    "violation_type": "DATA_RETENTION_LIMIT_EXCEEDED",
                    "statute_reference": "Section 8(7)",
                    "evidence_quote": "We retain your personal data indefinitely after closure.",
                    "omission_check": False,
                    "network_action": "WARN_USER_ONLY",
                }],
                "dpdp_trust_score": 90,
                "subtlety_score": 20,
            })

        two_chunks = "\n\n".join(
            [f"Section {i}. " + ("We collect data with explicit consent. " * 45) for i in range(2)]
        )
        report = self._run_with_mock(two_chunks, 4, _half_fail_flagged)
        self.assertEqual(report["audit_status"], "incomplete")
        self.assertIsNone(report["dpdp_trust_score"])
        self.assertIsNone(report["subtlety_score"])
        self.assertEqual(len(report["violations"]), 1)
        self.assertEqual(report["violations"][0]["violation_type"], "DATA_RETENTION_LIMIT_EXCEEDED")
        self.assertEqual(report["coverage_pct"], 50.0)


# ═══════════════════════════════════════════════════════════════════
# 5. FIX AGENT 2 REGRESSION TESTS (ENGINE, MAIN, ORCHESTRATOR, PATCH)
# ═══════════════════════════════════════════════════════════════════
class TestProductionWiringFixes(unittest.TestCase):
    def test_stop_at_closing_brace_prefilled_brace_false_slices_from_first_brace(self):
        fake_torch = types.SimpleNamespace(LongTensor=object, FloatTensor=object)
        stop_env: Dict[str, Any] = {"torch": fake_torch, "json": json}
        _pull(SERVER_DIR / "engine.py", ["StopAtClosingBrace"], stop_env)
        StopAtClosingBrace = stop_env["StopAtClosingBrace"]

        preamble = (
            'Sure, here is the JSON result:\n'
            '{"global_legal_reasoning": "Clean.", "violations": [], '
            '"dpdp_trust_score": 100, "subtlety_score": 0}'
        )
        span = StopAtClosingBrace._find_root_object_span(preamble, prefilled_brace=False)
        self.assertIsNotNone(span)
        full, start, end = span
        parsed = json.loads(full[start:end + 1])
        self.assertEqual(parsed["dpdp_trust_score"], 100)
        # No '{' at all with prefilled_brace=False must return None (NOT prepend '{\n').
        self.assertIsNone(StopAtClosingBrace._find_root_object_span('"key": "no brace"}', prefilled_brace=False))

    def test_strip_think_blocks_and_resolve_quant_mode(self):
        eng = _load_engine_class_and_helpers()
        strip_think = eng["_strip_think_blocks"]
        self.assertEqual(strip_think('<think>internal reasoning</think>\n{"a": 1}'), '{"a": 1}')
        self.assertEqual(strip_think('prefix <think>unclosed reasoning'), 'prefix')
        self.assertEqual(strip_think('{"clean": true}'), '{"clean": true}')

        resolve_q = eng["_resolve_quant_mode"]
        fake_spec = object()
        with mock.patch("importlib.util.find_spec", return_value=fake_spec):
            with mock.patch.dict(os.environ, {"SSENSE_QUANT_MODE": "auto"}):
                self.assertEqual(resolve_q([{"total_gb": 12.0}], unified_memory=False), "4bit")
                self.assertEqual(resolve_q([{"total_gb": 24.0}], unified_memory=False), "none")
                self.assertEqual(resolve_q([{"total_gb": 4.0}], unified_memory=False), "none")
                self.assertEqual(resolve_q([{"total_gb": 12.0}], unified_memory=True), "none")
        with mock.patch("importlib.util.find_spec", return_value=None):
            with mock.patch.dict(os.environ, {"SSENSE_QUANT_MODE": "auto"}):
                self.assertEqual(resolve_q([{"total_gb": 12.0}], unified_memory=False), "none")
            with mock.patch.dict(os.environ, {"SSENSE_QUANT_MODE": "4bit"}):
                self.assertEqual(resolve_q([{"total_gb": 12.0}], unified_memory=False), "none")

    def test_generate_audit_guards_none_eos_id_and_skips_merge_on_4bit(self):
        eng = _load_engine_class_and_helpers()
        cls = eng["ProductionAsyncEngine"]

        inst = object.__new__(cls)
        inst.compute_profile = "hybrid"
        inst.audit_adapter_path = "/models/audit"
        inst.chatbot_adapter_path = "/models/chat"
        inst.use_audit_adapter = True
        inst.merge_adapter = True
        inst.merge_adapter_name = "audit"
        inst._quant_mode = "4bit"

        calls = []

        class _FakePeft:
            @staticmethod
            def from_pretrained(base, path, adapter_name=None):
                calls.append(("from_pretrained", adapter_name))
                return types.SimpleNamespace(
                    config=types.SimpleNamespace(use_cache=False),
                    generation_config=base.generation_config,
                    eval=lambda: None,
                    load_adapter=lambda p, adapter_name=None: calls.append(("load_adapter", adapter_name)),
                )

        base_model = types.SimpleNamespace(
            config=types.SimpleNamespace(use_cache=False),
            generation_config=types.SimpleNamespace(temperature=0.7, top_p=0.9, top_k=50),
            eval=lambda: None,
        )
        inst._mount_adapters(base_model, _FakePeft)
        self.assertFalse(inst._adapter_merged)
        self.assertEqual(inst._loaded_adapters, ["audit", "chatbot"])

        # Now verify eos_token_id=None never lands in eos_ids.
        inst.backend = "transformers"
        inst._primary_device = "cpu"
        inst._lock = threading.Lock()
        inst._StoppingCriteriaList = list
        seen_kw = {}

        class _FakeTensor:
            shape = (1, 3)

            def to(self, dev):
                return self

        class _NoneEosTok:
            eos_token_id = None
            pad_token_id = 0

            def __call__(self, *a, **kw):
                return {"input_ids": _FakeTensor()}

            def convert_tokens_to_ids(self, tok):
                return None

            def decode(self, ids, skip_special_tokens=False):
                return '{"global_legal_reasoning":"ok","violations":[],"dpdp_trust_score":100,"subtlety_score":0}'

        inst.tokenizer = _NoneEosTok()
        inst.model = types.SimpleNamespace(
            set_adapter=lambda n: None,
            generate=lambda **kw: (seen_kw.update(kw), [[1, 2, 3, 4]])[1],
        )
        asyncio.run(inst.generate_audit("r-none", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", schema=_load_schema(), max_tokens=512))
        self.assertNotIn("eos_token_id", seen_kw)

    def test_engine_and_main_source_production_guards(self):
        eng_src = (SERVER_DIR / "engine.py").read_text(encoding="utf-8")
        self.assertNotIn("self.model.device", eng_src)
        self.assertIn("await self.engine.abort(request_id)", eng_src)
        self.assertIn('load_kwargs["device_map"] = {"": 0}', eng_src)
        self.assertIn("bnb_4bit_quant_type=\"nf4\"", eng_src)

        main_src = (SERVER_DIR / "main.py").read_text(encoding="utf-8")
        self.assertIn("SSENSE_ALLOW_LOCALHOST_ADMIN", main_src)
        self.assertIn("status_code = 200 if engine_ready else 503", main_src)
        self.assertIn("await sync_store.close()", main_src)
        self.assertIn("citations = [h[\"metadata\"] for h in _general_hits]", main_src)

    def test_multi_layer_pipeline_flag_wires_router_and_statutory_engine(self):
        scl = _load_audit_corrector()
        sec = _load_security_parts()
        srv = _load_main_parts("hybrid", include_os=True)

        async def _fake_gen(**kwargs):
            return json.dumps({
                "global_legal_reasoning": "Bucket checked.",
                "violations": [],
                "dpdp_trust_score": 100,
                "subtlety_score": 0,
            })

        srv.update({
            "AUDIT_MAX_TOKENS": 1024,
            "AUDIT_CHUNK_TIMEOUT_S": 2.0,
            "_audit_max_chunks_for_profile": lambda: 2,
            "_get_audit_chunk_semaphore": lambda: asyncio.Semaphore(2),
            "get_dpdp_schema": sec["get_dpdp_schema"],
            "validate_and_repair_report": sec["validate_and_repair_report"],
            "apply_statutory_compliance_layer": scl.apply_statutory_compliance_layer,
            "llm_engine": types.SimpleNamespace(generate_audit=_fake_gen),
        })
        policy = (
            "We collect your personal data and use it for order fulfillment. "
            "We retain your personal data indefinitely after account closure."
        )
        with mock.patch.dict(os.environ, {"SSENSE_USE_MULTI_LAYER": "1"}):
            report = asyncio.run(srv["_run_inference"]("shop.in", policy, raw_policy_for_scl=policy))
        self.assertEqual(report["coverage"]["pipeline_mode"], "multi_layer")
        self.assertEqual(report["audit_status"], "partial")
        self.assertEqual(report["chunks_total"], 5)
        self.assertEqual(report["chunks_audited"], 2)
        self.assertTrue(report["truncated"])
        self.assertIn("statutory_engine", report["coverage"]["layers_seen"])
        self.assertIn("slm", report["coverage"]["layers_seen"])

    def test_memory_orchestrator_fixes(self):
        from collections import deque as _deque
        env: Dict[str, Any] = {
            "__name__": "mo_parts",
            "asyncio": asyncio,
            "os": os,
            "time": __import__("time"),
            "deque": _deque,
            "audit_store": types.SimpleNamespace(),
            **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Tuple")},
        }
        _pull(
            SERVER_DIR / "memory_orchestrator.py",
            ["SlidingWindowRateLimiter", "StreamBroadcaster", "QueueSaturatedError", "InferenceQueue"],
            env,
        )

        # 1. SlidingWindowRateLimiter evicts expired keys
        rl = env["SlidingWindowRateLimiter"](limit=2, window=1)
        asyncio.run(rl.check("stale-user"))
        rl._reqs["stale-user"] = _deque([0.0])
        rl._last_evict = 0.0
        asyncio.run(rl.check("active-user"))
        self.assertNotIn("stale-user", rl._reqs)
        self.assertIn("active-user", rl._reqs)

        # 2. StreamBroadcaster caps history at MAX_HISTORY and ignores QueueFull
        sb = env["StreamBroadcaster"](max_history=5)
        for i in range(12):
            asyncio.run(sb.emit("token", f"t{i}"))
        self.assertEqual(len(sb._history), 5)
        q = asyncio.Queue(maxsize=1)
        q.put_nowait(("old", 0))
        sb._subs.append(q)
        asyncio.run(sb.emit("token", "overflow-safe"))  # must not raise QueueFull

        # 3. InferenceQueue releases semaphore permit on cancel before _in_flight increment
        iq = env["InferenceQueue"](max_concurrent=1, max_waiting=4, max_queue_wait_seconds=5.0)
        iq._in_flight = 0
        # Verify normal admit/release balances cleanly
        asyncio.run(iq.admit())
        self.assertEqual(iq.in_flight, 1)
        self.assertEqual(iq.waiting, 0)
        iq.release()
        self.assertEqual(iq.in_flight, 0)

        async def _cancel_during_wait():
            await iq.admit()  # holds the single slot
            task = asyncio.create_task(iq.admit())
            await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(iq.waiting, 0)
            self.assertEqual(iq.in_flight, 1)
            iq.release()
            self.assertEqual(iq.in_flight, 0)

        asyncio.run(_cancel_during_wait())

        # 4. Hot cache policy_hash check
        mo_src = (SERVER_DIR / "memory_orchestrator.py").read_text(encoding="utf-8")
        self.assertIn('"policy_hash": policy_hash', mo_src)
        self.assertIn('stored_hash = meta.get("policy_hash")', mo_src)
        self.assertIn("default_max_concurrent = 32 if profile_env in (\"gpu\", \"jetson\") else 1", mo_src)

    def test_patch_vllm_uses_find_spec_and_reports_zero_matches(self):
        patch_src = (SERVER_DIR / "patch_vllm.py").read_text(encoding="utf-8")
        self.assertNotIn("import os", patch_src)
        self.assertIn('importlib.util.find_spec("vllm")', patch_src)
        self.assertIn("0/{total} vLLM UVA patches matched", patch_src)

        spec = importlib.util.spec_from_file_location("patch_vllm_test", SERVER_DIR / "patch_vllm.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            vroot = Path(tmp)
            gpu_dir = vroot / "v1" / "worker" / "gpu"
            gpu_dir.mkdir(parents=True)
            (gpu_dir / "buffer_utils.py").write_text("# unrelated file\n", encoding="utf-8")
            (gpu_dir / "states.py").write_text("# unrelated file\n", encoding="utf-8")
            with mock.patch.object(mod, "_find_vllm_root", return_value=vroot):
                rc = mod.main()
            self.assertEqual(rc, 1)

    def test_requirements_includes_bitsandbytes(self):
        req = (SERVER_DIR / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("bitsandbytes>=0.45.0", req)


if __name__ == "__main__":
    unittest.main()
