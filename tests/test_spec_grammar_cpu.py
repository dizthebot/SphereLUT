"""Phase 0 CPU-Only Verification Suite for SphereLUT v2 (SpecGrammarLUT).

Covers all Phase 0 Ship Gates strictly on CPU (0 B GPU):
  1. Lean 4.36.0 Init-only SpecGrammarProof.lean (0 sorryAx, 0 Lean.ofReduceBool) +
     both failing negative controls (neg_false_ratio_mismatch_draft.lean, neg_false_jump_across_branch.lean).
  2. Zero external C++ DLL dependencies & zero #include directives in spherelut_sm89_decode.cu.
  3. >= 55 JSON-Schema + Regex Byte-DFA compilations & cross-boundary Canonical BPE tests
     (0 non-canonical token sequences, 0 dead ends, fail-closed on $ref/allOf/patternProperties/$defs/>4096 states).
  4. Exact CPU AVX-512 greedy parity (128/128 tokens, 0 mismatches, GEMV vs GEMM max_abs_logit_diff <= 1e-4)
     across fp16 + kvhist20 (including explicit kv_sink_tokens=4 straddle & stale-tail overwrite),
     unconstrained + JSON-Schema + CRANE (normal & forced max_think_tokens cutoff),
     Fused F+D vs Immediate-Prefill F vs Stepwise reference, plus SpeculativePairEngine & mips10 fallback.
  5. Mandatory failing negative controls (injected 1-stage gamma perturbation, injected off-by-one KV rollback)
     and HTTP --serve OpenAI response_format / HTTP 400 / KV-isolation tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from lattice_llm.codebooks import load_codebook

REPO_ROOT = Path(__file__).resolve().parents[1]
_EXE_SUFFIX = ".exe" if os.name == "nt" else ""


def _resolve_runtime_bin(name: str, env_key: str) -> Path:
    if env_p := os.environ.get(env_key):
        return Path(env_p)
    for base in (REPO_ROOT / "runtime" / "build", REPO_ROOT / "build", REPO_ROOT / "build" / "Release"):
        cand = base / f"{name}{_EXE_SUFFIX}"
        if cand.is_file():
            return cand
    return REPO_ROOT / "runtime" / "build" / f"{name}{_EXE_SUFFIX}"


CLI_EXE = _resolve_runtime_bin("spherelut-cli", "SPHERELUT_CLI_BIN")
BENCH_EXE = _resolve_runtime_bin("spherelut-bench", "SPHERELUT_BENCH_BIN")
CU_SRC = REPO_ROOT / "runtime" / "spherelut_sm89_decode.cu"
SLM_DIR = Path(
    os.environ.get(
        "SPHERELUT_SLM_DIR",
        r"C:\Antigravity\Research\lattice_llm_frontier\cache\stage5_slm",
    )
)
SLM_3B_K4 = SLM_DIR / "qwen25_3b_k4_5st_2.56b.slm"


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _find_qwen25_tokenizer_json() -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for model_dir in ("models--Qwen--Qwen2.5-7B", "models--Qwen--Qwen2.5-3B", "models--Qwen--Qwen2.5-1.5B"):
        snaps = hub / model_dir / "snapshots"
        if snaps.is_dir():
            for snap in sorted(snaps.iterdir()):
                cand = snap / "tokenizer.json"
                if cand.is_file():
                    return cand
    pytest.skip("Qwen2.5 tokenizer.json not found in local HuggingFace cache")


def _run_cli(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_cpu_env(),
        timeout=timeout,
        check=False,
    )


def _pe_imported_dlls(exe_path: Path) -> list[str]:
    """Pure-Python PE32+ import directory parser to verify zero external C++ DLLs."""
    data = exe_path.read_bytes()
    assert data[:2] == b"MZ"
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe_off : pe_off + 4] == b"PE\x00\x00"
    num_sections = struct.unpack_from("<H", data, pe_off + 6)[0]
    opt_hdr_size = struct.unpack_from("<H", data, pe_off + 20)[0]
    opt_off = pe_off + 24
    magic = struct.unpack_from("<H", data, opt_off)[0]
    assert magic == 0x20B, f"Expected PE32+ (0x20B), got {hex(magic)}"
    imp_rva, imp_size = struct.unpack_from("<II", data, opt_off + 112 + 8)
    if imp_rva == 0 or imp_size == 0:
        return []

    sec_off = opt_off + opt_hdr_size
    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        off = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, off + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int:
        for vaddr, span, rptr in sections:
            if vaddr <= rva < vaddr + span:
                return rptr + (rva - vaddr)
        raise ValueError(f"RVA {hex(rva)} out of section bounds")

    dlls: list[str] = []
    desc_off = rva_to_off(imp_rva)
    while True:
        orig_first, _, _, name_rva, first_thunk = struct.unpack_from("<IIIII", data, desc_off)
        if orig_first == 0 and name_rva == 0 and first_thunk == 0:
            break
        noff = rva_to_off(name_rva)
        end = data.index(b"\x00", noff)
        dlls.append(data[noff:end].decode("ascii", errors="replace").lower())
        desc_off += 20
    return dlls


# =============================================================================
# 1. Lean 4.36.0 Formal Proofs & Negative Controls
# =============================================================================


def test_lean_spec_grammar_proof_and_negative_controls() -> None:
    """Verify SpecGrammarProof.lean rc=0 (0 sorryAx, 0 Lean.ofReduceBool) and both neg_*.lean rc=1."""
    pos = subprocess.run(
        ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", "lean/SpecGrammarProof.lean"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert pos.returncode == 0, f"SpecGrammarProof.lean failed:\n{pos.stdout}\n{pos.stderr}"
    combined = pos.stdout + "\n" + pos.stderr
    assert "sorryAx" not in combined, f"Forbidden sorryAx found:\n{combined}"
    assert "Lean.ofReduceBool" not in combined, f"Forbidden native_decide found:\n{combined}"
    for thm in (
        "SpecGrammarLUT.masked_lk_step_exact_marginal",
        "SpecGrammarLUT.masked_lk_singleton_and_empty",
        "SpecGrammarLUT.masked_lk_multistep_exact",
        "SpecGrammarLUT.immediate_prefill_obs_equiv",
        "SpecGrammarLUT.fused_fd_obs_equiv",
        "SpecGrammarLUT.fused_fd_terminal_equiv",
        "SpecGrammarLUT.prefix_rms_squared_variance_conservation",
        "SpecGrammarLUT.kv_map_spec_rollback_invariance",
        "SpecGrammarLUT.kv_map_stale_tail_overwrite_safe",
    ):
        assert f"'{thm}' depends on axioms:" in combined, f"Missing #print axioms for {thm}"

    for neg_rel in (
        "lean/neg/neg_false_ratio_mismatch_draft.lean",
        "lean/neg/neg_false_jump_across_branch.lean",
    ):
        neg = subprocess.run(
            ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", neg_rel],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert neg.returncode == 1, f"Negative control {neg_rel} unexpectedly passed (rc={neg.returncode})!"


# =============================================================================
# 2. Mechanical Walls: Zero External DLLs & Zero #include in CUDA .cu
# =============================================================================


def _elf_imported_libs(exe_path: Path) -> list[str]:
    """Inspect ELF dynamic shared libraries via ldd on Linux/POSIX."""
    proc = subprocess.run(
        ["ldd", str(exe_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"ldd failed on {exe_path}:\n{proc.stderr}\n{proc.stdout}"
    libs: list[str] = []
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        token = line.split()[0]
        libs.append(Path(token).name.lower())
    return libs


def test_zero_external_dlls_and_zero_cu_includes() -> None:
    """Verify pure system-only binary imports (Windows PE / POSIX ELF) and zero #include in spherelut_sm89_decode.cu."""
    assert CLI_EXE.is_file(), f"Missing built binary: {CLI_EXE}"
    assert BENCH_EXE.is_file(), f"Missing built binary: {BENCH_EXE}"

    if os.name == "nt":
        allowed_system_prefixes = ("kernel32.dll", "ws2_32.dll", "advapi32.dll", "ucrtbase.dll", "api-ms-win-")
        for exe in (CLI_EXE, BENCH_EXE):
            dlls = _pe_imported_dlls(exe)
            assert len(dlls) > 0
            for d in dlls:
                assert d.startswith(allowed_system_prefixes), f"Unexpected external DLL in {exe.name}: {d}"
    else:
        allowed_posix_prefixes = (
            "libc.so",
            "libm.so",
            "libstdc++.so",
            "libgcc_s.so",
            "libpthread.so",
            "libdl.so",
            "librt.so",
            "ld-linux",
            "linux-vdso",
        )
        for exe in (CLI_EXE, BENCH_EXE):
            libs = _elf_imported_libs(exe)
            assert len(libs) > 0
            for lib in libs:
                assert lib.startswith(allowed_posix_prefixes), f"Unexpected external shared library in {exe.name}: {lib}"

    cu_text = CU_SRC.read_text(encoding="utf-8")
    inc_lines = [ln for ln in cu_text.splitlines() if re.match(r"^\s*#\s*include\b", ln)]
    assert inc_lines == [], f"Forbidden #include in spherelut_sm89_decode.cu: {inc_lines}"


# =============================================================================
# 3. >= 55 JSON-Schema + Regex Compilation & Cross-Boundary Canonical BPE Suite
# =============================================================================


def _build_55_schemas_and_regexes() -> list[tuple[str, str, str]]:
    """Return 55 diverse (name, kind['json'|'regex'], spec) cases covering all grammar constructs."""
    cases: list[tuple[str, str, str]] = []

    def add_json(name: str, obj: dict[str, Any]) -> None:
        cases.append((name, "json", json.dumps(obj, separators=(",", ":"))))

    # 1-10: Primitives & enums/consts
    add_json("prim_bool", {"type": "boolean"})
    add_json("prim_null", {"type": "null"})
    add_json("prim_int", {"type": "integer"})
    add_json("prim_int_nonneg", {"type": "integer", "minimum": 0})
    add_json("prim_int_neg", {"type": "integer", "maximum": -1})
    add_json("prim_int_bounded", {"type": "integer", "minimum": -5, "maximum": 10})
    add_json("prim_number", {"type": "number"})
    add_json("prim_number_nonneg", {"type": "number", "minimum": 0})
    add_json("prim_string", {"type": "string"})
    add_json("prim_string_nonempty", {"type": "string", "minLength": 1, "maxLength": 12})

    # 11-20: Enums, consts, string patterns, unions
    add_json("enum_status", {"enum": ["approved", "rejected", "pending", "escalated"]})
    add_json("enum_mixed", {"enum": ["ok", 0, 1, True, False, None]})
    add_json("const_obj", {"const": {"ok": True, "code": 200}})
    add_json("str_pat_iso_date", {"type": "string", "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"})
    add_json("str_pat_email", {"type": "string", "pattern": r"^[a-z]{3,8}@[a-z]{3,6}\.(com|org|io)$"})
    add_json("str_pat_hex", {"type": "string", "pattern": r"^0x[0-9a-f]{4,8}$"})
    add_json("str_pat_semver", {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+$"})
    add_json("str_pat_uuid_short", {"type": "string", "pattern": r"^[a-f0-9]{8}-[a-f0-9]{4}$"})
    add_json("union_str_null", {"type": ["string", "null"]})
    add_json("anyof_int_str", {"anyOf": [{"type": "integer"}, {"type": "string", "pattern": r"^[a-z]+$"}]})

    # 21-35: Flat & multi-token-key objects (exercises Jump-Forward & cross-boundary BPE!)
    add_json("obj_answer_int", {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]})
    add_json("obj_person", {"type": "object", "properties": {"name": {"type": "string", "minLength": 1}, "age": {"type": "integer", "minimum": 0}, "active": {"type": "boolean"}}, "required": ["name", "age", "active"]})
    add_json("obj_reasoning_answer", {"type": "object", "properties": {"reasoning": {"type": "string", "minLength": 1}, "answer": {"type": "integer"}}, "required": ["reasoning", "answer"]})
    add_json("obj_classification", {"type": "object", "properties": {"classification_label": {"enum": ["positive", "negative", "neutral"]}, "confidence_score": {"type": "number", "minimum": 0}}, "required": ["classification_label", "confidence_score"]})
    add_json("obj_neg_coords", {"type": "object", "properties": {"x": {"type": "integer", "maximum": -1}, "y": {"type": "integer", "maximum": -1}}, "required": ["x", "y"]})
    add_json("obj_empty_str_ok", {"type": "object", "properties": {"s": {"type": "string"}, "flag": {"type": "boolean"}}, "required": ["s", "flag"]})
    add_json("obj_optional_fields", {"type": "object", "properties": {"id": {"type": "integer"}, "note": {"type": "string"}, "tag": {"enum": ["a", "b"]}}, "required": ["id"]})
    add_json("obj_all_optional", {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}}})
    add_json("obj_generic", {"type": "object"})
    add_json("obj_oneof_val", {"type": "object", "properties": {"result": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "boolean"}]}}, "required": ["result"]})
    add_json("obj_tool_call", {"type": "object", "properties": {"tool": {"enum": ["search", "calc", "fetch"]}, "query": {"type": "string", "minLength": 1}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["tool", "query", "limit"]})
    add_json("obj_verdict", {"type": "object", "properties": {"verdict": {"enum": ["TRUSTED", "FALSE_CLAIM", "VACUOUS_CONTRADICTION"]}, "step_index": {"type": "integer", "minimum": 0}}, "required": ["verdict", "step_index"]})
    add_json("obj_sql_plan", {"type": "object", "properties": {"table": {"type": "string", "pattern": r"^[a-z_]+$"}, "limit": {"type": "integer", "minimum": 1}, "ascending": {"type": "boolean"}}, "required": ["table", "limit", "ascending"]})
    add_json("obj_http_resp", {"type": "object", "properties": {"status": {"enum": [200, 400, 404, 500]}, "body": {"type": "string"}}, "required": ["status", "body"]})
    add_json("obj_nullable_field", {"type": "object", "properties": {"error": {"type": ["string", "null"]}, "ok": {"type": "boolean"}}, "required": ["error", "ok"]})

    # 36-47: Nested objects & arrays (bounded, unbounded, tuples, nested)
    add_json("arr_ints", {"type": "array", "items": {"type": "integer"}})
    add_json("arr_ints_1_3", {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3})
    add_json("arr_empty_only", {"type": "array", "items": {"type": "integer"}, "minItems": 0, "maxItems": 0})
    add_json("arr_enums", {"type": "array", "items": {"enum": ["red", "green", "blue"]}, "minItems": 2, "maxItems": 4})
    add_json("arr_tuple", {"type": "array", "prefixItems": [{"type": "string", "pattern": r"^[a-z]+$"}, {"type": "integer"}, {"type": "boolean"}]})
    add_json("obj_with_arr", {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1, "maxItems": 3}}, "required": ["items"]})
    add_json("obj_nested_2", {"type": "object", "properties": {"meta": {"type": "object", "properties": {"version": {"type": "integer", "minimum": 1, "maximum": 9}, "env": {"enum": ["dev", "prod"]}}, "required": ["version", "env"]}, "ok": {"type": "boolean"}}, "required": ["meta", "ok"]})
    add_json("obj_nested_3", {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "object", "properties": {"c": {"type": "integer"}}, "required": ["c"]}}, "required": ["b"]}}, "required": ["a"]})
    add_json("obj_arr_objs", {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {"k": {"type": "string", "pattern": r"^[a-z]{2,5}$"}, "v": {"type": "integer"}}, "required": ["k", "v"]}, "minItems": 1, "maxItems": 2}}, "required": ["rows"]})
    add_json("obj_microore_claim", {"type": "object", "properties": {"variables": {"type": "array", "items": {"type": "string", "pattern": r"^[a-z]$"}, "minItems": 1, "maxItems": 3}, "assumptions": {"type": "array", "items": {"type": "string", "minLength": 3}, "minItems": 1, "maxItems": 2}, "conclusion": {"type": "string", "minLength": 3}, "answer": {"type": "integer"}}, "required": ["variables", "assumptions", "conclusion", "answer"]})
    add_json("obj_math_bool", {"type": "object", "properties": {"is_valid": {"type": "boolean"}, "answer": {"type": "integer"}}, "required": ["is_valid", "answer"]})
    add_json("obj_long_keys", {"type": "object", "properties": {"quantitative_verification_summary": {"type": "string", "minLength": 1}, "final_numerical_result": {"type": "integer"}}, "required": ["quantitative_verification_summary", "final_numerical_result"]})

    # 48-55: Standalone regular expressions
    cases.extend([
        ("rx_digits", "regex", r"^[0-9]{1,6}$"),
        ("rx_ident", "regex", r"^[a-zA-Z_][a-zA-Z0-9_]{0,12}$"),
        ("rx_ipv4_simple", "regex", r"^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$"),
        ("rx_kv_pair", "regex", r"^[a-z]{2,6}=(true|false|[0-9]{1,4})$"),
        ("rx_phone", "regex", r"^\+1-[0-9]{3}-[0-9]{3}-[0-9]{4}$"),
        ("rx_hex_color", "regex", r"^#[0-9A-F]{6}$"),
        ("rx_alt_words", "regex", r"^(alpha|beta|gamma|delta)-[0-9]{2}$"),
        ("rx_signed_float", "regex", r"^-?[0-9]+(\.[0-9]{1,3})?$"),
    ])
    assert len(cases) >= 55
    return cases


def test_55_schemas_and_regexes_canonical_bpe_and_fail_closed() -> None:
    """Verify >= 55 JSON-Schema & regex compilations, 0 non-canonical BPE walks, and fail-closed errors."""
    tok_json = _find_qwen25_tokenizer_json()
    cases = _build_55_schemas_and_regexes()

    for idx, (name, kind, spec) in enumerate(cases):
        flag = "--json-schema" if kind == "json" else "--regex"
        proc = _run_cli(["--grammar-check", "--tokenizer", str(tok_json), flag, spec, "--seed", str(100 + idx)])
        assert proc.returncode == 0, f"Schema {name} failed:\n{proc.stderr}"
        info = json.loads(proc.stdout)
        assert info["status"] == "ok"
        assert 1 <= info["dfa_states"] <= 4096, f"{name} dfa_states={info['dfa_states']}"
        assert info["walk_dead_end"] is False, f"{name} hit canonical BPE dead end! info={info}"
        assert info["walk_ok"] is True, f"{name} walk did not terminate cleanly: {info}"
        assert info["walk_canonical_exact"] is True, f"{name} emitted non-canonical BPE sequence: {info}"
        assert info["walk_dfa_valid"] is True, f"{name} walk failed DFA check: {info}"
        if kind == "json":
            parsed = json.loads(info["walk_json"])
            assert parsed is not None or name in ("prim_null", "enum_mixed", "union_str_null")
        # Verify Jump-Forward activates on multi-key object schemas!
        if name == "obj_reasoning_answer":
            assert info["init_forced_len"] >= 3, f"Expected Jump-Forward on {{\"reasoning\":...}}, got {info}"
            assert info["init_forced_text"].startswith('{"reasoning'), info

    # Fail-closed unsupported keywords & state explosion (> 4096 states)
    bad_cases = [
        ("ref", "--json-schema", '{"$ref":"#/$defs/A"}'),
        ("allOf", "--json-schema", '{"allOf":[{"type":"string"}]}'),
        ("patternProperties", "--json-schema", '{"type":"object","patternProperties":{"^a":{"type":"integer"}}}'),
        ("defs", "--json-schema", '{"$defs":{"x":{"type":"integer"}},"type":"integer"}'),
        ("malformed", "--json-schema", '{"type": "object",'),
        ("state_explosion", "--regex", "^(a|b)*a(a|b){12}$"),  # 2^13 = 8192 > 4096 states!
    ]
    for name, flag, spec in bad_cases:
        proc = _run_cli(["--grammar-check", "--tokenizer", str(tok_json), flag, spec])
        assert proc.returncode != 0, f"Expected fail-closed rejection for {name}, got rc=0: {proc.stdout}"


def test_crane_cutoff_grammar_check() -> None:
    """Verify CRANE grammar-check deterministically triggers </think>\\n Jump-Forward cutoff and valid canonical JSON."""
    tok_json = _find_qwen25_tokenizer_json()
    schema = json.dumps({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
    })
    proc = _run_cli([
        "--grammar-check",
        "--tokenizer", str(tok_json),
        "--json-schema", schema,
        "--crane",
        "--max-think-tokens", "6",
        "--n-predict", "64",
        "--seed", "77",
    ])
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout)
    assert "</think>\n" in info["walk_text"], f"CRANE cutoff missing </think>\\n: {info}"
    assert info["walk_ok"] is True
    assert info["walk_canonical_exact"] is True
    assert info["walk_dfa_valid"] is True
    parsed = json.loads(info["walk_json"])
    assert isinstance(parsed["answer"], int)


# =============================================================================
# 4. Real 3B 5x K(4) CPU AVX-512 Parity (128/128, fp16 + kvhist20, Sink Straddle,
#    JSON-Schema, CRANE, Negative Controls, & HTTP --serve)
# =============================================================================


def test_cpu_avx512_3b_k4_parity_128_and_negative_controls() -> None:
    """Phase 0 CPU Ship Gate on real qwen25_3b_k4_5st_2.56b.slm:
    - GEMV vs GEMM max_abs_logit_diff <= 1e-4 (fp16 & kvhist20, unsplit & two-pointer split d=2)
    - 128/128 exact greedy token parity (0 mismatches) across fp16 & kvhist20 with kv_sink_tokens=4 straddle
    - Stepwise vs Fused F+D vs Immediate-Prefill F exact parity on JSON-Schema & CRANE (normal & forced cutoff)
    - Mandatory failing negative controls (gamma perturbation & off-by-one KV rollback fail parity!)
    """
    if not SLM_3B_K4.is_file():
        pytest.skip(f"Missing real 3B K(4) checkpoint: {SLM_3B_K4}")
    tok_json = _find_qwen25_tokenizer_json()

    # 1. GEMV vs batched verify GEMM logit parity (includes sink straddle across pos 0..7!)
    # Prompt IDs of length 7 -> straddles kv_sink_tokens=4 on kvhist20!
    gemm_ids = "151644,8948,198,2610,525,264,10950"
    for kv_mode in ("fp16", "kvhist20"):
        for d_st in (0, 2):
            p = _run_cli([
                "--model", str(SLM_3B_K4),
                "--backend", "cpu",
                "--lut-mode", "fp32",
                "--kv-mode", kv_mode,
                "--draft-stages", str(d_st),
                "--prompt-ids", gemm_ids,
                "--verify-gemm-parity",
                "--threads", "8",
            ])
            assert p.returncode == 0, f"verify-gemm-parity failed ({kv_mode}, d={d_st}): {p.stderr}"
            rep = json.loads(p.stdout)
            assert rep["max_abs_logit_diff"] <= 1e-4, f"{kv_mode} d={d_st} diff={rep['max_abs_logit_diff']}"
            assert rep["argmax_mismatches"] == 0, f"{kv_mode} d={d_st} argmax_mismatches={rep['argmax_mismatches']}"

    # 2. Exact 128/128 greedy parity (0 mismatches) across BOTH fp16 AND kvhist20
    # Use a 2-token prompt [151644, 8948] so pos_start=2 STRADDLES kv_sink_tokens=4 during the very first
    # F+D verify batch (slots 2, 3 -> sink FP16; slots 4, 5, 6 -> quantized kvhist20)!
    # Reuse loaded model via --batch-prompts to stay fast!
    schema_obj = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string", "minLength": 1},
            "answer": {"type": "integer"},
        },
        "required": ["reasoning", "answer"],
    }
    crane_schema = json.dumps(
        {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
        separators=(",", ":"),
    )

    with tempfile.TemporaryDirectory(prefix="spherelut_p0_cpu_") as td:
        tdir = Path(td)
        # Reference batch (d=0, K=0, jump_forward=False -> pure stepwise reference!)
        ref_jsonl = tdir / "ref.jsonl"
        ref_rows = [
            {"prompt_ids": [151644, 8948], "n_predict": 128, "draft_k": 0, "ignore_eos": True},
            {"prompt": "Return JSON with reasoning and answer for 7+5.", "chat_template": True, "json_schema": schema_obj, "n_predict": 48, "draft_k": 0, "enable_jump_forward": False},
            {"prompt": "Think briefly then output answer for 12*3.", "chat_template": True, "json_schema": json.loads(crane_schema), "crane": True, "max_think_tokens": 8, "n_predict": 32, "draft_k": 0, "enable_jump_forward": False},
        ]
        ref_jsonl.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")

        # Speculative batch (d=2, L_draft=18, K=4 -> Fused F+D AND Immediate-Prefill F ablation!)
        spec_jsonl = tdir / "spec.jsonl"
        spec_rows = [
            {"prompt_ids": [151644, 8948], "n_predict": 128, "draft_k": 4, "ignore_eos": True},
            {"prompt": "Return JSON with reasoning and answer for 7+5.", "chat_template": True, "json_schema": schema_obj, "n_predict": 48, "draft_k": 4, "enable_jump_forward": True, "force_immediate_prefill": False},
            {"prompt": "Think briefly then output answer for 12*3.", "chat_template": True, "json_schema": json.loads(crane_schema), "crane": True, "max_think_tokens": 8, "n_predict": 32, "draft_k": 4, "enable_jump_forward": True},
            {"prompt": "Return JSON with reasoning and answer for 7+5.", "chat_template": True, "json_schema": schema_obj, "n_predict": 48, "draft_k": 4, "enable_jump_forward": True, "force_immediate_prefill": True},
        ]
        spec_jsonl.write_text("\n".join(json.dumps(r) for r in spec_rows) + "\n", encoding="utf-8")

        ref_by_kv: dict[str, list[dict[str, object]]] = {}
        for kv_mode in ("fp16", "kvhist20"):
            p_ref = _run_cli([
                "--model", str(SLM_3B_K4),
                "--tokenizer", str(tok_json),
                "--backend", "cpu",
                "--lut-mode", "i16",
                "--kv-mode", kv_mode,
                "--draft-stages", "0",
                "--batch-prompts", str(ref_jsonl),
                "--threads", "8",
            ], timeout=300)
            assert p_ref.returncode == 0, f"Ref batch failed ({kv_mode}): {p_ref.stderr}"
            ref_out = [json.loads(ln) for ln in p_ref.stdout.splitlines() if ln.strip()]
            ref_by_kv[kv_mode] = ref_out

            p_spec = _run_cli([
                "--model", str(SLM_3B_K4),
                "--tokenizer", str(tok_json),
                "--backend", "cpu",
                "--lut-mode", "i16",
                "--kv-mode", kv_mode,
                "--draft-stages", "2",
                "--draft-layers", "18",
                "--batch-prompts", str(spec_jsonl),
                "--threads", "8",
            ], timeout=300)
            assert p_spec.returncode == 0, f"Spec batch failed ({kv_mode}): {p_spec.stderr}"
            spec_out = [json.loads(ln) for ln in p_spec.stdout.splitlines() if ln.strip()]

            # Row 0: 128/128 unconstrained greedy parity (straddles kv_sink_tokens=4!)
            assert len(ref_out[0]["generated_ids"]) == 128
            assert spec_out[0]["generated_ids"] == ref_out[0]["generated_ids"], (
                f"{kv_mode} 128/128 unconstrained parity mismatch!"
            )
            assert spec_out[0]["draft_proposed"] > 0

            # Row 1: JSON-Schema Fused F+D == Stepwise reference (0 mismatches, valid JSON, canonical BPE!)
            assert spec_out[1]["generated_ids"] == ref_out[1]["generated_ids"], (
                f"{kv_mode} JSON-Schema Fused F+D mismatch!"
            )
            assert spec_out[1]["forced_jumped"] >= 3
            assert spec_out[1]["sparse_lm_head_calls"] >= 0
            # Verify Immediate-Prefill F (Row 3) also matches Stepwise reference (Row 1) identically!
            assert spec_out[3]["generated_ids"] == ref_out[1]["generated_ids"], (
                f"{kv_mode} JSON-Schema Immediate-Prefill F mismatch!"
            )
            if spec_out[1]["hit_eos"]:
                parsed = json.loads(spec_out[1]["generated_text"])
                assert isinstance(parsed["reasoning"], str) and isinstance(parsed["answer"], int)

            # Row 2: CRANE forced max_think_tokens=8 cutoff == Stepwise reference identically!
            assert spec_out[2]["generated_ids"] == ref_out[2]["generated_ids"], (
                f"{kv_mode} CRANE parity mismatch!"
            )
            assert "</think>\n" in spec_out[2]["generated_text"]
            after_think = spec_out[2]["generated_text"].split("</think>", 1)[1].strip()
            if spec_out[2]["hit_eos"]:
                parsed_c = json.loads(after_think)
                assert isinstance(parsed_c["answer"], int)

            # Verify 0 non-canonical BPE emissions on JSON output via --tokenize-only!
            if kv_mode == "fp16":
                tok_chk = _run_cli([
                    "--tokenize-only",
                    "--tokenizer", str(tok_json),
                    "--prompt", spec_out[1]["generated_text"],
                ])
                assert tok_chk.returncode == 0
                re_ids = json.loads(tok_chk.stdout)["ids"]
                assert re_ids == spec_out[1]["generated_ids"], "Non-canonical BPE emission detected!"

            # 3. Mandatory Failing Negative Controls (on fp16)
            if kv_mode == "fp16":
                # Neg Control A: Injected 1-stage gamma perturbation MUST fail parity!
                p_neg_g = _run_cli([
                    "--model", str(SLM_3B_K4),
                    "--backend", "cpu",
                    "--lut-mode", "i16",
                    "--kv-mode", "fp16",
                    "--draft-stages", "2",
                    "--draft-layers", "18",
                    "--draft-k", "4",
                    "--debug-perturb-gamma", "0.25",
                    "--prompt-ids", "151644,8948",
                    "--n-predict", "32",
                    "--threads", "8",
                ])
                assert p_neg_g.returncode == 0, p_neg_g.stderr
                neg_g_ids = json.loads(p_neg_g.stdout)["generated_ids"]
                assert neg_g_ids != ref_out[0]["generated_ids"][:32], "Gamma-perturbation neg control did NOT fail parity!"

                # Neg Control B: Injected off-by-one KV rollback MUST fail parity!
                p_neg_kv = _run_cli([
                    "--model", str(SLM_3B_K4),
                    "--backend", "cpu",
                    "--lut-mode", "i16",
                    "--kv-mode", "fp16",
                    "--draft-stages", "2",
                    "--draft-layers", "18",
                    "--draft-k", "4",
                    "--debug-rollback-offset", "-1",
                    "--prompt-ids", "151644,8948",
                    "--n-predict", "32",
                    "--threads", "8",
                ])
                assert p_neg_kv.returncode == 0, p_neg_kv.stderr
                neg_kv_ids = json.loads(p_neg_kv.stdout)["generated_ids"]
                assert neg_kv_ids != ref_out[0]["generated_ids"][:32], "Off-by-one KV rollback neg control did NOT fail parity!"

        # 4. mips10 sparse fallback safety test: schema whose allowed tokens lie strictly outside
        #    unconstrained mips10 top-512 MUST produce 100% legal exact-BF16 output (0 crash/NaN)!
        rare_schema = json.dumps({"enum": ["___ZQX_RARE_FALLBACK_TOKEN_987654___"]})
        p_mips = _run_cli([
            "--model", str(SLM_3B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cpu",
            "--lut-mode", "i16",
            "--head-mode", "mips10",
            "--json-schema", rare_schema,
            "--no-jump-forward",
            "--prompt", "Hello",
            "--n-predict", "24",
            "--threads", "8",
        ])
        assert p_mips.returncode == 0, f"mips10 sparse fallback failed: {p_mips.stderr}"
        assert json.loads(p_mips.stdout.strip()) == "___ZQX_RARE_FALLBACK_TOKEN_987654___"

        # Wide-mask |M| > 1024 mips10 fallback test (pattern admitting >1024 weird ASCII tokens)
        wide_rare_schema = json.dumps({"type": "string", "pattern": r"^[~^`|_]{3,8}$"})
        p_mips_w = _run_cli([
            "--model", str(SLM_3B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cpu",
            "--lut-mode", "i16",
            "--head-mode", "mips10",
            "--json-schema", wide_rare_schema,
            "--prompt", "Hello",
            "--n-predict", "16",
            "--threads", "8",
        ])
        assert p_mips_w.returncode == 0, f"mips10 wide fallback failed: {p_mips_w.stderr}"
        w_val = json.loads(p_mips_w.stdout.strip())
        assert re.fullmatch(r"[~^`|_]{3,8}", w_val) is not None, f"Invalid wide fallback output: {w_val!r}"

        # 5. SpeculativePairEngine CPU exact parity test (--draft-model using 3B MS8D draft vs 3B K4 target!)
        slm_3b_ms8d = SLM_3B_K4.parent / "qwen25_3b_ms8d_2.06b_qat.slm"
        if slm_3b_ms8d.is_file():
            p_pair = _run_cli([
                "--model", str(SLM_3B_K4),
                "--draft-model", str(slm_3b_ms8d),
                "--tokenizer", str(tok_json),
                "--backend", "cpu",
                "--lut-mode", "i16",
                "--kv-mode", "fp16",
                "--draft-k", "4",
                "--prompt-ids", "151644,8948",
                "--n-predict", "32",
                "--threads", "8",
            ])
            assert p_pair.returncode == 0, f"SpeculativePairEngine CPU failed: {p_pair.stderr}"
            pair_out = json.loads(p_pair.stdout)
            fp16_ref_ids = ref_by_kv["fp16"][0]["generated_ids"]
            assert isinstance(fp16_ref_ids, list)
            assert pair_out["generated_ids"] == fp16_ref_ids[:32], (
                "SpeculativePairEngine CPU greedy parity mismatch!"
            )


def test_http_serve_response_format_400_and_kv_isolation() -> None:
    """Verify --serve OpenAI response_format, CRANE, HTTP 400 on unsupported schemas, and 0 KV leakage."""
    if not SLM_3B_K4.is_file():
        pytest.skip(f"Missing real 3B K(4) checkpoint: {SLM_3B_K4}")
    tok_json = _find_qwen25_tokenizer_json()

    # Pick an ephemeral free localhost port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    srv = subprocess.Popen(
        [
            str(CLI_EXE),
            "--model", str(SLM_3B_K4),
            "--tokenizer", str(tok_json),
            "--backend", "cpu",
            "--lut-mode", "i16",
            "--draft-stages", "2",
            "--draft-layers", "18",
            "--draft-k", "3",
            "--threads", "8",
            "--serve",
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=_cpu_env(),
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(120):
            if srv.poll() is not None:
                break
            try:
                with opener.open(f"{base}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        assert ready, f"HTTP server failed to start:\n{srv.stderr.read() if srv.stderr else ''}"

        def post_chat(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(req, timeout=120.0) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as he:
                return he.code, json.loads(he.read().decode("utf-8"))

        # 1. HTTP 400 on unsupported $ref and state-explosion > 4096 regex
        st_ref, err_ref = post_chat({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"$ref": "#/$defs/X"}}},
        })
        assert st_ref == 400, f"Expected HTTP 400 for $ref, got {st_ref}: {err_ref}"

        st_exp, err_exp = post_chat({
            "messages": [{"role": "user", "content": "hi"}],
            "regex": "^(a|b)*a(a|b){12}$",
        })
        assert st_exp == 400, f"Expected HTTP 400 for state explosion, got {st_exp}: {err_exp}"

        # 2. Valid response_format json_schema + CRANE + KV isolation check (identical repeat!)
        good_payload = {
            "messages": [{"role": "user", "content": "Compute 9 + 4 and return integer answer."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "crane": True,
            "max_think_tokens": 6,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "math_ans",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                    },
                },
            },
        }
        st1, body1 = post_chat(good_payload)
        assert st1 == 200, f"Expected 200, got {st1}: {body1}"
        c1 = body1["choices"][0]["message"]["content"]
        assert "</think>\n" in c1
        parsed1 = json.loads(c1.split("</think>", 1)[1].strip())
        assert isinstance(parsed1["answer"], int)

        # Interleave a completely different request, then repeat good_payload -> must match c1 bit-for-bit!
        st_mid, _ = post_chat({
            "messages": [{"role": "user", "content": "Write a poem about Mars."}],
            "max_tokens": 12,
            "temperature": 0.0,
        })
        assert st_mid == 200

        st2, body2 = post_chat(good_payload)
        assert st2 == 200
        assert body2["choices"][0]["message"]["content"] == c1, "Cross-request KV leakage detected!"
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()


# =============================================================================
# 5. Fast Zero-Cache Synthetic CPU End-to-End Test (Runs Unconditionally on CI)
# =============================================================================


def _write_synthetic_bpe_tokenizer(tok_path: Path) -> int:
    """Create a minimal GPT-2/Qwen2.5 byte-level BPE tokenizer.json with multi-byte merges + EOS."""
    vocab: dict[str, int] = {}
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    for b in range(256):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        vocab[chr(cp)] = b

    merges: list[str] = [
        "a n",
        "an s",
        "ans w",
        "answ e",
        "answe r",
        "t r",
        "tr u",
        "tru e",
        "f a",
        "fa l",
        "fal s",
        "fals e",
        "o k",
        "v a",
        "va l",
        "val u",
        "valu e",
        '{ "',
        '" :',
    ]
    next_id = 256
    for m in merges:
        a, b = m.split(" ")
        vocab[a + b] = next_id
        next_id += 1

    im_start_id = next_id
    im_end_id = next_id + 1
    vocab_size = im_end_id + 1
    tok_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [
                    {"id": im_start_id, "content": "<|im_start|>", "special": True},
                    {"id": im_end_id, "content": "<|im_end|>", "special": True},
                ],
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return vocab_size


def _export_synthetic_k4_slm(
    work_dir: Path,
    slm_path: Path,
    *,
    vocab_size: int,
    m_stages: int,
    seed: int,
    with_kvhist: bool,
) -> None:
    """Build and export a tiny valid K(4) .slm v1 checkpoint on CPU with zero external downloads."""
    work_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hidden_size = 256
    inter_size = 512
    num_layers = 2
    num_q_heads = 2
    num_kv_heads = 1
    head_dim = 128
    group_size = 128
    mlp_fwht_block = 512
    d_block = 16

    cb_raw, _ = load_codebook("K4")
    cb = cb_raw.detach().cpu().to(torch.float32).contiguous()
    gammas = torch.tensor([0.75**i for i in range(m_stages)], dtype=torch.float32)

    signs_mlp = torch.where(torch.randint(0, 2, (inter_size,), generator=gen) == 0, -1.0, 1.0).to(torch.float32)
    embed_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    lm_head_w = (torch.randn((vocab_size, hidden_size), generator=gen) * 0.15).to(torch.bfloat16)
    final_norm = (1.0 + torch.randn((hidden_size,), generator=gen) * 0.05).to(torch.float32)

    tensors: dict[str, torch.Tensor] = {
        "shared_codebook": cb,
        "shared_gammas": gammas,
        "signs_mlp": signs_mlp,
        "embed_tokens.weight": embed_w,
        "lm_head.weight": lm_head_w,
        "model.norm.weight": final_norm,
    }
    proj_specs = [
        ("q_proj", num_q_heads * head_dim, hidden_size, True),
        ("k_proj", num_kv_heads * head_dim, hidden_size, True),
        ("v_proj", num_kv_heads * head_dim, hidden_size, True),
        ("o_proj", hidden_size, num_q_heads * head_dim, False),
        ("gate_proj", inter_size, hidden_size, False),
        ("up_proj", inter_size, hidden_size, False),
        ("down_proj", hidden_size, inter_size, False),
    ]
    for l_idx in range(num_layers):
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = (
            1.0 + torch.randn((hidden_size,), generator=gen) * 0.05
        ).to(torch.float32)
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = (
            1.0 + torch.randn((hidden_size,), generator=gen) * 0.05
        ).to(torch.float32)
        for pname, m_out, k_in, has_bias in proj_specs:
            codes = torch.randint(0, 256, (m_out, k_in // d_block, m_stages), generator=gen, dtype=torch.uint8)
            raw_scales = torch.empty((m_out, k_in // group_size), dtype=torch.float32).uniform_(
                0.02, 0.08, generator=gen
            )
            sc_fp8 = raw_scales.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            tensors[f"layers.{l_idx}.{pname}.codes"] = codes
            tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = sc_fp8.view(torch.uint8).contiguous()
            tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_fp8.to(torch.float16)
            if has_bias:
                b_scale = 6.0 if pname == "k_proj" else 0.2
                tensors[f"layers.{l_idx}.{pname}.bias"] = (torch.randn((m_out,), generator=gen) * b_scale).to(
                    torch.float32
                )

    pw_path = work_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": f"synthetic/Qwen2.5-Tiny-k4-{m_stages}st",
        "run_id": f"test_synth_k4_{m_stages}st",
        "codebook_name": f"K4-{m_stages}st" if m_stages != 4 else "K4",
        "m_stages": m_stages,
        "group_size": group_size,
        "d_block": d_block,
        "bpd_eff": (8.0 * m_stages) / float(d_block) + 8.0 / float(group_size),
        "mlp_fwht_block": mlp_fwht_block,
        "quarot_seed": 1337,
        "config": {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": inter_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_q_heads,
            "num_key_value_heads": num_kv_heads,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": False,
        },
        "files": {
            "packed_weights.safetensors": {
                "sha256": pw_sha,
                "bytes": pw_path.stat().st_size,
            }
        },
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    exporter = REPO_ROOT / "scripts" / "export_slm_checkpoint.py"
    cmd = [
        sys.executable,
        str(exporter),
        "--ckpt",
        str(work_dir),
        "--out",
        str(slm_path),
        "--device",
        "cpu",
    ]
    if not with_kvhist:
        cmd.append("--no-with-kvhist")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, f"Synthetic .slm export failed:\n{proc.stdout}\n{proc.stderr}"


def test_synthetic_zero_cache_grammar_crane_and_spec_pair_cpu(tmp_path: Path) -> None:
    """Fast zero-cache CI test exercising grammar_engine.hpp, CRANE, and SpeculativePairEngine end-to-end on CPU."""
    assert CLI_EXE.is_file(), f"Missing built CLI binary: {CLI_EXE}"
    tok_path = tmp_path / "tokenizer.json"
    vocab_size = _write_synthetic_bpe_tokenizer(tok_path)

    schema_obj = {
        "type": "object",
        "properties": {
            "answer": {"type": "integer", "minimum": 0, "maximum": 99},
            "ok": {"type": "boolean"},
        },
        "required": ["answer", "ok"],
    }
    schema_str = json.dumps(schema_obj, separators=(",", ":"))

    # 1. --grammar-check (valid JSON-Schema + regex + fail-closed $ref & DFA state explosion)
    p_chk = _run_cli(["--grammar-check", "--tokenizer", str(tok_path), "--json-schema", schema_str, "--seed", "7"])
    assert p_chk.returncode == 0, p_chk.stderr
    chk = json.loads(p_chk.stdout)
    assert chk["status"] == "ok"
    assert chk["walk_ok"] is True
    assert chk["walk_canonical_exact"] is True
    assert chk["walk_dfa_valid"] is True
    assert chk["init_forced_len"] >= 2
    parsed_walk = json.loads(chk["walk_json"])
    assert isinstance(parsed_walk["answer"], int) and isinstance(parsed_walk["ok"], bool)

    p_rx = _run_cli(["--grammar-check", "--tokenizer", str(tok_path), "--regex", r"^(true|false)-[0-9]{2}$"])
    assert p_rx.returncode == 0, p_rx.stderr
    assert json.loads(p_rx.stdout)["walk_dfa_valid"] is True

    for flag, bad_spec in (
        ("--json-schema", '{"$ref":"#/$defs/A"}'),
        ("--regex", "^(a|b)*a(a|b){12}$"),
    ):
        p_bad = _run_cli(["--grammar-check", "--tokenizer", str(tok_path), flag, bad_spec])
        assert p_bad.returncode != 0, f"Expected fail-closed rejection for {bad_spec}"

    # 2. Export tiny synthetic target (K4 4st + kvhist20) and draft (K4 2st) .slm v1 checkpoints
    target_slm = tmp_path / "target_k4_4st.slm"
    draft_slm = tmp_path / "draft_k4_2st.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_target", target_slm, vocab_size=vocab_size, m_stages=4, seed=2026, with_kvhist=True
    )
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_draft", draft_slm, vocab_size=vocab_size, m_stages=2, seed=4099, with_kvhist=True
    )

    # 3. GEMV vs batched verify GEMM parity (fp16 & kvhist20 straddling kv_sink_tokens=4)
    for kv_mode in ("fp16", "kvhist20"):
        p_gp = _run_cli([
            "--model", str(target_slm),
            "--backend", "cpu",
            "--lut-mode", "fp32",
            "--kv-mode", kv_mode,
            "--prompt-ids", "72,101,108,108,111,33",
            "--verify-gemm-parity",
            "--threads", "2",
        ])
        assert p_gp.returncode == 0, f"verify-gemm-parity failed ({kv_mode}): {p_gp.stderr}"
        gp = json.loads(p_gp.stdout)
        assert gp["max_abs_logit_diff"] <= 1e-4, gp
        assert gp["argmax_mismatches"] == 0, gp

    # 4. End-to-end greedy parity: Stepwise vs Self-Spec vs SpeculativePairEngine across free/JSON/CRANE
    ref_jsonl = tmp_path / "ref.jsonl"
    ref_rows = [
        {"prompt_ids": [72, 101], "n_predict": 24, "draft_k": 0, "ignore_eos": True},
        {"prompt": "Compute", "json_schema": schema_obj, "n_predict": 32, "draft_k": 0, "enable_jump_forward": False},
        {"prompt": "Think", "json_schema": schema_obj, "crane": True, "max_think_tokens": 4, "n_predict": 40, "draft_k": 0, "enable_jump_forward": False},
    ]
    ref_jsonl.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")

    spec_jsonl = tmp_path / "spec.jsonl"
    spec_rows = [
        {"prompt_ids": [72, 101], "n_predict": 24, "draft_k": 2, "ignore_eos": True},
        {"prompt": "Compute", "json_schema": schema_obj, "n_predict": 32, "draft_k": 2, "enable_jump_forward": True, "force_immediate_prefill": False},
        {"prompt": "Think", "json_schema": schema_obj, "crane": True, "max_think_tokens": 4, "n_predict": 40, "draft_k": 2, "enable_jump_forward": True},
        {"prompt": "Compute", "json_schema": schema_obj, "n_predict": 32, "draft_k": 2, "enable_jump_forward": True, "force_immediate_prefill": True},
    ]
    spec_jsonl.write_text("\n".join(json.dumps(r) for r in spec_rows) + "\n", encoding="utf-8")

    for kv_mode in ("fp16", "kvhist20"):
        p_ref = _run_cli([
            "--model", str(target_slm),
            "--tokenizer", str(tok_path),
            "--backend", "cpu",
            "--lut-mode", "fp32",
            "--kv-mode", kv_mode,
            "--batch-prompts", str(ref_jsonl),
            "--threads", "2",
        ])
        assert p_ref.returncode == 0, p_ref.stderr
        ref_out = [json.loads(ln) for ln in p_ref.stdout.splitlines() if ln.strip()]

        # 4a. SpeculativePairEngine (--draft-model) exact parity on free + JSON Fused F+D + CRANE + Immediate-Prefill F
        p_pair = _run_cli([
            "--model", str(target_slm),
            "--draft-model", str(draft_slm),
            "--tokenizer", str(tok_path),
            "--backend", "cpu",
            "--lut-mode", "fp32",
            "--kv-mode", kv_mode,
            "--batch-prompts", str(spec_jsonl),
            "--threads", "2",
        ])
        assert p_pair.returncode == 0, p_pair.stderr
        pair_out = [json.loads(ln) for ln in p_pair.stdout.splitlines() if ln.strip()]

        assert len(ref_out[0]["generated_ids"]) == 24
        assert pair_out[0]["generated_ids"] == ref_out[0]["generated_ids"], f"{kv_mode} SpecPair free mismatch"
        assert pair_out[0]["draft_proposed"] > 0
        assert pair_out[1]["generated_ids"] == ref_out[1]["generated_ids"], f"{kv_mode} SpecPair Fused F+D mismatch"
        assert pair_out[1]["forced_jumped"] >= 2
        assert pair_out[3]["generated_ids"] == ref_out[1]["generated_ids"], f"{kv_mode} SpecPair Immediate-Prefill F mismatch"
        assert pair_out[2]["generated_ids"] == ref_out[2]["generated_ids"], f"{kv_mode} SpecPair CRANE mismatch"
        assert "</think>\n" in pair_out[2]["generated_text"]

        if kv_mode == "fp16":
            # Verify canonical JSON & 0 non-canonical BPE re-tokenization
            if pair_out[1]["hit_eos"]:
                parsed = json.loads(pair_out[1]["generated_text"])
                assert isinstance(parsed["answer"], int) and isinstance(parsed["ok"], bool)
            tok_chk = _run_cli([
                "--tokenize-only",
                "--tokenizer", str(tok_path),
                "--prompt", pair_out[1]["generated_text"],
            ])
            assert tok_chk.returncode == 0
            assert json.loads(tok_chk.stdout)["ids"] == pair_out[1]["generated_ids"]

            # 4b. Self-speculation (--draft-stages 2) exact parity on fp16
            p_self = _run_cli([
                "--model", str(target_slm),
                "--tokenizer", str(tok_path),
                "--backend", "cpu",
                "--lut-mode", "fp32",
                "--kv-mode", "fp16",
                "--draft-stages", "2",
                "--draft-k", "2",
                "--prompt-ids", "72,101",
                "--n-predict", "24",
                "--ignore-eos",
                "--threads", "2",
            ])
            assert p_self.returncode == 0, p_self.stderr
            assert json.loads(p_self.stdout)["generated_ids"] == ref_out[0]["generated_ids"]
