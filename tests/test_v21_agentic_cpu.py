"""Phase 0 CPU-Only Verification Suite for SphereLUT v2.1.0 (Instruct + Agentic Runtime).

Covers all Phase 0 Ship Gates strictly on CPU (0 B GPU, zero external model downloads):
  1. Lean 4.36.0 Init-only SpecGrammarProof.lean (15 theorems incl. T5a, T5b, prefix_mismatch_not_sound,
     0 sorryAx, 0 Lean.ofReduceBool) + all 5 failing negative controls (incl. non-vacuous
     neg_false_prefix_mismatch_reuse.lean failing strictly on the proof goal).
  2. Mechanical walls: zero external C++ DLLs (system DLLs only) & zero #include in spherelut_sm89_decode.cu.
  3. OpenAI tools / tool_choice (auto, required, named zero-arg, none adversarial special-token & subword
     blocking while permitting '<' and '<think>'), parallel_tool_calls (true/false), multi-turn
     assistant.tool_calls JSON-string unwrapping + content:null + grouped consecutive role:"tool",
     crane:true + tools (ignoring <tool_call> inside <think>), max_tokens mid-call truncation
     (finish_reason:"length", no malformed tool_calls), per-call buffered SSE delta.tool_calls,
     parametrized across both with_tool_special_tokens=True and False, plus all 10 fail-closed HTTP 400 gates.
  4. Zero-VRAM single-slot LCP --prefix-cache (opt-in vs default OFF isolation, multi-turn reuse,
     partial-LCP stale-tail isolation len(A) > len(B) > common > 0 bit-exact vs clean server,
     unrelated common==0 reset, abrupt mid-SSE client disconnect RAII abort safety) AND stop sequences
     (non-stream + multi-byte UTF-8 SSE holdback zero-leak).
  5. Multi-turn speculative --chat REPL (--draft-model, Turn 1 reused==0, Turn 2 reused>0, /reset ->
     Turn 3 reused==0) and CLI --stop truncation on --prompt.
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


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    return env


def _run_cli(args: list[str], *, input_text: str | None = None, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(CLI_EXE), *args],
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_cpu_env(),
        timeout=timeout,
        check=False,
    )


def _pe_imported_dlls(exe_path: Path) -> list[str]:
    """Pure-Python PE32+ import directory parser verifying zero external C++ DLLs."""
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_agentic_bpe_tokenizer(
    tok_path: Path, *, with_tool_special_tokens: bool = True
) -> dict[str, int]:
    """Build a synthetic GPT-2/Qwen2.5 byte-level BPE tokenizer with tool/CRANE merges & optional special tokens."""
    vocab: dict[str, int] = {}
    byte_to_ch: dict[int, str] = {}
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    for b in range(256):
        cp = b if b in direct else extra
        if b not in direct:
            extra += 1
        ch = chr(cp)
        byte_to_ch[b] = ch
        vocab[ch] = b

    merges: list[str] = [
        "n a",
        "na m",
        "nam e",
        "a r",
        "ar g",
        "arg u",
        "argu m",
        "argum e",
        "argume n",
        "argumen t",
        "argument s",
        "g e",
        "ge t",
        "get _",
        "t i",
        "ti m",
        "tim e",
        "get_ time",
        "c i",
        "ci t",
        "cit y",
        "a d",
        "ad d",
        '{ "',
        '" :',
        "S T",
        "ST O",
        "STO P",
        "t h",
        "th i",
        "thi n",
        "thin k",
        "t o",
        "to o",
        "too l",
        "c a",
        "ca l",
        "cal l",
    ]
    next_id = 256
    for m in merges:
        a, b = m.split(" ")
        vocab[a + b] = next_id
        next_id += 1

    im_start_id = next_id
    im_end_id = next_id + 1
    next_id += 2
    added: list[dict[str, Any]] = [
        {"id": im_start_id, "content": "<|im_start|>", "special": True},
        {"id": im_end_id, "content": "<|im_end|>", "special": True},
    ]
    tool_open_id = -1
    tool_close_id = -1
    if with_tool_special_tokens:
        tool_open_id = next_id
        tool_close_id = next_id + 1
        next_id += 2
        added.append({"id": tool_open_id, "content": "<tool_call>", "special": False})
        added.append({"id": tool_close_id, "content": "</tool_call>", "special": False})

    tok_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": added,
                "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "vocab_size": next_id,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "tool_open_id": tool_open_id,
        "tool_close_id": tool_close_id,
    }


def _export_synthetic_k4_slm(
    work_dir: Path,
    slm_path: Path,
    *,
    vocab_size: int,
    m_stages: int,
    seed: int,
    with_kvhist: bool = False,
    scripted_transitions: dict[int, list[tuple[int, float]]] | None = None,
) -> None:
    """Export a tiny valid K(4) .slm v1 checkpoint on CPU (random OR deterministic Markov-scripted)."""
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

    if scripted_transitions is not None:
        # Zero o_proj/down_proj residual updates so h_final = rmsnorm(embed_tokens[cur_tok]) cleanly!
        # Assign distinct orthonormal-like basis directions for each token id in [0..vocab_size-1]
        # using fixed seeded random unit-ish directions so embed[u] . lm_head[v] is exact.
        embed_f = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
        lm_f = torch.zeros((vocab_size, hidden_size), dtype=torch.float32)
        # Active source tokens get mutually orthogonal basis coordinates (up to 256 sources).
        # Unspecified tokens share dim 0 so default fallback works smoothly.
        embed_f[:, 0] = 1.0
        used_dim = 1
        src_dim: dict[int, int] = {}
        for src_tok in scripted_transitions:
            if src_tok < 0:
                continue
            assert used_dim < hidden_size
            embed_f[src_tok, :] = 0.0
            embed_f[src_tok, used_dim] = 1.0
            src_dim[src_tok] = used_dim
            used_dim += 1
        for src_tok, targets in scripted_transitions.items():
            d = 0 if src_tok < 0 else src_dim[src_tok]
            for dst_tok, logit_val in targets:
                lm_f[dst_tok, d] = float(logit_val)
        embed_w = embed_f.to(torch.bfloat16)
        lm_head_w = lm_f.to(torch.bfloat16)
        final_norm = torch.ones((hidden_size,), dtype=torch.float32)
    else:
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
        ln_w = (
            torch.ones((hidden_size,), dtype=torch.float32)
            if scripted_transitions is not None
            else (1.0 + torch.randn((hidden_size,), generator=gen) * 0.05).to(torch.float32)
        )
        tensors[f"layers.{l_idx}.input_layernorm.weight"] = ln_w
        tensors[f"layers.{l_idx}.post_attention_layernorm.weight"] = ln_w.clone()
        for pname, m_out, k_in, has_bias in proj_specs:
            codes = torch.randint(0, 256, (m_out, k_in // d_block, m_stages), generator=gen, dtype=torch.uint8)
            if scripted_transitions is not None and pname in ("o_proj", "down_proj"):
                raw_scales = torch.zeros((m_out, k_in // group_size), dtype=torch.float32)
            else:
                raw_scales = torch.empty((m_out, k_in // group_size), dtype=torch.float32).uniform_(
                    0.02, 0.08, generator=gen
                )
            sc_fp8 = raw_scales.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            tensors[f"layers.{l_idx}.{pname}.codes"] = codes
            tensors[f"layers.{l_idx}.{pname}.scales_fp8_u8"] = sc_fp8.view(torch.uint8).contiguous()
            tensors[f"layers.{l_idx}.{pname}.scales_fp16"] = sc_fp8.to(torch.float16)
            if has_bias:
                b_scale = 0.0 if scripted_transitions is not None else (6.0 if pname == "k_proj" else 0.2)
                tensors[f"layers.{l_idx}.{pname}.bias"] = (torch.randn((m_out,), generator=gen) * b_scale).to(
                    torch.float32
                )

    pw_path = work_dir / "packed_weights.safetensors"
    save_file(tensors, str(pw_path))
    pw_sha = hashlib.sha256(pw_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "lattice_llm_stage5_packed_v1",
        "model_id": f"synthetic/Qwen2.5-Instruct-Tiny-k4-{m_stages}st",
        "run_id": f"test_v21_synth_k4_{m_stages}st",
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


class _ServeHandle:
    """Managed loopback HTTP server handle with proxy-free urllib client."""

    def __init__(
        self,
        model_slm: Path,
        tok_path: Path,
        *,
        draft_slm: Path | None = None,
        draft_k: int = 0,
        prefix_cache: bool = False,
        max_context: int = 2048,
    ) -> None:
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cmd = [
            str(CLI_EXE),
            "--model",
            str(model_slm),
            "--tokenizer",
            str(tok_path),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--kv-mode",
            "fp16",
            "--max-context",
            str(max_context),
            "--threads",
            "2",
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
        ]
        if draft_slm is not None:
            cmd.extend(["--draft-model", str(draft_slm), "--draft-k", str(max(draft_k, 2))])
        elif draft_k > 0:
            cmd.extend(["--draft-k", str(draft_k)])
        if prefix_cache:
            cmd.append("--prefix-cache")
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=_cpu_env(),
        )
        ready = False
        for _ in range(120):
            if self.proc.poll() is not None:
                break
            try:
                with self.opener.open(f"{self.base}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        if not ready:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise AssertionError(f"Server failed to start on port {self.port}:\n{stderr}")

    def health(self) -> dict[str, Any]:
        with self.opener.open(f"{self.base}/health", timeout=5.0) as resp:
            assert resp.status == 200
            return json.loads(resp.read().decode("utf-8"))

    def post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.opener.open(req, timeout=60.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            return he.code, json.loads(he.read().decode("utf-8"))

    def post_sse(self, path: str, payload: dict[str, Any]) -> list[dict[str, Any] | str]:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        events: list[dict[str, Any] | str] = []
        with self.opener.open(req, timeout=60.0) as resp:
            assert resp.status == 200
            raw = resp.read()
            text = raw.decode("utf-8", errors="strict")
            for line in text.splitlines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    events.append("[DONE]")
                else:
                    events.append(json.loads(data))
        return events

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def __enter__(self) -> _ServeHandle:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# =============================================================================
# 1. Lean 4.36.0 T5a/T5b Proofs & All 5 Failing Negative Controls
# =============================================================================


def test_lean_t5_proofs_and_5_negative_controls() -> None:
    """Verify SpecGrammarProof.lean (15 theorems incl. T5a/T5b) & all 5 lean/neg/*.lean controls."""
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
        "SpecGrammarLUT.lcp_prefix_kv_reuse_sound",
        "SpecGrammarLUT.dual_engine_prefix_sync_exact",
        "SpecGrammarLUT.prefix_mismatch_not_sound",
        "SpecGrammarLUT.tool_phase_fd_obs_equiv",
        "SpecGrammarLUT.tool_phase_lk_multistep_exact",
        "SpecGrammarLUT.tool_phase_max_calls_invariant",
    ):
        assert (
            f"'{thm}' depends on axioms:" in combined
            or f"'{thm}' does not depend on any axioms" in combined
        ), f"Missing #print axioms for {thm}"

    neg_files = sorted((REPO_ROOT / "lean" / "neg").glob("neg_*.lean"))
    assert len(neg_files) >= 5, f"Expected >= 5 negative controls, found {[p.name for p in neg_files]}"
    for neg_path in neg_files:
        neg = subprocess.run(
            ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(neg_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert neg.returncode == 1, f"Negative control {neg_path.name} unexpectedly passed (rc={neg.returncode})!"
        if neg_path.name == "neg_false_prefix_mismatch_reuse.lean":
            out = neg.stdout + "\n" + neg.stderr
            assert "Tactic 'rfl' failed" in out or "not definitionally equal" in out, (
                f"Expected proof-goal failure in {neg_path.name}, got:\n{out}"
            )


# =============================================================================
# 2. Mechanical Walls: Zero External C++ DLLs & Untouched CUDA Kernel
# =============================================================================


def test_zero_external_dlls_and_cuda_kernel_wall() -> None:
    """Verify zero external DLLs on built binaries and zero #include in spherelut_sm89_decode.cu."""
    assert CLI_EXE.is_file(), f"Missing built CLI binary: {CLI_EXE}"
    assert BENCH_EXE.is_file(), f"Missing built bench binary: {BENCH_EXE}"
    if os.name == "nt":
        allowed = ("kernel32.dll", "ws2_32.dll", "advapi32.dll", "ucrtbase.dll", "api-ms-win-")
        for exe in (CLI_EXE, BENCH_EXE):
            dlls = _pe_imported_dlls(exe)
            assert dlls, f"Empty import table in {exe}"
            for d in dlls:
                assert d.startswith(allowed), f"Forbidden external DLL in {exe.name}: {d}"

    cu_text = CU_SRC.read_text(encoding="utf-8")
    inc_lines = [ln for ln in cu_text.splitlines() if re.match(r"^\s*#\s*include\b", ln)]
    assert inc_lines == [], f"Forbidden #include in spherelut_sm89_decode.cu: {inc_lines}"


# =============================================================================
# 3. OpenAI tools / tool_choice (all modes), CRANE + tools, SSE & HTTP 400
# =============================================================================

_SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Return current UTC time.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "minimum": 0, "maximum": 20},
                    "b": {"type": "integer", "minimum": 0, "maximum": 20},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
]


@pytest.mark.parametrize("with_tool_special_tokens", [True, False])
def test_serve_openai_tools_all_modes_and_http_400_gates(
    tmp_path: Path, with_tool_special_tokens: bool
) -> None:
    """Exercise required, named zero-arg, auto, none, parallel, multi-turn, CRANE+tools, truncation, SSE & 400s."""
    tok_path = tmp_path / f"tok_{int(with_tool_special_tokens)}.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=with_tool_special_tokens)
    vocab_size = tok_info["vocab_size"]

    target_slm = tmp_path / f"target_{int(with_tool_special_tokens)}.slm"
    draft_slm = tmp_path / f"draft_{int(with_tool_special_tokens)}.slm"
    _export_synthetic_k4_slm(
        tmp_path / f"ckpt_t_{int(with_tool_special_tokens)}",
        target_slm,
        vocab_size=vocab_size,
        m_stages=4,
        seed=202612,
    )
    _export_synthetic_k4_slm(
        tmp_path / f"ckpt_d_{int(with_tool_special_tokens)}",
        draft_slm,
        vocab_size=vocab_size,
        m_stages=2,
        seed=202613,
    )

    with _ServeHandle(target_slm, tok_path, draft_slm=draft_slm, draft_k=2) as srv:
        h = srv.health()
        assert h["status"] == "ok"
        assert h["prefix_cache"] is False

        # 1. tool_choice="required" + parallel_tool_calls=False -> strictly 1 valid schema-enforced call
        st, body = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Call a tool."}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "max_tokens": 96,
                "temperature": 0.0,
            },
        )
        assert st == 200, body
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls", body
        assert choice["message"]["content"] is None
        tcs = choice["message"]["tool_calls"]
        assert len(tcs) == 1
        assert body["timings"]["tool_calls_emitted"] == 1
        assert tcs[0]["type"] == "function"
        fn = tcs[0]["function"]
        assert fn["name"] in ("get_time", "add")
        parsed_args = json.loads(fn["arguments"])
        if fn["name"] == "get_time":
            assert parsed_args == {}
        else:
            assert isinstance(parsed_args["a"], int) and isinstance(parsed_args["b"], int)

        # 2. Named zero-arg tool_choice -> strictly get_time with arguments == "{}" and Jump-Forward!
        st_n, body_n = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "What time is it?"}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                "parallel_tool_calls": False,
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        assert st_n == 200, body_n
        c_n = body_n["choices"][0]
        assert c_n["finish_reason"] == "tool_calls"
        assert c_n["message"]["tool_calls"][0]["function"]["name"] == "get_time"
        assert c_n["message"]["tool_calls"][0]["function"]["arguments"] == "{}"
        assert body_n["timings"]["forced_jumped"] >= 3

        # 3. SSE streaming on named tool call -> buffered delta.tool_calls + finish_reason="tool_calls" + [DONE]
        sse_events = srv.post_sse(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "What time is it?"}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                "parallel_tool_calls": False,
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert sse_events[-1] == "[DONE]"
        tool_deltas = [
            ev["choices"][0]["delta"]["tool_calls"]
            for ev in sse_events
            if isinstance(ev, dict) and "tool_calls" in ev["choices"][0].get("delta", {})
        ]
        assert len(tool_deltas) == 1
        assert tool_deltas[0][0]["function"]["name"] == "get_time"
        assert tool_deltas[0][0]["function"]["arguments"] == "{}"
        final_ev = sse_events[-2]
        assert isinstance(final_ev, dict)
        assert final_ev["choices"][0]["finish_reason"] == "tool_calls"

        # 4. CRANE + tools (required): forced </think>\n cutoff followed by valid tool_call!
        st_cr, body_cr = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Think then call get_time."}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "get_time"}},
                "parallel_tool_calls": False,
                "crane": True,
                "max_think_tokens": 4,
                "max_tokens": 96,
                "temperature": 0.0,
            },
        )
        assert st_cr == 200, body_cr
        c_cr = body_cr["choices"][0]
        assert c_cr["finish_reason"] == "tool_calls"
        assert body_cr["timings"]["crane_forced_cutoff"] is True
        assert isinstance(c_cr["message"]["content"], str) and "</think>" in c_cr["message"]["content"]
        assert c_cr["message"]["tool_calls"][0]["function"]["name"] == "get_time"
        assert c_cr["message"]["tool_calls"][0]["function"]["arguments"] == "{}"

        # 5. Mid-call max_tokens truncation -> finish_reason=="length" and NO malformed tool_calls key!
        st_tr, body_tr = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Call add."}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "add"}},
                "max_tokens": 4,
                "temperature": 0.0,
            },
        )
        assert st_tr == 200, body_tr
        c_tr = body_tr["choices"][0]
        assert c_tr["finish_reason"] == "length"
        assert "tool_calls" not in c_tr["message"]

        # 6. Multi-turn OpenAI agent history (assistant.tool_calls JSON-string args + content:null +
        #    two consecutive role:"tool" messages grouped into one Qwen2.5 <tool_response> user turn)
        st_mt, body_mt = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "Check time and add 2+3."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": "{}"},
                            },
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'},
                            },
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "content": "2026-12-15T12:00:00Z"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "5"},
                ],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "auto",
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert st_mt == 200, body_mt
        assert body_mt["usage"]["prompt_tokens"] > 40

        # 7. All fail-closed HTTP 400 validations
        bad_payloads: list[tuple[str, dict[str, Any]]] = [
            (
                "tools_plus_response_format",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _SAMPLE_TOOLS,
                    "response_format": {"type": "json_object"},
                },
            ),
            (
                "empty_tools_required",
                {"messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "required"},
            ),
            (
                "duplicate_tool_names",
                {"messages": [{"role": "user", "content": "hi"}], "tools": [_SAMPLE_TOOLS[0], _SAMPLE_TOOLS[0]]},
            ),
            (
                "unknown_named_tool",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _SAMPLE_TOOLS,
                    "tool_choice": {"type": "function", "function": {"name": "nonexistent"}},
                },
            ),
            (
                "unsupported_ref_in_tool",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "bad", "parameters": {"$ref": "#/$defs/A"}},
                        }
                    ],
                },
            ),
            (
                "malformed_assistant_tool_call_args",
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c0", "type": "function", "function": {"name": "add", "arguments": "{bad"}}
                            ],
                        }
                    ]
                },
            ),
            (
                "empty_stop_string",
                {"messages": [{"role": "user", "content": "hi"}], "stop": ""},
            ),
            (
                "empty_stop_in_array",
                {"messages": [{"role": "user", "content": "hi"}], "stop": ["ok", ""]},
            ),
            (
                "too_many_stop_strings",
                {"messages": [{"role": "user", "content": "hi"}], "stop": ["a", "b", "c", "d", "e"]},
            ),
            (
                "prompt_exceeds_max_context",
                {"messages": [{"role": "user", "content": "x " * 1200}], "max_tokens": 8},
            ),
        ]
        for label, bad in bad_payloads:
            code, err = srv.post_json("/v1/chat/completions", bad)
            assert code == 400, f"Expected HTTP 400 for {label}, got {code}: {err}"


def test_adversarial_tool_choice_none_and_auto_utf8_stop_scripted(tmp_path: Path) -> None:
    """Deterministic scripted-logit tests for:
    - tool_choice='none' blocking BOTH special <tool_call> token AND subword '<tool_call>' while allowing '<'
    - tool_choice='auto' triggering dynamic <tool_call> into Byte-DFA and emitting valid tool_calls
    - Multi-byte UTF-8 ('café') + split BPE stop sequence ('STOP') with 0 partial stop bytes and 0 broken UTF-8 in SSE.
    """
    tok_path = tmp_path / "tok_scripted.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=True)
    vocab_size = tok_info["vocab_size"]
    im_end = tok_info["im_end_id"]
    tool_open = tok_info["tool_open_id"]

    # Byte tokens 0..255 map 1-to-1 to raw byte values in our synthetic tokenizer!
    # Scripted chain from prompt ending in '\n' (byte 10):
    #   On default/start ('\n' = 10): top-1 = tool_open (logit +12), top-2 = '<' (byte 60, logit +8)
    #   From '<' (60): top-1 = 't' (116, +12) -> 'o' (111) -> ... -> tries to spell "<tool_call>",
    #                  and at 'l' (108) -> second choice ' ' (32) -> 'b' (98) -> EOS!
    # Wait: even cleaner: test two separate scripted models so transitions never collide!

    # Model 1: Adversarial <tool_call> under tool_choice="none" vs dynamic trigger under tool_choice="auto"
    # Prompt ends with '\n' (10, from ChatML "<|im_start|>assistant\n").
    # 10 -> tool_open (+15), 'a' (+10)
    # 'a' (97) -> '<' (60, +15) -> 'b' (98, +15) -> im_end (+15)
    # Inside tool_choice="none": tool_open is forbidden -> picks 'a' -> '<' (MUST BE ALLOWED!) -> 'b' -> EOS!
    # Inside tool_choice="auto": tool_open is allowed -> triggers <tool_call> -> injects '\n' -> DFA enforces get_time -> EOS!
    trans_tool: dict[int, list[tuple[int, float]]] = {
        -1: [(im_end, 10.0)],
        10: [(tool_open, 15.0), (ord("a"), 10.0)],
        tool_open: [(ord("X"), 15.0)],
        ord("a"): [(ord("<"), 15.0)],
        ord("<"): [(ord("b"), 15.0)],
        ord("b"): [(im_end, 15.0)],
    }
    slm_tool = tmp_path / "scripted_tool.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_scripted_tool",
        slm_tool,
        vocab_size=vocab_size,
        m_stages=2,
        seed=101,
        scripted_transitions=trans_tool,
    )

    with _ServeHandle(slm_tool, tok_path) as srv:
        # Under tool_choice="none": <tool_call> special token MUST be blocked, while 'a<b' succeeds!
        st_none, body_none = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Emit tool call"}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "none",
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert st_none == 200, body_none
        assert body_none["choices"][0]["message"]["content"] == "a<b"
        assert "tool_calls" not in body_none["choices"][0]["message"]
        assert "<tool_call>" not in body_none["choices"][0]["message"]["content"]

        # Under tool_choice="auto": <tool_call> dynamically locks into oneOf Byte-DFA and returns valid tool_calls!
        st_auto, body_auto = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Emit tool call"}],
                "tools": [_SAMPLE_TOOLS[0]],  # get_time (zero-arg -> deterministic "{}")
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "max_tokens": 64,
                "temperature": 0.0,
            },
        )
        assert st_auto == 200, body_auto
        assert body_auto["choices"][0]["finish_reason"] == "tool_calls"
        assert body_auto["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_time"
        assert body_auto["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{}"

        # CRANE + tools ("auto") where model mentions <tool_call> INSIDE <think> (ignored by tool parser!),
        # hits max_think_tokens=2 -> injects </think>\n -> triggers real <tool_call> after </think>!
        # Both non-stream and SSE must keep pre-</think> <tool_call> in content and emit exactly 1 real tool_call.
        crane_auto_payload = {
            "messages": [{"role": "user", "content": "Think about <tool_call> then call get_time."}],
            "tools": [_SAMPLE_TOOLS[0]],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "crane": True,
            "max_think_tokens": 2,
            "max_tokens": 96,
            "temperature": 0.0,
        }
        st_ca, body_ca = srv.post_json("/v1/chat/completions", crane_auto_payload)
        assert st_ca == 200, body_ca
        assert body_ca["choices"][0]["finish_reason"] == "tool_calls"
        assert body_ca["timings"]["crane_forced_cutoff"] is True
        assert body_ca["timings"]["tool_calls_emitted"] == 1
        assert "<tool_call>" in (body_ca["choices"][0]["message"]["content"] or "")
        assert "</think>" in (body_ca["choices"][0]["message"]["content"] or "")
        assert len(body_ca["choices"][0]["message"]["tool_calls"]) == 1
        assert body_ca["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_time"

        sse_ca = srv.post_sse("/v1/chat/completions", {**crane_auto_payload, "stream": True})
        assert sse_ca[-1] == "[DONE]"
        ca_content = "".join(
            ev["choices"][0]["delta"]["content"]
            for ev in sse_ca
            if isinstance(ev, dict) and "content" in ev["choices"][0].get("delta", {})
        )
        ca_tcs = [
            ev["choices"][0]["delta"]["tool_calls"]
            for ev in sse_ca
            if isinstance(ev, dict) and "tool_calls" in ev["choices"][0].get("delta", {})
        ]
        assert "<tool_call>" in ca_content and "</think>" in ca_content
        assert len(ca_tcs) == 1 and ca_tcs[0][0]["function"]["name"] == "get_time"

    # Model 1b: Parallel multi-call + max_tool_calls=8 invariant (AfterToolCall prefers '\n' over EOS)
    tool_close = tok_info["tool_close_id"]
    trans_par: dict[int, list[tuple[int, float]]] = {
        -1: [(im_end, 10.0)],
        10: [(tool_open, 15.0)],
        tool_close: [(10, 15.0), (im_end, 10.0)],
    }
    slm_par = tmp_path / "scripted_parallel.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_scripted_par",
        slm_par,
        vocab_size=vocab_size,
        m_stages=2,
        seed=104,
        scripted_transitions=trans_par,
    )
    with _ServeHandle(slm_par, tok_path) as srv_par:
        st_p, body_p = srv_par.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Call repeatedly"}],
                "tools": [_SAMPLE_TOOLS[0]],
                "tool_choice": "required",
                "parallel_tool_calls": True,
                "max_tokens": 512,
                "temperature": 0.0,
            },
        )
        assert st_p == 200, body_p
        assert body_p["choices"][0]["finish_reason"] == "tool_calls"
        assert body_p["timings"]["tool_calls_emitted"] == 8
        assert len(body_p["choices"][0]["message"]["tool_calls"]) == 8
        assert [tc["function"]["name"] for tc in body_p["choices"][0]["message"]["tool_calls"]] == ["get_time"] * 8

    # Model 2: Subword-spelled "<tool_call>" (NO special tokens!) blocked under tool_choice="none"
    tok_sub = tmp_path / "tok_subword.json"
    tok_sub_info = _write_agentic_bpe_tokenizer(tok_sub, with_tool_special_tokens=False)
    sub_im_end = tok_sub_info["im_end_id"]
    # Spell "<tool_call>" byte-by-byte: 10 -> '<'(60) -> 't'(116) -> 'o'(111) -> ... wait:
    # 'o' repeats so use merged tokens! Check exact token IDs via --tokenize-only or single-char non-repeating suffix:
    # In our tokenizer: '<'(60), 't'(116), 'o'(111), 'tool' (merged), '_'(95), 'call' (merged), '>'(62)!
    # Load vocab to get exact IDs of "tool" and "call"
    sub_vocab: dict[str, int] = json.loads(tok_sub.read_text(encoding="utf-8"))["model"]["vocab"]
    id_tool = sub_vocab["tool"]
    id_call = sub_vocab["call"]
    # Chain: '\n'(10) -> '<'(60) -> id_tool -> '_'(95) -> id_call -> '>'(62, +15) OR '!'(33, +10) -> EOS!
    # Under tool_choice="none", right after "<tool_call", '>' MUST be forbidden by substring-exact scan,
    # forcing fallback to '!' -> output is "<tool_call!" (contains '<', ZERO "<tool_call>"!).
    trans_sub: dict[int, list[tuple[int, float]]] = {
        -1: [(sub_im_end, 10.0)],
        10: [(ord("<"), 15.0)],
        ord("<"): [(id_tool, 15.0)],
        id_tool: [(ord("_"), 15.0)],
        ord("_"): [(id_call, 15.0)],
        id_call: [(ord(">"), 15.0), (ord("!"), 10.0)],
        ord("!"): [(sub_im_end, 15.0)],
    }
    slm_sub = tmp_path / "scripted_subword_forbid.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_subword_forbid",
        slm_sub,
        vocab_size=tok_sub_info["vocab_size"],
        m_stages=2,
        seed=102,
        scripted_transitions=trans_sub,
    )
    with _ServeHandle(slm_sub, tok_sub) as srv:
        st_s, body_s = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Try subword tool_call"}],
                "tools": _SAMPLE_TOOLS,
                "tool_choice": "none",
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert st_s == 200, body_s
        txt = body_s["choices"][0]["message"]["content"]
        assert txt == "<tool_call!", f"Subword forbid failed: got {txt!r}"
        assert "<tool_call>" not in txt

    # Model 3: Multi-byte UTF-8 ("café") + stop sequence ("ST" + "OP" split across tokens) in non-stream & SSE!
    # UTF-8 bytes of "café": 'c'(99), 'a'(97), 'f'(102), 0xC3(195), 0xA9(169)
    # Then "ST" (merged) -> "OP" ('O'=79 -> 'P'=80) -> 'Z'(90) -> EOS!
    vocab3: dict[str, int] = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    id_st = vocab3["ST"]
    trans_utf8: dict[int, list[tuple[int, float]]] = {
        -1: [(im_end, 10.0)],
        10: [(ord("c"), 15.0)],
        ord("c"): [(ord("a"), 15.0)],
        ord("a"): [(ord("f"), 15.0)],
        ord("f"): [(0xC3, 15.0)],
        0xC3: [(0xA9, 15.0)],
        0xA9: [(id_st, 15.0)],
        id_st: [(ord("O"), 15.0)],
        ord("O"): [(ord("P"), 15.0)],
        ord("P"): [(ord("Z"), 15.0)],
        ord("Z"): [(im_end, 15.0)],
    }
    slm_utf8 = tmp_path / "scripted_utf8_stop.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_utf8_stop",
        slm_utf8,
        vocab_size=vocab_size,
        m_stages=2,
        seed=103,
        scripted_transitions=trans_utf8,
    )
    with _ServeHandle(slm_utf8, tok_path) as srv:
        # Non-streaming
        st_u, body_u = srv.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Say cafe"}],
                "stop": ["STOP"],
                "max_tokens": 16,
                "temperature": 0.0,
            },
        )
        assert st_u == 200, body_u
        assert body_u["choices"][0]["message"]["content"] == "café"
        assert body_u["choices"][0]["finish_reason"] == "stop"

        # Streaming SSE: zero partial "S"/"ST"/"STO" leaks AND zero broken UTF-8 chunks!
        evs = srv.post_sse(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Say cafe"}],
                "stop": ["STOP"],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert evs[-1] == "[DONE]"
        chunks = [
            ev["choices"][0]["delta"]["content"]
            for ev in evs
            if isinstance(ev, dict) and "content" in ev["choices"][0].get("delta", {})
        ]
        joined = "".join(chunks)
        assert joined == "café", f"SSE UTF-8/stop mismatch: chunks={chunks!r} joined={joined!r}"
        assert "\ufffd" not in joined, f"Broken UTF-8 replacement char leaked in SSE: {chunks!r}"
        assert isinstance(evs[-2], dict) and evs[-2]["choices"][0]["finish_reason"] == "stop"


# =============================================================================
# 4. Zero-VRAM --prefix-cache (Reuse, Partial-LCP Stale-Tail, Unrelated, Abort)
# =============================================================================


def test_serve_prefix_cache_isolation_abort_and_spec_pair(tmp_path: Path) -> None:
    """Verify --prefix-cache multi-turn LCP reuse, partial-LCP stale-tail isolation (bit-exact vs
    clean no-cache server), unrelated common==0 reset, and abrupt mid-SSE client disconnect safety.
    """
    tok_path = tmp_path / "tok_pc.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=True)
    target_slm = tmp_path / "target_pc.slm"
    draft_slm = tmp_path / "draft_pc.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_pc_t", target_slm, vocab_size=tok_info["vocab_size"], m_stages=4, seed=7001
    )
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_pc_d", draft_slm, vocab_size=tok_info["vocab_size"], m_stages=2, seed=7002
    )

    sys_msg = {"role": "system", "content": "Shared system instructions for SphereLUT v2.1 prefix cache."}
    req_a = {
        "messages": [sys_msg, {"role": "user", "content": "Turn one alpha beta gamma delta epsilon zeta."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    req_b_partial = {
        "messages": [sys_msg, {"role": "user", "content": "Turn one short."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    req_c_unrelated = {
        "messages": [
            {"role": "system", "content": "Completely disjoint prompt without shared prefix."},
            {"role": "user", "content": "Fresh unrelated question."},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
    }

    # Reference outputs from a clean server with prefix_cache OFF (default)
    with _ServeHandle(target_slm, tok_path, draft_slm=draft_slm, draft_k=2, prefix_cache=False) as srv_clean:
        st_ca, clean_a = srv_clean.post_json("/v1/chat/completions", req_a)
        assert st_ca == 200 and clean_a["timings"]["kv_prefix_reused_tokens"] == 0
        req_a2 = {
            "messages": [
                *req_a["messages"],
                {"role": "assistant", "content": clean_a["choices"][0]["message"]["content"]},
                {"role": "user", "content": "Follow-up turn two."},
            ],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_ca2, clean_a2 = srv_clean.post_json("/v1/chat/completions", req_a2)
        assert st_ca2 == 200 and clean_a2["timings"]["kv_prefix_reused_tokens"] == 0
        st_cb, clean_b = srv_clean.post_json("/v1/chat/completions", req_b_partial)
        assert st_cb == 200 and clean_b["timings"]["kv_prefix_reused_tokens"] == 0
        st_cc, clean_c = srv_clean.post_json("/v1/chat/completions", req_c_unrelated)
        assert st_cc == 200 and clean_c["timings"]["kv_prefix_reused_tokens"] == 0

    # Now test --prefix-cache ON (with SpeculativePairEngine dual-engine KV sync!)
    with _ServeHandle(target_slm, tok_path, draft_slm=draft_slm, draft_k=2, prefix_cache=True) as srv_pc:
        assert srv_pc.health()["prefix_cache"] is True

        # 1. Turn 1: cold cache -> reused == 0, bit-exact vs clean
        st1, r1 = srv_pc.post_json("/v1/chat/completions", req_a)
        assert st1 == 200
        assert r1["timings"]["kv_prefix_reused_tokens"] == 0
        assert r1["choices"][0]["message"]["content"] == clean_a["choices"][0]["message"]["content"]

        # 2. Turn 2 (multi-turn continuation): reused > 0, bit-exact vs clean!
        st2, r2 = srv_pc.post_json("/v1/chat/completions", req_a2)
        assert st2 == 200
        assert r2["timings"]["kv_prefix_reused_tokens"] > 20
        assert r2["choices"][0]["message"]["content"] == clean_a2["choices"][0]["message"]["content"]

        # 3. Partial-LCP stale-tail isolation: len(A2) > len(B) > common > 0 -> reused > 0, bit-exact vs clean!
        st3, r3 = srv_pc.post_json("/v1/chat/completions", req_b_partial)
        assert st3 == 200
        assert r3["timings"]["kv_prefix_reused_tokens"] > 10
        assert r3["timings"]["kv_prefix_reused_tokens"] < r3["usage"]["prompt_tokens"]
        assert r3["choices"][0]["message"]["content"] == clean_b["choices"][0]["message"]["content"]

        # 4. Unrelated prompt (common == 0 or tiny BOS overlap): bit-exact vs clean!
        st4, r4 = srv_pc.post_json("/v1/chat/completions", req_c_unrelated)
        assert st4 == 200
        assert r4["choices"][0]["message"]["content"] == clean_c["choices"][0]["message"]["content"]

        # 5. Simulated abrupt mid-SSE client disconnect -> RAII PrefixAbortGuard clears cache cleanly!
        # Send streaming request with large max_tokens over raw socket, read a few bytes, RST/close immediately.
        sse_body = json.dumps({
            "messages": [sys_msg, {"role": "user", "content": "Long stream to abort mid-flight."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(sse_body)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + sse_body
        )
        with socket.create_connection(("127.0.0.1", srv_pc.port), timeout=5.0) as sock:
            sock.sendall(raw_req)
            sock.recv(256)
            # Immediate abrupt close (SO_LINGER=0 forces RST so server send() fails with SseDisconnect)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

        # Next request must NOT crash and must stay bit-exact vs clean!
        st5, r5 = srv_pc.post_json("/v1/chat/completions", req_a)
        assert st5 == 200
        assert r5["choices"][0]["message"]["content"] == clean_a["choices"][0]["message"]["content"]


# =============================================================================
# 5. Multi-Turn Speculative --chat REPL & CLI --stop
# =============================================================================


def test_cli_multi_turn_speculative_chat_repl_and_stop(tmp_path: Path) -> None:
    """Verify multi-turn speculative --chat REPL (reused 0 -> reused > 0 -> /reset -> reused 0) & CLI --stop."""
    tok_path = tmp_path / "tok_chat.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=True)
    target_slm = tmp_path / "target_chat.slm"
    draft_slm = tmp_path / "draft_chat.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_chat_t", target_slm, vocab_size=tok_info["vocab_size"], m_stages=4, seed=8001
    )
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_chat_d", draft_slm, vocab_size=tok_info["vocab_size"], m_stages=2, seed=8002
    )

    # 3-turn interactive --chat session via stdin with SpeculativePairEngine (--draft-model + --draft-k 2)
    chat_stdin = "Hello turn one\nFollow up turn two\n/reset\nFresh turn after reset\n/quit\n"
    proc = _run_cli(
        [
            "--model",
            str(target_slm),
            "--draft-model",
            str(draft_slm),
            "--tokenizer",
            str(tok_path),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--draft-k",
            "2",
            "--n-predict",
            "10",
            "--threads",
            "2",
            "--chat",
        ],
        input_text=chat_stdin,
    )
    assert proc.returncode == 0, f"--chat failed:\n{proc.stderr}"
    assert "draft_pair=on" in proc.stderr
    assert "KV cache cleared." in proc.stderr
    reused_vals = [int(m) for m in re.findall(r"reused (\d+)\)", proc.stderr)]
    assert len(reused_vals) == 3, f"Expected 3 turn telemetry lines, stderr:\n{proc.stderr}"
    assert reused_vals[0] == 0, f"Turn 1 should have reused 0, got {reused_vals}"
    assert reused_vals[1] > 0, f"Turn 2 should reuse prefix KV, got {reused_vals}"
    assert reused_vals[2] == 0, f"Turn 3 after /reset should have reused 0, got {reused_vals}"

    # CLI --stop on Mode C --prompt (using scripted UTF-8 + STOP checkpoint)
    vocab_c: dict[str, int] = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    id_st = vocab_c["ST"]
    im_end = tok_info["im_end_id"]
    trans_cli: dict[int, list[tuple[int, float]]] = {
        -1: [(im_end, 10.0)],
        ord("X"): [(ord("o"), 15.0)],
        ord("o"): [(ord("k"), 15.0)],
        ord("k"): [(id_st, 15.0)],
        id_st: [(ord("O"), 15.0)],
        ord("O"): [(ord("P"), 15.0)],
        ord("P"): [(ord("9"), 15.0)],
        ord("9"): [(im_end, 15.0)],
    }
    slm_cli_stop = tmp_path / "scripted_cli_stop.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_cli_stop",
        slm_cli_stop,
        vocab_size=tok_info["vocab_size"],
        m_stages=2,
        seed=8003,
        scripted_transitions=trans_cli,
    )
    p_stop = _run_cli(
        [
            "--model",
            str(slm_cli_stop),
            "--tokenizer",
            str(tok_path),
            "--backend",
            "cpu",
            "--lut-mode",
            "fp32",
            "--prompt",
            "X",
            "--stop",
            "STOP",
            "--n-predict",
            "12",
            "--threads",
            "2",
        ]
    )
    assert p_stop.returncode == 0, p_stop.stderr
    assert p_stop.stdout.strip() == "ok", f"CLI --stop leaked stop string: {p_stop.stdout!r}"


# =============================================================================
# 6. Regression Guards: Arbitrary Integer Bounds DFA & ChatML CRANE Prefill
# =============================================================================


def test_json_schema_arbitrary_integer_bounds_dfa(tmp_path: Path) -> None:
    """Verify exact O(log10) integer-range DFA enforcement for arbitrary [minimum, maximum] spans > 64."""
    tok_path = tmp_path / "tok_int_bounds.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=False)
    im_end = tok_info["im_end_id"]

    # Scripted model strongly prefers '0' (and '-' / '9'), forcing the DFA to block out-of-range digits!
    trans_zero_bias: dict[int, list[tuple[int, float]]] = {
        -1: [(ord("0"), 20.0), (ord("-"), 19.0), (ord("1"), 18.0), (ord("5"), 17.0), (ord("9"), 16.0), (im_end, 15.0)],
        ord("1"): [(ord("0"), 19.0), (ord("7"), 18.0), (im_end, 20.0)],
        ord("-"): [(ord("5"), 19.0), (ord("6"), 18.0), (ord("1"), 17.0)],
    }
    slm_int = tmp_path / "scripted_int_bounds.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_int_bounds",
        slm_int,
        vocab_size=tok_info["vocab_size"],
        m_stages=2,
        seed=8101,
        scripted_transitions=trans_zero_bias,
    )

    # 1. Compile-time --grammar-check must succeed cleanly for wide & one-sided integer bounds
    wide_schemas = [
        {"type": "integer", "minimum": 1, "maximum": 99},
        {"type": "integer", "minimum": -15, "maximum": 32},
        {"type": "integer", "minimum": 1},
        {"type": "integer", "maximum": -5},
        {"type": "integer", "minimum": 100, "maximum": 100000},
    ]
    for sch in wide_schemas:
        chk = _run_cli([
            "--grammar-check",
            "--tokenizer",
            str(tok_path),
            "--json-schema",
            json.dumps(sch, separators=(",", ":")),
        ])
        assert chk.returncode == 0, f"grammar-check failed for {sch}: {chk.stderr}"

    # 2. Live HTTP /v1/chat/completions generation under strong '0' bias must NEVER emit out-of-range integers!
    with _ServeHandle(slm_int, tok_path) as srv:
        cases = [
            ("pos_1_99", {"type": "integer", "minimum": 1, "maximum": 99}, 1, 99),
            ("signed_m15_32", {"type": "integer", "minimum": -15, "maximum": 32}, -15, 32),
            ("min_1_only", {"type": "integer", "minimum": 1}, 1, None),
            ("max_m5_only", {"type": "integer", "maximum": -5}, None, -5),
            ("wide_100_100000", {"type": "integer", "minimum": 100, "maximum": 100000}, 100, 100000),
        ]
        for name, sch, lo, hi in cases:
            st, body = srv.post_json(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": f"Return integer for {name}"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": name, "strict": True, "schema": sch},
                    },
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
            )
            assert st == 200, f"{name} HTTP {st}: {body}"
            raw = (body["choices"][0]["message"]["content"] or "").strip()
            val = json.loads(raw)
            assert isinstance(val, int) and not isinstance(val, bool), f"{name} non-int: {raw!r}"
            if lo is not None:
                assert val >= lo, f"{name} emitted {val} < minimum {lo}"
            if hi is not None:
                assert val <= hi, f"{name} emitted {val} > maximum {hi}"


def test_crane_natural_eos_cutoff_and_unbounded_int_cap(tmp_path: Path) -> None:
    """Verify Natural-EOS CRANE cutoff (0-mismatch draft_k=0 vs draft_k=2) and 16-digit unbounded int cap."""
    tok_path = tmp_path / "tok_crane_eos.json"
    tok_info = _write_agentic_bpe_tokenizer(tok_path, with_tool_special_tokens=False)
    im_end = tok_info["im_end_id"]

    # Scripted model: emits "49" during free Thinking then immediately emits EOS (im_end)
    # without typing </think>; after </think>\n (ending in '\n'=10), outputs valid JSON {"answer":49}
    # and on unbounded integer loop ('0' biased) hits the 16-digit RFC 8259 cap cleanly!
    vocab_e: dict[str, int] = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    id_qcolon = vocab_e['":']
    trans_eos: dict[int, list[tuple[int, float]]] = {
        -1: [(ord("0"), 14.0), (im_end, 12.0), (ord("4"), 11.0), (ord("9"), 10.0), (ord("{"), 9.0), (ord("}"), 8.0), (ord(","), 7.0)],
        10: [(ord("4"), 20.0), (ord("{"), 15.0)],
        ord("4"): [(ord("9"), 20.0)],
        ord("9"): [(im_end, 20.0), (ord("}"), 18.0)],
        ord(":"): [(ord("4"), 20.0)],
        id_qcolon: [(ord("4"), 20.0)],
    }
    slm_t = tmp_path / "crane_eos_target.slm"
    slm_d = tmp_path / "crane_eos_draft.slm"
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_crane_eos_t", slm_t, vocab_size=tok_info["vocab_size"], m_stages=4, seed=8102, scripted_transitions=trans_eos
    )
    _export_synthetic_k4_slm(
        tmp_path / "ckpt_crane_eos_d", slm_d, vocab_size=tok_info["vocab_size"], m_stages=2, seed=8103, scripted_transitions=trans_eos
    )

    ans_schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    crane_req = {
        "messages": [{"role": "user", "content": "Compute answer."}],
        "crane": True,
        "max_think_tokens": 64,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "ans", "strict": True, "schema": ans_schema},
        },
        "max_tokens": 48,
        "temperature": 0.0,
    }
    with _ServeHandle(slm_t, tok_path, draft_k=0) as srv0:
        st0, b0 = srv0.post_json("/v1/chat/completions", crane_req)
        assert st0 == 200, b0
        # Also verify 16-digit unbounded integer cap closes object cleanly under greedy '0' bias!
        st_cap, b_cap = srv0.post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Return object."}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "cap_obj",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"v": {"type": "integer"}, "ok": {"type": "boolean"}},
                            "required": ["v", "ok"],
                        },
                    },
                },
                "max_tokens": 48,
                "temperature": 0.0,
            },
        )
        assert st_cap == 200, b_cap
        cap_obj = json.loads((b_cap["choices"][0]["message"]["content"] or "").strip())
        assert isinstance(cap_obj["v"], int) and isinstance(cap_obj["ok"], bool)
        assert len(str(abs(cap_obj["v"]))) <= 16

    with _ServeHandle(slm_t, tok_path, draft_slm=slm_d, draft_k=2) as srv2:
        st2, b2 = srv2.post_json("/v1/chat/completions", crane_req)
        assert st2 == 200, b2

    c0 = b0["choices"][0]["message"]["content"] or ""
    c2 = b2["choices"][0]["message"]["content"] or ""
    assert c0 == c2, f"Natural-EOS CRANE mismatch between draft_k=0 and draft_k=2:\n  k=0: {c0!r}\n  k=2: {c2!r}"
    assert b0["timings"]["crane_forced_cutoff"] is True
    assert b2["timings"]["crane_forced_cutoff"] is True
    assert "</think>" in c0
    think_part, json_part = c0.split("</think>", 1)
    assert think_part == "49", f"Expected stop on EOS right after '49' (no rambling), got {think_part!r}"
    parsed = json.loads(json_part.strip())
    assert parsed == {"answer": 49}, f"Expected answer 49 after Natural-EOS CRANE cutoff, got {parsed}"

