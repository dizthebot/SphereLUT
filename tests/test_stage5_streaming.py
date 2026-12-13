"""Unit & parity tests for Stage 5 DDR5-streamed 7B engine, Cayley rotations, PackedCode autograd, and 2.56-2.81 bpd codebooks."""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.quantizers import quantize_linear_weight
from lattice_llm.rotations import fold_quarot_rotations
from lattice_llm.streaming_7b import (
    PackedCodeGroupScaleLinear,
    _kl_loss_topk_tail,
    calibrate_packed_e2e_kl,
    fast_kronecker_hadamard,
    fold_cayley_rotations,
    load_packed_checkpoint,
    load_splits_readonly,
    optimize_cayley_rotations_streamed,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
    streamed_evaluate_perplexity,
    streamed_precompute_teacher_logprobs,
    streamed_precompute_teacher_topk,
    verify_packed_vs_dense_parity,
    verify_zero_32tok_overlap,
)


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.to(torch.float32) * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class _TinyGQAAttn(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(d, n_kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(d, n_kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, S, -1))


class _TinyMLP(nn.Module):
    def __init__(self, d: int = 128, d_ff: int = 256) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d: int = 128, d_ff: int = 256, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d)
        self.self_attn = _TinyGQAAttn(d, n_heads=n_heads, n_kv=n_kv)
        self.post_attention_layernorm = _TinyRMSNorm(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _TinyQwenModel(nn.Module):
    """Minimal GQA causal LM mimicking Qwen2.5 (with q/k/v biases and tied lm_head)."""

    def __init__(self, vocab: int = 256, d: int = 128, d_ff: int = 256, n_layers: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=d,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=d // 4,
            rms_norm_eps=1e-6,
            rope_theta=1000000.0,
        )
        emb = nn.Embedding(vocab, d)
        with torch.no_grad():
            emb.weight.mul_(0.05)
        inner = nn.Module()
        inner.embed_tokens = emb
        inner.layers = nn.ModuleList([_TinyDecoderLayer(d, d_ff, n_heads=4, n_kv=2) for _ in range(n_layers)])
        inner.norm = _TinyRMSNorm(d)
        self.model = inner
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = emb.weight

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_kwargs: Any) -> Any:
        _ = use_cache
        inner: Any = self.model
        h = inner.embed_tokens(input_ids)
        for lyr in inner.layers:
            h = lyr(h)
        h = inner.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_packed_code_linear_forward_parity_and_autograd() -> None:
    torch.manual_seed(20261208)
    M, K = 32, 256
    W = torch.randn(M, K, dtype=torch.float32) * 0.08
    bias = torch.randn(M, dtype=torch.float32) * 0.02
    spec = {"kind": "sphere_mstage", "multishell": "8D-MultiShell-128", "scale_granularity": "group128", "scale_bits": 8}
    _, qw = quantize_linear_weight(W, spec, H=None)

    from lattice_llm.quantizers import _resolve_spec_codebooks

    Cs, gammas, _, _, _ = _resolve_spec_codebooks(spec, torch.device("cpu"))
    shared_cb = nn.Parameter(Cs[0].detach().clone())
    shared_gm = nn.Parameter(torch.tensor(gammas, dtype=torch.float32))

    # 1. Exact forward parity vs dense (FP32 and BF16, FP8 scales on/off, with online_rot_fn)
    signs = torch.where(torch.randint(0, 2, (K,)) == 0, 1.0, -1.0)
    rot_fn = lambda t: fast_kronecker_hadamard(t, signs)  # noqa: E731
    for fp8_flag in (True, False):
        mod = PackedCodeGroupScaleLinear.from_quantized_weight(
            qw, shared_cb, shared_gm, bias=bias, online_rot_fn=rot_fn, fp8_ste=fp8_flag
        )
        for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-4)):
            x = torch.randn(4, K, dtype=dt)
            y_packed = mod(x).to(torch.float32)
            w_dense = mod.effective_weight(fp8_scales=fp8_flag, dtype=dt)
            y_dense = F.linear(rot_fn(x), w_dense, mod.bias.detach().to(dt) if mod.bias is not None else None).to(torch.float32)
            diff = float((y_packed - y_dense).abs().max().item())
            assert diff < tol, f"Packed vs dense mismatch ({fp8_flag}, {dt}): {diff:.3e}"

    # 2. Central finite-difference check on ALL analytical gradients (x, scales_mult, bias, shared_cb, shared_gm)
    cb_p = nn.Parameter(Cs[0].detach().clone())
    gm_p = nn.Parameter(torch.tensor(gammas, dtype=torch.float32))
    mod = PackedCodeGroupScaleLinear.from_quantized_weight(
        qw, cb_p, gm_p, bias=bias, fp8_ste=False, train_codebook=True, train_gammas=True
    )
    x = torch.randn(3, K, dtype=torch.float32, requires_grad=True)
    w_loss = torch.randn(3, M, dtype=torch.float32)

    def _scalar_loss() -> torch.Tensor:
        return (mod(x) * w_loss).sum()

    loss0 = _scalar_loss()
    loss0.backward()

    # Strictly affine in each tested tensor -> eps=1e-2 avoids FP32 finite-difference cancellation across BLAS backends
    eps = 1e-2
    assert x.grad is not None and mod.scales_mult.grad is not None and mod.bias is not None and mod.bias.grad is not None
    assert cb_p.grad is not None and gm_p.grad is not None

    for name, tensor, grad in (
        ("x", x, x.grad.clone()),
        ("scales_mult", mod.scales_mult, mod.scales_mult.grad.clone()),
        ("bias", mod.bias, mod.bias.grad.clone()),
        ("shared_cb", cb_p, cb_p.grad.clone()),
        ("shared_gm", gm_p, gm_p.grad.clone()),
    ):
        flat_t = tensor.detach().reshape(-1)
        flat_g = grad.reshape(-1)
        # Check 8 deterministic entries per parameter
        step = max(1, flat_t.numel() // 8)
        for idx in range(0, flat_t.numel(), step):
            orig = float(flat_t[idx].item())
            with torch.no_grad():
                flat_t[idx] = orig + eps
                lp = float(_scalar_loss().item())
                flat_t[idx] = orig - eps
                lm = float(_scalar_loss().item())
                flat_t[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            an = float(flat_g[idx].item())
            err = abs(fd - an) / max(abs(fd), abs(an), 1.0)
            assert err < 2e-3, f"Autograd mismatch on {name}[{idx}]: analytic={an:.6f} vs fd={fd:.6f}"


def test_cayley_fold_exact_forward_parity_and_gqa() -> None:
    torch.manual_seed(20261208)
    model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    model.eval()
    inp = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        ref_logits = model(inp).logits.clone()

    # 1. Fold QuaRot first (unties lm_head & absorbs RMSNorm -> 1.0)
    m_rot = copy.deepcopy(model)
    fold_info = fold_quarot_rotations(m_rot, seed=20261208, register_hooks=True)

    # 2. Construct random exact orthogonal R_1 (128x128) & R_2 (2x32x32) via QR
    q1, _ = torch.linalg.qr(torch.randn(128, 128, dtype=torch.float64))
    r2s = []
    for _ in range(2):
        q2, _ = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64))
        r2s.append(q2)
    r2_stack = torch.stack(r2s, dim=0)

    c_info = fold_cayley_rotations(m_rot, r1=q1.to(torch.float32), r2_per_layer=r2_stack.to(torch.float32))
    assert c_info["r1_ortho_err"] < 1e-5
    assert c_info["r2_ortho_err"] < 1e-5

    with torch.no_grad():
        rot_logits = m_rot(inp).logits
    fold_info["remove_hooks"]()

    max_err = float((rot_logits - ref_logits).abs().max().item())
    assert max_err < 1e-4, f"Cayley R1+R2 GQA fold forward parity drift too high: {max_err:.3e}"


def test_cayley_opt_streamed_ldlq_e2e_and_ckpt_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(20261208)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    ref_model.eval()
    cal_tokens = torch.randint(0, 256, (4, 64), dtype=torch.long)

    folded = copy.deepcopy(ref_model)
    fold_info = fold_quarot_rotations(folded, seed=20261208, register_hooks=False)
    signs_r1 = fold_info["signs_r1"]
    signs_mlp = fold_info["signs_mlp"]

    spec = {
        "kind": "sphere_mstage",
        "multishell": "8D-MultiShell-128",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "beam": 4,
        "cd_iters": 1,
    }

    # 1. Alternating Cayley-Procrustes optimization (monotone!)
    r1_opt, r2_opt, c_opt_info = optimize_cayley_rotations_streamed(
        folded,
        cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cpu",
        n_sketch_seqs=2,
        sketch_seq_len=32,
        n_outer=3,
        lr_r1=2e-2,
        lr_r2=2e-2,
    )
    assert c_opt_info["energy_best"] <= c_opt_info["energy_init"] + 1e-7
    fold_cayley_rotations(folded, r1=r1_opt, r2_per_layer=r2_opt)

    # 2. Streamed Block-LDLQ -> PackedCodeGroupScaleLinear
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded,
        cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cpu",
        n_seqs=2,
        seq_slice=32,
        fp8_ste=True,
        keep_packed_on_gpu=True,
    )
    assert q_meta["bpd_eff_body"] > 2.0
    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] < 1e-4

    # 3. Streamed teacher log-probs + Packed E2E KL with joint codebook & gamma tuning
    teacher_cache = streamed_precompute_teacher_logprobs(
        ref_model, cal_tokens, seq_len=32, n_chunks=4, device="cpu"
    )
    e2e_info = calibrate_packed_e2e_kl(
        q_model,
        teacher_cache=teacher_cache,
        device="cpu",
        steps=12,
        lr_scales=5e-3,
        lr_norms=1e-3,
        lr_codebook=2e-3,
        lr_gammas=2e-3,
        train_codebook=True,
        train_gammas=True,
        quantize_group_scales_fp8=True,
    )
    assert e2e_info["kl_end"] < e2e_info["kl_start"], f"E2E KL did not decrease: {e2e_info}"

    # 4. Save packed checkpoint + FP16 parity refs, reload, and verify exact bit parity
    ckpt_dir = tmp_path / "ckpt_tiny"
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=ckpt_dir,
        model_id="tiny/qwen-test",
        model_rev="deadbeef",
        run_id="test_ms8d",
        spec=spec,
        signs_r1=signs_r1,
        signs_mlp=signs_mlp,
        probe_tokens=cal_tokens,
        metrics={"wt2_ppl": 12.34},
        cayley_r1=r1_opt,
        cayley_r2=r2_opt,
        device="cpu",
    )
    assert manifest["schema_version"] == "lattice_llm_packed_ckpt_v1"
    assert (ckpt_dir / "packed_weights.safetensors").exists()
    assert (ckpt_dir / "fp16_parity_refs.safetensors").exists()

    reloaded, _ = load_packed_checkpoint(ref_model, ckpt_dir, device="cpu")
    probe = cal_tokens[:2, :32]
    with torch.no_grad():
        lg_orig = q_model(probe).logits
        lg_re = reloaded(probe).logits
    assert float((lg_orig - lg_re).abs().max().item()) < 1e-5


def test_streamed_ppl_matches_resident_ppl_and_second_half() -> None:
    torch.manual_seed(20261208)
    model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2).to(torch.bfloat16)
    model.eval()
    tokens = torch.randint(0, 256, (4, 64), dtype=torch.long)

    r_res = streamed_evaluate_perplexity(model, tokens, device="cpu", layer_stream=False)
    r_str = streamed_evaluate_perplexity(model, tokens, device="cpu", layer_stream=True, chunk_seqs=2)

    assert math.isfinite(r_res["ppl"]) and math.isfinite(r_res["ppl_second_half"])
    assert abs(r_res["ppl"] - r_str["ppl"]) / r_res["ppl"] < 1e-4
    assert abs(r_res["ppl_second_half"] - r_str["ppl_second_half"]) / r_res["ppl_second_half"] < 1e-4


def test_readonly_holdout_loader_and_32tok_overlap_detector() -> None:
    torch.manual_seed(20261208)
    cal = torch.randint(0, 50000, (4, 256), dtype=torch.long)
    ev_clean = torch.randint(50000, 100000, (4, 256), dtype=torch.long)
    rep_clean = verify_zero_32tok_overlap(cal, {"clean": ev_clean}, ngram=32)
    assert rep_clean["total_exact_overlaps"] == 0

    ev_dirty = ev_clean.clone()
    ev_dirty[1, 40:72] = cal[2, 100:132]
    rep_dirty = verify_zero_32tok_overlap(cal, {"dirty": ev_dirty}, ngram=32)
    assert rep_dirty["total_exact_overlaps"] >= 1

    # Verify load_splits_readonly reads sealed Qwen2.5 splits without modifying results/.holdout_manifest.json
    repo_root = Path(__file__).resolve().parents[1]
    manifest_p = repo_root / "results" / ".holdout_manifest.json"
    cache_root = repo_root / "cache"
    if manifest_p.exists() and (cache_root / "splits" / "Qwen__Qwen2.5-3B").exists():
        before_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
        splits, audit = load_splits_readonly(
            "Qwen/Qwen2.5-7B", tokenizer=None, cache_root=cache_root, manifest_path=manifest_p
        )
        after_sha = hashlib.sha256(manifest_p.read_bytes()).hexdigest()
        assert before_sha == after_sha, "load_splits_readonly MUST NEVER modify .holdout_manifest.json!"
        assert audit["sha256_verified"] is True
        assert audit["overlap_32tok"]["total_exact_overlaps"] == 0
        assert splits.wt2_tokens.shape[1] == 2048


def test_stage5_new_256_281_bpd_codebooks() -> None:
    torch.manual_seed(20261208)
    W = torch.randn(32, 256, dtype=torch.float32)
    w_energy = float((W * W).sum().item())

    def _sqnr(spec: dict[str, Any]) -> tuple[float, float]:
        wq, qw = quantize_linear_weight(W, spec, H=None)
        mse = float(((W - wq) ** 2).sum().item())
        return 10.0 * math.log10(w_energy / max(mse, 1e-12)), qw.bpd_eff

    sq_4k4, bpd_4k4 = _sqnr(
        {"kind": "sphere_mstage", "codebooks": ["K4"] * 4, "gammas": [1.0, 0.75, 0.5625, 0.421875], "scale_granularity": "group128", "scale_bits": 8, "beam": 4, "cd_iters": 1}
    )
    sq_5k4, bpd_5k4 = _sqnr(
        {"kind": "sphere_mstage", "multishell": "K4-5st", "scale_granularity": "group128", "scale_bits": 8, "beam": 4, "cd_iters": 1}
    )
    sq_ms275, bpd_ms275 = _sqnr(
        {"kind": "sphere_mstage", "multishell": "8D-MultiShell-2.75b", "scale_granularity": "group128", "scale_bits": 8, "beam": 4, "cd_iters": 1}
    )
    sq_3x64, bpd_3x64 = _sqnr(
        {"kind": "sphere_mstage", "multishell": "3x-8D-64", "scale_granularity": "group128", "scale_bits": 8, "beam": 4, "cd_iters": 1}
    )
    sq_4d16, bpd_4d16 = _sqnr(
        {"kind": "sphere_mstage", "multishell": "2x-4D-16lines", "scale_granularity": "group128", "scale_bits": 8, "beam": 4, "cd_iters": 1}
    )

    assert abs(bpd_4k4 - 2.0625) < 1e-6
    assert abs(bpd_5k4 - 2.5625) < 1e-6
    assert abs(bpd_ms275 - 2.8125) < 1e-6
    assert abs(bpd_3x64 - 2.6875) < 1e-6
    assert abs(bpd_4d16 - 2.5625) < 1e-6
    assert sq_5k4 > sq_4k4 + 1.5, f"5x K(4) ({sq_5k4:.2f} dB) should strictly beat 4x K(4) ({sq_4k4:.2f} dB)"
    assert sq_ms275 > sq_5k4, f"8D-MS-2.75b ({sq_ms275:.2f} dB) should beat 5x K(4) ({sq_5k4:.2f} dB)"
    assert sq_3x64 > sq_4k4 + 2.0
    assert sq_4d16 > sq_4k4 + 1.0


def test_group_fp8_ldlq_beats_posthoc_fp8_snap() -> None:
    torch.manual_seed(20261208)
    M, K = 32, 256
    W = torch.randn(M, K, dtype=torch.float32) * 0.1
    # Anisotropic correlated Hessian so leftward Schur error compensation matters strongly
    A = torch.randn(K, K, dtype=torch.float32) * 0.05
    H = A.T @ A + torch.diag(torch.linspace(0.2, 5.0, K))

    spec_aware = {
        "kind": "sphere_mstage",
        "multishell": "8D-MultiShell-128",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
        "damp": 2e-2,
        "beam": 6,
        "cd_iters": 1,
    }
    spec_posthoc = dict(spec_aware, fp8_aware_ldlq=False)

    wq_aware, qw_aware = quantize_linear_weight(W, spec_aware, H=H)
    wq_post_fp32, qw_post = quantize_linear_weight(W, spec_posthoc, H=H)

    # Exact FP8 E4M3FN tick check on scales
    sc_round = qw_aware.scales.to(torch.float8_e4m3fn).to(torch.float32)
    assert float((qw_aware.scales.to(torch.float32) - sc_round).abs().max().item()) == 0.0

    # Simulate post-hoc FP8 snapping on the legacy LDLQ path (exact PackedCodeGroupScaleLinear behavior)
    sc_post_fp32 = qw_post.scales.to(torch.float32)
    sc_post_fp8 = sc_post_fp32.to(torch.float8_e4m3fn).to(torch.float32)
    ratio = (sc_post_fp8 / sc_post_fp32.clamp_min(1e-12)).unsqueeze(-1)
    wq_post_fp8 = (wq_post_fp32.reshape(M, 2, 128) * ratio).reshape(M, K)

    # Hessian MSE check: Group-FP8-aware LDLQ must strictly beat post-hoc FP8 snapping
    diff_a = wq_aware - W
    diff_p = wq_post_fp8 - W
    mse_aware = float(torch.einsum("mi,ij,mj->", diff_a, H, diff_a).item())
    mse_post = float(torch.einsum("mi,ij,mj->", diff_p, H, diff_p).item())
    assert mse_aware < mse_post, f"Group-FP8 LDLQ ({mse_aware:.6f}) did not beat post-hoc FP8 ({mse_post:.6f})"


def test_hessian_cayley_r2_monotone_and_topk_teacher_e2e() -> None:
    torch.manual_seed(20261208)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    with torch.no_grad():
        # Give embeddings realistic low-rank + sharp logit structure so unseen val chunks share features
        basis = torch.randn(16, 128) * 0.25
        emb_mod: Any = ref_model.model.embed_tokens
        emb_mod.weight.copy_(torch.randn(256, 16) @ basis)
    ref_model.eval()
    cal_tokens = torch.randint(0, 64, (8, 64), dtype=torch.long)

    folded = copy.deepcopy(ref_model)
    fold_info = fold_quarot_rotations(folded, seed=20261208, register_hooks=False)
    signs_mlp = fold_info["signs_mlp"]

    spec = {
        "kind": "sphere_mstage",
        "multishell": "8D-MultiShell-128",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": True,
        "fp8_aware_ldlq": True,
        "damp": 2e-2,
        "beam": 4,
        "cd_iters": 1,
    }
    q_model, q_meta = streamed_block_ldlq_quantize_model(
        folded,
        cal_tokens,
        spec=spec,
        signs_mlp=signs_mlp,
        device="cpu",
        n_seqs=8,
        seq_slice=64,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        use_cayley_r2=True,
    )
    assert q_meta["cayley_r2_hessian"]["enabled"] is True
    r2_stack = getattr(q_model, "_lattice_cayley_r2")
    assert tuple(r2_stack.shape) == (2, 32, 32)
    for l_i in range(2):
        err = float((r2_stack[l_i].T @ r2_stack[l_i] - torch.eye(32)).abs().max().item())
        assert err < 1e-4

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] < 1e-4

    # Verify Top-K + Tail KL exactness & non-negativity
    z_t = torch.randn(1, 16, 256) * 2.0
    z_q = z_t + torch.randn(1, 16, 256) * 0.3
    lp_t = F.log_softmax(z_t, dim=-1)
    vals, ids = torch.topk(lp_t, k=64, dim=-1)
    kl_self = float(_kl_loss_topk_tail(z_t, ids, vals.to(torch.float16)).item())
    kl_noisy = float(_kl_loss_topk_tail(z_q, ids, vals.to(torch.float16)).item())
    assert -1e-6 <= kl_self < 1e-4
    assert kl_noisy > kl_self + 1e-3

    # Verify Top-K teacher cache + held-out unseen validation split in calibrate_packed_e2e_kl
    tc = streamed_precompute_teacher_topk(ref_model, cal_tokens, seq_len=32, n_chunks=16, top_k=128, device="cpu")
    assert tc["mode"] == "topk" and len(tc["inps"]) == 16
    e2e = calibrate_packed_e2e_kl(
        q_model,
        teacher_cache=tc,
        device="cpu",
        steps=24,
        lr_scales=5e-3,
        lr_norms=2e-3,
        train_codebook=True,
        train_gammas=True,
        quantize_group_scales_fp8=True,
        scale_anchor_wd=0.05,
    )
    assert e2e["teacher_mode"] == "topk"
    assert e2e["n_val_chunks"] == 2
    assert e2e["kl_end"] < e2e["kl_start"], f"Unseen val KL did not decrease: {e2e}"


def test_tiled_qlut_kv_attention_exact_parity_gqa_kbias() -> None:
    """Verify tiled Tensor-Core Q-LUT attention matches reference `q_lut_k_scores` (<5e-4 FP32) with GQA + RoPE k_bias + sink-4."""
    from lattice_llm.kv_histogram import make_causal_additive_mask, make_kv_config, quantized_sdpa

    torch.manual_seed(20261208)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz, n_q, n_kv, seq_len, d_h = 2, 14, 2, 96, 128
    q = torch.randn((bsz, n_q, seq_len, d_h), device=dev, dtype=torch.float32) * 0.5
    k = torch.randn((bsz, n_kv, seq_len, d_h), device=dev, dtype=torch.float32) * 0.5
    v = torch.randn((bsz, n_kv, seq_len, d_h), device=dev, dtype=torch.float32) * 0.5
    bk_rope = torch.randn((1, n_kv, seq_len, d_h), device=dev, dtype=torch.float32) * 0.25

    causal = make_causal_additive_mask(seq_len, seq_len, device=dev, dtype=torch.float32)
    bk_exp = bk_rope.repeat_interleave(n_q // n_kv, dim=1)
    bias_scores = torch.matmul(q, bk_exp.transpose(-1, -2)) * (float(d_h) ** -0.5)
    mask_ref = causal + bias_scores

    for preset in ("ms8d_2.0b", "k4_1.5b"):
        cfg = make_kv_config(preset, pre_rotated_v=True, lut_bits=7)
        cache: dict[str, object] = {}
        out_ref, _ = quantized_sdpa(
            q,
            k,
            v,
            cfg,
            attn_mask=mask_ref,
            codebook_cache=cache,
            sink_tokens=4,
            return_probs=True,
        )
        out_fast, probs_fast = quantized_sdpa(
            q,
            k,
            v,
            cfg,
            attn_mask=None,
            codebook_cache=cache,
            sink_tokens=4,
            return_probs=False,
            is_causal=True,
            bk_rope=bk_rope,
        )
        assert probs_fast is None
        max_err = float((out_ref - out_fast).abs().max().item())
        cos = float(F.cosine_similarity(out_ref.reshape(-1), out_fast.reshape(-1), dim=0).item())
        assert max_err < 5e-4, f"{preset} tiled Q-LUT max_err too large: {max_err:.4e}"
        assert cos > 0.999999, f"{preset} tiled Q-LUT cosine drift: {cos:.7f}"

