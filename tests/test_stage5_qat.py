"""Unit & end-to-end parity tests for Stage 5.2 Sparse-Logit Multi-Million-Token Packed STE-QAT."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from lattice_llm.qat_trainer import (
    PackedCodeSTELinear,
    PackedQATConfig,
    SparseTeacherShardStream,
    _BF16StateAdamW,
    _cholesky_lower_reg_normalized,
    _fast_reconstruct_w_norm,
    _GroupE2ESTELinear,
    _invert_lower_diag_blocks,
    collect_cholesky_factors,
    compute_ldlq_anchored_u_init,
    exact_sd_ldlq_absorb_layer,
    extract_rotated_fp16_weight,
    extract_sparse_topk_tail,
    filter_sequences_zero_32tok_overlap,
    run_packed_sparse_qat,
    sparse_topk_tail_kl,
    stochastic_round_fp32_to_fp16,
    streamed_build_sparse_teacher_shards,
    warm_cd_encode_gpu,
)
from lattice_llm.quantizers import _resolve_spec_codebooks, quantize_linear_weight
from lattice_llm.rotations import fold_quarot_rotations
from lattice_llm.streaming_7b import (
    PackedCodeGroupScaleLinear,
    load_packed_checkpoint,
    save_packed_checkpoint,
    streamed_block_ldlq_quantize_model,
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
        res: torch.Tensor = self.o_proj(out.transpose(1, 2).contiguous().view(B, S, -1))
        return res


class _TinyMLP(nn.Module):
    def __init__(self, d: int = 128, d_ff: int = 256) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res: torch.Tensor = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return res


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d: int = 128, d_ff: int = 256, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d)
        self.self_attn = _TinyGQAAttn(d, n_heads=n_heads, n_kv=n_kv)
        self.post_attention_layernorm = _TinyRMSNorm(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        a: torch.Tensor = self.self_attn(self.input_layernorm(x))
        x = x + a
        m: torch.Tensor = self.mlp(self.post_attention_layernorm(x))
        x = x + m
        return x


class _TinyQwenInner(nn.Module):
    def __init__(self, vocab: int, d: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        with torch.no_grad():
            self.embed_tokens.weight.mul_(0.05)
        self.layers = nn.ModuleList([_TinyDecoderLayer(d, d_ff, n_heads=4, n_kv=2) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_kwargs: Any) -> Any:
        _ = use_cache
        h = self.embed_tokens(input_ids)
        for lyr in self.layers:
            h = lyr(h)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _TinyQwenModel(nn.Module):
    """Minimal Qwen2.5-like causal LM with untied `lm_head` and `inner.forward` for chunked lm_head tests."""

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
            tie_word_embeddings=False,
        )
        self.model = _TinyQwenInner(vocab, d, d_ff, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.normal_(0.0, 0.35)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_kwargs: Any) -> Any:
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def test_sparse_topk_tail_kl_exact_and_stable() -> None:
    torch.manual_seed(20261208)
    n_tok, vocab, top_k = 32, 512, 64
    t_logits = torch.randn(n_tok, vocab, dtype=torch.float32) * 2.5
    s_logits = t_logits + torch.randn(n_tok, vocab, dtype=torch.float32) * 0.45

    t_ids, t_lps, t_tail = extract_sparse_topk_tail(t_logits, top_k=top_k)
    assert t_ids.dtype == torch.int32 and t_ids.shape == (n_tok, top_k)
    assert t_lps.dtype == torch.float16 and t_lps.shape == (n_tok, top_k)
    assert t_tail.dtype == torch.float16 and t_tail.shape == (n_tok,)

    # 1. Probability simplex conservation: sum(exp(topk)) + exp(tail) == 1
    p_sum = t_lps.to(torch.float64).exp().sum(dim=-1) + t_tail.to(torch.float64).exp()
    assert float((p_sum - 1.0).abs().max().item()) < 5e-3

    # 2. Self-KL ~ 0
    kl_self = float(sparse_topk_tail_kl(t_logits, t_ids, t_lps, t_tail).item())
    assert kl_self < 1e-4

    # 3. Exact match against independent FP64 lumped (top_k + tail) KL reference
    t_lp64 = F.log_softmax(t_logits.to(torch.float64), dim=-1)
    s_lp64 = F.log_softmax(s_logits.to(torch.float64), dim=-1)
    idx64 = t_ids.to(torch.int64)
    p_top64 = t_lp64.gather(-1, idx64).exp()
    q_top64 = s_lp64.gather(-1, idx64).exp()
    p_tail64 = (1.0 - p_top64.sum(dim=-1)).clamp_min(1e-30)
    q_tail64 = (1.0 - q_top64.sum(dim=-1)).clamp_min(1e-30)
    kl_ref64 = (
        (p_top64 * (p_top64.log() - q_top64.log())).sum(dim=-1)
        + p_tail64 * (p_tail64.log() - q_tail64.log())
    ).mean()

    kl_sparse = sparse_topk_tail_kl(s_logits, t_ids, t_lps, t_tail)
    assert abs(float(kl_sparse.item()) - float(kl_ref64.item())) < 2e-3

    # 4. Exact full-vocab recovery when top_k == vocab
    ids_full, lps_full, tail_full = extract_sparse_topk_tail(t_logits, top_k=vocab)
    kl_full_ref = (t_lp64.exp() * (t_lp64 - s_lp64)).sum(dim=-1).mean()
    kl_full = sparse_topk_tail_kl(s_logits, ids_full, lps_full, tail_full)
    assert abs(float(kl_full.item()) - float(kl_full_ref.item())) < 2e-3

    # 5. Extreme peaked logits (p_tail ~ 1e-15): zero NaNs in loss and backward gradient!
    t_peak = torch.randn(8, vocab, dtype=torch.float32) * 0.5
    t_peak[:, 7] = 45.0
    s_peak = (t_peak + torch.randn_like(t_peak) * 0.3).requires_grad_(True)
    p_ids, p_lps, p_tail = extract_sparse_topk_tail(t_peak, top_k=32)
    loss_peak = sparse_topk_tail_kl(s_peak, p_ids, p_lps, p_tail)
    loss_peak.backward()
    assert torch.isfinite(loss_peak)
    assert s_peak.grad is not None and torch.isfinite(s_peak.grad).all()


def test_filter_sequences_zero_32tok_overlap() -> None:
    torch.manual_seed(42)
    wt2 = torch.randint(0, 50000, (400,), dtype=torch.int32)
    c4 = torch.randint(0, 50000, (400,), dtype=torch.int32)
    s4096 = torch.randint(0, 50000, (400,), dtype=torch.int32)
    eval_splits = {"wt2_test": wt2, "c4_val": c4, "s4096": s4096}

    cands = torch.randint(50000, 100000, (12, 96), dtype=torch.int32)
    # Inject exact 32-token holdout leaks into seqs 2, 5, 9
    cands[2, 10:42] = wt2[100:132]
    cands[5, 50:82] = c4[200:232]
    cands[9, 0:32] = s4096[300:332]

    clean, dropped = filter_sequences_zero_32tok_overlap(cands, eval_splits, ngram=32)
    assert dropped == [2, 5, 9]
    assert clean.shape == (9, 96)

    audit = verify_zero_32tok_overlap(clean, eval_splits, ngram=32)
    assert audit["total_exact_overlaps"] == 0


def test_stochastic_round_fp32_to_fp16_unbiased() -> None:
    torch.manual_seed(12345)
    # 1.0 in FP16 has ulp = 2^-10 = 1/1024; test quarter-way point 1.0 + 0.25/1024
    target = 1.0 + 0.25 / 1024.0
    x = torch.full((200_000,), target, dtype=torch.float32)
    q = stochastic_round_fp32_to_fp16(x)
    assert q.dtype == torch.float16
    mean_q = float(q.to(torch.float64).mean().item())
    assert abs(mean_q - target) < 2e-5


@pytest.mark.parametrize("k_cb,d_blk,m_st", [(128, 8, 2), (32, 16, 4)])
def test_packed_ste_linear_forward_backward_parity(k_cb: int, d_blk: int, m_st: int) -> None:
    torch.manual_seed(2026 + k_cb)
    M, K = 32, 256
    n_blocks = K // d_blk
    group_size = 128

    cb_init = F.normalize(torch.randn(k_cb, d_blk, dtype=torch.float32), dim=-1)
    gm_init = torch.tensor([0.75 * (0.65**t) for t in range(m_st)], dtype=torch.float32)
    codes_id = torch.randint(0, k_cb, (M, n_blocks, m_st), dtype=torch.uint8)
    codes_sgn = torch.randint(0, 2, (M, n_blocks, m_st), dtype=torch.uint8) << 7
    codes = codes_id | codes_sgn
    scales_init = torch.rand(M, K // group_size, dtype=torch.float16) * 0.12 + 0.02
    bias_init = torch.randn(M, dtype=torch.float32) * 0.03

    cb_ref = nn.Parameter(cb_init.clone())
    gm_ref = nn.Parameter(gm_init.clone())
    mod_ref = PackedCodeGroupScaleLinear(
        codes=codes.clone(),
        scales_init=scales_init.clone(),
        shared_codebook=cb_ref,
        shared_gammas=gm_ref,
        group_size=group_size,
        bias=bias_init.clone(),
        fp8_ste=False,
        train_codebook=True,
        train_gammas=True,
    )

    cb_ste = nn.Parameter(cb_init.clone())
    gm_ste = nn.Parameter(gm_init.clone())
    mod_base = PackedCodeGroupScaleLinear(
        codes=codes.clone(),
        scales_init=scales_init.clone(),
        shared_codebook=cb_ste,
        shared_gammas=gm_ste,
        group_size=group_size,
        bias=bias_init.clone(),
        fp8_ste=False,
        train_codebook=True,
        train_gammas=True,
    )
    mod_ste = PackedCodeSTELinear(mod_base, enable_latent=False)

    x1 = torch.randn(4, 16, K, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    g_out = torch.randn(4, 16, M, dtype=torch.float32)

    y1 = mod_ref(x1)
    y2 = mod_ste(x2)
    assert float((y1 - y2).abs().max().item()) < 1e-5

    (y1 * g_out).sum().backward()
    (y2 * g_out).sum().backward()

    assert x1.grad is not None and x2.grad is not None
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-5
    assert mod_ref.scales_mult.grad is not None and mod_ste.scales_mult.grad is not None
    assert float((mod_ref.scales_mult.grad - mod_ste.scales_mult.grad).abs().max().item()) < 1e-4
    assert mod_ref.bias is not None and mod_ste.bias is not None
    assert mod_ref.bias.grad is not None and mod_ste.bias.grad is not None
    assert float((mod_ref.bias.grad - mod_ste.bias.grad).abs().max().item()) < 1e-4
    assert cb_ref.grad is not None and cb_ste.grad is not None
    assert float((cb_ref.grad - cb_ste.grad).abs().max().item()) < 1e-4
    assert gm_ref.grad is not None and gm_ste.grad is not None
    assert float((gm_ref.grad - gm_ste.grad).abs().max().item()) < 1e-4

    # Finite-difference spot check on shared_gammas[0]
    eps = 1e-3
    with torch.no_grad():
        gm_p = gm_init.clone()
        gm_p[0] += eps
        gm_m = gm_init.clone()
        gm_m[0] -= eps
        mod_ste.shared_gammas.copy_(gm_p)
        lp = float((mod_ste(x2.detach()) * g_out).sum().item())
        mod_ste.shared_gammas.copy_(gm_m)
        lm = float((mod_ste(x2.detach()) * g_out).sum().item())
        fd = (lp - lm) / (2.0 * eps)
    assert abs(fd - float(gm_ste.grad[0].item())) < 1e-2


def test_latent_ste_and_warm_cd_reassignment() -> None:
    torch.manual_seed(777)
    M, K = 32, 256
    W = torch.randn(M, K, dtype=torch.float32) * 0.1
    spec = {"kind": "sphere_mstage", "multishell": "8D-MultiShell-128", "scale_granularity": "group128", "scale_bits": 8}
    _, qw = quantize_linear_weight(W, spec, H=None)
    Cs, gms, _, _, _ = _resolve_spec_codebooks(spec, torch.device("cpu"))
    cb = nn.Parameter(Cs[0].detach().clone())
    gm = nn.Parameter(torch.tensor(gms, dtype=torch.float32))
    packed = PackedCodeGroupScaleLinear.from_quantized_weight(qw, cb, gm, fp8_ste=True)
    # Clamp stage-1 initial codes to < 64 to mirror e.g. 2.75b 32-line final stage
    with torch.no_grad():
        c1 = packed.codes[:, :, 1]
        packed.codes[:, :, 1] = (c1 & 0x80) | ((c1 & 0x7F) % 64)

    stage_limits = [128, 64]
    ste = PackedCodeSTELinear(
        packed,
        enable_latent=True,
        latent_on_gpu=False,
        stage_max_lines=stage_limits,
        latent_proximal_wd=0.0,
    )
    assert ste.u_lat is not None

    # 1. At init (u_lat == u_q), Warm-CD MUST perform 0 flips and preserve Stage 5.1 LDLQ codes!
    st0 = ste.reassign_codes_from_latent(cd_iters=1, hysteresis=1e-4)
    assert int(st0["flips"]) == 0
    assert st0["l2_after"] <= st0["l2_before"] + 1e-6

    # 2. Drive u_lat toward a distinct target via Adafactor STE steps, then reassign codes
    W_target = W + torch.randn_like(W) * 0.08
    ste.latent_update_lr = 0.05
    for _ in range(15):
        x = torch.randn(2, 16, K, dtype=torch.float32)
        y = ste(x)
        y_tgt = F.linear(x, W_target)
        loss = F.mse_loss(y, y_tgt)
        loss.backward()
        ste.zero_grad(set_to_none=True)

    st1 = ste.reassign_codes_from_latent(cd_iters=2, hysteresis=1e-4)
    assert int(st1["flips"]) > 0
    assert st1["l2_after"] < st1["l2_before"]
    # Respect per-stage line limit stage_max_lines[1] == 64
    assert int((ste.codes_s[1] & 0x7F).max().item()) < 64

    # 3. Unwrap back to PackedCodeGroupScaleLinear -> exact bit-identical dense weight
    ste.fold_scales_into_fp8_init()
    restored = ste.to_packed_linear(fp8_scales=True)
    assert restored.codes.shape == (M, K // 8, 2)
    x_chk = torch.randn(2, 8, K, dtype=torch.float32)
    with torch.no_grad():
        diff = float((restored(x_chk) - F.linear(x_chk, restored.effective_weight())).abs().max().item())
    assert diff < 1e-5


@pytest.mark.parametrize(
    "multishell,d_blk,m_st,stage_limits",
    [
        ("8D-MultiShell-128", 8, 2, [128, 64]),
        ("K4-4st", 16, 4, [32, 32, 32, 32]),
    ],
)
def test_rslora_and_exact_sd_ldlq_absorb_invariants(
    multishell: str,
    d_blk: int,
    m_st: int,
    stage_limits: list[int],
) -> None:
    torch.manual_seed(20261209 + d_blk)
    M, K = 32, 256
    W = torch.randn(M, K, dtype=torch.float32) * 0.1
    spec = {"kind": "sphere_mstage", "multishell": multishell, "scale_granularity": "group128", "scale_bits": 8}
    _, qw = quantize_linear_weight(W, spec, H=None)
    Cs, gms, _, _, _ = _resolve_spec_codebooks(spec, torch.device("cpu"))
    cb = nn.Parameter(Cs[0].detach().clone())
    gm = nn.Parameter(torch.tensor(gms, dtype=torch.float32))
    packed = PackedCodeGroupScaleLinear.from_quantized_weight(qw, cb, gm, fp8_ste=True)
    with torch.no_grad():
        for t, lim in enumerate(stage_limits):
            ct = packed.codes[:, :, t]
            packed.codes[:, :, t] = (ct & 0x80) | ((ct & 0x7F) % lim)

    ste = PackedCodeSTELinear(packed, enable_latent=False, stage_max_lines=stage_limits)

    # 1. rsLoRA forward & backward exact parity against dense F.linear
    ste.attach_rslora(rank=8, dtype=torch.float32)
    assert ste.lora_A is not None and ste.lora_B is not None
    with torch.no_grad():
        ste.lora_B.normal_(0.0, 0.05)
    x_test = torch.randn(3, 12, K, dtype=torch.float32, requires_grad=True)
    y_ste = ste(x_test)
    w_dense = ste.to_packed_linear(fp8_scales=ste.fp8_ste).effective_weight().detach() + ste.rslora_delta_w()
    y_ref = F.linear(x_test.detach(), w_dense)
    assert float((y_ste - y_ref).abs().max().item()) < 1e-5

    g_out = torch.randn_like(y_ste)
    (y_ste * g_out).sum().backward()
    assert x_test.grad is not None and ste.lora_A.grad is not None and ste.lora_B.grad is not None
    assert torch.isfinite(ste.lora_A.grad).all() and torch.isfinite(ste.lora_B.grad).all()

    # Build correlated SPD activation Hessian H = X^T X
    X_cal = torch.randn(512, K, dtype=torch.float32)
    # Inject strong cross-block correlations to test Sigma-Delta off-diagonal error propagation
    X_cal[:, 1:] = 0.7 * X_cal[:, 1:] + 0.3 * X_cal[:, :-1]
    H = (X_cal.T @ X_cal) / 512.0
    L_f32 = _cholesky_lower_reg_normalized(H, damp=2e-2)
    L_inv = _invert_lower_diag_blocks(L_f32, d_blk)
    L_f16 = L_f32.to(torch.float16)

    # 2. Exact fixed-point identity at alpha == 0.0 (even with FP16 L_chol!): ZERO flips & ZERO weight change!
    w_before = ste.to_packed_linear(fp8_scales=ste.fp8_ste).effective_weight().detach().clone()
    st_zero = exact_sd_ldlq_absorb_layer(ste, L_chol=L_f16, L_inv_all=L_inv, alpha=0.0, cd_iters=2, hysteresis=1e-6)
    assert st_zero["flips"] == 0
    w_after_zero = ste.to_packed_linear(fp8_scales=ste.fp8_ste).effective_weight().detach()
    assert float((w_after_zero - w_before).abs().max().item()) == 0.0

    # 3. Non-zero delta_w -> strictly reduces Hessian-weighted MSE ||(W_q - W_tgt) L||_F^2 and keeps scales fixed!
    sc_before = ste.effective_scales(fp8_scales=ste.fp8_ste).detach().clone()
    delta_w = torch.randn(M, K, dtype=torch.float32) * 0.04
    W_tgt = w_before + delta_w
    h_mse_before = float(((w_before - W_tgt) @ L_f32).pow(2).mean().item())
    st_pos = exact_sd_ldlq_absorb_layer(
        ste, L_chol=L_f16, L_inv_all=L_inv, delta_w=delta_w, alpha=1.0, cd_iters=2, hysteresis=1e-6
    )
    assert st_pos["flips"] > 0
    w_after_pos = ste.to_packed_linear(fp8_scales=ste.fp8_ste).effective_weight().detach()
    h_mse_after = float(((w_after_pos - W_tgt) @ L_f32).pow(2).mean().item())
    assert h_mse_after < h_mse_before
    # Scales strictly fixed & per-stage line limits respected
    assert float((ste.effective_scales(fp8_scales=ste.fp8_ste) - sc_before).abs().max().item()) == 0.0
    for t, lim in enumerate(stage_limits):
        assert int((ste.codes_s[t] & 0x7F).max().item()) < lim
    ste.detach_rslora()
    assert ste.lora_A is None and ste.lora_B is None


def test_collect_cholesky_factors_disk_vs_memory(tmp_path: Path) -> None:
    torch.manual_seed(99)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    cal_ids = torch.randint(0, 256, (4, 32), dtype=torch.int32)
    folded = copy.deepcopy(ref_model)
    rot_meta = fold_quarot_rotations(folded, seed=99, register_hooks=False)
    spec = {
        "kind": "sphere_mstage",
        "multishell": "8D-MultiShell-128",
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": False,
        "fp8_aware_ldlq": False,
        "cd_iters": 1,
    }
    q_model, _ = streamed_block_ldlq_quantize_model(
        folded_cpu_model=folded,
        cal_tokens=cal_ids.long(),
        spec=spec,
        signs_mlp=rot_meta["signs_mlp"],
        device="cpu",
        n_seqs=4,
        seq_slice=32,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        use_cayley_r2=False,
    )
    q_model.to("cpu")

    fac_mem = collect_cholesky_factors(q_model, cal_ids, device=torch.device("cpu"), disk_cache_dir=None, store_fp16_above_k=0)
    disk_dir = tmp_path / "lchol_test"
    fac_disk = collect_cholesky_factors(q_model, cal_ids, device=torch.device("cpu"), disk_cache_dir=disk_dir, store_fp16_above_k=0)
    assert set(fac_mem.keys()) == {0, 1}
    assert set(fac_disk.keys()) == {0, 1}
    for l_idx in (0, 1):
        p_l = fac_disk[l_idx]
        assert isinstance(p_l, Path) and p_l.exists()
        loaded = torch.load(p_l, map_location="cpu", weights_only=False)
        mem_d = fac_mem[l_idx]
        assert isinstance(mem_d, dict)
        for k in ("qkv", "o", "mlp", "down"):
            assert float((loaded[k][0] - mem_d[k][0]).abs().max().item()) == 0.0
            assert float((loaded[k][1] - mem_d[k][1]).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "multishell,train_codebook",
    [("8D-MultiShell-128", True), ("K4-4st", False)],
)
def test_e2e_packed_sparse_qat_and_ckpt_parity(
    tmp_path: Path,
    multishell: str,
    train_codebook: bool,
) -> None:
    torch.manual_seed(20261208)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    ref_model.eval()

    # Build tiny train & val token corpora with shared low-entropy structure (realistic generalization)
    all_toks = torch.randint(0, 16, (22, 40), dtype=torch.int32)
    train_tokens = all_toks[:16].contiguous()
    val_tokens = all_toks[16:].contiguous()

    # Streamed sparse Top-K + tail teacher shards (exercises shard persistence & RAM bound!)
    shard_dir = tmp_path / f"teacher_{multishell}"
    meta = streamed_build_sparse_teacher_shards(
        ref_cpu_model=ref_model,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        shard_dir=shard_dir,
        top_k=32,
        shard_seqs=8,
        device="cpu",
        layer_stream=False,
        batch_sz=4,
    )
    assert meta["n_shards"] == 2

    # Fold QuaRot + quantize packed student via Stage 5.1 engine
    folded = copy.deepcopy(ref_model)
    rot_meta = fold_quarot_rotations(folded, seed=20261208, register_hooks=False)
    spec = {
        "kind": "sphere_mstage",
        "multishell": multishell,
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": False,
        "fp8_aware_ldlq": False,
        "cd_iters": 1,
    }
    q_model, _ = streamed_block_ldlq_quantize_model(
        folded_cpu_model=folded,
        cal_tokens=train_tokens[:4].long(),
        spec=spec,
        signs_mlp=rot_meta["signs_mlp"],
        device="cpu",
        n_seqs=4,
        seq_slice=40,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        use_cayley_r2=False,
    )
    q_model.to("cpu")
    # Perturb stage-0 sign bits on 15% of blocks to simulate suboptimal PTQ Voronoi assignments
    # so Alternating PV-QAT (`rsLoRA -> Exact SD-LDLQ`) must genuinely flip discrete codes to recover!
    with torch.no_grad():
        for mod in q_model.modules():
            if isinstance(mod, PackedCodeGroupScaleLinear):
                mask = torch.rand(mod.codes.shape[:2]) < 0.15
                mod.codes[:, :, 0] = torch.where(mask, mod.codes[:, :, 0] ^ 0x80, mod.codes[:, :, 0])

    cb_before = getattr(q_model, "_lattice_shared_codebook").detach().clone()

    stream = SparseTeacherShardStream(
        shard_paths=[Path(p) for p in meta["shard_paths"]],
        val_path=Path(meta["val_path"]),
    )
    cfg = PackedQATConfig(
        total_tokens=16 * 40 * 8,  # 32 steps at bs=4, S=40 -> exercises P1, V-round SD-LDLQ, P2 FP8, P3 polish!
        microbatch_size=4,
        grad_accum=1,
        seq_len=40,
        qat_mode="pv_sd_ldlq",
        lr_scales=8.0e-3,
        lr_norms=2e-3,
        lr_codebook=5e-3,
        lr_gammas=8e-3,
        lora_rank=32,
        lr_lora=4.0e-3,
        pv_n_v_rounds=1,
        sd_alpha=1.5,
        sd_alpha_fallback=1.0,
        sd_cd_iters=1,
        hessian_seqs=8,
        hessian_cache_dir=str(tmp_path / "lchol_e2e"),
        kl_weight=1.0,
        ce_weight=0.0,
        train_codebook=train_codebook,
        train_gammas=True,
        val_every=8,
        val_max_seqs=6,
        lm_head_chunk_tokens=32,
    )
    qat_res = run_packed_sparse_qat(q_model, stream, cfg, device="cpu")
    assert stream.active_shard_ram_bytes() < 2 * 1024 * 1024
    stream.close()

    assert qat_res["qat_mode"] == "pv_sd_ldlq"
    assert qat_res["nan_steps"] == 0
    assert qat_res["val_kl_end"] < qat_res["val_kl_start"]
    assert qat_res["total_code_flips"] > 0
    # Temp lchol directory must be cleaned up unconditionally in finally!
    assert not list((tmp_path / "lchol_e2e").glob("lchol_*"))

    # CRITICAL CONTRACT: K(4) zero-multiply codebook must stay bit-exact invariant when train_codebook=False!
    cb_after = getattr(q_model, "_lattice_shared_codebook").detach().clone()
    cb_diff = float((cb_after - cb_before).abs().max().item())
    if train_codebook:
        assert cb_diff > 1e-5
    else:
        assert cb_diff == 0.0

    # Verify strict 0.0 dense-vs-packed L0 parity after QAT unwrap!
    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] == 0.0

    # Save & reload packed checkpoint preserving Cayley/QuaRot rotation tensors + SHA-256 manifest
    ckpt_dir = tmp_path / f"ckpt_{multishell}_qat"
    fake_r2 = torch.eye(32, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    manifest = save_packed_checkpoint(
        q_model=q_model,
        ckpt_dir=ckpt_dir,
        model_id="tiny-qwen",
        model_rev="deadbeef",
        run_id=f"test_{multishell}_qat",
        spec=spec,
        signs_r1=rot_meta["signs_r1"],
        signs_mlp=rot_meta["signs_mlp"],
        probe_tokens=val_tokens[:2].long(),
        metrics={"val_kl_end": qat_res["val_kl_end"]},
        cayley_r2=fake_r2,
        device="cpu",
        trained_codebook_mirror_dir=None,
    )
    assert manifest["rotations"]["has_cayley_r2"] is True
    assert manifest["parity"]["dense_vs_packed_l0_fp32"]["max_abs_diff"] == 0.0
    assert len(manifest["files"]) >= 4

    reloaded_base = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=2)
    reloaded, meta_r = load_packed_checkpoint(reloaded_base, ckpt_dir, device="cpu")
    assert meta_r["run_id"] == f"test_{multishell}_qat"
    with torch.no_grad():
        lg_orig = q_model(input_ids=val_tokens[:2].long(), use_cache=False).logits
        lg_rel = reloaded(input_ids=val_tokens[:2].long(), use_cache=False).logits
    assert float((lg_orig - lg_rel).abs().max().item()) == 0.0


def test_bf16_state_adamw_matches_fp32_adamw() -> None:
    torch.manual_seed(20261210)
    w_ref = nn.Parameter(torch.randn(64, 128, dtype=torch.float32) * 0.1)
    w_bf = nn.Parameter(w_ref.detach().clone())
    target = torch.randn(64, 128, dtype=torch.float32) * 0.1 + 0.05

    opt_ref = torch.optim.AdamW([w_ref], lr=2e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
    opt_bf = _BF16StateAdamW([w_bf], lr=2e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)

    for _ in range(20):
        x = torch.randn(16, 128, dtype=torch.float32)
        y_t = F.linear(x, target)
        opt_ref.zero_grad(set_to_none=True)
        F.mse_loss(F.linear(x, w_ref), y_t).backward()
        opt_ref.step()

        opt_bf.zero_grad(set_to_none=True)
        F.mse_loss(F.linear(x, w_bf), y_t).backward()
        opt_bf.step()

    max_diff = float((w_ref.detach() - w_bf.detach()).abs().max().item())
    assert max_diff < 5e-4, f"_BF16StateAdamW diverged from FP32 AdamW: max_diff={max_diff}"
    assert float(F.mse_loss(w_bf.detach(), target).item()) < float(F.mse_loss(w_ref.detach(), target).item()) * 1.05


@pytest.mark.parametrize(
    "multishell,train_codebook",
    [("8D-MultiShell-128", True), ("K4-4st", False)],
)
def test_group_pv_sd_ldlq_e2e_and_k4_zero_drift(
    tmp_path: Path,
    multishell: str,
    train_codebook: bool,
) -> None:
    torch.manual_seed(20261212)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=4)
    ref_model.eval()

    all_toks = torch.randint(0, 16, (22, 40), dtype=torch.int32)
    train_tokens = all_toks[:16].contiguous()
    val_tokens = all_toks[16:].contiguous()

    shard_dir = tmp_path / f"teacher_grp_{multishell}"
    meta = streamed_build_sparse_teacher_shards(
        ref_cpu_model=ref_model,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        shard_dir=shard_dir,
        top_k=32,
        shard_seqs=8,
        device="cpu",
        layer_stream=False,
        batch_sz=4,
    )

    folded = copy.deepcopy(ref_model)
    rot_meta = fold_quarot_rotations(folded, seed=20261212, register_hooks=False)
    spec = {
        "kind": "sphere_mstage",
        "multishell": multishell,
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": False,
        "fp8_aware_ldlq": False,
        "cd_iters": 1,
    }
    q_model, _ = streamed_block_ldlq_quantize_model(
        folded_cpu_model=folded,
        cal_tokens=train_tokens[:4].long(),
        spec=spec,
        signs_mlp=rot_meta["signs_mlp"],
        device="cpu",
        n_seqs=4,
        seq_slice=40,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        use_cayley_r2=False,
    )
    q_model.to("cpu")
    # Perturb 15% of stage-0 signs across all 4 layers so BOTH layer groups (0..1 and 2..3) must flip codes!
    with torch.no_grad():
        for mod in q_model.modules():
            if isinstance(mod, PackedCodeGroupScaleLinear):
                mask = torch.rand(mod.codes.shape[:2]) < 0.15
                mod.codes[:, :, 0] = torch.where(mask, mod.codes[:, :, 0] ^ 0x80, mod.codes[:, :, 0])

    cb_before = getattr(q_model, "_lattice_shared_codebook").detach().clone()

    stream = SparseTeacherShardStream(
        shard_paths=[Path(p) for p in meta["shard_paths"]],
        val_path=Path(meta["val_path"]),
    )
    cfg = PackedQATConfig(
        total_tokens=28 * 4 * 40,  # 28 steps -> P1_warm, P1_fp8, G0 (L0-1), P1_mid+L_chol, G1 (L2-3), P2, P3!
        microbatch_size=4,
        grad_accum=1,
        seq_len=40,
        qat_mode="group_pv_sd_ldlq",
        pv_group_layers=2,
        lr_group_u=1.5e-2,
        group_sd_alpha=1.0,
        group_sd_alpha_fallback=0.70,
        lr_scales=8.0e-3,
        lr_norms=2e-3,
        lr_codebook=5e-3,
        lr_gammas=8e-3,
        sd_cd_iters=1,
        hessian_seqs=8,
        hessian_cache_dir=str(tmp_path / "lchol_grp"),
        kl_weight=1.0,
        ce_weight=0.0,
        train_codebook=train_codebook,
        train_gammas=True,
        val_every=4,
        val_max_seqs=6,
        lm_head_chunk_tokens=32,
    )
    qat_res = run_packed_sparse_qat(q_model, stream, cfg, device="cpu")
    stream.close()

    assert qat_res["qat_mode"] == "group_pv_sd_ldlq"
    assert qat_res["nan_steps"] == 0
    assert qat_res["val_kl_end"] < qat_res["val_kl_start"]
    assert qat_res["total_code_flips"] > 0
    assert len(qat_res["reassign_history"]) == 2
    assert not list((tmp_path / "lchol_grp").glob("lchol_*"))

    cb_after = getattr(q_model, "_lattice_shared_codebook").detach().clone()
    cb_diff = float((cb_after - cb_before).abs().max().item())
    if train_codebook:
        assert cb_diff > 1e-5
    else:
        assert cb_diff == 0.0

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] == 0.0


def test_group_e2e_ste_linear_autograd_exactness() -> None:
    """Verify `_GroupE2ESTELinearFn` gradients (`x`, `u_lat`, `scales_mult`, `bias`) match native PyTorch STE."""
    torch.manual_seed(101)
    M, K, d_blk, gs, m_st = 32, 64, 4, 32, 2
    cb = nn.Parameter(F.normalize(torch.randn(16, d_blk), dim=-1))
    gm = nn.Parameter(torch.tensor([1.0, 0.5], dtype=torch.float32))
    codes = torch.randint(0, 16, (M, K // d_blk, m_st), dtype=torch.uint8)
    codes = codes | (torch.randint(0, 2, codes.shape, dtype=torch.uint8) << 7)
    sc_init = torch.rand(M, K // gs, dtype=torch.float16) * 0.1 + 0.02
    bias_init = torch.randn(M, dtype=torch.float32) * 0.05

    packed = PackedCodeGroupScaleLinear(
        codes=codes,
        scales_init=sc_init,
        shared_codebook=cb,
        shared_gammas=gm,
        group_size=gs,
        bias=bias_init,
        fp8_ste=True,
    )
    ste_src = PackedCodeSTELinear(packed, enable_latent=False)
    u_init = torch.randn(M, K, dtype=torch.float32) * 0.8
    mod = _GroupE2ESTELinear(ste_src, u_init=u_init, fp8_ste=True)

    x_a = torch.randn(2, 5, K, dtype=torch.float32, requires_grad=True)
    y_a = mod(x_a)
    loss_a = (y_a * torch.randn_like(y_a)).sum()
    go_mask = torch.autograd.grad(loss_a, y_a, retain_graph=True)[0].detach()
    loss_a = (y_a * go_mask).sum()
    loss_a.backward()

    # Reference explicit PyTorch STE graph
    x_b = x_a.detach().clone().requires_grad_(True)
    u_b = u_init.clone().requires_grad_(True)
    sm_b = mod.scales_mult.detach().clone().requires_grad_(True)
    b_b = bias_init.clone().requires_grad_(True)
    sc_raw = mod.scales_init.to(torch.float32) * sm_b
    from lattice_llm.streaming_7b import _fp8_quantize_e4m3

    sc_fp8 = _fp8_quantize_e4m3(sc_raw)
    sc_ste = sc_raw + (sc_fp8 - sc_raw).detach()
    u_q = _fast_reconstruct_w_norm(mod.codes_s, cb.detach(), gm.detach(), out_dtype=torch.float32)
    u_ste = u_b + (u_q - u_b.detach())
    w_eff = (u_ste.view(M, K // gs, gs) * sc_ste.unsqueeze(-1)).view(M, K)
    y_b = F.linear(x_b, w_eff, b_b)
    (y_b * go_mask).sum().backward()

    assert torch.allclose(y_a.detach(), y_b.detach(), atol=1e-5, rtol=1e-5)
    assert x_a.grad is not None and x_b.grad is not None
    assert mod.u_lat.grad is not None and u_b.grad is not None
    assert mod.scales_mult.grad is not None and sm_b.grad is not None
    assert mod.bias is not None and mod.bias.grad is not None and b_b.grad is not None
    assert (x_a.grad - x_b.grad).abs().max().item() < 1e-5
    assert (mod.u_lat.grad - u_b.grad).abs().max().item() < 1e-5
    assert (mod.scales_mult.grad - sm_b.grad).abs().max().item() < 1e-5
    assert (mod.bias.grad - b_b.grad).abs().max().item() < 1e-5


def test_extract_rotated_fp16_weight_matches_fold_cayley() -> None:
    """Verify on-demand `extract_rotated_fp16_weight` matches `fold_cayley_rotations` to `< 1e-5`."""
    from lattice_llm.streaming_7b import fold_cayley_rotations

    torch.manual_seed(202)
    model = _TinyQwenModel(vocab=64, d=32, d_ff=64, n_layers=2)
    sd_pre = {k: v.detach().clone() for k, v in model.state_dict().items()}

    q1, _ = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float64))
    q2_list = [torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))[0] for _ in range(2)]
    r1 = q1.to(torch.float32)
    r2 = torch.stack(q2_list, dim=0).to(torch.float32)

    fold_cayley_rotations(model, r1=r1, r2_per_layer=r2)

    for l_idx, lyr in enumerate(model.model.layers):
        for cname, pnames in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ):
            cont = getattr(lyr, cname)
            for pname in pnames:
                w_ref = getattr(cont, pname).weight.detach().to(torch.float32)
                w_ext = extract_rotated_fp16_weight(sd_pre, l_idx, cname, pname, cayley_r1=r1, cayley_r2=r2, head_dim=8)
                assert w_ext is not None
                assert float((w_ref - w_ext).abs().max().item()) < 1e-5


@pytest.mark.parametrize(
    "multishell,train_codebook",
    [("8D-MultiShell-128", True), ("K4-4st", False)],
)
def test_e2e_group_ste_monotonic_and_k4_zero_drift(
    tmp_path: Path,
    multishell: str,
    train_codebook: bool,
) -> None:
    """Verify `e2e_group_ste` (LDLQ-Anchored Direct E2E Group STE) lowers val_kl, flips codes, keeps K4 0.0 drift & 0.0 parity."""
    torch.manual_seed(303)
    ref_model = _TinyQwenModel(vocab=256, d=128, d_ff=256, n_layers=4)
    ref_model.eval()

    all_toks = torch.randint(0, 16, (30, 40), dtype=torch.int32)
    train_toks = all_toks[:24].contiguous()
    val_toks = all_toks[24:].contiguous()

    meta = streamed_build_sparse_teacher_shards(
        ref_cpu_model=ref_model,
        train_tokens=train_toks,
        val_tokens=val_toks,
        shard_dir=tmp_path / f"shards_e2e_ste_{multishell}",
        top_k=32,
        shard_seqs=12,
        device="cpu",
        layer_stream=False,
        batch_sz=4,
    )

    folded = copy.deepcopy(ref_model)
    rot_meta = fold_quarot_rotations(folded, seed=20261212, register_hooks=False)
    folded_sd = {k: v.detach().clone() for k, v in folded.state_dict().items()}
    spec = {
        "kind": "sphere_mstage",
        "multishell": multishell,
        "scale_granularity": "group128",
        "scale_bits": 8,
        "use_ldlq": False,
        "fp8_aware_ldlq": False,
        "cd_iters": 1,
    }
    q_model, _ = streamed_block_ldlq_quantize_model(
        folded_cpu_model=folded,
        cal_tokens=train_toks[:4].long(),
        spec=spec,
        signs_mlp=rot_meta["signs_mlp"],
        device="cpu",
        n_seqs=4,
        seq_slice=40,
        fp8_ste=True,
        keep_packed_on_gpu=True,
        use_cayley_r2=False,
    )
    q_model.to("cpu")

    # Corrupt 20% of stage-0 signs to guarantee rich improvement headroom & discrete boundary crossings
    with torch.no_grad():
        for mod in q_model.modules():
            if isinstance(mod, PackedCodeGroupScaleLinear):
                mask = torch.rand(mod.codes.shape[:2]) < 0.20
                mod.codes[:, :, 0] = torch.where(mask, mod.codes[:, :, 0] ^ 0x80, mod.codes[:, :, 0])

    # Sanity-check warm_cd_encode_gpu & compute_ldlq_anchored_u_init helpers directly
    q_layers = getattr(getattr(q_model, "model"), "layers")
    assert isinstance(q_layers, nn.ModuleList)
    first_packed = getattr(getattr(q_layers[0], "self_attn"), "q_proj")
    assert isinstance(first_packed, PackedCodeGroupScaleLinear)
    ste_probe = PackedCodeSTELinear(first_packed, enable_latent=False)
    u_anc = compute_ldlq_anchored_u_init(
        folded_sd["model.layers.0.self_attn.q_proj.weight"], ste_probe, alpha=0.9, cd_iters=1
    )
    assert u_anc.shape == (128, 128)
    c_copy = ste_probe.codes_s.clone()
    _ = warm_cd_encode_gpu(u_anc, c_copy, ste_probe.shared_codebook, ste_probe.shared_gammas, ste_probe.stage_max_lines)

    cb_before = getattr(q_model, "_lattice_shared_codebook").detach().clone()

    stream = SparseTeacherShardStream(
        shard_paths=[Path(p) for p in meta["shard_paths"]],
        val_path=Path(meta["val_path"]),
    )
    cfg = PackedQATConfig(
        total_tokens=20 * 4 * 40,  # 20 steps: 2 groups x 8 steps + 4 steps P_final
        microbatch_size=4,
        grad_accum=1,
        seq_len=40,
        qat_mode="e2e_group_ste",
        pv_group_layers=2,
        e2e_ste_lr_u=5.0e-2,
        e2e_ste_alpha=0.9,
        lr_scales=8.0e-3,
        lr_norms=2.0e-3,
        lr_codebook=5.0e-3,
        lr_gammas=8.0e-3,
        scale_anchor_wd=0.05,
        kl_weight=1.0,
        ce_weight=0.05,
        train_codebook=train_codebook,
        train_gammas=True,
        val_every=4,
        val_max_seqs=6,
        lm_head_chunk_tokens=32,
    )
    qat_res = run_packed_sparse_qat(q_model, stream, cfg, device="cpu", folded_state_dict=folded_sd)
    stream.close()

    assert qat_res["qat_mode"] == "e2e_group_ste"
    assert qat_res["nan_steps"] == 0
    assert qat_res["val_kl_end"] < qat_res["val_kl_start"]
    assert qat_res["total_code_flips"] > 0
    assert len(qat_res["group_history"]) == 2
    assert all(g["val_kl_post"] <= g["val_kl_pre"] + 1e-6 for g in qat_res["group_history"])

    cb_after = getattr(q_model, "_lattice_shared_codebook").detach().clone()
    cb_diff = float((cb_after - cb_before).abs().max().item())
    if train_codebook:
        assert cb_diff > 1e-5
    else:
        assert cb_diff == 0.0

    parity = verify_packed_vs_dense_parity(q_model, layer_idx=0, dtype=torch.float32)
    assert parity["max_abs_diff"] == 0.0
