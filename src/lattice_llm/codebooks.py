"""Verified spherical/lattice codebooks, Kerdock K(4) bent masks, and multi-shell VQ training."""

from __future__ import annotations

import hashlib
import json
import math
import os
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_CODEBOOK_DIR = Path(
    os.environ.get(
        "SPHERELUT_CODEBOOK_DIR",
        str(Path(__file__).resolve().parents[2] / "results" / "codebooks_base"),
    )
)

# Exact 8 bent-function coset sign masks decomposing Nordstrom-Robinson N_16 (Kerdock K(4))
# into 8 mutually unbiased Sylvester H_16 Hadamard bases.
# Matches Cone-RaBitQ/include/cone_rabitq/spherescan_codebooks.hpp bit-for-bit.
KERDOCK_NR16_COSET_MASKS: tuple[int, ...] = (
    0x0000,
    0x6AC0,
    0xC6A0,
    0x24E8,
    0x7228,
    0xB848,
    0x1E88,
    0x5C60,
)

_MANIFEST_ALIASES: dict[str, str] = {
    "D8_Lloyd": "SphereScan-8D-Lloyd_1.000b",
    "SphereScan-8D-Lloyd": "SphereScan-8D-Lloyd_1.000b",
    "D8_Remez": "SphereScan-8D-Remez_1.000b",
    "SphereScan-8D-Remez": "SphereScan-8D-Remez_1.000b",
    "D16_NR16": "SphereScan-16D-NR16_0.500b",
    "SphereScan-16D-NR16": "SphereScan-16D-NR16_0.500b",
    "D16_NRLp": "SphereScan-16D-NR-Lp_0.500b",
    "SphereScan-16D-NR-Lp": "SphereScan-16D-NR-Lp_0.500b",
    "D16_Remez": "SphereScan-16D-Remez_0.500b",
    "SphereScan-16D-Remez": "SphereScan-16D-Remez_0.500b",
    "SphereScan-12D-Remez": "SphereScan-12D-Remez_0.500b",
    "E8Q-FS": "E8Q-FS_8d_1.000b",
    "E8Q-C8": "E8Q-C8_8d_1.000b",
    "E8Q-C7": "E8Q-C7_8d_0.875b",
    "E8Q-C6": "E8Q-C6_8d_0.750b",
    "E8Q-C4": "E8Q-C4_8d_0.500b",
    "Cone-RaBitQ-1b": "Cone-RaBitQ-1b_4d_1.000b",
    "GrassRecord2026-8D": "GrassRecord2026-8D_0.875b",
}


def resolve_device(device: str | torch.device | None = "cuda") -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_kerdock_masks(device: str | torch.device = "cuda") -> torch.Tensor:
    """Return [8, 16] float32 +-1.0 coset sign masks matching Cone-RaBitQ's D16_NR16."""
    dev = resolve_device(device)
    masks = np.empty((8, 16), dtype=np.float32)
    for r, mask_u16 in enumerate(KERDOCK_NR16_COSET_MASKS):
        for x in range(16):
            masks[r, x] = -1.0 if ((mask_u16 >> x) & 1) else 1.0
    return torch.from_numpy(masks).to(device=dev, dtype=torch.float32)


def build_kerdock_k4_lines() -> np.ndarray:
    """Build exact algebraic (128, 16) unit antipodal lines for Kerdock K(4) = N_16."""
    C = np.empty((128, 16), dtype=np.float64)
    for r, mask_u16 in enumerate(KERDOCK_NR16_COSET_MASKS):
        for j in range(16):
            for x in range(16):
                qbit = (mask_u16 >> x) & 1
                lbit = bin(j & x).count("1") & 1
                C[r * 16 + j, x] = -0.25 if (qbit ^ lbit) else 0.25
    return C


def build_e8_shell1_lines() -> np.ndarray:
    """Build exact algebraic (120, 8) antipodal unit lines for E8 minimal shell (240 roots)."""
    lines: list[np.ndarray] = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(8):
        for j in range(i + 1, 8):
            for s2 in (-1.0, 1.0):
                v = np.zeros(8, dtype=np.float64)
                v[i] = inv_s2
                v[j] = s2 * inv_s2
                lines.append(v)
    for m in range(128):
        bits = [0] + [((m >> k) & 1) for k in range(7)]
        if sum(bits) % 2 == 0:
            v = np.array([(-0.5 if b else 0.5) * inv_s2 for b in bits], dtype=np.float64)
            lines.append(v)
    C = np.asarray(lines, dtype=np.float64)
    assert C.shape == (120, 8)
    return C


def build_bw16_shell1_lines() -> np.ndarray:
    """Build exact algebraic (2160, 16) antipodal unit lines for BW16 minimal shell (4320 vectors)."""
    lines: list[np.ndarray] = []
    inv_s8 = 1.0 / math.sqrt(8.0)
    for i in range(16):
        for j in range(i + 1, 16):
            for s2 in (-2.0, 2.0):
                v = np.zeros(16, dtype=np.float64)
                v[i] = 2.0 * inv_s8
                v[j] = s2 * inv_s8
                lines.append(v)
    rm_gen = np.zeros((5, 16), dtype=np.int64)
    rm_gen[0, :] = 1
    for b in range(4):
        for i in range(16):
            rm_gen[b + 1, i] = (i >> b) & 1
    for bits in product((0, 1), repeat=5):
        cw = (np.asarray(bits, dtype=np.int64) @ rm_gen) & 1
        if int(np.sum(cw)) != 8:
            continue
        ones = np.flatnonzero(cw)
        for m in range(128):
            sbits = [0] + [((m >> k) & 1) for k in range(7)]
            if sum(sbits) % 2 == 0:
                v = np.zeros(16, dtype=np.float64)
                for idx_k, pos in enumerate(ones):
                    v[pos] = (-1.0 if sbits[idx_k] else 1.0) * inv_s8
                lines.append(v)
    C = np.asarray(lines, dtype=np.float64)
    assert C.shape == (2160, 16)
    return C


def _parse_manifest(codebook_dir: Path = DEFAULT_CODEBOOK_DIR) -> dict[str, tuple[int, int, Path]]:
    manifest_path = codebook_dir / "manifest.txt"
    entries: dict[str, tuple[int, int, Path]] = {}
    if not manifest_path.exists():
        return entries
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(maxsplit=3)
        if len(parts) < 4:
            continue
        name, d_s, k_s, p_s = parts
        entries[name] = (int(d_s), int(k_s), Path(p_s))
    return entries


def list_available_codebooks(codebook_dir: Path = DEFAULT_CODEBOOK_DIR) -> list[str]:
    names = sorted(_parse_manifest(codebook_dir).keys())
    return names + ["K4", "E8-Shell1", "BW16-Shell1"]


def load_codebook(
    name: str,
    device: str | torch.device = "cuda",
    codebook_dir: Path = DEFAULT_CODEBOOK_DIR,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """SHA-256 verified loader for local spherical_codes_frontier .bin codebooks & algebraic shells.

    Returns (C, meta) where C has shape (K, d) float32 on `device` representing K antipodal lines
    (2*K signed codewords {+-c_k}).
    """
    dev = resolve_device(device)
    canonical = _MANIFEST_ALIASES.get(name, name)

    if canonical in ("K4", "NR16", "Kerdock-K4"):
        C_np = build_kerdock_k4_lines()
        digest = sha256_bytes(C_np.tobytes())
        C_t = torch.from_numpy(C_np.astype(np.float32)).to(dev)
        return C_t, {
            "name": "K4",
            "d": 16,
            "num_lines": 128,
            "num_codewords": 256,
            "bpd": 0.5,
            "antipodal": True,
            "unit_norm": True,
            "source": "algebraic",
            "sha256": digest,
        }

    if canonical in ("E8-Shell1", "E8-240", "E8_Shell1"):
        C_np = build_e8_shell1_lines()
        digest = sha256_bytes(C_np.tobytes())
        C_t = torch.from_numpy(C_np.astype(np.float32)).to(dev)
        return C_t, {
            "name": "E8-Shell1",
            "d": 8,
            "num_lines": 120,
            "num_codewords": 240,
            "bpd": math.log2(240) / 8.0,
            "antipodal": True,
            "unit_norm": True,
            "source": "algebraic",
            "sha256": digest,
        }

    if canonical in ("BW16-Shell1", "BW16-4320", "BW16_Shell1"):
        C_np = build_bw16_shell1_lines()
        digest = sha256_bytes(C_np.tobytes())
        C_t = torch.from_numpy(C_np.astype(np.float32)).to(dev)
        return C_t, {
            "name": "BW16-Shell1",
            "d": 16,
            "num_lines": 2160,
            "num_codewords": 4320,
            "bpd": math.log2(4320) / 16.0,
            "antipodal": True,
            "unit_norm": True,
            "source": "algebraic",
            "sha256": digest,
        }

    manifest = _parse_manifest(codebook_dir)
    if canonical not in manifest:
        raise KeyError(
            f"Unknown codebook {name!r} (canonical={canonical!r}). Available: {sorted(manifest.keys())}"
        )
    d, K, path = manifest[canonical]
    if not path.exists():
        alt = codebook_dir / path.name
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"Codebook binary missing: {path}")

    digest = sha256_file(path)
    raw = np.fromfile(path, dtype=np.float64)
    if raw.size != K * d:
        raw32 = np.fromfile(path, dtype=np.float32)
        if raw32.size == K * d:
            C_np = raw32.astype(np.float64).reshape(K, d)
        else:
            raise ValueError(
                f"Codebook {canonical} size mismatch: expected {K}x{d}={K * d}, got {raw.size} f64 / {raw32.size} f32"
            )
    else:
        C_np = raw.reshape(K, d)

    norms = np.linalg.norm(C_np, axis=1, keepdims=True)
    C_np = C_np / np.maximum(norms, 1e-12)
    C_t = torch.from_numpy(C_np.astype(np.float32)).to(dev)
    bpd = math.log2(2 * K) / d
    return C_t, {
        "name": canonical,
        "d": d,
        "num_lines": K,
        "num_codewords": 2 * K,
        "bpd": bpd,
        "antipodal": True,
        "unit_norm": True,
        "source": str(path),
        "sha256": digest,
    }


def _antipodal_kmeans_euclidean(
    X: torch.Tensor,
    K: int,
    n_iters: int = 35,
    unit_norm: bool = False,
    init_C: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fast batched antipodal Lloyd-Max k-means on X (N, d), minimizing min_{k, s in +-1} ||x - s*c_k||^2."""
    N = X.shape[0]
    dev = X.device
    if init_C is not None:
        C_mat = init_C.to(device=dev, dtype=torch.float32).clone()
    else:
        perm = torch.randperm(N, generator=generator, device="cpu").to(dev)[:K]
        C_mat = X[perm].clone()
        if unit_norm:
            C_mat = C_mat / C_mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    x2 = (X * X).sum(dim=-1, keepdim=True)
    for _ in range(n_iters):
        dots = X @ C_mat.T
        if unit_norm:
            idx = dots.abs().argmax(dim=-1)
            best_dot = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        else:
            c2 = (C_mat * C_mat).sum(dim=-1, keepdim=True).T
            dist2 = x2 + c2 - 2.0 * dots.abs()
            idx = dist2.argmin(dim=-1)
            best_dot = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        sgn = torch.where(best_dot >= 0, 1.0, -1.0).unsqueeze(1)
        signed_X = X * sgn
        new_C = torch.zeros_like(C_mat)
        counts = torch.zeros(K, device=dev, dtype=torch.float32)
        new_C.index_add_(0, idx, signed_X)
        counts.index_add_(0, idx, torch.ones(N, device=dev, dtype=torch.float32))
        empty = counts < 0.5
        if empty.any():
            n_empty = int(empty.sum().item())
            rep_idx = torch.randperm(N, generator=generator, device="cpu").to(dev)[:n_empty]
            new_C[empty] = X[rep_idx]
            counts[empty] = 1.0
        C_mat = new_C / counts.unsqueeze(1)
        if unit_norm:
            C_mat = C_mat / C_mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return C_mat.to(device=dev, dtype=torch.float32)


def _train_two_stage_residual_vq(
    X: torch.Tensor,
    K1: int,
    K2: int,
    shared: bool = False,
    fixed_gamma2: float | None = None,
    init_C1: torch.Tensor | None = None,
    n_outer: int = 16,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], list[float], float]:
    """Train 2-stage unit-norm antipodal residual codebook x ~ g1*(s1*c1 + gamma2*s2*c2)."""
    C1 = _antipodal_kmeans_euclidean(X, K1, n_iters=20, unit_norm=True, init_C=init_C1, generator=generator)
    d1 = X @ C1.T
    i1 = d1.abs().argmax(dim=-1)
    b1 = d1.gather(1, i1.unsqueeze(1)).squeeze(1)
    s1 = torch.where(b1 >= 0, 1.0, -1.0)
    g1 = float(b1.abs().mean().item())
    res1 = X - g1 * (s1.unsqueeze(1) * C1[i1])
    C2 = C1 if shared else _antipodal_kmeans_euclidean(res1, K2, n_iters=20, unit_norm=True, generator=generator)

    gamma2 = 0.56 if fixed_gamma2 is None else float(fixed_gamma2)

    i2 = torch.zeros_like(i1)
    s2 = torch.ones_like(s1)
    for _ in range(n_outer):
        d1 = X @ C1.T
        i1 = d1.abs().argmax(dim=-1)
        b1 = d1.gather(1, i1.unsqueeze(1)).squeeze(1)
        s1 = torch.where(b1 >= 0, 1.0, -1.0)
        u1 = s1.unsqueeze(1) * C1[i1]

        res = X - g1 * u1
        d2 = res @ C2.T
        i2 = d2.abs().argmax(dim=-1)
        b2 = d2.gather(1, i2.unsqueeze(1)).squeeze(1)
        s2 = torch.where(b2 >= 0, 1.0, -1.0)
        u2 = s2.unsqueeze(1) * C2[i2]

        res_for_1 = X - (g1 * gamma2) * u2
        d1 = res_for_1 @ C1.T
        i1 = d1.abs().argmax(dim=-1)
        b1 = d1.gather(1, i1.unsqueeze(1)).squeeze(1)
        s1 = torch.where(b1 >= 0, 1.0, -1.0)
        u1 = s1.unsqueeze(1) * C1[i1]

        res_for_2 = X - g1 * u1
        d2 = res_for_2 @ C2.T
        i2 = d2.abs().argmax(dim=-1)
        b2 = d2.gather(1, i2.unsqueeze(1)).squeeze(1)
        s2 = torch.where(b2 >= 0, 1.0, -1.0)
        u2 = s2.unsqueeze(1) * C2[i2]

        a11 = float((u1 * u1).sum().item())
        a12 = float((u1 * u2).sum().item())
        a22 = float((u2 * u2).sum().item())
        y1 = float((X * u1).sum().item())
        y2 = float((X * u2).sum().item())
        if fixed_gamma2 is None:
            det = max(a11 * a22 - a12 * a12, 1e-12)
            g1_new = (a22 * y1 - a12 * y2) / det
            g2_new = (a11 * y2 - a12 * y1) / det
            if g1_new > 1e-4 and g2_new > 1e-4:
                g1 = g1_new
                gamma2 = g2_new / g1_new
        else:
            u_comb = u1 + gamma2 * u2
            g1 = float((X * u_comb).sum().item() / (u_comb * u_comb).sum().clamp_min(1e-12).item())

        t1 = X - (g1 * gamma2) * u2
        t2 = X - g1 * u1
        if shared:
            new_C = torch.zeros_like(C1)
            new_C.index_add_(0, i1, g1 * s1.unsqueeze(1) * t1)
            new_C.index_add_(0, i2, (g1 * gamma2) * s2.unsqueeze(1) * t2)
            norms = new_C.norm(dim=-1, keepdim=True)
            valid = norms.squeeze(-1) > 1e-6
            C1[valid] = new_C[valid] / norms[valid]
            C2 = C1
        else:
            new_C1 = torch.zeros_like(C1)
            new_C1.index_add_(0, i1, s1.unsqueeze(1) * t1)
            n1 = new_C1.norm(dim=-1, keepdim=True)
            v1 = n1.squeeze(-1) > 1e-6
            C1[v1] = new_C1[v1] / n1[v1]

            new_C2 = torch.zeros_like(C2)
            new_C2.index_add_(0, i2, s2.unsqueeze(1) * t2)
            n2 = new_C2.norm(dim=-1, keepdim=True)
            v2 = n2.squeeze(-1) > 1e-6
            C2[v2] = new_C2[v2] / n2[v2]

    xh = g1 * (s1.unsqueeze(1) * C1[i1] + gamma2 * s2.unsqueeze(1) * C2[i2])
    mse = float(((X - xh) ** 2).mean().item() / (X**2).mean().item())
    sqnr_db = 10.0 * math.log10((1.0 - mse) / max(mse, 1e-12))
    return [C1, C2], [1.0, float(gamma2)], sqnr_db


def _train_multistage_shared_vq(
    X: torch.Tensor,
    stage_lines: list[int],
    init_gammas: list[float],
    init_C: torch.Tensor | None = None,
    n_outer: int = 16,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], list[float], float]:
    """Train m-stage unit-norm antipodal residual codebook sharing ONE base LUT C[max_K, d].

    Stage t indexes C[:stage_lines[t]] so a single 64B or 128B int8 LUT serves all stages!
    """
    m = len(stage_lines)
    max_k = max(stage_lines)
    C = _antipodal_kmeans_euclidean(X, max_k, n_iters=20, unit_norm=True, init_C=init_C, generator=generator)
    gammas = [float(g) for g in init_gammas]
    g_scale = float(X.norm(dim=-1).mean().item()) / max(math.sqrt(sum(g * g for g in gammas)), 1e-6)

    ids = [torch.zeros(X.shape[0], device=X.device, dtype=torch.long) for _ in range(m)]
    sgns = [torch.ones(X.shape[0], device=X.device, dtype=torch.float32) for _ in range(m)]

    for _ in range(n_outer):
        # Greedy init + 1 CD pass
        res = X.clone()
        for t in range(m):
            Ct = C[: stage_lines[t]]
            dots = res @ Ct.T
            it = dots.abs().argmax(dim=-1)
            bd = dots.gather(1, it.unsqueeze(1)).squeeze(1)
            st = torch.where(bd >= 0, 1.0, -1.0)
            ids[t] = it
            sgns[t] = st
            res = res - (g_scale * gammas[t] * st).unsqueeze(1) * Ct[it]

        for t in range(m):
            Ct = C[: stage_lines[t]]
            res = res + (g_scale * gammas[t] * sgns[t]).unsqueeze(1) * Ct[ids[t]]
            dots = res @ Ct.T
            it = dots.abs().argmax(dim=-1)
            bd = dots.gather(1, it.unsqueeze(1)).squeeze(1)
            st = torch.where(bd >= 0, 1.0, -1.0)
            ids[t] = it
            sgns[t] = st
            res = res - (g_scale * gammas[t] * st).unsqueeze(1) * Ct[it]

        # Exact least-squares solve for stage gains a_t = g_scale * gammas[t]
        U = [sgns[t].unsqueeze(1) * C[ids[t]] for t in range(m)]
        A = torch.zeros((m, m), device=X.device, dtype=torch.float64)
        b = torch.zeros(m, device=X.device, dtype=torch.float64)
        for i in range(m):
            b[i] = float((X * U[i]).sum().item())
            for j in range(i, m):
                v = float((U[i] * U[j]).sum().item())
                A[i, j] = v
                A[j, i] = v
        try:
            a_sol = torch.linalg.solve(A + 1e-8 * torch.eye(m, device=X.device, dtype=torch.float64), b)
            a_vals = [float(x) for x in a_sol.tolist()]
            if all(v > 1e-4 for v in a_vals):
                g_scale = a_vals[0]
                gammas = [v / g_scale for v in a_vals]
        except RuntimeError:
            pass

        # Joint unit-norm update for shared base codebook C
        new_C = torch.zeros_like(C)
        full_hat = sum(((g_scale * gammas[t]) * U[t] for t in range(m)), torch.zeros_like(X))
        for t in range(m):
            wt = g_scale * gammas[t]
            target_t = X - (full_hat - wt * U[t])
            new_C.index_add_(0, ids[t], wt * sgns[t].unsqueeze(1) * target_t)
        norms = new_C.norm(dim=-1, keepdim=True)
        valid = norms.squeeze(-1) > 1e-6
        C[valid] = new_C[valid] / norms[valid]

    full_hat = sum(
        ((g_scale * gammas[t]) * (sgns[t].unsqueeze(1) * C[ids[t]]) for t in range(m)),
        torch.zeros_like(X),
    )
    mse = float(((X - full_hat) ** 2).mean().item() / (X**2).mean().item())
    sqnr_db = 10.0 * math.log10((1.0 - mse) / max(mse, 1e-12))
    Cs_out = [C[:k] for k in stage_lines]
    return Cs_out, [float(g) for g in gammas], sqnr_db


def load_or_train_multishell(
    name: str,
    cache_dir: Path | str = Path("results/codebooks_trained"),
    device: str | torch.device = "cuda",
    seed: int = 20261208,
) -> tuple[list[torch.Tensor], list[float], dict[str, Any]]:
    """Load cached or deterministically train multi-shell / dual-stage spherical codebooks."""
    dev = resolve_device(device)
    cache_root = Path(cache_dir)

    if name in ("K4-1st", "K4-2st", "K4-3st", "K4-4st", "K4-5st"):
        C_k4, meta0 = load_codebook("K4", device=dev)
        stage_map = {
            "K4-1st": [1.0],
            "K4-2st": [1.0, 0.75],
            "K4-3st": [1.0, 0.75, 9.0 / 16.0],
            "K4-4st": [1.0, 0.75, 9.0 / 16.0, 27.0 / 64.0],
            "K4-5st": [1.0, 0.75, 9.0 / 16.0, 27.0 / 64.0, 81.0 / 256.0],
        }
        gammas = stage_map[name]
        return [C_k4 for _ in gammas], gammas, {
            "name": name,
            "d": 16,
            "num_stages": len(gammas),
            "bpd_code": 0.5 * len(gammas),
            "shared_lut": True,
            "unit_norm": True,
            "sha256": meta0["sha256"],
        }

    if name == "D8-Lloyd-2st":
        C_d8, meta0 = load_codebook("D8_Lloyd", device=dev)
        return [C_d8, C_d8], [1.0, 0.5], {
            "name": name,
            "d": 8,
            "num_stages": 2,
            "bpd_code": 2.0,
            "shared_lut": True,
            "unit_norm": True,
            "sha256": meta0["sha256"],
        }

    if name == "Nested-E8Q-FS-C4":
        C1, m1 = load_codebook("E8Q-FS", device=dev)
        C2, m2 = load_codebook("E8Q-C4", device=dev)
        return [C1, C2], [1.0, 0.56], {
            "name": name,
            "d": 8,
            "num_stages": 2,
            "bpd_code": 1.5,
            "shared_lut": False,
            "unit_norm": True,
            "sha256": sha256_bytes((m1["sha256"] + m2["sha256"]).encode()),
        }

    safe_name = name.replace("/", "_")
    npz_path = cache_root / f"{safe_name}_s{seed}.npz"
    meta_path = cache_root / f"{safe_name}_s{seed}.json"

    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(npz_path)
        if meta.get("sha256") == actual_sha:
            arrs = np.load(npz_path)
            n_st = int(meta["num_stages"])
            Cs_loaded = [torch.from_numpy(arrs[f"C{t}"].astype(np.float32)).to(dev) for t in range(n_st)]
            if meta.get("shared_lut") and n_st > 1:
                num_lines = meta.get("num_lines")
                if isinstance(num_lines, list) and len(num_lines) == n_st:
                    Cs_loaded = [Cs_loaded[0][: int(k)] for k in num_lines]
                else:
                    Cs_loaded = [Cs_loaded[0] for _ in range(n_st)]
            return Cs_loaded, [float(g) for g in meta["gammas"]], meta

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_train = 32768

    if name == "8D-MultiShell-128":
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        try:
            init_c, _ = load_codebook("D8_Lloyd", device=dev)
        except Exception:
            init_c = None
        Cs, gammas, sqnr = _train_two_stage_residual_vq(
            X, 128, 128, shared=True, fixed_gamma2=0.62, init_C1=init_c, n_outer=14, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.0, 8, True, True
    elif name == "Dual-2x8D-64":
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        Cs, gammas, sqnr = _train_two_stage_residual_vq(
            X, 64, 64, shared=False, fixed_gamma2=None, n_outer=16, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 1.75, 8, False, True
    elif name == "Dual-2x8D-128":
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        try:
            init_c, _ = load_codebook("D8_Lloyd", device=dev)
        except Exception:
            init_c = None
        Cs, gammas, sqnr = _train_two_stage_residual_vq(
            X, 128, 128, shared=False, fixed_gamma2=None, init_C1=init_c, n_outer=16, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.0, 8, False, True
    elif name == "4D-GaussVQ-128":
        X = torch.randn((n_train, 4), generator=gen, dtype=torch.float32).to(dev)
        C_vq = _antipodal_kmeans_euclidean(X, 128, n_iters=40, unit_norm=False, generator=gen)
        x2 = (X * X).sum(dim=-1, keepdim=True)
        c2 = (C_vq * C_vq).sum(dim=-1, keepdim=True).T
        dots = X @ C_vq.T
        idx = (x2 + c2 - 2.0 * dots.abs()).argmin(dim=-1)
        bd = dots.gather(1, idx.unsqueeze(1)).squeeze(1)
        sgn = torch.where(bd >= 0, 1.0, -1.0).unsqueeze(1)
        xh = sgn * C_vq[idx]
        mse = float(((X - xh) ** 2).mean().item() / (X**2).mean().item())
        sqnr = 10.0 * math.log10((1.0 - mse) / max(mse, 1e-12))
        Cs, gammas = [C_vq], [1.0]
        bpd_code, d_blk, shared_lut, unit_norm = 2.0, 4, True, False
    elif name == "4D-8lines":
        X = torch.randn((n_train, 4), generator=gen, dtype=torch.float32).to(dev)
        Cs, gammas, sqnr = _train_two_stage_residual_vq(
            X, 8, 8, shared=False, fixed_gamma2=None, n_outer=18, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.0, 4, False, True
    elif name == "Dual-8D-128-8":
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        try:
            init_c, _ = load_codebook("D8_Lloyd", device=dev)
        except Exception:
            init_c = None
        Cs, gammas, sqnr = _train_two_stage_residual_vq(
            X, 128, 8, shared=False, fixed_gamma2=None, init_C1=init_c, n_outer=16, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 1.5, 8, False, True
    elif name in ("8D-MultiShell-2.75b", "3x-8D-MS-2.75b"):
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        try:
            init_c, _ = load_codebook("D8_Lloyd", device=dev)
        except Exception:
            init_c = None
        Cs, gammas, sqnr = _train_multistage_shared_vq(
            X, [128, 128, 32], [1.0, 0.62, 0.38], init_C=init_c, n_outer=18, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.75, 8, True, True
    elif name == "3x-8D-64":
        X = torch.randn((n_train, 8), generator=gen, dtype=torch.float32).to(dev)
        Cs, gammas, sqnr = _train_multistage_shared_vq(
            X, [64, 64, 64], [1.0, 0.64, 0.41], init_C=None, n_outer=18, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.625, 8, True, True
    elif name == "2x-4D-16lines":
        X = torch.randn((n_train, 4), generator=gen, dtype=torch.float32).to(dev)
        Cs, gammas, sqnr = _train_multistage_shared_vq(
            X, [16, 16], [1.0, 0.55], init_C=None, n_outer=18, generator=gen
        )
        bpd_code, d_blk, shared_lut, unit_norm = 2.5, 4, True, True
    else:
        raise KeyError(
            f"Unknown multishell codebook {name!r}. Supported: "
            "8D-MultiShell-128, 8D-MultiShell-2.75b, 3x-8D-64, 2x-4D-16lines, "
            "Dual-2x8D-64, Dual-2x8D-128, 4D-GaussVQ-128, 4D-8lines, Dual-8D-128-8, "
            "K4-1st/2st/3st/4st/5st, D8-Lloyd-2st, Nested-E8Q-FS-C4"
        )

    cache_root.mkdir(parents=True, exist_ok=True)
    save_dict = {f"C{t}": Cs[t].detach().cpu().numpy().astype(np.float32) for t in range(len(Cs))}
    np.savez(npz_path, **save_dict)
    digest = sha256_file(npz_path)
    meta = {
        "name": name,
        "d": d_blk,
        "num_stages": len(Cs),
        "num_lines": [int(c.shape[0]) for c in Cs],
        "gammas": [float(g) for g in gammas],
        "bpd_code": bpd_code,
        "shared_lut": shared_lut,
        "unit_norm": unit_norm,
        "train_sqnr_db": round(sqnr, 4),
        "seed": seed,
        "sha256": digest,
        "path": str(npz_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return Cs, gammas, meta
