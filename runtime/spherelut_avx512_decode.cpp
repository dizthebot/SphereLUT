#include "spherelut_avx512_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <limits>
#include <numeric>
#include <stdexcept>

#if (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)) || (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__))
#define SLM_HAS_AVX512 1
#else
#define SLM_HAS_AVX512 0
#endif

#if SLM_HAS_AVX512 && ((defined(__AVX512VBMI__) && defined(__AVX512VL__)) || (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__)))
#define SLM_HAS_AVX512_VBMI 1
#else
#define SLM_HAS_AVX512_VBMI 0
#endif

namespace slm {

namespace {

// ============================================================================
// SpinThreadPool Implementation (Pinned Physical Cores on Zen 5 9800X3D)
// ============================================================================
inline void pin_thread_to_core(int tid, int n_threads) {
#ifdef _WIN32
    DWORD_PTR cpu_idx = (n_threads <= 8) ? static_cast<DWORD_PTR>(tid * 2) : static_cast<DWORD_PTR>(tid);
    if (cpu_idx < 64) {
        SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu_idx);
    }
#else
    (void)tid;
    (void)n_threads;
#endif
}

inline void cpu_pause() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

// ============================================================================
// Fast In-Place Normalized FWHT (Power-of-2: 16, 128, 256, 512, ...)
// ============================================================================
inline void fwht_inplace_unnormalized(float* x, int n) {
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
#if SLM_HAS_AVX512
        if (len >= 16) {
            for (int i = 0; i < n; i += step) {
                float* p0 = x + i;
                float* p1 = x + i + len;
                for (int j = 0; j < len; j += 16) {
                    __m512 a = _mm512_loadu_ps(p0 + j);
                    __m512 b = _mm512_loadu_ps(p1 + j);
                    _mm512_storeu_ps(p0 + j, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(p1 + j, _mm512_sub_ps(a, b));
                }
            }
        } else
#endif
        {
            for (int i = 0; i < n; i += step) {
                for (int j = 0; j < len; ++j) {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
    }
}

inline void fwht_ortho(float* x, int n) {
    fwht_inplace_unnormalized(x, n);
    float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    int i = 0;
#if SLM_HAS_AVX512
    __m512 vs = _mm512_set1_ps(inv_sqrt_n);
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
    }
#endif
    for (; i < n; ++i) x[i] *= inv_sqrt_n;
}

// Exact zero-multiply 8xFWHT16 K(4) LUT builder for one 16-dim block -> 128 floats
inline void build_k4_lut_block_fp32(const float* x16, float* out128) {
    alignas(64) float tmp[16];
    constexpr float kInv4 = 0.25f;
    for (int r = 0; r < 8; ++r) {
        uint16_t mask = kK4MaskBits[r];
        for (int j = 0; j < 16; ++j) {
            tmp[j] = ((mask >> j) & 1u) ? -x16[j] : x16[j];
        }
        // Unrolled 4-stage FWHT16 (zero multiplies except final * 0.25f)
        for (int i = 0; i < 16; i += 2) {
            float a = tmp[i], b = tmp[i + 1];
            tmp[i] = a + b;
            tmp[i + 1] = a - b;
        }
        for (int i = 0; i < 16; i += 4) {
            for (int j = 0; j < 2; ++j) {
                float a = tmp[i + j], b = tmp[i + j + 2];
                tmp[i + j] = a + b;
                tmp[i + j + 2] = a - b;
            }
        }
        for (int i = 0; i < 16; i += 8) {
            for (int j = 0; j < 4; ++j) {
                float a = tmp[i + j], b = tmp[i + j + 4];
                tmp[i + j] = a + b;
                tmp[i + j + 4] = a - b;
            }
        }
        float* dst = out128 + r * 16;
        for (int j = 0; j < 8; ++j) {
            float a = tmp[j], b = tmp[j + 8];
            dst[j] = (a + b) * kInv4;
            dst[j + 8] = (a - b) * kInv4;
        }
    }
}

// Generic codebook dot-product LUT builder for one d_blk-dim block -> 128 floats
inline void build_generic_lut_block_fp32(const float* x, const float* cb, int d_blk, float* out128) {
#if SLM_HAS_AVX512
    if (d_blk == 8) {
        __m256 vx = _mm256_loadu_ps(x);
        for (int k = 0; k < 128; k += 4) {
            __m256 p0 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb + (k + 0) * 8));
            __m256 p1 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb + (k + 1) * 8));
            __m256 p2 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb + (k + 2) * 8));
            __m256 p3 = _mm256_mul_ps(vx, _mm256_loadu_ps(cb + (k + 3) * 8));
            __m256 h01 = _mm256_hadd_ps(p0, p1);
            __m256 h23 = _mm256_hadd_ps(p2, p3);
            __m256 h0123 = _mm256_hadd_ps(h01, h23);
            __m128 lo = _mm256_castps256_ps128(h0123);
            __m128 hi = _mm256_extractf128_ps(h0123, 1);
            __m128 sum = _mm_add_ps(lo, hi);
            _mm_storeu_ps(out128 + k, sum);
        }
    } else if (d_blk == 16) {
        __m512 vx = _mm512_loadu_ps(x);
        for (int k = 0; k < 128; ++k) {
            __m512 vc = _mm512_loadu_ps(cb + k * 16);
            out128[k] = _mm512_reduce_add_ps(_mm512_mul_ps(vx, vc));
        }
    } else
#endif
    {
        for (int k = 0; k < 128; ++k) {
            float s = 0.0f;
            const float* ck = cb + k * d_blk;
            for (int d = 0; d < d_blk; ++d) s += x[d] * ck[d];
            out128[k] = s;
        }
    }
}

// ============================================================================
// AVX-512 (with Portable Scalar Fallback) Helpers: RMSNorm, Dot, BF16, F16
// ============================================================================
inline void rmsnorm_avx512(const float* x, const float* w, float* y, int D, float eps) {
#if SLM_HAS_AVX512
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 v0 = _mm512_loadu_ps(x + i);
        __m512 v1 = _mm512_loadu_ps(x + i + 16);
        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
    }
    float ss = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < D; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    __m512 vinv = _mm512_set1_ps(inv_rms);
    i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
    for (; i < D; ++i) y[i] = x[i] * inv_rms * w[i];
#else
    float ss = 0.0f;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv_rms * w[i];
#endif
}

inline float dot_f32_fp16_avx512(const float* a, const uint16_t* b_f16, int n) {
#if SLM_HAS_AVX512
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 va0 = _mm512_loadu_ps(a + i);
        __m512 vb0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_f16 + i)));
        __m512 va1 = _mm512_loadu_ps(a + i + 16);
        __m512 vb1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_f16 + i + 16)));
        acc0 = _mm512_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm512_fmadd_ps(va1, vb1, acc1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * fp16_to_f32(b_f16[i]);
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * fp16_to_f32(b_f16[i]);
    return s;
#endif
}

inline void axpy_fp16_avx512(float w, const uint16_t* v_f16, float* out, int n) {
#if SLM_HAS_AVX512
    __m512 vw = _mm512_set1_ps(w);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v_f16 + i)));
        __m512 vo = _mm512_loadu_ps(out + i);
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vw, vv, vo));
    }
    for (; i < n; ++i) out[i] += w * fp16_to_f32(v_f16[i]);
#else
    for (int i = 0; i < n; ++i) out[i] += w * fp16_to_f32(v_f16[i]);
#endif
}

inline void store_f32_to_fp16_avx512(const float* src, uint16_t* dst, int n) {
#if SLM_HAS_AVX512
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(src + i);
        __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_fp16_rne(src[i]);
#else
    for (int i = 0; i < n; ++i) dst[i] = f32_to_fp16_rne(src[i]);
#endif
}

inline float dot_f32_bf16_avx512(const float* x, const uint16_t* w_bf16, int D) {
#if SLM_HAS_AVX512
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i));
        __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i + 16));
        __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw0), 16));
        __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw1), 16));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), w0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), w1, acc1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < D; ++i) s += x[i] * bf16_to_f32(w_bf16[i]);
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < D; ++i) s += x[i] * bf16_to_f32(w_bf16[i]);
    return s;
#endif
}

// ============================================================================
// Repack canonical [M, n_blocks, m_stages] -> [n_tiles64, n_grp, m_stages, S_blk, 64]
// Supports fusing multiple projections (e.g. Q+K+V or Gate+Up) in one call!
// ============================================================================
struct RawProjSlice {
    const uint8_t* codes = nullptr;   // [M_i, n_blocks, m_stages]
    const uint8_t* scales = nullptr;  // [M_i, n_grp]
    const float* bias = nullptr;      // [M_i] or nullptr
    int M = 0;
};

void repack_fused_cpu_proj(
    const std::vector<RawProjSlice>& slices,
    int K,
    int d_block,
    int m_stages,
    int d_draft,
    int group_size,
    SpinThreadPool& pool,
    CpuPackedProj& out
) {
    int total_M = 0;
    bool any_bias = false;
    for (const auto& s : slices) {
        total_M += s.M;
        if (s.bias != nullptr) any_bias = true;
    }
    const int n_grp = K / group_size;
    const int S_blk = group_size / d_block;
    const int n_blocks = K / d_block;
    const int n_tiles64 = (total_M + 63) / 64;
    const int eff_d = (d_draft > 0 && d_draft < m_stages) ? d_draft : 0;
    const int sfx_stages = m_stages - eff_d;

    out.M = total_M;
    out.K = K;
    out.n_grp = n_grp;
    out.S_blk = S_blk;
    out.m_stages = m_stages;
    out.d_draft = eff_d;
    out.n_tiles64 = n_tiles64;

    const size_t scales_bytes = static_cast<size_t>(n_tiles64) * n_grp * 64;
    out.scales_tiled.assign(scales_bytes, 0);
    if (eff_d == 0) {
        const size_t codes_bytes = static_cast<size_t>(n_tiles64) * n_grp * m_stages * S_blk * 64;
        out.codes_tiled.assign(codes_bytes, 0);
        out.codes_prefix.clear();
        out.codes_suffix.clear();
    } else {
        out.codes_tiled.clear();
        out.codes_prefix.assign(static_cast<size_t>(n_tiles64) * n_grp * eff_d * S_blk * 64, 0);
        out.codes_suffix.assign(static_cast<size_t>(n_tiles64) * n_grp * sfx_stages * S_blk * 64, 0);
    }
    if (any_bias) {
        out.bias.assign(total_M, 0.0f);
        int row_off = 0;
        for (const auto& s : slices) {
            if (s.bias) std::memcpy(out.bias.data() + row_off, s.bias, sizeof(float) * s.M);
            row_off += s.M;
        }
    } else {
        out.bias.clear();
    }

    // Build slice row boundaries for O(1) lookup
    std::vector<int> row_starts(slices.size() + 1, 0);
    for (size_t i = 0; i < slices.size(); ++i) row_starts[i + 1] = row_starts[i] + slices[i].M;

    pool.parallel_for([&](int tid, int nt) {
        int t0 = (n_tiles64 * tid) / nt;
        int t1 = (n_tiles64 * (tid + 1)) / nt;
        for (int tile = t0; tile < t1; ++tile) {
            const int r_base = tile * 64;
            const int r_cnt = std::min(64, total_M - r_base);
            uint8_t* dst_s_tile = out.scales_tiled.data() + static_cast<size_t>(tile) * n_grp * 64;
            uint8_t* dst_c_tile = (eff_d == 0)
                ? (out.codes_tiled.data() + static_cast<size_t>(tile) * n_grp * m_stages * S_blk * 64)
                : nullptr;
            uint8_t* dst_p_tile = (eff_d > 0)
                ? (out.codes_prefix.data() + static_cast<size_t>(tile) * n_grp * eff_d * S_blk * 64)
                : nullptr;
            uint8_t* dst_x_tile = (eff_d > 0)
                ? (out.codes_suffix.data() + static_cast<size_t>(tile) * n_grp * sfx_stages * S_blk * 64)
                : nullptr;

            for (int r = 0; r < r_cnt; ++r) {
                int global_r = r_base + r;
                size_t si = 0;
                while (si + 1 < slices.size() && global_r >= row_starts[si + 1]) ++si;
                int local_r = global_r - row_starts[si];
                const uint8_t* src_c_row = slices[si].codes + static_cast<size_t>(local_r) * n_blocks * m_stages;
                const uint8_t* src_s_row = slices[si].scales + static_cast<size_t>(local_r) * n_grp;

                for (int g = 0; g < n_grp; ++g) {
                    dst_s_tile[g * 64 + r] = src_s_row[g];
                    const uint8_t* src_cg = src_c_row + static_cast<size_t>(g * S_blk) * m_stages;
                    if (eff_d == 0) {
                        uint8_t* dst_cg = dst_c_tile + static_cast<size_t>(g) * m_stages * S_blk * 64;
                        for (int b = 0; b < S_blk; ++b) {
                            for (int st = 0; st < m_stages; ++st) {
                                dst_cg[(st * S_blk + b) * 64 + r] = src_cg[b * m_stages + st];
                            }
                        }
                    } else {
                        uint8_t* dst_pg = dst_p_tile + static_cast<size_t>(g) * eff_d * S_blk * 64;
                        uint8_t* dst_xg = dst_x_tile + static_cast<size_t>(g) * sfx_stages * S_blk * 64;
                        for (int b = 0; b < S_blk; ++b) {
                            for (int st = 0; st < eff_d; ++st) {
                                dst_pg[(st * S_blk + b) * 64 + r] = src_cg[b * m_stages + st];
                            }
                            for (int st = eff_d; st < m_stages; ++st) {
                                dst_xg[((st - eff_d) * S_blk + b) * 64 + r] = src_cg[b * m_stages + st];
                            }
                        }
                    }
                }
            }
        }
    });
}

// Helper: resolve stage code pointer for either unsplit (d_split == 0) or two-pointer split-slab (d_split > 0)
inline const uint8_t* stage_code_ptr(
    const uint8_t* c_prefix_tile,
    const uint8_t* c_suffix_tile,
    int g,
    int st,
    int d_split,
    int total_stages,
    int S_blk
) {
    if (d_split == 0) {
        return c_prefix_tile + (static_cast<size_t>(g) * total_stages + st) * S_blk * 64;
    }
    if (st < d_split) {
        return c_prefix_tile + (static_cast<size_t>(g) * d_split + st) * S_blk * 64;
    }
    const int sfx_stages = total_stages - d_split;
    return c_suffix_tile + (static_cast<size_t>(g) * sfx_stages + (st - d_split)) * S_blk * 64;
}

// ============================================================================
// Inner AVX-512 GEMV Tile Kernels (64 output rows per tile)
// ============================================================================

// Mode 1: AVX-512 VPERMI2W (15-bit per-group LUT -> <1e-4 precision, ~330 GB/s compute!)
inline void gemv_tile64_vpermi2w(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const int16_t* __restrict lut_i16,
    const float* __restrict lut_grp_scale,
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int n_grp,
    int d_split,
    int total_stages,
    int run_stages,
    int S_blk,
    float* __restrict y_tile,  // 64 floats
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
    alignas(64) float tmp[64];
#if SLM_HAS_AVX512
    __m512 f_acc0 = _mm512_setzero_ps();
    __m512 f_acc1 = _mm512_setzero_ps();
    __m512 f_acc2 = _mm512_setzero_ps();
    __m512 f_acc3 = _mm512_setzero_ps();

    const __m512i v_idx_mask = _mm512_set1_epi16(0x3F);
    const __m512i v_bit6 = _mm512_set1_epi16(0x40);
    const __m512i v_bit7 = _mm512_set1_epi16(0x80);
    const __m512i v_zero = _mm512_setzero_si512();

    for (int g = 0; g < n_grp; ++g) {
        const uint8_t* s_g = s_tile + g * 64;
        // Decode 64 FP8 group scales via scalar table -> 4x __m512
        alignas(64) float sc_f[64];
        const float g_scale = lut_grp_scale[g];
        for (int r = 0; r < 64; ++r) sc_f[r] = fp8_lut[s_g[r]] * g_scale;
        __m512 vsc0 = _mm512_load_ps(sc_f + 0);
        __m512 vsc1 = _mm512_load_ps(sc_f + 16);
        __m512 vsc2 = _mm512_load_ps(sc_f + 32);
        __m512 vsc3 = _mm512_load_ps(sc_f + 48);

        const int16_t* lut_g = lut_i16 + static_cast<size_t>(g * S_blk) * 128;

        __m512 grp0 = _mm512_setzero_ps();
        __m512 grp1 = _mm512_setzero_ps();
        __m512 grp2 = _mm512_setzero_ps();
        __m512 grp3 = _mm512_setzero_ps();

        for (int st = 0; st < run_stages; ++st) {
            __m512i i_acc0 = v_zero;
            __m512i i_acc1 = v_zero;
            __m512i i_acc2 = v_zero;
            __m512i i_acc3 = v_zero;

            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            for (int b = 0; b < S_blk; ++b) {
                const int16_t* lb = lut_g + b * 128;
                __m512i l0 = _mm512_loadu_si512(lb + 0);
                __m512i l1 = _mm512_loadu_si512(lb + 32);
                __m512i l2 = _mm512_loadu_si512(lb + 64);
                __m512i l3 = _mm512_loadu_si512(lb + 96);

                const uint8_t* cb = c_st + b * 64;
                // Rows 0..31
                __m512i c_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb)));
                __m512i idx_lo = _mm512_and_si512(c_lo, v_idx_mask);
                __mmask32 hi_lo = _mm512_test_epi16_mask(c_lo, v_bit6);
                __mmask32 neg_lo = _mm512_test_epi16_mask(c_lo, v_bit7);
                __m512i v01 = _mm512_permutex2var_epi16(l0, idx_lo, l1);
                __m512i v23 = _mm512_permutex2var_epi16(l2, idx_lo, l3);
                __m512i val_lo = _mm512_mask_mov_epi16(v01, hi_lo, v23);
                val_lo = _mm512_mask_sub_epi16(val_lo, neg_lo, v_zero, val_lo);
                i_acc0 = _mm512_add_epi32(i_acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_lo)));
                i_acc1 = _mm512_add_epi32(i_acc1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_lo, 1)));

                // Rows 32..63
                __m512i c_hi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb + 32)));
                __m512i idx_hi = _mm512_and_si512(c_hi, v_idx_mask);
                __mmask32 hi_hi = _mm512_test_epi16_mask(c_hi, v_bit6);
                __mmask32 neg_hi = _mm512_test_epi16_mask(c_hi, v_bit7);
                __m512i w01 = _mm512_permutex2var_epi16(l0, idx_hi, l1);
                __m512i w23 = _mm512_permutex2var_epi16(l2, idx_hi, l3);
                __m512i val_hi = _mm512_mask_mov_epi16(w01, hi_hi, w23);
                val_hi = _mm512_mask_sub_epi16(val_hi, neg_hi, v_zero, val_hi);
                i_acc2 = _mm512_add_epi32(i_acc2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_hi)));
                i_acc3 = _mm512_add_epi32(i_acc3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_hi, 1)));
            }

            __m512 vg = _mm512_set1_ps(gammas[st]);
            grp0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i_acc0), vg, grp0);
            grp1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i_acc1), vg, grp1);
            grp2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i_acc2), vg, grp2);
            grp3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(i_acc3), vg, grp3);
        }

        f_acc0 = _mm512_fmadd_ps(grp0, vsc0, f_acc0);
        f_acc1 = _mm512_fmadd_ps(grp1, vsc1, f_acc1);
        f_acc2 = _mm512_fmadd_ps(grp2, vsc2, f_acc2);
        f_acc3 = _mm512_fmadd_ps(grp3, vsc3, f_acc3);
    }

    _mm512_store_ps(tmp + 0, f_acc0);
    _mm512_store_ps(tmp + 16, f_acc1);
    _mm512_store_ps(tmp + 32, f_acc2);
    _mm512_store_ps(tmp + 48, f_acc3);
#else
    std::memset(tmp, 0, sizeof(tmp));
    for (int g = 0; g < n_grp; ++g) {
        const uint8_t* s_g = s_tile + g * 64;
        const float g_scale = lut_grp_scale[g];
        const int16_t* lut_g = lut_i16 + static_cast<size_t>(g * S_blk) * 128;
        float grp[64] = {0.0f};
        for (int st = 0; st < run_stages; ++st) {
            int32_t i_acc[64] = {0};
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            for (int b = 0; b < S_blk; ++b) {
                const int16_t* lb = lut_g + b * 128;
                const uint8_t* cb = c_st + b * 64;
                for (int r = 0; r < 64; ++r) {
                    uint8_t c = cb[r];
                    int32_t v = static_cast<int32_t>(lb[c & 0x7Fu]);
                    i_acc[r] += (c & 0x80u) ? -v : v;
                }
            }
            const float gm = gammas[st];
            for (int r = 0; r < 64; ++r) grp[r] += static_cast<float>(i_acc[r]) * gm;
        }
        for (int r = 0; r < 64; ++r) tmp[r] += grp[r] * (fp8_lut[s_g[r]] * g_scale);
    }
#endif

    if (add_to_y) {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += tmp[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += tmp[r];
        }
    } else {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = tmp[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = tmp[r];
        }
    }
}

// Mode 2: AVX-512 VPERMI2B (7-bit Signed8Bit [-127,+127] per-group LUT -> maximum VBMI SIMD throughput!)
inline void gemv_tile64_vpermi2b(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const int8_t* __restrict lut_i8,
    const float* __restrict lut_grp_scale,
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int n_grp,
    int d_split,
    int total_stages,
    int run_stages,
    int S_blk,
    float* __restrict y_tile,
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
#if SLM_HAS_AVX512_VBMI
    __m512 f_acc0 = _mm512_setzero_ps();
    __m512 f_acc1 = _mm512_setzero_ps();
    __m512 f_acc2 = _mm512_setzero_ps();
    __m512 f_acc3 = _mm512_setzero_ps();
    const __m512i v_idx_mask = _mm512_set1_epi8(0x7F);
    const __m512i v_bit7 = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v_zero = _mm512_setzero_si512();

    for (int g = 0; g < n_grp; ++g) {
        const uint8_t* s_g = s_tile + g * 64;
        alignas(64) float sc_f[64];
        const float g_scale = lut_grp_scale[g];
        for (int r = 0; r < 64; ++r) sc_f[r] = fp8_lut[s_g[r]] * g_scale;
        __m512 vsc0 = _mm512_load_ps(sc_f + 0);
        __m512 vsc1 = _mm512_load_ps(sc_f + 16);
        __m512 vsc2 = _mm512_load_ps(sc_f + 32);
        __m512 vsc3 = _mm512_load_ps(sc_f + 48);

        const int8_t* lut_g = lut_i8 + static_cast<size_t>(g * S_blk) * 128;

        __m512 grp0 = _mm512_setzero_ps();
        __m512 grp1 = _mm512_setzero_ps();
        __m512 grp2 = _mm512_setzero_ps();
        __m512 grp3 = _mm512_setzero_ps();

        for (int st = 0; st < run_stages; ++st) {
            __m512i i_lo = v_zero;  // 32 int16 lanes (rows 0..31), max 16*127 = 2032 << 32767!
            __m512i i_hi = v_zero;  // 32 int16 lanes (rows 32..63)

            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            for (int b = 0; b < S_blk; ++b) {
                const int8_t* lb = lut_g + b * 128;
                __m512i l0 = _mm512_loadu_si512(lb + 0);
                __m512i l1 = _mm512_loadu_si512(lb + 64);

                __m512i codes = _mm512_loadu_si512(c_st + b * 64);
                __m512i idx = _mm512_and_si512(codes, v_idx_mask);
                __mmask64 neg = _mm512_test_epi8_mask(codes, v_bit7);
                __m512i val = _mm512_permutex2var_epi8(l0, idx, l1);
                val = _mm512_mask_sub_epi8(val, neg, v_zero, val);

                i_lo = _mm512_add_epi16(i_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(val)));
                i_hi = _mm512_add_epi16(i_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(val, 1)));
            }

            __m512 vg = _mm512_set1_ps(gammas[st]);
            grp0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(i_lo))), vg, grp0);
            grp1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(i_lo, 1))), vg, grp1);
            grp2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(i_hi))), vg, grp2);
            grp3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(i_hi, 1))), vg, grp3);
        }

        f_acc0 = _mm512_fmadd_ps(grp0, vsc0, f_acc0);
        f_acc1 = _mm512_fmadd_ps(grp1, vsc1, f_acc1);
        f_acc2 = _mm512_fmadd_ps(grp2, vsc2, f_acc2);
        f_acc3 = _mm512_fmadd_ps(grp3, vsc3, f_acc3);
    }

    alignas(64) float tmp[64];
    _mm512_store_ps(tmp + 0, f_acc0);
    _mm512_store_ps(tmp + 16, f_acc1);
    _mm512_store_ps(tmp + 32, f_acc2);
    _mm512_store_ps(tmp + 48, f_acc3);

    if (add_to_y) {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += tmp[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += tmp[r];
        }
    } else {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = tmp[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = tmp[r];
        }
    }
#else
    (void)c_prefix_tile; (void)c_suffix_tile; (void)s_tile; (void)lut_i8; (void)lut_grp_scale; (void)gammas; (void)fp8_lut;
    (void)n_grp; (void)d_split; (void)total_stages; (void)run_stages; (void)S_blk; (void)y_tile; (void)valid_rows; (void)bias_tile; (void)add_to_y;
    throw std::runtime_error("AVX-512 VBMI not compiled in");
#endif
}

// Mode 0: Exact FP32 L1D-cached branchless 256-entry LUT (ZERO LUT quantization error!)
inline void gemv_tile64_fp32_exact(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const float* __restrict lut_fp32_signed256,  // [n_blocks, 256] (+LUT[0..127], -LUT[0..127])
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int n_grp,
    int d_split,
    int total_stages,
    int run_stages,
    int S_blk,
    float* __restrict y_tile,
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
    alignas(64) float acc[64] = {0.0f};
    alignas(64) float grp[64];

    for (int g = 0; g < n_grp; ++g) {
        std::memset(grp, 0, sizeof(grp));
        const float* lut_g = lut_fp32_signed256 + static_cast<size_t>(g * S_blk) * 256;

        for (int st = 0; st < run_stages; ++st) {
            const float gm = gammas[st];
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            alignas(64) float st_acc[64] = {0.0f};

            for (int b = 0; b < S_blk; ++b) {
                const float* lb = lut_g + b * 256;
                const uint8_t* cb = c_st + b * 64;
                // Unrolled 4x for Zen 5 dual/triple L1D load throughput
                for (int r = 0; r < 64; r += 4) {
                    st_acc[r + 0] += lb[cb[r + 0]];
                    st_acc[r + 1] += lb[cb[r + 1]];
                    st_acc[r + 2] += lb[cb[r + 2]];
                    st_acc[r + 3] += lb[cb[r + 3]];
                }
            }
#if SLM_HAS_AVX512
            __m512 vgm = _mm512_set1_ps(gm);
            for (int k = 0; k < 64; k += 16) {
                _mm512_store_ps(grp + k, _mm512_fmadd_ps(_mm512_load_ps(st_acc + k), vgm, _mm512_load_ps(grp + k)));
            }
#else
            for (int k = 0; k < 64; ++k) grp[k] += st_acc[k] * gm;
#endif
        }

        const uint8_t* s_g = s_tile + g * 64;
        for (int r = 0; r < 64; ++r) {
            acc[r] += grp[r] * fp8_lut[s_g[r]];
        }
    }

    if (add_to_y) {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += acc[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] += acc[r];
        }
    } else {
        if (bias_tile) {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = acc[r] + bias_tile[r];
        } else {
            for (int r = 0; r < valid_rows; ++r) y_tile[r] = acc[r];
        }
    }
}

// ============================================================================
// Batched Prefill AVX-512 GEMM Tile Kernels (BT <= 16 tokens share 1 DDR5 read!)
// Bit-identical to calling single-token GEMV BT times in sequence!
// ============================================================================
inline void gemm_tile64_vpermi2w_batch(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const int16_t* __restrict lut_i16_batch,      // [BT, n_blocks, 128]
    const float* __restrict lut_grp_scale_batch,  // [BT, n_grp]
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int BT,
    int M_stride,
    int n_grp,
    int d_split,
    int total_stages,
    int S_blk,
    float* __restrict y_batch_base,               // &y_batch[0 * M + r0]
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
    constexpr int kMaxBT = 16;
    const size_t lut_tok_stride = static_cast<size_t>(n_grp) * S_blk * 128;

    alignas(64) float f_acc[kMaxBT][64];
    std::memset(f_acc, 0, sizeof(float) * 64 * BT);

#if SLM_HAS_AVX512
    const __m512i v_idx_mask = _mm512_set1_epi16(0x3F);
    const __m512i v_bit6 = _mm512_set1_epi16(0x40);
    const __m512i v_bit7 = _mm512_set1_epi16(0x80);
    const __m512i v_zero = _mm512_setzero_si512();

    for (int g = 0; g < n_grp; ++g) {
        const size_t g_lut_off = static_cast<size_t>(g * S_blk) * 128;

        alignas(64) float grp[kMaxBT][64];
        std::memset(grp, 0, sizeof(float) * 64 * BT);

        for (int st = 0; st < total_stages; ++st) {
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            const __m512 vg = _mm512_set1_ps(gammas[st]);

            int t0 = 0;
            for (; t0 + 4 <= BT; t0 += 4) {
                __m512i a00 = v_zero, a01 = v_zero, a02 = v_zero, a03 = v_zero;
                __m512i a10 = v_zero, a11 = v_zero, a12 = v_zero, a13 = v_zero;
                __m512i a20 = v_zero, a21 = v_zero, a22 = v_zero, a23 = v_zero;
                __m512i a30 = v_zero, a31 = v_zero, a32 = v_zero, a33 = v_zero;

                const int16_t* lt0 = lut_i16_batch + static_cast<size_t>(t0 + 0) * lut_tok_stride + g_lut_off;
                const int16_t* lt1 = lut_i16_batch + static_cast<size_t>(t0 + 1) * lut_tok_stride + g_lut_off;
                const int16_t* lt2 = lut_i16_batch + static_cast<size_t>(t0 + 2) * lut_tok_stride + g_lut_off;
                const int16_t* lt3 = lut_i16_batch + static_cast<size_t>(t0 + 3) * lut_tok_stride + g_lut_off;

                for (int b = 0; b < S_blk; ++b) {
                    const uint8_t* cb = c_st + b * 64;
                    __m512i c_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb)));
                    __m512i idx_lo = _mm512_and_si512(c_lo, v_idx_mask);
                    __mmask32 hi_lo = _mm512_test_epi16_mask(c_lo, v_bit6);
                    __mmask32 neg_lo = _mm512_test_epi16_mask(c_lo, v_bit7);

                    __m512i c_hi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb + 32)));
                    __m512i idx_hi = _mm512_and_si512(c_hi, v_idx_mask);
                    __mmask32 hi_hi = _mm512_test_epi16_mask(c_hi, v_bit6);
                    __mmask32 neg_hi = _mm512_test_epi16_mask(c_hi, v_bit7);

                    auto accum_tok = [&](const int16_t* lb, __m512i& r0, __m512i& r1, __m512i& r2, __m512i& r3) {
                        __m512i l0 = _mm512_loadu_si512(lb + 0);
                        __m512i l1 = _mm512_loadu_si512(lb + 32);
                        __m512i l2 = _mm512_loadu_si512(lb + 64);
                        __m512i l3 = _mm512_loadu_si512(lb + 96);

                        __m512i v01 = _mm512_permutex2var_epi16(l0, idx_lo, l1);
                        __m512i v23 = _mm512_permutex2var_epi16(l2, idx_lo, l3);
                        __m512i val_lo = _mm512_mask_mov_epi16(v01, hi_lo, v23);
                        val_lo = _mm512_mask_sub_epi16(val_lo, neg_lo, v_zero, val_lo);
                        r0 = _mm512_add_epi32(r0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_lo)));
                        r1 = _mm512_add_epi32(r1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_lo, 1)));

                        __m512i w01 = _mm512_permutex2var_epi16(l0, idx_hi, l1);
                        __m512i w23 = _mm512_permutex2var_epi16(l2, idx_hi, l3);
                        __m512i val_hi = _mm512_mask_mov_epi16(w01, hi_hi, w23);
                        val_hi = _mm512_mask_sub_epi16(val_hi, neg_hi, v_zero, val_hi);
                        r2 = _mm512_add_epi32(r2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_hi)));
                        r3 = _mm512_add_epi32(r3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_hi, 1)));
                    };

                    const int boff = b * 128;
                    accum_tok(lt0 + boff, a00, a01, a02, a03);
                    accum_tok(lt1 + boff, a10, a11, a12, a13);
                    accum_tok(lt2 + boff, a20, a21, a22, a23);
                    accum_tok(lt3 + boff, a30, a31, a32, a33);
                }

                auto flush_grp = [&](int t, __m512i r0, __m512i r1, __m512i r2, __m512i r3) {
                    _mm512_store_ps(grp[t] + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(r0), vg, _mm512_load_ps(grp[t] + 0)));
                    _mm512_store_ps(grp[t] + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(r1), vg, _mm512_load_ps(grp[t] + 16)));
                    _mm512_store_ps(grp[t] + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(r2), vg, _mm512_load_ps(grp[t] + 32)));
                    _mm512_store_ps(grp[t] + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(r3), vg, _mm512_load_ps(grp[t] + 48)));
                };
                flush_grp(t0 + 0, a00, a01, a02, a03);
                flush_grp(t0 + 1, a10, a11, a12, a13);
                flush_grp(t0 + 2, a20, a21, a22, a23);
                flush_grp(t0 + 3, a30, a31, a32, a33);
            }
            for (; t0 < BT; ++t0) {
                __m512i a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                const int16_t* lt = lut_i16_batch + static_cast<size_t>(t0) * lut_tok_stride + g_lut_off;
                for (int b = 0; b < S_blk; ++b) {
                    const uint8_t* cb = c_st + b * 64;
                    __m512i c_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb)));
                    __m512i idx_lo = _mm512_and_si512(c_lo, v_idx_mask);
                    __mmask32 hi_lo = _mm512_test_epi16_mask(c_lo, v_bit6);
                    __mmask32 neg_lo = _mm512_test_epi16_mask(c_lo, v_bit7);
                    __m512i c_hi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cb + 32)));
                    __m512i idx_hi = _mm512_and_si512(c_hi, v_idx_mask);
                    __mmask32 hi_hi = _mm512_test_epi16_mask(c_hi, v_bit6);
                    __mmask32 neg_hi = _mm512_test_epi16_mask(c_hi, v_bit7);

                    const int16_t* lb = lt + b * 128;
                    __m512i l0 = _mm512_loadu_si512(lb + 0);
                    __m512i l1 = _mm512_loadu_si512(lb + 32);
                    __m512i l2 = _mm512_loadu_si512(lb + 64);
                    __m512i l3 = _mm512_loadu_si512(lb + 96);

                    __m512i v01 = _mm512_permutex2var_epi16(l0, idx_lo, l1);
                    __m512i v23 = _mm512_permutex2var_epi16(l2, idx_lo, l3);
                    __m512i val_lo = _mm512_mask_mov_epi16(v01, hi_lo, v23);
                    val_lo = _mm512_mask_sub_epi16(val_lo, neg_lo, v_zero, val_lo);
                    a0 = _mm512_add_epi32(a0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_lo)));
                    a1 = _mm512_add_epi32(a1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_lo, 1)));

                    __m512i w01 = _mm512_permutex2var_epi16(l0, idx_hi, l1);
                    __m512i w23 = _mm512_permutex2var_epi16(l2, idx_hi, l3);
                    __m512i val_hi = _mm512_mask_mov_epi16(w01, hi_hi, w23);
                    val_hi = _mm512_mask_sub_epi16(val_hi, neg_hi, v_zero, val_hi);
                    a2 = _mm512_add_epi32(a2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_hi)));
                    a3 = _mm512_add_epi32(a3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_hi, 1)));
                }
                _mm512_store_ps(grp[t0] + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), vg, _mm512_load_ps(grp[t0] + 0)));
                _mm512_store_ps(grp[t0] + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), vg, _mm512_load_ps(grp[t0] + 16)));
                _mm512_store_ps(grp[t0] + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), vg, _mm512_load_ps(grp[t0] + 32)));
                _mm512_store_ps(grp[t0] + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), vg, _mm512_load_ps(grp[t0] + 48)));
            }
        }

        const uint8_t* s_g = s_tile + g * 64;
        alignas(64) float sc_raw[64];
        for (int r = 0; r < 64; ++r) sc_raw[r] = fp8_lut[s_g[r]];
        __m512 vs0 = _mm512_load_ps(sc_raw + 0);
        __m512 vs1 = _mm512_load_ps(sc_raw + 16);
        __m512 vs2 = _mm512_load_ps(sc_raw + 32);
        __m512 vs3 = _mm512_load_ps(sc_raw + 48);

        for (int t = 0; t < BT; ++t) {
            __m512 vgs = _mm512_set1_ps(lut_grp_scale_batch[static_cast<size_t>(t) * n_grp + g]);
            _mm512_store_ps(f_acc[t] + 0,  _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 0),  _mm512_mul_ps(vs0, vgs), _mm512_load_ps(f_acc[t] + 0)));
            _mm512_store_ps(f_acc[t] + 16, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 16), _mm512_mul_ps(vs1, vgs), _mm512_load_ps(f_acc[t] + 16)));
            _mm512_store_ps(f_acc[t] + 32, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 32), _mm512_mul_ps(vs2, vgs), _mm512_load_ps(f_acc[t] + 32)));
            _mm512_store_ps(f_acc[t] + 48, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 48), _mm512_mul_ps(vs3, vgs), _mm512_load_ps(f_acc[t] + 48)));
        }
    }
#else
    for (int g = 0; g < n_grp; ++g) {
        const size_t g_lut_off = static_cast<size_t>(g * S_blk) * 128;
        float grp[kMaxBT][64];
        std::memset(grp, 0, sizeof(float) * 64 * BT);

        for (int st = 0; st < total_stages; ++st) {
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            const float gm = gammas[st];
            for (int t = 0; t < BT; ++t) {
                int32_t i_acc[64] = {0};
                const int16_t* lt = lut_i16_batch + static_cast<size_t>(t) * lut_tok_stride + g_lut_off;
                for (int b = 0; b < S_blk; ++b) {
                    const uint8_t* cb = c_st + b * 64;
                    const int16_t* lb = lt + b * 128;
                    for (int r = 0; r < 64; ++r) {
                        uint8_t c = cb[r];
                        int32_t v = static_cast<int32_t>(lb[c & 0x7Fu]);
                        i_acc[r] += (c & 0x80u) ? -v : v;
                    }
                }
                for (int r = 0; r < 64; ++r) grp[t][r] += static_cast<float>(i_acc[r]) * gm;
            }
        }
        const uint8_t* s_g = s_tile + g * 64;
        for (int t = 0; t < BT; ++t) {
            const float gsc = lut_grp_scale_batch[static_cast<size_t>(t) * n_grp + g];
            for (int r = 0; r < 64; ++r) f_acc[t][r] += grp[t][r] * (fp8_lut[s_g[r]] * gsc);
        }
    }
#endif

    for (int t = 0; t < BT; ++t) {
        float* yt = y_batch_base + static_cast<size_t>(t) * M_stride;
        if (add_to_y) {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] += f_acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] += f_acc[t][r]; }
        } else {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] = f_acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] = f_acc[t][r]; }
        }
    }
}

inline void gemm_tile64_vpermi2b_batch(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const int8_t* __restrict lut_i8_batch,
    const float* __restrict lut_grp_scale_batch,
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int BT,
    int M_stride,
    int n_grp,
    int d_split,
    int total_stages,
    int S_blk,
    float* __restrict y_batch_base,
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
#if SLM_HAS_AVX512_VBMI
    constexpr int kMaxBT = 16;
    const size_t lut_tok_stride = static_cast<size_t>(n_grp) * S_blk * 128;

    alignas(64) float f_acc[kMaxBT][64];
    std::memset(f_acc, 0, sizeof(float) * 64 * BT);

    const __m512i v_idx_mask = _mm512_set1_epi8(0x7F);
    const __m512i v_bit7 = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i v_zero = _mm512_setzero_si512();

    for (int g = 0; g < n_grp; ++g) {
        const size_t g_lut_off = static_cast<size_t>(g * S_blk) * 128;

        alignas(64) float grp[kMaxBT][64];
        std::memset(grp, 0, sizeof(float) * 64 * BT);

        for (int st = 0; st < total_stages; ++st) {
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            const __m512 vg = _mm512_set1_ps(gammas[st]);

            int t0 = 0;
            for (; t0 + 8 <= BT; t0 += 8) {
                __m512i lo0 = v_zero, hi0 = v_zero, lo1 = v_zero, hi1 = v_zero;
                __m512i lo2 = v_zero, hi2 = v_zero, lo3 = v_zero, hi3 = v_zero;
                __m512i lo4 = v_zero, hi4 = v_zero, lo5 = v_zero, hi5 = v_zero;
                __m512i lo6 = v_zero, hi6 = v_zero, lo7 = v_zero, hi7 = v_zero;

                const int8_t* lt0 = lut_i8_batch + static_cast<size_t>(t0 + 0) * lut_tok_stride + g_lut_off;
                const int8_t* lt1 = lut_i8_batch + static_cast<size_t>(t0 + 1) * lut_tok_stride + g_lut_off;
                const int8_t* lt2 = lut_i8_batch + static_cast<size_t>(t0 + 2) * lut_tok_stride + g_lut_off;
                const int8_t* lt3 = lut_i8_batch + static_cast<size_t>(t0 + 3) * lut_tok_stride + g_lut_off;
                const int8_t* lt4 = lut_i8_batch + static_cast<size_t>(t0 + 4) * lut_tok_stride + g_lut_off;
                const int8_t* lt5 = lut_i8_batch + static_cast<size_t>(t0 + 5) * lut_tok_stride + g_lut_off;
                const int8_t* lt6 = lut_i8_batch + static_cast<size_t>(t0 + 6) * lut_tok_stride + g_lut_off;
                const int8_t* lt7 = lut_i8_batch + static_cast<size_t>(t0 + 7) * lut_tok_stride + g_lut_off;

                for (int b = 0; b < S_blk; ++b) {
                    __m512i codes = _mm512_loadu_si512(c_st + b * 64);
                    __m512i idx = _mm512_and_si512(codes, v_idx_mask);
                    __mmask64 neg = _mm512_test_epi8_mask(codes, v_bit7);
                    const int boff = b * 128;

                    auto accum_b = [&](const int8_t* lb, __m512i& il, __m512i& ih) {
                        __m512i l0 = _mm512_loadu_si512(lb + 0);
                        __m512i l1 = _mm512_loadu_si512(lb + 64);
                        __m512i val = _mm512_permutex2var_epi8(l0, idx, l1);
                        val = _mm512_mask_sub_epi8(val, neg, v_zero, val);
                        il = _mm512_add_epi16(il, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(val)));
                        ih = _mm512_add_epi16(ih, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(val, 1)));
                    };
                    accum_b(lt0 + boff, lo0, hi0);
                    accum_b(lt1 + boff, lo1, hi1);
                    accum_b(lt2 + boff, lo2, hi2);
                    accum_b(lt3 + boff, lo3, hi3);
                    accum_b(lt4 + boff, lo4, hi4);
                    accum_b(lt5 + boff, lo5, hi5);
                    accum_b(lt6 + boff, lo6, hi6);
                    accum_b(lt7 + boff, lo7, hi7);
                }

                auto flush_b = [&](int t, __m512i il, __m512i ih) {
                    _mm512_store_ps(grp[t] + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(il))), vg, _mm512_load_ps(grp[t] + 0)));
                    _mm512_store_ps(grp[t] + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(il, 1))), vg, _mm512_load_ps(grp[t] + 16)));
                    _mm512_store_ps(grp[t] + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(ih))), vg, _mm512_load_ps(grp[t] + 32)));
                    _mm512_store_ps(grp[t] + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(ih, 1))), vg, _mm512_load_ps(grp[t] + 48)));
                };
                flush_b(t0 + 0, lo0, hi0);
                flush_b(t0 + 1, lo1, hi1);
                flush_b(t0 + 2, lo2, hi2);
                flush_b(t0 + 3, lo3, hi3);
                flush_b(t0 + 4, lo4, hi4);
                flush_b(t0 + 5, lo5, hi5);
                flush_b(t0 + 6, lo6, hi6);
                flush_b(t0 + 7, lo7, hi7);
            }
            for (; t0 < BT; ++t0) {
                __m512i il = v_zero, ih = v_zero;
                const int8_t* lt = lut_i8_batch + static_cast<size_t>(t0) * lut_tok_stride + g_lut_off;
                for (int b = 0; b < S_blk; ++b) {
                    __m512i codes = _mm512_loadu_si512(c_st + b * 64);
                    __m512i idx = _mm512_and_si512(codes, v_idx_mask);
                    __mmask64 neg = _mm512_test_epi8_mask(codes, v_bit7);
                    const int8_t* lb = lt + b * 128;
                    __m512i l0 = _mm512_loadu_si512(lb + 0);
                    __m512i l1 = _mm512_loadu_si512(lb + 64);
                    __m512i val = _mm512_permutex2var_epi8(l0, idx, l1);
                    val = _mm512_mask_sub_epi8(val, neg, v_zero, val);
                    il = _mm512_add_epi16(il, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(val)));
                    ih = _mm512_add_epi16(ih, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(val, 1)));
                }
                _mm512_store_ps(grp[t0] + 0,  _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(il))), vg, _mm512_load_ps(grp[t0] + 0)));
                _mm512_store_ps(grp[t0] + 16, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(il, 1))), vg, _mm512_load_ps(grp[t0] + 16)));
                _mm512_store_ps(grp[t0] + 32, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(ih))), vg, _mm512_load_ps(grp[t0] + 32)));
                _mm512_store_ps(grp[t0] + 48, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(ih, 1))), vg, _mm512_load_ps(grp[t0] + 48)));
            }
        }

        const uint8_t* s_g = s_tile + g * 64;
        alignas(64) float sc_raw[64];
        for (int r = 0; r < 64; ++r) sc_raw[r] = fp8_lut[s_g[r]];
        __m512 vs0 = _mm512_load_ps(sc_raw + 0);
        __m512 vs1 = _mm512_load_ps(sc_raw + 16);
        __m512 vs2 = _mm512_load_ps(sc_raw + 32);
        __m512 vs3 = _mm512_load_ps(sc_raw + 48);

        for (int t = 0; t < BT; ++t) {
            __m512 vgs = _mm512_set1_ps(lut_grp_scale_batch[static_cast<size_t>(t) * n_grp + g]);
            _mm512_store_ps(f_acc[t] + 0,  _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 0),  _mm512_mul_ps(vs0, vgs), _mm512_load_ps(f_acc[t] + 0)));
            _mm512_store_ps(f_acc[t] + 16, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 16), _mm512_mul_ps(vs1, vgs), _mm512_load_ps(f_acc[t] + 16)));
            _mm512_store_ps(f_acc[t] + 32, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 32), _mm512_mul_ps(vs2, vgs), _mm512_load_ps(f_acc[t] + 32)));
            _mm512_store_ps(f_acc[t] + 48, _mm512_fmadd_ps(_mm512_load_ps(grp[t] + 48), _mm512_mul_ps(vs3, vgs), _mm512_load_ps(f_acc[t] + 48)));
        }
    }

    for (int t = 0; t < BT; ++t) {
        float* yt = y_batch_base + static_cast<size_t>(t) * M_stride;
        if (add_to_y) {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] += f_acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] += f_acc[t][r]; }
        } else {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] = f_acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] = f_acc[t][r]; }
        }
    }
#else
    (void)c_prefix_tile; (void)c_suffix_tile; (void)s_tile; (void)lut_i8_batch; (void)lut_grp_scale_batch; (void)gammas; (void)fp8_lut;
    (void)BT; (void)M_stride; (void)n_grp; (void)d_split; (void)total_stages; (void)S_blk; (void)y_batch_base; (void)valid_rows; (void)bias_tile; (void)add_to_y;
    throw std::runtime_error("AVX-512 VBMI not compiled in");
#endif
}

inline void gemm_tile64_fp32_exact_batch(
    const uint8_t* __restrict c_prefix_tile,
    const uint8_t* __restrict c_suffix_tile,
    const uint8_t* __restrict s_tile,
    const float* __restrict lut_fp32_batch,  // [BT, n_blocks, 256]
    const float* __restrict gammas,
    const float* __restrict fp8_lut,
    int BT,
    int M_stride,
    int n_grp,
    int d_split,
    int total_stages,
    int S_blk,
    float* __restrict y_batch_base,
    int valid_rows,
    const float* __restrict bias_tile,
    bool add_to_y
) {
    constexpr int kMaxBT = 16;
    const size_t lut_tok_stride = static_cast<size_t>(n_grp) * S_blk * 256;
    alignas(64) float acc[kMaxBT][64];
    std::memset(acc, 0, sizeof(float) * 64 * BT);

    for (int g = 0; g < n_grp; ++g) {
        alignas(64) float grp[kMaxBT][64];
        std::memset(grp, 0, sizeof(float) * 64 * BT);

        for (int st = 0; st < total_stages; ++st) {
            alignas(64) float st_acc[kMaxBT][64];
            std::memset(st_acc, 0, sizeof(float) * 64 * BT);
            const uint8_t* c_st = stage_code_ptr(c_prefix_tile, c_suffix_tile, g, st, d_split, total_stages, S_blk);
            for (int b = 0; b < S_blk; ++b) {
                const uint8_t* cb = c_st + b * 64;
                const size_t blk_lut_off = static_cast<size_t>(g * S_blk + b) * 256;
                for (int t = 0; t < BT; ++t) {
                    const float* lb = lut_fp32_batch + static_cast<size_t>(t) * lut_tok_stride + blk_lut_off;
                    for (int r = 0; r < 64; r += 4) {
                        st_acc[t][r + 0] += lb[cb[r + 0]];
                        st_acc[t][r + 1] += lb[cb[r + 1]];
                        st_acc[t][r + 2] += lb[cb[r + 2]];
                        st_acc[t][r + 3] += lb[cb[r + 3]];
                    }
                }
            }
#if SLM_HAS_AVX512
            __m512 vgm = _mm512_set1_ps(gammas[st]);
            for (int t = 0; t < BT; ++t) {
                for (int k = 0; k < 64; k += 16) {
                    _mm512_store_ps(grp[t] + k, _mm512_fmadd_ps(_mm512_load_ps(st_acc[t] + k), vgm, _mm512_load_ps(grp[t] + k)));
                }
            }
#else
            const float gm = gammas[st];
            for (int t = 0; t < BT; ++t) {
                for (int k = 0; k < 64; ++k) grp[t][k] += st_acc[t][k] * gm;
            }
#endif
        }

        const uint8_t* s_g = s_tile + g * 64;
        for (int t = 0; t < BT; ++t) {
            for (int r = 0; r < 64; ++r) acc[t][r] += grp[t][r] * fp8_lut[s_g[r]];
        }
    }

    for (int t = 0; t < BT; ++t) {
        float* yt = y_batch_base + static_cast<size_t>(t) * M_stride;
        if (add_to_y) {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] += acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] += acc[t][r]; }
        } else {
            if (bias_tile) { for (int r = 0; r < valid_rows; ++r) yt[r] = acc[t][r] + bias_tile[r]; }
            else           { for (int r = 0; r < valid_rows; ++r) yt[r] = acc[t][r]; }
        }
    }
}

// ============================================================================
// Online 2-Stage 8D-MultiShell KV Encoder for kvhist20 (beam=1 greedy + 1 CD pass)
// ============================================================================
inline void encode_kv_ms8d_head(
    const float* vec,          // [head_dim] (128 floats)
    const float* cb,           // [128, 8]
    const float* gammas,       // [2]
    int head_dim,
    uint8_t* out_codes,        // [head_dim/8, 2]
    uint16_t* out_scale_f16
) {
    const int G = head_dim / 8;  // 16
    float ss = 0.0f;
    for (int i = 0; i < head_dim; ++i) ss += vec[i] * vec[i];
    float rms = std::sqrt(std::max(ss / static_cast<float>(head_dim), 1e-16f));
    const float g0 = gammas[0], g1 = gammas[1];
    const float c_rms = std::sqrt(g0 * g0 + g1 * g1);
    const float s_init = rms * (std::sqrt(8.0f) / std::max(c_rms, 1e-8f));
    const float inv_s = 1.0f / std::max(s_init, 1e-8f);

    float num = 0.0f;
    float den = 0.0f;
    alignas(64) float dots[128];

    for (int b = 0; b < G; ++b) {
        alignas(32) float xn[8];
        for (int d = 0; d < 8; ++d) xn[d] = vec[b * 8 + d] * inv_s;

        // Stage 0
        build_generic_lut_block_fp32(xn, cb, 8, dots);
        int idx0 = 0;
        float best0 = std::fabs(dots[0]);
        for (int k = 1; k < 128; ++k) {
            float a = std::fabs(dots[k]);
            if (a > best0) { best0 = a; idx0 = k; }
        }
        float sgn0 = (dots[idx0] < 0.0f) ? -1.0f : 1.0f;
        const float* c0 = cb + idx0 * 8;
        alignas(32) float rem[8];
        for (int d = 0; d < 8; ++d) rem[d] = xn[d] - (sgn0 * g0) * c0[d];

        // Stage 1
        build_generic_lut_block_fp32(rem, cb, 8, dots);
        int idx1 = 0;
        float best1 = std::fabs(dots[0]);
        for (int k = 1; k < 128; ++k) {
            float a = std::fabs(dots[k]);
            if (a > best1) { best1 = a; idx1 = k; }
        }
        float sgn1 = (dots[idx1] < 0.0f) ? -1.0f : 1.0f;
        const float* c1 = cb + idx1 * 8;

        // 1 CD refinement pass on Stage 0 -> Stage 1
        for (int d = 0; d < 8; ++d) rem[d] = xn[d] - (sgn1 * g1) * c1[d];
        build_generic_lut_block_fp32(rem, cb, 8, dots);
        idx0 = 0; best0 = std::fabs(dots[0]);
        for (int k = 1; k < 128; ++k) {
            float a = std::fabs(dots[k]);
            if (a > best0) { best0 = a; idx0 = k; }
        }
        sgn0 = (dots[idx0] < 0.0f) ? -1.0f : 1.0f;
        c0 = cb + idx0 * 8;

        for (int d = 0; d < 8; ++d) rem[d] = xn[d] - (sgn0 * g0) * c0[d];
        build_generic_lut_block_fp32(rem, cb, 8, dots);
        idx1 = 0; best1 = std::fabs(dots[0]);
        for (int k = 1; k < 128; ++k) {
            float a = std::fabs(dots[k]);
            if (a > best1) { best1 = a; idx1 = k; }
        }
        sgn1 = (dots[idx1] < 0.0f) ? -1.0f : 1.0f;
        c1 = cb + idx1 * 8;

        out_codes[b * 2 + 0] = static_cast<uint8_t>(idx0 | (sgn0 < 0.0f ? 0x80 : 0));
        out_codes[b * 2 + 1] = static_cast<uint8_t>(idx1 | (sgn1 < 0.0f ? 0x80 : 0));

        for (int d = 0; d < 8; ++d) {
            float r = (sgn0 * g0) * c0[d] + (sgn1 * g1) * c1[d];
            num += vec[b * 8 + d] * r;
            den += r * r;
        }
    }
    float opt_scale = num / std::max(den, 1e-8f);
    *out_scale_f16 = f32_to_fp16_rne(opt_scale);
}

}  // namespace

// ============================================================================
// SpinThreadPool Methods
// ============================================================================
SpinThreadPool::SpinThreadPool(int num_threads)
    : n_threads_(std::max(1, num_threads)) {
    pin_thread_to_core(0, n_threads_);
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back(&SpinThreadPool::worker_loop, this, t);
    }
}

SpinThreadPool::~SpinThreadPool() {
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void SpinThreadPool::worker_loop(int tid) {
    pin_thread_to_core(tid, n_threads_);
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        while (cur == seen) {
            cpu_pause();
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        (*cur_fn_)(tid, n_threads_);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void SpinThreadPool::parallel_for(const std::function<void(int, int)>& fn) {
    if (n_threads_ == 1) {
        fn(0, 1);
        return;
    }
    cur_fn_ = &fn;
    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_acq_rel);
    fn(0, n_threads_);
    const int expected = n_threads_ - 1;
    while (done_count_.load(std::memory_order_acquire) < expected) {
        cpu_pause();
    }
}

// ============================================================================
// CpuAvx512Engine Construction & Repacking
// ============================================================================
CpuAvx512Engine::CpuAvx512Engine(const SlmFile& slm, const RunOptions& opts)
    : slm_(slm), opts_(opts), hdr_(slm.header()) {
    auto t0 = std::chrono::steady_clock::now();

    num_layers_ = static_cast<int>(hdr_.num_layers);
    hidden_size_ = static_cast<int>(hdr_.hidden_size);
    inter_size_ = static_cast<int>(hdr_.intermediate_size);
    num_q_heads_ = static_cast<int>(hdr_.num_q_heads);
    num_kv_heads_ = static_cast<int>(hdr_.num_kv_heads);
    head_dim_ = static_cast<int>(hdr_.head_dim);
    q_dim_ = num_q_heads_ * head_dim_;
    gqa_rep_ = num_q_heads_ / num_kv_heads_;
    vocab_size_ = static_cast<int>(hdr_.vocab_size);
    d_block_ = static_cast<int>(hdr_.d_block);
    m_stages_ = static_cast<int>(hdr_.m_stages);
    group_size_ = static_cast<int>(hdr_.group_size);
    mlp_fwht_block_ = static_cast<int>(hdr_.mlp_fwht_block);
    exact_k4_fwht_ = (hdr_.flags & kFlagExactK4Fwht) != 0;
    max_ctx_ = std::max(64, opts.max_context);

    use_kvhist20_ = (opts.kv_mode == "kvhist20");
    if (use_kvhist20_ && !(hdr_.flags & kFlagHasKvHist)) {
        throw std::runtime_error("SLM file does not contain kvhist20 metadata (re-export with --with-kvhist)");
    }
    use_mips10_ = (opts.head_mode == "mips10");
    if (use_mips10_ && !(hdr_.flags & kFlagHasMips)) {
        throw std::runtime_error("SLM file does not contain mips10 index (re-export with --with-mips)");
    }
    if (opts.draft_head_mode == "mips10") {
        if (!(hdr_.flags & kFlagHasMips)) {
            throw std::runtime_error("SLM file does not contain mips10 index for --draft-head-mode mips10");
        }
        draft_use_mips10_ = true;
    } else if (opts.draft_head_mode == "fp16") {
        draft_use_mips10_ = false;
    } else {
        draft_use_mips10_ = use_mips10_;
    }

    // SphereLUT v2 2D Self-Speculation config (d_draft_ == 0 keeps v1.1 unsplit single-pointer layout!)
    if (opts.draft_stages > 0) {
        if (opts.draft_stages >= m_stages_) {
            throw std::runtime_error("draft_stages must be strictly less than model m_stages");
        }
        d_draft_ = opts.draft_stages;
    } else {
        d_draft_ = 0;
    }
    draft_layer_mask_ = compute_draft_layer_mask(num_layers_, opts.draft_layers);
    draft_layers_active_ = 0;
    for (uint8_t fl : draft_layer_mask_) draft_layers_active_ += static_cast<int>(fl);

    if (opts.lut_mode == "fp32") {
        lut_mode_id_ = 0;
    } else if (opts.lut_mode == "i16" || opts.lut_mode == "auto") {
        lut_mode_id_ = 1;  // AVX-512 VPERMI2W 15-bit per-group LUT (default fast+exact!)
    } else if (opts.lut_mode == "i8") {
        lut_mode_id_ = 2;  // AVX-512 VPERMI2B 7-bit per-group LUT
    } else {
        throw std::runtime_error("Unknown --lut-mode: " + opts.lut_mode);
    }

    pool_ = std::make_unique<SpinThreadPool>(opts.num_threads > 0 ? opts.num_threads : 8);

    shared_cb_ = reinterpret_cast<const float*>(slm.get_tensor("shared_codebook").data);
    const auto& gm_tv = slm.get_tensor("shared_gammas");
    shared_gammas_.assign(reinterpret_cast<const float*>(gm_tv.data),
                          reinterpret_cast<const float*>(gm_tv.data) + m_stages_);
    if (std::fabs(opts.debug_perturb_gamma) > 0.0f && !shared_gammas_.empty()) {
        shared_gammas_[0] += opts.debug_perturb_gamma;
    }
    // Fold closed-form prefix RMS rescaling kappa_d into d_draft_-element draft_gammas_ (0 extra FLOPs!)
    if (d_draft_ > 0) {
        float kappa = 1.0f;
        if (opts.draft_kappa_mode == "rms") {
            kappa = compute_prefix_kappa_rms(shared_gammas_, d_draft_);
        } else if (opts.draft_kappa_mode == "custom") {
            kappa = opts.draft_kappa_custom;
        }
        draft_gammas_.resize(d_draft_);
        for (int t = 0; t < d_draft_; ++t) draft_gammas_[t] = shared_gammas_[t] * kappa;
    } else {
        draft_gammas_ = shared_gammas_;
    }
    signs_mlp_ = reinterpret_cast<const float*>(slm.get_tensor("signs_mlp").data);
    embed_bf16_ = reinterpret_cast<const uint16_t*>(slm.get_tensor("embed_tokens.weight").data);
    lm_head_bf16_ = reinterpret_cast<const uint16_t*>(slm.get_lm_head_tensor().data);
    final_norm_ = reinterpret_cast<const float*>(slm.get_tensor("model.norm.weight").data);

    // Repack all layers into 64-row cache-line-aligned tiles (parallel across 8 cores!)
    auto t_repack0 = std::chrono::steady_clock::now();
    layers_.resize(num_layers_);
    size_t body_bytes = 0;

    for (int l = 0; l < num_layers_; ++l) {
        auto& ly = layers_[l];
        std::string pfx = "L" + std::to_string(l) + ".";
        ly.norm_attn = reinterpret_cast<const float*>(slm.get_tensor(pfx + "norm_attn").data);
        ly.norm_mlp = reinterpret_cast<const float*>(slm.get_tensor(pfx + "norm_mlp").data);
        if (const auto* qn_tv = slm.find_tensor(pfx + "q_norm")) {
            ly.q_norm = reinterpret_cast<const float*>(qn_tv->data);
        }
        if (const auto* kn_tv = slm.find_tensor(pfx + "k_norm")) {
            ly.k_norm = reinterpret_cast<const float*>(kn_tv->data);
        }

        auto load_slice = [&](const std::string& pshort) -> RawProjSlice {
            const auto& c_tv = slm.get_tensor(pfx + pshort + ".codes");
            const auto& s_tv = slm.get_tensor(pfx + pshort + ".scales");
            const auto* b_tv = slm.find_tensor(pfx + pshort + ".bias");
            RawProjSlice rs;
            rs.codes = c_tv.data;
            rs.scales = s_tv.data;
            rs.bias = b_tv ? reinterpret_cast<const float*>(b_tv->data) : nullptr;
            rs.M = static_cast<int>(c_tv.shape[0]);
            return rs;
        };

        auto q_sl = load_slice("q");
        auto k_sl = load_slice("k");
        auto v_sl = load_slice("v");
        if (k_sl.bias != nullptr) {
            ly.k_bias.assign(k_sl.bias, k_sl.bias + k_sl.M);
        }
        repack_fused_cpu_proj({q_sl, k_sl, v_sl}, hidden_size_, d_block_, m_stages_, d_draft_, group_size_, *pool_, ly.qkv);

        auto o_sl = load_slice("o");
        repack_fused_cpu_proj({o_sl}, q_dim_, d_block_, m_stages_, d_draft_, group_size_, *pool_, ly.o_proj);

        auto gate_sl = load_slice("gate");
        auto up_sl = load_slice("up");
        repack_fused_cpu_proj({gate_sl, up_sl}, hidden_size_, d_block_, m_stages_, d_draft_, group_size_, *pool_, ly.gate_up);

        auto down_sl = load_slice("down");
        repack_fused_cpu_proj({down_sl}, inter_size_, d_block_, m_stages_, d_draft_, group_size_, *pool_, ly.down);

        auto proj_bytes = [](const CpuPackedProj& p) -> size_t {
            return p.codes_tiled.size() + p.codes_prefix.size() + p.codes_suffix.size() + p.scales_tiled.size();
        };
        body_bytes += proj_bytes(ly.qkv) + proj_bytes(ly.o_proj)
                    + proj_bytes(ly.gate_up) + proj_bytes(ly.down);
    }

    // Optional KV-hist 2.0b metadata
    if (use_kvhist20_) {
        kv_sink_tokens_ = static_cast<int>(hdr_.kv_sink_tokens);
        kv_d_block_ = static_cast<int>(hdr_.kv_d_block);
        kv_m_stages_ = static_cast<int>(hdr_.kv_m_stages);
        kv_cb_ = reinterpret_cast<const float*>(slm.get_tensor("kv.codebook").data);
        const auto& kg_tv = slm.get_tensor("kv.gammas");
        kv_gammas_.assign(reinterpret_cast<const float*>(kg_tv.data),
                          reinterpret_cast<const float*>(kg_tv.data) + kv_m_stages_);
    }

    // Optional OptLR32 1.0b MIPS lm_head index repack (loaded if head_mode == mips10 OR draft_head_mode == mips10)
    size_t head_active_bytes = static_cast<size_t>(vocab_size_) * hidden_size_ * 2;
    if (use_mips10_ || draft_use_mips10_) {
        mips_.enabled = true;
        mips_.rank = static_cast<int>(hdr_.mips_rank);
        mips_.k_stages = static_cast<int>(hdr_.mips_k_stages);
        mips_.top_k = (opts.mips_top_k > 0) ? opts.mips_top_k : static_cast<int>(hdr_.mips_top_k);
        mips_.g_cnt = hidden_size_ / 16;
        mips_.mu = reinterpret_cast<const float*>(slm.get_tensor("mips.mu").data);
        mips_.lr_B = reinterpret_cast<const uint16_t*>(slm.get_tensor("mips.lr_B").data);
        mips_.lr_P_i8 = reinterpret_cast<const int8_t*>(slm.get_tensor("mips.lr_P_i8").data);
        mips_.lr_P_scale = reinterpret_cast<const uint16_t*>(slm.get_tensor("mips.lr_P_scale").data);
        mips_.rot_signs = reinterpret_cast<const float*>(slm.get_tensor("mips.rot_signs").data);
        mips_.row_beta = reinterpret_cast<const uint16_t*>(slm.get_tensor("mips.row_beta").data);
        const auto& mg_tv = slm.get_tensor("mips.gammas");
        mips_.gammas.assign(reinterpret_cast<const float*>(mg_tv.data),
                            reinterpret_cast<const float*>(mg_tv.data) + mips_.k_stages);

        mips_.lr_B_f32.resize(static_cast<size_t>(hidden_size_) * mips_.rank);
        for (size_t i = 0; i < mips_.lr_B_f32.size(); ++i) mips_.lr_B_f32[i] = fp16_to_f32(mips_.lr_B[i]);
        mips_.lr_P_scale_f32.resize(vocab_size_);
        mips_.row_beta_f32.resize(vocab_size_);
        for (int v = 0; v < vocab_size_; ++v) {
            mips_.lr_P_scale_f32[v] = fp16_to_f32(mips_.lr_P_scale[v]);
            mips_.row_beta_f32[v] = fp16_to_f32(mips_.row_beta[v]);
        }

        // Repack mips.codes [V, G, k] -> [V_tiles64, k, G, 64]
        const uint8_t* raw_mc = slm.get_tensor("mips.codes").data;
        mips_.v_tiles64 = (vocab_size_ + 63) / 64;
        mips_.codes_tiled.assign(static_cast<size_t>(mips_.v_tiles64) * mips_.k_stages * mips_.g_cnt * 64, 0);
        pool_->parallel_for([&](int tid, int nt) {
            int t0 = (mips_.v_tiles64 * tid) / nt;
            int t1 = (mips_.v_tiles64 * (tid + 1)) / nt;
            for (int tile = t0; tile < t1; ++tile) {
                int v_base = tile * 64;
                int v_cnt = std::min(64, vocab_size_ - v_base);
                uint8_t* dst_t = mips_.codes_tiled.data() + static_cast<size_t>(tile) * mips_.k_stages * mips_.g_cnt * 64;
                for (int r = 0; r < v_cnt; ++r) {
                    const uint8_t* src_v = raw_mc + static_cast<size_t>(v_base + r) * mips_.g_cnt * mips_.k_stages;
                    for (int g = 0; g < mips_.g_cnt; ++g) {
                        for (int st = 0; st < mips_.k_stages; ++st) {
                            dst_t[(st * mips_.g_cnt + g) * 64 + r] = src_v[g * mips_.k_stages + st];
                        }
                    }
                }
            }
        });
        buf_mips_s1_.resize(vocab_size_);
        head_active_bytes = mips_.codes_tiled.size()
                          + static_cast<size_t>(vocab_size_) * (mips_.rank + 4)
                          + static_cast<size_t>(mips_.top_k) * hidden_size_ * 2;
    }

    auto t_repack1 = std::chrono::steady_clock::now();

    // Precompute exact double-precision RoPE cos/sin tables [max_ctx, head_dim/2]
    const int half_d = head_dim_ / 2;
    rope_cos_.resize(static_cast<size_t>(max_ctx_) * half_d);
    rope_sin_.resize(static_cast<size_t>(max_ctx_) * half_d);
    std::vector<double> inv_freq(half_d);
    for (int i = 0; i < half_d; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                     static_cast<double>(2 * i) / static_cast<double>(head_dim_));
    }
    for (int p = 0; p < max_ctx_; ++p) {
        for (int i = 0; i < half_d; ++i) {
            double ang = static_cast<double>(p) * inv_freq[i];
            rope_cos_[static_cast<size_t>(p) * half_d + i] = static_cast<float>(std::cos(ang));
            rope_sin_[static_cast<size_t>(p) * half_d + i] = static_cast<float>(std::sin(ang));
        }
    }

    // Allocate KV caches
    size_t kv_bytes = 0;
    if (!use_kvhist20_) {
        size_t kv_elems = static_cast<size_t>(num_layers_) * num_kv_heads_ * max_ctx_ * head_dim_;
        k_cache_fp16_.assign(kv_elems, 0);
        v_cache_fp16_.assign(kv_elems, 0);
        kv_bytes = kv_elems * 4;
    } else {
        size_t sink_elems = static_cast<size_t>(num_layers_) * num_kv_heads_ * kv_sink_tokens_ * head_dim_;
        size_t code_elems = static_cast<size_t>(num_layers_) * num_kv_heads_ * max_ctx_ * (head_dim_ / 8) * 2;
        size_t sc_elems = static_cast<size_t>(num_layers_) * num_kv_heads_ * max_ctx_;
        k_sink_fp16_.assign(sink_elems, 0);
        v_sink_fp16_.assign(sink_elems, 0);
        k_codes_20_.assign(code_elems, 0);
        v_codes_20_.assign(code_elems, 0);
        k_scales_20_.assign(sc_elems, 0);
        v_scales_20_.assign(sc_elems, 0);
        kv_bytes = sink_elems * 4 + code_elems * 2 + sc_elems * 4;
    }

    // Scratch buffers
    int max_K = std::max({hidden_size_, inter_size_, q_dim_});
    int max_blocks = max_K / d_block_;
    int max_grp = max_K / group_size_;
    buf_h_.resize(hidden_size_);
    buf_norm_.resize(hidden_size_);
    buf_qkv_.resize((num_q_heads_ + 2 * num_kv_heads_) * head_dim_);
    buf_attn_out_.resize(q_dim_);
    buf_gate_up_.resize(2 * inter_size_);
    buf_mlp_mid_.resize(inter_size_);
    buf_lut_fp32_.resize(static_cast<size_t>(max_blocks) * 256);
    buf_lut_i16_.resize(static_cast<size_t>(max_blocks) * 128);
    buf_lut_i16_sc_.resize(max_grp);
    buf_lut_i8_.resize(static_cast<size_t>(max_blocks) * 128);
    buf_lut_i8_sc_.resize(max_grp);
    buf_scores_.resize(static_cast<size_t>(num_q_heads_) * max_ctx_);

    auto t1 = std::chrono::steady_clock::now();
    stats_.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats_.repack_ms = std::chrono::duration<double, std::milli>(t_repack1 - t_repack0).count();
    stats_.kv_mem_mib = static_cast<double>(kv_bytes) / (1024.0 * 1024.0);
    stats_.active_mem_gib = static_cast<double>(body_bytes + head_active_bytes + kv_bytes) / (1024.0 * 1024.0 * 1024.0);
    stats_.peak_vram_gib = 0.0;
#if SLM_HAS_AVX512
    stats_.backend_name = "cpu_avx512";
    const char* lut_str = (lut_mode_id_ == 0) ? "fp32_exact" : ((lut_mode_id_ == 1) ? "vpermi2w_i16" : "vpermi2b_i8");
    stats_.kernel_info = std::string("Zen5_AVX512_") + lut_str
                       + (exact_k4_fwht_ ? "_K4_8xFWHT16" : "_MS8D")
                       + "_T" + std::to_string(pool_->num_threads());
#else
    stats_.backend_name = "cpu_scalar";
    const char* lut_str = (lut_mode_id_ == 0) ? "fp32_exact" : ((lut_mode_id_ == 1) ? "scalar_i16" : "scalar_i8");
    stats_.kernel_info = std::string("Portable_Scalar_") + lut_str
                       + (exact_k4_fwht_ ? "_K4_8xFWHT16" : "_MS8D")
                       + "_T" + std::to_string(pool_->num_threads());
#endif
}

void CpuAvx512Engine::reset_kv() {
    cur_pos_ = 0;
}

void CpuAvx512Engine::build_lut(
    const float* x,
    int K,
    float* lut_fp32,
    int16_t* lut_i16,
    float* lut_grp_scale,
    int8_t* lut_i8,
    float* lut_i8_scale
) const {
    const int n_grp = K / group_size_;
    const int S_blk = group_size_ / d_block_;

    auto build_group = [&](int g) {
        alignas(64) float tmp_grp[16 * 128];  // max S_blk=16 (d_blk=8) -> 8 KiB on stack!
        float max_abs = 1e-12f;
        for (int b = 0; b < S_blk; ++b) {
            int blk_idx = g * S_blk + b;
            float* dst_b = (lut_mode_id_ == 0) ? (lut_fp32 + static_cast<size_t>(blk_idx) * 256) : (tmp_grp + b * 128);
            if (exact_k4_fwht_) {
                build_k4_lut_block_fp32(x + blk_idx * 16, dst_b);
            } else {
                build_generic_lut_block_fp32(x + blk_idx * d_block_, shared_cb_, d_block_, dst_b);
            }
            if (lut_mode_id_ == 0) {
                // Fill negative half [128..255] = -LUT[0..127]
#if SLM_HAS_AVX512
                const __m512i vneg_i = _mm512_set1_epi32(static_cast<int>(0x80000000u));
                for (int k = 0; k < 128; k += 16) {
                    __m512i xi = _mm512_castps_si512(_mm512_loadu_ps(dst_b + k));
                    _mm512_storeu_ps(dst_b + 128 + k, _mm512_castsi512_ps(_mm512_xor_si512(xi, vneg_i)));
                }
#else
                for (int k = 0; k < 128; ++k) dst_b[128 + k] = -dst_b[k];
#endif
            } else {
#if SLM_HAS_AVX512
                const __m512i vabs_i = _mm512_set1_epi32(0x7FFFFFFF);
                __m512 vmax = _mm512_setzero_ps();
                for (int k = 0; k < 128; k += 16) {
                    __m512i xi = _mm512_castps_si512(_mm512_loadu_ps(dst_b + k));
                    vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(xi, vabs_i)));
                }
                max_abs = std::max(max_abs, _mm512_reduce_max_ps(vmax));
#else
                for (int k = 0; k < 128; ++k) max_abs = std::max(max_abs, std::fabs(dst_b[k]));
#endif
            }
        }
        if (lut_mode_id_ == 1) {
            float sc = max_abs / 32767.0f;
            float inv_sc = 32767.0f / max_abs;
            lut_grp_scale[g] = sc;
            int16_t* dst_g = lut_i16 + static_cast<size_t>(g * S_blk) * 128;
            const int total = S_blk * 128;
#if SLM_HAS_AVX512
            __m512 vinv = _mm512_set1_ps(inv_sc);
            for (int i = 0; i < total; i += 16) {
                __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp_grp + i), vinv));
                __m256i q16 = _mm512_cvtepi32_epi16(q32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_g + i), q16);
            }
#else
            for (int i = 0; i < total; ++i) {
                long q = std::lrintf(tmp_grp[i] * inv_sc);
                dst_g[i] = static_cast<int16_t>(std::clamp<long>(q, -32767L, 32767L));
            }
#endif
        } else if (lut_mode_id_ == 2) {
            float sc = max_abs / 127.0f;
            float inv_sc = 127.0f / max_abs;
            lut_i8_scale[g] = sc;
            int8_t* dst_g = lut_i8 + static_cast<size_t>(g * S_blk) * 128;
            const int total = S_blk * 128;
#if SLM_HAS_AVX512
            __m512 vinv = _mm512_set1_ps(inv_sc);
            for (int i = 0; i < total; i += 16) {
                __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp_grp + i), vinv));
                __m128i q8 = _mm512_cvtsepi32_epi8(q32);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_g + i), q8);
            }
#else
            for (int i = 0; i < total; ++i) {
                long q = std::lrintf(tmp_grp[i] * inv_sc);
                dst_g[i] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
            }
#endif
        }
    };

    if (n_grp >= 64) {
        pool_->parallel_for([&](int tid, int nt) {
            int g0 = (n_grp * tid) / nt;
            int g1 = (n_grp * (tid + 1)) / nt;
            for (int g = g0; g < g1; ++g) build_group(g);
        });
    } else {
        for (int g = 0; g < n_grp; ++g) build_group(g);
    }
}

void CpuAvx512Engine::gemv_packed(const CpuPackedProj& proj, const float* x, float* y, bool add_to_y, bool use_draft) {
    build_lut(x, proj.K, buf_lut_fp32_.data(), buf_lut_i16_.data(), buf_lut_i16_sc_.data(),
              buf_lut_i8_.data(), buf_lut_i8_sc_.data());

    const float* fp8_lut = fp8_e4m3fn_lut().data();
    const bool run_prefix = (use_draft && proj.d_draft > 0);
    const int run_stages = run_prefix ? proj.d_draft : proj.m_stages;
    const float* gammas = run_prefix ? draft_gammas_.data() : shared_gammas_.data();
    const bool has_bias = !proj.bias.empty();
    const int d_split = proj.d_draft;
    const int sfx_stages = proj.m_stages - d_split;
    const size_t tile_p_stride = static_cast<size_t>(proj.n_grp) * (d_split > 0 ? d_split : proj.m_stages) * proj.S_blk * 64;
    const size_t tile_x_stride = static_cast<size_t>(proj.n_grp) * sfx_stages * proj.S_blk * 64;
    const size_t tile_s_stride = static_cast<size_t>(proj.n_grp) * 64;
    const uint8_t* p_base = (d_split == 0) ? proj.codes_tiled.data() : proj.codes_prefix.data();
    const uint8_t* x_base = (d_split == 0) ? nullptr : proj.codes_suffix.data();

    pool_->parallel_for([&](int tid, int nt) {
        int t0 = (proj.n_tiles64 * tid) / nt;
        int t1 = (proj.n_tiles64 * (tid + 1)) / nt;
        for (int tile = t0; tile < t1; ++tile) {
            int r0 = tile * 64;
            int valid = std::min(64, proj.M - r0);
            const uint8_t* cp = p_base + static_cast<size_t>(tile) * tile_p_stride;
            const uint8_t* cx = x_base ? (x_base + static_cast<size_t>(tile) * tile_x_stride) : nullptr;
            const uint8_t* st = proj.scales_tiled.data() + static_cast<size_t>(tile) * tile_s_stride;
            const float* bt = has_bias ? (proj.bias.data() + r0) : nullptr;
            if (lut_mode_id_ == 1) {
                gemv_tile64_vpermi2w(cp, cx, st, buf_lut_i16_.data(), buf_lut_i16_sc_.data(),
                                     gammas, fp8_lut, proj.n_grp, d_split, proj.m_stages, run_stages, proj.S_blk,
                                     y + r0, valid, bt, add_to_y);
            } else if (lut_mode_id_ == 2) {
                gemv_tile64_vpermi2b(cp, cx, st, buf_lut_i8_.data(), buf_lut_i8_sc_.data(),
                                     gammas, fp8_lut, proj.n_grp, d_split, proj.m_stages, run_stages, proj.S_blk,
                                     y + r0, valid, bt, add_to_y);
            } else {
                gemv_tile64_fp32_exact(cp, cx, st, buf_lut_fp32_.data(), gammas, fp8_lut,
                                       proj.n_grp, d_split, proj.m_stages, run_stages, proj.S_blk,
                                       y + r0, valid, bt, add_to_y);
            }
        }
    });
}

void CpuAvx512Engine::gemm_packed_batch(const CpuPackedProj& proj, const float* x_batch, float* y_batch, int BT, bool add_to_y) {
    const int n_blocks = proj.K / d_block_;
    const int n_grp = proj.n_grp;

    // Build LUTs for all BT tokens in parallel (zero redundant work!)
    pool_->parallel_for([&](int tid, int nt) {
        for (int t = tid; t < BT; t += nt) {
            const float* xt = x_batch + static_cast<size_t>(t) * proj.K;
            float* lf = b_lut_fp32_.empty() ? nullptr : (b_lut_fp32_.data() + static_cast<size_t>(t) * n_blocks * 256);
            int16_t* l16 = b_lut_i16_.empty() ? nullptr : (b_lut_i16_.data() + static_cast<size_t>(t) * n_blocks * 128);
            float* s16 = b_lut_i16_sc_.empty() ? nullptr : (b_lut_i16_sc_.data() + static_cast<size_t>(t) * n_grp);
            int8_t* l8 = b_lut_i8_.empty() ? nullptr : (b_lut_i8_.data() + static_cast<size_t>(t) * n_blocks * 128);
            float* s8 = b_lut_i8_sc_.empty() ? nullptr : (b_lut_i8_sc_.data() + static_cast<size_t>(t) * n_grp);

            // Inline per-group LUT build for token t (avoid nested parallel_for!)
            const int S_blk = proj.S_blk;
            for (int g = 0; g < n_grp; ++g) {
                alignas(64) float tmp_grp[16 * 128];
                float max_abs = 1e-12f;
                for (int b = 0; b < S_blk; ++b) {
                    const float* xb = xt + static_cast<size_t>(g * S_blk + b) * d_block_;
                    float* dst_b = tmp_grp + b * 128;
                    if (exact_k4_fwht_) build_k4_lut_block_fp32(xb, dst_b);
                    else build_generic_lut_block_fp32(xb, shared_cb_, d_block_, dst_b);
                    if (lut_mode_id_ == 0) {
                        float* out256 = lf + static_cast<size_t>(g * S_blk + b) * 256;
#if SLM_HAS_AVX512
                        for (int k = 0; k < 128; k += 16) {
                            __m512 v = _mm512_loadu_ps(dst_b + k);
                            _mm512_storeu_ps(out256 + k, v);
                            _mm512_storeu_ps(out256 + 128 + k, _mm512_sub_ps(_mm512_setzero_ps(), v));
                        }
#else
                        for (int k = 0; k < 128; ++k) {
                            out256[k] = dst_b[k];
                            out256[128 + k] = -dst_b[k];
                        }
#endif
                    } else {
#if SLM_HAS_AVX512
                        __m512 vmax = _mm512_setzero_ps();
                        const __m512i vmask_i = _mm512_set1_epi32(0x7FFFFFFF);
                        for (int k = 0; k < 128; k += 16) {
                            __m512i xi = _mm512_castps_si512(_mm512_loadu_ps(dst_b + k));
                            vmax = _mm512_max_ps(vmax, _mm512_castsi512_ps(_mm512_and_si512(xi, vmask_i)));
                        }
                        max_abs = std::max(max_abs, _mm512_reduce_max_ps(vmax));
#else
                        for (int k = 0; k < 128; ++k) max_abs = std::max(max_abs, std::fabs(dst_b[k]));
#endif
                    }
                }
                if (lut_mode_id_ == 1) {
                    float sc = max_abs / 32767.0f;
                    float inv_sc = 32767.0f / max_abs;
                    s16[g] = sc;
                    int16_t* dst_g = l16 + static_cast<size_t>(g * S_blk) * 128;
                    const int total = S_blk * 128;
#if SLM_HAS_AVX512
                    __m512 vinv = _mm512_set1_ps(inv_sc);
                    for (int i = 0; i < total; i += 16) {
                        __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp_grp + i), vinv));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_g + i), _mm512_cvtsepi32_epi16(q32));
                    }
#else
                    for (int i = 0; i < total; ++i) {
                        long q = std::lrintf(tmp_grp[i] * inv_sc);
                        dst_g[i] = static_cast<int16_t>(std::clamp<long>(q, -32767L, 32767L));
                    }
#endif
                } else if (lut_mode_id_ == 2) {
                    float sc = max_abs / 127.0f;
                    float inv_sc = 127.0f / max_abs;
                    s8[g] = sc;
                    int8_t* dst_g = l8 + static_cast<size_t>(g * S_blk) * 128;
                    const int total = S_blk * 128;
#if SLM_HAS_AVX512
                    __m512 vinv = _mm512_set1_ps(inv_sc);
                    for (int i = 0; i < total; i += 16) {
                        __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp_grp + i), vinv));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_g + i), _mm512_cvtsepi32_epi8(q32));
                    }
#else
                    for (int i = 0; i < total; ++i) {
                        long q = std::lrintf(tmp_grp[i] * inv_sc);
                        dst_g[i] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
                    }
#endif
                }
            }
        }
    });

    const float* fp8_lut = fp8_e4m3fn_lut().data();
    const float* gammas = shared_gammas_.data();
    const bool has_bias = !proj.bias.empty();
    const int d_split = proj.d_draft;
    const int sfx_stages = proj.m_stages - d_split;
    const size_t tile_p_stride = static_cast<size_t>(proj.n_grp) * (d_split > 0 ? d_split : proj.m_stages) * proj.S_blk * 64;
    const size_t tile_x_stride = static_cast<size_t>(proj.n_grp) * sfx_stages * proj.S_blk * 64;
    const size_t tile_s_stride = static_cast<size_t>(proj.n_grp) * 64;
    const uint8_t* p_base = (d_split == 0) ? proj.codes_tiled.data() : proj.codes_prefix.data();
    const uint8_t* x_base = (d_split == 0) ? nullptr : proj.codes_suffix.data();

    pool_->parallel_for([&](int tid, int nt) {
        int t0 = (proj.n_tiles64 * tid) / nt;
        int t1 = (proj.n_tiles64 * (tid + 1)) / nt;
        for (int tile = t0; tile < t1; ++tile) {
            int r0 = tile * 64;
            int valid = std::min(64, proj.M - r0);
            const uint8_t* cp = p_base + static_cast<size_t>(tile) * tile_p_stride;
            const uint8_t* cx = x_base ? (x_base + static_cast<size_t>(tile) * tile_x_stride) : nullptr;
            const uint8_t* st = proj.scales_tiled.data() + static_cast<size_t>(tile) * tile_s_stride;
            const float* bt = has_bias ? (proj.bias.data() + r0) : nullptr;
            if (lut_mode_id_ == 1) {
                gemm_tile64_vpermi2w_batch(cp, cx, st, b_lut_i16_.data(), b_lut_i16_sc_.data(),
                                           gammas, fp8_lut, BT, proj.M, proj.n_grp, d_split, proj.m_stages, proj.S_blk,
                                           y_batch + r0, valid, bt, add_to_y);
            } else if (lut_mode_id_ == 2) {
                gemm_tile64_vpermi2b_batch(cp, cx, st, b_lut_i8_.data(), b_lut_i8_sc_.data(),
                                           gammas, fp8_lut, BT, proj.M, proj.n_grp, d_split, proj.m_stages, proj.S_blk,
                                           y_batch + r0, valid, bt, add_to_y);
            } else {
                gemm_tile64_fp32_exact_batch(cp, cx, st, b_lut_fp32_.data(), gammas, fp8_lut,
                                             BT, proj.M, proj.n_grp, d_split, proj.m_stages, proj.S_blk,
                                             y_batch + r0, valid, bt, add_to_y);
            }
        }
    });
}

void CpuAvx512Engine::attention_step(int layer_idx, int pos, const float* q, const float* k, const float* v, float* attn_out) {
    const int half_d = head_dim_ / 2;
    const float* cos_p = rope_cos_.data() + static_cast<size_t>(pos) * half_d;
    const float* sin_p = rope_sin_.data() + static_cast<size_t>(pos) * half_d;

    // Store rotated K and V into FP16 KV cache
    const size_t layer_stride = static_cast<size_t>(num_kv_heads_) * max_ctx_ * head_dim_;
    const size_t head_stride = static_cast<size_t>(max_ctx_) * head_dim_;
    for (int kh = 0; kh < num_kv_heads_; ++kh) {
        alignas(64) float k_rot[256];
        const float* ks = k + kh * head_dim_;
        for (int i = 0; i < half_d; ++i) {
            float x0 = ks[i], x1 = ks[i + half_d];
            k_rot[i] = x0 * cos_p[i] - x1 * sin_p[i];
            k_rot[i + half_d] = x1 * cos_p[i] + x0 * sin_p[i];
        }
        size_t off = static_cast<size_t>(layer_idx) * layer_stride + static_cast<size_t>(kh) * head_stride
                   + static_cast<size_t>(pos) * head_dim_;
        store_f32_to_fp16_avx512(k_rot, k_cache_fp16_.data() + off, head_dim_);
        store_f32_to_fp16_avx512(v + kh * head_dim_, v_cache_fp16_.data() + off, head_dim_);
    }

    const int seq_len = pos + 1;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    pool_->parallel_for([&](int tid, int nt) {
        int h0 = (num_q_heads_ * tid) / nt;
        int h1 = (num_q_heads_ * (tid + 1)) / nt;
        for (int qh = h0; qh < h1; ++qh) {
            alignas(64) float q_rot[256];
            const float* qs = q + qh * head_dim_;
            for (int i = 0; i < half_d; ++i) {
                float x0 = qs[i], x1 = qs[i + half_d];
                q_rot[i] = x0 * cos_p[i] - x1 * sin_p[i];
                q_rot[i + half_d] = x1 * cos_p[i] + x0 * sin_p[i];
            }

            const int kh = qh / gqa_rep_;
            const size_t kv_base = static_cast<size_t>(layer_idx) * layer_stride + static_cast<size_t>(kh) * head_stride;
            const uint16_t* k_base = k_cache_fp16_.data() + kv_base;
            const uint16_t* v_base = v_cache_fp16_.data() + kv_base;

            float* sc = buf_scores_.data() + static_cast<size_t>(qh) * max_ctx_;
            float max_sc = -std::numeric_limits<float>::infinity();
            for (int s = 0; s < seq_len; ++s) {
                float dot = dot_f32_fp16_avx512(q_rot, k_base + static_cast<size_t>(s) * head_dim_, head_dim_) * inv_sqrt_d;
                sc[s] = dot;
                if (dot > max_sc) max_sc = dot;
            }
            float sum_exp = 0.0f;
            for (int s = 0; s < seq_len; ++s) {
                float e = std::exp(sc[s] - max_sc);
                sc[s] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;
            float* out_h = attn_out + qh * head_dim_;
            std::memset(out_h, 0, sizeof(float) * head_dim_);
            for (int s = 0; s < seq_len; ++s) {
                axpy_fp16_avx512(sc[s] * inv_sum, v_base + static_cast<size_t>(s) * head_dim_, out_h, head_dim_);
            }
        }
    });
}

void CpuAvx512Engine::attention_step_kvhist20(
    int layer_idx, int pos, const float* q, const float* k_nobias, const float* v, float* attn_out
) {
    const int half_d = head_dim_ / 2;
    const int G = head_dim_ / 8;  // 16
    const float* cos_p = rope_cos_.data() + static_cast<size_t>(pos) * half_d;
    const float* sin_p = rope_sin_.data() + static_cast<size_t>(pos) * half_d;
    const float* k_bias = layers_[layer_idx].k_bias.empty() ? nullptr : layers_[layer_idx].k_bias.data();

    const size_t sink_layer_stride = static_cast<size_t>(num_kv_heads_) * kv_sink_tokens_ * head_dim_;
    const size_t sink_head_stride = static_cast<size_t>(kv_sink_tokens_) * head_dim_;
    const size_t code_layer_stride = static_cast<size_t>(num_kv_heads_) * max_ctx_ * G * 2;
    const size_t code_head_stride = static_cast<size_t>(max_ctx_) * G * 2;
    const size_t sc_layer_stride = static_cast<size_t>(num_kv_heads_) * max_ctx_;
    const size_t sc_head_stride = static_cast<size_t>(max_ctx_);

    // Encode & cache K_nobias (RoPE + FWHT_128) and V (pre_rotated_v=True -> already rotated!)
    for (int kh = 0; kh < num_kv_heads_; ++kh) {
        alignas(64) float k_rot[256];
        const float* ks = k_nobias + kh * head_dim_;
        for (int i = 0; i < half_d; ++i) {
            float x0 = ks[i], x1 = ks[i + half_d];
            k_rot[i] = x0 * cos_p[i] - x1 * sin_p[i];
            k_rot[i + half_d] = x1 * cos_p[i] + x0 * sin_p[i];
        }
        fwht_ortho(k_rot, head_dim_);

        if (pos < kv_sink_tokens_) {
            size_t soff = static_cast<size_t>(layer_idx) * sink_layer_stride
                        + static_cast<size_t>(kh) * sink_head_stride
                        + static_cast<size_t>(pos) * head_dim_;
            store_f32_to_fp16_avx512(k_rot, k_sink_fp16_.data() + soff, head_dim_);
            store_f32_to_fp16_avx512(v + kh * head_dim_, v_sink_fp16_.data() + soff, head_dim_);
        } else {
            size_t coff = static_cast<size_t>(layer_idx) * code_layer_stride
                        + static_cast<size_t>(kh) * code_head_stride
                        + static_cast<size_t>(pos) * G * 2;
            size_t scoff = static_cast<size_t>(layer_idx) * sc_layer_stride
                         + static_cast<size_t>(kh) * sc_head_stride + pos;
            encode_kv_ms8d_head(k_rot, kv_cb_, kv_gammas_.data(), head_dim_,
                                k_codes_20_.data() + coff, k_scales_20_.data() + scoff);
            encode_kv_ms8d_head(v + kh * head_dim_, kv_cb_, kv_gammas_.data(), head_dim_,
                                v_codes_20_.data() + coff, v_scales_20_.data() + scoff);
        }
    }

    const int seq_len = pos + 1;
    const int n_sink = std::min(kv_sink_tokens_, seq_len);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const float g0 = kv_gammas_[0], g1 = kv_gammas_[1];

    pool_->parallel_for([&](int tid, int nt) {
        int h0 = (num_q_heads_ * tid) / nt;
        int h1 = (num_q_heads_ * (tid + 1)) / nt;
        alignas(64) float q_rope[256];
        alignas(64) float q_fwht[256];
        alignas(64) float q_lut[16 * 256];  // signed [+LUT, -LUT] per block
        alignas(64) float v_hist[16 * 128];

        for (int qh = h0; qh < h1; ++qh) {
            const float* qs = q + qh * head_dim_;
            for (int i = 0; i < half_d; ++i) {
                float x0 = qs[i], x1 = qs[i + half_d];
                q_rope[i] = x0 * cos_p[i] - x1 * sin_p[i];
                q_rope[i + half_d] = x1 * cos_p[i] + x0 * sin_p[i];
            }
            std::memcpy(q_fwht, q_rope, sizeof(float) * head_dim_);
            fwht_ortho(q_fwht, head_dim_);

            // Build exact query LUT for Q @ K_hat^T
            for (int b = 0; b < G; ++b) {
                float* lb = q_lut + b * 256;
                build_generic_lut_block_fp32(q_fwht + b * 8, kv_cb_, 8, lb);
                for (int k = 0; k < 128; ++k) lb[128 + k] = -lb[k];
            }

            const int kh = qh / gqa_rep_;
            const float* kb_h = k_bias ? (k_bias + kh * head_dim_) : nullptr;
            const size_t sink_base = static_cast<size_t>(layer_idx) * sink_layer_stride + static_cast<size_t>(kh) * sink_head_stride;
            const size_t code_base = static_cast<size_t>(layer_idx) * code_layer_stride + static_cast<size_t>(kh) * code_head_stride;
            const size_t sc_base = static_cast<size_t>(layer_idx) * sc_layer_stride + static_cast<size_t>(kh) * sc_head_stride;

            float* sc = buf_scores_.data() + static_cast<size_t>(qh) * max_ctx_;
            float max_sc = -std::numeric_limits<float>::infinity();

            // 1. Exact FP16 sink scores + analytical RoPE(k_bias, s) term
            for (int s = 0; s < n_sink; ++s) {
                float dot = dot_f32_fp16_avx512(q_fwht, k_sink_fp16_.data() + sink_base + static_cast<size_t>(s) * head_dim_, head_dim_);
                if (kb_h) {
                    const float* cs = rope_cos_.data() + static_cast<size_t>(s) * half_d;
                    const float* sn = rope_sin_.data() + static_cast<size_t>(s) * half_d;
                    float bdot = 0.0f;
                    for (int i = 0; i < half_d; ++i) {
                        float b0 = kb_h[i], b1 = kb_h[i + half_d];
                        float rb0 = b0 * cs[i] - b1 * sn[i];
                        float rb1 = b1 * cs[i] + b0 * sn[i];
                        bdot += q_rope[i] * rb0 + q_rope[i + half_d] * rb1;
                    }
                    dot += bdot;
                }
                dot *= inv_sqrt_d;
                sc[s] = dot;
                if (dot > max_sc) max_sc = dot;
            }

            // 2. Quantized 2.0b LUT scores + analytical RoPE(k_bias, s) term
            for (int s = n_sink; s < seq_len; ++s) {
                const uint8_t* kc = k_codes_20_.data() + code_base + static_cast<size_t>(s) * G * 2;
                float s0 = 0.0f, s1 = 0.0f;
                for (int b = 0; b < G; ++b) {
                    const float* lb = q_lut + b * 256;
                    s0 += lb[kc[b * 2 + 0]];
                    s1 += lb[kc[b * 2 + 1]];
                }
                float k_sc = fp16_to_f32(k_scales_20_[sc_base + s]);
                float dot = (s0 * g0 + s1 * g1) * k_sc;
                if (kb_h) {
                    const float* cs = rope_cos_.data() + static_cast<size_t>(s) * half_d;
                    const float* sn = rope_sin_.data() + static_cast<size_t>(s) * half_d;
                    float bdot = 0.0f;
                    for (int i = 0; i < half_d; ++i) {
                        float b0 = kb_h[i], b1 = kb_h[i + half_d];
                        float rb0 = b0 * cs[i] - b1 * sn[i];
                        float rb1 = b1 * cs[i] + b0 * sn[i];
                        bdot += q_rope[i] * rb0 + q_rope[i + half_d] * rb1;
                    }
                    dot += bdot;
                }
                dot *= inv_sqrt_d;
                sc[s] = dot;
                if (dot > max_sc) max_sc = dot;
            }

            // Softmax
            float sum_exp = 0.0f;
            for (int s = 0; s < seq_len; ++s) {
                float e = std::exp(sc[s] - max_sc);
                sc[s] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;

            float* out_h = attn_out + qh * head_dim_;
            std::memset(out_h, 0, sizeof(float) * head_dim_);

            // Sink FP16 P @ V
            for (int s = 0; s < n_sink; ++s) {
                axpy_fp16_avx512(sc[s] * inv_sum, v_sink_fp16_.data() + sink_base + static_cast<size_t>(s) * head_dim_, out_h, head_dim_);
            }

            // Exact Zero-Dequant 128-bin Histogram P @ V over quantized tokens [n_sink..seq_len-1]
            if (seq_len > n_sink) {
                std::memset(v_hist, 0, sizeof(v_hist));
                for (int s = n_sink; s < seq_len; ++s) {
                    float w_base = (sc[s] * inv_sum) * fp16_to_f32(v_scales_20_[sc_base + s]);
                    float w0 = w_base * g0;
                    float w1 = w_base * g1;
                    const uint8_t* vc = v_codes_20_.data() + code_base + static_cast<size_t>(s) * G * 2;
                    for (int b = 0; b < G; ++b) {
                        float* hb = v_hist + b * 128;
                        uint8_t c0 = vc[b * 2 + 0];
                        uint8_t c1 = vc[b * 2 + 1];
                        hb[c0 & 0x7F] += (c0 & 0x80) ? -w0 : w0;
                        hb[c1 & 0x7F] += (c1 & 0x80) ? -w1 : w1;
                    }
                }
                // Contract 128-bin histogram against 8D codebook ONCE per head!
                for (int b = 0; b < G; ++b) {
                    const float* hb = v_hist + b * 128;
                    float* dst = out_h + b * 8;
#if SLM_HAS_AVX512
                    __m256 acc = _mm256_loadu_ps(dst);
                    for (int k = 0; k < 128; ++k) {
                        if (hb[k] != 0.0f) {
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(hb[k]), _mm256_loadu_ps(kv_cb_ + k * 8), acc);
                        }
                    }
                    _mm256_storeu_ps(dst, acc);
#else
                    for (int k = 0; k < 128; ++k) {
                        if (hb[k] != 0.0f) {
                            const float hk = hb[k];
                            const float* ck = kv_cb_ + k * 8;
                            for (int d = 0; d < 8; ++d) dst[d] += hk * ck[d];
                        }
                    }
#endif
                }
            }
        }
    });
}

void CpuAvx512Engine::forward_token_hidden(int32_t token_id, int32_t pos, float* h_out, bool use_draft) {
    if (pos >= max_ctx_) {
        throw std::runtime_error("Context length exceeded max_context=" + std::to_string(max_ctx_));
    }
    if (token_id < 0 || token_id >= vocab_size_) {
        throw std::runtime_error("Token ID out of range: " + std::to_string(token_id));
    }

    // 1. BF16 embedding lookup -> FP32
    const uint16_t* emb_row = embed_bf16_ + static_cast<size_t>(token_id) * hidden_size_;
    int i = 0;
#if SLM_HAS_AVX512
    for (; i + 16 <= hidden_size_; i += 16) {
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(emb_row + i));
        __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
        _mm512_storeu_ps(buf_h_.data() + i, f);
    }
#endif
    for (; i < hidden_size_; ++i) buf_h_[i] = bf16_to_f32(emb_row[i]);

    const int q_dim = num_q_heads_ * head_dim_;
    const int kv_dim = num_kv_heads_ * head_dim_;

    // 2. Transformer layers (skipping inactive layers cleanly via residual identity h_{l+1} = h_l in draft mode!)
    for (int l = 0; l < num_layers_; ++l) {
        if (use_draft && d_draft_ > 0 && !draft_layer_mask_[l]) continue;
        const auto& ly = layers_[l];

        // Pre-attention RMSNorm + Fused QKV
        rmsnorm_avx512(buf_h_.data(), ly.norm_attn, buf_norm_.data(), hidden_size_, hdr_.rms_norm_eps);
        gemv_packed(ly.qkv, buf_norm_.data(), buf_qkv_.data(), false, use_draft);

        float* q_ptr = buf_qkv_.data();
        float* k_ptr = buf_qkv_.data() + q_dim;
        float* v_ptr = buf_qkv_.data() + q_dim + kv_dim;

        // Optional Qwen3 per-head QK-RMSNorm (applied before RoPE & KV write)
        if (ly.q_norm != nullptr) {
            for (int qh = 0; qh < num_q_heads_; ++qh) {
                rmsnorm_avx512(q_ptr + qh * head_dim_, ly.q_norm, q_ptr + qh * head_dim_, head_dim_, hdr_.rms_norm_eps);
            }
        }
        if (ly.k_norm != nullptr) {
            for (int kh = 0; kh < num_kv_heads_; ++kh) {
                rmsnorm_avx512(k_ptr + kh * head_dim_, ly.k_norm, k_ptr + kh * head_dim_, head_dim_, hdr_.rms_norm_eps);
            }
        }

        if (!use_kvhist20_) {
            attention_step(l, pos, q_ptr, k_ptr, v_ptr, buf_attn_out_.data());
        } else {
            // Subtract k_bias for analytical RoPE(k_bias, s) split (only when k_norm is absent)!
            if (ly.k_norm == nullptr && !ly.k_bias.empty()) {
                for (int j = 0; j < kv_dim; ++j) k_ptr[j] -= ly.k_bias[j];
            }
            attention_step_kvhist20(l, pos, q_ptr, k_ptr, v_ptr, buf_attn_out_.data());
        }

        // O projection + residual add into buf_h_
        gemv_packed(ly.o_proj, buf_attn_out_.data(), buf_h_.data(), true, use_draft);

        // Post-attention RMSNorm + Fused Gate+Up
        rmsnorm_avx512(buf_h_.data(), ly.norm_mlp, buf_norm_.data(), hidden_size_, hdr_.rms_norm_eps);
        gemv_packed(ly.gate_up, buf_norm_.data(), buf_gate_up_.data(), false, use_draft);

        // SwiGLU + online down_proj Kronecker-Hadamard (signs_mlp * I x H_B)
        const float* gate = buf_gate_up_.data();
        const float* up = buf_gate_up_.data() + inter_size_;
        const int n_fwht_blocks = inter_size_ / mlp_fwht_block_;
        pool_->parallel_for([&](int tid, int nt) {
            int b0 = (n_fwht_blocks * tid) / nt;
            int b1 = (n_fwht_blocks * (tid + 1)) / nt;
            for (int blk = b0; blk < b1; ++blk) {
                int base = blk * mlp_fwht_block_;
                float* dst = buf_mlp_mid_.data() + base;
                for (int j = 0; j < mlp_fwht_block_; ++j) {
                    float g = gate[base + j];
                    float silu = g / (1.0f + std::exp(-g));
                    dst[j] = silu * up[base + j] * signs_mlp_[base + j];
                }
                fwht_ortho(dst, mlp_fwht_block_);
            }
        });

        // Down projection + residual add into buf_h_
        gemv_packed(ly.down, buf_mlp_mid_.data(), buf_h_.data(), true, use_draft);
    }

    // 3. Final RMSNorm (optional if h_out != nullptr)
    if (h_out != nullptr) {
        rmsnorm_avx512(buf_h_.data(), final_norm_, h_out, hidden_size_, hdr_.rms_norm_eps);
    }
}

void CpuAvx512Engine::forward_batch_hidden(
    const int32_t* token_ids, int BT, int32_t pos0, float* h_last_out,
    const uint8_t* need_h_mask, float* h_all_out
) {
    if (pos0 + BT > max_ctx_) {
        throw std::runtime_error("Context length exceeded max_context=" + std::to_string(max_ctx_));
    }
    const int q_dim = num_q_heads_ * head_dim_;
    const int kv_dim = num_kv_heads_ * head_dim_;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int max_K = std::max({hidden_size_, inter_size_, q_dim});
    const int max_blocks = max_K / d_block_;
    const int max_grp = max_K / group_size_;

    // Lazy allocate batched buffers once
    if (b_h_.empty()) {
        b_h_.resize(static_cast<size_t>(kCpuBatchMax) * hidden_size_);
        b_norm_.resize(static_cast<size_t>(kCpuBatchMax) * hidden_size_);
        b_qkv_.resize(static_cast<size_t>(kCpuBatchMax) * qkv_dim);
        b_attn_out_.resize(static_cast<size_t>(kCpuBatchMax) * q_dim);
        b_gate_up_.resize(static_cast<size_t>(kCpuBatchMax) * 2 * inter_size_);
        b_mlp_mid_.resize(static_cast<size_t>(kCpuBatchMax) * inter_size_);
        if (lut_mode_id_ == 0) {
            b_lut_fp32_.resize(static_cast<size_t>(kCpuBatchMax) * max_blocks * 256);
        } else if (lut_mode_id_ == 1) {
            b_lut_i16_.resize(static_cast<size_t>(kCpuBatchMax) * max_blocks * 128);
            b_lut_i16_sc_.resize(static_cast<size_t>(kCpuBatchMax) * max_grp);
        } else {
            b_lut_i8_.resize(static_cast<size_t>(kCpuBatchMax) * max_blocks * 128);
            b_lut_i8_sc_.resize(static_cast<size_t>(kCpuBatchMax) * max_grp);
        }
    }

    // 1. BF16 embedding lookup for BT tokens
    for (int t = 0; t < BT; ++t) {
        int32_t tok = token_ids[t];
        if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Token ID out of range");
        const uint16_t* emb_row = embed_bf16_ + static_cast<size_t>(tok) * hidden_size_;
        float* dst = b_h_.data() + static_cast<size_t>(t) * hidden_size_;
        int i = 0;
#if SLM_HAS_AVX512
        for (; i + 16 <= hidden_size_; i += 16) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(emb_row + i));
            _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16)));
        }
#endif
        for (; i < hidden_size_; ++i) dst[i] = bf16_to_f32(emb_row[i]);
    }

    // 2. Transformer layers with 16x weight reuse!
    for (int l = 0; l < num_layers_; ++l) {
        const auto& ly = layers_[l];

        for (int t = 0; t < BT; ++t) {
            rmsnorm_avx512(b_h_.data() + static_cast<size_t>(t) * hidden_size_, ly.norm_attn,
                           b_norm_.data() + static_cast<size_t>(t) * hidden_size_, hidden_size_, hdr_.rms_norm_eps);
        }
        gemm_packed_batch(ly.qkv, b_norm_.data(), b_qkv_.data(), BT, false);

        for (int t = 0; t < BT; ++t) {
            float* q_ptr = b_qkv_.data() + static_cast<size_t>(t) * qkv_dim;
            float* k_ptr = q_ptr + q_dim;
            float* v_ptr = k_ptr + kv_dim;
            float* a_out = b_attn_out_.data() + static_cast<size_t>(t) * q_dim;
            if (ly.q_norm != nullptr) {
                for (int qh = 0; qh < num_q_heads_; ++qh) {
                    rmsnorm_avx512(q_ptr + qh * head_dim_, ly.q_norm, q_ptr + qh * head_dim_, head_dim_, hdr_.rms_norm_eps);
                }
            }
            if (ly.k_norm != nullptr) {
                for (int kh = 0; kh < num_kv_heads_; ++kh) {
                    rmsnorm_avx512(k_ptr + kh * head_dim_, ly.k_norm, k_ptr + kh * head_dim_, head_dim_, hdr_.rms_norm_eps);
                }
            }
            if (!use_kvhist20_) {
                attention_step(l, pos0 + t, q_ptr, k_ptr, v_ptr, a_out);
            } else {
                if (ly.k_norm == nullptr && !ly.k_bias.empty()) {
                    for (int j = 0; j < kv_dim; ++j) k_ptr[j] -= ly.k_bias[j];
                }
                attention_step_kvhist20(l, pos0 + t, q_ptr, k_ptr, v_ptr, a_out);
            }
        }

        gemm_packed_batch(ly.o_proj, b_attn_out_.data(), b_h_.data(), BT, true);

        for (int t = 0; t < BT; ++t) {
            rmsnorm_avx512(b_h_.data() + static_cast<size_t>(t) * hidden_size_, ly.norm_mlp,
                           b_norm_.data() + static_cast<size_t>(t) * hidden_size_, hidden_size_, hdr_.rms_norm_eps);
        }
        gemm_packed_batch(ly.gate_up, b_norm_.data(), b_gate_up_.data(), BT, false);

        const int n_fwht_blocks = inter_size_ / mlp_fwht_block_;
        const int total_blks = BT * n_fwht_blocks;
        pool_->parallel_for([&](int tid, int nt) {
            int b0 = (total_blks * tid) / nt;
            int b1 = (total_blks * (tid + 1)) / nt;
            for (int tb = b0; tb < b1; ++tb) {
                int t = tb / n_fwht_blocks;
                int blk = tb % n_fwht_blocks;
                int base = blk * mlp_fwht_block_;
                const float* gate = b_gate_up_.data() + static_cast<size_t>(t) * 2 * inter_size_;
                const float* up = gate + inter_size_;
                float* dst = b_mlp_mid_.data() + static_cast<size_t>(t) * inter_size_ + base;
                for (int j = 0; j < mlp_fwht_block_; ++j) {
                    float g = gate[base + j];
                    float silu = g / (1.0f + std::exp(-g));
                    dst[j] = silu * up[base + j] * signs_mlp_[base + j];
                }
                fwht_ortho(dst, mlp_fwht_block_);
            }
        });

        gemm_packed_batch(ly.down, b_mlp_mid_.data(), b_h_.data(), BT, true);
    }

    if (h_all_out != nullptr) {
        for (int t = 0; t < BT; ++t) {
            if (!need_h_mask || need_h_mask[t]) {
                rmsnorm_avx512(b_h_.data() + static_cast<size_t>(t) * hidden_size_,
                               final_norm_, h_all_out + static_cast<size_t>(t) * hidden_size_,
                               hidden_size_, hdr_.rms_norm_eps);
            }
        }
    } else if (h_last_out != nullptr) {
        rmsnorm_avx512(b_h_.data() + static_cast<size_t>(BT - 1) * hidden_size_,
                       final_norm_, h_last_out, hidden_size_, hdr_.rms_norm_eps);
    }
}

void CpuAvx512Engine::lm_head_forward_exact_bf16(const float* h_final, float* logits_out, int32_t* greedy_out) {
    // Exact BF16 lm_head GEMV across 8 cores (4 rows unrolled per step -> 100% DDR5 bandwidth!)
    std::vector<float> best_val(pool_->num_threads(), -std::numeric_limits<float>::infinity());
    std::vector<int32_t> best_id(pool_->num_threads(), 0);

    pool_->parallel_for([&](int tid, int nt) {
        int v0 = (vocab_size_ * tid) / nt;
        int v1 = (vocab_size_ * (tid + 1)) / nt;
        float loc_best = -std::numeric_limits<float>::infinity();
        int32_t loc_id = v0;

        int v = v0;
#if SLM_HAS_AVX512
        for (; v + 4 <= v1; v += 4) {
            const uint16_t* w0 = lm_head_bf16_ + static_cast<size_t>(v + 0) * hidden_size_;
            const uint16_t* w1 = lm_head_bf16_ + static_cast<size_t>(v + 1) * hidden_size_;
            const uint16_t* w2 = lm_head_bf16_ + static_cast<size_t>(v + 2) * hidden_size_;
            const uint16_t* w3 = lm_head_bf16_ + static_cast<size_t>(v + 3) * hidden_size_;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            for (int d = 0; d < hidden_size_; d += 16) {
                __m512 vx = _mm512_loadu_ps(h_final + d);
                __m512 vw0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + d))), 16));
                __m512 vw1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + d))), 16));
                __m512 vw2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + d))), 16));
                __m512 vw3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + d))), 16));
                a0 = _mm512_fmadd_ps(vx, vw0, a0);
                a1 = _mm512_fmadd_ps(vx, vw1, a1);
                a2 = _mm512_fmadd_ps(vx, vw2, a2);
                a3 = _mm512_fmadd_ps(vx, vw3, a3);
            }
            float vals[4] = {
                _mm512_reduce_add_ps(a0),
                _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2),
                _mm512_reduce_add_ps(a3),
            };
            for (int k = 0; k < 4; ++k) {
                if (logits_out) logits_out[v + k] = vals[k];
                if (vals[k] > loc_best) { loc_best = vals[k]; loc_id = v + k; }
            }
        }
#endif
        for (; v < v1; ++v) {
            float val = dot_f32_bf16_avx512(h_final, lm_head_bf16_ + static_cast<size_t>(v) * hidden_size_, hidden_size_);
            if (logits_out) logits_out[v] = val;
            if (val > loc_best) { loc_best = val; loc_id = v; }
        }
        best_val[tid] = loc_best;
        best_id[tid] = loc_id;
    });

    if (greedy_out) {
        float g_best = -std::numeric_limits<float>::infinity();
        int32_t g_id = 0;
        for (int t = 0; t < pool_->num_threads(); ++t) {
            if (best_val[t] > g_best) { g_best = best_val[t]; g_id = best_id[t]; }
        }
        *greedy_out = g_id;
    }
}

void CpuAvx512Engine::lm_head_forward(const float* h_final, float* logits_out, int32_t* greedy_out) {
    if (!use_mips10_) {
        lm_head_forward_exact_bf16(h_final, logits_out, greedy_out);
        return;
    }

    // OptLR32 1.0b K(4) MIPS Stage-1 + exact BF16 Stage-2 rerank of top_k!
    float mu_dot = 0.0f;
    for (int d = 0; d < hidden_size_; ++d) mu_dot += h_final[d] * mips_.mu[d];

    alignas(64) float h_lr[64] = {0.0f};
    for (int d = 0; d < hidden_size_; ++d) {
        const float hd = h_final[d];
        const float* br = mips_.lr_B_f32.data() + static_cast<size_t>(d) * mips_.rank;
        for (int r = 0; r < mips_.rank; ++r) h_lr[r] += hd * br[r];
    }

    // Rotate h_final via block-128 FWHT
    std::vector<float> h_rot(hidden_size_);
    for (int d = 0; d < hidden_size_; ++d) h_rot[d] = h_final[d] * mips_.rot_signs[d];
    for (int off = 0; off < hidden_size_; off += 128) fwht_ortho(h_rot.data() + off, 128);

    // Build zero-multiply K(4) LUT [G, 128] quantized to int16 (15-bit) for blazing VPERMI2W scan!
    const int G = mips_.g_cnt;
    std::vector<int16_t> mips_lut_i16(static_cast<size_t>(G) * 128);
    alignas(64) float tmp_lut[128];
    float max_abs = 1e-12f;
    std::vector<float> tmp_all(static_cast<size_t>(G) * 128);
    for (int g = 0; g < G; ++g) {
        build_k4_lut_block_fp32(h_rot.data() + g * 16, tmp_lut);
        std::memcpy(tmp_all.data() + static_cast<size_t>(g) * 128, tmp_lut, sizeof(tmp_lut));
        for (int k = 0; k < 128; ++k) max_abs = std::max(max_abs, std::fabs(tmp_lut[k]));
    }
    const float lut_sc = max_abs / 32767.0f;
    const float inv_lut_sc = 32767.0f / max_abs;
    for (size_t i = 0; i < tmp_all.size(); ++i) {
        mips_lut_i16[i] = static_cast<int16_t>(std::lrintf(tmp_all[i] * inv_lut_sc));
    }

    const int K_rerank = std::min(mips_.top_k, vocab_size_);
    const int nt = pool_->num_threads();
    std::vector<std::vector<std::pair<float, int32_t>>> thread_top(nt);

    pool_->parallel_for([&](int tid, int nthreads) {
        int t0 = (mips_.v_tiles64 * tid) / nthreads;
        int t1 = (mips_.v_tiles64 * (tid + 1)) / nthreads;
#if SLM_HAS_AVX512
        const __m512i v_idx_mask = _mm512_set1_epi16(0x3F);
        const __m512i v_bit6 = _mm512_set1_epi16(0x40);
        const __m512i v_bit7 = _mm512_set1_epi16(0x80);
        const __m512i v_zero = _mm512_setzero_si512();
#endif

        // Keep per-thread min-heap of top K_rerank candidates
        auto& heap = thread_top[tid];
        heap.reserve(K_rerank + 64);
        auto cmp_min = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first;
        };

        for (int tile = t0; tile < t1; ++tile) {
            int v_base = tile * 64;
            int valid = std::min(64, vocab_size_ - v_base);
            const uint8_t* ct = mips_.codes_tiled.data() + static_cast<size_t>(tile) * mips_.k_stages * G * 64;

            alignas(64) float k4_arr[64];
#if SLM_HAS_AVX512
            __m512 k4_0 = _mm512_setzero_ps();
            __m512 k4_1 = _mm512_setzero_ps();
            __m512 k4_2 = _mm512_setzero_ps();
            __m512 k4_3 = _mm512_setzero_ps();

            for (int st = 0; st < mips_.k_stages; ++st) {
                __m512i ia0 = v_zero, ia1 = v_zero, ia2 = v_zero, ia3 = v_zero;
                const uint8_t* c_st = ct + static_cast<size_t>(st * G) * 64;
                for (int g = 0; g < G; ++g) {
                    const int16_t* lb = mips_lut_i16.data() + static_cast<size_t>(g) * 128;
                    __m512i l0 = _mm512_loadu_si512(lb + 0);
                    __m512i l1 = _mm512_loadu_si512(lb + 32);
                    __m512i l2 = _mm512_loadu_si512(lb + 64);
                    __m512i l3 = _mm512_loadu_si512(lb + 96);
                    const uint8_t* cg = c_st + g * 64;

                    __m512i c_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg)));
                    __m512i idx_lo = _mm512_and_si512(c_lo, v_idx_mask);
                    __mmask32 hi_lo = _mm512_test_epi16_mask(c_lo, v_bit6);
                    __mmask32 neg_lo = _mm512_test_epi16_mask(c_lo, v_bit7);
                    __m512i val_lo = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(l0, idx_lo, l1), hi_lo,
                                                           _mm512_permutex2var_epi16(l2, idx_lo, l3));
                    val_lo = _mm512_mask_sub_epi16(val_lo, neg_lo, v_zero, val_lo);
                    ia0 = _mm512_add_epi32(ia0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_lo)));
                    ia1 = _mm512_add_epi32(ia1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_lo, 1)));

                    __m512i c_hi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg + 32)));
                    __m512i idx_hi = _mm512_and_si512(c_hi, v_idx_mask);
                    __mmask32 hi_hi = _mm512_test_epi16_mask(c_hi, v_bit6);
                    __mmask32 neg_hi = _mm512_test_epi16_mask(c_hi, v_bit7);
                    __m512i val_hi = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(l0, idx_hi, l1), hi_hi,
                                                           _mm512_permutex2var_epi16(l2, idx_hi, l3));
                    val_hi = _mm512_mask_sub_epi16(val_hi, neg_hi, v_zero, val_hi);
                    ia2 = _mm512_add_epi32(ia2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_hi)));
                    ia3 = _mm512_add_epi32(ia3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_hi, 1)));
                }
                __m512 vg = _mm512_set1_ps(mips_.gammas[st] * lut_sc);
                k4_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), vg, k4_0);
                k4_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), vg, k4_1);
                k4_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia2), vg, k4_2);
                k4_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia3), vg, k4_3);
            }

            _mm512_store_ps(k4_arr + 0, k4_0);
            _mm512_store_ps(k4_arr + 16, k4_1);
            _mm512_store_ps(k4_arr + 32, k4_2);
            _mm512_store_ps(k4_arr + 48, k4_3);
#else
            std::memset(k4_arr, 0, sizeof(k4_arr));
            for (int st = 0; st < mips_.k_stages; ++st) {
                int32_t ia[64] = {0};
                const uint8_t* c_st = ct + static_cast<size_t>(st * G) * 64;
                for (int g = 0; g < G; ++g) {
                    const int16_t* lb = mips_lut_i16.data() + static_cast<size_t>(g) * 128;
                    const uint8_t* cg = c_st + g * 64;
                    for (int r = 0; r < 64; ++r) {
                        uint8_t c = cg[r];
                        int32_t v = static_cast<int32_t>(lb[c & 0x7Fu]);
                        ia[r] += (c & 0x80u) ? -v : v;
                    }
                }
                const float gs = mips_.gammas[st] * lut_sc;
                for (int r = 0; r < 64; ++r) k4_arr[r] += static_cast<float>(ia[r]) * gs;
            }
#endif

            for (int r = 0; r < valid; ++r) {
                int v = v_base + r;
                const int8_t* pr = mips_.lr_P_i8 + static_cast<size_t>(v) * mips_.rank;
                float lr_dot = 0.0f;
                for (int j = 0; j < mips_.rank; ++j) lr_dot += h_lr[j] * static_cast<float>(pr[j]);
                float score = mu_dot + lr_dot * mips_.lr_P_scale_f32[v] + k4_arr[r] * mips_.row_beta_f32[v];
                if (logits_out) logits_out[v] = score;
                if (static_cast<int>(heap.size()) < K_rerank) {
                    heap.emplace_back(score, v);
                    if (static_cast<int>(heap.size()) == K_rerank) std::make_heap(heap.begin(), heap.end(), cmp_min);
                } else if (score > heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {score, v};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                }
            }
        }
    });

    // Merge thread candidates -> top K_rerank
    std::vector<std::pair<float, int32_t>> merged;
    merged.reserve(static_cast<size_t>(nt) * K_rerank);
    for (auto& h : thread_top) merged.insert(merged.end(), h.begin(), h.end());
    if (static_cast<int>(merged.size()) > K_rerank) {
        std::nth_element(merged.begin(), merged.begin() + K_rerank, merged.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        merged.resize(K_rerank);
    }

    // Stage-2 exact BF16 rerank over ONLY K_rerank candidates (3.6 MiB -> ~55 us!)
    std::vector<float> exact_scores(merged.size());
    pool_->parallel_for([&](int tid, int nthreads) {
        size_t i0 = (merged.size() * tid) / nthreads;
        size_t i1 = (merged.size() * (tid + 1)) / nthreads;
        for (size_t idx = i0; idx < i1; ++idx) {
            int32_t vid = merged[idx].second;
            float val = dot_f32_bf16_avx512(h_final, lm_head_bf16_ + static_cast<size_t>(vid) * hidden_size_, hidden_size_);
            exact_scores[idx] = val;
            if (logits_out) logits_out[vid] = val;
        }
    });

    if (greedy_out) {
        float best_s = -std::numeric_limits<float>::infinity();
        int32_t best_v = 0;
        for (size_t idx = 0; idx < merged.size(); ++idx) {
            if (exact_scores[idx] > best_s) {
                best_s = exact_scores[idx];
                best_v = merged[idx].second;
            }
        }
        *greedy_out = best_v;
    }
}

void CpuAvx512Engine::lm_head_mips_candidates(
    const float* h_final,
    std::vector<int32_t>& out_ids,
    std::vector<float>& out_scores
) {
    // Run exact same Stage-1 + Stage-2 top-K rerank and return candidate IDs & exact BF16 logits!
    float mu_dot = 0.0f;
    for (int d = 0; d < hidden_size_; ++d) mu_dot += h_final[d] * mips_.mu[d];

    alignas(64) float h_lr[64] = {0.0f};
    for (int d = 0; d < hidden_size_; ++d) {
        const float hd = h_final[d];
        const float* br = mips_.lr_B_f32.data() + static_cast<size_t>(d) * mips_.rank;
        for (int r = 0; r < mips_.rank; ++r) h_lr[r] += hd * br[r];
    }

    std::vector<float> h_rot(hidden_size_);
    for (int d = 0; d < hidden_size_; ++d) h_rot[d] = h_final[d] * mips_.rot_signs[d];
    for (int off = 0; off < hidden_size_; off += 128) fwht_ortho(h_rot.data() + off, 128);

    const int G = mips_.g_cnt;
    std::vector<int16_t> mips_lut_i16(static_cast<size_t>(G) * 128);
    alignas(64) float tmp_lut[128];
    float max_abs = 1e-12f;
    std::vector<float> tmp_all(static_cast<size_t>(G) * 128);
    for (int g = 0; g < G; ++g) {
        build_k4_lut_block_fp32(h_rot.data() + g * 16, tmp_lut);
        std::memcpy(tmp_all.data() + static_cast<size_t>(g) * 128, tmp_lut, sizeof(tmp_lut));
        for (int k = 0; k < 128; ++k) max_abs = std::max(max_abs, std::fabs(tmp_lut[k]));
    }
    const float lut_sc = max_abs / 32767.0f;
    const float inv_lut_sc = 32767.0f / max_abs;
    for (size_t i = 0; i < tmp_all.size(); ++i) {
        mips_lut_i16[i] = static_cast<int16_t>(std::lrintf(tmp_all[i] * inv_lut_sc));
    }

    const int K_rerank = std::min(mips_.top_k, vocab_size_);
    const int nt = pool_->num_threads();
    std::vector<std::vector<std::pair<float, int32_t>>> thread_top(nt);

    pool_->parallel_for([&](int tid, int nthreads) {
        int t0 = (mips_.v_tiles64 * tid) / nthreads;
        int t1 = (mips_.v_tiles64 * (tid + 1)) / nthreads;
#if SLM_HAS_AVX512
        const __m512i v_idx_mask = _mm512_set1_epi16(0x3F);
        const __m512i v_bit6 = _mm512_set1_epi16(0x40);
        const __m512i v_bit7 = _mm512_set1_epi16(0x80);
        const __m512i v_zero = _mm512_setzero_si512();
#endif
        auto& heap = thread_top[tid];
        heap.reserve(K_rerank + 64);
        auto cmp_min = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first;
        };

        for (int tile = t0; tile < t1; ++tile) {
            int v_base = tile * 64;
            int valid = std::min(64, vocab_size_ - v_base);
            const uint8_t* ct = mips_.codes_tiled.data() + static_cast<size_t>(tile) * mips_.k_stages * G * 64;
            alignas(64) float k4_arr[64];
#if SLM_HAS_AVX512
            __m512 k4_0 = _mm512_setzero_ps(), k4_1 = _mm512_setzero_ps();
            __m512 k4_2 = _mm512_setzero_ps(), k4_3 = _mm512_setzero_ps();
            for (int st = 0; st < mips_.k_stages; ++st) {
                __m512i ia0 = v_zero, ia1 = v_zero, ia2 = v_zero, ia3 = v_zero;
                const uint8_t* c_st = ct + static_cast<size_t>(st * G) * 64;
                for (int g = 0; g < G; ++g) {
                    const int16_t* lb = mips_lut_i16.data() + static_cast<size_t>(g) * 128;
                    __m512i l0 = _mm512_loadu_si512(lb + 0);
                    __m512i l1 = _mm512_loadu_si512(lb + 32);
                    __m512i l2 = _mm512_loadu_si512(lb + 64);
                    __m512i l3 = _mm512_loadu_si512(lb + 96);
                    const uint8_t* cg = c_st + g * 64;

                    __m512i c_lo = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg)));
                    __m512i idx_lo = _mm512_and_si512(c_lo, v_idx_mask);
                    __mmask32 hi_lo = _mm512_test_epi16_mask(c_lo, v_bit6);
                    __mmask32 neg_lo = _mm512_test_epi16_mask(c_lo, v_bit7);
                    __m512i val_lo = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(l0, idx_lo, l1), hi_lo,
                                                           _mm512_permutex2var_epi16(l2, idx_lo, l3));
                    val_lo = _mm512_mask_sub_epi16(val_lo, neg_lo, v_zero, val_lo);
                    ia0 = _mm512_add_epi32(ia0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_lo)));
                    ia1 = _mm512_add_epi32(ia1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_lo, 1)));

                    __m512i c_hi = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg + 32)));
                    __m512i idx_hi = _mm512_and_si512(c_hi, v_idx_mask);
                    __mmask32 hi_hi = _mm512_test_epi16_mask(c_hi, v_bit6);
                    __mmask32 neg_hi = _mm512_test_epi16_mask(c_hi, v_bit7);
                    __m512i val_hi = _mm512_mask_mov_epi16(_mm512_permutex2var_epi16(l0, idx_hi, l1), hi_hi,
                                                           _mm512_permutex2var_epi16(l2, idx_hi, l3));
                    val_hi = _mm512_mask_sub_epi16(val_hi, neg_hi, v_zero, val_hi);
                    ia2 = _mm512_add_epi32(ia2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(val_hi)));
                    ia3 = _mm512_add_epi32(ia3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(val_hi, 1)));
                }
                __m512 vg = _mm512_set1_ps(mips_.gammas[st] * lut_sc);
                k4_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia0), vg, k4_0);
                k4_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia1), vg, k4_1);
                k4_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia2), vg, k4_2);
                k4_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia3), vg, k4_3);
            }
            _mm512_store_ps(k4_arr + 0, k4_0);
            _mm512_store_ps(k4_arr + 16, k4_1);
            _mm512_store_ps(k4_arr + 32, k4_2);
            _mm512_store_ps(k4_arr + 48, k4_3);
#else
            std::memset(k4_arr, 0, sizeof(k4_arr));
            for (int st = 0; st < mips_.k_stages; ++st) {
                int32_t ia[64] = {0};
                const uint8_t* c_st = ct + static_cast<size_t>(st * G) * 64;
                for (int g = 0; g < G; ++g) {
                    const int16_t* lb = mips_lut_i16.data() + static_cast<size_t>(g) * 128;
                    const uint8_t* cg = c_st + g * 64;
                    for (int r = 0; r < 64; ++r) {
                        uint8_t c = cg[r];
                        int32_t v = static_cast<int32_t>(lb[c & 0x7Fu]);
                        ia[r] += (c & 0x80u) ? -v : v;
                    }
                }
                const float gs = mips_.gammas[st] * lut_sc;
                for (int r = 0; r < 64; ++r) k4_arr[r] += static_cast<float>(ia[r]) * gs;
            }
#endif
            for (int r = 0; r < valid; ++r) {
                int v = v_base + r;
                const int8_t* pr = mips_.lr_P_i8 + static_cast<size_t>(v) * mips_.rank;
                float lr_dot = 0.0f;
                for (int j = 0; j < mips_.rank; ++j) lr_dot += h_lr[j] * static_cast<float>(pr[j]);
                float score = mu_dot + lr_dot * mips_.lr_P_scale_f32[v] + k4_arr[r] * mips_.row_beta_f32[v];
                if (static_cast<int>(heap.size()) < K_rerank) {
                    heap.emplace_back(score, v);
                    if (static_cast<int>(heap.size()) == K_rerank) std::make_heap(heap.begin(), heap.end(), cmp_min);
                } else if (score > heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {score, v};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                }
            }
        }
    });

    std::vector<std::pair<float, int32_t>> merged;
    merged.reserve(static_cast<size_t>(nt) * K_rerank);
    for (auto& h : thread_top) merged.insert(merged.end(), h.begin(), h.end());
    if (static_cast<int>(merged.size()) > K_rerank) {
        std::nth_element(merged.begin(), merged.begin() + K_rerank, merged.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        merged.resize(K_rerank);
    }

    out_ids.resize(merged.size());
    out_scores.resize(merged.size());
    pool_->parallel_for([&](int tid, int nthreads) {
        size_t i0 = (merged.size() * tid) / nthreads;
        size_t i1 = (merged.size() * (tid + 1)) / nthreads;
        for (size_t idx = i0; idx < i1; ++idx) {
            int32_t vid = merged[idx].second;
            out_ids[idx] = vid;
            out_scores[idx] = dot_f32_bf16_avx512(h_final, lm_head_bf16_ + static_cast<size_t>(vid) * hidden_size_, hidden_size_);
        }
    });
}

void CpuAvx512Engine::rollback_kv(int32_t new_pos) {
    cur_pos_ = std::clamp(new_pos, 0, max_ctx_);
}

void CpuAvx512Engine::prefill_tokens_only(const std::vector<int32_t>& tokens,
                                          std::vector<float>* out_last_hidden) {
    if (tokens.empty()) return;
    if (out_last_hidden) out_last_hidden->resize(hidden_size_);
    const size_t n = tokens.size();
    size_t idx = 0;
    while (idx < n) {
        int bt = static_cast<int>(std::min<size_t>(kCpuBatchMax, n - idx));
        float* h_dst = (out_last_hidden && (idx + bt == n)) ? out_last_hidden->data() : nullptr;
        if (bt >= 2) {
            forward_batch_hidden(tokens.data() + idx, bt, cur_pos_, h_dst);
            cur_pos_ += bt;
        } else {
            forward_token_hidden(tokens[idx], cur_pos_, h_dst, false);
            ++cur_pos_;
        }
        idx += bt;
    }
}

void CpuAvx512Engine::decode_step_prefix_body(int32_t token_id, std::vector<float>& out_hidden) {
    out_hidden.resize(hidden_size_);
    forward_token_hidden(token_id, cur_pos_, out_hidden.data(), /*use_draft=*/(d_draft_ > 0));
    ++cur_pos_;
}

void CpuAvx512Engine::prefill_prefix_body_only(const std::vector<int32_t>& tokens, std::vector<float>& out_last_hidden) {
    if (tokens.empty()) return;
    out_last_hidden.resize(hidden_size_);
    const bool use_d = (d_draft_ > 0);
    for (size_t i = 0; i < tokens.size(); ++i) {
        float* h_dst = (i + 1 == tokens.size()) ? out_last_hidden.data() : nullptr;
        forward_token_hidden(tokens[i], cur_pos_, h_dst, use_d);
        ++cur_pos_;
    }
}

void CpuAvx512Engine::lm_head_sparse_allowed(
    const float* h_final,
    const std::vector<int32_t>& allowed_ids,
    std::vector<float>& out_allowed_logits
) {
    const size_t n = allowed_ids.size();
    out_allowed_logits.resize(n);
    if (n == 0) return;
    if (n < 64) {
        for (size_t i = 0; i < n; ++i) {
            int32_t vid = allowed_ids[i];
            if (vid >= 0 && vid < vocab_size_) {
                out_allowed_logits[i] = dot_f32_bf16_avx512(
                    h_final, lm_head_bf16_ + static_cast<size_t>(vid) * hidden_size_, hidden_size_);
            } else {
                out_allowed_logits[i] = -std::numeric_limits<float>::infinity();
            }
        }
        return;
    }
    pool_->parallel_for([&](int tid, int nt) {
        size_t i0 = (n * tid) / nt;
        size_t i1 = (n * (tid + 1)) / nt;
        for (size_t i = i0; i < i1; ++i) {
            int32_t vid = allowed_ids[i];
            if (vid >= 0 && vid < vocab_size_) {
                out_allowed_logits[i] = dot_f32_bf16_avx512(
                    h_final, lm_head_bf16_ + static_cast<size_t>(vid) * hidden_size_, hidden_size_);
            } else {
                out_allowed_logits[i] = -std::numeric_limits<float>::infinity();
            }
        }
    });
}

void CpuAvx512Engine::lm_head_for_position(
    const float* h_final,
    const std::vector<int32_t>* allowed_ids,
    bool is_draft,
    bool force_exact_fp16,
    std::vector<int32_t>& out_cand_ids,
    std::vector<float>& out_logits,
    bool* out_used_sparse,
    bool* out_used_mips_fallback
) {
    if (out_used_sparse) *out_used_sparse = false;
    if (out_used_mips_fallback) *out_used_mips_fallback = false;

    // 1. Dynamic-width exact sparse-allowed BF16 lm_head whenever 1 <= |M| <= 1024!
    if (allowed_ids != nullptr && !allowed_ids->empty() && allowed_ids->size() <= 1024) {
        out_cand_ids = *allowed_ids;
        lm_head_sparse_allowed(h_final, out_cand_ids, out_logits);
        if (out_used_sparse) *out_used_sparse = true;
        return;
    }

    const bool want_mips = !force_exact_fp16 && mips_.enabled && (is_draft ? draft_use_mips10_ : use_mips10_);
    if (!want_mips) {
        // Exact full BF16 lm_head
        out_cand_ids.clear();
        out_logits.resize(vocab_size_);
        lm_head_forward_exact_bf16(h_final, out_logits.data(), nullptr);
        return;
    }

    // mips10 Stage-1/2 top-K rerank
    std::vector<int32_t> m_ids;
    std::vector<float> m_scores;
    lm_head_mips_candidates(h_final, m_ids, m_scores);

    if (allowed_ids == nullptr) {
        out_cand_ids = std::move(m_ids);
        out_logits = std::move(m_scores);
        return;
    }

    // Intersect mips10 top-K with allowed_ids (allowed_ids is sorted ascending!)
    out_cand_ids.clear();
    out_logits.clear();
    out_cand_ids.reserve(m_ids.size());
    out_logits.reserve(m_ids.size());
    for (size_t i = 0; i < m_ids.size(); ++i) {
        if (std::binary_search(allowed_ids->begin(), allowed_ids->end(), m_ids[i])) {
            out_cand_ids.push_back(m_ids[i]);
            out_logits.push_back(m_scores[i]);
        }
    }
    if (out_cand_ids.empty()) {
        // Dynamic-size exact BF16 fallback over ALL allowed_ids (zero crash/NaN when mips10 misses M_j!)
        out_cand_ids = *allowed_ids;
        lm_head_sparse_allowed(h_final, out_cand_ids, out_logits);
        if (out_used_sparse) *out_used_sparse = true;
        if (out_used_mips_fallback) *out_used_mips_fallback = true;
    }
}

void CpuAvx512Engine::verify_batch_logits(
    const std::vector<int32_t>& tokens,
    const std::vector<uint8_t>& need_logits,
    const std::vector<const std::vector<int32_t>*>& allowed_masks,
    std::vector<std::vector<float>>& out_logits,
    std::vector<std::vector<int32_t>>& out_cand_ids,
    bool force_exact_fp16,
    int* out_sparse_calls,
    int* out_full_calls,
    int* out_mips_fallbacks,
    std::vector<int32_t>* out_greedy_tokens,
    int32_t active_vocab_limit
) {
    (void)active_vocab_limit;
    const size_t n = tokens.size();
    out_logits.assign(n, {});
    out_cand_ids.assign(n, {});
    if (out_greedy_tokens) out_greedy_tokens->assign(n, -1);
    if (n == 0) return;

    std::vector<float> h_all(n * static_cast<size_t>(hidden_size_));
    size_t idx = 0;
    while (idx < n) {
        int bt = static_cast<int>(std::min<size_t>(kCpuBatchMax, n - idx));
        if (bt >= 2) {
            forward_batch_hidden(
                tokens.data() + idx, bt, cur_pos_, nullptr,
                need_logits.data() + idx,
                h_all.data() + idx * static_cast<size_t>(hidden_size_));
            cur_pos_ += bt;
        } else {
            float* h_dst = need_logits[idx] ? (h_all.data() + idx * static_cast<size_t>(hidden_size_)) : nullptr;
            forward_token_hidden(tokens[idx], cur_pos_, h_dst, false);
            ++cur_pos_;
        }
        idx += bt;
    }

    for (size_t p = 0; p < n; ++p) {
        if (!need_logits[p]) continue;
        const float* hp = h_all.data() + p * static_cast<size_t>(hidden_size_);
        const std::vector<int32_t>* mask_p = (p < allowed_masks.size()) ? allowed_masks[p] : nullptr;
        bool used_sp = false, used_fb = false;
        lm_head_for_position(hp, mask_p, /*is_draft=*/false, force_exact_fp16,
                             out_cand_ids[p], out_logits[p], &used_sp, &used_fb);
        if (used_sp && out_sparse_calls) *out_sparse_calls += 1;
        if (!used_sp && out_full_calls) *out_full_calls += 1;
        if (used_fb && out_mips_fallbacks) *out_mips_fallbacks += 1;
    }
}

void CpuAvx512Engine::prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_logits) {
    if (tokens.empty()) throw std::runtime_error("Empty prompt tokens");
    std::vector<float> h_final(hidden_size_);
    const size_t n = tokens.size();
    size_t idx = 0;
    while (idx < n) {
        int bt = static_cast<int>(std::min<size_t>(kCpuBatchMax, n - idx));
        float* h_dst = (idx + bt == n) ? h_final.data() : nullptr;
        if (bt >= 2) {
            forward_batch_hidden(tokens.data() + idx, bt, cur_pos_, h_dst);
            cur_pos_ += bt;
        } else {
            forward_token_hidden(tokens[idx], cur_pos_, h_final.data());
            ++cur_pos_;
        }
        idx += bt;
    }
    out_logits.resize(vocab_size_);
    lm_head_forward(h_final.data(), out_logits.data(), nullptr);
}

int32_t CpuAvx512Engine::prefill_greedy(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) throw std::runtime_error("Empty prompt tokens");
    std::vector<float> h_final(hidden_size_);
    const size_t n = tokens.size();
    size_t idx = 0;
    while (idx < n) {
        int bt = static_cast<int>(std::min<size_t>(kCpuBatchMax, n - idx));
        float* h_dst = (idx + bt == n) ? h_final.data() : nullptr;
        if (bt >= 2) {
            forward_batch_hidden(tokens.data() + idx, bt, cur_pos_, h_dst);
            cur_pos_ += bt;
        } else {
            forward_token_hidden(tokens[idx], cur_pos_, h_final.data());
            ++cur_pos_;
        }
        idx += bt;
    }
    int32_t next_tok = 0;
    lm_head_forward(h_final.data(), nullptr, &next_tok);
    return next_tok;
}

void CpuAvx512Engine::decode_step(int32_t token_id, std::vector<float>& out_logits) {
    std::vector<float> h_final(hidden_size_);
    forward_token_hidden(token_id, cur_pos_, h_final.data());
    ++cur_pos_;
    out_logits.resize(vocab_size_);
    lm_head_forward(h_final.data(), out_logits.data(), nullptr);
}

int32_t CpuAvx512Engine::decode_step_greedy(int32_t token_id) {
    std::vector<float> h_final(hidden_size_);
    forward_token_hidden(token_id, cur_pos_, h_final.data());
    ++cur_pos_;
    int32_t next_tok = 0;
    lm_head_forward(h_final.data(), nullptr, &next_tok);
    return next_tok;
}

void CpuAvx512Engine::layer0_linear_debug(const std::string& proj_short, const float* x_in, float* y_out) {
    const auto& ly0 = layers_[0];
    if (proj_short == "q" || proj_short == "k" || proj_short == "v") {
        std::vector<float> qkv(ly0.qkv.M);
        gemv_packed(ly0.qkv, x_in, qkv.data(), false);
        int q_dim = num_q_heads_ * head_dim_;
        int kv_dim = num_kv_heads_ * head_dim_;
        if (proj_short == "q") std::memcpy(y_out, qkv.data(), sizeof(float) * q_dim);
        else if (proj_short == "k") std::memcpy(y_out, qkv.data() + q_dim, sizeof(float) * kv_dim);
        else std::memcpy(y_out, qkv.data() + q_dim + kv_dim, sizeof(float) * kv_dim);
    } else if (proj_short == "o") {
        gemv_packed(ly0.o_proj, x_in, y_out, false);
    } else if (proj_short == "gate" || proj_short == "up") {
        std::vector<float> gu(ly0.gate_up.M);
        gemv_packed(ly0.gate_up, x_in, gu.data(), false);
        if (proj_short == "gate") std::memcpy(y_out, gu.data(), sizeof(float) * inter_size_);
        else std::memcpy(y_out, gu.data() + inter_size_, sizeof(float) * inter_size_);
    } else if (proj_short == "down") {
        // Apply exact online down_proj rotation (signs_mlp + block FWHT) just like forward!
        std::vector<float> x_rot(inter_size_);
        const int n_blk = inter_size_ / mlp_fwht_block_;
        for (int b = 0; b < n_blk; ++b) {
            int base = b * mlp_fwht_block_;
            for (int j = 0; j < mlp_fwht_block_; ++j) x_rot[base + j] = x_in[base + j] * signs_mlp_[base + j];
            fwht_ortho(x_rot.data() + base, mlp_fwht_block_);
        }
        gemv_packed(ly0.down, x_rot.data(), y_out, false);
    } else {
        throw std::runtime_error("Unknown proj_short: " + proj_short);
    }
}

void CpuAvx512Engine::seed_kv_for_bench(int target_len) {
    reset_kv();
    if (target_len <= 0) return;
    if (target_len >= max_ctx_) throw std::runtime_error("seed_kv_for_bench exceeds max_context");
    int seed_n = std::min(target_len, 16);
    std::vector<float> h_tmp(hidden_size_);
    for (int p = 0; p < seed_n; ++p) {
        forward_token_hidden((151644 + p) % vocab_size_, p, h_tmp.data());
    }
    if (target_len > seed_n) {
        if (!use_kvhist20_) {
            const size_t l_str = static_cast<size_t>(num_kv_heads_) * max_ctx_ * head_dim_;
            const size_t h_str = static_cast<size_t>(max_ctx_) * head_dim_;
            for (int l = 0; l < num_layers_; ++l) {
                for (int kh = 0; kh < num_kv_heads_; ++kh) {
                    size_t base = static_cast<size_t>(l) * l_str + static_cast<size_t>(kh) * h_str;
                    for (int p = seed_n; p < target_len; ++p) {
                        int src_p = p % seed_n;
                        std::memcpy(k_cache_fp16_.data() + base + static_cast<size_t>(p) * head_dim_,
                                    k_cache_fp16_.data() + base + static_cast<size_t>(src_p) * head_dim_,
                                    sizeof(uint16_t) * head_dim_);
                        std::memcpy(v_cache_fp16_.data() + base + static_cast<size_t>(p) * head_dim_,
                                    v_cache_fp16_.data() + base + static_cast<size_t>(src_p) * head_dim_,
                                    sizeof(uint16_t) * head_dim_);
                    }
                }
            }
        } else {
            const int G = head_dim_ / 8;
            const size_t c_lstr = static_cast<size_t>(num_kv_heads_) * max_ctx_ * G * 2;
            const size_t c_hstr = static_cast<size_t>(max_ctx_) * G * 2;
            const size_t s_lstr = static_cast<size_t>(num_kv_heads_) * max_ctx_;
            const size_t s_hstr = static_cast<size_t>(max_ctx_);
            int src_lo = std::min(kv_sink_tokens_, seed_n - 1);
            int src_span = std::max(1, seed_n - src_lo);
            for (int l = 0; l < num_layers_; ++l) {
                for (int kh = 0; kh < num_kv_heads_; ++kh) {
                    size_t cbase = static_cast<size_t>(l) * c_lstr + static_cast<size_t>(kh) * c_hstr;
                    size_t sbase = static_cast<size_t>(l) * s_lstr + static_cast<size_t>(kh) * s_hstr;
                    for (int p = seed_n; p < target_len; ++p) {
                        int src_p = src_lo + ((p - seed_n) % src_span);
                        std::memcpy(k_codes_20_.data() + cbase + static_cast<size_t>(p) * G * 2,
                                    k_codes_20_.data() + cbase + static_cast<size_t>(src_p) * G * 2, G * 2);
                        std::memcpy(v_codes_20_.data() + cbase + static_cast<size_t>(p) * G * 2,
                                    v_codes_20_.data() + cbase + static_cast<size_t>(src_p) * G * 2, G * 2);
                        k_scales_20_[sbase + p] = k_scales_20_[sbase + src_p];
                        v_scales_20_[sbase + p] = v_scales_20_[sbase + src_p];
                    }
                }
            }
        }
    }
    cur_pos_ = target_len;
}

}  // namespace slm
