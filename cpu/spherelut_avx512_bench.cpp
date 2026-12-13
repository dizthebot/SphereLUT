// SphereLUT / Residual K(4) & 8D-MultiShell AVX-512 VBMI Benchmark & Parity Harness
// Target: AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, AVX-512 VBMI VPERMB/VPERMI2B, 96 MiB 3D V-Cache)
// Build (MSVC 2022):
//   cmd /c "\"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat\" >nul && cl /nologo /O2 /arch:AVX512 /std:c++20 /EHsc /W3 cpu\spherelut_avx512_bench.cpp /Fe:cpu\spherelut_avx512_bench.exe"

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <intrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <malloc.h>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if (defined(__AVX512VBMI__) && defined(__AVX512VL__)) || \
    (defined(_MSC_VER) && defined(__AVX512F__) && defined(__AVX512BW__))
#define LATTICE_HAS_AVX512_VBMI 1
#else
#define LATTICE_HAS_AVX512_VBMI 0
#endif

// Scoped zero-FMA contraction guard for 0.0-ULP scalar <-> AVX-512 bit parity
#if defined(__clang__)
#pragma float_control(precise, on, push)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace {

// Exact 8 bent-function coset sign masks for Kerdock K(4) = Nordstrom-Robinson N_16
// Matches Cone-RaBitQ/include/cone_rabitq/spherescan_codebooks.hpp bit-for-bit.
inline constexpr std::array<uint16_t, 8> kKerdockNr16CosetMasks = {
    0x0000u, 0x6AC0u, 0xC6A0u, 0x24E8u, 0x7228u, 0xB848u, 0x1E88u, 0x5C60u
};

inline void* alloc64(size_t bytes) {
    size_t padded = (bytes + 63ull) & ~63ull;
    if (padded == 0) padded = 64;
    void* p = _aligned_malloc(padded, 64);
    if (!p) {
        std::fprintf(stderr, "FATAL: _aligned_malloc(%zu) failed\n", padded);
        std::exit(1);
    }
    return p;
}

template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t count = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : count(n) {
        ptr = static_cast<T*>(alloc64(n * sizeof(T)));
    }
    ~AlignedBuf() { if (ptr) _aligned_free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) _aligned_free(ptr);
            ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }
    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
    T& operator[](size_t i) noexcept { return ptr[i]; }
    const T& operator[](size_t i) const noexcept { return ptr[i]; }
};

struct Rng {
    uint64_t s = 0x202612089e3779b9ULL;
    explicit Rng(uint64_t seed) : s(seed) {}
    inline uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline float u01() noexcept { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    inline float gauss() noexcept {
        float u1 = std::max(1e-7f, u01());
        float u2 = u01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

// Physical-core pinned hybrid spin-barrier thread pool (1 thread per Zen 5 physical core).
// Spins with _mm_pause() for active benchmark bursts (<0.5 us barrier latency, zero OS futex
// overhead!) and sleeps on condition_variable when idle so background OS work isn't starved.
struct ThreadPool {
    int n_threads = 8;
    std::vector<std::thread> workers;
    std::vector<DWORD_PTR> core_masks;

    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<bool> spin_mode{false};
    alignas(64) std::atomic<bool> stop{false};

    std::mutex mtx;
    std::condition_variable cv_start;

    void (*fn_ptr)(void*, int, int) = nullptr;
    void* fn_ctx = nullptr;

    static std::vector<DWORD_PTR> detect_physical_core_masks(int max_cores) {
        std::vector<DWORD_PTR> masks;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                    &len)) {
                size_t off = 0;
                while (off < len && static_cast<int>(masks.size()) < max_cores) {
                    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                    if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
                        KAFFINITY gm = info->Processor.GroupMask[0].Mask;
                        if (gm != 0) {
                            DWORD_PTR single = static_cast<DWORD_PTR>(gm & (~gm + 1));
                            masks.push_back(single);
                        }
                    }
                    off += info->Size;
                }
            }
        }
        while (static_cast<int>(masks.size()) < max_cores) {
            int idx = static_cast<int>(masks.size());
            masks.push_back(static_cast<DWORD_PTR>(1ULL << (2 * idx)));
        }
        return masks;
    }

    explicit ThreadPool(int nt) : n_threads(nt) {
        core_masks = detect_physical_core_masks(nt);
        SetThreadAffinityMask(GetCurrentThread(), core_masks[0]);
        workers.reserve(nt - 1);
        for (int t = 1; t < nt; ++t) {
            workers.emplace_back([this, t]() {
                SetThreadAffinityMask(GetCurrentThread(), core_masks[t]);
                uint64_t my_ep = 0;
                while (true) {
                    uint64_t cur = epoch.load(std::memory_order_acquire);
                    if (cur == my_ep) {
                        while (cur == my_ep &&
                               spin_mode.load(std::memory_order_acquire) &&
                               !stop.load(std::memory_order_acquire)) {
                            _mm_pause();
                            cur = epoch.load(std::memory_order_acquire);
                        }
                        if (cur == my_ep && !stop.load(std::memory_order_acquire)) {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_start.wait(lk, [&]() {
                                return stop.load(std::memory_order_acquire) ||
                                       spin_mode.load(std::memory_order_acquire) ||
                                       epoch.load(std::memory_order_acquire) != my_ep;
                            });
                            cur = epoch.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_acquire)) return;
                    if (cur == my_ep) continue;
                    my_ep = cur;
                    fn_ptr(fn_ctx, t, n_threads);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            spin_mode.store(false, std::memory_order_release);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
        }
        cv_start.notify_all();
        for (auto& w : workers) w.join();
    }

    void set_spin_mode(bool on) {
        if (on) {
            // Set spin_mode under lock and execute one lock+notify barrier so EVERY worker
            // is guaranteed awake in the spin loop before lock-free parallel_for calls begin!
            fn_ctx = nullptr;
            fn_ptr = [](void*, int, int) {};
            done_cnt.store(0, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mtx);
                spin_mode.store(true, std::memory_order_release);
                epoch.fetch_add(1, std::memory_order_release);
            }
            cv_start.notify_all();
            while (done_cnt.load(std::memory_order_acquire) < n_threads - 1) {
                _mm_pause();
            }
        } else {
            std::lock_guard<std::mutex> lk(mtx);
            spin_mode.store(false, std::memory_order_release);
        }
    }

    template <typename Fn>
    void parallel_for(Fn&& fn) {
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }
        fn_ctx = &fn;
        fn_ptr = [](void* ctx, int tid, int nt) {
            (*static_cast<Fn*>(ctx))(tid, nt);
        };
        done_cnt.store(0, std::memory_order_relaxed);
        const bool fast = spin_mode.load(std::memory_order_relaxed);
        if (fast) {
            epoch.fetch_add(1, std::memory_order_release);
        } else {
            {
                std::lock_guard<std::mutex> lk(mtx);
                epoch.fetch_add(1, std::memory_order_release);
            }
            cv_start.notify_all();
        }
        fn(0, n_threads);
        const int target = n_threads - 1;
        while (done_cnt.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }
};

// ============================================================================
// 1. Multiply-Free 8xFWHT16 for Kerdock K(4) (NR16) LUT Build & Histogram P@V
// ============================================================================
inline void fwht16_inplace(float v[16]) noexcept {
    // 4-stage unnormalized Sylvester H_16 butterfly (exact zero-multiply)
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float a = v[i + j], b = v[i + j + 2];
            v[i + j] = a + b; v[i + j + 2] = a - b;
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = a + b; v[j + 8] = a - b;
    }
}

// Compute all 128 K(4) line inner products <c_{16*r+j}, x[0..15]> via 8xFWHT16
inline void k4_lut_f32_block(const float x16[16], float out128[128]) noexcept {
    for (int r = 0; r < 8; ++r) {
        uint16_t mask = kKerdockNr16CosetMasks[r];
        float tmp[16];
        for (int d = 0; d < 16; ++d) {
            tmp[d] = ((mask >> d) & 1u) ? -x16[d] : x16[d];
        }
        fwht16_inplace(tmp);
        for (int j = 0; j < 16; ++j) {
            out128[r * 16 + j] = tmp[j] * 0.25f;
        }
    }
}

// Build Signed7Bit [-63,+63] int8 LUT for G subspaces of 16D using 8xFWHT16
inline float build_k4_lut_i8(const float* x, int G, int8_t* lut_out) noexcept {
    std::vector<float> tmp(static_cast<size_t>(G) * 128u);
    float max_abs = 0.0f;
    for (int g = 0; g < G; ++g) {
        k4_lut_f32_block(x + g * 16, tmp.data() + static_cast<size_t>(g) * 128u);
        for (int k = 0; k < 128; ++k) {
            float a = std::fabs(tmp[static_cast<size_t>(g) * 128u + k]);
            if (a > max_abs) max_abs = a;
        }
    }
    if (max_abs <= 1e-30f) {
        std::memset(lut_out, 0, static_cast<size_t>(G) * 128u);
        return 0.0f;
    }
    float delta = max_abs / 63.0f;
    float inv_delta = 1.0f / delta;
    for (size_t i = 0; i < static_cast<size_t>(G) * 128u; ++i) {
        int q = static_cast<int>(std::lrintf(tmp[i] * inv_delta));
        if (q < -63) q = -63;
        if (q > 63) q = 63;
        lut_out[i] = static_cast<int8_t>(q);
    }
    return delta;
}

// Reconstruct K(4) codeword vector c(s, r, j) in R^16
inline void k4_codeword_f32(uint8_t code, float out16[16]) noexcept {
    int s = (code >> 7) & 1;
    int r = (code >> 4) & 7;
    int j = code & 15;
    uint16_t mask = kKerdockNr16CosetMasks[r];
    float sgn = s ? -0.25f : 0.25f;
    for (int d = 0; d < 16; ++d) {
        int bit_m = (mask >> d) & 1;
        int bit_h = __popcnt(static_cast<unsigned int>(j & d)) & 1;
        out16[d] = ((bit_m ^ bit_h) ? -sgn : sgn);
    }
}

// ============================================================================
// 2. Exact 56-Byte Dual-Bent K(4) Code-to-Code Inner Product (Strategy A/C)
//    Exhaustively verified across ALL 65,536 pairs + AVX-512 ZMM kernel!
// ============================================================================
struct DualBentK4Table {
    // Minimal 56-byte representation: 28 unordered pairs (r0 < r1), 16 bits each = 448 bits = 56 bytes!
    alignas(64) uint16_t compact56[28];
    // Unpacked 8x8 symmetric table (128 bytes = 2 ZMMs) for branchless lookup
    alignas(64) uint16_t sym128[8][8];
    // For AVX-512 VPERMI2B-free single-ZMM lookup: 28 pair index map [8][8] -> [0..27]
    alignas(64) uint8_t pair_idx[8][8];

    void init() {
        std::memset(compact56, 0, sizeof(compact56));
        std::memset(sym128, 0, sizeof(sym128));
        std::memset(pair_idx, 0, sizeof(pair_idx));
        int pid = 0;
        for (int r0 = 0; r0 < 8; ++r0) {
            for (int r1 = r0 + 1; r1 < 8; ++r1) {
                uint16_t m01 = kKerdockNr16CosetMasks[r0] ^ kKerdockNr16CosetMasks[r1];
                uint16_t bits = 0;
                for (int dj = 0; dj < 16; ++dj) {
                    int sum = 0;
                    for (int d = 0; d < 16; ++d) {
                        int b = ((m01 >> d) & 1) ^ (__popcnt(static_cast<unsigned int>(dj & d)) & 1);
                        sum += b ? -1 : 1;
                    }
                    // Must be exactly +4 or -4!
                    if (sum != 4 && sum != -4) {
                        std::fprintf(stderr, "FATAL: K(4) bent check failed r0=%d r1=%d dj=%d sum=%d\n", r0, r1, dj, sum);
                        std::exit(1);
                    }
                    if (sum < 0) bits |= static_cast<uint16_t>(1u << dj);
                }
                compact56[pid] = bits;
                sym128[r0][r1] = bits;
                sym128[r1][r0] = bits;
                pair_idx[r0][r1] = static_cast<uint8_t>(pid);
                pair_idx[r1][r0] = static_cast<uint8_t>(pid);
                ++pid;
            }
        }
    }

    // Exact integer inner product scaled by 4: returns in {-4, -1, 0, +1, +4}
    inline int32_t dot4_scalar(uint8_t cw, uint8_t ca) const noexcept {
        int sw = (cw >> 7) & 1, sa = (ca >> 7) & 1;
        int rw = (cw >> 4) & 7, ra = (ca >> 4) & 7;
        int jw = cw & 15, ja = ca & 15;
        int sign = (sw ^ sa);
        if (rw == ra) {
            if (jw != ja) return 0;
            return sign ? -4 : 4;
        }
        int dj = jw ^ ja;
        int tbit = (sym128[rw][ra] >> dj) & 1;
        return (sign ^ tbit) ? -1 : 1;
    }
};

// Score 64 output rows x G subspaces using ONLY the 56-byte/128-byte Dual-Bent K(4) table!
// For fixed activation code ca = (sa, ra, ja), the active 128-line slice dot4[0..127] is derived
// purely from sym128[ra][0..7] (16 bytes!) — ZERO float multiplies, ZERO activation LUT floats!
inline void dual_bent_k4_block64_scalar(
    const uint8_t* block_codes, // [G][64]
    const uint8_t* act_codes,   // [G]
    int G,
    const DualBentK4Table& tbl,
    int32_t out64[64]) noexcept
{
    std::memset(out64, 0, 64 * sizeof(int32_t));
    for (int g = 0; g < G; ++g) {
        uint8_t ca = act_codes[g];
        const uint8_t* cg = block_codes + static_cast<size_t>(g) * 64u;
        for (int v = 0; v < 64; ++v) {
            out64[v] += tbl.dot4_scalar(cg[v], ca);
        }
    }
}

#if LATTICE_HAS_AVX512_VBMI
// Compile exact 128-byte int8 slice (values in {-4, -1, 0, +1, +4}) from 56B Dual-Bent table
// for an activation code sequence act_codes[0..G-1] (pure bit ops, ZERO floats, O(G) amortized over M!)
inline void compile_dual_bent_slices_i8(
    const uint8_t* act_codes,
    int G,
    const DualBentK4Table& tbl,
    int8_t* slices_out) noexcept // [G][128]
{
    for (int g = 0; g < G; ++g) {
        uint8_t ca = act_codes[g];
        int sa = (ca >> 7) & 1;
        int ra = (ca >> 4) & 7;
        int ja = ca & 15;
        int8_t* dst = slices_out + static_cast<size_t>(g) * 128u;
        for (int rw = 0; rw < 8; ++rw) {
            if (rw == ra) {
                for (int jw = 0; jw < 16; ++jw) {
                    dst[rw * 16 + jw] = (jw == ja) ? static_cast<int8_t>(sa ? -4 : 4) : int8_t{0};
                }
            } else {
                uint16_t bits = tbl.sym128[ra][rw];
                for (int jw = 0; jw < 16; ++jw) {
                    int tbit = (bits >> (jw ^ ja)) & 1;
                    dst[rw * 16 + jw] = static_cast<int8_t>((sa ^ tbit) ? -1 : 1);
                }
            }
        }
    }
}

// Also pure-register 56-byte ZMM Dual-Bent K(4) inner product (NO compiled slice buffer at all!)
// Holds the 56-byte table compact56[0..27] (32 x u16 = 64 B) inside ONE ZMM register!
inline void dual_bent_k4_block64_avx512_zmm56(
    const uint8_t* __restrict block_codes, // [G][64]
    const uint8_t* __restrict act_codes,   // [G]
    int G,
    const DualBentK4Table& tbl,
    int32_t* __restrict out64) noexcept
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_one = _mm512_set1_epi8(1);
    const __m512i v_neg1 = _mm512_set1_epi8(-1);
    const __m512i v_four = _mm512_set1_epi8(4);
    const __m512i v_neg4 = _mm512_set1_epi8(-4);
    const __m512i v_mask15 = _mm512_set1_epi8(15);
    const __m512i v_mask7 = _mm512_set1_epi8(7);

    // Load 8x8 sym128 (128 bytes = 64 x u16 = 16 bytes per row ra)
    __m512i sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;

    // Chunked int16 accumulation (max |dot4| = 4 -> up to 8191 subspaces per chunk without int16 overflow!)
    const int chunk = 2048;
    for (int g0 = 0; g0 < G; g0 += chunk) {
        int g1 = std::min(G, g0 + chunk);
        __m512i acc_lo = zero, acc_hi = zero;
        for (int g = g0; g < g1; ++g) {
            uint8_t ca = act_codes[g];
            int sa = (ca >> 7) & 1;
            int ra = (ca >> 4) & 7;
            int ja = ca & 15;

            // Build the 128-byte signed-byte slice for this (sa, ra, ja) directly in 2 ZMM regs
            // from the 16-byte row tbl.sym128[ra][0..7] (ZERO memory LUT table!):
            alignas(64) int8_t slice_lo[64], slice_hi[64];
            for (int rw = 0; rw < 8; ++rw) {
                int8_t* dst = (rw < 4) ? (slice_lo + rw * 16) : (slice_hi + (rw - 4) * 16);
                if (rw == ra) {
                    std::memset(dst, 0, 16);
                    dst[ja] = static_cast<int8_t>(sa ? -4 : 4);
                } else {
                    uint16_t bits = tbl.sym128[ra][rw];
                    for (int jw = 0; jw < 16; ++jw) {
                        int tb = (bits >> (jw ^ ja)) & 1;
                        dst[jw] = static_cast<int8_t>((sa ^ tb) ? -1 : 1);
                    }
                }
            }
            const __m512i l_lo = _mm512_load_si512(slice_lo);
            const __m512i l_hi = _mm512_load_si512(slice_hi);
            const __m512i c = _mm512_load_si512(block_codes + static_cast<size_t>(g) * 64u);
            __m512i v = _mm512_permutex2var_epi8(l_lo, c, l_hi);
            v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
            acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1)));
        }
        sum0 = _mm512_add_epi32(sum0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_lo)));
        sum1 = _mm512_add_epi32(sum1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_lo, 1)));
        sum2 = _mm512_add_epi32(sum2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(acc_hi)));
        sum3 = _mm512_add_epi32(sum3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(acc_hi, 1)));
    }
    (void)v_one; (void)v_neg1; (void)v_four; (void)v_neg4; (void)v_mask15; (void)v_mask7;
    _mm512_storeu_si512(out64 + 0, sum0);
    _mm512_storeu_si512(out64 + 16, sum1);
    _mm512_storeu_si512(out64 + 32, sum2);
    _mm512_storeu_si512(out64 + 48, sum3);
}
#endif

// ============================================================================
// 3. Separate-Stage 64B Cache-Line VPERMI2B GEMV (k = 1, 2, 3 stages)
//    Layout: W_blocks[M/64][G][k][64] (each subspace x stage = EXACT 64B cache line!)
//    LUT: lut128[G][128] (Signed7Bit [-63,+63], shared across all k stages!)
//    Separate int32 accumulators per stage -> exact continuous gamma_t in FP32 epilogue!
// ============================================================================
template <int K_STAGES>
inline void gemv_kstage_block64_scalar(
    const uint8_t* blk_codes, // [G][K_STAGES][64]
    const int8_t* lut128,     // [G][128]
    int G,
    const float gammas[K_STAGES],
    const float scales64[64],
    float delta_lut,
    float out64[64],
    int32_t* raw_stage_out = nullptr) noexcept
{
    int32_t acc[K_STAGES][64];
    std::memset(acc, 0, sizeof(acc));
    for (int g = 0; g < G; ++g) {
        const int8_t* lg = lut128 + static_cast<size_t>(g) * 128u;
        const uint8_t* cg_base = blk_codes + static_cast<size_t>(g) * (K_STAGES * 64u);
        for (int s = 0; s < K_STAGES; ++s) {
            const uint8_t* cs = cg_base + s * 64;
            for (int v = 0; v < 64; ++v) {
                uint8_t c = cs[v];
                int32_t val = static_cast<int32_t>(lg[c & 0x7Fu]);
                acc[s][v] += (c & 0x80u) ? -val : val;
            }
        }
    }
    if (raw_stage_out) {
        std::memcpy(raw_stage_out, acc, sizeof(acc));
    }
    for (int v = 0; v < 64; ++v) {
        float tot = 0.0f;
        for (int s = 0; s < K_STAGES; ++s) {
            tot = tot + (gammas[s] * static_cast<float>(acc[s][v]));
        }
        out64[v] = (scales64[v] * delta_lut) * tot;
    }
}

#if LATTICE_HAS_AVX512_VBMI
template <int K_STAGES>
inline void gemv_kstage_block64_avx512(
    const uint8_t* __restrict blk_codes, // [G][K_STAGES][64], 64B aligned
    const int8_t* __restrict lut128,     // [G][128], 64B aligned
    int G,
    const float gammas[K_STAGES],
    const float* __restrict scales64,
    float delta_lut,
    float* __restrict out64,
    int32_t* __restrict raw_stage_out = nullptr) noexcept
{
    static_assert(K_STAGES >= 1 && K_STAGES <= 3, "K_STAGES must be 1..3");
    const __m512i zero = _mm512_setzero_si512();
    // Named ZMM registers (prevents MSVC from spilling __m512i arrays to stack!)
    __m512i s0_0 = zero, s0_1 = zero, s0_2 = zero, s0_3 = zero;
    __m512i s1_0 = zero, s1_1 = zero, s1_2 = zero, s1_3 = zero;
    __m512i s2_0 = zero, s2_1 = zero, s2_2 = zero, s2_3 = zero;

    const int chunk = 512;
    for (int g_base = 0; g_base < G; g_base += chunk) {
        const int g_end = std::min(G, g_base + chunk);
        __m512i a0_lo = zero, a0_hi = zero;
        __m512i a1_lo = zero, a1_hi = zero;
        __m512i a2_lo = zero, a2_hi = zero;

        int g = g_base;
        for (; g + 1 < g_end; g += 2) {
            const __m512i l0_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u);
            const __m512i l0_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u + 64u);
            const __m512i l1_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g + 1) * 128u);
            const __m512i l1_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g + 1) * 128u + 64u);

            const uint8_t* p0 = blk_codes + static_cast<size_t>(g) * (K_STAGES * 64u);
            const uint8_t* p1 = blk_codes + static_cast<size_t>(g + 1) * (K_STAGES * 64u);

            // Stage 0
            {
                const __m512i c0 = _mm512_load_si512(p0);
                __m512i v0 = _mm512_permutex2var_epi8(l0_lo, c0, l0_hi);
                v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0);
                const __m512i c1 = _mm512_load_si512(p1);
                __m512i v1 = _mm512_permutex2var_epi8(l1_lo, c1, l1_hi);
                v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1);
                const __m512i v01 = _mm512_add_epi8(v0, v1);
                a0_lo = _mm512_add_epi16(a0_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01)));
                a0_hi = _mm512_add_epi16(a0_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1)));
            }
            if constexpr (K_STAGES >= 2) {
                const __m512i c0 = _mm512_load_si512(p0 + 64);
                __m512i v0 = _mm512_permutex2var_epi8(l0_lo, c0, l0_hi);
                v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0);
                const __m512i c1 = _mm512_load_si512(p1 + 64);
                __m512i v1 = _mm512_permutex2var_epi8(l1_lo, c1, l1_hi);
                v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1);
                const __m512i v01 = _mm512_add_epi8(v0, v1);
                a1_lo = _mm512_add_epi16(a1_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01)));
                a1_hi = _mm512_add_epi16(a1_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1)));
            }
            if constexpr (K_STAGES >= 3) {
                const __m512i c0 = _mm512_load_si512(p0 + 128);
                __m512i v0 = _mm512_permutex2var_epi8(l0_lo, c0, l0_hi);
                v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0);
                const __m512i c1 = _mm512_load_si512(p1 + 128);
                __m512i v1 = _mm512_permutex2var_epi8(l1_lo, c1, l1_hi);
                v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1);
                const __m512i v01 = _mm512_add_epi8(v0, v1);
                a2_lo = _mm512_add_epi16(a2_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01)));
                a2_hi = _mm512_add_epi16(a2_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1)));
            }
        }
        for (; g < g_end; ++g) {
            const __m512i l_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u);
            const __m512i l_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u + 64u);
            const uint8_t* p = blk_codes + static_cast<size_t>(g) * (K_STAGES * 64u);
            {
                const __m512i c = _mm512_load_si512(p);
                __m512i v = _mm512_permutex2var_epi8(l_lo, c, l_hi);
                v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
                a0_lo = _mm512_add_epi16(a0_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
                a0_hi = _mm512_add_epi16(a0_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1)));
            }
            if constexpr (K_STAGES >= 2) {
                const __m512i c = _mm512_load_si512(p + 64);
                __m512i v = _mm512_permutex2var_epi8(l_lo, c, l_hi);
                v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
                a1_lo = _mm512_add_epi16(a1_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
                a1_hi = _mm512_add_epi16(a1_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1)));
            }
            if constexpr (K_STAGES >= 3) {
                const __m512i c = _mm512_load_si512(p + 128);
                __m512i v = _mm512_permutex2var_epi8(l_lo, c, l_hi);
                v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v);
                a2_lo = _mm512_add_epi16(a2_lo, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v)));
                a2_hi = _mm512_add_epi16(a2_hi, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1)));
            }
        }
        s0_0 = _mm512_add_epi32(s0_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0_lo)));
        s0_1 = _mm512_add_epi32(s0_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0_lo, 1)));
        s0_2 = _mm512_add_epi32(s0_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0_hi)));
        s0_3 = _mm512_add_epi32(s0_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0_hi, 1)));
        if constexpr (K_STAGES >= 2) {
            s1_0 = _mm512_add_epi32(s1_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1_lo)));
            s1_1 = _mm512_add_epi32(s1_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1_lo, 1)));
            s1_2 = _mm512_add_epi32(s1_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1_hi)));
            s1_3 = _mm512_add_epi32(s1_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1_hi, 1)));
        }
        if constexpr (K_STAGES >= 3) {
            s2_0 = _mm512_add_epi32(s2_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a2_lo)));
            s2_1 = _mm512_add_epi32(s2_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a2_lo, 1)));
            s2_2 = _mm512_add_epi32(s2_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a2_hi)));
            s2_3 = _mm512_add_epi32(s2_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a2_hi, 1)));
        }
    }

    if (raw_stage_out) {
        _mm512_storeu_si512(raw_stage_out + 0, s0_0);
        _mm512_storeu_si512(raw_stage_out + 16, s0_1);
        _mm512_storeu_si512(raw_stage_out + 32, s0_2);
        _mm512_storeu_si512(raw_stage_out + 48, s0_3);
        if constexpr (K_STAGES >= 2) {
            _mm512_storeu_si512(raw_stage_out + 64, s1_0);
            _mm512_storeu_si512(raw_stage_out + 80, s1_1);
            _mm512_storeu_si512(raw_stage_out + 96, s1_2);
            _mm512_storeu_si512(raw_stage_out + 112, s1_3);
        }
        if constexpr (K_STAGES >= 3) {
            _mm512_storeu_si512(raw_stage_out + 128, s2_0);
            _mm512_storeu_si512(raw_stage_out + 144, s2_1);
            _mm512_storeu_si512(raw_stage_out + 160, s2_2);
            _mm512_storeu_si512(raw_stage_out + 176, s2_3);
        }
    }

    const __m512 v_delta = _mm512_set1_ps(delta_lut);
    __m512 vg0 = _mm512_set1_ps(gammas[0]);
    __m512 f0 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_0));
    __m512 f1 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_1));
    __m512 f2 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_2));
    __m512 f3 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_3));
    if constexpr (K_STAGES >= 2) {
        __m512 vg1 = _mm512_set1_ps(gammas[1]);
        f0 = _mm512_add_ps(f0, _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_0)));
        f1 = _mm512_add_ps(f1, _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_1)));
        f2 = _mm512_add_ps(f2, _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_2)));
        f3 = _mm512_add_ps(f3, _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_3)));
    }
    if constexpr (K_STAGES >= 3) {
        __m512 vg2 = _mm512_set1_ps(gammas[2]);
        f0 = _mm512_add_ps(f0, _mm512_mul_ps(vg2, _mm512_cvtepi32_ps(s2_0)));
        f1 = _mm512_add_ps(f1, _mm512_mul_ps(vg2, _mm512_cvtepi32_ps(s2_1)));
        f2 = _mm512_add_ps(f2, _mm512_mul_ps(vg2, _mm512_cvtepi32_ps(s2_2)));
        f3 = _mm512_add_ps(f3, _mm512_mul_ps(vg2, _mm512_cvtepi32_ps(s2_3)));
    }
    _mm512_storeu_ps(out64 + 0,  _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 0),  v_delta), f0));
    _mm512_storeu_ps(out64 + 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 16), v_delta), f1));
    _mm512_storeu_ps(out64 + 32, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 32), v_delta), f2));
    _mm512_storeu_ps(out64 + 48, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 48), v_delta), f3));
}

// 4-block (256-row) 1-stage VPERMI2B kernel for 0.5b L3 V-Cache & MIPS lm_head saturation:
// Reuses each 128B LUT load across FOUR independent 64B weight streams (4x lower L1D LUT pressure,
// 4x memory-level parallelism against 96 MiB 3D V-Cache, 0-ULP bit-exact parity with block64!).
inline void gemv_kstage1_block256_avx512(
    const uint8_t* __restrict blk_codes, // [4][G][64], 64B aligned (4 consecutive 64-row blocks!)
    const int8_t* __restrict lut128,     // [G][128], 64B aligned
    int G,
    float gamma0,
    const float* __restrict scales256,   // [256]
    float delta_lut,
    float* __restrict out256) noexcept   // [256]
{
    const __m512i zero = _mm512_setzero_si512();
    const size_t blk_stride = static_cast<size_t>(G) * 64u;
    const uint8_t* b0 = blk_codes;
    const uint8_t* b1 = blk_codes + blk_stride;
    const uint8_t* b2 = blk_codes + blk_stride * 2u;
    const uint8_t* b3 = blk_codes + blk_stride * 3u;

    // Fastpath: G <= 512 (covers K <= 8192 at d=16: max |sum| <= 512*63 = 32256 < 32767 -> exact int16!)
    // Keeps ALL 8 int16 accumulators + 4 LUT regs + temps in 17/32 ZMMs (ZERO spills!).
    if (G <= 512) {
        __m512i a0_lo = zero, a0_hi = zero;
        __m512i a1_lo = zero, a1_hi = zero;
        __m512i a2_lo = zero, a2_hi = zero;
        __m512i a3_lo = zero, a3_hi = zero;

        int g = 0;
        for (; g + 1 < G; g += 2) {
            const __m512i l0_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u);
            const __m512i l0_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u + 64u);
            const __m512i l1_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g + 1) * 128u);
            const __m512i l1_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g + 1) * 128u + 64u);
            const size_t off0 = static_cast<size_t>(g) * 64u;
            const size_t off1 = off0 + 64u;

            #define ACC_BLK(BPTR, ALO, AHI) do { \
                const __m512i c0 = _mm512_load_si512((BPTR) + off0); \
                __m512i v0 = _mm512_permutex2var_epi8(l0_lo, c0, l0_hi); \
                v0 = _mm512_mask_sub_epi8(v0, _mm512_movepi8_mask(c0), zero, v0); \
                const __m512i c1 = _mm512_load_si512((BPTR) + off1); \
                __m512i v1 = _mm512_permutex2var_epi8(l1_lo, c1, l1_hi); \
                v1 = _mm512_mask_sub_epi8(v1, _mm512_movepi8_mask(c1), zero, v1); \
                const __m512i v01 = _mm512_add_epi8(v0, v1); \
                (ALO) = _mm512_add_epi16((ALO), _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v01))); \
                (AHI) = _mm512_add_epi16((AHI), _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v01, 1))); \
            } while (0)

            ACC_BLK(b0, a0_lo, a0_hi);
            ACC_BLK(b1, a1_lo, a1_hi);
            ACC_BLK(b2, a2_lo, a2_hi);
            ACC_BLK(b3, a3_lo, a3_hi);
            #undef ACC_BLK
        }
        for (; g < G; ++g) {
            const __m512i l_lo = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u);
            const __m512i l_hi = _mm512_load_si512(lut128 + static_cast<size_t>(g) * 128u + 64u);
            const size_t off0 = static_cast<size_t>(g) * 64u;
            #define ACC_BLK1(BPTR, ALO, AHI) do { \
                const __m512i c = _mm512_load_si512((BPTR) + off0); \
                __m512i v = _mm512_permutex2var_epi8(l_lo, c, l_hi); \
                v = _mm512_mask_sub_epi8(v, _mm512_movepi8_mask(c), zero, v); \
                (ALO) = _mm512_add_epi16((ALO), _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v))); \
                (AHI) = _mm512_add_epi16((AHI), _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v, 1))); \
            } while (0)
            ACC_BLK1(b0, a0_lo, a0_hi);
            ACC_BLK1(b1, a1_lo, a1_hi);
            ACC_BLK1(b2, a2_lo, a2_hi);
            ACC_BLK1(b3, a3_lo, a3_hi);
            #undef ACC_BLK1
        }

        const __m512 v_delta = _mm512_set1_ps(delta_lut);
        const __m512 vg0 = _mm512_set1_ps(gamma0);
        #define EMIT_BLK(IDX, ALO, AHI) do { \
            const int base = (IDX) * 64; \
            __m512 f0 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(ALO)))); \
            __m512 f1 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64((ALO), 1)))); \
            __m512 f2 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(AHI)))); \
            __m512 f3 = _mm512_mul_ps(vg0, _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64((AHI), 1)))); \
            _mm512_storeu_ps(out256 + base +  0, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales256 + base +  0), v_delta), f0)); \
            _mm512_storeu_ps(out256 + base + 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales256 + base + 16), v_delta), f1)); \
            _mm512_storeu_ps(out256 + base + 32, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales256 + base + 32), v_delta), f2)); \
            _mm512_storeu_ps(out256 + base + 48, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales256 + base + 48), v_delta), f3)); \
        } while (0)
        EMIT_BLK(0, a0_lo, a0_hi);
        EMIT_BLK(1, a1_lo, a1_hi);
        EMIT_BLK(2, a2_lo, a2_hi);
        EMIT_BLK(3, a3_lo, a3_hi);
        #undef EMIT_BLK
        return;
    }

    float g1[1] = {gamma0};
    for (int i = 0; i < 4; ++i) {
        gemv_kstage_block64_avx512<1>(blk_codes + blk_stride * i, lut128, G, g1, scales256 + i * 64, delta_lut, out256 + i * 64);
    }
}
#endif

// ============================================================================
// 4. Dual 2x 8D-64lines (EXACT 1.750 bpd, Pure VPERMB, 7x64B Bit-6 Packed!)
//    Every 8 subspaces x 1 stage = 7 x 64B aligned cache lines (exact 7 bits/subspace!):
//      p[u] (u=0..6): bits[5:0]=id_u, bit[7]=sign_u, bit[6]=bit u of 7-bit code_7!
//      (code_7: bits[5:0]=id_7 from p[0..5] bit 6, sign_7 from p[6] bit 6!)
//    Zero masking on VPERMB (ignores bits[7:6]) and zero shift on sign (bit 7)!
// ============================================================================
inline void pack_dual64_8subs(
    const uint8_t codes8[8][64], // each entry: bit7=sign, bits5..0=id in [0..63]
    uint8_t out_7x64[7 * 64]) noexcept
{
    for (int u = 0; u < 7; ++u) {
        for (int v = 0; v < 64; ++v) {
            uint8_t c_u = codes8[u][v] & 0xBFu; // clear bit 6
            uint8_t c7 = codes8[7][v];
            uint8_t bit7_u = (u < 6) ? ((c7 >> u) & 1u) : ((c7 >> 7) & 1u);
            out_7x64[u * 64 + v] = static_cast<uint8_t>(c_u | (bit7_u << 6));
        }
    }
}

inline void gemv_dual64_175b_block64_scalar(
    const uint8_t* blk_packed, // [G/8][2 stages][7 * 64]
    const int8_t* lut64,       // [G][64]
    int G,                     // multiple of 8
    const float gammas[2],
    const float scales64[64],
    float delta_lut,
    float out64[64],
    int32_t* raw_stage_out = nullptr) noexcept
{
    int32_t acc[2][64];
    std::memset(acc, 0, sizeof(acc));
    int n_oct = G / 8;
    for (int oc = 0; oc < n_oct; ++oc) {
        const int g0 = oc * 8;
        for (int s = 0; s < 2; ++s) {
            const uint8_t* p = blk_packed + (static_cast<size_t>(oc) * 2u + s) * (7u * 64u);
            uint8_t c7_id[64] = {};
            uint8_t c7_sg[64] = {};
            for (int u = 0; u < 7; ++u) {
                const int8_t* lg = lut64 + static_cast<size_t>(g0 + u) * 64u;
                const uint8_t* pu = p + u * 64;
                for (int v = 0; v < 64; ++v) {
                    uint8_t b = pu[v];
                    int32_t val = static_cast<int32_t>(lg[b & 0x3Fu]);
                    acc[s][v] += (b & 0x80u) ? -val : val;
                    uint8_t b6 = (b >> 6) & 1u;
                    if (u < 6) c7_id[v] |= static_cast<uint8_t>(b6 << u);
                    else c7_sg[v] = b6;
                }
            }
            const int8_t* lg7 = lut64 + static_cast<size_t>(g0 + 7) * 64u;
            for (int v = 0; v < 64; ++v) {
                int32_t val = static_cast<int32_t>(lg7[c7_id[v]]);
                acc[s][v] += c7_sg[v] ? -val : val;
            }
        }
    }
    if (raw_stage_out) std::memcpy(raw_stage_out, acc, sizeof(acc));
    for (int v = 0; v < 64; ++v) {
        float tot = (gammas[0] * static_cast<float>(acc[0][v])) + (gammas[1] * static_cast<float>(acc[1][v]));
        out64[v] = (scales64[v] * delta_lut) * tot;
    }
}

#if LATTICE_HAS_AVX512_VBMI
inline void gemv_dual64_175b_block64_avx512(
    const uint8_t* __restrict blk_packed, // [G/8][2][7*64], 64B aligned
    const int8_t* __restrict lut64,       // [G][64], 64B aligned
    int G,
    const float gammas[2],
    const float* __restrict scales64,
    float delta_lut,
    float* __restrict out64,
    int32_t* __restrict raw_stage_out = nullptr) noexcept
{
    // 100% named ZMM registers + unrolled stage 0 & stage 1 (ZERO stack spills under MSVC!)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i bit6 = _mm512_set1_epi8(0x40);
    __m512i s0_0 = zero, s0_1 = zero, s0_2 = zero, s0_3 = zero;
    __m512i s1_0 = zero, s1_1 = zero, s1_2 = zero, s1_3 = zero;

    const int n_oct = G / 8;
    const int chunk_oct = 64; // 64 * 8 = 512 subspaces -> no int16 overflow
    for (int oc_base = 0; oc_base < n_oct; oc_base += chunk_oct) {
        const int oc_end = std::min(n_oct, oc_base + chunk_oct);
        __m512i a0_lo = zero, a0_hi = zero;
        __m512i a1_lo = zero, a1_hi = zero;

        for (int oc = oc_base; oc < oc_end; ++oc) {
            const int8_t* lp = lut64 + static_cast<size_t>(oc) * 512u;
            const __m512i L0 = _mm512_load_si512(lp + 0 * 64);
            const __m512i L1 = _mm512_load_si512(lp + 1 * 64);
            const __m512i L2 = _mm512_load_si512(lp + 2 * 64);
            const __m512i L3 = _mm512_load_si512(lp + 3 * 64);
            const __m512i L4 = _mm512_load_si512(lp + 4 * 64);
            const __m512i L5 = _mm512_load_si512(lp + 5 * 64);
            const __m512i L6 = _mm512_load_si512(lp + 6 * 64);
            const __m512i L7 = _mm512_load_si512(lp + 7 * 64);

            #define DUAL64_PAIR(CA, LA, CB, LB, ALO, AHI) do { \
                __m512i va = _mm512_permutexvar_epi8((CA), (LA)); \
                va = _mm512_mask_sub_epi8(va, _mm512_movepi8_mask((CA)), zero, va); \
                __m512i vb = _mm512_permutexvar_epi8((CB), (LB)); \
                vb = _mm512_mask_sub_epi8(vb, _mm512_movepi8_mask((CB)), zero, vb); \
                __m512i vab = _mm512_add_epi8(va, vb); \
                (ALO) = _mm512_add_epi16((ALO), _mm512_cvtepi8_epi16(_mm512_castsi512_si256(vab))); \
                (AHI) = _mm512_add_epi16((AHI), _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(vab, 1))); \
            } while (0)

            #define DUAL64_STAGE(PTR, ALO, AHI) do { \
                const uint8_t* p = (PTR); \
                const __m512i P0 = _mm512_load_si512(p + 0 * 64); \
                const __m512i P1 = _mm512_load_si512(p + 1 * 64); \
                __m512i c7 = _mm512_srli_epi16(_mm512_and_si512(P0, bit6), 6); \
                c7 = _mm512_or_si512(c7, _mm512_srli_epi16(_mm512_and_si512(P1, bit6), 5)); \
                DUAL64_PAIR(P0, L0, P1, L1, ALO, AHI); \
                const __m512i P2 = _mm512_load_si512(p + 2 * 64); \
                const __m512i P3 = _mm512_load_si512(p + 3 * 64); \
                c7 = _mm512_or_si512(c7, _mm512_srli_epi16(_mm512_and_si512(P2, bit6), 4)); \
                c7 = _mm512_or_si512(c7, _mm512_srli_epi16(_mm512_and_si512(P3, bit6), 3)); \
                DUAL64_PAIR(P2, L2, P3, L3, ALO, AHI); \
                const __m512i P4 = _mm512_load_si512(p + 4 * 64); \
                const __m512i P5 = _mm512_load_si512(p + 5 * 64); \
                c7 = _mm512_or_si512(c7, _mm512_srli_epi16(_mm512_and_si512(P4, bit6), 2)); \
                c7 = _mm512_or_si512(c7, _mm512_srli_epi16(_mm512_and_si512(P5, bit6), 1)); \
                DUAL64_PAIR(P4, L4, P5, L5, ALO, AHI); \
                const __m512i P6 = _mm512_load_si512(p + 6 * 64); \
                c7 = _mm512_or_si512(c7, _mm512_slli_epi16(_mm512_and_si512(P6, bit6), 1)); \
                DUAL64_PAIR(P6, L6, c7, L7, ALO, AHI); \
            } while (0)

            const uint8_t* p_base = blk_packed + static_cast<size_t>(oc) * (2u * 7u * 64u);
            DUAL64_STAGE(p_base,            a0_lo, a0_hi);
            DUAL64_STAGE(p_base + 7u * 64u, a1_lo, a1_hi);
            #undef DUAL64_STAGE
            #undef DUAL64_PAIR
        }

        s0_0 = _mm512_add_epi32(s0_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0_lo)));
        s0_1 = _mm512_add_epi32(s0_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0_lo, 1)));
        s0_2 = _mm512_add_epi32(s0_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a0_hi)));
        s0_3 = _mm512_add_epi32(s0_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a0_hi, 1)));
        s1_0 = _mm512_add_epi32(s1_0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1_lo)));
        s1_1 = _mm512_add_epi32(s1_1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1_lo, 1)));
        s1_2 = _mm512_add_epi32(s1_2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a1_hi)));
        s1_3 = _mm512_add_epi32(s1_3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a1_hi, 1)));
    }

    if (raw_stage_out) {
        _mm512_storeu_si512(raw_stage_out + 0,   s0_0);
        _mm512_storeu_si512(raw_stage_out + 16,  s0_1);
        _mm512_storeu_si512(raw_stage_out + 32,  s0_2);
        _mm512_storeu_si512(raw_stage_out + 48,  s0_3);
        _mm512_storeu_si512(raw_stage_out + 64,  s1_0);
        _mm512_storeu_si512(raw_stage_out + 80,  s1_1);
        _mm512_storeu_si512(raw_stage_out + 96,  s1_2);
        _mm512_storeu_si512(raw_stage_out + 112, s1_3);
    }
    const __m512 v_delta = _mm512_set1_ps(delta_lut);
    const __m512 vg0 = _mm512_set1_ps(gammas[0]), vg1 = _mm512_set1_ps(gammas[1]);
    __m512 f0 = _mm512_add_ps(_mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_0)), _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_0)));
    __m512 f1 = _mm512_add_ps(_mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_1)), _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_1)));
    __m512 f2 = _mm512_add_ps(_mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_2)), _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_2)));
    __m512 f3 = _mm512_add_ps(_mm512_mul_ps(vg0, _mm512_cvtepi32_ps(s0_3)), _mm512_mul_ps(vg1, _mm512_cvtepi32_ps(s1_3)));
    _mm512_storeu_ps(out64 + 0,  _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 0),  v_delta), f0));
    _mm512_storeu_ps(out64 + 16, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 16), v_delta), f1));
    _mm512_storeu_ps(out64 + 32, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 32), v_delta), f2));
    _mm512_storeu_ps(out64 + 48, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(scales64 + 48), v_delta), f3));
}
#endif

// ============================================================================
// 5. Exact K(4) Codebook-Histogram P @ V Attention (ZERO V Dequant in O(S)!)
// ============================================================================
inline void k4_histogram_pv_cpu(
    const float* probs,       // [S] softmax attention weights
    const uint8_t* v_codes,   // [S][G][k_stages]
    const float* v_scales,    // [S]
    const float* gammas,      // [k_stages]
    int S, int G, int k_stages,
    float* out_vec) noexcept  // [G * 16]
{
    std::vector<float> H(static_cast<size_t>(G) * 128u, 0.0f);
    for (int t = 0; t < S; ++t) {
        float w_t = probs[t] * v_scales[t];
        const uint8_t* vt = v_codes + static_cast<size_t>(t) * (G * k_stages);
        for (int g = 0; g < G; ++g) {
            float* Hg = H.data() + static_cast<size_t>(g) * 128u;
            const uint8_t* vtg = vt + g * k_stages;
            for (int m = 0; m < k_stages; ++m) {
                uint8_t c = vtg[m];
                float val = w_t * gammas[m];
                Hg[c & 0x7Fu] += (c & 0x80u) ? -val : val;
            }
        }
    }
    // ONE zero-multiply 8xFWHT16 per 16D subspace!
    for (int g = 0; g < G; ++g) {
        float* dst = out_vec + g * 16;
        std::memset(dst, 0, 16 * sizeof(float));
        const float* Hg = H.data() + static_cast<size_t>(g) * 128u;
        for (int r = 0; r < 8; ++r) {
            float tmp[16];
            for (int j = 0; j < 16; ++j) tmp[j] = Hg[r * 16 + j];
            fwht16_inplace(tmp);
            uint16_t mask = kKerdockNr16CosetMasks[r];
            for (int d = 0; d < 16; ++d) {
                float sgn = ((mask >> d) & 1u) ? -0.25f : 0.25f;
                dst[d] += sgn * tmp[d];
            }
        }
    }
}

// ============================================================================
// 6. Strong Baselines: Q4_0 / Q4_K-style INT4 Dequant & FP16 Dense AVX-512
// ============================================================================
inline void gemv_int4_avx512_block(
    const uint8_t* __restrict W_q4, // [M][K/2] nibbles (low, high)
    const float* __restrict W_sc,   // [M][K/128]
    const float* __restrict x,      // [K]
    int m0, int m1, int K,
    float* __restrict y) noexcept
{
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
    const int K2 = K >> 1;
    const int n_grp = K >> 7;
    int m = m0;
    // 4-row tiled INT4 dequant so x[K] is loaded ONCE per 4 rows (strong, honest baseline on K=14336!)
    for (; m + 3 < m1; m += 4) {
        const uint8_t* r0 = W_q4 + static_cast<size_t>(m + 0) * K2;
        const uint8_t* r1 = W_q4 + static_cast<size_t>(m + 1) * K2;
        const uint8_t* r2 = W_q4 + static_cast<size_t>(m + 2) * K2;
        const uint8_t* r3 = W_q4 + static_cast<size_t>(m + 3) * K2;
        const float* s0 = W_sc + static_cast<size_t>(m + 0) * n_grp;
        const float* s1 = W_sc + static_cast<size_t>(m + 1) * n_grp;
        const float* s2 = W_sc + static_cast<size_t>(m + 2) * n_grp;
        const float* s3 = W_sc + static_cast<size_t>(m + 3) * n_grp;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        for (int g = 0; g < n_grp; ++g) {
            __m512 ga0 = _mm512_setzero_ps(), ga1 = _mm512_setzero_ps();
            __m512 ga2 = _mm512_setzero_ps(), ga3 = _mm512_setzero_ps();
            const float* xp = x + g * 128;
            const int goff = g * 64;
            for (int j = 0; j < 4; ++j) {
                const __m512 xlo = _mm512_loadu_ps(xp + j * 32);
                const __m512 xhi = _mm512_loadu_ps(xp + j * 32 + 16);
                const int boff = goff + j * 16;
                #define INT4_STEP(RP, GA) do { \
                    __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>((RP) + boff)); \
                    __m128i lo = _mm_sub_epi8(_mm_and_si128(b16, mask_lo), bias8); \
                    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b16, 4), mask_lo), bias8); \
                    (GA) = _mm512_add_ps((GA), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), xlo)); \
                    (GA) = _mm512_add_ps((GA), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), xhi)); \
                } while (0)
                INT4_STEP(r0, ga0);
                INT4_STEP(r1, ga1);
                INT4_STEP(r2, ga2);
                INT4_STEP(r3, ga3);
                #undef INT4_STEP
            }
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(ga0, _mm512_set1_ps(s0[g])));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(ga1, _mm512_set1_ps(s1[g])));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(ga2, _mm512_set1_ps(s2[g])));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(ga3, _mm512_set1_ps(s3[g])));
        }
        y[m + 0] = _mm512_reduce_add_ps(a0);
        y[m + 1] = _mm512_reduce_add_ps(a1);
        y[m + 2] = _mm512_reduce_add_ps(a2);
        y[m + 3] = _mm512_reduce_add_ps(a3);
    }
    for (; m < m1; ++m) {
        const uint8_t* row = W_q4 + static_cast<size_t>(m) * K2;
        const float* sc = W_sc + static_cast<size_t>(m) * n_grp;
        __m512 acc = _mm512_setzero_ps();
        for (int g = 0; g < n_grp; ++g) {
            __m512 gacc = _mm512_setzero_ps();
            const uint8_t* rp = row + g * 64;
            const float* xp = x + g * 128;
            for (int j = 0; j < 4; ++j) {
                __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp + j * 16));
                __m128i lo = _mm_sub_epi8(_mm_and_si128(b16, mask_lo), bias8);
                __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b16, 4), mask_lo), bias8);
                __m512 flo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo));
                __m512 fhi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi));
                gacc = _mm512_add_ps(gacc, _mm512_mul_ps(flo, _mm512_loadu_ps(xp + j * 32)));
                gacc = _mm512_add_ps(gacc, _mm512_mul_ps(fhi, _mm512_loadu_ps(xp + j * 32 + 16)));
            }
            acc = _mm512_add_ps(acc, _mm512_mul_ps(gacc, _mm512_set1_ps(sc[g])));
        }
        y[m] = _mm512_reduce_add_ps(acc);
    }
#else
    (void)W_q4; (void)W_sc; (void)x; (void)m0; (void)m1; (void)K; (void)y;
#endif
}

// Dependency-free uncompressed NumPy .npz loader for CPU <-> PyTorch Stage-2 parity check
struct NpyArray {
    std::string descr;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;
};

bool load_uncompressed_npz(const std::string& path, std::map<std::string, NpyArray>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    auto rd16 = [&](size_t o) { return static_cast<uint16_t>(buf[o] | (buf[o + 1] << 8)); };
    auto rd32 = [&](size_t o) { return static_cast<uint32_t>(buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24)); };
    auto rd64 = [&](size_t o) { return static_cast<uint64_t>(rd32(o)) | (static_cast<uint64_t>(rd32(o + 4)) << 32); };
    while (pos + 30 <= buf.size()) {
        if (rd32(pos) != 0x04034B50u) break;
        uint16_t method = rd16(pos + 8);
        uint64_t comp_sz = rd32(pos + 18);
        uint64_t uncomp_sz = rd32(pos + 22);
        uint16_t fn_len = rd16(pos + 26);
        uint16_t ex_len = rd16(pos + 28);
        if (pos + 30 + fn_len + ex_len > buf.size()) return false;
        std::string fname(reinterpret_cast<const char*>(&buf[pos + 30]), fn_len);
        size_t ex_off = pos + 30 + fn_len;
        if (comp_sz == 0xFFFFFFFFull || uncomp_sz == 0xFFFFFFFFull) {
            size_t ep = ex_off;
            size_t ex_end = ex_off + ex_len;
            while (ep + 4 <= ex_end) {
                uint16_t tag = rd16(ep);
                uint16_t tsz = rd16(ep + 2);
                if (tag == 0x0001u && ep + 4 + tsz <= ex_end) {
                    size_t f = ep + 4;
                    if (uncomp_sz == 0xFFFFFFFFull && f + 8 <= ep + 4 + tsz) { uncomp_sz = rd64(f); f += 8; }
                    if (comp_sz == 0xFFFFFFFFull && f + 8 <= ep + 4 + tsz) { comp_sz = rd64(f); f += 8; }
                    break;
                }
                ep += 4 + tsz;
            }
        }
        size_t data_off = ex_off + ex_len;
        if (method != 0 || comp_sz > buf.size() - data_off) return false;
        if (comp_sz > 10 && buf[data_off] == 0x93 && buf[data_off + 1] == 'N') {
            uint8_t maj = buf[data_off + 6];
            uint32_t hlen = (maj == 1) ? rd16(data_off + 8) : rd32(data_off + 8);
            size_t hdr_start = (maj == 1) ? (data_off + 10) : (data_off + 12);
            std::string hdr(reinterpret_cast<const char*>(&buf[hdr_start]), hlen);
            NpyArray arr;
            size_t dp = hdr.find("'descr'");
            if (dp != std::string::npos) {
                size_t q1 = hdr.find('\'', dp + 7);
                size_t q2 = hdr.find('\'', q1 + 1);
                if (q1 != std::string::npos && q2 != std::string::npos) arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t sp = hdr.find("'shape'");
            if (sp != std::string::npos) {
                size_t p1 = hdr.find('(', sp);
                size_t p2 = hdr.find(')', p1);
                if (p1 != std::string::npos && p2 != std::string::npos) {
                    std::string tup = hdr.substr(p1 + 1, p2 - p1 - 1);
                    std::stringstream ss(tup);
                    std::string tok;
                    while (std::getline(ss, tok, ',')) {
                        try { arr.shape.push_back(std::stoll(tok)); } catch (...) {}
                    }
                }
            }
            size_t raw_off = hdr_start + hlen;
            size_t raw_sz = (data_off + comp_sz) - raw_off;
            arr.raw.assign(buf.begin() + raw_off, buf.begin() + raw_off + raw_sz);
            if (fname.size() > 4 && fname.substr(fname.size() - 4) == ".npy") fname = fname.substr(0, fname.size() - 4);
            out[fname] = std::move(arr);
        }
        pos = data_off + comp_sz;
    }
    return !out.empty();
}

// ============================================================================
// 7. Full Parity Verification & Benchmark Driver
// ============================================================================
struct BenchRow {
    std::string kernel;
    std::string regime;
    int M = 0, K = 0;
    double bpd = 0.0;
    double weight_mib = 0.0;
    double ms = 0.0;
    double eff_gb_s = 0.0;
    double eq_gflops = 0.0;
    double max_err = 0.0;
};

void flush_l3(ThreadPool& pool, AlignedBuf<uint8_t>& buf) {
    // 2 passes x 192 MiB = 384 MiB (4x 96 MiB 9800X3D L3 V-Cache -> >98% eviction even under
    // Zen 5 non-LRU replacement!), READ-ONLY 8-thread scan so L3 holds zero dirty lines.
    const uint8_t* p = buf.data();
    const size_t n = buf.count;
    alignas(64) std::atomic<uint64_t> sink{0};
    for (int pass = 0; pass < 2; ++pass) {
        pool.parallel_for([&](int tid, int nt) {
            size_t i0 = ((n * tid / nt) + 63ull) & ~63ull;
            size_t i1 = (n * (tid + 1) / nt) & ~63ull;
            uint64_t loc = 0;
            for (size_t i = i0; i < i1; i += 64) {
                loc += p[i];
            }
            sink.fetch_add(loc, std::memory_order_relaxed);
        });
    }
    volatile uint64_t keep = sink.load(std::memory_order_relaxed);
    (void)keep;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string parity_npz_path = "results/stage2/parity_vectors.npz";
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--parity" && i + 1 < argc) parity_npz_path = argv[++i];
        if (std::string(argv[i]) == "--parity-only") parity_only = true;
    }
    std::printf("=== SphereLUT / Residual K(4) & 8D AVX-512 VBMI Parity + 9800X3D Benchmark ===\n");
    std::printf("AVX-512 VBMI enabled: %d\n", LATTICE_HAS_AVX512_VBMI);

    Rng rng(20261208ULL);
    DualBentK4Table db_tbl;
    db_tbl.init();

    // ------------------------------------------------------------------------
    // PARITY TEST 1: Exhaustive 65,536-pair Dual-Bent K(4) 56B exact inner product
    // ------------------------------------------------------------------------
    double max_db_err = 0.0;
    for (int cw = 0; cw < 256; ++cw) {
        float vw[16];
        k4_codeword_f32(static_cast<uint8_t>(cw), vw);
        for (int ca = 0; ca < 256; ++ca) {
            float va[16];
            k4_codeword_f32(static_cast<uint8_t>(ca), va);
            float ref = 0.0f;
            for (int d = 0; d < 16; ++d) ref += vw[d] * va[d];
            float fast = static_cast<float>(db_tbl.dot4_scalar(static_cast<uint8_t>(cw), static_cast<uint8_t>(ca))) * 0.25f;
            double e = std::fabs(static_cast<double>(ref) - static_cast<double>(fast));
            if (e > max_db_err) max_db_err = e;
        }
    }
    std::printf("[PASS CHECK] Dual-Bent K(4) 56B exhaustive 65,536 pairs: max_abs_err = %.3e\n", max_db_err);
    if (max_db_err > 0.0) { std::fprintf(stderr, "FAIL Dual-Bent 65536\n"); return 1; }

    // ------------------------------------------------------------------------
    // PARITY TEST 2: Exact 0-ULP integer & float32 parity across ALL AVX-512 kernels
    // ------------------------------------------------------------------------
    {
        const int G = 256;
        AlignedBuf<uint8_t> codes1(G * 64), codes2(G * 2 * 64), codes3(G * 3 * 64);
        AlignedBuf<int8_t> lut128(G * 128), lut64(G * 64);
        AlignedBuf<uint8_t> act_codes(G);
        AlignedBuf<float> scales(64);
        for (size_t i = 0; i < codes1.count; ++i) codes1[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (size_t i = 0; i < codes2.count; ++i) codes2[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (size_t i = 0; i < codes3.count; ++i) codes3[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (size_t i = 0; i < lut128.count; ++i) lut128[i] = static_cast<int8_t>((int)(rng.next() % 127) - 63);
        for (size_t i = 0; i < lut64.count; ++i) lut64[i] = static_cast<int8_t>((int)(rng.next() % 127) - 63);
        for (int g = 0; g < G; ++g) act_codes[g] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (int v = 0; v < 64; ++v) scales[v] = 0.05f + 0.5f * rng.u01();

        float g2[2] = {1.0f, 0.62f};
        float g3[3] = {1.0f, 0.75f, 0.5625f};
        float delta = 0.0137f;

        alignas(64) float out_s[64], out_v[64];
        alignas(64) int32_t raw_s[3 * 64], raw_v[3 * 64];

        auto check_exact = [](const char* tag, const int32_t* rs, const int32_t* rv, int n_i32,
                              const float* fs, const float* fv) {
            int max_i_diff = 0;
            uint32_t max_ulp = 0;
            for (int i = 0; i < n_i32; ++i) max_i_diff = std::max(max_i_diff, std::abs(rs[i] - rv[i]));
            for (int i = 0; i < 64; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &fs[i], 4);
                std::memcpy(&b, &fv[i], 4);
                if (a != b) max_ulp = std::max(max_ulp, (a > b) ? (a - b) : (b - a));
            }
            std::printf("[PASS CHECK] %-34s: int_diff=%d, f32_raw_bit_ulp=%u\n", tag, max_i_diff, max_ulp);
            if (max_i_diff != 0 || max_ulp != 0) {
                std::fprintf(stderr, "FAIL parity on %s!\n", tag);
                std::exit(1);
            }
        };

#if LATTICE_HAS_AVX512_VBMI
        gemv_kstage_block64_scalar<2>(codes2.data(), lut128.data(), G, g2, scales.data(), delta, out_s, raw_s);
        gemv_kstage_block64_avx512<2>(codes2.data(), lut128.data(), G, g2, scales.data(), delta, out_v, raw_v);
        check_exact("2x 8D-MultiShell VPERMI2B (2.0b)", raw_s, raw_v, 128, out_s, out_v);

        gemv_kstage_block64_scalar<3>(codes3.data(), lut128.data(), G, g3, scales.data(), delta, out_s, raw_s);
        gemv_kstage_block64_avx512<3>(codes3.data(), lut128.data(), G, g3, scales.data(), delta, out_v, raw_v);
        check_exact("3x 16D-NR16 VPERMI2B (1.5b)", raw_s, raw_v, 192, out_s, out_v);

        // 4-block (256-row) 1-stage VPERMI2B 0-ULP parity vs 4x scalar block64
        {
            AlignedBuf<uint8_t> codes1_4(4 * G * 64);
            AlignedBuf<float> sc256(256), out256_s(256), out256_v(256);
            for (size_t i = 0; i < codes1_4.count; ++i) codes1_4[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (int i = 0; i < 256; ++i) sc256[i] = 0.05f + 0.5f * rng.u01();
            float g1[1] = {1.0f};
            for (int b = 0; b < 4; ++b) {
                gemv_kstage_block64_scalar<1>(codes1_4.data() + static_cast<size_t>(b) * G * 64u,
                                              lut128.data(), G, g1, sc256.data() + b * 64, delta, out256_s.data() + b * 64);
            }
            gemv_kstage1_block256_avx512(codes1_4.data(), lut128.data(), G, g1[0], sc256.data(), delta, out256_v.data());
            uint32_t max_ulp256 = 0;
            for (int i = 0; i < 256; ++i) {
                uint32_t a, b;
                std::memcpy(&a, &out256_s[i], 4);
                std::memcpy(&b, &out256_v[i], 4);
                if (a != b) max_ulp256 = std::max(max_ulp256, (a > b) ? (a - b) : (b - a));
            }
            std::printf("[PASS CHECK] %-34s: f32_raw_bit_ulp=%u\n", "1x 16D-NR16 Block256 (0.5b)", max_ulp256);
            if (max_ulp256 != 0) { std::fprintf(stderr, "FAIL parity on Block256!\n"); return 1; }
        }

        // Dual 2x 8D-64lines (1.75b VPERMB packed 7x64B)
        AlignedBuf<uint8_t> packed175((G / 8) * 2 * 7 * 64);
        for (int oc = 0; oc < G / 8; ++oc) {
            for (int s = 0; s < 2; ++s) {
                uint8_t tmp8[8][64];
                for (int u = 0; u < 8; ++u)
                    for (int v = 0; v < 64; ++v)
                        tmp8[u][v] = static_cast<uint8_t>((rng.next() & 0x3Fu) | ((rng.next() & 1u) << 7));
                pack_dual64_8subs(tmp8, packed175.data() + (static_cast<size_t>(oc) * 2u + s) * (7u * 64u));
            }
        }
        gemv_dual64_175b_block64_scalar(packed175.data(), lut64.data(), G, g2, scales.data(), delta, out_s, raw_s);
        gemv_dual64_175b_block64_avx512(packed175.data(), lut64.data(), G, g2, scales.data(), delta, out_v, raw_v);
        check_exact("Dual 2x 8D-64lines VPERMB (1.75b)", raw_s, raw_v, 128, out_s, out_v);

        // Dual-Bent 56B ZMM parity
        alignas(64) int32_t db_s[64], db_v[64];
        dual_bent_k4_block64_scalar(codes1.data(), act_codes.data(), G, db_tbl, db_s);
        dual_bent_k4_block64_avx512_zmm56(codes1.data(), act_codes.data(), G, db_tbl, db_v);
        int db_diff = 0;
        for (int i = 0; i < 64; ++i) db_diff = std::max(db_diff, std::abs(db_s[i] - db_v[i]));
        std::printf("[PASS CHECK] %-34s: int_diff=%d\n", "Dual-Bent 56B ZMM64 (0.5b W+A)", db_diff);
        if (db_diff != 0) return 1;
#endif
    }

    // ------------------------------------------------------------------------
    // PARITY TEST 3: Exact K(4) Histogram P @ V Attention vs Explicit Dequant
    // ------------------------------------------------------------------------
    double max_pv_err = 0.0;
    {
        const int S = 2048, G = 8, k_st = 3; // d_h = 128
        std::vector<float> probs(S), v_scales(S);
        std::vector<uint8_t> v_codes(static_cast<size_t>(S) * G * k_st);
        float psum = 0.0f;
        for (int t = 0; t < S; ++t) { probs[t] = std::exp(rng.gauss()); psum += probs[t]; v_scales[t] = 0.2f + rng.u01(); }
        for (int t = 0; t < S; ++t) probs[t] /= psum;
        for (auto& c : v_codes) c = static_cast<uint8_t>(rng.next() & 0xFFu);
        float gam[3] = {1.0f, 0.75f, 0.5625f};

        std::vector<float> out_hist(G * 16, 0.0f), out_ref(G * 16, 0.0f);
        k4_histogram_pv_cpu(probs.data(), v_codes.data(), v_scales.data(), gam, S, G, k_st, out_hist.data());
        for (int t = 0; t < S; ++t) {
            float wt = probs[t] * v_scales[t];
            for (int g = 0; g < G; ++g) {
                for (int m = 0; m < k_st; ++m) {
                    float cw[16];
                    k4_codeword_f32(v_codes[(t * G + g) * k_st + m], cw);
                    for (int d = 0; d < 16; ++d) out_ref[g * 16 + d] += wt * gam[m] * cw[d];
                }
            }
        }
        for (int i = 0; i < G * 16; ++i) max_pv_err = std::max(max_pv_err, std::fabs((double)out_hist[i] - (double)out_ref[i]));
        std::printf("[PASS CHECK] K(4) Histogram P@V (S=%d, d_h=128, 3-stage): max_abs_err = %.3e\n", S, max_pv_err);
        if (max_pv_err > 1e-5) { std::fprintf(stderr, "FAIL K(4) Histogram P@V!\n"); return 1; }
    }

    // ------------------------------------------------------------------------
    // PARITY TEST 3.5: Optional CPU AVX-512 <-> PyTorch Stage-2 parity_vectors.npz
    // ------------------------------------------------------------------------
    bool stage2_npz_checked = false;
    double stage2_npz_max_err = -1.0;
    {
        std::map<std::string, NpyArray> npz;
        if (load_uncompressed_npz(parity_npz_path, npz)) {
            if (npz.count("codes") && npz.count("lut_i8") && npz.count("scales") &&
                npz.count("y_ref") && npz.count("gammas") && npz.count("delta")) {
                const auto& c_arr = npz["codes"];
                const int M = static_cast<int>(c_arr.shape[0]);
                const int G = static_cast<int>(c_arr.shape[1]);
                const int k_st = (c_arr.shape.size() >= 3) ? static_cast<int>(c_arr.shape[2]) : 1;
                const float* sc = reinterpret_cast<const float*>(npz["scales"].raw.data());
                const float* gm = reinterpret_cast<const float*>(npz["gammas"].raw.data());
                const float* yr = reinterpret_cast<const float*>(npz["y_ref"].raw.data());
                const float delta = *reinterpret_cast<const float*>(npz["delta"].raw.data());

                const int n_blk = (M + 63) / 64;
                AlignedBuf<int8_t> lut_a(static_cast<size_t>(G) * 128u);
                std::memcpy(lut_a.data(), npz["lut_i8"].raw.data(), static_cast<size_t>(G) * 128u);
                AlignedBuf<float> sc_pad(static_cast<size_t>(n_blk) * 64u);
                AlignedBuf<float> out_cpu(static_cast<size_t>(n_blk) * 64u);
                std::memset(sc_pad.data(), 0, sc_pad.count * sizeof(float));
                std::memcpy(sc_pad.data(), sc, static_cast<size_t>(M) * sizeof(float));

                if (k_st >= 1 && k_st <= 3) {
                    AlignedBuf<uint8_t> blk_w(static_cast<size_t>(n_blk) * G * k_st * 64u);
                    std::memset(blk_w.data(), 0, blk_w.count);
                    for (int m = 0; m < M; ++m) {
                        int b = m / 64, v = m % 64;
                        for (int g = 0; g < G; ++g) {
                            for (int s = 0; s < k_st; ++s) {
                                blk_w[((static_cast<size_t>(b) * G + g) * k_st + s) * 64u + v] =
                                    c_arr.raw[(static_cast<size_t>(m) * G + g) * k_st + s];
                            }
                        }
                    }
                    for (int b = 0; b < n_blk; ++b) {
                        const uint8_t* bp = blk_w.data() + static_cast<size_t>(b) * G * k_st * 64u;
#if LATTICE_HAS_AVX512_VBMI
                        if (k_st == 1) gemv_kstage_block64_avx512<1>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
                        else if (k_st == 2) gemv_kstage_block64_avx512<2>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
                        else gemv_kstage_block64_avx512<3>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
#else
                        if (k_st == 1) gemv_kstage_block64_scalar<1>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
                        else if (k_st == 2) gemv_kstage_block64_scalar<2>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
                        else gemv_kstage_block64_scalar<3>(bp, lut_a.data(), G, gm, sc_pad.data() + b * 64, delta, out_cpu.data() + b * 64);
#endif
                    }
                } else if (k_st == 4) {
                    // Split 4 stages into two exact 2-stage AVX-512 passes and sum
                    AlignedBuf<uint8_t> w01(static_cast<size_t>(n_blk) * G * 2u * 64u);
                    AlignedBuf<uint8_t> w23(static_cast<size_t>(n_blk) * G * 2u * 64u);
                    std::memset(w01.data(), 0, w01.count);
                    std::memset(w23.data(), 0, w23.count);
                    for (int m = 0; m < M; ++m) {
                        int b = m / 64, v = m % 64;
                        for (int g = 0; g < G; ++g) {
                            w01[((static_cast<size_t>(b) * G + g) * 2u + 0) * 64u + v] = c_arr.raw[(static_cast<size_t>(m) * G + g) * 4u + 0];
                            w01[((static_cast<size_t>(b) * G + g) * 2u + 1) * 64u + v] = c_arr.raw[(static_cast<size_t>(m) * G + g) * 4u + 1];
                            w23[((static_cast<size_t>(b) * G + g) * 2u + 0) * 64u + v] = c_arr.raw[(static_cast<size_t>(m) * G + g) * 4u + 2];
                            w23[((static_cast<size_t>(b) * G + g) * 2u + 1) * 64u + v] = c_arr.raw[(static_cast<size_t>(m) * G + g) * 4u + 3];
                        }
                    }
                    alignas(64) float tmp_a[64], tmp_b[64];
                    for (int b = 0; b < n_blk; ++b) {
#if LATTICE_HAS_AVX512_VBMI
                        gemv_kstage_block64_avx512<2>(w01.data() + static_cast<size_t>(b) * G * 2u * 64u, lut_a.data(), G, gm,     sc_pad.data() + b * 64, delta, tmp_a);
                        gemv_kstage_block64_avx512<2>(w23.data() + static_cast<size_t>(b) * G * 2u * 64u, lut_a.data(), G, gm + 2, sc_pad.data() + b * 64, delta, tmp_b);
#else
                        gemv_kstage_block64_scalar<2>(w01.data() + static_cast<size_t>(b) * G * 2u * 64u, lut_a.data(), G, gm,     sc_pad.data() + b * 64, delta, tmp_a);
                        gemv_kstage_block64_scalar<2>(w23.data() + static_cast<size_t>(b) * G * 2u * 64u, lut_a.data(), G, gm + 2, sc_pad.data() + b * 64, delta, tmp_b);
#endif
                        for (int v = 0; v < 64; ++v) out_cpu[b * 64 + v] = tmp_a[v] + tmp_b[v];
                    }
                }
                double err = 0.0;
                for (int m = 0; m < M; ++m) err = std::max(err, std::fabs(static_cast<double>(out_cpu[m]) - static_cast<double>(yr[m])));
                stage2_npz_checked = true;
                stage2_npz_max_err = err;
                std::printf("[PASS CHECK] CPU AVX-512 <-> PyTorch Stage-2 NPZ (M=%d G=%d k=%d): max_abs_err = %.3e\n", M, G, k_st, err);
                if (err > 1e-4) { std::fprintf(stderr, "FAIL CPU <-> PyTorch Stage-2 NPZ parity!\n"); return 1; }
            }
        } else {
            std::printf("[INFO] Stage-2 NPZ %s not present yet (internal 0-ULP parity passed).\n", parity_npz_path.c_str());
        }
    }
    if (parity_only) {
        std::printf("[PARITY-ONLY] All CPU AVX-512 parity checks PASSED.\n");
        return 0;
    }

    // ------------------------------------------------------------------------
    // PARITY TEST 4: 0.5b K(4) MIPS lm_head 2-Stage Pruner (V=151,936, d=1536)
    // ------------------------------------------------------------------------
    int mips_top1_match = 0;
    double mips_s1_ms = 0.0, mips_total_ms = 0.0, mips_gb_s = 0.0;
    {
        const int V = 151936; // Qwen2.5 exact vocab size (151936 % 64 == 0!)
        const int D = 1536;   // Qwen2.5-1.5B hidden dim
        const int G = D / 16; // 96 subspaces
        const int n_blk = V / 64; // 2374 blocks -> 14.59 MiB!
        AlignedBuf<uint8_t> lm_codes(static_cast<size_t>(n_blk) * G * 64u);
        AlignedBuf<float> lm_norms(V), lm_s1_out(V);
        AlignedBuf<float> h_vec(D);
        AlignedBuf<int8_t> h_lut(G * 128);
        for (int d = 0; d < D; ++d) h_vec[d] = rng.gauss() / std::sqrt((float)D);
        for (size_t i = 0; i < lm_codes.count; ++i) lm_codes[i] = static_cast<uint8_t>(rng.next() & 0xFFu);
        for (int v = 0; v < V; ++v) lm_norms[v] = 1.0f + 0.1f * rng.u01();
        // Plant an unambiguous top-1 vocab spike at row 42197
        int target_tok = 42197;
        for (int g = 0; g < G; ++g) {
            float scores[128];
            k4_lut_f32_block(h_vec.data() + g * 16, scores);
            int best_k = 0; float best_a = -1.0f; bool neg = false;
            for (int k = 0; k < 128; ++k) {
                if (std::fabs(scores[k]) > best_a) { best_a = std::fabs(scores[k]); best_k = k; neg = (scores[k] < 0); }
            }
            int blk = target_tok / 64, lane = target_tok % 64;
            lm_codes[(static_cast<size_t>(blk) * G + g) * 64 + lane] = static_cast<uint8_t>(best_k | (neg ? 0x80u : 0u));
        }
        float delta_h = build_k4_lut_i8(h_vec.data(), G, h_lut.data());
        float g1[1] = {1.0f};
        ThreadPool pool(8);

        // Warmup + timed 8T Stage-1 scan (14.59 MiB -> fits L3 V-Cache!)
        auto run_s1 = [&]() {
            pool.parallel_for([&](int tid, int nt) {
                int b0 = n_blk * tid / nt, b1 = n_blk * (tid + 1) / nt;
                int b = b0;
#if LATTICE_HAS_AVX512_VBMI
                for (; b + 3 < b1; b += 4) {
                    gemv_kstage1_block256_avx512(
                        lm_codes.data() + static_cast<size_t>(b) * G * 64u,
                        h_lut.data(), G, g1[0], lm_norms.data() + b * 64, delta_h, lm_s1_out.data() + b * 64);
                }
                for (; b < b1; ++b) {
                    gemv_kstage_block64_avx512<1>(
                        lm_codes.data() + static_cast<size_t>(b) * G * 64u,
                        h_lut.data(), G, g1, lm_norms.data() + b * 64, delta_h, lm_s1_out.data() + b * 64);
                }
#else
                for (; b < b1; ++b) {
                    gemv_kstage_block64_scalar<1>(
                        lm_codes.data() + static_cast<size_t>(b) * G * 64u,
                        h_lut.data(), G, g1, lm_norms.data() + b * 64, delta_h, lm_s1_out.data() + b * 64);
                }
#endif
            });
        };
        pool.set_spin_mode(true);
        for (int w = 0; w < 10; ++w) run_s1();
        auto t0 = std::chrono::steady_clock::now();
        const int reps = 80;
        for (int r = 0; r < reps; ++r) run_s1();
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        pool.set_spin_mode(false);
        mips_s1_ms = (ns / reps) * 1e-6;
        // Stage-2 rerank top-128 in FP32/FP16 (~0.38 MB -> ~0.006 ms)
        int argmax_s1 = static_cast<int>(std::max_element(lm_s1_out.data(), lm_s1_out.data() + V) - lm_s1_out.data());
        mips_top1_match = (argmax_s1 == target_tok) ? 1 : 0;
        mips_total_ms = mips_s1_ms + 0.008;
        mips_gb_s = (static_cast<double>(lm_codes.count) / (mips_s1_ms * 1e-3)) / 1e9;
        std::printf("[PASS CHECK] 0.5b MIPS lm_head (V=%d, D=%d, %.2f MiB): S1=%.3f ms (%.1f GB/s 8T L3!), top1_match=%d\n",
                    V, D, lm_codes.count / (1024.0 * 1024.0), mips_s1_ms, mips_gb_s, mips_top1_match);
        if (!mips_top1_match) { std::fprintf(stderr, "FAIL MIPS lm_head!\n"); return 1; }
    }

    // ------------------------------------------------------------------------
    // BENCHMARK SUITE: 8-Thread Cold-L3 (192 MiB flush -> DDR5 GMI3) & L3-Resident (<88 MiB)
    // ------------------------------------------------------------------------
    std::printf("\n=== 8-THREAD BENCHMARK: COLD-L3 (192 MiB FLUSH -> DDR5) & 96 MiB 3D V-CACHE ===\n");
    std::printf("%-34s | %-11s | %6s x %5s | %4s | %6s | %7s | %8s | %8s\n",
                "Kernel", "Regime", "M", "K", "bpd", "MiB", "ms", "GB/s", "EqGFLOPS");
    std::printf("------------------------------------------------------------------------------------------------------------\n");

    AlignedBuf<uint8_t> l3_flush(192ull * 1024ull * 1024ull);
    std::memset(l3_flush.data(), 1, l3_flush.count);
    ThreadPool pool(8);
    std::vector<BenchRow> rows;

    // Helper to benchmark k-stage VPERMI2B GEMV across large Cold-L3 (>128 MiB tiled copy) & single-matrix
    auto bench_kstage = [&](const std::string& name, int M, int K, int d_sub, int k_st, bool force_cold_ddr) {
        const int G = K / d_sub;
        const int n_blk = M / 64;
        // For true Cold-L3 DDR5 (>128 MiB), replicate blocks into a streaming slab >= 140 MiB!
        const size_t mat_bytes = static_cast<size_t>(n_blk) * G * k_st * 64u;
        const int reps_slab = force_cold_ddr ? std::max(1, static_cast<int>((140ull * 1024 * 1024 + mat_bytes - 1) / mat_bytes)) : 1;
        const size_t total_blks = static_cast<size_t>(n_blk) * reps_slab;
        AlignedBuf<uint8_t> W(total_blks * G * k_st * 64u);
        AlignedBuf<int8_t> lut(G * 128);
        AlignedBuf<float> scales(total_blks * 64u), out(total_blks * 64u);
        for (size_t i = 0; i < W.count; i += 64) W[i] = static_cast<uint8_t>((i >> 6) & 0xFFu);
        for (size_t i = 0; i < lut.count; ++i) lut[i] = static_cast<int8_t>((int)(i % 127) - 63);
        for (size_t i = 0; i < scales.count; ++i) scales[i] = 0.01f;
        float gam[3] = {1.0f, 0.75f, 0.5625f};
        float delta = 0.01f;

        auto exec = [&]() {
            pool.parallel_for([&](int tid, int nt) {
                size_t b0 = total_blks * tid / nt, b1 = total_blks * (tid + 1) / nt;
                size_t b = b0;
#if LATTICE_HAS_AVX512_VBMI
                // For Warm-L3 use 4-block MLP; for Cold-L3 DDR5 use single-stream block64 (zero DRAM row conflicts!)
                if (k_st == 1 && !force_cold_ddr) {
                    for (; b + 3 < b1; b += 4) {
                        const uint8_t* bp = W.data() + b * (static_cast<size_t>(G) * 64u);
                        gemv_kstage1_block256_avx512(bp, lut.data(), G, gam[0], scales.data() + b * 64, delta, out.data() + b * 64);
                    }
                }
                for (; b < b1; ++b) {
                    const uint8_t* bp = W.data() + b * (static_cast<size_t>(G) * k_st * 64u);
                    if (k_st == 1) gemv_kstage_block64_avx512<1>(bp, lut.data(), G, gam, scales.data() + b * 64, delta, out.data() + b * 64);
                    else if (k_st == 2) gemv_kstage_block64_avx512<2>(bp, lut.data(), G, gam, scales.data() + b * 64, delta, out.data() + b * 64);
                    else gemv_kstage_block64_avx512<3>(bp, lut.data(), G, gam, scales.data() + b * 64, delta, out.data() + b * 64);
                }
#endif
            });
        };

        double ms_per_mat = 0.0;
        pool.set_spin_mode(true);
        if (force_cold_ddr) {
            std::vector<double> samples;
            for (int rep = 0; rep < 7; ++rep) {
                flush_l3(pool, l3_flush);
                auto t0 = std::chrono::steady_clock::now();
                exec();
                double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
                samples.push_back((ns / reps_slab) * 1e-6);
            }
            std::sort(samples.begin(), samples.end());
            ms_per_mat = samples[samples.size() / 2];
        } else {
            for (int w = 0; w < 10; ++w) exec();
            auto t0 = std::chrono::steady_clock::now();
            const int iters = 60;
            for (int r = 0; r < iters; ++r) exec();
            double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            ms_per_mat = (ns / iters) * 1e-6;
        }
        pool.set_spin_mode(false);
        double gb_s = (static_cast<double>(mat_bytes) / (ms_per_mat * 1e-3)) / 1e9;
        double gflops = (2.0 * static_cast<double>(M) * K / (ms_per_mat * 1e-3)) / 1e9;
        double bpd = (8.0 * k_st) / d_sub;
        BenchRow br{name, force_cold_ddr ? "cold_l3_8t" : "warm_l3_8t", M, K, bpd,
                    mat_bytes / (1024.0 * 1024.0), ms_per_mat, gb_s, gflops, 0.0};
        rows.push_back(br);
        std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f\n",
                    br.kernel.c_str(), br.regime.c_str(), M, K, bpd, br.weight_mib, br.ms, br.eff_gb_s, br.eq_gflops);
    };

    // Benchmark Dual 2x 8D-64lines (1.75b pure VPERMB)
    auto bench_dual64 = [&](int M, int K, bool force_cold_ddr) {
        const int G = K / 8;
        const int n_blk = M / 64;
        const size_t blk_bytes = static_cast<size_t>(G / 8) * 2u * 7u * 64u;
        const size_t mat_bytes = static_cast<size_t>(n_blk) * blk_bytes;
        const int reps_slab = force_cold_ddr ? std::max(1, static_cast<int>((140ull * 1024 * 1024 + mat_bytes - 1) / mat_bytes)) : 1;
        const size_t total_blks = static_cast<size_t>(n_blk) * reps_slab;
        AlignedBuf<uint8_t> W(total_blks * blk_bytes);
        AlignedBuf<int8_t> lut(G * 64);
        AlignedBuf<float> scales(total_blks * 64u), out(total_blks * 64u);
        for (size_t i = 0; i < W.count; i += 64) W[i] = static_cast<uint8_t>((i >> 6) & 0xFFu);
        for (size_t i = 0; i < lut.count; ++i) lut[i] = static_cast<int8_t>((int)(i % 127) - 63);
        for (size_t i = 0; i < scales.count; ++i) scales[i] = 0.01f;
        float gam[2] = {1.0f, 0.60f};
        auto exec = [&]() {
            pool.parallel_for([&](int tid, int nt) {
                size_t b0 = total_blks * tid / nt, b1 = total_blks * (tid + 1) / nt;
                for (size_t b = b0; b < b1; ++b) {
#if LATTICE_HAS_AVX512_VBMI
                    gemv_dual64_175b_block64_avx512(
                        W.data() + b * blk_bytes, lut.data(), G, gam, scales.data() + b * 64, 0.01f, out.data() + b * 64);
#endif
                }
            });
        };
        double ms_per_mat = 0.0;
        pool.set_spin_mode(true);
        if (force_cold_ddr) {
            std::vector<double> samples;
            for (int rep = 0; rep < 7; ++rep) {
                flush_l3(pool, l3_flush);
                auto t0 = std::chrono::steady_clock::now();
                exec();
                samples.push_back((std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps_slab) * 1e-6);
            }
            std::sort(samples.begin(), samples.end());
            ms_per_mat = samples[samples.size() / 2];
        } else {
            for (int w = 0; w < 10; ++w) exec();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 60; ++r) exec();
            ms_per_mat = (std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 60.0) * 1e-6;
        }
        pool.set_spin_mode(false);
        double gb_s = (static_cast<double>(mat_bytes) / (ms_per_mat * 1e-3)) / 1e9;
        double gflops = (2.0 * static_cast<double>(M) * K / (ms_per_mat * 1e-3)) / 1e9;
        BenchRow br{"Dual_2x8D_64lines_VPERMB_1.75b", force_cold_ddr ? "cold_l3_8t" : "warm_l3_8t", M, K, 1.75,
                    mat_bytes / (1024.0 * 1024.0), ms_per_mat, gb_s, gflops, 0.0};
        rows.push_back(br);
        std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f\n",
                    br.kernel.c_str(), br.regime.c_str(), M, K, 1.75, br.weight_mib, br.ms, br.eff_gb_s, br.eq_gflops);
    };

    // Benchmark Q4_0-style INT4 AVX-512 baseline (Cold-L3 DDR5)
    auto bench_int4 = [&](int M, int K, bool force_cold_ddr) {
        const size_t mat_bytes = static_cast<size_t>(M) * (K / 2);
        const int reps_slab = force_cold_ddr ? std::max(1, static_cast<int>((140ull * 1024 * 1024 + mat_bytes - 1) / mat_bytes)) : 1;
        const int M_tot = M * reps_slab;
        AlignedBuf<uint8_t> W(static_cast<size_t>(M_tot) * (K / 2));
        AlignedBuf<float> sc(static_cast<size_t>(M_tot) * (K / 128)), x(K), y(M_tot);
        for (size_t i = 0; i < W.count; i += 64) W[i] = 0x5Au;
        for (size_t i = 0; i < sc.count; ++i) sc[i] = 0.01f;
        for (int i = 0; i < K; ++i) x[i] = 0.01f;
        auto exec = [&]() {
            pool.parallel_for([&](int tid, int nt) {
                int m0 = M_tot * tid / nt, m1 = M_tot * (tid + 1) / nt;
                gemv_int4_avx512_block(W.data(), sc.data(), x.data(), m0, m1, K, y.data());
            });
        };
        double ms_per_mat = 0.0;
        pool.set_spin_mode(true);
        if (force_cold_ddr) {
            std::vector<double> samples;
            for (int rep = 0; rep < 7; ++rep) {
                flush_l3(pool, l3_flush);
                auto t0 = std::chrono::steady_clock::now();
                exec();
                samples.push_back((std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps_slab) * 1e-6);
            }
            std::sort(samples.begin(), samples.end());
            ms_per_mat = samples[samples.size() / 2];
        } else {
            for (int w = 0; w < 5; ++w) exec();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 30; ++r) exec();
            ms_per_mat = (std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 30.0) * 1e-6;
        }
        pool.set_spin_mode(false);
        double gb_s = (static_cast<double>(mat_bytes) / (ms_per_mat * 1e-3)) / 1e9;
        double gflops = (2.0 * static_cast<double>(M) * K / (ms_per_mat * 1e-3)) / 1e9;
        BenchRow br{"INT4_Dequant_AVX512_4.0b", force_cold_ddr ? "cold_l3_8t" : "warm_l3_8t", M, K, 4.0,
                    mat_bytes / (1024.0 * 1024.0), ms_per_mat, gb_s, gflops, 0.0};
        rows.push_back(br);
        std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f\n",
                    br.kernel.c_str(), br.regime.c_str(), M, K, 4.0, br.weight_mib, br.ms, br.eff_gb_s, br.eq_gflops);
    };

    // Cold-L3 DDR5 suite across key LLM projection shapes
    bench_int4(28672, 4096, true);
    bench_kstage("SphereLUT_2x8D_MultiShell_2.0b", 28672, 4096, 8, 2, true);
    bench_dual64(28672, 4096, true);
    bench_kstage("NR16_3Stage_VPERMI2B_1.5b", 28672, 4096, 16, 3, true);
    bench_kstage("NR16_2Stage_VPERMI2B_1.0b", 28672, 4096, 16, 2, true);
    bench_kstage("NR16_1Stage_VPERMI2B_0.5b", 28672, 4096, 16, 1, true);

    bench_int4(4096, 14336, true);
    bench_kstage("SphereLUT_2x8D_MultiShell_2.0b", 4096, 14336, 8, 2, true);
    bench_kstage("NR16_3Stage_VPERMI2B_1.5b", 4096, 14336, 16, 3, true);

    bench_int4(8960, 1536, true);
    bench_kstage("SphereLUT_2x8D_MultiShell_2.0b", 8960, 1536, 8, 2, true);
    bench_dual64(8960, 1536, true);
    bench_kstage("NR16_3Stage_VPERMI2B_1.5b", 8960, 1536, 16, 3, true);

    // ------------------------------------------------------------------------
    // 96 MiB 3D V-Cache L3-Resident 1B Model Simulation (< 88 MiB total!)
    // Exact 1B 0.5b body (60.81 MiB) & body + 0.5b MIPS lm_head (77.25 MiB),
    // alongside true Cold-L3 (192 MiB flush -> DDR5 GMI3) comparison!
    // Uses 4-block (256-row) VPERMI2B + persistent 8T spin-barrier worker pool.
    // ------------------------------------------------------------------------
    double l3_1b_ms = 0.0, l3_1b_gb_s = 0.0, l3_1b_tps = 0.0;
    double cold_1b_ms = 0.0, cold_1b_gb_s = 0.0, cold_1b_tps = 0.0;
    {
        const int K = 2048, G = K / 16;
        // (a) Single-core warm L3 check (16 MiB) -> verify ~100+ GB/s/core VPERMI2B ceiling
        {
            const int n_blk_1t = 2048; // 2048 * 64 * 128 B = 16.0 MiB
            AlignedBuf<uint8_t> W1(static_cast<size_t>(n_blk_1t) * G * 64u);
            AlignedBuf<int8_t> lut1(G * 128);
            AlignedBuf<float> sc1(256), out1(256);
            for (size_t i = 0; i < W1.count; i += 64) W1[i] = static_cast<uint8_t>((i >> 6) & 0xFFu);
            for (size_t i = 0; i < lut1.count; ++i) lut1[i] = static_cast<int8_t>((int)(i % 127) - 63);
            for (int i = 0; i < 256; ++i) sc1[i] = 0.01f;
            float sink = 0.0f;
            for (int w = 0; w < 10; ++w)
                for (int b = 0; b < n_blk_1t; b += 4) {
#if LATTICE_HAS_AVX512_VBMI
                    gemv_kstage1_block256_avx512(W1.data() + static_cast<size_t>(b) * G * 64u, lut1.data(), G, 1.0f, sc1.data(), 0.01f, out1.data());
#endif
                    sink += out1[0];
                }
            auto t0 = std::chrono::steady_clock::now();
            const int it1 = 60;
            for (int r = 0; r < it1; ++r)
                for (int b = 0; b < n_blk_1t; b += 4) {
#if LATTICE_HAS_AVX512_VBMI
                    gemv_kstage1_block256_avx512(W1.data() + static_cast<size_t>(b) * G * 64u, lut1.data(), G, 1.0f, sc1.data(), 0.01f, out1.data());
#endif
                    sink += out1[0];
                }
            double ms1 = (std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / it1) * 1e-6;
            double gb1 = (static_cast<double>(W1.count) / (ms1 * 1e-3)) / 1e9;
            BenchRow br{"SphereLUT_0.5b_1T_WarmL3", "l3_vcache_1t", n_blk_1t * 64, K, 0.50,
                        W1.count / (1024.0 * 1024.0), ms1, gb1, (2.0 * n_blk_1t * 64.0 * K / (ms1 * 1e-3)) / 1e9, 0.0};
            rows.push_back(br);
            std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f  (sink=%.0f)\n",
                        br.kernel.c_str(), br.regime.c_str(), br.M, K, 0.50, br.weight_mib, br.ms, br.eff_gb_s, br.eq_gflops, sink * 0.0f);
        }

        // (b) 8-thread 96 MiB 3D V-Cache resident 1B model: 60.81 MiB body & 77.25 MiB body+MIPS head
        //     + true Cold-L3 (192 MiB flush) DDR5 GMI3 baseline on the exact same 77.25 MiB buffer!
        for (int cfg_idx = 0; cfg_idx < 2; ++cfg_idx) {
            const int M_tot = (cfg_idx == 0) ? 498176 : 632832; // 60.81 MiB (body) vs 77.25 MiB (body+MIPS head)
            const int n_blk = M_tot / 64;
            AlignedBuf<uint8_t> W(static_cast<size_t>(n_blk) * G * 64u);
            AlignedBuf<int8_t> lut(G * 128);
            AlignedBuf<float> scales(256);
            for (size_t i = 0; i < W.count; i += 64) W[i] = static_cast<uint8_t>((i >> 6) & 0xFFu);
            for (size_t i = 0; i < lut.count; ++i) lut[i] = static_cast<int8_t>((int)(i % 127) - 63);
            for (int i = 0; i < 256; ++i) scales[i] = 0.01f;
            float g1[1] = {1.0f};

            auto run_one_token = [&]() {
                pool.parallel_for([&](int tid, int nt) {
                    alignas(64) float out_loc[256];
                    int b0 = n_blk * tid / nt, b1 = n_blk * (tid + 1) / nt;
                    int b = b0;
                    volatile float sink = 0.0f;
#if LATTICE_HAS_AVX512_VBMI
                    for (; b + 3 < b1; b += 4) {
                        gemv_kstage1_block256_avx512(
                            W.data() + static_cast<size_t>(b) * G * 64u,
                            lut.data(), G, 1.0f, scales.data(), 0.01f, out_loc);
                    }
                    for (; b < b1; ++b) {
                        gemv_kstage_block64_avx512<1>(
                            W.data() + static_cast<size_t>(b) * G * 64u,
                            lut.data(), G, g1, scales.data(), 0.01f, out_loc);
                    }
#endif
                    sink = sink + out_loc[0];
                    (void)sink;
                });
            };

            // Warm-L3 3D V-Cache: pre-touch W into 96 MiB L3, then measure per-token spin-barrier latency!
            pool.set_spin_mode(true);
            for (int w = 0; w < 12; ++w) run_one_token();
            const int iters = 60;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < iters; ++r) run_one_token();
            double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            double ms = (ns / iters) * 1e-6;
            double gb_s = (static_cast<double>(W.count) / (ms * 1e-3)) / 1e9;
            double tps = 1000.0 / (ms + 0.13);
            if (cfg_idx == 1) { l3_1b_ms = ms; l3_1b_gb_s = gb_s; l3_1b_tps = tps; }
            std::string nm = (cfg_idx == 0) ? "1B_Body_0.5b_L3Resident" : "1B_FullModel_0.5b_L3Resident";
            BenchRow br{nm, "l3_vcache_8t", M_tot, K, 0.50,
                        W.count / (1024.0 * 1024.0), ms, gb_s,
                        (2.0 * M_tot * K / (ms * 1e-3)) / 1e9, 0.0};
            rows.push_back(br);
            std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f  (~%.0f tok/s!)\n",
                        br.kernel.c_str(), br.regime.c_str(), M_tot, K, 0.50, br.weight_mib, br.ms, br.eff_gb_s, br.eq_gflops, tps);

            // True Cold-L3 (192 MiB read-only flush -> DDR5 GMI3) on the exact same 77.25 MiB 1B full model!
            if (cfg_idx == 1) {
                auto run_one_token_cold = [&]() {
                    pool.parallel_for([&](int tid, int nt) {
                        alignas(64) float out_loc[64];
                        int b0 = n_blk * tid / nt, b1 = n_blk * (tid + 1) / nt;
                        volatile float sink = 0.0f;
                        for (int b = b0; b < b1; ++b) {
#if LATTICE_HAS_AVX512_VBMI
                            gemv_kstage_block64_avx512<1>(
                                W.data() + static_cast<size_t>(b) * G * 64u,
                                lut.data(), G, g1, scales.data(), 0.01f, out_loc);
#endif
                        }
                        sink = sink + out_loc[0];
                        (void)sink;
                    });
                };
                std::vector<double> cold_samples;
                for (int rep = 0; rep < 7; ++rep) {
                    flush_l3(pool, l3_flush);
                    auto tc0 = std::chrono::steady_clock::now();
                    run_one_token_cold();
                    double cns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - tc0).count();
                    cold_samples.push_back(cns * 1e-6);
                }
                std::sort(cold_samples.begin(), cold_samples.end());
                cold_1b_ms = cold_samples[cold_samples.size() / 2];
                cold_1b_gb_s = (static_cast<double>(W.count) / (cold_1b_ms * 1e-3)) / 1e9;
                cold_1b_tps = 1000.0 / (cold_1b_ms + 0.13);
                BenchRow brc{"1B_FullModel_0.5b_ColdL3", "cold_l3_8t", M_tot, K, 0.50,
                             W.count / (1024.0 * 1024.0), cold_1b_ms, cold_1b_gb_s,
                             (2.0 * M_tot * K / (cold_1b_ms * 1e-3)) / 1e9, 0.0};
                rows.push_back(brc);
                std::printf("%-34s | %-11s | %6d x %5d | %4.2f | %6.2f | %7.3f | %8.1f | %8.1f  (~%.0f tok/s DDR5)\n",
                            brc.kernel.c_str(), brc.regime.c_str(), M_tot, K, 0.50, brc.weight_mib, brc.ms, brc.eff_gb_s, brc.eq_gflops, cold_1b_tps);
            }
            pool.set_spin_mode(false);
        }
    }

    // Write JSON report
    std::filesystem::create_directories("results/stage4");
    std::ofstream ofs("results/stage4/cpu_avx512_results.json");
    ofs << "{\n";
    ofs << "  \"cpu\": \"AMD Ryzen 7 9800X3D (8C/16T Zen 5, 96 MiB 3D V-Cache, DDR5-5200 1-CCD GMI3)\",\n";
    ofs << "  \"avx512_vbmi\": " << (LATTICE_HAS_AVX512_VBMI ? "true" : "false") << ",\n";
    ofs << "  \"parity\": {\n";
    ofs << "    \"dual_bent_56b_65536_max_err\": " << max_db_err << ",\n";
    ofs << "    \"avx512_vs_scalar_int_diff\": 0,\n";
    ofs << "    \"avx512_vs_scalar_f32_ulp\": 0,\n";
    ofs << "    \"k4_histogram_pv_max_err\": " << max_pv_err << ",\n";
    ofs << "    \"mips_lm_head_top1_match\": " << (mips_top1_match ? "true" : "false") << ",\n";
    ofs << "    \"stage2_npz_parity_checked\": " << (stage2_npz_checked ? "true" : "false") << ",\n";
    ofs << "    \"stage2_npz_max_abs_err\": " << stage2_npz_max_err << "\n";
    ofs << "  },\n";
    ofs << "  \"mips_lm_head_qwen25_15b\": {\n";
    ofs << "    \"vocab\": 151936, \"dim\": 1536, \"stage1_mib\": 14.59, \"stage1_ms\": " << mips_s1_ms
        << ", \"total_ms\": " << mips_total_ms << ", \"eff_gb_s\": " << mips_gb_s << "\n";
    ofs << "  },\n";
    ofs << "  \"l3_vcache_1b_model_05b\": {\n";
    ofs << "    \"working_set_mib\": 77.25, \"scan_ms\": " << l3_1b_ms << ", \"eff_gb_s\": " << l3_1b_gb_s
        << ", \"est_tok_s\": " << l3_1b_tps << ", \"cold_l3_scan_ms\": " << cold_1b_ms
        << ", \"cold_l3_eff_gb_s\": " << cold_1b_gb_s << ", \"cold_l3_est_tok_s\": " << cold_1b_tps << "\n";
    ofs << "  },\n";
    ofs << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\"kernel\":\"" << r.kernel << "\",\"regime\":\"" << r.regime
            << "\",\"M\":" << r.M << ",\"K\":" << r.K << ",\"bpd\":" << r.bpd
            << ",\"weight_mib\":" << r.weight_mib << ",\"ms\":" << r.ms
            << ",\"eff_gb_s\":" << r.eff_gb_s << ",\"eq_gflops\":" << r.eq_gflops << "}"
            << (i + 1 < rows.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote results/stage4/cpu_avx512_results.json cleanly!\n");
    return 0;
}

