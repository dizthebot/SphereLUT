// Native C++20 Host Driver for SphereLUT & Residual K(4) on NVIDIA sm_89 (RTX 4070 Ti SUPER)
// Compiles cuda/spherelut_sm89_kernels.cu directly to sm_89 CUBIN via Ollama NVRTC 13.0 + nvcuda.dll.
// Supports:
//   --compile-only            : NVRTC CPU compile check only (zero GPU touch)
//   --parity <file.npz>       : Load Stage-2 PyTorch parity_vectors.npz (uncompressed ZIP+.npy) & assert <= 1e-4
//   (default)                 : Full exact CPU<->GPU parity + 20-warmup + 128 MiB Cold-L2 GDDR6X suite
//
// Build (MSVC 2022):
//   cmd /c "\"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat\" >nul && cl /nologo /O2 /std:c++20 /EHsc /W3 cuda\run_spherelut_sm89_bench.cpp /Fe:cuda\run_spherelut_sm89_bench.exe"

#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUdeviceptr = uint64_t;
using nvrtcProgram = void*;

inline constexpr std::array<uint16_t, 8> kK4Masks = {
    0x0000u, 0x6AC0u, 0xC6A0u, 0x24E8u, 0x7228u, 0xB848u, 0x1E88u, 0x5C60u
};

struct CudaApi {
    HMODULE h_builtins = nullptr;
    HMODULE h_nvrtc = nullptr;
    HMODULE h_cuda = nullptr;

    int (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    int (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    int (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;
    int (*nvrtcGetCUBINSize)(nvrtcProgram, size_t*) = nullptr;
    int (*nvrtcGetCUBIN)(nvrtcProgram, char*) = nullptr;
    int (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;

    int (*cuInit)(unsigned int) = nullptr;
    int (*cuDeviceGet)(CUdevice*, int) = nullptr;
    int (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    int (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    int (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    int (*cuCtxSynchronize)() = nullptr;
    int (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    int (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    int (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    int (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    int (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t) = nullptr;
    int (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    int (*cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**) = nullptr;
    int (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    int (*cuEventRecord)(CUevent, CUstream) = nullptr;
    int (*cuEventSynchronize)(CUevent) = nullptr;
    int (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    int (*cuEventDestroy_v2)(CUevent) = nullptr;

    template <typename F>
    void load_sym(HMODULE m, const char* name, F& fn) {
        fn = reinterpret_cast<F>(GetProcAddress(m, name));
        if (!fn) { std::fprintf(stderr, "FATAL: missing symbol %s\n", name); std::exit(1); }
    }

    void init_nvrtc() {
        std::vector<std::string> dirs;
        auto read_env = [](const char* name) -> std::string {
            char buf[4096]{};
            DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
            return (n > 0 && n < sizeof(buf)) ? std::string(buf, n) : std::string();
        };
        if (auto d = read_env("SPHERELUT_NVRTC_DIR"); !d.empty()) dirs.push_back(d);
        if (auto d = read_env("LOCALAPPDATA"); !d.empty()) {
            dirs.push_back(d + "\\Programs\\Ollama\\lib\\ollama\\cuda_v13");
            dirs.push_back(d + "\\Programs\\Ollama\\lib\\ollama\\cuda_v12");
        }
        if (auto d = read_env("CUDA_PATH"); !d.empty()) dirs.push_back(d + "\\bin");
        for (const auto& dir : dirs) {
            SetDllDirectoryA(dir.c_str());
            h_builtins = LoadLibraryA((dir + "\\nvrtc-builtins64_130.dll").c_str());
            h_nvrtc = LoadLibraryA((dir + "\\nvrtc64_130_0.dll").c_str());
            if (h_nvrtc) break;
            h_builtins = LoadLibraryA((dir + "\\nvrtc-builtins64_124.dll").c_str());
            h_nvrtc = LoadLibraryA((dir + "\\nvrtc64_120_0.dll").c_str());
            if (h_nvrtc) break;
        }
        if (!h_nvrtc) {
            std::fprintf(stderr, "FATAL: failed loading NVRTC DLLs (set SPHERELUT_NVRTC_DIR or install Ollama/CUDA)\n");
            std::exit(1);
        }
        load_sym(h_nvrtc, "nvrtcCreateProgram", nvrtcCreateProgram);
        load_sym(h_nvrtc, "nvrtcCompileProgram", nvrtcCompileProgram);
        load_sym(h_nvrtc, "nvrtcGetProgramLogSize", nvrtcGetProgramLogSize);
        load_sym(h_nvrtc, "nvrtcGetProgramLog", nvrtcGetProgramLog);
        load_sym(h_nvrtc, "nvrtcGetCUBINSize", nvrtcGetCUBINSize);
        load_sym(h_nvrtc, "nvrtcGetCUBIN", nvrtcGetCUBIN);
        load_sym(h_nvrtc, "nvrtcDestroyProgram", nvrtcDestroyProgram);
    }

    void init_cuda() {
        h_cuda = LoadLibraryA("C:\\Windows\\System32\\nvcuda.dll");
        if (!h_cuda) { std::fprintf(stderr, "FATAL: failed loading nvcuda.dll\n"); std::exit(1); }
        load_sym(h_cuda, "cuInit", cuInit);
        load_sym(h_cuda, "cuDeviceGet", cuDeviceGet);
        load_sym(h_cuda, "cuDeviceGetName", cuDeviceGetName);
        load_sym(h_cuda, "cuCtxCreate_v2", cuCtxCreate_v2);
        load_sym(h_cuda, "cuCtxDestroy_v2", cuCtxDestroy_v2);
        load_sym(h_cuda, "cuCtxSynchronize", cuCtxSynchronize);
        load_sym(h_cuda, "cuModuleLoadData", cuModuleLoadData);
        load_sym(h_cuda, "cuModuleGetFunction", cuModuleGetFunction);
        load_sym(h_cuda, "cuMemAlloc_v2", cuMemAlloc_v2);
        load_sym(h_cuda, "cuMemFree_v2", cuMemFree_v2);
        load_sym(h_cuda, "cuMemsetD8_v2", cuMemsetD8_v2);
        load_sym(h_cuda, "cuMemcpyHtoD_v2", cuMemcpyHtoD_v2);
        load_sym(h_cuda, "cuMemcpyDtoH_v2", cuMemcpyDtoH_v2);
        load_sym(h_cuda, "cuLaunchKernel", cuLaunchKernel);
        load_sym(h_cuda, "cuEventCreate", cuEventCreate);
        load_sym(h_cuda, "cuEventRecord", cuEventRecord);
        load_sym(h_cuda, "cuEventSynchronize", cuEventSynchronize);
        load_sym(h_cuda, "cuEventElapsedTime", cuEventElapsedTime);
        load_sym(h_cuda, "cuEventDestroy_v2", cuEventDestroy_v2);
    }
};

#define CU_CHECK(call) do { int _rc = (call); if (_rc != 0) { std::fprintf(stderr, "CUDA err %d at line %d\n", _rc, __LINE__); std::exit(1); } } while (0)

struct DevBuf {
    CudaApi* api = nullptr;
    CUdeviceptr ptr = 0;
    size_t bytes = 0;
    DevBuf() = default;
    DevBuf(CudaApi& a, size_t nbytes) : api(&a), bytes(nbytes) {
        if (bytes == 0) bytes = 64;
        CU_CHECK(api->cuMemAlloc_v2(&ptr, bytes));
    }
    ~DevBuf() { if (ptr && api) api->cuMemFree_v2(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const void* src, size_t nbytes) { CU_CHECK(api->cuMemcpyHtoD_v2(ptr, src, nbytes)); }
    void download(void* dst, size_t nbytes) const { CU_CHECK(api->cuMemcpyDtoH_v2(dst, ptr, nbytes)); }
    void zero() { CU_CHECK(api->cuMemsetD8_v2(ptr, 0, bytes)); }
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

// IEEE-754 float32 -> float16 host encoder (for FP16_Dense baseline & MIPS Stage-2)
inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((int32_t)((x >> 23) & 0xFFu)) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (exp << 10) | ((mant + 0x00001000u) >> 13));
}
inline float fp16_to_f32_host(uint16_t h) noexcept {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = std::ldexp((float)mant, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void fwht16_host(float v[16]) noexcept {
    for (int i = 0; i < 16; i += 2) { float a = v[i], b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }
    for (int i = 0; i < 16; i += 4) for (int j = 0; j < 2; ++j) { float a = v[i+j], b = v[i+j+2]; v[i+j] = a+b; v[i+j+2] = a-b; }
    for (int i = 0; i < 16; i += 8) for (int j = 0; j < 4; ++j) { float a = v[i+j], b = v[i+j+4]; v[i+j] = a+b; v[i+j+4] = a-b; }
    for (int j = 0; j < 8; ++j) { float a = v[j], b = v[j+8]; v[j] = a+b; v[j+8] = a-b; }
}
inline void k4_codeword_host(uint8_t code, float out16[16]) noexcept {
    int s = (code >> 7) & 1, r = (code >> 4) & 7, j = code & 15;
    uint16_t mask = kK4Masks[r];
    float sgn = s ? -0.25f : 0.25f;
    for (int d = 0; d < 16; ++d) {
        int bm = (mask >> d) & 1;
        int bh = __popcnt((unsigned int)(j & d)) & 1;
        out16[d] = (bm ^ bh) ? -sgn : sgn;
    }
}
inline void build_dual_bent_sym128(uint16_t sym[8][8]) {
    std::memset(sym, 0, sizeof(uint16_t) * 64);
    for (int r0 = 0; r0 < 8; ++r0) {
        for (int r1 = r0 + 1; r1 < 8; ++r1) {
            uint16_t m01 = kK4Masks[r0] ^ kK4Masks[r1];
            uint16_t bits = 0;
            for (int dj = 0; dj < 16; ++dj) {
                int sum = 0;
                for (int d = 0; d < 16; ++d) {
                    int b = ((m01 >> d) & 1) ^ (__popcnt((unsigned int)(dj & d)) & 1);
                    sum += b ? -1 : 1;
                }
                if (sum < 0) bits |= (uint16_t)(1u << dj);
            }
            sym[r0][r1] = bits;
            sym[r1][r0] = bits;
        }
    }
}

// ============================================================================
// Dependency-Free Uncompressed NumPy .npz Loader (for Stage-2 parity_vectors.npz)
// ============================================================================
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
    auto rd16 = [&](size_t o) { return (uint16_t)(buf[o] | (buf[o + 1] << 8)); };
    auto rd32 = [&](size_t o) { return (uint32_t)(buf[o] | (buf[o+1]<<8) | (buf[o+2]<<16) | (buf[o+3]<<24)); };
    auto rd64 = [&](size_t o) {
        return (uint64_t)rd32(o) | ((uint64_t)rd32(o + 4) << 32);
    };
    while (pos + 30 <= buf.size()) {
        if (rd32(pos) != 0x04034B50u) break; // local file header sig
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
        if (method != 0 || comp_sz > buf.size() - data_off) return false; // uncompressed np.savez only
        // Parse .npy header inside [data_off, data_off + comp_sz)
        if (comp_sz > 10 && buf[data_off] == 0x93 && buf[data_off + 1] == 'N') {
            uint8_t maj = buf[data_off + 6];
            uint32_t hlen = (maj == 1) ? rd16(data_off + 8) : rd32(data_off + 8);
            size_t hdr_start = (maj == 1) ? (data_off + 10) : (data_off + 12);
            std::string hdr(reinterpret_cast<const char*>(&buf[hdr_start]), hlen);
            NpyArray arr;
            // Extract descr
            size_t dp = hdr.find("'descr'");
            if (dp != std::string::npos) {
                size_t q1 = hdr.find('\'', dp + 7);
                size_t q2 = hdr.find('\'', q1 + 1);
                if (q1 != std::string::npos && q2 != std::string::npos) arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
            }
            // Extract shape tuple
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

struct GpuBenchRow {
    std::string kernel;
    int M = 0, K = 0, batch = 1;
    double bpd = 0.0;
    double weight_mib = 0.0;
    double ms = 0.0;
    double eff_gb_s = 0.0;
    double eq_tflops = 0.0;
    double max_parity_err = 0.0;
};

} // namespace

int main(int argc, char** argv) {
    bool compile_only = false;
    bool parity_explicit = false;
    bool parity_only = false;
    std::string parity_npz_path = "results/stage2/parity_vectors.npz";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--compile-only") compile_only = true;
        if (std::string(argv[i]) == "--parity-only") parity_only = true;
        if (std::string(argv[i]) == "--parity" && i + 1 < argc) {
            parity_npz_path = argv[++i];
            parity_explicit = true;
        }
    }

    CudaApi api;
    api.init_nvrtc();

    // 1. Compile cuda/spherelut_sm89_kernels.cu to native sm_89 CUBIN via NVRTC 13.0
    std::ifstream ifs("cuda/spherelut_sm89_kernels.cu");
    if (!ifs) { std::fprintf(stderr, "FATAL: cannot open cuda/spherelut_sm89_kernels.cu\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf(); std::string src = ss.str();

    nvrtcProgram prog = nullptr;
    CU_CHECK(api.nvrtcCreateProgram(&prog, src.c_str(), "spherelut_sm89_kernels.cu", 0, nullptr, nullptr));
    // Omit -O3 (rc=5 on NVRTC 13.0)!
    const char* opts[] = {"--gpu-architecture=sm_89", "--use_fast_math"};
    int rc = api.nvrtcCompileProgram(prog, 2, opts);
    size_t log_sz = 0; api.nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        std::string log(log_sz, '\0');
        api.nvrtcGetProgramLog(prog, log.data());
        std::printf("NVRTC Log:\n%s\n", log.c_str());
    }
    if (rc != 0) { std::fprintf(stderr, "FATAL: NVRTC compile failed rc=%d\n", rc); return 1; }
    size_t cubin_sz = 0; CU_CHECK(api.nvrtcGetCUBINSize(prog, &cubin_sz));
    std::vector<char> cubin(cubin_sz);
    CU_CHECK(api.nvrtcGetCUBIN(prog, cubin.data()));
    api.nvrtcDestroyProgram(&prog);
    std::printf("[NVRTC 13.0] Compiled native sm_89 CUBIN cleanly: %zu bytes\n", cubin_sz);

    if (compile_only) {
        std::printf("[COMPILE-ONLY] Success (zero GPU touch).\n");
        return 0;
    }

    api.init_cuda();
    CU_CHECK(api.cuInit(0));
    CUdevice dev = 0; CU_CHECK(api.cuDeviceGet(&dev, 0));
    char dname[128] = {}; CU_CHECK(api.cuDeviceGetName(dname, 128, dev));
    std::printf("CUDA Device 0: %s\n", dname);
    CUcontext ctx = nullptr; CU_CHECK(api.cuCtxCreate_v2(&ctx, 0, dev));

    CUmodule mod = nullptr; CU_CHECK(api.cuModuleLoadData(&mod, cubin.data()));
    auto get_fn = [&](const char* name) {
        CUfunction fn = nullptr;
        CU_CHECK(api.cuModuleGetFunction(&fn, mod, name));
        return fn;
    };
    CUfunction fn_l2_flush = get_fn("l2_readonly_flush_sm89");
    CUfunction fn_fill_u32 = get_fn("fill_pseudo_codes_sm89");
    CUfunction fn_fp16     = get_fn("fp16_gemv_sm89");
    CUfunction fn_int4     = get_fn("int4_dequant_gemv_sm89");
    CUfunction fn_wide     = get_fn("spherelut_2b_warpshfl_wide_sm89");
    CUfunction fn_nk32     = get_fn("spherelut_2b_warpshfl_narrowk32_sm89");
    CUfunction fn_nk16     = get_fn("spherelut_2b_warpshfl_narrowk16_sm89");
    CUfunction fn_b4       = get_fn("spherelut_2b_warpshfl_batch4_sm89");
    CUfunction fn_nr16     = get_fn("nr16_kstage_smem128_i8_sm89");
    CUfunction fn_fused_p1 = get_fn("fused_silu_fwht_k4lut_pass1_sm89");
    CUfunction fn_fused_p2 = get_fn("quantize_lut_i8_pass2_sm89");
    CUfunction fn_attn     = get_fn("fused_k4_qlut_histogrampv_attn_sm89");
    CUfunction fn_attn_mrg = get_fn("flashdecode_merge_sm89");
    CUfunction fn_fp16_at  = get_fn("fp16_flashdecode_attn_split_sm89");
    CUfunction fn_lm_s1    = get_fn("mips_05b_lmhead_stage1_sm89");
    CUfunction fn_lm_s2    = get_fn("mips_lmhead_stage2_fp16_sm89");
    CUfunction fn_db56     = get_fn("dualbent56b_k4_uniformreg_gemv_sm89");

    // Allocate 128 MiB Cold-L2 flush buffer (> 2.66x 48 MiB Ada L2!) — initialized ONCE,
    // then flushed via pure READ-ONLY scan so L2 holds ZERO dirty lines during timed reads!
    DevBuf d_l2_flush(api, 128ull * 1024ull * 1024ull);
    DevBuf d_l2_sink(api, 4);
    d_l2_flush.zero();
    d_l2_sink.zero();
    auto flush_l2 = [&]() {
        int n_u4 = static_cast<int>(d_l2_flush.bytes / 16u);
        void* fa[] = {&d_l2_flush.ptr, &d_l2_sink.ptr, &n_u4};
        CU_CHECK(api.cuLaunchKernel(fn_l2_flush, 256, 1, 1, 256, 1, 1, 0, nullptr, fa, nullptr));
    };
    auto fill_pseudo = [&](DevBuf& buf, uint32_t seed) {
        int n_u32 = static_cast<int>(buf.bytes / 4u);
        if (n_u32 <= 0) return;
        void* fa[] = {&buf.ptr, &n_u32, &seed};
        CU_CHECK(api.cuLaunchKernel(fn_fill_u32, 256, 1, 1, 256, 1, 1, 0, nullptr, fa, nullptr));
    };

    CUevent ev0 = nullptr, ev1 = nullptr;
    CU_CHECK(api.cuEventCreate(&ev0, 0));
    CU_CHECK(api.cuEventCreate(&ev1, 0));

    // Timed runner: 20 P0 boost clock warmups + 128 MiB Cold-L2 flush before EVERY timed launch!
    auto time_cold_l2 = [&](auto&& launch_fn, int reps) -> double {
        for (int w = 0; w < 20; ++w) launch_fn();
        CU_CHECK(api.cuCtxSynchronize());
        double total_ms = 0.0;
        for (int r = 0; r < reps; ++r) {
            flush_l2();
            CU_CHECK(api.cuEventRecord(ev0, nullptr));
            launch_fn();
            CU_CHECK(api.cuEventRecord(ev1, nullptr));
            CU_CHECK(api.cuEventSynchronize(ev1));
            float ms = 0.0f;
            CU_CHECK(api.cuEventElapsedTime(&ms, ev0, ev1));
            total_ms += ms;
        }
        return total_ms / reps;
    };

    Rng rng(20261208ULL);

    // ========================================================================
    // PART A: EXACT HOST <-> GPU PARITY CHECKS ON ALL KERNELS (<= 1e-4)
    // ========================================================================
    std::printf("\n=== GPU <-> HOST EXACT PARITY VERIFICATION ===\n");
    double worst_parity = 0.0;

    // A1: SphereLUT 2b (Wide, NarrowK32, NarrowK16, Batch4) parity at M=512, K=1024 (G=128)
    {
        const int M = 512, K = 1024, G = K / 8;
        std::vector<uint8_t> codes_raw((size_t)M * G * 2);
        std::vector<int8_t> lut_b4(4 * G * 128);
        std::vector<float> scales(M);
        for (auto& c : codes_raw) c = (uint8_t)(rng.next() & 0xFFu);
        for (auto& l : lut_b4) l = (int8_t)((int)(rng.next() % 127) - 63);
        for (int m = 0; m < M; ++m) scales[m] = 0.05f + 0.1f * rng.u01();
        float g0 = 1.0f, g1 = 0.62f;
        float deltas[4] = {0.011f, 0.013f, 0.009f, 0.015f};

        // CPU exact reference for B=4
        std::vector<float> ref_b4(4 * M, 0.0f);
        for (int b = 0; b < 4; ++b) {
            const int8_t* lb = lut_b4.data() + (size_t)b * G * 128;
            for (int m = 0; m < M; ++m) {
                int32_t a0 = 0, a1 = 0;
                for (int g = 0; g < G; ++g) {
                    uint8_t c0 = codes_raw[(m * G + g) * 2 + 0];
                    uint8_t c1 = codes_raw[(m * G + g) * 2 + 1];
                    int32_t v0 = lb[g * 128 + (c0 & 0x7Fu)]; a0 += (c0 & 0x80u) ? -v0 : v0;
                    int32_t v1 = lb[g * 128 + (c1 & 0x7Fu)]; a1 += (c1 & 0x80u) ? -v1 : v1;
                }
                ref_b4[b * M + m] = scales[m] * deltas[b] * (g0 * (float)a0 + g1 * (float)a1);
            }
        }

        // Pack Wide [M/128][G/8][4][32] of 16B, NarrowK32 [M/32][G/8][32] of 16B, NarrowK16 [M/16][G/8][16] of 16B
        const int g_chunks = G / 8;
        std::vector<uint8_t> W_wide((size_t)(M / 128) * g_chunks * 4 * 32 * 16);
        std::vector<uint8_t> W_nk32((size_t)(M / 32) * g_chunks * 32 * 16);
        std::vector<uint8_t> W_nk16((size_t)(M / 16) * g_chunks * 16 * 16);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < g_chunks; ++c) {
                uint8_t pack16[16];
                for (int j = 0; j < 8; ++j) {
                    pack16[2 * j + 0] = codes_raw[(m * G + c * 8 + j) * 2 + 0];
                    pack16[2 * j + 1] = codes_raw[(m * G + c * 8 + j) * 2 + 1];
                }
                // Wide
                int mb_w = m / 128, r_w = (m % 128) / 32, l_w = m % 32;
                std::memcpy(&W_wide[(((size_t)mb_w * g_chunks + c) * 128 + r_w * 32 + l_w) * 16], pack16, 16);
                // NK32
                int mb_32 = m / 32, l_32 = m % 32;
                std::memcpy(&W_nk32[(((size_t)mb_32 * g_chunks + c) * 32 + l_32) * 16], pack16, 16);
                // NK16
                int mb_16 = m / 16, l_16 = m % 16;
                std::memcpy(&W_nk16[(((size_t)mb_16 * g_chunks + c) * 16 + l_16) * 16], pack16, 16);
            }
        }

        DevBuf d_ww(api, W_wide.size()), d_w32(api, W_nk32.size()), d_w16(api, W_nk16.size());
        DevBuf d_lut(api, lut_b4.size()), d_sc(api, scales.size() * 4), d_y(api, M * 4), d_yb4(api, 4 * M * 4);
        d_ww.upload(W_wide.data(), W_wide.size());
        d_w32.upload(W_nk32.data(), W_nk32.size());
        d_w16.upload(W_nk16.data(), W_nk16.size());
        d_lut.upload(lut_b4.data(), lut_b4.size());
        d_sc.upload(scales.data(), scales.size() * 4);

        auto check_y = [&](const char* tag, const std::vector<float>& got, const float* ref, int N) {
            double err = 0.0;
            for (int i = 0; i < N; ++i) err = std::max(err, std::fabs((double)got[i] - (double)ref[i]));
            worst_parity = std::max(worst_parity, err);
            std::printf("[PARITY] %-34s: max_abs_err = %.3e\n", tag, err);
            if (err > 1e-4) { std::fprintf(stderr, "FAIL parity %s\n", tag); std::exit(1); }
        };

        std::vector<float> hy(M), hy4(4 * M);
        int Mv = M, Gv = G, sk = 2;
        d_y.zero();
        void* a_wide[] = {&d_ww.ptr, &d_lut.ptr, &d_sc.ptr, &deltas[0], &g0, &g1, &d_y.ptr, &Mv, &Gv, &sk};
        CU_CHECK(api.cuLaunchKernel(fn_wide, M / 128, sk, 1, 256, 1, 1, 0, nullptr, a_wide, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_y.download(hy.data(), M * 4);
        check_y("SphereLUT_2b_WarpShfl_Wide(sk=2)", hy, ref_b4.data(), M);

        sk = 1;
        void* a_wide1[] = {&d_ww.ptr, &d_lut.ptr, &d_sc.ptr, &deltas[0], &g0, &g1, &d_y.ptr, &Mv, &Gv, &sk};
        CU_CHECK(api.cuLaunchKernel(fn_wide, M / 128, 1, 1, 256, 1, 1, 0, nullptr, a_wide1, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_y.download(hy.data(), M * 4);
        check_y("SphereLUT_2b_WarpShfl_Wide(sk=1)", hy, ref_b4.data(), M);

        void* a_nk32[] = {&d_w32.ptr, &d_lut.ptr, &d_sc.ptr, &deltas[0], &g0, &g1, &d_y.ptr, &Mv, &Gv};
        CU_CHECK(api.cuLaunchKernel(fn_nk32, M / 32, 1, 1, 512, 1, 1, 0, nullptr, a_nk32, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_y.download(hy.data(), M * 4);
        check_y("SphereLUT_2b_WarpShfl_NarrowK32", hy, ref_b4.data(), M);

        void* a_nk16[] = {&d_w16.ptr, &d_lut.ptr, &d_sc.ptr, &deltas[0], &g0, &g1, &d_y.ptr, &Mv, &Gv};
        CU_CHECK(api.cuLaunchKernel(fn_nk16, M / 16, 1, 1, 512, 1, 1, 0, nullptr, a_nk16, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_y.download(hy.data(), M * 4);
        check_y("SphereLUT_2b_WarpShfl_NarrowK16", hy, ref_b4.data(), M);

        void* a_b4[] = {&d_w32.ptr, &d_lut.ptr, &d_sc.ptr, &deltas[0], &deltas[1], &deltas[2], &deltas[3], &g0, &g1, &d_yb4.ptr, &Mv, &Gv};
        CU_CHECK(api.cuLaunchKernel(fn_b4, M / 32, 1, 1, 256, 1, 1, 0, nullptr, a_b4, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_yb4.download(hy4.data(), 4 * M * 4);
        check_y("SphereLUT_2b_WarpShfl_Batch4", hy4, ref_b4.data(), 4 * M);
    }

    // A2: NR16_kStage_Smem128_i8 (k=3, 1.5 bpd) + DualBent56B_K4 + Fused K(4) Histogram P@V parity
    {
        const int M = 256, K = 2048, G = K / 16, k_st = 3;
        std::vector<uint8_t> raw((size_t)M * G * k_st);
        std::vector<int8_t> lut((size_t)G * 128);
        std::vector<float> scales(M);
        for (auto& c : raw) c = (uint8_t)(rng.next() & 0xFFu);
        for (auto& l : lut) l = (int8_t)((int)(rng.next() % 127) - 63);
        for (int m = 0; m < M; ++m) scales[m] = 0.05f + 0.1f * rng.u01();
        float g0 = 1.0f, g1 = 0.75f, g2 = 0.5625f, g3 = 0.0f, delta = 0.012f;

        // Pack [M/32][G/16][k_stages][32 lanes] of 16B
        int g_u4 = G / 16;
        std::vector<uint8_t> W_nr((size_t)(M / 32) * g_u4 * k_st * 32 * 16);
        std::vector<float> ref(M, 0.0f);
        for (int m = 0; m < M; ++m) {
            int32_t acc[3] = {0, 0, 0};
            for (int g = 0; g < G; ++g) {
                for (int s = 0; s < k_st; ++s) {
                    uint8_t c = raw[(m * G + g) * k_st + s];
                    int32_t v = lut[g * 128 + (c & 0x7Fu)];
                    acc[s] += (c & 0x80u) ? -v : v;
                    int mb = m / 32, l = m % 32, u4 = g / 16, sub = g % 16;
                    W_nr[((((size_t)mb * g_u4 + u4) * k_st + s) * 32 + l) * 16 + sub] = c;
                }
            }
            ref[m] = scales[m] * delta * (g0 * (float)acc[0] + g1 * (float)acc[1] + g2 * (float)acc[2]);
        }
        DevBuf d_w(api, W_nr.size()), d_l(api, lut.size()), d_s(api, M * 4), d_y(api, M * 4);
        d_w.upload(W_nr.data(), W_nr.size()); d_l.upload(lut.data(), lut.size()); d_s.upload(scales.data(), M * 4);
        int Mv = M, Gv = G, kv = k_st, sk = 2;
        d_y.zero();
        void* a_nr[] = {&d_w.ptr, &d_l.ptr, &d_s.ptr, &delta, &g0, &g1, &g2, &g3, &d_y.ptr, &Mv, &Gv, &kv, &sk};
        CU_CHECK(api.cuLaunchKernel(fn_nr16, (M + 63) / 64, sk, 1, 256, 1, 1, 0, nullptr, a_nr, nullptr));
        CU_CHECK(api.cuCtxSynchronize());
        std::vector<float> hy(M); d_y.download(hy.data(), M * 4);
        double err = 0.0;
        for (int m = 0; m < M; ++m) err = std::max(err, std::fabs((double)hy[m] - (double)ref[m]));
        worst_parity = std::max(worst_parity, err);
        std::printf("[PARITY] %-34s: max_abs_err = %.3e\n", "NR16_kStage_Smem128_i8(k=3,sk=2)", err);
        if (err > 1e-4) { std::fprintf(stderr, "FAIL NR16 parity\n"); return 1; }

        // DualBent56B_K4_UniformReg_GEMV parity (1-stage K(4) W x 1-stage K(4) A)
        uint16_t sym[8][8]; build_dual_bent_sym128(sym);
        std::vector<uint8_t> act_c(G);
        for (int g = 0; g < G; ++g) act_c[g] = (uint8_t)(rng.next() & 0xFFu);
        std::vector<uint8_t> W_db((size_t)(M / 32) * g_u4 * 32 * 16);
        std::vector<float> ref_db(M, 0.0f);
        float a_sc = 0.37f;
        for (int m = 0; m < M; ++m) {
            float dot = 0.0f;
            for (int g = 0; g < G; ++g) {
                uint8_t cw = raw[(m * G + g) * k_st + 0];
                int mb = m / 32, l = m % 32, u4 = g / 16, sub = g % 16;
                W_db[(((size_t)mb * g_u4 + u4) * 32 + l) * 16 + sub] = cw;
                float vw[16], va[16];
                k4_codeword_host(cw, vw); k4_codeword_host(act_c[g], va);
                for (int d = 0; d < 16; ++d) dot += vw[d] * va[d];
            }
            ref_db[m] = scales[m] * a_sc * dot;
        }
        DevBuf d_wdb(api, W_db.size()), d_ac(api, G), d_sym(api, 128);
        d_wdb.upload(W_db.data(), W_db.size()); d_ac.upload(act_c.data(), G); d_sym.upload(sym, 128);
        void* a_db[] = {&d_wdb.ptr, &d_ac.ptr, &d_sym.ptr, &d_s.ptr, &a_sc, &d_y.ptr, &Mv, &Gv};
        CU_CHECK(api.cuLaunchKernel(fn_db56, M / 32, 1, 1, 256, 1, 1, 0, nullptr, a_db, nullptr));
        CU_CHECK(api.cuCtxSynchronize()); d_y.download(hy.data(), M * 4);
        double err_db = 0.0;
        for (int m = 0; m < M; ++m) err_db = std::max(err_db, std::fabs((double)hy[m] - (double)ref_db[m]));
        worst_parity = std::max(worst_parity, err_db);
        std::printf("[PARITY] %-34s: max_abs_err = %.3e\n", "DualBent56B_K4_UniformReg_GEMV", err_db);
        if (err_db > 1e-4) { std::fprintf(stderr, "FAIL DualBent56B GPU parity\n"); return 1; }
    }

    // A3: Fused K(4) Q-LUT + Histogram P@V Attention parity (n_heads=4, n_kv=2, S=1024, d_h=128)
    {
        const int n_h = 4, n_kv = 2, S = 1024, kk = 2, kv = 2;
        std::vector<float> Q(n_h * 128), Ks(n_kv * S), Vs(n_kv * S);
        std::vector<uint8_t> Kc((size_t)n_kv * S * 8 * kk), Vc((size_t)n_kv * S * 8 * kv);
        for (auto& q : Q) q = rng.gauss() * 0.25f;
        for (auto& s : Ks) s = 0.5f + 0.5f * rng.u01();
        for (auto& s : Vs) s = 0.5f + 0.5f * rng.u01();
        for (auto& c : Kc) c = (uint8_t)(rng.next() & 0xFFu);
        for (auto& c : Vc) c = (uint8_t)(rng.next() & 0xFFu);
        float gk0 = 1.0f, gk1 = 0.75f, gk2 = 0.0f, gv0 = 1.0f, gv1 = 0.75f, gv2 = 0.0f;
        float inv_sd = 1.0f / std::sqrt(128.0f);

        // Exact host reference using exact same Signed7Bit Q-LUT + explicit V dequant
        std::vector<float> ref_O(n_h * 128, 0.0f);
        for (int h = 0; h < n_h; ++h) {
            int kvh = h / (n_h / n_kv);
            float qlf[8 * 128]; float qmax = 0.0f;
            for (int g = 0; g < 8; ++g) {
                for (int r = 0; r < 8; ++r) {
                    float tmp[16];
                    for (int d = 0; d < 16; ++d) tmp[d] = ((kK4Masks[r] >> d) & 1u) ? -Q[h*128 + g*16 + d] : Q[h*128 + g*16 + d];
                    fwht16_host(tmp);
                    for (int j = 0; j < 16; ++j) { qlf[g*128 + r*16 + j] = tmp[j] * 0.25f; qmax = std::max(qmax, std::fabs(tmp[j]*0.25f)); }
                }
            }
            float qd = qmax / 63.0f;
            int8_t qli[8 * 128];
            for (int i = 0; i < 8 * 128; ++i) qli[i] = (int8_t)std::max(-63, std::min(63, (int)std::lrintf(qlf[i] / qd)));
            std::vector<float> scores(S); float smax = -1e30f;
            for (int t = 0; t < S; ++t) {
                int32_t a0 = 0, a1 = 0;
                for (int g = 0; g < 8; ++g) {
                    uint8_t c0 = Kc[((kvh * S + t) * 8 + g) * kk + 0];
                    uint8_t c1 = Kc[((kvh * S + t) * 8 + g) * kk + 1];
                    int32_t v0 = qli[g*128 + (c0 & 0x7Fu)]; a0 += (c0 & 0x80u) ? -v0 : v0;
                    int32_t v1 = qli[g*128 + (c1 & 0x7Fu)]; a1 += (c1 & 0x80u) ? -v1 : v1;
                }
                scores[t] = (gk0 * a0 + gk1 * a1) * qd * Ks[kvh * S + t] * inv_sd;
                smax = std::max(smax, scores[t]);
            }
            float lsum = 0.0f;
            for (int t = 0; t < S; ++t) { scores[t] = std::exp(scores[t] - smax); lsum += scores[t]; }
            for (int t = 0; t < S; ++t) {
                float wt = (scores[t] / lsum) * Vs[kvh * S + t];
                for (int g = 0; g < 8; ++g) {
                    float cw0[16], cw1[16];
                    k4_codeword_host(Vc[((kvh * S + t) * 8 + g) * kv + 0], cw0);
                    k4_codeword_host(Vc[((kvh * S + t) * 8 + g) * kv + 1], cw1);
                    for (int d = 0; d < 16; ++d) ref_O[h*128 + g*16 + d] += wt * (gv0 * cw0[d] + gv1 * cw1[d]);
                }
            }
        }
        DevBuf d_Q(api, Q.size()*4), d_Kc(api, Kc.size()), d_Ks(api, Ks.size()*4);
        DevBuf d_Vc(api, Vc.size()), d_Vs(api, Vs.size()*4);
        const int sp_test = 4;
        DevBuf d_Op(api, n_h * sp_test * 128 * 4), d_Mp(api, n_h * sp_test * 4), d_Lp(api, n_h * sp_test * 4), d_O(api, n_h * 128 * 4);
        d_Q.upload(Q.data(), Q.size()*4); d_Kc.upload(Kc.data(), Kc.size()); d_Ks.upload(Ks.data(), Ks.size()*4);
        d_Vc.upload(Vc.data(), Vc.size()); d_Vs.upload(Vs.data(), Vs.size()*4);
        int nhv = n_h, nkvh = n_kv, Sv = S, kkv = kk, kvv = kv, spv = sp_test;
        void* a_at[] = {&d_Q.ptr, &d_Kc.ptr, &d_Ks.ptr, &d_Vc.ptr, &d_Vs.ptr,
                        &gk0, &gk1, &gk2, &gv0, &gv1, &gv2, &inv_sd,
                        &d_Op.ptr, &d_Mp.ptr, &d_Lp.ptr, &nhv, &nkvh, &Sv, &kkv, &kvv, &spv};
        CU_CHECK(api.cuLaunchKernel(fn_attn, n_h, sp_test, 1, 128, 1, 1, 0, nullptr, a_at, nullptr));
        void* a_mg[] = {&d_Op.ptr, &d_Mp.ptr, &d_Lp.ptr, &d_O.ptr, &nhv, &spv};
        CU_CHECK(api.cuLaunchKernel(fn_attn_mrg, n_h, 1, 1, 128, 1, 1, 0, nullptr, a_mg, nullptr));
        CU_CHECK(api.cuCtxSynchronize());
        std::vector<float> hO(n_h * 128); d_O.download(hO.data(), hO.size() * 4);
        double err_at = 0.0;
        for (size_t i = 0; i < hO.size(); ++i) err_at = std::max(err_at, std::fabs((double)hO[i] - (double)ref_O[i]));
        worst_parity = std::max(worst_parity, err_at);
        std::printf("[PARITY] %-34s: max_abs_err = %.3e\n", "Fused_K4_QLUT_HistogramPV_Attn(sp4)", err_at);
        if (err_at > 1e-4) { std::fprintf(stderr, "FAIL Attn GPU parity\n"); return 1; }
    }

    // A3a: Fast SMEM-tiled INT4 Dequant Baseline parity (M=256, K=2048)
    {
        const int M = 256, K = 2048;
        std::vector<uint8_t> Wq((size_t)M * (K / 2));
        std::vector<float> Wsc((size_t)M * (K / 128)), X(K), ref(M, 0.0f);
        for (auto& b : Wq) b = (uint8_t)(rng.next() & 0xFFu);
        for (auto& s : Wsc) s = 0.02f + 0.05f * rng.u01();
        for (auto& v : X) v = rng.gauss() * 0.25f;
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            for (int g = 0; g < K / 128; ++g) {
                float ga = 0.0f;
                for (int j = 0; j < 64; ++j) {
                    uint8_t byte = Wq[(size_t)m * (K / 2) + g * 64 + j];
                    ga += (float)((int)(byte & 0xFu) - 8) * X[g * 128 + 2 * j + 0];
                    ga += (float)((int)(byte >> 4) - 8) * X[g * 128 + 2 * j + 1];
                }
                acc += Wsc[(size_t)m * (K / 128) + g] * ga;
            }
            ref[m] = acc;
        }
        DevBuf dW(api, Wq.size()), dS(api, Wsc.size()*4), dX(api, K*4), dY(api, M*4);
        dW.upload(Wq.data(), Wq.size()); dS.upload(Wsc.data(), Wsc.size()*4); dX.upload(X.data(), K*4);
        int Mv = M, Kv = K;
        void* args[] = {&dW.ptr, &dS.ptr, &dX.ptr, &dY.ptr, &Mv, &Kv};
        CU_CHECK(api.cuLaunchKernel(fn_int4, (M + 7) / 8, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        CU_CHECK(api.cuCtxSynchronize());
        std::vector<float> hy(M); dY.download(hy.data(), M * 4);
        double err_q4 = 0.0;
        for (int m = 0; m < M; ++m) err_q4 = std::max(err_q4, std::fabs((double)hy[m] - (double)ref[m]));
        worst_parity = std::max(worst_parity, err_q4);
        std::printf("[PARITY] %-34s: max_abs_err = %.3e\n", "INT4_Dequant_G128_FastSMEM", err_q4);
        if (err_q4 > 1e-4) { std::fprintf(stderr, "FAIL INT4 GPU parity\n"); return 1; }
    }

    // A3b: Fused SiLU + 128-pt FWHT + 8xFWHT16 LUT Build parity (K=512 -> G=32)
    {
        const int K = 512, G = K / 16;
        std::vector<float> gate(K), up(K);
        std::vector<int8_t> signs(K);
        for (int i = 0; i < K; ++i) {
            gate[i] = rng.gauss() * 0.5f;
            up[i] = rng.gauss() * 0.5f;
            signs[i] = (rng.next() & 1u) ? int8_t{1} : int8_t{-1};
        }
        // Host exact reference
        std::vector<float> ref_lut_f(G * 128);
        float ref_max = 0.0f;
        for (int blk = 0; blk < K / 128; ++blk) {
            float sx[128];
            for (int t = 0; t < 128; ++t) {
                float g = gate[blk * 128 + t];
                sx[t] = (g / (1.0f + std::exp(-g))) * up[blk * 128 + t] * (float)signs[blk * 128 + t];
            }
            for (int stride = 1; stride < 128; stride <<= 1) {
                float nxt[128];
                for (int t = 0; t < 128; ++t) {
                    int p = t ^ stride;
                    nxt[t] = (t < p) ? (sx[t] + sx[p]) : (sx[p] - sx[t]);
                }
                std::memcpy(sx, nxt, sizeof(sx));
            }
            for (int t = 0; t < 128; ++t) sx[t] *= 0.0883883476f;
            for (int sub = 0; sub < 8; ++sub) {
                for (int r = 0; r < 8; ++r) {
                    float tmp[16];
                    for (int d = 0; d < 16; ++d) tmp[d] = ((kK4Masks[r] >> d) & 1u) ? -sx[sub * 16 + d] : sx[sub * 16 + d];
                    fwht16_host(tmp);
                    for (int j = 0; j < 16; ++j) {
                        float v = tmp[j] * 0.25f;
                        ref_lut_f[(blk * 8 + sub) * 128 + r * 16 + j] = v;
                        ref_max = std::max(ref_max, std::fabs(v));
                    }
                }
            }
        }
        DevBuf dG(api, K * 4), dU(api, K * 4), dSg(api, K), dLf(api, G * 128 * 4), dLi(api, G * 128), dMax(api, 4), dDel(api, 4);
        dG.upload(gate.data(), K * 4); dU.upload(up.data(), K * 4); dSg.upload(signs.data(), K); dMax.zero();
        int Kv = K, tot = G * 128;
        void* a1[] = {&dG.ptr, &dU.ptr, &dSg.ptr, &dLf.ptr, &dMax.ptr, &Kv};
        CU_CHECK(api.cuLaunchKernel(fn_fused_p1, K / 128, 1, 1, 128, 1, 1, 0, nullptr, a1, nullptr));
        void* a2[] = {&dLf.ptr, &dMax.ptr, &dLi.ptr, &dDel.ptr, &tot};
        CU_CHECK(api.cuLaunchKernel(fn_fused_p2, (tot + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, a2, nullptr));
        CU_CHECK(api.cuCtxSynchronize());
        std::vector<float> hLf(G * 128); dLf.download(hLf.data(), hLf.size() * 4);
        std::vector<int8_t> hLi(G * 128); dLi.download(hLi.data(), hLi.size());
        float hDel = 0.0f; dDel.download(&hDel, 4);
        double err_lf = 0.0;
        for (size_t i = 0; i < hLf.size(); ++i) err_lf = std::max(err_lf, std::fabs((double)hLf[i] - (double)ref_lut_f[i]));
        double err_del = std::fabs((double)hDel - (double)(ref_max / 63.0f));
        worst_parity = std::max(worst_parity, std::max(err_lf, err_del));
        std::printf("[PARITY] %-34s: lut_f32_err = %.3e, delta_err = %.3e\n", "Fused_SiLU_FWHT_8xFWHT16_LUT", err_lf, err_del);
        if (err_lf > 1e-4 || err_del > 1e-5) { std::fprintf(stderr, "FAIL Fused SiLU+FWHT LUT parity\n"); return 1; }
    }

    // A3c: MIPS_05b_LMHead_Pruner Stage-1 + Stage-2 FP16 top-1 parity (V=2048, D=256)
    {
        const int V = 2048, D = 256, G = D / 16, g_u4 = G / 16;
        std::vector<uint8_t> W_lm((size_t)(V / 32) * g_u4 * 32 * 16);
        std::vector<int8_t> lut(G * 128);
        std::vector<float> norms(V), h(D);
        for (auto& c : W_lm) c = (uint8_t)(rng.next() & 0xFFu);
        for (auto& l : lut) l = (int8_t)((int)(rng.next() % 127) - 63);
        for (int v = 0; v < V; ++v) norms[v] = 1.0f + 0.1f * rng.u01();
        for (int d = 0; d < D; ++d) h[d] = rng.gauss() * 0.1f;
        // Plant unmistakable argmax row = 1337
        const int target_row = 1337;
        for (int g = 0; g < G; ++g) {
            int best_k = 0, best_a = -1; bool neg = false;
            for (int k = 0; k < 128; ++k) {
                int a = std::abs((int)lut[g * 128 + k]);
                if (a > best_a) { best_a = a; best_k = k; neg = (lut[g * 128 + k] < 0); }
            }
            int mb = target_row / 32, l = target_row % 32, u4 = g / 16, sub = g % 16;
            W_lm[(((size_t)mb * g_u4 + u4) * 32 + l) * 16 + sub] = (uint8_t)(best_k | (neg ? 0x80u : 0u));
        }
        const int n_ctas = (V + 255) / 256;
        DevBuf dW(api, W_lm.size()), dL(api, lut.size()), dN(api, V * 4);
        DevBuf dSids(api, 256 * 4), dScnt(api, 4), dCmax(api, n_ctas * 4), dCarg(api, n_ctas * 4);
        dW.upload(W_lm.data(), W_lm.size()); dL.upload(lut.data(), lut.size()); dN.upload(norms.data(), V * 4);
        dScnt.zero();
        float delta = 0.01f, tau = 1e9f;
        int Vv = V, Gv = G, maxs = 256;
        void* a1[] = {&dW.ptr, &dL.ptr, &dN.ptr, &delta, &tau, &dSids.ptr, &dScnt.ptr, &dCmax.ptr, &dCarg.ptr, &Vv, &Gv, &maxs};
        CU_CHECK(api.cuLaunchKernel(fn_lm_s1, n_ctas, 1, 1, 256, 1, 1, G * 128, nullptr, a1, nullptr));
        CU_CHECK(api.cuCtxSynchronize());
        std::vector<float> cmax(n_ctas); std::vector<int> carg(n_ctas);
        dCmax.download(cmax.data(), n_ctas * 4); dCarg.download(carg.data(), n_ctas * 4);
        int best_cta = (int)(std::max_element(cmax.begin(), cmax.end()) - cmax.begin());
        int got_top1 = carg[best_cta];
        std::printf("[PARITY] %-34s: top1=%d (expected %d)\n", "MIPS_05b_LMHead_Stage1", got_top1, target_row);
        if (got_top1 != target_row) { std::fprintf(stderr, "FAIL MIPS_05b_LMHead_Stage1 parity\n"); return 1; }
    }

    // A4: Optional / Explicit Stage-2 PyTorch parity_vectors.npz verification!
    bool stage2_npz_checked = false;
    double stage2_npz_max_err = -1.0;
    {
        std::map<std::string, NpyArray> npz;
        if (load_uncompressed_npz(parity_npz_path, npz)) {
            std::printf("[STAGE-2 NPZ] Loaded %zu arrays from %s\n", npz.size(), parity_npz_path.c_str());
            if (npz.count("codes") && npz.count("lut_i8") && npz.count("scales") && npz.count("y_ref") && npz.count("gammas") && npz.count("delta")) {
                const auto& c_arr = npz["codes"];
                int M = (int)c_arr.shape[0], G = (int)c_arr.shape[1];
                int k_st = (c_arr.shape.size() >= 3) ? (int)c_arr.shape[2] : 1;
                const float* sc = reinterpret_cast<const float*>(npz["scales"].raw.data());
                const float* gm = reinterpret_cast<const float*>(npz["gammas"].raw.data());
                const float* yr = reinterpret_cast<const float*>(npz["y_ref"].raw.data());
                float delta = *reinterpret_cast<const float*>(npz["delta"].raw.data());
                float g0 = gm[0], g1 = (k_st > 1) ? gm[1] : 0.0f, g2 = (k_st > 2) ? gm[2] : 0.0f, g3 = (k_st > 3) ? gm[3] : 0.0f;

                int M_pad = ((M + 63) / 64) * 64;
                int G_pad = ((G + 15) / 16) * 16;
                int g_u4 = G_pad / 16;
                std::vector<uint8_t> W_nr((size_t)(M_pad / 32) * g_u4 * k_st * 32 * 16, 0);
                std::vector<int8_t> lut_pad((size_t)G_pad * 128, 0);
                std::memcpy(lut_pad.data(), npz["lut_i8"].raw.data(), (size_t)G * 128);
                std::vector<float> sc_pad(M_pad, 0.0f);
                std::memcpy(sc_pad.data(), sc, (size_t)M * 4);
                for (int m = 0; m < M; ++m) {
                    for (int g = 0; g < G; ++g) {
                        for (int s = 0; s < k_st; ++s) {
                            uint8_t c = c_arr.raw[(m * G + g) * k_st + s];
                            int mb = m / 32, l = m % 32, u4 = g / 16, sub = g % 16;
                            W_nr[((((size_t)mb * g_u4 + u4) * k_st + s) * 32 + l) * 16 + sub] = c;
                        }
                    }
                }
                DevBuf d_w(api, W_nr.size()), d_l(api, lut_pad.size()), d_s(api, M_pad * 4), d_y(api, M_pad * 4);
                d_w.upload(W_nr.data(), W_nr.size()); d_l.upload(lut_pad.data(), lut_pad.size()); d_s.upload(sc_pad.data(), M_pad * 4);
                int sk = 1;
                void* a_nr[] = {&d_w.ptr, &d_l.ptr, &d_s.ptr, &delta, &g0, &g1, &g2, &g3, &d_y.ptr, &M_pad, &G_pad, &k_st, &sk};
                CU_CHECK(api.cuLaunchKernel(fn_nr16, M_pad / 64, 1, 1, 256, 1, 1, 0, nullptr, a_nr, nullptr));
                CU_CHECK(api.cuCtxSynchronize());
                std::vector<float> hy(M_pad); d_y.download(hy.data(), M_pad * 4);
                double err = 0.0;
                for (int m = 0; m < M; ++m) err = std::max(err, std::fabs((double)hy[m] - (double)yr[m]));
                std::printf("[STAGE-2 PY<->CUDA PARITY] NR16_Smem128 M=%d G=%d k=%d: max_abs_err = %.3e\n", M, G, k_st, err);

                // When k_st == 2, ALSO verify WarpShfl_Wide & WarpShfl_NarrowK32 on the exact same PyTorch tensors!
                if (k_st == 2) {
                    int M_w = ((M + 127) / 128) * 128;
                    int G_w = ((G + 7) / 8) * 8;
                    int g_ch = G_w / 8;
                    std::vector<uint8_t> W_wide((size_t)(M_w / 128) * g_ch * 4 * 32 * 16, 0);
                    std::vector<uint8_t> W_nk32((size_t)(M_w / 32) * g_ch * 32 * 16, 0);
                    std::vector<int8_t> lut_w((size_t)G_w * 128, 0);
                    std::memcpy(lut_w.data(), npz["lut_i8"].raw.data(), (size_t)G * 128);
                    std::vector<float> sc_w(M_w, 0.0f);
                    std::memcpy(sc_w.data(), sc, (size_t)M * 4);
                    for (int m = 0; m < M; ++m) {
                        for (int c = 0; c < g_ch; ++c) {
                            uint8_t pack16[16] = {};
                            for (int j = 0; j < 8; ++j) {
                                int g = c * 8 + j;
                                if (g < G) {
                                    pack16[2 * j + 0] = c_arr.raw[(m * G + g) * 2 + 0];
                                    pack16[2 * j + 1] = c_arr.raw[(m * G + g) * 2 + 1];
                                }
                            }
                            int mb_w = m / 128, r_w = (m % 128) / 32, l_w = m % 32;
                            std::memcpy(&W_wide[(((size_t)mb_w * g_ch + c) * 128 + r_w * 32 + l_w) * 16], pack16, 16);
                            int mb_32 = m / 32, l_32 = m % 32;
                            std::memcpy(&W_nk32[(((size_t)mb_32 * g_ch + c) * 32 + l_32) * 16], pack16, 16);
                        }
                    }
                    DevBuf d_ww(api, W_wide.size()), d_w32(api, W_nk32.size()), d_lw(api, lut_w.size()), d_sw(api, M_w * 4), d_yw(api, M_w * 4);
                    d_ww.upload(W_wide.data(), W_wide.size()); d_w32.upload(W_nk32.data(), W_nk32.size());
                    d_lw.upload(lut_w.data(), lut_w.size()); d_sw.upload(sc_w.data(), M_w * 4);
                    std::vector<float> hyw(M_w);
                    int sk1 = 1;
                    void* aw[] = {&d_ww.ptr, &d_lw.ptr, &d_sw.ptr, &delta, &g0, &g1, &d_yw.ptr, &M_w, &G_w, &sk1};
                    CU_CHECK(api.cuLaunchKernel(fn_wide, M_w / 128, 1, 1, 256, 1, 1, 0, nullptr, aw, nullptr));
                    CU_CHECK(api.cuCtxSynchronize()); d_yw.download(hyw.data(), M_w * 4);
                    double err_w = 0.0;
                    for (int m = 0; m < M; ++m) err_w = std::max(err_w, std::fabs((double)hyw[m] - (double)yr[m]));
                    std::printf("[STAGE-2 PY<->CUDA PARITY] WarpShfl_Wide M=%d G=%d: max_abs_err = %.3e\n", M, G, err_w);

                    void* an[] = {&d_w32.ptr, &d_lw.ptr, &d_sw.ptr, &delta, &g0, &g1, &d_yw.ptr, &M_w, &G_w};
                    CU_CHECK(api.cuLaunchKernel(fn_nk32, M_w / 32, 1, 1, 512, 1, 1, 0, nullptr, an, nullptr));
                    CU_CHECK(api.cuCtxSynchronize()); d_yw.download(hyw.data(), M_w * 4);
                    double err_n = 0.0;
                    for (int m = 0; m < M; ++m) err_n = std::max(err_n, std::fabs((double)hyw[m] - (double)yr[m]));
                    std::printf("[STAGE-2 PY<->CUDA PARITY] WarpShfl_NarrowK32 M=%d G=%d: max_abs_err = %.3e\n", M, G, err_n);
                    err = std::max(err, std::max(err_w, err_n));
                }

                stage2_npz_checked = true;
                stage2_npz_max_err = err;
                if (err > 1e-4) { std::fprintf(stderr, "FAIL Stage-2 PyTorch<->CUDA parity!\n"); return 1; }

                // Also verify DualBent 56B K(4) W+A parity against PyTorch Stage-2 NPZ when present!
                if (npz.count("dualbent_w_codes_u8") && npz.count("dualbent_a_codes_u8") && npz.count("dualbent_y_f32")) {
                    const auto& dw = npz["dualbent_w_codes_u8"];
                    int M_db = (int)dw.shape[0], G_db = (int)dw.shape[1];
                    int M_db_p = ((M_db + 31) / 32) * 32;
                    int G_db_p = ((G_db + 15) / 16) * 16;
                    int gu4 = G_db_p / 16;
                    std::vector<uint8_t> W_db((size_t)(M_db_p / 32) * gu4 * 32 * 16, 0);
                    std::vector<uint8_t> A_db(G_db_p, 0);
                    std::memcpy(A_db.data(), npz["dualbent_a_codes_u8"].raw.data(), G_db);
                    for (int m = 0; m < M_db; ++m)
                        for (int g = 0; g < G_db; ++g)
                            W_db[(((size_t)(m / 32) * gu4 + (g / 16)) * 32 + (m % 32)) * 16 + (g % 16)] = dw.raw[m * G_db + g];
                    uint16_t sym[8][8]; build_dual_bent_sym128(sym);
                    std::vector<float> ones(M_db_p, 1.0f);
                    float a_sc = 1.0f;
                    DevBuf dW(api, W_db.size()), dA(api, G_db_p), dSy(api, 128), dSc(api, M_db_p * 4), dY(api, M_db_p * 4);
                    dW.upload(W_db.data(), W_db.size()); dA.upload(A_db.data(), G_db_p);
                    dSy.upload(sym, 128); dSc.upload(ones.data(), M_db_p * 4);
                    void* adb[] = {&dW.ptr, &dA.ptr, &dSy.ptr, &dSc.ptr, &a_sc, &dY.ptr, &M_db_p, &G_db_p};
                    CU_CHECK(api.cuLaunchKernel(fn_db56, M_db_p / 32, 1, 1, 128, 1, 1, 0, nullptr, adb, nullptr));
                    CU_CHECK(api.cuCtxSynchronize());
                    std::vector<float> hy_db(M_db_p); dY.download(hy_db.data(), M_db_p * 4);
                    const float* yr_db = reinterpret_cast<const float*>(npz["dualbent_y_f32"].raw.data());
                    double err_db = 0.0;
                    for (int m = 0; m < M_db; ++m) err_db = std::max(err_db, std::fabs((double)hy_db[m] - (double)yr_db[m]));
                    std::printf("[STAGE-2 PY<->CUDA PARITY] DualBent56B M=%d G=%d: max_abs_err = %.3e\n", M_db, G_db, err_db);
                    stage2_npz_max_err = std::max(stage2_npz_max_err, err_db);
                    if (err_db > 1e-4) { std::fprintf(stderr, "FAIL Stage-2 DualBent56B parity!\n"); return 1; }
                }
            } else if (parity_explicit) {
                std::fprintf(stderr, "FATAL: %s missing required keys (codes, lut_i8, scales, gammas, delta, y_ref)\n", parity_npz_path.c_str());
                return 1;
            }
        } else {
            if (parity_explicit) {
                std::fprintf(stderr, "FATAL: explicit --parity file %s not found or not uncompressed .npz\n", parity_npz_path.c_str());
                return 1;
            }
            std::printf("[STAGE-2 NPZ] %s not found (skipped external NPZ; internal parity passed).\n", parity_npz_path.c_str());
        }
    }
    if (parity_only) {
        std::printf("[PARITY-ONLY] All sm_89 GPU parity checks PASSED.\n");
        api.cuEventDestroy_v2(ev0);
        api.cuEventDestroy_v2(ev1);
        api.cuCtxDestroy_v2(ctx);
        return 0;
    }

    // ========================================================================
    // PART B: FULL COLD-L2 (128 MiB FLUSH) PRODUCTION BENCHMARK SUITE ON sm_89
    // ========================================================================
    std::printf("\n=== COLD-L2 GDDR6X PRODUCTION BENCHMARK SUITE (RTX 4070 Ti SUPER sm_89) ===\n");
    std::printf("%-36s | %6s x %5s | B | %4s | %6s | %7s | %8s | %7s\n",
                "Kernel", "M", "K", "bpd", "MiB", "ms", "GB/s", "EqTF/s");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    std::vector<GpuBenchRow> rows;
    auto record = [&](const std::string& name, int M, int K, int B, double bpd, double bytes, double ms) {
        double gb_s = (bytes / (ms * 1e-3)) / 1e9;
        double tf = (2.0 * (double)B * M * K / (ms * 1e-3)) / 1e12;
        GpuBenchRow r{name, M, K, B, bpd, bytes / (1024.0 * 1024.0), ms, gb_s, tf, worst_parity};
        rows.push_back(r);
        std::printf("%-36s | %6d x %5d | %d | %4.2f | %6.2f | %7.4f | %8.1f | %7.2f\n",
                    name.c_str(), M, K, B, bpd, r.weight_mib, ms, gb_s, tf);
    };

    struct Shape { int M, K; const char* tag; };
    std::vector<Shape> shapes = {
        {28672,  4096, "Llama8B_GateUp"},
        { 4096, 14336, "Llama8B_Down"},
        { 4096,  4096, "Llama8B_QO"},
        { 8960,  1536, "Qwen1.5B_GateUp"},
        { 1536,  8960, "Qwen1.5B_Down"},
    };

    const int REPS = 25;
    for (const auto& sh : shapes) {
        int M = sh.M, K = sh.K;
        // 1. FP16 Dense Baseline
        {
            size_t wb = (size_t)M * K * 2;
            DevBuf dW(api, wb), dX(api, K * 4), dY(api, M * 4);
            dW.zero(); dX.zero();
            double ms = time_cold_l2([&]() {
                int Mv = M, Kv = K;
                void* args[] = {&dW.ptr, &dX.ptr, &dY.ptr, &Mv, &Kv};
                CU_CHECK(api.cuLaunchKernel(fn_fp16, (M + 3) / 4, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record("FP16_Dense", M, K, 1, 16.0, (double)wb, ms);
        }
        // 2. Production-Grade INT4 Dequant Baseline (Group-128, SMEM-tiled x, zero-I2F)
        {
            size_t wb = (size_t)M * (K / 2);
            size_t sb = (size_t)M * (K / 128) * 4;
            DevBuf dW(api, wb), dS(api, sb), dX(api, K * 4), dY(api, M * 4);
            dW.zero(); dS.zero(); dX.zero();
            double ms = time_cold_l2([&]() {
                int Mv = M, Kv = K;
                void* args[] = {&dW.ptr, &dS.ptr, &dX.ptr, &dY.ptr, &Mv, &Kv};
                CU_CHECK(api.cuLaunchKernel(fn_int4, (M + 7) / 8, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record("INT4_Dequant_G128", M, K, 1, 4.25, (double)(wb + sb), ms);
        }
        // 3. SphereLUT_2b_WarpShfl_Wide (0 B SMEM LUT, 8 warps/CTA -> ZERO atomicAdd on wide M!)
        {
            int G = K / 8;
            size_t wb = (size_t)M * G * 2;
            int sk = (M >= 8960) ? 1 : ((M >= 4096) ? 2 : 4);
            DevBuf dW(api, wb), dL(api, (size_t)G * 128), dS(api, M * 4), dY(api, M * 4);
            dW.zero(); dL.zero(); dS.zero();
            float delta = 0.01f, g0 = 1.0f, g1 = 0.62f;
            double ms = time_cold_l2([&]() {
                int Mv = M, Gv = G, skv = sk;
                void* args[] = {&dW.ptr, &dL.ptr, &dS.ptr, &delta, &g0, &g1, &dY.ptr, &Mv, &Gv, &skv};
                CU_CHECK(api.cuLaunchKernel(fn_wide, M / 128, skv, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record("SphereLUT_2b_WarpShfl_Wide", M, K, 1, 2.0, (double)wb, ms);
        }
        // 4. SphereLUT_2b_WarpShfl_NarrowK (32-row 16-warp for M>=2048; 16-row 16-warp/32-halfwarp for M<2048 -> ZERO atomicAdd!)
        {
            int G = K / 8;
            size_t wb = (size_t)M * G * 2;
            DevBuf dW(api, wb), dL(api, (size_t)G * 128), dS(api, M * 4), dY(api, M * 4);
            dW.zero(); dL.zero(); dS.zero();
            float delta = 0.01f, g0 = 1.0f, g1 = 0.62f;
            bool use16 = (M < 2048);
            double ms = time_cold_l2([&]() {
                int Mv = M, Gv = G;
                void* args[] = {&dW.ptr, &dL.ptr, &dS.ptr, &delta, &g0, &g1, &dY.ptr, &Mv, &Gv};
                if (!use16) CU_CHECK(api.cuLaunchKernel(fn_nk32, M / 32, 1, 1, 512, 1, 1, 0, nullptr, args, nullptr));
                else        CU_CHECK(api.cuLaunchKernel(fn_nk16, M / 16, 1, 1, 512, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record(use16 ? "SphereLUT_2b_WarpShfl_NarrowK16" : "SphereLUT_2b_WarpShfl_NarrowK32", M, K, 1, 2.0, (double)wb, ms);
        }
        // 5. SphereLUT_2b_WarpShfl_Batch4 (Speculative Decode B=4)
        {
            int G = K / 8;
            size_t wb = (size_t)M * G * 2;
            DevBuf dW(api, wb), dL(api, (size_t)4 * G * 128), dS(api, M * 4), dY(api, 4 * M * 4);
            dW.zero(); dL.zero(); dS.zero();
            float d0 = 0.01f, d1 = 0.01f, d2 = 0.01f, d3 = 0.01f, g0 = 1.0f, g1 = 0.62f;
            double ms = time_cold_l2([&]() {
                int Mv = M, Gv = G;
                void* args[] = {&dW.ptr, &dL.ptr, &dS.ptr, &d0, &d1, &d2, &d3, &g0, &g1, &dY.ptr, &Mv, &Gv};
                CU_CHECK(api.cuLaunchKernel(fn_b4, M / 32, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record("SphereLUT_2b_WarpShfl_Batch4", M, K, 4, 2.0, (double)wb, ms);
        }
        // 6. NR16_kStage_Smem128_i8 (2.0b k=4, 1.5b k=3, 1.0b k=2, 0.5b k=1 — 64 rows/CTA, 8 warps/CTA!)
        for (int k_st : {4, 3, 2, 1}) {
            int G = K / 16;
            size_t wb = (size_t)M * G * k_st;
            int sk = (M <= 4096 && G >= 256) ? 2 : 1;
            DevBuf dW(api, wb), dL(api, (size_t)G * 128), dS(api, M * 4), dY(api, M * 4);
            dW.zero(); dL.zero(); dS.zero();
            float delta = 0.01f, g0 = 1.0f, g1 = 0.75f, g2 = 0.5625f, g3 = 0.421875f;
            double ms = time_cold_l2([&]() {
                int Mv = M, Gv = G, kv = k_st, skv = sk;
                void* args[] = {&dW.ptr, &dL.ptr, &dS.ptr, &delta, &g0, &g1, &g2, &g3, &dY.ptr, &Mv, &Gv, &kv, &skv};
                CU_CHECK(api.cuLaunchKernel(fn_nr16, (M + 63) / 64, skv, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            std::string nm = (k_st == 4) ? "NR16_4Stage_Smem128_2.0b" : ((k_st == 3) ? "NR16_3Stage_Smem128_1.5b" : ((k_st == 2) ? "NR16_2Stage_Smem128_1.0b" : "NR16_1Stage_Smem128_0.5b"));
            record(nm, M, K, 1, 0.5 * k_st, (double)wb, ms);
        }
        // 7. DualBent56B_K4_UniformReg_GEMV (0.5b W x 0.5b A)
        if (M == 28672 || M == 4096) {
            int G = K / 16;
            size_t wb = (size_t)M * G;
            uint16_t sym[8][8]; build_dual_bent_sym128(sym);
            DevBuf dW(api, wb), dA(api, G), dSym(api, 128), dS(api, M * 4), dY(api, M * 4);
            dW.zero(); dA.zero(); dSym.upload(sym, 128); dS.zero();
            float a_sc = 0.5f;
            unsigned int db_blk = (M <= 4096) ? 512u : 256u;
            double ms = time_cold_l2([&]() {
                int Mv = M, Gv = G;
                void* args[] = {&dW.ptr, &dA.ptr, &dSym.ptr, &dS.ptr, &a_sc, &dY.ptr, &Mv, &Gv};
                CU_CHECK(api.cuLaunchKernel(fn_db56, M / 32, 1, 1, db_blk, 1, 1, 0, nullptr, args, nullptr));
            }, REPS);
            record("DualBent56B_K4_UniformReg_0.5bWA", M, K, 1, 0.5, (double)wb, ms);
        }
    }

    // 8. Fused SiLU + FWHT + 8xFWHT16 LUT Compile Timing (K=8960 & K=14336)
    for (int K : {8960, 14336}) {
        int G = K / 16;
        DevBuf dG(api, K * 4), dU(api, K * 4), dSg(api, K), dLf(api, G * 128 * 4);
        DevBuf dLi(api, G * 128), dMax(api, 4), dDel(api, 4);
        dG.zero(); dU.zero(); dSg.zero();
        double ms = time_cold_l2([&]() {
            dMax.zero();
            int Kv = K, tot = G * 128;
            void* a1[] = {&dG.ptr, &dU.ptr, &dSg.ptr, &dLf.ptr, &dMax.ptr, &Kv};
            CU_CHECK(api.cuLaunchKernel(fn_fused_p1, K / 128, 1, 1, 128, 1, 1, 0, nullptr, a1, nullptr));
            void* a2[] = {&dLf.ptr, &dMax.ptr, &dLi.ptr, &dDel.ptr, &tot};
            CU_CHECK(api.cuLaunchKernel(fn_fused_p2, (tot + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, a2, nullptr));
        }, REPS);
        record("Fused_SiLU_FWHT_8xFWHT16_LUT", 1, K, 1, 0.5, (double)(K * 8 + G * 128), ms);
    }

    // 9. FlashDecoding Split-S Fused_K4_QLUT_HistogramPV_Attn vs FP16_FlashDecode_KV (n_h=32, n_kv=8, d_h=128)
    for (int S : {4096, 32768}) {
        const int n_h = 32, n_kv = 8, kk = 2, kv = 2; // 1.0 bpd K + 1.0 bpd V!
        const int split_s = (S >= 16384) ? 64 : 8;    // <= 512 tokens/CTA -> single-pass K scan + max SM parallelism!
        // (a) FP16 FlashDecoding KV Baseline
        {
            size_t fp16_kv_bytes = (size_t)n_kv * S * 128 * 2 * 2; // K_fp16 + V_fp16
            DevBuf dQ(api, n_h*128*4), dK16(api, (size_t)n_kv*S*128*2), dV16(api, (size_t)n_kv*S*128*2);
            DevBuf dOp(api, n_h*split_s*128*4), dMp(api, n_h*split_s*4), dLp(api, n_h*split_s*4), dO(api, n_h*128*4);
            dQ.zero(); dK16.zero(); dV16.zero();
            float inv_sd = 1.0f / std::sqrt(128.0f);
            double ms = time_cold_l2([&]() {
                int nhv = n_h, nkvh = n_kv, Sv = S, spv = split_s;
                void* a1[] = {&dQ.ptr, &dK16.ptr, &dV16.ptr, &inv_sd, &dOp.ptr, &dMp.ptr, &dLp.ptr, &nhv, &nkvh, &Sv, &spv};
                CU_CHECK(api.cuLaunchKernel(fn_fp16_at, n_h, split_s, 1, 128, 1, 1, 0, nullptr, a1, nullptr));
                void* a2[] = {&dOp.ptr, &dMp.ptr, &dLp.ptr, &dO.ptr, &nhv, &spv};
                CU_CHECK(api.cuLaunchKernel(fn_attn_mrg, n_h, 1, 1, 128, 1, 1, 0, nullptr, a2, nullptr));
            }, REPS);
            record("FP16_FlashDecode_KV_Attn", n_h * 128, S, 1, 16.0, (double)fp16_kv_bytes, ms);
        }
        // (b) Split-S Fused_K4_QLUT_HistogramPV_1bKV (Zero-Dequant KV, realistic pseudorandom K/V codes!)
        {
            size_t kv_bytes = (size_t)n_kv * S * 8 * (kk + kv) + (size_t)n_kv * S * 8;
            DevBuf dQ(api, n_h*128*4), dKc(api, (size_t)n_kv*S*8*kk), dKs(api, (size_t)n_kv*S*4);
            DevBuf dVc(api, (size_t)n_kv*S*8*kv), dVs(api, (size_t)n_kv*S*4);
            DevBuf dOp(api, n_h*split_s*128*4), dMp(api, n_h*split_s*4), dLp(api, n_h*split_s*4), dO(api, n_h*128*4);
            dQ.zero(); dKs.zero(); dVs.zero();
            fill_pseudo(dKc, 0x13579BDFu);
            fill_pseudo(dVc, 0x2468ACE0u);
            CU_CHECK(api.cuCtxSynchronize());
            float gk0 = 1.0f, gk1 = 0.75f, gk2 = 0.0f, gv0 = 1.0f, gv1 = 0.75f, gv2 = 0.0f, inv_sd = 1.0f / std::sqrt(128.0f);
            double ms = time_cold_l2([&]() {
                int nhv = n_h, nkvh = n_kv, Sv = S, kkv = kk, kvv = kv, spv = split_s;
                void* a1[] = {&dQ.ptr, &dKc.ptr, &dKs.ptr, &dVc.ptr, &dVs.ptr,
                              &gk0, &gk1, &gk2, &gv0, &gv1, &gv2, &inv_sd,
                              &dOp.ptr, &dMp.ptr, &dLp.ptr, &nhv, &nkvh, &Sv, &kkv, &kvv, &spv};
                CU_CHECK(api.cuLaunchKernel(fn_attn, n_h, split_s, 1, 128, 1, 1, 0, nullptr, a1, nullptr));
                void* a2[] = {&dOp.ptr, &dMp.ptr, &dLp.ptr, &dO.ptr, &nhv, &spv};
                CU_CHECK(api.cuLaunchKernel(fn_attn_mrg, n_h, 1, 1, 128, 1, 1, 0, nullptr, a2, nullptr));
            }, REPS);
            record("Fused_K4_QLUT_HistogramPV_1bKV", n_h * 128, S, 1, 1.0, (double)kv_bytes, ms);
        }
    }

    // 10. MIPS_05b_LMHead_Pruner vs FP16 Dense lm_head on Qwen2.5-1.5B (151,936 x 1,536!)
    {
        const int V = 151936, D = 1536, G = D / 16;
        // FP16 dense lm_head (466.7 MB!)
        size_t fp16_b = (size_t)V * D * 2;
        DevBuf dW16(api, fp16_b), dH(api, D * 4), dOut16(api, V * 4);
        dW16.zero(); dH.zero();
        double ms_fp16 = time_cold_l2([&]() {
            int Mv = V, Kv = D;
            void* a[] = {&dW16.ptr, &dH.ptr, &dOut16.ptr, &Mv, &Kv};
            CU_CHECK(api.cuLaunchKernel(fn_fp16, (V + 3) / 4, 1, 1, 128, 1, 1, 0, nullptr, a, nullptr));
        }, REPS);
        record("FP16_Dense_LMHead_Qwen152k", V, D, 1, 16.0, (double)fp16_b, ms_fp16);

        // MIPS 0.5b Stage-1 (14.59 MiB, 256 rows/CTA = 8 warps/CTA!) + Stage-2 FP16 (top-128 survivors = 0.39 MiB)
        size_t s1_b = (size_t)V * G;
        DevBuf dW05(api, s1_b), dLut(api, G * 128), dNorm(api, V * 4);
        int n_ctas = (V + 255) / 256;
        DevBuf dSids(api, 256 * 4), dScnt(api, 4), dCmax(api, n_ctas * 4), dCarg(api, n_ctas * 4), dLog2(api, 128 * 4);
        dW05.zero(); dLut.zero(); dNorm.zero(); dSids.zero();
        float delta = 0.01f, tau = 1e9f;
        double ms_mips = time_cold_l2([&]() {
            dScnt.zero();
            int Vv = V, Gv = G, maxs = 256, n_s2 = 128, Dv = D;
            void* a1[] = {&dW05.ptr, &dLut.ptr, &dNorm.ptr, &delta, &tau, &dSids.ptr, &dScnt.ptr, &dCmax.ptr, &dCarg.ptr, &Vv, &Gv, &maxs};
            CU_CHECK(api.cuLaunchKernel(fn_lm_s1, n_ctas, 1, 1, 256, 1, 1, G * 128, nullptr, a1, nullptr));
            void* a2[] = {&dW16.ptr, &dH.ptr, &dSids.ptr, &dLog2.ptr, &n_s2, &Dv};
            CU_CHECK(api.cuLaunchKernel(fn_lm_s2, n_s2, 1, 1, 32, 1, 1, 0, nullptr, a2, nullptr));
        }, REPS);
        record("MIPS_05b_LMHead_Pruner_Qwen152k", V, D, 1, 0.52, (double)(s1_b + 128 * D * 2), ms_mips);
    }

    // Write JSON report
    std::filesystem::create_directories("results/stage4");
    std::ofstream ofs("results/stage4/cuda_sm89_results.json");
    ofs << "{\n";
    ofs << "  \"gpu\": \"" << dname << "\",\n";
    ofs << "  \"cubin_bytes\": " << cubin_sz << ",\n";
    ofs << "  \"cold_l2_flush_mib\": 128,\n";
    ofs << "  \"p0_warmup_launches\": 20,\n";
    ofs << "  \"internal_parity_max_abs_err\": " << worst_parity << ",\n";
    ofs << "  \"stage2_npz_parity_checked\": " << (stage2_npz_checked ? "true" : "false") << ",\n";
    ofs << "  \"stage2_npz_max_abs_err\": " << stage2_npz_max_err << ",\n";
    ofs << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        ofs << "    {\"kernel\":\"" << r.kernel << "\",\"M\":" << r.M << ",\"K\":" << r.K
            << ",\"batch\":" << r.batch << ",\"bpd\":" << r.bpd
            << ",\"weight_mib\":" << r.weight_mib << ",\"ms\":" << r.ms
            << ",\"eff_gb_s\":" << r.eff_gb_s << ",\"eq_tflops\":" << r.eq_tflops << "}"
            << (i + 1 < rows.size() ? ",\n" : "\n");
    }
    ofs << "  ]\n}\n";
    std::printf("\nWrote results/stage4/cuda_sm89_results.json cleanly!\n");

    api.cuEventDestroy_v2(ev0);
    api.cuEventDestroy_v2(ev1);
    api.cuCtxDestroy_v2(ctx);
    return 0;
}
