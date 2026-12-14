#pragma once

#include "slm_format.hpp"
#include "spherelut_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace slm {

// ============================================================================
// Minimal CUDA Driver API + NVRTC 13.0 Dynamic Loader (Zero CUDA SDK headers!)
// ============================================================================
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUgraph = void*;
using CUgraphExec = void*;
using CUdeviceptr = unsigned long long;

using nvrtcResult = int;
using nvrtcProgram = void*;

struct CudaDriverApi {
#ifdef _WIN32
    HMODULE h_cuda = nullptr;
#else
    void* h_cuda = nullptr;
#endif
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
    CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    // CUDA Graphs (optional; gracefully checked)
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;

    void load() {
#ifdef _WIN32
        if (h_cuda) return;
        h_cuda = LoadLibraryA("nvcuda.dll");
        if (!h_cuda) throw std::runtime_error("Failed to load nvcuda.dll");
        auto req = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(h_cuda, name));
            if (!fn) throw std::runtime_error(std::string("Missing nvcuda.dll export: ") + name);
        };
        auto opt = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(h_cuda, name));
        };
        req(cuInit, "cuInit");
        req(cuDeviceGet, "cuDeviceGet");
        req(cuDeviceGetName, "cuDeviceGetName");
        req(cuCtxCreate_v2, "cuCtxCreate_v2");
        req(cuCtxDestroy_v2, "cuCtxDestroy_v2");
        req(cuModuleLoadDataEx, "cuModuleLoadDataEx");
        req(cuModuleUnload, "cuModuleUnload");
        req(cuModuleGetFunction, "cuModuleGetFunction");
        req(cuMemAlloc_v2, "cuMemAlloc_v2");
        req(cuMemFree_v2, "cuMemFree_v2");
        req(cuMemGetInfo_v2, "cuMemGetInfo_v2");
        req(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
        req(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");
        req(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
        req(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
        req(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2");
        req(cuMemsetD8Async, "cuMemsetD8Async");
        req(cuStreamCreate, "cuStreamCreate");
        req(cuStreamDestroy_v2, "cuStreamDestroy_v2");
        req(cuStreamSynchronize, "cuStreamSynchronize");
        req(cuLaunchKernel, "cuLaunchKernel");
        opt(cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2");
        opt(cuStreamEndCapture, "cuStreamEndCapture");
        opt(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        opt(cuGraphLaunch, "cuGraphLaunch");
        opt(cuGraphDestroy, "cuGraphDestroy");
        opt(cuGraphExecDestroy, "cuGraphExecDestroy");
#else
        if (h_cuda) return;
        h_cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h_cuda) h_cuda = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
        if (!h_cuda) {
            const char* err = dlerror();
            throw std::runtime_error(std::string("Failed to load libcuda.so.1: ") + (err ? err : "not found"));
        }
        auto req = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h_cuda, name));
            if (!fn) throw std::runtime_error(std::string("Missing libcuda.so export: ") + name);
        };
        auto opt = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(h_cuda, name));
        };
        req(cuInit, "cuInit");
        req(cuDeviceGet, "cuDeviceGet");
        req(cuDeviceGetName, "cuDeviceGetName");
        req(cuCtxCreate_v2, "cuCtxCreate_v2");
        req(cuCtxDestroy_v2, "cuCtxDestroy_v2");
        req(cuModuleLoadDataEx, "cuModuleLoadDataEx");
        req(cuModuleUnload, "cuModuleUnload");
        req(cuModuleGetFunction, "cuModuleGetFunction");
        req(cuMemAlloc_v2, "cuMemAlloc_v2");
        req(cuMemFree_v2, "cuMemFree_v2");
        req(cuMemGetInfo_v2, "cuMemGetInfo_v2");
        req(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
        req(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");
        req(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync_v2");
        req(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync_v2");
        req(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync_v2");
        req(cuMemsetD8Async, "cuMemsetD8Async");
        req(cuStreamCreate, "cuStreamCreate");
        req(cuStreamDestroy_v2, "cuStreamDestroy_v2");
        req(cuStreamSynchronize, "cuStreamSynchronize");
        req(cuLaunchKernel, "cuLaunchKernel");
        opt(cuStreamBeginCapture_v2, "cuStreamBeginCapture_v2");
        opt(cuStreamEndCapture, "cuStreamEndCapture");
        opt(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        opt(cuGraphLaunch, "cuGraphLaunch");
        opt(cuGraphDestroy, "cuGraphDestroy");
        opt(cuGraphExecDestroy, "cuGraphExecDestroy");
#endif
    }

    bool has_graphs() const {
        return cuStreamBeginCapture_v2 && cuStreamEndCapture && cuGraphInstantiateWithFlags &&
               cuGraphLaunch && cuGraphDestroy && cuGraphExecDestroy;
    }
};

inline void cu_check(CUresult r, const char* what) {
    if (r != 0) {
        throw std::runtime_error(std::string("CUDA Driver API error ") + std::to_string(r) + " at " + what);
    }
}

// Pure-CPU NVRTC 13.0 compiler (ZERO GPU context/allocation! Safe in Phase 1!)
inline std::vector<char> compile_sm89_cubin_nvrtc(
    const std::filesystem::path& cu_path,
    std::string* out_log = nullptr,
    const std::string& custom_nvrtc_dir = ""
) {
#ifdef _WIN32
    std::vector<std::filesystem::path> search_dirs;
    if (!custom_nvrtc_dir.empty()) search_dirs.emplace_back(custom_nvrtc_dir);
    auto read_env = [](const char* name) -> std::string {
        char buf[MAX_PATH * 4]{};
        DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
        return (n > 0 && n < sizeof(buf)) ? std::string(buf, n) : std::string();
    };
    if (auto env_d = read_env("SPHERELUT_NVRTC_DIR"); !env_d.empty()) search_dirs.emplace_back(env_d);
    if (auto local_app = read_env("LOCALAPPDATA"); !local_app.empty()) {
        search_dirs.emplace_back(std::filesystem::path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13");
        search_dirs.emplace_back(std::filesystem::path(local_app) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12");
    }
    if (auto cuda_path = read_env("CUDA_PATH"); !cuda_path.empty()) {
        search_dirs.emplace_back(std::filesystem::path(cuda_path) / "bin");
    }

    HMODULE h_builtins = nullptr;
    HMODULE h_nvrtc = nullptr;
    std::string chosen_dir;

    for (const auto& d : search_dirs) {
        if (!std::filesystem::exists(d)) continue;
        std::string ds = d.string();
        SetDllDirectoryA(ds.c_str());
        // Preload builtins first (strict NVRTC 13.0 Windows invariant!)
        if (std::filesystem::exists(d / "nvrtc-builtins64_130.dll")) {
            h_builtins = LoadLibraryA((d / "nvrtc-builtins64_130.dll").string().c_str());
            h_nvrtc = LoadLibraryA((d / "nvrtc64_130_0.dll").string().c_str());
        } else if (std::filesystem::exists(d / "nvrtc-builtins64_124.dll")) {
            h_builtins = LoadLibraryA((d / "nvrtc-builtins64_124.dll").string().c_str());
            h_nvrtc = LoadLibraryA((d / "nvrtc64_120_0.dll").string().c_str());
        }
        if (h_nvrtc) {
            chosen_dir = ds;
            break;
        }
    }
    if (!h_nvrtc) {
        throw std::runtime_error("Failed to locate Ollama NVRTC DLLs (nvrtc64_130_0.dll / nvrtc-builtins64_130.dll)");
    }
    (void)h_builtins;

    using FnCreate = nvrtcResult (*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
    using FnDestroy = nvrtcResult (*)(nvrtcProgram*);
    using FnCompile = nvrtcResult (*)(nvrtcProgram, int, const char* const*);
    using FnLogSz = nvrtcResult (*)(nvrtcProgram, size_t*);
    using FnLog = nvrtcResult (*)(nvrtcProgram, char*);
    using FnCubinSz = nvrtcResult (*)(nvrtcProgram, size_t*);
    using FnCubin = nvrtcResult (*)(nvrtcProgram, char*);
    using FnErrStr = const char* (*)(nvrtcResult);

    auto pCreate = reinterpret_cast<FnCreate>(GetProcAddress(h_nvrtc, "nvrtcCreateProgram"));
    auto pDestroy = reinterpret_cast<FnDestroy>(GetProcAddress(h_nvrtc, "nvrtcDestroyProgram"));
    auto pCompile = reinterpret_cast<FnCompile>(GetProcAddress(h_nvrtc, "nvrtcCompileProgram"));
    auto pLogSz = reinterpret_cast<FnLogSz>(GetProcAddress(h_nvrtc, "nvrtcGetProgramLogSize"));
    auto pLog = reinterpret_cast<FnLog>(GetProcAddress(h_nvrtc, "nvrtcGetProgramLog"));
    auto pCubinSz = reinterpret_cast<FnCubinSz>(GetProcAddress(h_nvrtc, "nvrtcGetCUBINSize"));
    auto pCubin = reinterpret_cast<FnCubin>(GetProcAddress(h_nvrtc, "nvrtcGetCUBIN"));
    auto pErrStr = reinterpret_cast<FnErrStr>(GetProcAddress(h_nvrtc, "nvrtcGetErrorString"));

    std::ifstream ifs(cu_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open CUDA kernel source: " + cu_path.string());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    nvrtcProgram prog = nullptr;
    nvrtcResult r = pCreate(&prog, src.c_str(), cu_path.filename().string().c_str(), 0, nullptr, nullptr);
    if (r != 0) {
        throw std::runtime_error(std::string("nvrtcCreateProgram failed: ") + (pErrStr ? pErrStr(r) : std::to_string(r)));
    }

    // Strict NVRTC 13.0 invariant: omit -O3 (causes rc=5)! Keep exact IEEE FP32 (no --use_fast_math) for <1e-5 parity!
    std::string arch_opt = "--gpu-architecture=sm_89";
    if (auto env_arch = read_env("SPHERELUT_CUDA_ARCH"); !env_arch.empty()) {
        arch_opt = "--gpu-architecture=" + env_arch;
    }
    const char* opts[] = {arch_opt.c_str()};
    r = pCompile(prog, 1, opts);

    size_t log_sz = 0;
    pLogSz(prog, &log_sz);
    std::string log_str(log_sz, '\0');
    if (log_sz > 1) pLog(prog, log_str.data());
    if (out_log) *out_log = log_str;

    if (r != 0) {
        pDestroy(&prog);
        throw std::runtime_error(std::string("NVRTC compile failed (rc=") + std::to_string(r) + "):\n" + log_str);
    }

    size_t cubin_sz = 0;
    r = pCubinSz(prog, &cubin_sz);
    if (r != 0 || cubin_sz == 0) {
        pDestroy(&prog);
        throw std::runtime_error("nvrtcGetCUBINSize failed");
    }
    std::vector<char> cubin(cubin_sz);
    r = pCubin(prog, cubin.data());
    pDestroy(&prog);
    if (r != 0) throw std::runtime_error("nvrtcGetCUBIN failed");
    return cubin;
#else
    auto read_env = [](const char* name) -> std::string {
        const char* v = std::getenv(name);
        return v ? std::string(v) : std::string();
    };
    std::vector<std::filesystem::path> search_dirs;
    if (!custom_nvrtc_dir.empty()) search_dirs.emplace_back(custom_nvrtc_dir);
    if (auto env_d = read_env("SPHERELUT_NVRTC_DIR"); !env_d.empty()) search_dirs.emplace_back(env_d);
    if (auto cuda_h = read_env("CUDA_HOME"); !cuda_h.empty()) search_dirs.emplace_back(std::filesystem::path(cuda_h) / "lib64");
    if (auto cuda_p = read_env("CUDA_PATH"); !cuda_p.empty()) search_dirs.emplace_back(std::filesystem::path(cuda_p) / "lib64");
    search_dirs.emplace_back("/usr/local/lib/ollama/cuda_v13");
    search_dirs.emplace_back("/usr/local/lib/ollama/cuda_v12");
    search_dirs.emplace_back("/usr/local/cuda/lib64");
    search_dirs.emplace_back("/usr/lib/x86_64-linux-gnu");
    search_dirs.emplace_back("/usr/lib/aarch64-linux-gnu");

    void* h_builtins = nullptr;
    void* h_nvrtc = nullptr;
    static const char* kBuiltinNames[] = {
        "libnvrtc-builtins.so.13.0", "libnvrtc-builtins.so.12.4", "libnvrtc-builtins.so.12.0", "libnvrtc-builtins.so"
    };
    static const char* kNvrtcNames[] = {
        "libnvrtc.so.13.0", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"
    };

    for (const auto& d : search_dirs) {
        if (!std::filesystem::exists(d)) continue;
        for (const char* bn : kBuiltinNames) {
            auto bp = d / bn;
            if (std::filesystem::exists(bp)) {
                h_builtins = dlopen(bp.c_str(), RTLD_NOW | RTLD_GLOBAL);
                if (h_builtins) break;
            }
        }
        for (const char* nn : kNvrtcNames) {
            auto np = d / nn;
            if (std::filesystem::exists(np)) {
                h_nvrtc = dlopen(np.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (h_nvrtc) break;
            }
        }
        if (h_nvrtc) break;
    }
    if (!h_nvrtc) {
        for (const char* nn : kNvrtcNames) {
            h_nvrtc = dlopen(nn, RTLD_NOW | RTLD_LOCAL);
            if (h_nvrtc) break;
        }
    }
    if (!h_nvrtc) {
        throw std::runtime_error("Failed to locate libnvrtc.so (install CUDA/Ollama NVRTC or set SPHERELUT_NVRTC_DIR)");
    }
    (void)h_builtins;

    using FnCreate = nvrtcResult (*)(nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
    using FnDestroy = nvrtcResult (*)(nvrtcProgram*);
    using FnCompile = nvrtcResult (*)(nvrtcProgram, int, const char* const*);
    using FnLogSz = nvrtcResult (*)(nvrtcProgram, size_t*);
    using FnLog = nvrtcResult (*)(nvrtcProgram, char*);
    using FnCubinSz = nvrtcResult (*)(nvrtcProgram, size_t*);
    using FnCubin = nvrtcResult (*)(nvrtcProgram, char*);
    using FnErrStr = const char* (*)(nvrtcResult);

    auto pCreate = reinterpret_cast<FnCreate>(dlsym(h_nvrtc, "nvrtcCreateProgram"));
    auto pDestroy = reinterpret_cast<FnDestroy>(dlsym(h_nvrtc, "nvrtcDestroyProgram"));
    auto pCompile = reinterpret_cast<FnCompile>(dlsym(h_nvrtc, "nvrtcCompileProgram"));
    auto pLogSz = reinterpret_cast<FnLogSz>(dlsym(h_nvrtc, "nvrtcGetProgramLogSize"));
    auto pLog = reinterpret_cast<FnLog>(dlsym(h_nvrtc, "nvrtcGetProgramLog"));
    auto pCubinSz = reinterpret_cast<FnCubinSz>(dlsym(h_nvrtc, "nvrtcGetCUBINSize"));
    auto pCubin = reinterpret_cast<FnCubin>(dlsym(h_nvrtc, "nvrtcGetCUBIN"));
    auto pErrStr = reinterpret_cast<FnErrStr>(dlsym(h_nvrtc, "nvrtcGetErrorString"));

    std::ifstream ifs(cu_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open CUDA kernel source: " + cu_path.string());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();

    nvrtcProgram prog = nullptr;
    nvrtcResult r = pCreate(&prog, src.c_str(), cu_path.filename().string().c_str(), 0, nullptr, nullptr);
    if (r != 0) {
        throw std::runtime_error(std::string("nvrtcCreateProgram failed: ") + (pErrStr ? pErrStr(r) : std::to_string(r)));
    }

    std::string arch_opt = "--gpu-architecture=sm_89";
    if (auto env_arch = read_env("SPHERELUT_CUDA_ARCH"); !env_arch.empty()) {
        arch_opt = "--gpu-architecture=" + env_arch;
    }
    const char* opts[] = {arch_opt.c_str()};
    r = pCompile(prog, 1, opts);

    size_t log_sz = 0;
    pLogSz(prog, &log_sz);
    std::string log_str(log_sz, '\0');
    if (log_sz > 1) pLog(prog, log_str.data());
    if (out_log) *out_log = log_str;

    if (r != 0) {
        pDestroy(&prog);
        throw std::runtime_error(std::string("NVRTC compile failed (rc=") + std::to_string(r) + "):\n" + log_str);
    }

    size_t cubin_sz = 0;
    r = pCubinSz(prog, &cubin_sz);
    if (r != 0 || cubin_sz == 0) {
        pDestroy(&prog);
        throw std::runtime_error("nvrtcGetCUBINSize failed");
    }
    std::vector<char> cubin(cubin_sz);
    r = pCubin(prog, cubin.data());
    pDestroy(&prog);
    if (r != 0) throw std::runtime_error("nvrtcGetCUBIN failed");
    return cubin;
#endif
}

// ============================================================================
// GPU Repacked Projection & Layer Structs
// ============================================================================
struct GpuPackedProj {
    int M = 0;
    int K = 0;
    int n_grp = 0;
    int m_stages = 0;
    int d_block = 8;
    int split_k = 1;
    CUdeviceptr d_codes = 0;   // [M_tiles32, n_grp, m_stages, 32] of uint4 (d=8) or uint2 (d=16)
    CUdeviceptr d_scales = 0;  // [M_tiles32, n_grp, 32] of uint8
    CUdeviceptr d_bias = 0;    // [M] of float, or 0
    size_t vram_bytes = 0;
};

struct GpuLayer {
    CUdeviceptr d_norm_attn = 0;
    CUdeviceptr d_norm_mlp = 0;
    CUdeviceptr d_k_bias = 0;  // [H_kv * d_h] or 0 (for kvhist20 analytical RoPE(k_bias, s))
    GpuPackedProj qkv;
    GpuPackedProj o_proj;
    GpuPackedProj gate_up;
    GpuPackedProj down;
};

// ============================================================================
// Standalone CUDA sm_89 Inference Engine
// ============================================================================
class CudaSm89Engine final : public InferenceEngine {
public:
    CudaSm89Engine(const SlmFile& slm, const RunOptions& opts, const std::filesystem::path& cu_source_path)
        : slm_(slm), opts_(opts), hdr_(slm.header()) {
        auto t0 = std::chrono::steady_clock::now();

        num_layers_ = static_cast<int>(hdr_.num_layers);
        hidden_size_ = static_cast<int>(hdr_.hidden_size);
        inter_size_ = static_cast<int>(hdr_.intermediate_size);
        num_q_heads_ = static_cast<int>(hdr_.num_q_heads);
        num_kv_heads_ = static_cast<int>(hdr_.num_kv_heads);
        head_dim_ = static_cast<int>(hdr_.head_dim);
        vocab_size_ = static_cast<int>(hdr_.vocab_size);
        d_block_ = static_cast<int>(hdr_.d_block);
        m_stages_ = static_cast<int>(hdr_.m_stages);
        group_size_ = static_cast<int>(hdr_.group_size);
        mlp_fwht_block_ = static_cast<int>(hdr_.mlp_fwht_block);
        exact_k4_fwht_ = (hdr_.flags & kFlagExactK4Fwht) != 0;
        max_ctx_ = std::max(64, opts.max_context);
        use_kvhist20_ = (opts.kv_mode == "kvhist20");
        use_mips10_ = (opts.head_mode == "mips10");

        if (use_kvhist20_ && !(hdr_.flags & kFlagHasKvHist)) {
            throw std::runtime_error("SLM file lacks kvhist20 metadata");
        }
        if (use_mips10_ && !(hdr_.flags & kFlagHasMips)) {
            throw std::runtime_error("SLM file lacks mips10 index");
        }

        // 1. Compile sm_89 CUBIN via NVRTC 13.0 (before touching device)
        std::string nvrtc_log;
        std::vector<char> cubin = compile_sm89_cubin_nvrtc(cu_source_path, &nvrtc_log);

        // 2. Init CUDA Driver API & Context
        cu_.load();
        cu_check(cu_.cuInit(0), "cuInit");
        cu_check(cu_.cuDeviceGet(&dev_, 0), "cuDeviceGet");
        char dev_name[128] = {};
        cu_.cuDeviceGetName(dev_name, sizeof(dev_name), dev_);
        cu_check(cu_.cuCtxCreate_v2(&ctx_, 0, dev_), "cuCtxCreate_v2");
        cu_check(cu_.cuStreamCreate(&stream_, 0), "cuStreamCreate");

        size_t free_before = 0, total_vram = 0;
        cu_.cuMemGetInfo_v2(&free_before, &total_vram);

        // 3. Load CUBIN module & resolve all kernel functions
        cu_check(cu_.cuModuleLoadDataEx(&mod_, cubin.data(), 0, nullptr, nullptr), "cuModuleLoadDataEx");
        auto get_fn = [&](CUfunction& fn, const char* name) {
            cu_check(cu_.cuModuleGetFunction(&fn, mod_, name), name);
        };
        get_fn(fn_rmsnorm_, "rmsnorm_f32_kernel");
        get_fn(fn_lut_generic_, "build_lut_generic_f32_kernel");
        get_fn(fn_lut_k4_, "build_lut_k4_fwht_f32_kernel");
        get_fn(fn_gemv_ms8d_, "gemv_ms8d_g128_kernel");
        get_fn(fn_gemv_k4_, "gemv_k4_g128_kernel");
        get_fn(fn_reduce_splitk_, "reduce_splitk_kernel");
        get_fn(fn_gemm_ms8d_batch_, "gemm_ms8d_g128_batch_kernel");
        get_fn(fn_gemm_k4_batch_, "gemm_k4_g128_batch_kernel");
        get_fn(fn_f32_to_fp16_gscale_, "f32_to_fp16_group_scale_kernel");
        get_fn(fn_gemm_ms8d_wmma_, "gemm_ms8d_g128_wmma_kernel");
        get_fn(fn_gemm_k4_wmma_, "gemm_k4_g128_wmma_kernel");
        get_fn(fn_swiglu_fwht_, "swiglu_fwht_mlp_kernel");
        get_fn(fn_signs_fwht_only_, "apply_signs_fwht_only_kernel");
        get_fn(fn_rope_kv_single_, "rope_write_kv_fp16_single_kernel");
        get_fn(fn_rope_kv_batch_, "rope_write_kv_fp16_batch_kernel");
        get_fn(fn_flash_split_, "gqa_flash_decode_fp16_split_kernel");
        get_fn(fn_flash_reduce_, "gqa_flash_decode_fp16_reduce_kernel");
        get_fn(fn_prefill_fp16_, "gqa_prefill_fp16_kernel");
        get_fn(fn_rope_kvhist_single_, "rope_write_kvhist20_single_kernel");
        get_fn(fn_rope_kvhist_batch_, "rope_write_kvhist20_batch_kernel");
        get_fn(fn_kvhist_flash_split_, "gqa_kvhist20_flash_split_kernel");
        get_fn(fn_prefill_kvhist_, "gqa_prefill_kvhist20_kernel");
        get_fn(fn_lm_head_bf16_, "lm_head_bf16_gemv_kernel");
        get_fn(fn_argmax_s1_, "argmax_stage1_kernel");
        get_fn(fn_argmax_s2_, "argmax_stage2_kernel");
        get_fn(fn_mips_prep_, "mips_prepare_query_kernel");
        get_fn(fn_zero_floats_, "zero_floats_kernel");
        get_fn(fn_mips_s1_, "mips_stage1_scan_topk_kernel");
        get_fn(fn_mips_s2_, "mips_stage2_rerank_bf16_kernel");
        get_fn(fn_mips_s2_argmax_, "mips_stage2_argmax_kernel");

        // 4. Keep embed_tokens on host (saves 1.015 GiB VRAM on 7B; 14 KiB H2D/tok takes ~2 us!)
        embed_bf16_host_ = reinterpret_cast<const uint16_t*>(slm.get_tensor("embed_tokens.weight").data);

        // Upload shared buffers
        d_shared_cb_ = upload_tensor("shared_codebook");
        d_shared_gammas_ = upload_tensor("shared_gammas");
        d_signs_mlp_ = upload_tensor("signs_mlp");
        d_final_norm_ = upload_tensor("model.norm.weight");
        d_lm_head_bf16_ = upload_tensor("lm_head.weight");

        // 5. Repack & upload all layers into GPU-coalesced uint4/uint2 tiles
        auto t_rep0 = std::chrono::steady_clock::now();
        layers_.resize(num_layers_);
        for (int l = 0; l < num_layers_; ++l) {
            auto& ly = layers_[l];
            std::string pfx = "L" + std::to_string(l) + ".";
            ly.d_norm_attn = upload_tensor(pfx + "norm_attn");
            ly.d_norm_mlp = upload_tensor(pfx + "norm_mlp");
            if (slm.has_tensor(pfx + "k.bias")) {
                ly.d_k_bias = upload_tensor(pfx + "k.bias");
            }
            upload_fused_proj({pfx + "q", pfx + "k", pfx + "v"}, hidden_size_, ly.qkv);
            upload_fused_proj({pfx + "o"}, hidden_size_, ly.o_proj);
            upload_fused_proj({pfx + "gate", pfx + "up"}, hidden_size_, ly.gate_up);
            upload_fused_proj({pfx + "down"}, inter_size_, ly.down);
        }

        // Optional KV-hist 2.0b tables
        if (use_kvhist20_) {
            kv_sink_tokens_ = static_cast<int>(hdr_.kv_sink_tokens);
            d_kv_cb_ = upload_tensor("kv.codebook");
            const auto& kg_tv = slm.get_tensor("kv.gammas");
            const float* kg = reinterpret_cast<const float*>(kg_tv.data);
            kv_g0_ = kg[0];
            kv_g1_ = kg[1];
        }

        // Optional OptLR32 1.0b MIPS index
        if (use_mips10_) {
            mips_rank_ = static_cast<int>(hdr_.mips_rank);
            mips_k_stages_ = static_cast<int>(hdr_.mips_k_stages);
            d_mips_mu_ = upload_tensor("mips.mu");
            d_mips_lr_B_ = upload_tensor("mips.lr_B");
            d_mips_lr_P_i8_ = upload_tensor("mips.lr_P_i8");
            d_mips_lr_P_sc_ = upload_tensor("mips.lr_P_scale");
            d_mips_rot_signs_ = upload_tensor("mips.rot_signs");
            d_mips_row_beta_ = upload_tensor("mips.row_beta");
            const auto& mg_tv = slm.get_tensor("mips.gammas");
            const float* mg = reinterpret_cast<const float*>(mg_tv.data);
            mips_g0_ = mg[0];
            mips_g1_ = (mips_k_stages_ >= 2) ? mg[1] : 0.0f;

            // Repack mips.codes [V, D/16, 2] -> [V_tiles32, D/128, 2, 32] of uint2 (8 bytes/stage = 100% coalesced!)
            const auto& mc_tv = slm.get_tensor("mips.codes");
            const uint8_t* raw_mc = mc_tv.data;
            int n_grp_m = hidden_size_ / 128;
            int g_cnt_m = hidden_size_ / 16;
            int V_tiles32 = (vocab_size_ + 31) / 32;
            std::vector<uint8_t> tiled(static_cast<size_t>(V_tiles32) * n_grp_m * mips_k_stages_ * 32 * 8, 0);
            for (int v = 0; v < vocab_size_; ++v) {
                int mt = v >> 5;
                int lane = v & 31;
                const uint8_t* src_v = raw_mc + static_cast<size_t>(v) * g_cnt_m * mips_k_stages_;
                for (int g = 0; g < n_grp_m; ++g) {
                    for (int st = 0; st < mips_k_stages_; ++st) {
                        uint8_t* dst8 = tiled.data()
                            + ((((static_cast<size_t>(mt) * n_grp_m + g) * mips_k_stages_ + st) * 32 + lane) * 8);
                        for (int b = 0; b < 8; ++b) {
                            dst8[b] = src_v[(g * 8 + b) * mips_k_stages_ + st];
                        }
                    }
                }
            }
            d_mips_codes_ = alloc_and_upload(tiled.data(), tiled.size());
        }
        auto t_rep1 = std::chrono::steady_clock::now();

        // 6. Upload exact double-precision RoPE tables
        const int half_d = head_dim_ / 2;
        std::vector<float> rcos(static_cast<size_t>(max_ctx_) * half_d);
        std::vector<float> rsin(static_cast<size_t>(max_ctx_) * half_d);
        std::vector<double> inv_freq(half_d);
        for (int i = 0; i < half_d; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                         static_cast<double>(2 * i) / static_cast<double>(head_dim_));
        }
        for (int p = 0; p < max_ctx_; ++p) {
            for (int i = 0; i < half_d; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                rcos[static_cast<size_t>(p) * half_d + i] = static_cast<float>(std::cos(ang));
                rsin[static_cast<size_t>(p) * half_d + i] = static_cast<float>(std::sin(ang));
            }
        }
        d_rope_cos_ = alloc_and_upload(rcos.data(), rcos.size() * sizeof(float));
        d_rope_sin_ = alloc_and_upload(rsin.data(), rsin.size() * sizeof(float));
        if (use_kvhist20_) {
            // Upload coalesced transposed [half_d, max_ctx] FP32 RoPE tables (exact on ||k_bias||=414, 100% coalesced!)
            std::vector<float> rcos_T(static_cast<size_t>(half_d) * max_ctx_);
            std::vector<float> rsin_T(static_cast<size_t>(half_d) * max_ctx_);
            for (int i = 0; i < half_d; ++i) {
                for (int p = 0; p < max_ctx_; ++p) {
                    rcos_T[static_cast<size_t>(i) * max_ctx_ + p] = rcos[static_cast<size_t>(p) * half_d + i];
                    rsin_T[static_cast<size_t>(i) * max_ctx_ + p] = rsin[static_cast<size_t>(p) * half_d + i];
                }
            }
            d_rope_cos_T_ = alloc_and_upload(rcos_T.data(), rcos_T.size() * sizeof(float));
            d_rope_sin_T_ = alloc_and_upload(rsin_T.data(), rsin_T.size() * sizeof(float));
        }

        // 7. Allocate KV caches on GPU
        size_t kv_bytes = 0;
        if (!use_kvhist20_) {
            kv_layer_elems_ = static_cast<size_t>(num_kv_heads_) * max_ctx_ * head_dim_;
            size_t total_kv_bytes = static_cast<size_t>(num_layers_) * kv_layer_elems_ * sizeof(uint16_t);
            d_k_cache_ = alloc_gpu(total_kv_bytes);
            d_v_cache_ = alloc_gpu(total_kv_bytes);
            kv_bytes = total_kv_bytes * 2;
        } else {
            kv_sink_layer_elems_ = static_cast<size_t>(num_kv_heads_) * kv_sink_tokens_ * head_dim_;
            kv_code_layer_elems_ = static_cast<size_t>(num_kv_heads_) * max_ctx_ * 32;
            kv_sc_layer_elems_ = static_cast<size_t>(num_kv_heads_) * max_ctx_;
            size_t sink_b = static_cast<size_t>(num_layers_) * kv_sink_layer_elems_ * sizeof(uint16_t);
            size_t code_b = static_cast<size_t>(num_layers_) * kv_code_layer_elems_;
            size_t sc_b = static_cast<size_t>(num_layers_) * kv_sc_layer_elems_ * sizeof(uint16_t);
            d_k_sink_ = alloc_gpu(sink_b);
            d_v_sink_ = alloc_gpu(sink_b);
            d_k_codes_ = alloc_gpu(code_b);
            d_v_codes_ = alloc_gpu(code_b);
            d_k_scales_ = alloc_gpu(sc_b);
            d_v_scales_ = alloc_gpu(sc_b);
            kv_bytes = sink_b * 2 + code_b * 2 + sc_b * 2;
        }

        // 8. Allocate scratch workspace (supports up to BT=128 WMMA prefill, BT=16 LUT prefill, split_k, FlashDecoding, MIPS!)
        const int BT_max = kPrefillChunkWmma;
        const int BT_lut_max = kPrefillChunkLut;
        const int max_K = std::max(hidden_size_, inter_size_);
        const int max_M = std::max(2 * inter_size_, (num_q_heads_ + 2 * num_kv_heads_) * head_dim_);
        const int max_blocks = max_K / d_block_;
        const int max_n_grp = max_K / group_size_;
        d_h_ = alloc_gpu(static_cast<size_t>(BT_max) * hidden_size_ * sizeof(float));
        d_norm_ = alloc_gpu(static_cast<size_t>(BT_max) * hidden_size_ * sizeof(float));
        d_qkv_ = alloc_gpu(static_cast<size_t>(BT_max) * (num_q_heads_ + 2 * num_kv_heads_) * head_dim_ * sizeof(float));
        d_attn_out_ = alloc_gpu(static_cast<size_t>(BT_max) * hidden_size_ * sizeof(float));
        d_gate_up_ = alloc_gpu(static_cast<size_t>(BT_max) * 2 * inter_size_ * sizeof(float));
        d_mlp_mid_ = alloc_gpu(static_cast<size_t>(BT_max) * inter_size_ * sizeof(float));
        d_x_f16_ = alloc_gpu(static_cast<size_t>(BT_max) * max_K * sizeof(uint16_t));
        d_x_sc_ = alloc_gpu(static_cast<size_t>(BT_max) * max_n_grp * sizeof(float));
        d_lut_ = alloc_gpu(static_cast<size_t>(BT_lut_max) * max_blocks * 128 * sizeof(float));
        d_splitk_buf_ = alloc_gpu(static_cast<size_t>(16) * max_M * sizeof(float));
        d_flash_o_ = alloc_gpu(static_cast<size_t>(num_q_heads_) * kFlashSplits * 128 * sizeof(float));
        d_flash_m_ = alloc_gpu(static_cast<size_t>(num_q_heads_) * kFlashSplits * sizeof(float));
        d_flash_l_ = alloc_gpu(static_cast<size_t>(num_q_heads_) * kFlashSplits * sizeof(float));
        d_logits_ = alloc_gpu(static_cast<size_t>(vocab_size_) * sizeof(float));
        d_argmax_vals_ = alloc_gpu(256 * sizeof(float));
        d_argmax_ids_ = alloc_gpu(256 * sizeof(int));
        d_out_token_ = alloc_gpu(sizeof(int));
        d_pos_ = alloc_gpu(sizeof(int));
        if (use_mips10_) {
            d_mips_h_rot_ = alloc_gpu(static_cast<size_t>(hidden_size_) * sizeof(float));
            d_mips_mu_dot_ = alloc_gpu(sizeof(float));
            d_mips_h_lr_ = alloc_gpu(static_cast<size_t>(mips_rank_) * sizeof(float));
            d_mips_cand_ids_ = alloc_gpu(512 * sizeof(int));
            d_mips_cand_scores_ = alloc_gpu(512 * sizeof(float));
        }

        host_emb_buf_.resize(static_cast<size_t>(BT_max) * hidden_size_);

        // 9. Capture CUDA Graph for single-token greedy decode (eliminates ~220 WDDM launch overheads!)
        if (opts.use_cuda_graphs && cu_.has_graphs()) {
            capture_decode_graph();
        }

        size_t free_after = 0;
        cu_.cuMemGetInfo_v2(&free_after, &total_vram);
        double used_delta_gib = (free_before > free_after)
            ? static_cast<double>(free_before - free_after) / (1024.0 * 1024.0 * 1024.0)
            : static_cast<double>(total_alloc_bytes_) / (1024.0 * 1024.0 * 1024.0);

        auto t1 = std::chrono::steady_clock::now();
        stats_.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.repack_ms = std::chrono::duration<double, std::milli>(t_rep1 - t_rep0).count();
        stats_.active_mem_gib = static_cast<double>(total_alloc_bytes_) / (1024.0 * 1024.0 * 1024.0);
        stats_.peak_vram_gib = std::max(stats_.active_mem_gib, used_delta_gib);
        stats_.kv_mem_mib = static_cast<double>(kv_bytes) / (1024.0 * 1024.0);
        stats_.backend_name = std::string("cuda_sm89 (") + dev_name + ")";
        stats_.kernel_info = std::string("sm89_NVRTC13_ExactFP32LUT")
                           + (exact_k4_fwht_ ? "_K4_8xFWHT16" : "_MS8D")
                           + (opts_.prefill_mode == "lut" ? "_LUTPrefill" : "_WMMAPrefill")
                           + (use_kvhist20_ ? "_SplitSKVHist" : "")
                           + (graph_exec_greedy_ ? "_CUDAGraph" : "_Stream");
    }

    ~CudaSm89Engine() override {
        if (graph_exec_greedy_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(graph_exec_greedy_);
        if (graph_greedy_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(graph_greedy_);
        if (graph_exec_logits_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(graph_exec_logits_);
        if (graph_logits_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(graph_logits_);
        for (CUdeviceptr p : allocs_) {
            if (p && cu_.cuMemFree_v2) cu_.cuMemFree_v2(p);
        }
        if (stream_ && cu_.cuStreamDestroy_v2) cu_.cuStreamDestroy_v2(stream_);
        if (mod_ && cu_.cuModuleUnload) cu_.cuModuleUnload(mod_);
        if (ctx_ && cu_.cuCtxDestroy_v2) cu_.cuCtxDestroy_v2(ctx_);
    }

    void reset_kv() override {
        cur_pos_ = 0;
    }

    void prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_logits) override {
        if (tokens.empty()) throw std::runtime_error("Empty prompt");
        if (tokens.size() >= 4) {
            prefill_batched(tokens);
            // Run lm_head on the last token's hidden state (already normed into d_norm_!)
            launch_lm_head(true);
            out_logits.resize(vocab_size_);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H logits");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync prefill");
        } else {
            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                run_single_token_step(tokens[i], cur_pos_, false, false);
                ++cur_pos_;
            }
            run_single_token_step(tokens.back(), cur_pos_, true, false);
            ++cur_pos_;
            out_logits.resize(vocab_size_);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H logits");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync prefill");
        }
    }

    int32_t prefill_greedy(const std::vector<int32_t>& tokens) override {
        if (tokens.empty()) throw std::runtime_error("Empty prompt");
        int32_t next_tok = 0;
        if (tokens.size() >= 4) {
            prefill_batched(tokens);
            launch_lm_head(false);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(&next_tok, d_out_token_, sizeof(int), stream_), "D2H tok");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync prefill_greedy");
            return next_tok;
        }
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            run_single_token_step(tokens[i], cur_pos_, false, false);
            ++cur_pos_;
        }
        next_tok = decode_step_greedy(tokens.back());
        return next_tok;
    }

    void decode_step(int32_t token_id, std::vector<float>& out_logits) override {
        run_single_token_step(token_id, cur_pos_, true, false);
        ++cur_pos_;
        out_logits.resize(vocab_size_);
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H logits");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync decode");
    }

    int32_t decode_step_greedy(int32_t token_id) override {
        run_single_token_step(token_id, cur_pos_, false, true);
        ++cur_pos_;
        int32_t next_tok = 0;
        cu_check(cu_.cuMemcpyDtoHAsync_v2(&next_tok, d_out_token_, sizeof(int), stream_), "D2H argmax");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync greedy");
        return next_tok;
    }

    void layer0_linear_debug(const std::string& proj_short, const float* x_in, float* y_out) override {
        const auto& ly0 = layers_[0];
        if (proj_short == "q" || proj_short == "k" || proj_short == "v") {
            cu_check(cu_.cuMemcpyHtoD_v2(d_norm_, x_in, sizeof(float) * hidden_size_), "H2D x");
            launch_gemv_single(ly0.qkv, d_norm_, d_qkv_, 0);
            int q_dim = num_q_heads_ * head_dim_;
            int kv_dim = num_kv_heads_ * head_dim_;
            std::vector<float> qkv(ly0.qkv.M);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(qkv.data(), d_qkv_, sizeof(float) * ly0.qkv.M, stream_), "D2H qkv");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync");
            if (proj_short == "q") std::memcpy(y_out, qkv.data(), sizeof(float) * q_dim);
            else if (proj_short == "k") std::memcpy(y_out, qkv.data() + q_dim, sizeof(float) * kv_dim);
            else std::memcpy(y_out, qkv.data() + q_dim + kv_dim, sizeof(float) * kv_dim);
        } else if (proj_short == "o") {
            cu_check(cu_.cuMemcpyHtoD_v2(d_attn_out_, x_in, sizeof(float) * hidden_size_), "H2D x");
            launch_gemv_single(ly0.o_proj, d_attn_out_, d_h_, 0);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(y_out, d_h_, sizeof(float) * hidden_size_, stream_), "D2H o");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync");
        } else if (proj_short == "gate" || proj_short == "up") {
            cu_check(cu_.cuMemcpyHtoD_v2(d_norm_, x_in, sizeof(float) * hidden_size_), "H2D x");
            launch_gemv_single(ly0.gate_up, d_norm_, d_gate_up_, 0);
            std::vector<float> gu(ly0.gate_up.M);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(gu.data(), d_gate_up_, sizeof(float) * ly0.gate_up.M, stream_), "D2H gu");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync");
            if (proj_short == "gate") std::memcpy(y_out, gu.data(), sizeof(float) * inter_size_);
            else std::memcpy(y_out, gu.data() + inter_size_, sizeof(float) * inter_size_);
        } else if (proj_short == "down") {
            cu_check(cu_.cuMemcpyHtoD_v2(d_gate_up_, x_in, sizeof(float) * inter_size_), "H2D x");
            int n_blk = inter_size_ / mlp_fwht_block_;
            void* args[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &inter_size_, &mlp_fwht_block_};
            cu_check(cu_.cuLaunchKernel(fn_signs_fwht_only_, n_blk, 1, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, args, nullptr), "signs_fwht");
            launch_gemv_single(ly0.down, d_mlp_mid_, d_h_, 0);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(y_out, d_h_, sizeof(float) * hidden_size_, stream_), "D2H down");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync");
        } else {
            throw std::runtime_error("Unknown proj_short: " + proj_short);
        }
    }

    void seed_kv_for_bench(int target_len) override {
        reset_kv();
        if (target_len <= 0) return;
        if (target_len >= max_ctx_) throw std::runtime_error("seed_kv_for_bench exceeds max_context");
        int seed_n = std::min(target_len, use_kvhist20_ ? 16 : 64);
        std::vector<int32_t> toks(seed_n);
        for (int i = 0; i < seed_n; ++i) toks[i] = (151644 + i) % vocab_size_;
        if (!use_kvhist20_) {
            prefill_batched(toks);
            if (target_len > seed_n) {
                for (int l = 0; l < num_layers_; ++l) {
                    CUdeviceptr kl = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vl = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    for (int kh = 0; kh < num_kv_heads_; ++kh) {
                        CUdeviceptr kh_b = kl + static_cast<size_t>(kh) * max_ctx_ * head_dim_ * sizeof(uint16_t);
                        CUdeviceptr vh_b = vl + static_cast<size_t>(kh) * max_ctx_ * head_dim_ * sizeof(uint16_t);
                        int filled = seed_n;
                        while (filled < target_len) {
                            int copy_n = std::min(filled, target_len - filled);
                            size_t nb = static_cast<size_t>(copy_n) * head_dim_ * sizeof(uint16_t);
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(kh_b + static_cast<size_t>(filled) * head_dim_ * sizeof(uint16_t), kh_b, nb, stream_), "D2D k");
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(vh_b + static_cast<size_t>(filled) * head_dim_ * sizeof(uint16_t), vh_b, nb, stream_), "D2D v");
                            filled += copy_n;
                        }
                    }
                }
            }
        } else {
            for (int i = 0; i < seed_n; ++i) {
                run_single_token_step(toks[i], i, false, false);
            }
            if (target_len > seed_n) {
                int src_lo = std::min(kv_sink_tokens_, seed_n - 1);
                int src_span = std::max(1, seed_n - src_lo);
                for (int l = 0; l < num_layers_; ++l) {
                    CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr ks_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vs_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    for (int kh = 0; kh < num_kv_heads_; ++kh) {
                        CUdeviceptr kcb = kc_l + static_cast<size_t>(kh) * max_ctx_ * 32;
                        CUdeviceptr vcb = vc_l + static_cast<size_t>(kh) * max_ctx_ * 32;
                        CUdeviceptr ksb = ks_l + static_cast<size_t>(kh) * max_ctx_ * sizeof(uint16_t);
                        CUdeviceptr vsb = vs_l + static_cast<size_t>(kh) * max_ctx_ * sizeof(uint16_t);
                        int filled = seed_n;
                        while (filled < target_len) {
                            int avail = filled - src_lo;
                            int copy_n = std::min(avail, target_len - filled);
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(kcb + static_cast<size_t>(filled) * 32, kcb + static_cast<size_t>(src_lo) * 32, static_cast<size_t>(copy_n) * 32, stream_), "D2D kc");
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(vcb + static_cast<size_t>(filled) * 32, vcb + static_cast<size_t>(src_lo) * 32, static_cast<size_t>(copy_n) * 32, stream_), "D2D vc");
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(ksb + static_cast<size_t>(filled) * 2, ksb + static_cast<size_t>(src_lo) * 2, static_cast<size_t>(copy_n) * 2, stream_), "D2D ks");
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(vsb + static_cast<size_t>(filled) * 2, vsb + static_cast<size_t>(src_lo) * 2, static_cast<size_t>(copy_n) * 2, stream_), "D2D vs");
                            filled += copy_n;
                            (void)src_span;
                        }
                    }
                }
            }
        }
        cu_check(cu_.cuStreamSynchronize(stream_), "sync seed_kv");
        cur_pos_ = target_len;
    }

    int32_t vocab_size() const override { return vocab_size_; }
    int32_t hidden_size() const override { return hidden_size_; }
    int32_t current_pos() const override { return cur_pos_; }
    EngineStats stats() const override { return stats_; }

private:
    static constexpr int kFlashSplits = 16;
    static constexpr int kPrefillChunkWmma = 128;
    static constexpr int kPrefillChunkLut = 32;

    CUdeviceptr alloc_gpu(size_t bytes) {
        CUdeviceptr p = 0;
        cu_check(cu_.cuMemAlloc_v2(&p, std::max<size_t>(bytes, 16)), "cuMemAlloc_v2");
        allocs_.push_back(p);
        total_alloc_bytes_ += bytes;
        return p;
    }

    CUdeviceptr alloc_and_upload(const void* src, size_t bytes) {
        CUdeviceptr p = alloc_gpu(bytes);
        cu_check(cu_.cuMemcpyHtoD_v2(p, src, bytes), "cuMemcpyHtoD_v2");
        return p;
    }

    CUdeviceptr upload_tensor(const std::string& name) {
        const auto& tv = slm_.get_tensor(name);
        return alloc_and_upload(tv.data, static_cast<size_t>(tv.nbytes));
    }

    void upload_fused_proj(const std::vector<std::string>& names, int K, GpuPackedProj& out) {
        int total_M = 0;
        bool any_bias = false;
        std::vector<int> row_starts = {0};
        std::vector<const uint8_t*> c_ptrs, s_ptrs;
        std::vector<const float*> b_ptrs;
        std::vector<int> m_list;

        for (const auto& nm : names) {
            const auto& c_tv = slm_.get_tensor(nm + ".codes");
            const auto& s_tv = slm_.get_tensor(nm + ".scales");
            const auto* b_tv = slm_.find_tensor(nm + ".bias");
            int mi = static_cast<int>(c_tv.shape[0]);
            total_M += mi;
            row_starts.push_back(total_M);
            c_ptrs.push_back(c_tv.data);
            s_ptrs.push_back(s_tv.data);
            b_ptrs.push_back(b_tv ? reinterpret_cast<const float*>(b_tv->data) : nullptr);
            m_list.push_back(mi);
            if (b_tv) any_bias = true;
        }

        const int n_grp = K / group_size_;
        const int S_blk = group_size_ / d_block_;
        const int n_blocks = K / d_block_;
        const int M_tiles32 = (total_M + 31) / 32;
        const int bytes_per_stage = S_blk;  // 16 (uint4) for d=8, 8 (uint2) for d=16

        // Choose split_k to saturate all 66 SMs of RTX 4070 Ti SUPER (256 rows/CTA)!
        int row_ctas = (total_M + 255) / 256;
        int sp = 1;
        if (row_ctas < 132) {
            if (row_ctas <= 24 && n_grp >= 64) sp = 16;
            else if (row_ctas <= 36 && n_grp >= 24) sp = 8;
            else if (row_ctas <= 66 && n_grp >= 12) sp = 4;
            else if (n_grp >= 8) sp = 2;
        }

        std::vector<uint8_t> c_tiled(static_cast<size_t>(M_tiles32) * n_grp * m_stages_ * 32 * bytes_per_stage, 0);
        std::vector<uint8_t> s_tiled(static_cast<size_t>(M_tiles32) * n_grp * 32, 0);

        for (int r = 0; r < total_M; ++r) {
            size_t si = 0;
            while (si + 1 < names.size() && r >= row_starts[si + 1]) ++si;
            int lr = r - row_starts[si];
            int mt = r >> 5;
            int lane = r & 31;
            const uint8_t* src_c = c_ptrs[si] + static_cast<size_t>(lr) * n_blocks * m_stages_;
            const uint8_t* src_s = s_ptrs[si] + static_cast<size_t>(lr) * n_grp;

            for (int g = 0; g < n_grp; ++g) {
                s_tiled[(static_cast<size_t>(mt) * n_grp + g) * 32 + lane] = src_s[g];
                for (int st = 0; st < m_stages_; ++st) {
                    uint8_t* dst = c_tiled.data()
                        + (((static_cast<size_t>(mt) * n_grp + g) * m_stages_ + st) * 32 + lane) * bytes_per_stage;
                    for (int b = 0; b < S_blk; ++b) {
                        dst[b] = src_c[(g * S_blk + b) * m_stages_ + st];
                    }
                }
            }
        }

        out.M = total_M;
        out.K = K;
        out.n_grp = n_grp;
        out.m_stages = m_stages_;
        out.d_block = d_block_;
        out.split_k = sp;
        out.d_codes = alloc_and_upload(c_tiled.data(), c_tiled.size());
        out.d_scales = alloc_and_upload(s_tiled.data(), s_tiled.size());
        out.vram_bytes = c_tiled.size() + s_tiled.size();

        if (any_bias) {
            std::vector<float> b_cat(total_M, 0.0f);
            for (size_t si = 0; si < names.size(); ++si) {
                if (b_ptrs[si]) std::memcpy(b_cat.data() + row_starts[si], b_ptrs[si], sizeof(float) * m_list[si]);
            }
            out.d_bias = alloc_and_upload(b_cat.data(), sizeof(float) * total_M);
            out.vram_bytes += sizeof(float) * total_M;
        }
    }

    void launch_build_lut(CUdeviceptr d_x, int n_tok, int K) {
        int n_blocks = K / d_block_;
        if (exact_k4_fwht_) {
            void* args[] = {&d_x, &d_lut_, &n_tok, &n_blocks};
            cu_check(cu_.cuLaunchKernel(fn_lut_k4_, n_blocks, n_tok, 1, 128, 1, 1, 0, stream_, args, nullptr), "build_lut_k4");
        } else {
            void* args[] = {&d_x, &d_shared_cb_, &d_lut_, &n_tok, &n_blocks, &d_block_};
            cu_check(cu_.cuLaunchKernel(fn_lut_generic_, n_blocks, n_tok, 1, 128, 1, 1, 0, stream_, args, nullptr), "build_lut_generic");
        }
    }

    void launch_gemv_single(const GpuPackedProj& proj, CUdeviceptr d_x, CUdeviceptr d_out, int add_to_out) {
        launch_build_lut(d_x, 1, proj.K);
        int grid_m = (proj.M + 255) / 256;
        int sp = proj.split_k;
        CUdeviceptr target = (sp == 1) ? d_out : d_splitk_buf_;
        CUdeviceptr codes_p = proj.d_codes;
        CUdeviceptr scales_p = proj.d_scales;
        CUdeviceptr bias_p = proj.d_bias;
        int M = proj.M, n_grp = proj.n_grp, ms = proj.m_stages;
        void* args[] = {&codes_p, &scales_p, &d_lut_, &d_shared_gammas_, &bias_p,
                        &target, &M, &n_grp, &ms, &sp, &add_to_out};
        CUfunction fn = (proj.d_block == 8) ? fn_gemv_ms8d_ : fn_gemv_k4_;
        cu_check(cu_.cuLaunchKernel(fn, grid_m, sp, 1, 128, 1, 1, 0, stream_, args, nullptr), "gemv_single");

        if (sp > 1) {
            int red_grid = (M + 255) / 256;
            void* r_args[] = {&d_splitk_buf_, &bias_p, &d_out, &M, &sp, &add_to_out};
            cu_check(cu_.cuLaunchKernel(fn_reduce_splitk_, red_grid, 1, 1, 256, 1, 1, 0, stream_, r_args, nullptr), "reduce_splitk");
        }
    }

    bool should_use_wmma(int BT) const {
        if (opts_.prefill_mode == "lut") return false;
        if (opts_.prefill_mode == "wmma") return true;
        return BT >= 32;
    }

    void launch_gemm_batch(const GpuPackedProj& proj, CUdeviceptr d_x, CUdeviceptr d_out, int BT, int add_to_out) {
        if (should_use_wmma(BT)) {
            int n_grp = proj.n_grp;
            void* ca[] = {&d_x, &d_x_f16_, &d_x_sc_, &BT, &n_grp};
            cu_check(cu_.cuLaunchKernel(fn_f32_to_fp16_gscale_, n_grp, BT, 1, 128, 1, 1, 0, stream_, ca, nullptr), "f32_to_fp16_gscale");

            int grid_m = (proj.M + 63) / 64;
            int grid_t = (BT + 127) / 128;
            CUdeviceptr codes_p = proj.d_codes;
            CUdeviceptr scales_p = proj.d_scales;
            CUdeviceptr bias_p = proj.d_bias;
            int M = proj.M, ms = proj.m_stages;
            void* args[] = {&codes_p, &scales_p, &d_shared_cb_, &d_shared_gammas_,
                            &d_x_f16_, &d_x_sc_, &bias_p, &d_out, &BT, &M, &n_grp, &ms, &add_to_out};
            CUfunction fn = (proj.d_block == 8) ? fn_gemm_ms8d_wmma_ : fn_gemm_k4_wmma_;
            cu_check(cu_.cuLaunchKernel(fn, grid_m, grid_t, 1, 256, 1, 1, 0, stream_, args, nullptr), "gemm_wmma");
            return;
        }
        launch_build_lut(d_x, BT, proj.K);
        int grid_m = (proj.M + 127) / 128;
        int grid_t = (BT + 3) / 4;
        CUdeviceptr codes_p = proj.d_codes;
        CUdeviceptr scales_p = proj.d_scales;
        CUdeviceptr bias_p = proj.d_bias;
        int M = proj.M, n_grp = proj.n_grp, ms = proj.m_stages;
        void* args[] = {&codes_p, &scales_p, &d_lut_, &d_shared_gammas_, &bias_p,
                        &d_out, &BT, &M, &n_grp, &ms, &add_to_out};
        CUfunction fn = (proj.d_block == 8) ? fn_gemm_ms8d_batch_ : fn_gemm_k4_batch_;
        cu_check(cu_.cuLaunchKernel(fn, grid_m, grid_t, 1, 128, 1, 1, 0, stream_, args, nullptr), "gemm_batch");
    }

    void launch_lm_head(bool write_full_logits) {
        if (!use_mips10_) {
            int grid_v = (vocab_size_ + 3) / 4;
            void* args[] = {&d_lm_head_bf16_, &d_norm_, &d_logits_, &vocab_size_, &hidden_size_};
            cu_check(cu_.cuLaunchKernel(fn_lm_head_bf16_, grid_v, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "lm_head_bf16");
            if (!write_full_logits) {
                int n_blk = 256;
                void* a1[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &vocab_size_};
                cu_check(cu_.cuLaunchKernel(fn_argmax_s1_, n_blk, 1, 1, 256, 1, 1, 0, stream_, a1, nullptr), "argmax_s1");
                void* a2[] = {&d_argmax_vals_, &d_argmax_ids_, &d_out_token_, &n_blk};
                cu_check(cu_.cuLaunchKernel(fn_argmax_s2_, 1, 1, 1, 256, 1, 1, 0, stream_, a2, nullptr), "argmax_s2");
            }
            return;
        }

        // OptLR32 1.0b K(4) MIPS Stage-1 + exact BF16 top-512 Stage-2 rerank!
        int z1 = 1;
        void* za1[] = {&d_mips_mu_dot_, &z1};
        cu_check(cu_.cuLaunchKernel(fn_zero_floats_, 1, 1, 1, 32, 1, 1, 0, stream_, za1, nullptr), "zero_mu");
        void* za2[] = {&d_mips_h_lr_, &mips_rank_};
        cu_check(cu_.cuLaunchKernel(fn_zero_floats_, 1, 1, 1, 64, 1, 1, 0, stream_, za2, nullptr), "zero_hlr");

        int n_grp_m = hidden_size_ / 128;
        void* pa[] = {&d_norm_, &d_mips_mu_, &d_mips_lr_B_, &d_mips_rot_signs_,
                      &d_mips_h_rot_, &d_mips_mu_dot_, &d_mips_h_lr_, &hidden_size_, &mips_rank_};
        cu_check(cu_.cuLaunchKernel(fn_mips_prep_, n_grp_m, 1, 1, 128, 1, 1, 0, stream_, pa, nullptr), "mips_prep");

        int one = 1;
        int n_k4_blk = hidden_size_ / 16;
        void* la[] = {&d_mips_h_rot_, &d_lut_, &one, &n_k4_blk};
        cu_check(cu_.cuLaunchKernel(fn_lut_k4_, n_k4_blk, 1, 1, 128, 1, 1, 0, stream_, la, nullptr), "mips_lut_k4");

        CUdeviceptr logits_ptr = write_full_logits ? d_logits_ : CUdeviceptr(0);
        void* s1a[] = {&d_mips_codes_, &d_mips_lr_P_i8_, &d_mips_lr_P_sc_, &d_mips_row_beta_,
                       &d_lut_, &d_mips_mu_dot_, &d_mips_h_lr_, &mips_g0_, &mips_g1_,
                       &logits_ptr, &d_mips_cand_ids_, &vocab_size_, &n_grp_m, &mips_rank_};
        cu_check(cu_.cuLaunchKernel(fn_mips_s1_, 256, 1, 1, 128, 1, 1, 0, stream_, s1a, nullptr), "mips_s1");

        int K_cand = 512;
        void* s2a[] = {&d_lm_head_bf16_, &d_norm_, &d_mips_cand_ids_, &d_mips_cand_scores_,
                       &logits_ptr, &K_cand, &hidden_size_};
        cu_check(cu_.cuLaunchKernel(fn_mips_s2_, K_cand / 4, 1, 1, 128, 1, 1, 0, stream_, s2a, nullptr), "mips_s2");

        if (!write_full_logits) {
            void* s2m[] = {&d_mips_cand_ids_, &d_mips_cand_scores_, &d_out_token_, &K_cand};
            cu_check(cu_.cuLaunchKernel(fn_mips_s2_argmax_, 1, 1, 1, 256, 1, 1, 0, stream_, s2m, nullptr), "mips_s2_argmax");
        }
    }

    // Emit the entire 28/36-layer single-token forward pass onto `stream_` (used both directly AND for CUDA Graph capture!)
    void emit_single_token_body_and_head(bool run_head, bool write_full_logits) {
        int one = 1;
        float eps = hdr_.rms_norm_eps;
        int n_fwht_blk = inter_size_ / mlp_fwht_block_;

        for (int l = 0; l < num_layers_; ++l) {
            auto& ly = layers_[l];
            // 1. Pre-attn RMSNorm
            void* rn1[] = {&d_h_, &ly.d_norm_attn, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rn1, nullptr), "rmsnorm1");

            // 2. Fused QKV
            launch_gemv_single(ly.qkv, d_norm_, d_qkv_, 0);

            // 3. RoPE + KV write + GQA Attention
            if (!use_kvhist20_) {
                CUdeviceptr kc_l = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vc_l = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                void* ra[] = {&d_qkv_, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &d_pos_,
                              &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kv_single_, num_q_heads_ + num_kv_heads_, 1, 1,
                                            head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_single");

                int nsp = kFlashSplits;
                void* fa1[] = {&d_qkv_, &kc_l, &vc_l, &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &num_q_heads_, &num_kv_heads_, &max_ctx_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_split_, num_q_heads_, nsp, 1, 128, 1, 1, 0, stream_, fa1, nullptr), "flash_split");

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_, num_q_heads_, 1, 1, 128, 1, 1, 0, stream_, fa2, nullptr), "flash_reduce");
            } else {
                CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kb_l = ly.d_k_bias;

                void* rka[] = {&d_qkv_, &kb_l, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_pos_,
                               &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kvhist_single_, num_q_heads_ + num_kv_heads_, 1, 1,
                                            128, 1, 1, 0, stream_, rka, nullptr), "rope_kvhist");

                int nsp = kFlashSplits;
                void* dka[] = {&d_qkv_, &kb_l, &d_rope_cos_T_, &d_rope_sin_T_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l,
                               &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_kvhist_flash_split_, num_q_heads_, nsp, 1,
                                            128, 1, 1, 0, stream_, dka, nullptr), "kvhist_flash_split");

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_, num_q_heads_, 1, 1,
                                            128, 1, 1, 0, stream_, fa2, nullptr), "kvhist_flash_reduce");
            }

            // 4. O proj + residual add
            launch_gemv_single(ly.o_proj, d_attn_out_, d_h_, 1);

            // 5. Post-attn RMSNorm + Fused Gate+Up
            void* rn2[] = {&d_h_, &ly.d_norm_mlp, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rn2, nullptr), "rmsnorm2");
            launch_gemv_single(ly.gate_up, d_norm_, d_gate_up_, 0);

            // 6. Fused SwiGLU + online down_proj Kronecker-Hadamard FWHT
            void* swa[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &one, &inter_size_, &mlp_fwht_block_};
            cu_check(cu_.cuLaunchKernel(fn_swiglu_fwht_, n_fwht_blk, 1, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, swa, nullptr), "swiglu_fwht");

            // 7. Down proj + residual add
            launch_gemv_single(ly.down, d_mlp_mid_, d_h_, 1);
        }

        if (run_head) {
            void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final");
            launch_lm_head(write_full_logits);
        }
    }

    void capture_decode_graph() {
        // Capture greedy single-token decode graph (stream capture mode 0 = CU_STREAM_CAPTURE_MODE_GLOBAL)
        if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
            emit_single_token_body_and_head(true, false);
            if (cu_.cuStreamEndCapture(stream_, &graph_greedy_) == 0 && graph_greedy_) {
                if (cu_.cuGraphInstantiateWithFlags(&graph_exec_greedy_, graph_greedy_, 0) != 0) {
                    cu_.cuGraphDestroy(graph_greedy_);
                    graph_greedy_ = nullptr;
                    graph_exec_greedy_ = nullptr;
                }
            }
        }
    }

    void run_single_token_step(int32_t token_id, int32_t pos, bool write_full_logits, bool greedy_only) {
        if (pos >= max_ctx_) throw std::runtime_error("Context length exceeded max_context");
        if (token_id < 0 || token_id >= vocab_size_) throw std::runtime_error("Token ID out of range");

        // Convert 1 BF16 embedding row on CPU (14 KiB) -> synchronous H2D into driver staging (race-free!)
        const uint16_t* emb_row = embed_bf16_host_ + static_cast<size_t>(token_id) * hidden_size_;
        for (int d = 0; d < hidden_size_; ++d) host_emb_buf_[d] = bf16_to_f32(emb_row[d]);
        cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * hidden_size_), "H2D emb");
        cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos, sizeof(int)), "H2D pos");

        if (greedy_only && !write_full_logits && graph_exec_greedy_) {
            cu_check(cu_.cuGraphLaunch(graph_exec_greedy_, stream_), "cuGraphLaunch");
        } else {
            emit_single_token_body_and_head(write_full_logits || greedy_only, write_full_logits);
        }
    }

    // High-throughput batched prefill for BOTH fp16 AND kvhist20 (chunks of BT=128 WMMA or BT=16 LUT!)
    void prefill_batched(const std::vector<int32_t>& tokens) {
        const int total = static_cast<int>(tokens.size());
        if (cur_pos_ + total > max_ctx_) throw std::runtime_error("Prefill exceeds max_context");
        const int BT_max = (opts_.prefill_mode == "lut") ? 16 : kPrefillChunkWmma;
        float eps = hdr_.rms_norm_eps;
        int n_fwht_blk = inter_size_ / mlp_fwht_block_;

        for (int t0 = 0; t0 < total; t0 += BT_max) {
            int BT = std::min(BT_max, total - t0);
            int pos0 = cur_pos_;

            // Convert BT embedding rows on host -> H2D
            for (int b = 0; b < BT; ++b) {
                int tok = tokens[t0 + b];
                if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Prompt token ID out of range");
                const uint16_t* row = embed_bf16_host_ + static_cast<size_t>(tok) * hidden_size_;
                float* dst = host_emb_buf_.data() + static_cast<size_t>(b) * hidden_size_;
                for (int d = 0; d < hidden_size_; ++d) dst[d] = bf16_to_f32(row[d]);
            }
            cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * BT * hidden_size_), "H2D emb batch");

            for (int l = 0; l < num_layers_; ++l) {
                auto& ly = layers_[l];
                void* rn1[] = {&d_h_, &ly.d_norm_attn, &d_norm_, &BT, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn1, nullptr), "rmsnorm1_b");

                launch_gemm_batch(ly.qkv, d_norm_, d_qkv_, BT, 0);

                if (!use_kvhist20_) {
                    CUdeviceptr kc_l = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vc_l = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    void* ra[] = {&d_qkv_, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &pos0, &BT,
                                  &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                    cu_check(cu_.cuLaunchKernel(fn_rope_kv_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                                head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_batch");

                    void* pa[] = {&d_qkv_, &kc_l, &vc_l, &d_attn_out_, &pos0, &BT,
                                  &num_q_heads_, &num_kv_heads_, &max_ctx_};
                    cu_check(cu_.cuLaunchKernel(fn_prefill_fp16_, num_q_heads_, BT, 1, 128, 1, 1, 0, stream_, pa, nullptr), "prefill_fp16");
                } else {
                    CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr kb_l = ly.d_k_bias;

                    void* rka[] = {&d_qkv_, &kb_l, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                                   &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &pos0, &BT,
                                   &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                    cu_check(cu_.cuLaunchKernel(fn_rope_kvhist_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                                128, 1, 1, 0, stream_, rka, nullptr), "rope_kvhist_batch");

                    void* pka[] = {&d_qkv_, &kb_l, &d_rope_cos_T_, &d_rope_sin_T_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                                   &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_attn_out_, &pos0, &BT,
                                   &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                    cu_check(cu_.cuLaunchKernel(fn_prefill_kvhist_, num_q_heads_, BT, 1,
                                                128, 1, 1, 0, stream_, pka, nullptr), "prefill_kvhist");
                }

                launch_gemm_batch(ly.o_proj, d_attn_out_, d_h_, BT, 1);

                void* rn2[] = {&d_h_, &ly.d_norm_mlp, &d_norm_, &BT, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn2, nullptr), "rmsnorm2_b");

                launch_gemm_batch(ly.gate_up, d_norm_, d_gate_up_, BT, 0);

                void* swa[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &BT, &inter_size_, &mlp_fwht_block_};
                cu_check(cu_.cuLaunchKernel(fn_swiglu_fwht_, n_fwht_blk, BT, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, swa, nullptr), "swiglu_fwht_b");

                launch_gemm_batch(ly.down, d_mlp_mid_, d_h_, BT, 1);
            }

            cur_pos_ += BT;
            // For the last chunk, apply final RMSNorm to the LAST token (index BT-1) into d_norm_!
            if (t0 + BT == total) {
                CUdeviceptr d_h_last = d_h_ + static_cast<size_t>(BT - 1) * hidden_size_ * sizeof(float);
                int one = 1;
                void* rnf[] = {&d_h_last, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final_b");
            }
        }
    }

    const SlmFile& slm_;
    RunOptions opts_;
    SlmHeader hdr_{};

    int num_layers_ = 0;
    int hidden_size_ = 0;
    int inter_size_ = 0;
    int num_q_heads_ = 0;
    int num_kv_heads_ = 0;
    int head_dim_ = 0;
    int vocab_size_ = 0;
    int d_block_ = 8;
    int m_stages_ = 2;
    int group_size_ = 128;
    int mlp_fwht_block_ = 512;
    bool exact_k4_fwht_ = false;
    bool use_kvhist20_ = false;
    bool use_mips10_ = false;
    int max_ctx_ = 4096;
    int cur_pos_ = 0;

    CudaDriverApi cu_{};
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    CUstream stream_ = nullptr;
    CUgraph graph_greedy_ = nullptr;
    CUgraphExec graph_exec_greedy_ = nullptr;
    CUgraph graph_logits_ = nullptr;
    CUgraphExec graph_exec_logits_ = nullptr;

    CUfunction fn_rmsnorm_ = nullptr;
    CUfunction fn_lut_generic_ = nullptr;
    CUfunction fn_lut_k4_ = nullptr;
    CUfunction fn_gemv_ms8d_ = nullptr;
    CUfunction fn_gemv_k4_ = nullptr;
    CUfunction fn_reduce_splitk_ = nullptr;
    CUfunction fn_gemm_ms8d_batch_ = nullptr;
    CUfunction fn_gemm_k4_batch_ = nullptr;
    CUfunction fn_f32_to_fp16_gscale_ = nullptr;
    CUfunction fn_gemm_ms8d_wmma_ = nullptr;
    CUfunction fn_gemm_k4_wmma_ = nullptr;
    CUfunction fn_swiglu_fwht_ = nullptr;
    CUfunction fn_signs_fwht_only_ = nullptr;
    CUfunction fn_rope_kv_single_ = nullptr;
    CUfunction fn_rope_kv_batch_ = nullptr;
    CUfunction fn_flash_split_ = nullptr;
    CUfunction fn_flash_reduce_ = nullptr;
    CUfunction fn_prefill_fp16_ = nullptr;
    CUfunction fn_rope_kvhist_single_ = nullptr;
    CUfunction fn_rope_kvhist_batch_ = nullptr;
    CUfunction fn_kvhist_flash_split_ = nullptr;
    CUfunction fn_prefill_kvhist_ = nullptr;
    CUfunction fn_lm_head_bf16_ = nullptr;
    CUfunction fn_argmax_s1_ = nullptr;
    CUfunction fn_argmax_s2_ = nullptr;
    CUfunction fn_mips_prep_ = nullptr;
    CUfunction fn_zero_floats_ = nullptr;
    CUfunction fn_mips_s1_ = nullptr;
    CUfunction fn_mips_s2_ = nullptr;
    CUfunction fn_mips_s2_argmax_ = nullptr;

    const uint16_t* embed_bf16_host_ = nullptr;
    std::vector<float> host_emb_buf_;

    std::vector<CUdeviceptr> allocs_;
    size_t total_alloc_bytes_ = 0;

    CUdeviceptr d_shared_cb_ = 0;
    CUdeviceptr d_shared_gammas_ = 0;
    CUdeviceptr d_signs_mlp_ = 0;
    CUdeviceptr d_final_norm_ = 0;
    CUdeviceptr d_lm_head_bf16_ = 0;
    CUdeviceptr d_rope_cos_ = 0;
    CUdeviceptr d_rope_sin_ = 0;
    CUdeviceptr d_rope_cos_T_ = 0;
    CUdeviceptr d_rope_sin_T_ = 0;

    std::vector<GpuLayer> layers_;

    // KV caches
    size_t kv_layer_elems_ = 0;
    CUdeviceptr d_k_cache_ = 0;
    CUdeviceptr d_v_cache_ = 0;

    int kv_sink_tokens_ = 4;
    float kv_g0_ = 1.0f, kv_g1_ = 0.62f;
    size_t kv_sink_layer_elems_ = 0;
    size_t kv_code_layer_elems_ = 0;
    size_t kv_sc_layer_elems_ = 0;
    CUdeviceptr d_kv_cb_ = 0;
    CUdeviceptr d_k_sink_ = 0;
    CUdeviceptr d_v_sink_ = 0;
    CUdeviceptr d_k_codes_ = 0;
    CUdeviceptr d_v_codes_ = 0;
    CUdeviceptr d_k_scales_ = 0;
    CUdeviceptr d_v_scales_ = 0;

    // MIPS buffers
    int mips_rank_ = 32;
    int mips_k_stages_ = 2;
    float mips_g0_ = 1.0f, mips_g1_ = 0.75f;
    CUdeviceptr d_mips_mu_ = 0;
    CUdeviceptr d_mips_lr_B_ = 0;
    CUdeviceptr d_mips_lr_P_i8_ = 0;
    CUdeviceptr d_mips_lr_P_sc_ = 0;
    CUdeviceptr d_mips_rot_signs_ = 0;
    CUdeviceptr d_mips_row_beta_ = 0;
    CUdeviceptr d_mips_codes_ = 0;
    CUdeviceptr d_mips_h_rot_ = 0;
    CUdeviceptr d_mips_mu_dot_ = 0;
    CUdeviceptr d_mips_h_lr_ = 0;
    CUdeviceptr d_mips_cand_ids_ = 0;
    CUdeviceptr d_mips_cand_scores_ = 0;

    // Scratch buffers
    CUdeviceptr d_h_ = 0;
    CUdeviceptr d_norm_ = 0;
    CUdeviceptr d_qkv_ = 0;
    CUdeviceptr d_attn_out_ = 0;
    CUdeviceptr d_gate_up_ = 0;
    CUdeviceptr d_mlp_mid_ = 0;
    CUdeviceptr d_x_f16_ = 0;
    CUdeviceptr d_x_sc_ = 0;
    CUdeviceptr d_lut_ = 0;
    CUdeviceptr d_splitk_buf_ = 0;
    CUdeviceptr d_flash_o_ = 0;
    CUdeviceptr d_flash_m_ = 0;
    CUdeviceptr d_flash_l_ = 0;
    CUdeviceptr d_logits_ = 0;
    CUdeviceptr d_argmax_vals_ = 0;
    CUdeviceptr d_argmax_ids_ = 0;
    CUdeviceptr d_out_token_ = 0;
    CUdeviceptr d_pos_ = 0;

    EngineStats stats_;
};

}  // namespace slm
