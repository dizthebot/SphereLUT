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
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease_v2)(CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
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
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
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
        opt(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        opt(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease_v2");
        if (!cuDevicePrimaryCtxRelease_v2) opt(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease");
        opt(cuCtxSetCurrent, "cuCtxSetCurrent");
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
        opt(cuFuncSetAttribute, "cuFuncSetAttribute");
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
        opt(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        opt(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease_v2");
        if (!cuDevicePrimaryCtxRelease_v2) opt(cuDevicePrimaryCtxRelease_v2, "cuDevicePrimaryCtxRelease");
        opt(cuCtxSetCurrent, "cuCtxSetCurrent");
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
        opt(cuFuncSetAttribute, "cuFuncSetAttribute");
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
    int d_draft = 0;  // 0 = unsplit single-pointer (all in d_codes_prefix); >0 = two-pointer split-slab
    int d_block = 8;
    int split_k = 1;
    CUdeviceptr d_codes_prefix = 0;  // [M_tiles32, n_grp, (d_draft ? d_draft : m_stages), 32] of uint4/uint2
    CUdeviceptr d_codes_suffix = 0;  // [M_tiles32, n_grp, (m_stages - d_draft), 32] or 0 when d_draft == 0
    CUdeviceptr d_scales = 0;        // [M_tiles32, n_grp, 32] of uint8
    CUdeviceptr d_bias = 0;          // [M] of float, or 0
    size_t vram_bytes = 0;
};

struct GpuLayer {
    CUdeviceptr d_norm_attn = 0;
    CUdeviceptr d_norm_mlp = 0;
    CUdeviceptr d_q_norm = 0;  // [head_dim] or 0 (Qwen3 per-head QK-RMSNorm)
    CUdeviceptr d_k_norm = 0;  // [head_dim] or 0 (Qwen3 per-head QK-RMSNorm)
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
        q_dim_ = num_q_heads_ * head_dim_;
        vocab_size_ = static_cast<int>(hdr_.vocab_size);
        d_block_ = static_cast<int>(hdr_.d_block);
        m_stages_ = static_cast<int>(hdr_.m_stages);
        group_size_ = static_cast<int>(hdr_.group_size);
        mlp_fwht_block_ = static_cast<int>(hdr_.mlp_fwht_block);
        exact_k4_fwht_ = (hdr_.flags & kFlagExactK4Fwht) != 0;
        max_ctx_ = std::max(64, opts.max_context);
        use_kvhist20_ = (opts.kv_mode == "kvhist20");
        use_mips10_ = (opts.head_mode == "mips10");

        if (head_dim_ != 64 && head_dim_ != 128) {
            throw std::runtime_error("CudaSm89Engine supports head_dim == 64 or 128");
        }
        if (use_kvhist20_ && !(hdr_.flags & kFlagHasKvHist)) {
            throw std::runtime_error("SLM file lacks kvhist20 metadata");
        }
        if (use_kvhist20_ && head_dim_ != 128) {
            throw std::runtime_error("kvhist20 requires head_dim == 128");
        }
        if (use_mips10_ && !(hdr_.flags & kFlagHasMips)) {
            throw std::runtime_error("SLM file lacks mips10 index");
        }
        if (opts.draft_head_mode == "mips10") {
            if (!(hdr_.flags & kFlagHasMips)) {
                throw std::runtime_error("SLM file lacks mips10 index for --draft-head-mode mips10");
            }
            draft_use_mips10_ = true;
        } else if (opts.draft_head_mode == "fp16") {
            draft_use_mips10_ = false;
        } else {
            draft_use_mips10_ = use_mips10_;
        }
        mips_loaded_ = use_mips10_ || draft_use_mips10_;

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

        // 1. Compile sm_89 CUBIN via NVRTC 13.0 (before touching device)
        std::string nvrtc_log;
        std::vector<char> cubin = compile_sm89_cubin_nvrtc(cu_source_path, &nvrtc_log);

        // 2. Init CUDA Driver API & Primary Context (supports multiple CudaSm89Engine instances!)
        cu_.load();
        cu_check(cu_.cuInit(0), "cuInit");
        cu_check(cu_.cuDeviceGet(&dev_, 0), "cuDeviceGet");
        char dev_name[128] = {};
        cu_.cuDeviceGetName(dev_name, sizeof(dev_name), dev_);
        if (cu_.cuDevicePrimaryCtxRetain && cu_.cuCtxSetCurrent) {
            cu_check(cu_.cuDevicePrimaryCtxRetain(&ctx_, dev_), "cuDevicePrimaryCtxRetain");
            cu_check(cu_.cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
            used_primary_ctx_ = true;
        } else {
            cu_check(cu_.cuCtxCreate_v2(&ctx_, 0, dev_), "cuCtxCreate_v2");
            used_primary_ctx_ = false;
        }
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
        get_fn(fn_gemv_k4_8st_, "gemv_k4_g128_8st_kernel");
        get_fn(fn_reduce_splitk_, "reduce_splitk_kernel");
        get_fn(fn_reduce_splitk_batch_, "reduce_splitk_batch_kernel");
        get_fn(fn_gemm_ms8d_batch_, "gemm_ms8d_g128_batch_kernel");
        get_fn(fn_gemm_k4_batch_, "gemm_k4_g128_batch_kernel");
        get_fn(fn_gemm_k4_batch4_, "gemm_k4_g128_batch4_kernel");
        get_fn(fn_gemm_k4_batch4_8st_, "gemm_k4_g128_batch4_8st_kernel");
        get_fn(fn_f32_to_fp16_gscale_, "f32_to_fp16_group_scale_kernel");
        get_fn(fn_gemm_ms8d_wmma_, "gemm_ms8d_g128_wmma_kernel");
        get_fn(fn_gemm_k4_wmma_, "gemm_k4_g128_wmma_kernel");
        get_fn(fn_swiglu_fwht_, "swiglu_fwht_mlp_kernel");
        get_fn(fn_signs_fwht_only_, "apply_signs_fwht_only_kernel");
        get_fn(fn_rope_kv_single_, "rope_write_kv_fp16_single_kernel");
        get_fn(fn_rope_kv_batch_, "rope_write_kv_fp16_batch_kernel");
        get_fn(fn_flash_split_, "gqa_flash_decode_fp16_split_kernel");
        get_fn(fn_flash_reduce_, "gqa_flash_decode_fp16_reduce_kernel");
        get_fn(fn_flash_split_batch_, "gqa_flash_decode_fp16_split_batch_kernel");
        get_fn(fn_flash_reduce_batch_, "gqa_flash_decode_fp16_reduce_batch_kernel");
        get_fn(fn_prefill_fp16_, "gqa_prefill_fp16_kernel");
        get_fn(fn_rope_kvhist_single_, "rope_write_kvhist20_single_kernel");
        get_fn(fn_rope_kvhist_batch_, "rope_write_kvhist20_batch_kernel");
        get_fn(fn_kvhist_flash_split_, "gqa_kvhist20_flash_split_kernel");
        get_fn(fn_kvhist_flash_split_batch_, "gqa_kvhist20_flash_split_batch_kernel");
        get_fn(fn_prefill_kvhist_, "gqa_prefill_kvhist20_kernel");
        get_fn(fn_lm_head_bf16_, "lm_head_bf16_gemv_kernel");
        get_fn(fn_lm_head_bf16_batch_, "lm_head_bf16_batch_kernel");
        get_fn(fn_argmax_batch_, "argmax_batch_f32_kernel");
        get_fn(fn_lm_head_sparse_bf16_, "lm_head_sparse_allowed_bf16_kernel");
        get_fn(fn_argmax_s1_, "argmax_stage1_kernel");
        get_fn(fn_argmax_s2_, "argmax_stage2_kernel");
        get_fn(fn_mips_prep_, "mips_prepare_query_kernel");
        get_fn(fn_zero_floats_, "zero_floats_kernel");
        get_fn(fn_mips_s1_, "mips_stage1_scan_topk_kernel");
        get_fn(fn_mips_s2_, "mips_stage2_rerank_bf16_kernel");
        get_fn(fn_mips_s2_argmax_, "mips_stage2_argmax_kernel");
        // Configure sm_89 100 KiB SMEM carveout (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9)
        if (cu_.cuFuncSetAttribute) {
            (void)cu_.cuFuncSetAttribute(fn_gemm_k4_batch4_, 9, 100);
            (void)cu_.cuFuncSetAttribute(fn_gemm_k4_batch4_8st_, 9, 100);
            (void)cu_.cuFuncSetAttribute(fn_gemm_k4_batch_, 9, 100);
        }

        // 4. Keep embed_tokens on host (saves 1.015 GiB VRAM on 7B; 14 KiB H2D/tok takes ~2 us!)
        embed_bf16_host_ = reinterpret_cast<const uint16_t*>(slm.get_tensor("embed_tokens.weight").data);

        // Upload shared buffers (with optional negative-control gamma perturbation + closed-form prefix kappa_d!)
        d_shared_cb_ = upload_tensor("shared_codebook");
        {
            const auto& gm_tv = slm.get_tensor("shared_gammas");
            std::vector<float> host_gammas(reinterpret_cast<const float*>(gm_tv.data),
                                           reinterpret_cast<const float*>(gm_tv.data) + m_stages_);
            if (std::fabs(opts.debug_perturb_gamma) > 0.0f && !host_gammas.empty()) {
                host_gammas[0] += opts.debug_perturb_gamma;
            }
            d_shared_gammas_ = alloc_and_upload(host_gammas.data(), host_gammas.size() * sizeof(float));
            if (d_draft_ > 0) {
                float kappa = 1.0f;
                if (opts.draft_kappa_mode == "rms") {
                    kappa = compute_prefix_kappa_rms(host_gammas, d_draft_);
                } else if (opts.draft_kappa_mode == "custom") {
                    kappa = opts.draft_kappa_custom;
                }
                std::vector<float> draft_g(d_draft_);
                for (int t = 0; t < d_draft_; ++t) draft_g[t] = host_gammas[t] * kappa;
                d_draft_gammas_ = alloc_and_upload(draft_g.data(), draft_g.size() * sizeof(float));
            } else {
                d_draft_gammas_ = d_shared_gammas_;
            }
        }
        d_signs_mlp_ = upload_tensor("signs_mlp");
        d_final_norm_ = upload_tensor("model.norm.weight");
        d_lm_head_bf16_ = upload_tensor(slm.lm_head_tensor_name());

        // 5. Repack & upload all layers into GPU-coalesced uint4/uint2 tiles
        auto t_rep0 = std::chrono::steady_clock::now();
        layers_.resize(num_layers_);
        for (int l = 0; l < num_layers_; ++l) {
            auto& ly = layers_[l];
            std::string pfx = "L" + std::to_string(l) + ".";
            ly.d_norm_attn = upload_tensor(pfx + "norm_attn");
            ly.d_norm_mlp = upload_tensor(pfx + "norm_mlp");
            if (slm.has_tensor(pfx + "q_norm")) {
                ly.d_q_norm = upload_tensor(pfx + "q_norm");
            }
            if (slm.has_tensor(pfx + "k_norm")) {
                ly.d_k_norm = upload_tensor(pfx + "k_norm");
            }
            if (slm.has_tensor(pfx + "k.bias")) {
                ly.d_k_bias = upload_tensor(pfx + "k.bias");
            }
            upload_fused_proj({pfx + "q", pfx + "k", pfx + "v"}, hidden_size_, ly.qkv);
            upload_fused_proj({pfx + "o"}, q_dim_, ly.o_proj);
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

        // Optional OptLR32 1.0b MIPS index (loaded when either target or draft uses mips10)
        if (mips_loaded_) {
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
        const int max_K = std::max({hidden_size_, inter_size_, q_dim_});
        const int max_M = std::max(2 * inter_size_, (num_q_heads_ + 2 * num_kv_heads_) * head_dim_);
        const int max_blocks = max_K / d_block_;
        const int max_n_grp = max_K / group_size_;
        d_h_ = alloc_gpu(static_cast<size_t>(BT_max) * hidden_size_ * sizeof(float));
        d_norm_ = alloc_gpu(static_cast<size_t>(BT_max) * hidden_size_ * sizeof(float));
        d_qkv_ = alloc_gpu(static_cast<size_t>(BT_max) * (num_q_heads_ + 2 * num_kv_heads_) * head_dim_ * sizeof(float));
        d_attn_out_ = alloc_gpu(static_cast<size_t>(BT_max) * q_dim_ * sizeof(float));
        d_gate_up_ = alloc_gpu(static_cast<size_t>(BT_max) * 2 * inter_size_ * sizeof(float));
        d_mlp_mid_ = alloc_gpu(static_cast<size_t>(BT_max) * inter_size_ * sizeof(float));
        d_x_f16_ = alloc_gpu(static_cast<size_t>(BT_max) * max_K * sizeof(uint16_t));
        d_x_sc_ = alloc_gpu(static_cast<size_t>(BT_max) * max_n_grp * sizeof(float));
        d_lut_ = alloc_gpu(static_cast<size_t>(BT_lut_max) * max_blocks * 128 * sizeof(float));
        splitk_cap_elems_ = static_cast<size_t>(16) * max_M;
        d_splitk_buf_ = alloc_gpu(splitk_cap_elems_ * sizeof(float));
        d_flash_o_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * num_q_heads_ * kFlashSplits * 128 * sizeof(float));
        d_flash_m_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * num_q_heads_ * kFlashSplits * sizeof(float));
        d_flash_l_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * num_q_heads_ * kFlashSplits * sizeof(float));
        d_logits_ = alloc_gpu(static_cast<size_t>(vocab_size_) * sizeof(float));
        // Bounded SpecGrammarLUT verify & sparse lm_head scratch (~5.9 MiB on 7B << 32 MiB gate!)
        d_verify_h_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * hidden_size_ * sizeof(float));
        d_verify_logits_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * vocab_size_ * sizeof(float));
        d_verify_argmax_ = alloc_gpu(static_cast<size_t>(kVerifyBatchMax) * sizeof(int));
        d_sparse_ids_ = alloc_gpu(static_cast<size_t>(vocab_size_) * sizeof(int));
        d_sparse_logits_ = alloc_gpu(static_cast<size_t>(vocab_size_) * sizeof(float));
        d_argmax_vals_ = alloc_gpu(256 * sizeof(float));
        d_argmax_ids_ = alloc_gpu(256 * sizeof(int));
        d_out_token_ = alloc_gpu(sizeof(int));
        d_pos_ = alloc_gpu(sizeof(int));
        if (mips_loaded_) {
            d_mips_h_rot_ = alloc_gpu(static_cast<size_t>(hidden_size_) * sizeof(float));
            d_mips_mu_dot_ = alloc_gpu(sizeof(float));
            d_mips_h_lr_ = alloc_gpu(static_cast<size_t>(mips_rank_) * sizeof(float));
            d_mips_cand_ids_ = alloc_gpu(512 * sizeof(int));
            d_mips_cand_scores_ = alloc_gpu(512 * sizeof(float));
        }

        host_emb_buf_.resize(static_cast<size_t>(BT_max) * hidden_size_);

        // 9. Capture CUDA Graphs: single-token greedy, full body-only (bt=1), and body-only prefix/draft graph!
        if (opts.use_cuda_graphs && cu_.has_graphs()) {
            capture_decode_graph();
            capture_body_only_graph();
            capture_draft_body_graph();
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
                           + (d_draft_ > 0 ? ("_SplitD" + std::to_string(d_draft_) + "_L" + std::to_string(draft_layers_active_)) : "")
                           + (opts_.prefill_mode == "lut" ? "_LUTPrefill" : "_WMMAPrefill")
                           + (use_kvhist20_ ? "_SplitSKVHist" : "")
                           + (graph_exec_greedy_ ? "_CUDAGraph" : "_Stream");
    }

    ~CudaSm89Engine() override {
        ensure_ctx();
        if (graph_exec_greedy_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(graph_exec_greedy_);
        if (graph_greedy_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(graph_greedy_);
        if (graph_exec_logits_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(graph_exec_logits_);
        if (graph_logits_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(graph_logits_);
        if (draft_body_graph_exec_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(draft_body_graph_exec_);
        if (draft_body_graph_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(draft_body_graph_);
        if (graph_exec_body_only_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(graph_exec_body_only_);
        if (graph_body_only_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(graph_body_only_);
        for (int b = 0; b <= kVerifyBatchMax; ++b) {
            if (verify_body_graph_exec_[b] && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(verify_body_graph_exec_[b]);
            if (verify_body_graph_[b] && cu_.cuGraphDestroy) cu_.cuGraphDestroy(verify_body_graph_[b]);
            if (verify_full_greedy_graph_exec_[b] && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(verify_full_greedy_graph_exec_[b]);
            if (verify_full_greedy_graph_[b] && cu_.cuGraphDestroy) cu_.cuGraphDestroy(verify_full_greedy_graph_[b]);
            if (draft_prefill_graph_exec_[b] && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(draft_prefill_graph_exec_[b]);
            if (draft_prefill_graph_[b] && cu_.cuGraphDestroy) cu_.cuGraphDestroy(draft_prefill_graph_[b]);
            if (draft_prefill_greedy_graph_exec_[b] && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(draft_prefill_greedy_graph_exec_[b]);
            if (draft_prefill_greedy_graph_[b] && cu_.cuGraphDestroy) cu_.cuGraphDestroy(draft_prefill_greedy_graph_[b]);
        }
        if (mips10_cands_graph_exec_ && cu_.cuGraphExecDestroy) cu_.cuGraphExecDestroy(mips10_cands_graph_exec_);
        if (mips10_cands_graph_ && cu_.cuGraphDestroy) cu_.cuGraphDestroy(mips10_cands_graph_);
        for (CUdeviceptr p : allocs_) {
            if (p && cu_.cuMemFree_v2) cu_.cuMemFree_v2(p);
        }
        if (stream_ && cu_.cuStreamDestroy_v2) cu_.cuStreamDestroy_v2(stream_);
        if (mod_ && cu_.cuModuleUnload) cu_.cuModuleUnload(mod_);
        if (used_primary_ctx_) {
            if (cu_.cuDevicePrimaryCtxRelease_v2) cu_.cuDevicePrimaryCtxRelease_v2(dev_);
        } else {
            if (ctx_ && cu_.cuCtxDestroy_v2) cu_.cuCtxDestroy_v2(ctx_);
        }
    }

    void reset_kv() override {
        cur_pos_ = 0;
        d_norm_resident_ptr_ = nullptr;
        cached_verify_slot_ptr_.clear();
    }

    void prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_logits) override {
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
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
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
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
        ensure_ctx();
        run_single_token_step(token_id, cur_pos_, true, false);
        ++cur_pos_;
        out_logits.resize(vocab_size_);
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H logits");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync decode");
    }

    int32_t decode_step_greedy(int32_t token_id) override {
        ensure_ctx();
        run_single_token_step(token_id, cur_pos_, false, true);
        ++cur_pos_;
        int32_t next_tok = 0;
        cu_check(cu_.cuMemcpyDtoHAsync_v2(&next_tok, d_out_token_, sizeof(int), stream_), "D2H argmax");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync greedy");
        return next_tok;
    }

    void layer0_linear_debug(const std::string& proj_short, const float* x_in, float* y_out) override {
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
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
            cu_check(cu_.cuMemcpyHtoD_v2(d_attn_out_, x_in, sizeof(float) * q_dim_), "H2D x");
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
        ensure_ctx();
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

    void rollback_kv(int32_t new_pos) override {
        cur_pos_ = std::clamp(new_pos, 0, max_ctx_);
        d_norm_resident_ptr_ = nullptr;
        cached_verify_slot_ptr_.clear();
    }

    void prefill_tokens_only(const std::vector<int32_t>& tokens,
                             std::vector<float>* out_last_hidden = nullptr) override {
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
        if (tokens.empty()) return;
        const bool need_h = (out_last_hidden != nullptr);
        if (tokens.size() >= 2) {
            prefill_batched(tokens, /*norm_last=*/need_h, /*norm_all=*/false, /*force_lut=*/false, /*use_draft=*/false);
        } else if (graph_exec_body_only_) {
            int pos = cur_pos_;
            if (pos >= max_ctx_) throw std::runtime_error("Context length exceeded max_context");
            int32_t tok = tokens[0];
            if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Token ID out of range");
            const uint16_t* emb_row = embed_bf16_host_ + static_cast<size_t>(tok) * hidden_size_;
            for (int d = 0; d < hidden_size_; ++d) host_emb_buf_[d] = bf16_to_f32(emb_row[d]);
            cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * hidden_size_), "H2D emb p1");
            cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos, sizeof(int)), "H2D pos p1");
            cu_check(cu_.cuGraphLaunch(graph_exec_body_only_, stream_), "cuGraphLaunch body_only p1");
            ++cur_pos_;
        } else {
            run_single_token_step(tokens[0], cur_pos_, false, false);
            ++cur_pos_;
            if (need_h) {
                int one = 1;
                float eps = hdr_.rms_norm_eps;
                void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_pref1");
            }
        }
        if (need_h) {
            if (static_cast<int>(out_last_hidden->size()) != hidden_size_) {
                out_last_hidden->resize(hidden_size_);
            }
            d_norm_resident_ptr_ = out_last_hidden->data();
        }
    }

    void decode_step_prefix_body(int32_t token_id, std::vector<float>& out_hidden) override {
        ensure_ctx();
        if (cur_pos_ >= max_ctx_) throw std::runtime_error("Context length exceeded max_context");
        if (token_id < 0 || token_id >= vocab_size_) throw std::runtime_error("Token ID out of range");

        const uint16_t* emb_row = embed_bf16_host_ + static_cast<size_t>(token_id) * hidden_size_;
        for (int d = 0; d < hidden_size_; ++d) host_emb_buf_[d] = bf16_to_f32(emb_row[d]);
        cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * hidden_size_), "H2D draft emb");
        cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &cur_pos_, sizeof(int)), "H2D draft pos");

        if (draft_body_graph_exec_) {
            cu_check(cu_.cuGraphLaunch(draft_body_graph_exec_, stream_), "cuGraphLaunch draft_body");
        } else {
            emit_prefix_body_single();
        }
        ++cur_pos_;
        // Keep final normed hidden vector GPU-resident in d_norm_ (zero D2H/H2D round-trip into lm_head_for_position!)
        if (static_cast<int>(out_hidden.size()) != hidden_size_) {
            out_hidden.resize(hidden_size_);
        }
        d_norm_resident_ptr_ = out_hidden.data();
    }

    void prefill_prefix_body_only(const std::vector<int32_t>& tokens, std::vector<float>& out_last_hidden) override {
        ensure_ctx();
        if (tokens.empty()) return;
        if (tokens.size() == 1) {
            decode_step_prefix_body(tokens[0], out_last_hidden);
            return;
        }
        // Batched prefix body across forced Jump-Forward prefix [last_committed, f_0..f_{L-1}]!
        prefill_batched(tokens, /*norm_last=*/true, /*norm_all=*/false, /*force_lut=*/true, /*use_draft=*/(d_draft_ > 0));
        if (static_cast<int>(out_last_hidden.size()) != hidden_size_) {
            out_last_hidden.resize(hidden_size_);
        }
        d_norm_resident_ptr_ = out_last_hidden.data();
    }

    int32_t decode_step_greedy_fast(int32_t token_id, int32_t active_vocab_limit = 0) override {
        ensure_ctx();
        if (!graph_exec_greedy_ || d_draft_ > 0) return -1;
        run_single_token_step(token_id, cur_pos_, false, true);
        ++cur_pos_;
        int32_t tok_id = 0;
        cu_check(cu_.cuMemcpyDtoHAsync_v2(&tok_id, d_out_token_, sizeof(int32_t), stream_), "D2H draft greedy");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync draft greedy");
        d_norm_resident_ptr_ = nullptr;
        if (active_vocab_limit > 0 && tok_id >= active_vocab_limit) return -2;
        return tok_id;
    }

    int32_t prefill_prefix_greedy_fast(const std::vector<int32_t>& tokens, int32_t active_vocab_limit = 0) override {
        ensure_ctx();
        const int bt = static_cast<int>(tokens.size());
        if (bt <= 0 || bt > kVerifyBatchMax || d_draft_ > 0 || !opts_.use_cuda_graphs || !cu_.has_graphs()) return -1;
        if (bt == 1) return decode_step_greedy_fast(tokens[0], active_vocab_limit);
        if (cur_pos_ + bt > max_ctx_) throw std::runtime_error("Prefill exceeds max_context");

        for (int b = 0; b < bt; ++b) {
            int32_t tok = tokens[b];
            if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Prefill token ID out of range");
            const uint16_t* row = embed_bf16_host_ + static_cast<size_t>(tok) * hidden_size_;
            float* dst = host_emb_buf_.data() + static_cast<size_t>(b) * hidden_size_;
            for (int d = 0; d < hidden_size_; ++d) dst[d] = bf16_to_f32(row[d]);
        }
        int pos0 = cur_pos_;
        cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * bt * hidden_size_), "H2D emb dpg");
        cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos0, sizeof(int)), "H2D pos0 dpg");

        if (!draft_prefill_greedy_graph_exec_[bt]) {
            if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
                float eps = hdr_.rms_norm_eps;
                emit_batch_verify_layers(bt, /*norm_all=*/false, /*force_lut=*/true, /*use_draft=*/false);
                CUdeviceptr d_h_last = d_h_ + static_cast<size_t>(bt - 1) * hidden_size_ * sizeof(float);
                int one = 1;
                void* rnf[] = {&d_h_last, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_dpg_cap");
                launch_lm_head(/*write_full_logits=*/false);
                if (cu_.cuStreamEndCapture(stream_, &draft_prefill_greedy_graph_[bt]) == 0 && draft_prefill_greedy_graph_[bt]) {
                    if (cu_.cuGraphInstantiateWithFlags(&draft_prefill_greedy_graph_exec_[bt], draft_prefill_greedy_graph_[bt], 0) != 0) {
                        cu_.cuGraphDestroy(draft_prefill_greedy_graph_[bt]);
                        draft_prefill_greedy_graph_[bt] = nullptr;
                        draft_prefill_greedy_graph_exec_[bt] = nullptr;
                    }
                }
            }
        }
        if (!draft_prefill_greedy_graph_exec_[bt]) return -1;
        cu_check(cu_.cuGraphLaunch(draft_prefill_greedy_graph_exec_[bt], stream_), "cuGraphLaunch dpg");
        int32_t tok_id = 0;
        cu_check(cu_.cuMemcpyDtoHAsync_v2(&tok_id, d_out_token_, sizeof(int32_t), stream_), "D2H dpg");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync dpg");
        cur_pos_ += bt;
        d_norm_resident_ptr_ = nullptr;
        if (active_vocab_limit > 0 && tok_id >= active_vocab_limit) return -2;
        return tok_id;
    }

    void lm_head_sparse_allowed(
        const float* h_final,
        const std::vector<int32_t>& allowed_ids,
        std::vector<float>& out_allowed_logits
    ) override {
        ensure_ctx();
        const int n_allowed = static_cast<int>(allowed_ids.size());
        out_allowed_logits.resize(n_allowed);
        if (n_allowed == 0) return;

        if (h_final != nullptr && h_final != d_norm_resident_ptr_) {
            cu_check(cu_.cuMemcpyHtoD_v2(d_norm_, h_final, sizeof(float) * hidden_size_), "H2D h_sparse");
            d_norm_resident_ptr_ = nullptr;
        }
        launch_sparse_lm_head_on(d_norm_, allowed_ids, out_allowed_logits);
    }

    void lm_head_for_position(
        const float* h_final,
        const std::vector<int32_t>* allowed_ids,
        bool is_draft,
        bool force_exact_fp16,
        std::vector<int32_t>& out_cand_ids,
        std::vector<float>& out_logits,
        bool* out_used_sparse = nullptr,
        bool* out_used_mips_fallback = nullptr
    ) override {
        ensure_ctx();
        if (out_used_sparse) *out_used_sparse = false;
        if (out_used_mips_fallback) *out_used_mips_fallback = false;

        if (h_final != nullptr && h_final != d_norm_resident_ptr_) {
            cu_check(cu_.cuMemcpyHtoD_v2(d_norm_, h_final, sizeof(float) * hidden_size_), "H2D h_pos");
            d_norm_resident_ptr_ = nullptr;
        }

        // 1. Dynamic-width exact sparse-allowed BF16 lm_head whenever 1 <= |M| <= 1024!
        if (allowed_ids != nullptr && !allowed_ids->empty() && allowed_ids->size() <= 1024) {
            out_cand_ids = *allowed_ids;
            launch_sparse_lm_head_on(d_norm_, out_cand_ids, out_logits);
            if (out_used_sparse) *out_used_sparse = true;
            return;
        }

        const bool want_mips = !force_exact_fp16 && mips_loaded_ && (is_draft ? draft_use_mips10_ : use_mips10_);
        if (!want_mips) {
            int grid_v = (vocab_size_ + 3) / 4;
            void* args[] = {&d_lm_head_bf16_, &d_norm_, &d_logits_, &vocab_size_, &hidden_size_};
            cu_check(cu_.cuLaunchKernel(fn_lm_head_bf16_, grid_v, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "lm_head_bf16_pos");
            out_cand_ids.clear();
            out_logits.resize(vocab_size_);
            cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H logits_pos");
            cu_check(cu_.cuStreamSynchronize(stream_), "sync lm_head_pos");
            return;
        }

        // mips10 Stage-1/2 top-512 exact BF16 candidates
        std::vector<int32_t> m_ids;
        std::vector<float> m_scores;
        launch_mips10_candidates_on(d_norm_, m_ids, m_scores);

        if (allowed_ids == nullptr) {
            out_cand_ids = std::move(m_ids);
            out_logits = std::move(m_scores);
            return;
        }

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
            launch_sparse_lm_head_on(d_norm_, out_cand_ids, out_logits);
            if (out_used_sparse) *out_used_sparse = true;
            if (out_used_mips_fallback) *out_used_mips_fallback = true;
        }
    }

    bool fetch_cached_verify_logits(int slot, std::vector<float>& out_logits) override {
        if (slot < 0 || static_cast<size_t>(slot) >= cached_verify_slot_ptr_.size()) return false;
        CUdeviceptr ptr = cached_verify_slot_ptr_[static_cast<size_t>(slot)];
        if (ptr == 0) return false;
        ensure_ctx();
        out_logits.resize(vocab_size_);
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits.data(), ptr, sizeof(float) * vocab_size_, stream_), "D2H cached_verify");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync cached_verify");
        return true;
    }

    void verify_batch_logits(
        const std::vector<int32_t>& tokens,
        const std::vector<uint8_t>& need_logits,
        const std::vector<const std::vector<int32_t>*>& allowed_masks,
        std::vector<std::vector<float>>& out_logits,
        std::vector<std::vector<int32_t>>& out_cand_ids,
        bool force_exact_fp16 = false,
        int* out_sparse_calls = nullptr,
        int* out_full_calls = nullptr,
        int* out_mips_fallbacks = nullptr,
        std::vector<int32_t>* out_greedy_tokens = nullptr,
        int32_t active_vocab_limit = 0
    ) override {
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
        cached_verify_slot_ptr_.clear();
        const size_t n = tokens.size();
        out_logits.assign(n, {});
        out_cand_ids.assign(n, {});
        if (out_greedy_tokens) out_greedy_tokens->assign(n, -1);
        if (n == 0) return;

        const int eff_V = (active_vocab_limit > 0 && active_vocab_limit < vocab_size_) ? active_vocab_limit : vocab_size_;
        const bool target_want_mips = !force_exact_fp16 && mips_loaded_ && use_mips10_;
        size_t idx = 0;
        while (idx < n) {
            cached_verify_slot_ptr_.assign(n, 0);
            int bt = static_cast<int>(std::min<size_t>(kVerifyBatchMax, n - idx));
            bool any_need = false;
            bool all_full_unmasked_greedy = (out_greedy_tokens != nullptr) && !target_want_mips && (bt >= 2);
            for (int p = 0; p < bt; ++p) {
                const size_t gp = idx + static_cast<size_t>(p);
                if (need_logits[gp]) {
                    any_need = true;
                    if (gp < allowed_masks.size() && allowed_masks[gp] != nullptr) {
                        all_full_unmasked_greedy = false;
                    }
                } else {
                    all_full_unmasked_greedy = false;
                }
            }

            // Ultra-fast 1-CUDA-Graph path for full-batch unconstrained/wide greedy verify (body + lm_head + argmax)!
            if (all_full_unmasked_greedy && opts_.use_cuda_graphs && cu_.has_graphs()) {
                if (cur_pos_ + bt > max_ctx_) throw std::runtime_error("Verify exceeds max_context");
                int pos0 = cur_pos_;
                for (int b = 0; b < bt; ++b) {
                    int tok = tokens[idx + static_cast<size_t>(b)];
                    if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Verify token ID out of range");
                    const uint16_t* row = embed_bf16_host_ + static_cast<size_t>(tok) * hidden_size_;
                    float* dst = host_emb_buf_.data() + static_cast<size_t>(b) * hidden_size_;
                    for (int d = 0; d < hidden_size_; ++d) dst[d] = bf16_to_f32(row[d]);
                }
                cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * bt * hidden_size_), "H2D emb fg");
                cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos0, sizeof(int)), "H2D pos0 fg");

                if (!verify_full_greedy_graph_exec_[bt] || verify_full_greedy_eff_v_[bt] != eff_V) {
                    if (verify_full_greedy_graph_exec_[bt]) {
                        cu_.cuGraphExecDestroy(verify_full_greedy_graph_exec_[bt]);
                        verify_full_greedy_graph_exec_[bt] = nullptr;
                    }
                    if (verify_full_greedy_graph_[bt]) {
                        cu_.cuGraphDestroy(verify_full_greedy_graph_[bt]);
                        verify_full_greedy_graph_[bt] = nullptr;
                    }
                    if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
                        emit_batch_verify_layers(bt, /*norm_all=*/true, /*force_lut=*/true, /*use_draft=*/false);
                        int grid_v = (vocab_size_ + 3) / 4;
                        int n_pos = bt;
                        int eff_v_arg = eff_V;
                        void* lm_a[] = {&d_lm_head_bf16_, &d_norm_, &d_verify_logits_, &vocab_size_, &hidden_size_, &n_pos};
                        cu_check(cu_.cuLaunchKernel(fn_lm_head_bf16_batch_, grid_v, 1, 1, 128, 1, 1, 0, stream_, lm_a, nullptr), "lm_head_fg_cap");
                        void* ab[] = {&d_verify_logits_, &d_verify_argmax_, &vocab_size_, &eff_v_arg, &n_pos};
                        cu_check(cu_.cuLaunchKernel(fn_argmax_batch_, n_pos, 1, 1, 256, 1, 1, 0, stream_, ab, nullptr), "argmax_fg_cap");
                        if (cu_.cuStreamEndCapture(stream_, &verify_full_greedy_graph_[bt]) == 0 && verify_full_greedy_graph_[bt]) {
                            if (cu_.cuGraphInstantiateWithFlags(&verify_full_greedy_graph_exec_[bt], verify_full_greedy_graph_[bt], 0) == 0) {
                                verify_full_greedy_eff_v_[bt] = eff_V;
                            } else {
                                cu_.cuGraphDestroy(verify_full_greedy_graph_[bt]);
                                verify_full_greedy_graph_[bt] = nullptr;
                                verify_full_greedy_graph_exec_[bt] = nullptr;
                            }
                        }
                    }
                }
                if (verify_full_greedy_graph_exec_[bt]) {
                    cu_check(cu_.cuGraphLaunch(verify_full_greedy_graph_exec_[bt], stream_), "cuGraphLaunch verify_fg");
                    int32_t host_toks[kVerifyBatchMax];
                    cu_check(cu_.cuMemcpyDtoHAsync_v2(host_toks, d_verify_argmax_, sizeof(int32_t) * bt, stream_), "D2H fg");
                    cu_check(cu_.cuStreamSynchronize(stream_), "sync fg");
                    cur_pos_ += bt;
                    for (int k = 0; k < bt; ++k) {
                        size_t gp = idx + static_cast<size_t>(k);
                        (*out_greedy_tokens)[gp] = host_toks[k];
                        cached_verify_slot_ptr_[gp] = d_verify_logits_ + static_cast<size_t>(k) * vocab_size_ * sizeof(float);
                    }
                    if (out_full_calls) *out_full_calls += bt;
                    idx += static_cast<size_t>(bt);
                    continue;
                }
            }

            if (bt == 1) {
                if (graph_exec_body_only_) {
                    int pos = cur_pos_;
                    if (pos >= max_ctx_) throw std::runtime_error("Context length exceeded max_context");
                    int32_t tok = tokens[idx];
                    if (tok < 0 || tok >= vocab_size_) throw std::runtime_error("Token ID out of range");
                    const uint16_t* emb_row = embed_bf16_host_ + static_cast<size_t>(tok) * hidden_size_;
                    for (int d = 0; d < hidden_size_; ++d) host_emb_buf_[d] = bf16_to_f32(emb_row[d]);
                    cu_check(cu_.cuMemcpyHtoD_v2(d_h_, host_emb_buf_.data(), sizeof(float) * hidden_size_), "H2D emb v1");
                    cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos, sizeof(int)), "H2D pos v1");
                    cu_check(cu_.cuGraphLaunch(graph_exec_body_only_, stream_), "cuGraphLaunch body_only");
                    ++cur_pos_;
                } else {
                    run_single_token_step(tokens[idx], cur_pos_, false, false);
                    ++cur_pos_;
                    if (any_need) {
                        int one = 1;
                        float eps = hdr_.rms_norm_eps;
                        void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                        cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_v1");
                    }
                }
            } else {
                std::vector<int32_t> chunk(tokens.begin() + idx, tokens.begin() + idx + bt);
                prefill_batched(chunk, /*norm_last=*/false, /*norm_all=*/any_need, /*force_lut=*/true, /*use_draft=*/false);
            }

            if (any_need) {
                std::vector<int> full_slots;
                std::vector<int> mips_slots;
                for (int p = 0; p < bt; ++p) {
                    const size_t gp = idx + static_cast<size_t>(p);
                    if (!need_logits[gp]) continue;
                    const std::vector<int32_t>* mask_p = (gp < allowed_masks.size()) ? allowed_masks[gp] : nullptr;
                    if (mask_p != nullptr && !mask_p->empty() && mask_p->size() <= 1024) {
                        CUdeviceptr hp = d_norm_ + static_cast<size_t>(p) * hidden_size_ * sizeof(float);
                        out_cand_ids[gp] = *mask_p;
                        launch_sparse_lm_head_on(hp, out_cand_ids[gp], out_logits[gp]);
                        if (out_sparse_calls) *out_sparse_calls += 1;
                    } else if (!target_want_mips) {
                        full_slots.push_back(p);
                    } else {
                        mips_slots.push_back(p);
                    }
                }

                // Single-read batched full BF16 lm_head across all active full_slots (<= 8)!
                if (full_slots.size() == 1) {
                    int p = full_slots[0];
                    size_t gp = idx + static_cast<size_t>(p);
                    CUdeviceptr hp = d_norm_ + static_cast<size_t>(p) * hidden_size_ * sizeof(float);
                    int grid_v = (vocab_size_ + 3) / 4;
                    void* args[] = {&d_lm_head_bf16_, &hp, &d_logits_, &vocab_size_, &hidden_size_};
                    cu_check(cu_.cuLaunchKernel(fn_lm_head_bf16_, grid_v, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "lm_head_v_s1");
                    const std::vector<int32_t>* mask_p = (gp < allowed_masks.size()) ? allowed_masks[gp] : nullptr;
                    if (out_greedy_tokens != nullptr && mask_p == nullptr) {
                        int eff_v_arg = eff_V;
                        int n_blk = 256;
                        void* a1[] = {&d_logits_, &d_argmax_vals_, &d_argmax_ids_, &eff_v_arg};
                        cu_check(cu_.cuLaunchKernel(fn_argmax_s1_, n_blk, 1, 1, 256, 1, 1, 0, stream_, a1, nullptr), "argmax_v_s1_1");
                        void* a2[] = {&d_argmax_vals_, &d_argmax_ids_, &d_verify_argmax_, &n_blk};
                        cu_check(cu_.cuLaunchKernel(fn_argmax_s2_, 1, 1, 1, 256, 1, 1, 0, stream_, a2, nullptr), "argmax_v_s1_2");
                        int32_t tok_id = 0;
                        cu_check(cu_.cuMemcpyDtoHAsync_v2(&tok_id, d_verify_argmax_, sizeof(int32_t), stream_), "D2H argmax_s1");
                        cu_check(cu_.cuStreamSynchronize(stream_), "sync argmax_s1");
                        (*out_greedy_tokens)[gp] = tok_id;
                        cached_verify_slot_ptr_[gp] = d_logits_;
                    } else {
                        out_cand_ids[gp].clear();
                        out_logits[gp].resize(vocab_size_);
                        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits[gp].data(), d_logits_, sizeof(float) * vocab_size_, stream_), "D2H v_s1");
                        cu_check(cu_.cuStreamSynchronize(stream_), "sync v_s1");
                    }
                    if (out_full_calls) *out_full_calls += 1;
                } else if (full_slots.size() >= 2) {
                    int n_pos = static_cast<int>(full_slots.size());
                    bool contiguous_slots = true;
                    for (int k = 0; k < n_pos; ++k) {
                        if (full_slots[k] != k) { contiguous_slots = false; break; }
                    }
                    CUdeviceptr h_in_ptr = d_norm_;
                    if (!contiguous_slots) {
                        for (int k = 0; k < n_pos; ++k) {
                            int p = full_slots[k];
                            CUdeviceptr src = d_norm_ + static_cast<size_t>(p) * hidden_size_ * sizeof(float);
                            CUdeviceptr dst = d_verify_h_ + static_cast<size_t>(k) * hidden_size_ * sizeof(float);
                            cu_check(cu_.cuMemcpyDtoDAsync_v2(dst, src, sizeof(float) * hidden_size_, stream_), "D2D verify_h");
                        }
                        h_in_ptr = d_verify_h_;
                    }
                    int grid_v = (vocab_size_ + 3) / 4;
                    void* args[] = {&d_lm_head_bf16_, &h_in_ptr, &d_verify_logits_, &vocab_size_, &hidden_size_, &n_pos};
                    cu_check(cu_.cuLaunchKernel(fn_lm_head_bf16_batch_, grid_v, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "lm_head_bf16_batch");
                    bool all_unmasked_greedy = (out_greedy_tokens != nullptr);
                    if (all_unmasked_greedy) {
                        for (int k = 0; k < n_pos; ++k) {
                            size_t gp = idx + static_cast<size_t>(full_slots[k]);
                            if (gp < allowed_masks.size() && allowed_masks[gp] != nullptr) {
                                all_unmasked_greedy = false;
                                break;
                            }
                        }
                    }
                    if (all_unmasked_greedy) {
                        int eff_v_arg = eff_V;
                        void* ab[] = {&d_verify_logits_, &d_verify_argmax_, &vocab_size_, &eff_v_arg, &n_pos};
                        cu_check(cu_.cuLaunchKernel(fn_argmax_batch_, n_pos, 1, 1, 256, 1, 1, 0, stream_, ab, nullptr), "argmax_batch");
                        int32_t host_toks[kVerifyBatchMax];
                        cu_check(cu_.cuMemcpyDtoHAsync_v2(host_toks, d_verify_argmax_, sizeof(int32_t) * n_pos, stream_), "D2H argmax_batch");
                        cu_check(cu_.cuStreamSynchronize(stream_), "sync argmax_batch");
                        for (int k = 0; k < n_pos; ++k) {
                            size_t gp = idx + static_cast<size_t>(full_slots[k]);
                            (*out_greedy_tokens)[gp] = host_toks[k];
                            cached_verify_slot_ptr_[gp] = d_verify_logits_ + static_cast<size_t>(k) * vocab_size_ * sizeof(float);
                        }
                    } else {
                        for (int k = 0; k < n_pos; ++k) {
                            size_t gp = idx + static_cast<size_t>(full_slots[k]);
                            out_cand_ids[gp].clear();
                            out_logits[gp].resize(vocab_size_);
                            CUdeviceptr src_l = d_verify_logits_ + static_cast<size_t>(k) * vocab_size_ * sizeof(float);
                            cu_check(cu_.cuMemcpyDtoHAsync_v2(out_logits[gp].data(), src_l, sizeof(float) * vocab_size_, stream_), "D2H verify_l");
                        }
                        cu_check(cu_.cuStreamSynchronize(stream_), "sync verify_batch_lm");
                    }
                    if (out_full_calls) *out_full_calls += n_pos;
                }

                // mips10 verify slots (with exact dynamic-size BF16 fallback if intersection with M_p is empty!)
                for (int p : mips_slots) {
                    size_t gp = idx + static_cast<size_t>(p);
                    CUdeviceptr hp = d_norm_ + static_cast<size_t>(p) * hidden_size_ * sizeof(float);
                    const std::vector<int32_t>* mask_p = (gp < allowed_masks.size()) ? allowed_masks[gp] : nullptr;
                    std::vector<int32_t> m_ids;
                    std::vector<float> m_scores;
                    launch_mips10_candidates_on(hp, m_ids, m_scores);
                    if (mask_p == nullptr) {
                        out_cand_ids[gp] = std::move(m_ids);
                        out_logits[gp] = std::move(m_scores);
                        if (out_full_calls) *out_full_calls += 1;
                    } else {
                        out_cand_ids[gp].clear();
                        out_logits[gp].clear();
                        for (size_t i = 0; i < m_ids.size(); ++i) {
                            if (std::binary_search(mask_p->begin(), mask_p->end(), m_ids[i])) {
                                out_cand_ids[gp].push_back(m_ids[i]);
                                out_logits[gp].push_back(m_scores[i]);
                            }
                        }
                        if (out_cand_ids[gp].empty()) {
                            out_cand_ids[gp] = *mask_p;
                            launch_sparse_lm_head_on(hp, out_cand_ids[gp], out_logits[gp]);
                            if (out_sparse_calls) *out_sparse_calls += 1;
                            if (out_mips_fallbacks) *out_mips_fallbacks += 1;
                        } else {
                            if (out_full_calls) *out_full_calls += 1;
                        }
                    }
                }
            }
            idx += bt;
        }
    }

    int32_t vocab_size() const override { return vocab_size_; }
    int32_t hidden_size() const override { return hidden_size_; }
    int32_t current_pos() const override { return cur_pos_; }
    int32_t max_context() const override { return max_ctx_; }
    int32_t num_layers() const override { return num_layers_; }
    int32_t m_stages() const override { return m_stages_; }
    int32_t draft_stages() const override { return d_draft_; }
    int32_t draft_layers() const override { return draft_layers_active_; }
    const std::string& head_mode() const override { return opts_.head_mode; }
    const std::string& kv_mode() const override { return opts_.kv_mode; }
    EngineStats stats() const override { return stats_; }

private:
    static constexpr int kFlashSplits = 16;
    static constexpr int kPrefillChunkWmma = 128;
    static constexpr int kPrefillChunkLut = 32;
    static constexpr int kVerifyBatchMax = 8;

    void ensure_ctx() const {
        if (cu_.cuCtxSetCurrent && ctx_) {
            cu_.cuCtxSetCurrent(ctx_);
        }
    }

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
        // Also saturates lightweight draft models (e.g., Qwen2.5-0.5B: row_ctas=4..38, n_grp=7..38)!
        int row_ctas = (total_M + 255) / 256;
        int sp = 1;
        if (row_ctas < 132) {
            if (row_ctas <= 24 && n_grp >= 64) sp = 16;
            else if (row_ctas <= 8 && n_grp >= 32) sp = 16;
            else if (row_ctas <= 36 && n_grp >= 24) sp = 8;
            else if (row_ctas <= 16 && n_grp >= 4) sp = std::min(n_grp, 8);
            else if (row_ctas <= 66 && n_grp >= 12) sp = 4;
            else if (n_grp >= 8) sp = 2;
            else if (row_ctas <= 48 && n_grp >= 4) sp = 2;
        }

        // Host-streamed two-pointer split-slab when d_draft_ > 0 (0 B extra VRAM, 0 B GPU repack spike!)
        // When d_draft_ == 0, keep exact v1.1 single-pointer unsplit layout in d_codes_prefix.
        const int eff_d = (d_draft_ > 0 && d_draft_ < m_stages_) ? d_draft_ : 0;
        const int sfx_stages = m_stages_ - eff_d;
        std::vector<uint8_t> s_tiled(static_cast<size_t>(M_tiles32) * n_grp * 32, 0);

        out.M = total_M;
        out.K = K;
        out.n_grp = n_grp;
        out.m_stages = m_stages_;
        out.d_draft = eff_d;
        out.d_block = d_block_;
        out.split_k = sp;

        if (eff_d == 0) {
            std::vector<uint8_t> c_tiled(static_cast<size_t>(M_tiles32) * n_grp * m_stages_ * 32 * bytes_per_stage, 0);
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
            out.d_codes_prefix = alloc_and_upload(c_tiled.data(), c_tiled.size());
            out.d_codes_suffix = 0;
            out.vram_bytes = c_tiled.size() + s_tiled.size();
        } else {
            std::vector<uint8_t> c_prefix(static_cast<size_t>(M_tiles32) * n_grp * eff_d * 32 * bytes_per_stage, 0);
            std::vector<uint8_t> c_suffix(static_cast<size_t>(M_tiles32) * n_grp * sfx_stages * 32 * bytes_per_stage, 0);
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
                    for (int st = 0; st < eff_d; ++st) {
                        uint8_t* dst = c_prefix.data()
                            + (((static_cast<size_t>(mt) * n_grp + g) * eff_d + st) * 32 + lane) * bytes_per_stage;
                        for (int b = 0; b < S_blk; ++b) {
                            dst[b] = src_c[(g * S_blk + b) * m_stages_ + st];
                        }
                    }
                    for (int st = eff_d; st < m_stages_; ++st) {
                        uint8_t* dst = c_suffix.data()
                            + (((static_cast<size_t>(mt) * n_grp + g) * sfx_stages + (st - eff_d)) * 32 + lane) * bytes_per_stage;
                        for (int b = 0; b < S_blk; ++b) {
                            dst[b] = src_c[(g * S_blk + b) * m_stages_ + st];
                        }
                    }
                }
            }
            // Single contiguous GPU allocation of exact size (c_prefix.size() + c_suffix.size()) == unsplit size!
            // c_prefix.size() is always a multiple of 256 B (32 * 8 or 32 * 16), giving 100% coalesced alignment
            // for both slabs while incurring 0 B extra VRAM and 0 MiB WDDM cuMemAlloc_v2 2 MiB page rounding!
            size_t total_c_bytes = c_prefix.size() + c_suffix.size();
            CUdeviceptr d_slab = alloc_gpu(total_c_bytes);
            cu_check(cu_.cuMemcpyHtoD_v2(d_slab, c_prefix.data(), c_prefix.size()), "cuMemcpyHtoD prefix");
            cu_check(cu_.cuMemcpyHtoD_v2(d_slab + c_prefix.size(), c_suffix.data(), c_suffix.size()), "cuMemcpyHtoD suffix");
            out.d_codes_prefix = d_slab;
            out.d_codes_suffix = d_slab + c_prefix.size();
            out.vram_bytes = total_c_bytes + s_tiled.size();
        }
        out.d_scales = alloc_and_upload(s_tiled.data(), s_tiled.size());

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

    void launch_gemv_single(const GpuPackedProj& proj, CUdeviceptr d_x, CUdeviceptr d_out, int add_to_out, bool use_draft = false) {
        launch_build_lut(d_x, 1, proj.K);
        int grid_m = (proj.M + 255) / 256;
        int sp = proj.split_k;
        CUdeviceptr target = (sp == 1) ? d_out : d_splitk_buf_;
        CUdeviceptr codes_p = proj.d_codes_prefix;
        CUdeviceptr codes_x = proj.d_codes_suffix;
        CUdeviceptr scales_p = proj.d_scales;
        CUdeviceptr bias_p = proj.d_bias;
        int M = proj.M, n_grp = proj.n_grp, d_sp = proj.d_draft, ms = proj.m_stages;
        int run_st = (use_draft && d_sp > 0) ? d_sp : ms;
        CUdeviceptr gm_p = (use_draft && d_sp > 0) ? d_draft_gammas_ : d_shared_gammas_;
        void* args[] = {&codes_p, &codes_x, &scales_p, &d_lut_, &gm_p, &bias_p,
                        &target, &M, &n_grp, &d_sp, &ms, &run_st, &sp, &add_to_out};
        CUfunction fn = (proj.d_block == 8) ? fn_gemv_ms8d_
                      : (run_st == 8 && d_sp == 0) ? fn_gemv_k4_8st_
                      : fn_gemv_k4_;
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

    void launch_gemm_batch(const GpuPackedProj& proj, CUdeviceptr d_x, CUdeviceptr d_out, int BT, int add_to_out,
                           bool force_lut = false, bool use_draft = false) {
        if (!force_lut && !use_draft && should_use_wmma(BT)) {
            int n_grp = proj.n_grp;
            void* ca[] = {&d_x, &d_x_f16_, &d_x_sc_, &BT, &n_grp};
            cu_check(cu_.cuLaunchKernel(fn_f32_to_fp16_gscale_, n_grp, BT, 1, 128, 1, 1, 0, stream_, ca, nullptr), "f32_to_fp16_gscale");

            int grid_m = (proj.M + 63) / 64;
            int grid_t = (BT + 127) / 128;
            CUdeviceptr codes_p = proj.d_codes_prefix;
            CUdeviceptr codes_x = proj.d_codes_suffix;
            CUdeviceptr scales_p = proj.d_scales;
            CUdeviceptr bias_p = proj.d_bias;
            int M = proj.M, d_sp = proj.d_draft, ms = proj.m_stages;
            void* args[] = {&codes_p, &codes_x, &scales_p, &d_shared_cb_, &d_shared_gammas_,
                            &d_x_f16_, &d_x_sc_, &bias_p, &d_out, &BT, &M, &n_grp, &d_sp, &ms, &add_to_out};
            CUfunction fn = (proj.d_block == 8) ? fn_gemm_ms8d_wmma_ : fn_gemm_k4_wmma_;
            cu_check(cu_.cuLaunchKernel(fn, grid_m, grid_t, 1, 256, 1, 1, 0, stream_, args, nullptr), "gemm_wmma");
            return;
        }
        launch_build_lut(d_x, BT, proj.K);
        const bool is_k4 = (proj.d_block != 8);
        const bool use_b4 = (is_k4 && BT <= 4);
        int grid_m = (proj.M + 127) / 128;
        int grid_t = use_b4 ? 1 : ((BT + 7) / 8);
        // For verify batches (BT <= kVerifyBatchMax), match proj.split_k EXACTLY (reusing existing d_splitk_buf_,
        // 0 B extra VRAM!) so gemm_batch and gemv_single have BIT-IDENTICAL group-sum reduction order (critical for
        // <=1e-4 logit parity and zero discrete codebook flips in kvhist20 online encoder!).
        int sp = 1;
        size_t max_fit = splitk_cap_elems_ / (static_cast<size_t>(BT) * static_cast<size_t>(proj.M));
        if (BT <= kVerifyBatchMax && proj.split_k > 1 && static_cast<size_t>(proj.split_k) <= max_fit) {
            sp = proj.split_k;
        } else if (grid_m * grid_t < 132 && proj.n_grp >= 8) {
            int want_sp = (grid_m * grid_t <= 36 && proj.n_grp >= 64) ? 8
                        : (grid_m * grid_t <= 66 && proj.n_grp >= 16) ? 4
                        : 2;
            sp = std::min<int>({want_sp, proj.n_grp, static_cast<int>(max_fit)});
            if (sp < 1) sp = 1;
        }
        CUdeviceptr target = (sp == 1) ? d_out : d_splitk_buf_;
        CUdeviceptr codes_p = proj.d_codes_prefix;
        CUdeviceptr codes_x = proj.d_codes_suffix;
        CUdeviceptr scales_p = proj.d_scales;
        CUdeviceptr bias_p = proj.d_bias;
        int M = proj.M, n_grp = proj.n_grp, d_sp = proj.d_draft, ms = proj.m_stages;
        int run_st = (use_draft && d_sp > 0) ? d_sp : ms;
        CUdeviceptr gm_p = (use_draft && d_sp > 0) ? d_draft_gammas_ : d_shared_gammas_;
        void* args[] = {&codes_p, &codes_x, &scales_p, &d_lut_, &gm_p, &bias_p,
                        &target, &BT, &M, &n_grp, &d_sp, &ms, &run_st, &sp, &add_to_out};
        CUfunction fn = use_b4 ? ((run_st == 8 && d_sp == 0) ? fn_gemm_k4_batch4_8st_ : fn_gemm_k4_batch4_)
                      : (is_k4 ? fn_gemm_k4_batch_ : fn_gemm_ms8d_batch_);
        unsigned int smem_b = is_k4 ? static_cast<unsigned int>(std::min(BT, 8) * 1024 * sizeof(float)) : 0u;
        cu_check(cu_.cuLaunchKernel(fn, grid_m, grid_t, sp, 128, 1, 1, smem_b, stream_, args, nullptr), "gemm_batch");

        if (sp > 1) {
            int red_grid = (M + 255) / 256;
            void* r_args[] = {&d_splitk_buf_, &bias_p, &d_out, &BT, &M, &sp, &add_to_out};
            cu_check(cu_.cuLaunchKernel(fn_reduce_splitk_batch_, red_grid, BT, 1, 256, 1, 1, 0, stream_, r_args, nullptr), "reduce_splitk_batch");
        }
    }

    void launch_sparse_lm_head_on(
        CUdeviceptr d_h_norm,
        const std::vector<int32_t>& allowed_ids,
        std::vector<float>& out_allowed_logits
    ) {
        int n_allowed = static_cast<int>(allowed_ids.size());
        out_allowed_logits.resize(n_allowed);
        if (n_allowed == 0) return;
        if (n_allowed > vocab_size_) throw std::runtime_error("allowed_ids exceeds vocab_size");
        cu_check(cu_.cuMemcpyHtoD_v2(d_sparse_ids_, allowed_ids.data(), sizeof(int) * n_allowed), "H2D sparse_ids");
        int grid_s = (n_allowed + 3) / 4;
        void* args[] = {&d_lm_head_bf16_, &d_h_norm, &d_sparse_ids_, &d_sparse_logits_,
                        &n_allowed, &vocab_size_, &hidden_size_};
        cu_check(cu_.cuLaunchKernel(fn_lm_head_sparse_bf16_, grid_s, 1, 1, 128, 1, 1, 0, stream_, args, nullptr), "lm_head_sparse_bf16");
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_allowed_logits.data(), d_sparse_logits_, sizeof(float) * n_allowed, stream_), "D2H sparse_logits");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync sparse_lm_head");
    }

    void launch_mips10_candidates_on(
        CUdeviceptr d_h_norm,
        std::vector<int32_t>& out_ids,
        std::vector<float>& out_scores
    ) {
        auto emit_mips_cands = [&](CUdeviceptr h_ptr) {
            int z1 = 1;
            void* za1[] = {&d_mips_mu_dot_, &z1};
            cu_check(cu_.cuLaunchKernel(fn_zero_floats_, 1, 1, 1, 32, 1, 1, 0, stream_, za1, nullptr), "zero_mu");
            void* za2[] = {&d_mips_h_lr_, &mips_rank_};
            cu_check(cu_.cuLaunchKernel(fn_zero_floats_, 1, 1, 1, 64, 1, 1, 0, stream_, za2, nullptr), "zero_hlr");

            int n_grp_m = hidden_size_ / 128;
            void* pa[] = {&h_ptr, &d_mips_mu_, &d_mips_lr_B_, &d_mips_rot_signs_,
                          &d_mips_h_rot_, &d_mips_mu_dot_, &d_mips_h_lr_, &hidden_size_, &mips_rank_};
            cu_check(cu_.cuLaunchKernel(fn_mips_prep_, n_grp_m, 1, 1, 128, 1, 1, 0, stream_, pa, nullptr), "mips_prep");

            int one = 1;
            int n_k4_blk = hidden_size_ / 16;
            void* la[] = {&d_mips_h_rot_, &d_lut_, &one, &n_k4_blk};
            cu_check(cu_.cuLaunchKernel(fn_lut_k4_, n_k4_blk, 1, 1, 128, 1, 1, 0, stream_, la, nullptr), "mips_lut_k4");

            CUdeviceptr null_logits = 0;
            void* s1a[] = {&d_mips_codes_, &d_mips_lr_P_i8_, &d_mips_lr_P_sc_, &d_mips_row_beta_,
                           &d_lut_, &d_mips_mu_dot_, &d_mips_h_lr_, &mips_g0_, &mips_g1_,
                           &null_logits, &d_mips_cand_ids_, &vocab_size_, &n_grp_m, &mips_rank_};
            cu_check(cu_.cuLaunchKernel(fn_mips_s1_, 256, 1, 1, 128, 1, 1, 0, stream_, s1a, nullptr), "mips_s1");

            int K_cand = 512;
            void* s2a[] = {&d_lm_head_bf16_, &h_ptr, &d_mips_cand_ids_, &d_mips_cand_scores_,
                           &null_logits, &K_cand, &hidden_size_};
            cu_check(cu_.cuLaunchKernel(fn_mips_s2_, K_cand / 4, 1, 1, 128, 1, 1, 0, stream_, s2a, nullptr), "mips_s2");
        };

        if (d_h_norm == d_norm_ && opts_.use_cuda_graphs && cu_.has_graphs()) {
            if (!mips10_cands_graph_exec_) {
                if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
                    emit_mips_cands(d_norm_);
                    if (cu_.cuStreamEndCapture(stream_, &mips10_cands_graph_) == 0 && mips10_cands_graph_) {
                        if (cu_.cuGraphInstantiateWithFlags(&mips10_cands_graph_exec_, mips10_cands_graph_, 0) != 0) {
                            cu_.cuGraphDestroy(mips10_cands_graph_);
                            mips10_cands_graph_ = nullptr;
                            mips10_cands_graph_exec_ = nullptr;
                        }
                    }
                }
            }
            if (mips10_cands_graph_exec_) {
                cu_check(cu_.cuGraphLaunch(mips10_cands_graph_exec_, stream_), "cuGraphLaunch mips10_cands");
            } else {
                emit_mips_cands(d_h_norm);
            }
        } else {
            emit_mips_cands(d_h_norm);
        }

        const int K_cand = 512;
        out_ids.resize(K_cand);
        out_scores.resize(K_cand);
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_ids.data(), d_mips_cand_ids_, sizeof(int) * K_cand, stream_), "D2H mips_ids");
        cu_check(cu_.cuMemcpyDtoHAsync_v2(out_scores.data(), d_mips_cand_scores_, sizeof(float) * K_cand, stream_), "D2H mips_scores");
        cu_check(cu_.cuStreamSynchronize(stream_), "sync mips_cands");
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
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;
                void* ra[] = {&d_qkv_, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &d_pos_,
                              &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kv_single_, num_q_heads_ + num_kv_heads_, 1, 1,
                                            head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_single");

                int nsp = kFlashSplits;
                void* fa1[] = {&d_qkv_, &kc_l, &vc_l, &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_split_, num_q_heads_, nsp, 1, 128, 1, 1, 0, stream_, fa1, nullptr), "flash_split");

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &head_dim_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_, num_q_heads_, 1, 1, 128, 1, 1, 0, stream_, fa2, nullptr), "flash_reduce");
            } else {
                CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kb_l = ly.d_k_bias;
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;

                void* rka[] = {&d_qkv_, &kb_l, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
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

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &head_dim_, &nsp};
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

    // Emit body-only single-token prefix draft pass up to d_norm_ (skips layers outside draft_layer_mask_ via residual identity!)
    // Captured into draft_body_graph_exec_ (CPU grammar & variable-width lm_head stay OUTSIDE graph!).
    void emit_prefix_body_single() {
        int one = 1;
        float eps = hdr_.rms_norm_eps;
        int n_fwht_blk = inter_size_ / mlp_fwht_block_;
        const bool use_d = (d_draft_ > 0);

        for (int l = 0; l < num_layers_; ++l) {
            if (use_d && !draft_layer_mask_[l]) continue;
            auto& ly = layers_[l];
            void* rn1[] = {&d_h_, &ly.d_norm_attn, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rn1, nullptr), "rmsnorm1_d");

            launch_gemv_single(ly.qkv, d_norm_, d_qkv_, 0, use_d);

            if (!use_kvhist20_) {
                CUdeviceptr kc_l = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vc_l = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;
                void* ra[] = {&d_qkv_, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &d_pos_,
                              &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kv_single_, num_q_heads_ + num_kv_heads_, 1, 1,
                                            head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_single_d");

                int nsp = kFlashSplits;
                void* fa1[] = {&d_qkv_, &kc_l, &vc_l, &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_split_, num_q_heads_, nsp, 1, 128, 1, 1, 0, stream_, fa1, nullptr), "flash_split_d");

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &head_dim_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_, num_q_heads_, 1, 1, 128, 1, 1, 0, stream_, fa2, nullptr), "flash_reduce_d");
            } else {
                CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kb_l = ly.d_k_bias;
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;

                void* rka[] = {&d_qkv_, &kb_l, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_pos_,
                               &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kvhist_single_, num_q_heads_ + num_kv_heads_, 1, 1,
                                            128, 1, 1, 0, stream_, rka, nullptr), "rope_kvhist_d");

                int nsp = kFlashSplits;
                void* dka[] = {&d_qkv_, &kb_l, &d_rope_cos_T_, &d_rope_sin_T_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l,
                               &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_kvhist_flash_split_, num_q_heads_, nsp, 1,
                                            128, 1, 1, 0, stream_, dka, nullptr), "kvhist_flash_split_d");

                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_, &head_dim_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_, num_q_heads_, 1, 1,
                                            128, 1, 1, 0, stream_, fa2, nullptr), "kvhist_flash_reduce_d");
            }

            launch_gemv_single(ly.o_proj, d_attn_out_, d_h_, 1, use_d);

            void* rn2[] = {&d_h_, &ly.d_norm_mlp, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rn2, nullptr), "rmsnorm2_d");
            launch_gemv_single(ly.gate_up, d_norm_, d_gate_up_, 0, use_d);

            void* swa[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &one, &inter_size_, &mlp_fwht_block_};
            cu_check(cu_.cuLaunchKernel(fn_swiglu_fwht_, n_fwht_blk, 1, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, swa, nullptr), "swiglu_fwht_d");

            launch_gemv_single(ly.down, d_mlp_mid_, d_h_, 1, use_d);
        }

        void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
        cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final_d");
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

    void capture_body_only_graph() {
        if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
            emit_single_token_body_and_head(false, false);
            int one = 1;
            float eps = hdr_.rms_norm_eps;
            void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_body_cap");
            if (cu_.cuStreamEndCapture(stream_, &graph_body_only_) == 0 && graph_body_only_) {
                if (cu_.cuGraphInstantiateWithFlags(&graph_exec_body_only_, graph_body_only_, 0) != 0) {
                    cu_.cuGraphDestroy(graph_body_only_);
                    graph_body_only_ = nullptr;
                    graph_exec_body_only_ = nullptr;
                }
            }
        }
    }

    void capture_draft_body_graph() {
        if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
            emit_prefix_body_single();
            if (cu_.cuStreamEndCapture(stream_, &draft_body_graph_) == 0 && draft_body_graph_) {
                if (cu_.cuGraphInstantiateWithFlags(&draft_body_graph_exec_, draft_body_graph_, 0) != 0) {
                    cu_.cuGraphDestroy(draft_body_graph_);
                    draft_body_graph_ = nullptr;
                    draft_body_graph_exec_ = nullptr;
                }
            }
        }
    }

    void run_single_token_step(int32_t token_id, int32_t pos, bool write_full_logits, bool greedy_only) {
        ensure_ctx();
        d_norm_resident_ptr_ = nullptr;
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

    void emit_batch_verify_layers(int BT, bool norm_all, bool force_lut, bool use_draft) {
        float eps = hdr_.rms_norm_eps;
        int n_fwht_blk = inter_size_ / mlp_fwht_block_;
        for (int l = 0; l < num_layers_; ++l) {
            if (use_draft && !draft_layer_mask_[l]) continue;
            auto& ly = layers_[l];
            void* rn1[] = {&d_h_, &ly.d_norm_attn, &d_norm_, &BT, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn1, nullptr), "rmsnorm1_b");

            launch_gemm_batch(ly.qkv, d_norm_, d_qkv_, BT, 0, force_lut, use_draft);

            if (!use_kvhist20_) {
                CUdeviceptr kc_l = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vc_l = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;
                void* ra[] = {&d_qkv_, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &d_pos_, &BT,
                              &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kv_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                            head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_batch");

                int nsp = kFlashSplits;
                void* fa1[] = {&d_qkv_, &kc_l, &vc_l, &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &BT, &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_split_batch_, num_q_heads_, nsp, BT,
                                            128, 1, 1, 0, stream_, fa1, nullptr), "flash_split_b");
                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_,
                               &BT, &num_q_heads_, &head_dim_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_batch_, num_q_heads_, BT, 1,
                                            128, 1, 1, 0, stream_, fa2, nullptr), "flash_reduce_b");
            } else {
                CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                CUdeviceptr kb_l = ly.d_k_bias;
                CUdeviceptr qn_l = ly.d_q_norm;
                CUdeviceptr kn_l = ly.d_k_norm;

                void* rka[] = {&d_qkv_, &kb_l, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_pos_, &BT,
                               &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                cu_check(cu_.cuLaunchKernel(fn_rope_kvhist_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                            128, 1, 1, 0, stream_, rka, nullptr), "rope_kvhist_batch");

                int nsp = kFlashSplits;
                void* dka[] = {&d_qkv_, &kb_l, &d_rope_cos_T_, &d_rope_sin_T_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                               &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l,
                               &d_flash_o_, &d_flash_m_, &d_flash_l_,
                               &d_pos_, &BT, &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_kvhist_flash_split_batch_, num_q_heads_, nsp, BT,
                                            128, 1, 1, 0, stream_, dka, nullptr), "kvhist_flash_split_b");
                void* fa2[] = {&d_flash_o_, &d_flash_m_, &d_flash_l_, &d_attn_out_,
                               &BT, &num_q_heads_, &head_dim_, &nsp};
                cu_check(cu_.cuLaunchKernel(fn_flash_reduce_batch_, num_q_heads_, BT, 1,
                                            128, 1, 1, 0, stream_, fa2, nullptr), "kvhist_flash_reduce_b");
            }

            launch_gemm_batch(ly.o_proj, d_attn_out_, d_h_, BT, 1, force_lut, use_draft);

            void* rn2[] = {&d_h_, &ly.d_norm_mlp, &d_norm_, &BT, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn2, nullptr), "rmsnorm2_b");

            launch_gemm_batch(ly.gate_up, d_norm_, d_gate_up_, BT, 0, force_lut, use_draft);

            void* swa[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &BT, &inter_size_, &mlp_fwht_block_};
            cu_check(cu_.cuLaunchKernel(fn_swiglu_fwht_, n_fwht_blk, BT, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, swa, nullptr), "swiglu_fwht_b");

            launch_gemm_batch(ly.down, d_mlp_mid_, d_h_, BT, 1, force_lut, use_draft);
        }
        if (norm_all) {
            void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &BT, &hidden_size_, &eps};
            cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final_all");
        }
    }

    // High-throughput batched prefill & verify for BOTH fp16 AND kvhist20 (chunks of BT=128 WMMA or BT<=16 LUT!)
    void prefill_batched(const std::vector<int32_t>& tokens,
                         bool norm_last = true,
                         bool norm_all = false,
                         bool force_lut = false,
                         bool use_draft = false) {
        ensure_ctx();
        const int total = static_cast<int>(tokens.size());
        if (cur_pos_ + total > max_ctx_) throw std::runtime_error("Prefill exceeds max_context");
        const int BT_max = (force_lut || use_draft || opts_.prefill_mode == "lut") ? 16 : kPrefillChunkWmma;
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
            cu_check(cu_.cuMemcpyHtoD_v2(d_pos_, &pos0, sizeof(int)), "H2D pos0 batch");

            // Fast CUDA Graph path for full-target batched verify (BT in [2..8], norm_all=true, force_lut=true, !use_draft)!
            if (BT >= 2 && BT <= kVerifyBatchMax && norm_all && force_lut && !use_draft
                && opts_.use_cuda_graphs && cu_.has_graphs()) {
                if (!verify_body_graph_exec_[BT]) {
                    if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
                        emit_batch_verify_layers(BT, /*norm_all=*/true, /*force_lut=*/true, /*use_draft=*/false);
                        if (cu_.cuStreamEndCapture(stream_, &verify_body_graph_[BT]) == 0 && verify_body_graph_[BT]) {
                            if (cu_.cuGraphInstantiateWithFlags(&verify_body_graph_exec_[BT], verify_body_graph_[BT], 0) != 0) {
                                cu_.cuGraphDestroy(verify_body_graph_[BT]);
                                verify_body_graph_[BT] = nullptr;
                                verify_body_graph_exec_[BT] = nullptr;
                            }
                        }
                    }
                }
                if (verify_body_graph_exec_[BT]) {
                    cu_check(cu_.cuGraphLaunch(verify_body_graph_exec_[BT], stream_), "cuGraphLaunch verify_body");
                    cur_pos_ += BT;
                    continue;
                }
            }

            // Fast CUDA Graph path for Jump-Forward draft prefill (BT in [2..8], norm_last=true, !norm_all, force_lut=true)!
            if (BT >= 2 && BT <= kVerifyBatchMax && !norm_all && norm_last && force_lut && t0 + BT == total
                && use_draft == (d_draft_ > 0) && opts_.use_cuda_graphs && cu_.has_graphs()) {
                if (!draft_prefill_graph_exec_[BT]) {
                    if (cu_.cuStreamBeginCapture_v2(stream_, 0) == 0) {
                        emit_batch_verify_layers(BT, /*norm_all=*/false, /*force_lut=*/true, /*use_draft=*/use_draft);
                        CUdeviceptr d_h_last = d_h_ + static_cast<size_t>(BT - 1) * hidden_size_ * sizeof(float);
                        int one = 1;
                        void* rnf[] = {&d_h_last, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                        cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_dpref_cap");
                        if (cu_.cuStreamEndCapture(stream_, &draft_prefill_graph_[BT]) == 0 && draft_prefill_graph_[BT]) {
                            if (cu_.cuGraphInstantiateWithFlags(&draft_prefill_graph_exec_[BT], draft_prefill_graph_[BT], 0) != 0) {
                                cu_.cuGraphDestroy(draft_prefill_graph_[BT]);
                                draft_prefill_graph_[BT] = nullptr;
                                draft_prefill_graph_exec_[BT] = nullptr;
                            }
                        }
                    }
                }
                if (draft_prefill_graph_exec_[BT]) {
                    cu_check(cu_.cuGraphLaunch(draft_prefill_graph_exec_[BT], stream_), "cuGraphLaunch draft_prefill");
                    cur_pos_ += BT;
                    continue;
                }
            }

            if (BT <= kVerifyBatchMax) {
                emit_batch_verify_layers(BT, norm_all, force_lut, use_draft);
                cur_pos_ += BT;
                if (!norm_all && norm_last && t0 + BT == total) {
                    CUdeviceptr d_h_last = d_h_ + static_cast<size_t>(BT - 1) * hidden_size_ * sizeof(float);
                    int one = 1;
                    void* rnf[] = {&d_h_last, &d_final_norm_, &d_norm_, &one, &hidden_size_, &eps};
                    cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, 1, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final_b");
                }
                continue;
            }

            for (int l = 0; l < num_layers_; ++l) {
                if (use_draft && !draft_layer_mask_[l]) continue;
                auto& ly = layers_[l];
                void* rn1[] = {&d_h_, &ly.d_norm_attn, &d_norm_, &BT, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn1, nullptr), "rmsnorm1_b");

                launch_gemm_batch(ly.qkv, d_norm_, d_qkv_, BT, 0, force_lut, use_draft);

                if (!use_kvhist20_) {
                    CUdeviceptr kc_l = d_k_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vc_l = d_v_cache_ + static_cast<size_t>(l) * kv_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr qn_l = ly.d_q_norm;
                    CUdeviceptr kn_l = ly.d_k_norm;
                    void* ra[] = {&d_qkv_, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &kc_l, &vc_l, &d_pos_, &BT,
                                  &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                    cu_check(cu_.cuLaunchKernel(fn_rope_kv_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                                head_dim_ / 2, 1, 1, 0, stream_, ra, nullptr), "rope_kv_batch");

                    void* pa[] = {&d_qkv_, &kc_l, &vc_l, &d_attn_out_, &pos0, &BT,
                                  &num_q_heads_, &num_kv_heads_, &head_dim_, &max_ctx_};
                    cu_check(cu_.cuLaunchKernel(fn_prefill_fp16_, num_q_heads_, BT, 1, 128, 1, 1, 0, stream_, pa, nullptr), "prefill_fp16");
                } else {
                    CUdeviceptr ks_l = d_k_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vs_l = d_v_sink_ + static_cast<size_t>(l) * kv_sink_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr kc_l = d_k_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr vc_l = d_v_codes_ + static_cast<size_t>(l) * kv_code_layer_elems_;
                    CUdeviceptr ksc_l = d_k_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr vsc_l = d_v_scales_ + static_cast<size_t>(l) * kv_sc_layer_elems_ * sizeof(uint16_t);
                    CUdeviceptr kb_l = ly.d_k_bias;
                    CUdeviceptr qn_l = ly.d_q_norm;
                    CUdeviceptr kn_l = ly.d_k_norm;

                    void* rka[] = {&d_qkv_, &kb_l, &qn_l, &kn_l, &eps, &d_rope_cos_, &d_rope_sin_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                                   &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_pos_, &BT,
                                   &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                    cu_check(cu_.cuLaunchKernel(fn_rope_kvhist_batch_, num_q_heads_ + num_kv_heads_, BT, 1,
                                                128, 1, 1, 0, stream_, rka, nullptr), "rope_kvhist_batch");

                    void* pka[] = {&d_qkv_, &kb_l, &d_rope_cos_T_, &d_rope_sin_T_, &d_kv_cb_, &kv_g0_, &kv_g1_,
                                   &ks_l, &vs_l, &kc_l, &vc_l, &ksc_l, &vsc_l, &d_attn_out_, &pos0, &BT,
                                   &num_q_heads_, &num_kv_heads_, &max_ctx_, &kv_sink_tokens_};
                    cu_check(cu_.cuLaunchKernel(fn_prefill_kvhist_, num_q_heads_, BT, 1,
                                                128, 1, 1, 0, stream_, pka, nullptr), "prefill_kvhist");
                }

                launch_gemm_batch(ly.o_proj, d_attn_out_, d_h_, BT, 1, force_lut, use_draft);

                void* rn2[] = {&d_h_, &ly.d_norm_mlp, &d_norm_, &BT, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rn2, nullptr), "rmsnorm2_b");

                launch_gemm_batch(ly.gate_up, d_norm_, d_gate_up_, BT, 0, force_lut, use_draft);

                void* swa[] = {&d_gate_up_, &d_signs_mlp_, &d_mlp_mid_, &BT, &inter_size_, &mlp_fwht_block_};
                cu_check(cu_.cuLaunchKernel(fn_swiglu_fwht_, n_fwht_blk, BT, 1, mlp_fwht_block_ / 2, 1, 1, 0, stream_, swa, nullptr), "swiglu_fwht_b");

                launch_gemm_batch(ly.down, d_mlp_mid_, d_h_, BT, 1, force_lut, use_draft);
            }

            cur_pos_ += BT;
            if (norm_all) {
                void* rnf[] = {&d_h_, &d_final_norm_, &d_norm_, &BT, &hidden_size_, &eps};
                cu_check(cu_.cuLaunchKernel(fn_rmsnorm_, BT, 1, 1, 256, 1, 1, 0, stream_, rnf, nullptr), "rmsnorm_final_all");
            } else if (norm_last && t0 + BT == total) {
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
    int q_dim_ = 0;
    int vocab_size_ = 0;
    int d_block_ = 8;
    int m_stages_ = 2;
    int group_size_ = 128;
    int mlp_fwht_block_ = 512;
    bool exact_k4_fwht_ = false;
    bool use_kvhist20_ = false;
    bool use_mips10_ = false;
    bool draft_use_mips10_ = false;
    bool mips_loaded_ = false;
    int d_draft_ = 0;
    std::vector<uint8_t> draft_layer_mask_;
    int draft_layers_active_ = 0;
    int max_ctx_ = 4096;
    int cur_pos_ = 0;
    const float* d_norm_resident_ptr_ = nullptr;
    size_t splitk_cap_elems_ = 0;
    bool used_primary_ctx_ = false;

    CudaDriverApi cu_{};
    CUdevice dev_ = 0;
    CUcontext ctx_ = nullptr;
    CUmodule mod_ = nullptr;
    CUstream stream_ = nullptr;
    CUgraph graph_greedy_ = nullptr;
    CUgraphExec graph_exec_greedy_ = nullptr;
    CUgraph graph_logits_ = nullptr;
    CUgraphExec graph_exec_logits_ = nullptr;
    CUgraph draft_body_graph_ = nullptr;
    CUgraphExec draft_body_graph_exec_ = nullptr;
    CUgraph graph_body_only_ = nullptr;
    CUgraphExec graph_exec_body_only_ = nullptr;
    CUgraph verify_body_graph_[kVerifyBatchMax + 1] = {};
    CUgraphExec verify_body_graph_exec_[kVerifyBatchMax + 1] = {};
    CUgraph verify_full_greedy_graph_[kVerifyBatchMax + 1] = {};
    CUgraphExec verify_full_greedy_graph_exec_[kVerifyBatchMax + 1] = {};
    int verify_full_greedy_eff_v_[kVerifyBatchMax + 1] = {};
    CUgraph draft_prefill_graph_[kVerifyBatchMax + 1] = {};
    CUgraphExec draft_prefill_graph_exec_[kVerifyBatchMax + 1] = {};
    CUgraph draft_prefill_greedy_graph_[kVerifyBatchMax + 1] = {};
    CUgraphExec draft_prefill_greedy_graph_exec_[kVerifyBatchMax + 1] = {};
    std::vector<CUdeviceptr> cached_verify_slot_ptr_;
    CUgraph mips10_cands_graph_ = nullptr;
    CUgraphExec mips10_cands_graph_exec_ = nullptr;

    CUfunction fn_rmsnorm_ = nullptr;
    CUfunction fn_lut_generic_ = nullptr;
    CUfunction fn_lut_k4_ = nullptr;
    CUfunction fn_gemv_ms8d_ = nullptr;
    CUfunction fn_gemv_k4_ = nullptr;
    CUfunction fn_gemv_k4_8st_ = nullptr;
    CUfunction fn_reduce_splitk_ = nullptr;
    CUfunction fn_reduce_splitk_batch_ = nullptr;
    CUfunction fn_gemm_ms8d_batch_ = nullptr;
    CUfunction fn_gemm_k4_batch_ = nullptr;
    CUfunction fn_gemm_k4_batch4_ = nullptr;
    CUfunction fn_gemm_k4_batch4_8st_ = nullptr;
    CUfunction fn_f32_to_fp16_gscale_ = nullptr;
    CUfunction fn_gemm_ms8d_wmma_ = nullptr;
    CUfunction fn_gemm_k4_wmma_ = nullptr;
    CUfunction fn_swiglu_fwht_ = nullptr;
    CUfunction fn_signs_fwht_only_ = nullptr;
    CUfunction fn_rope_kv_single_ = nullptr;
    CUfunction fn_rope_kv_batch_ = nullptr;
    CUfunction fn_flash_split_ = nullptr;
    CUfunction fn_flash_reduce_ = nullptr;
    CUfunction fn_flash_split_batch_ = nullptr;
    CUfunction fn_flash_reduce_batch_ = nullptr;
    CUfunction fn_prefill_fp16_ = nullptr;
    CUfunction fn_rope_kvhist_single_ = nullptr;
    CUfunction fn_rope_kvhist_batch_ = nullptr;
    CUfunction fn_kvhist_flash_split_ = nullptr;
    CUfunction fn_kvhist_flash_split_batch_ = nullptr;
    CUfunction fn_prefill_kvhist_ = nullptr;
    CUfunction fn_lm_head_bf16_ = nullptr;
    CUfunction fn_lm_head_bf16_batch_ = nullptr;
    CUfunction fn_argmax_batch_ = nullptr;
    CUfunction fn_lm_head_sparse_bf16_ = nullptr;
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
    CUdeviceptr d_draft_gammas_ = 0;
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
    CUdeviceptr d_verify_h_ = 0;
    CUdeviceptr d_verify_logits_ = 0;
    CUdeviceptr d_verify_argmax_ = 0;
    CUdeviceptr d_sparse_ids_ = 0;
    CUdeviceptr d_sparse_logits_ = 0;
    CUdeviceptr d_argmax_vals_ = 0;
    CUdeviceptr d_argmax_ids_ = 0;
    CUdeviceptr d_out_token_ = 0;
    CUdeviceptr d_pos_ = 0;

    EngineStats stats_;
};

}  // namespace slm
