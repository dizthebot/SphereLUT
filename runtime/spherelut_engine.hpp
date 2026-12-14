#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slm {

struct RunOptions {
    std::string kv_mode = "fp16";        // "fp16" | "kvhist20"
    std::string head_mode = "fp16";      // "fp16" | "mips10"
    std::string lut_mode = "auto";       // "auto" | "fp32" | "i16" | "i8"
    std::string prefill_mode = "auto";   // "auto" | "wmma" | "lut"
    int max_context = 4096;
    int num_threads = 8;
    bool use_cuda_graphs = true;
    int mips_top_k = 0;  // 0 = use header default (512)
    bool verbose = false;
};

struct EngineStats {
    double load_ms = 0.0;
    double repack_ms = 0.0;
    double active_mem_gib = 0.0;
    double peak_vram_gib = 0.0;
    double kv_mem_mib = 0.0;
    std::string backend_name;
    std::string kernel_info;
};

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;
    virtual void reset_kv() = 0;
    virtual void prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_logits) = 0;
    virtual void decode_step(int32_t token_id, std::vector<float>& out_logits) = 0;
    virtual int32_t prefill_greedy(const std::vector<int32_t>& tokens) = 0;
    virtual int32_t decode_step_greedy(int32_t token_id) = 0;
    virtual void layer0_linear_debug(const std::string& proj_short, const float* x_in, float* y_out) = 0;
    // Benchmark helper: populate KV cache up to `target_len` positions using real KV rows so tg@S=target_len
    // measures exact full-context attention bandwidth without spending 10 minutes prefilling S=16384 on CPU.
    virtual void seed_kv_for_bench(int target_len) = 0;
    virtual int32_t vocab_size() const = 0;
    virtual int32_t hidden_size() const = 0;
    virtual int32_t current_pos() const = 0;
    virtual EngineStats stats() const = 0;
};

}  // namespace slm
