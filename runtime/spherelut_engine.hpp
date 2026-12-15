#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace slm {

struct RunOptions {
    std::string kv_mode = "fp16";           // "fp16" | "kvhist20"
    std::string head_mode = "fp16";         // "fp16" | "mips10"
    std::string draft_head_mode = "auto";   // "auto" (match head_mode) | "fp16" | "mips10"
    std::string lut_mode = "auto";          // "auto" | "fp32" | "i16" | "i8"
    std::string prefill_mode = "auto";      // "auto" | "wmma" | "lut"
    int max_context = 4096;
    int num_threads = 8;
    bool use_cuda_graphs = true;
    int mips_top_k = 0;  // 0 = use header default (512)
    bool verbose = false;

    // SphereLUT v2 (SpecGrammarLUT) 2D Self-Speculation options
    // draft_stages == 0 keeps the original unsplit v1.1 single-pointer weight layout (0 overhead).
    // draft_stages in [1 .. m_stages - 1] triggers host-streamed two-pointer split-slab loading
    // (0 B extra weight VRAM, 0 B repack spike, 0 B extra KV VRAM).
    int draft_stages = 0;
    int draft_layers = 0;                   // 0 = all layers; >0 = active subset |L_draft|
    std::string draft_kappa_mode = "rms";   // "rms" | "ones" | "custom"
    float draft_kappa_custom = 1.0f;

    // Negative-control perturbation knobs (strictly 0 / false in production!)
    float debug_perturb_gamma = 0.0f;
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

// Deterministic active draft layer subset L_draft (Section 3.1):
// Retains anchor layers {0, N_L - 1} plus uniformly strided interior layers
//   1 + floor(k * (N_L - 2) / (|L_draft| - 2)) for k = 0 .. |L_draft| - 3.
inline std::vector<uint8_t> compute_draft_layer_mask(int num_layers, int draft_layers) {
    std::vector<uint8_t> mask(std::max(0, num_layers), 0);
    if (num_layers <= 0) return mask;
    if (draft_layers <= 0 || draft_layers >= num_layers) {
        std::fill(mask.begin(), mask.end(), 1);
        return mask;
    }
    mask[0] = 1;
    if (draft_layers == 1) return mask;
    mask[num_layers - 1] = 1;
    if (draft_layers == 2) return mask;
    const int interior = draft_layers - 2;
    const int span = num_layers - 2;
    for (int k = 0; k < interior; ++k) {
        int idx = 1 + (k * span) / interior;
        if (idx >= 1 && idx < num_layers - 1) mask[idx] = 1;
    }
    return mask;
}

// Closed-form prefix RMS rescaling kappa_d = sqrt(sum_{t<S} gamma_t^2 / sum_{t<d} gamma_t^2).
inline float compute_prefix_kappa_rms(const std::vector<float>& gammas, int d_stages) {
    const int S = static_cast<int>(gammas.size());
    if (d_stages <= 0 || d_stages >= S) return 1.0f;
    double sum_full = 0.0;
    double sum_pref = 0.0;
    for (int t = 0; t < S; ++t) {
        double g2 = static_cast<double>(gammas[t]) * static_cast<double>(gammas[t]);
        sum_full += g2;
        if (t < d_stages) sum_pref += g2;
    }
    if (sum_pref <= 1e-30) return 1.0f;
    return static_cast<float>(std::sqrt(sum_full / sum_pref));
}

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

    // SphereLUT v2 (SpecGrammarLUT) Self-Speculation, KV Rollback, & Sparse lm_head Interface
    virtual void rollback_kv(int32_t new_pos) = 0;
    virtual void prefill_tokens_only(const std::vector<int32_t>& tokens,
                                     std::vector<float>* out_last_hidden = nullptr) = 0;
    virtual void decode_step_prefix_body(int32_t token_id, std::vector<float>& out_hidden) = 0;
    virtual void prefill_prefix_body_only(const std::vector<int32_t>& tokens, std::vector<float>& out_last_hidden) = 0;
    // Optional fast GPU-graphed unconstrained greedy step (advances KV by 1 token, returns greedy token ID,
    // -2 if greedy token >= active_vocab_limit with d_norm_ resident, or -1 if unsupported).
    virtual int32_t decode_step_greedy_fast(int32_t token_id, int32_t active_vocab_limit = 0) {
        (void)token_id;
        (void)active_vocab_limit;
        return -1;
    }
    // Optional fast GPU-graphed batched prefix + greedy argmax for 2..8 tokens (used for Win C catchup
    // and Jump-Forward prefix on wide/unconstrained states; returns token ID, -2 if >= active_vocab_limit
    // with d_norm_ GPU-resident, or -1 if unsupported).
    virtual int32_t prefill_prefix_greedy_fast(const std::vector<int32_t>& tokens, int32_t active_vocab_limit = 0) {
        (void)tokens;
        (void)active_vocab_limit;
        return -1;
    }
    virtual void lm_head_sparse_allowed(
        const float* h_final,
        const std::vector<int32_t>& allowed_ids,
        std::vector<float>& out_allowed_logits
    ) = 0;
    // Evaluate lm_head for one hidden state under optional grammar mask:
    // - If allowed_ids != nullptr && 1 <= |allowed_ids| <= 1024: exact dynamic-width sparse BF16 lm_head.
    // - Else if force_exact_fp16 || effective head_mode == "fp16": exact full BF16 lm_head (out_cand_ids empty -> [0..V-1]).
    // - Else ("mips10"): Stage-1/2 top-K rerank intersected with allowed_ids; falls back to exact sparse BF16 if empty!
    virtual void lm_head_for_position(
        const float* h_final,
        const std::vector<int32_t>* allowed_ids,
        bool is_draft,
        bool force_exact_fp16,
        std::vector<int32_t>& out_cand_ids,
        std::vector<float>& out_logits,
        bool* out_used_sparse = nullptr,
        bool* out_used_mips_fallback = nullptr
    ) = 0;
    // Single-read batched full-target verify pass over `tokens` (n_tok <= 8 for Fused F+D, chunked if >8):
    // Overwrites KV slots [cur_pos() .. cur_pos() + tokens.size() - 1] across ALL layers and full S stages,
    // advancing cur_pos() by tokens.size(), and evaluating lm_head ONLY on positions where need_logits[p] != 0.
    virtual void verify_batch_logits(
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
    ) = 0;
    // Fetch already-computed full-vocab logits for verify position `slot` from the last verify_batch_logits
    // call (0.1 ms D2H on GPU, avoids full 28-layer recompute on rare wide-grammar argmax rejection!).
    virtual bool fetch_cached_verify_logits(int slot, std::vector<float>& out_logits) {
        (void)slot;
        (void)out_logits;
        return false;
    }

    virtual int32_t vocab_size() const = 0;
    virtual int32_t hidden_size() const = 0;
    virtual int32_t current_pos() const = 0;
    virtual int32_t max_context() const = 0;
    virtual int32_t num_layers() const = 0;
    virtual int32_t m_stages() const = 0;
    virtual int32_t draft_stages() const = 0;
    virtual int32_t draft_layers() const = 0;
    virtual const std::string& head_mode() const = 0;
    virtual const std::string& kv_mode() const = 0;
    virtual EngineStats stats() const = 0;
};

}  // namespace slm
