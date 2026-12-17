#pragma once

#include "slm_format.hpp"
#include "spherelut_engine.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace slm {

// Ultra-low-latency pinned spin-barrier thread pool for Ryzen 7 9800X3D (8 physical cores)
class SpinThreadPool {
public:
    explicit SpinThreadPool(int num_threads);
    ~SpinThreadPool();

    SpinThreadPool(const SpinThreadPool&) = delete;
    SpinThreadPool& operator=(const SpinThreadPool&) = delete;

    int num_threads() const { return n_threads_; }

    // Execute fn(tid, n_threads) in parallel on [0..n_threads-1] (caller executes tid=0)
    void parallel_for(const std::function<void(int, int)>& fn);

private:
    void worker_loop(int tid);

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<int> done_count_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)>* cur_fn_ = nullptr;
};

// Packed CPU linear projection stored in cache-line-aligned 64-row tile layout:
//   When d_draft == 0 (unsplit v1.1 mode):
//     codes_tiled:  [n_tiles64, n_grp, m_stages, S_blk, 64] uint8
//   When d_draft > 0 (host-streamed two-pointer split-slab, 0 B extra weight RAM!):
//     codes_prefix: [n_tiles64, n_grp, d_draft, S_blk, 64] uint8
//     codes_suffix: [n_tiles64, n_grp, m_stages - d_draft, S_blk, 64] uint8
//   scales_tiled: [n_tiles64, n_grp, 64] uint8 FP8 E4M3FN
struct CpuPackedProj {
    int M = 0;
    int K = 0;
    int n_grp = 0;
    int S_blk = 0;
    int m_stages = 0;
    int d_draft = 0;
    int n_tiles64 = 0;
    std::vector<uint8_t> codes_tiled;
    std::vector<uint8_t> codes_prefix;
    std::vector<uint8_t> codes_suffix;
    std::vector<uint8_t> scales_tiled;
    std::vector<float> bias;  // empty if no bias
};

struct CpuLayer {
    const float* norm_attn = nullptr;
    const float* norm_mlp = nullptr;
    const float* q_norm = nullptr;  // [head_dim] or nullptr (Qwen3 per-head QK-RMSNorm)
    const float* k_norm = nullptr;  // [head_dim] or nullptr (Qwen3 per-head QK-RMSNorm)
    CpuPackedProj qkv;      // Fused [M_q + M_k + M_v, D]
    CpuPackedProj o_proj;   // [D, q_dim]
    CpuPackedProj gate_up;  // Fused [2 * I, D]
    CpuPackedProj down;     // [D, I]
    // Copy of k_bias [H_kv * d_h] for kvhist20 analytical RoPE(k_bias, s) split
    std::vector<float> k_bias;
};

struct CpuMipsIndex {
    bool enabled = false;
    int rank = 0;
    int k_stages = 0;
    int top_k = 512;
    int g_cnt = 0;
    const float* mu = nullptr;           // [D]
    const uint16_t* lr_B = nullptr;      // [D, r] F16
    const int8_t* lr_P_i8 = nullptr;     // [V, r] I8
    const uint16_t* lr_P_scale = nullptr;// [V] F16
    const float* rot_signs = nullptr;    // [D]
    std::vector<float> gammas;           // [k_stages]
    const uint16_t* row_beta = nullptr;  // [V] F16
    // Repacked tiled codes for AVX-512 Stage-1 scan: [V_tiles64, k_stages, g_cnt, 64] uint8
    int v_tiles64 = 0;
    std::vector<uint8_t> codes_tiled;
    std::vector<float> lr_B_f32;         // [D, r] F32 pre-converted (small: 3584*32*4 = 448 KiB)
    std::vector<float> lr_P_scale_f32;   // [V] F32
    std::vector<float> row_beta_f32;     // [V] F32
};

class CpuAvx512Engine final : public InferenceEngine {
public:
    CpuAvx512Engine(const SlmFile& slm, const RunOptions& opts);
    ~CpuAvx512Engine() override = default;

    void reset_kv() override;
    void prefill(const std::vector<int32_t>& tokens, std::vector<float>& out_logits) override;
    void decode_step(int32_t token_id, std::vector<float>& out_logits) override;
    int32_t prefill_greedy(const std::vector<int32_t>& tokens) override;
    int32_t decode_step_greedy(int32_t token_id) override;
    void layer0_linear_debug(const std::string& proj_short, const float* x_in, float* y_out) override;
    void seed_kv_for_bench(int target_len) override;

    // SphereLUT v2 SpecGrammarLUT overrides
    void rollback_kv(int32_t new_pos) override;
    void prefill_tokens_only(const std::vector<int32_t>& tokens,
                             std::vector<float>* out_last_hidden = nullptr) override;
    void decode_step_prefix_body(int32_t token_id, std::vector<float>& out_hidden) override;
    void prefill_prefix_body_only(const std::vector<int32_t>& tokens, std::vector<float>& out_last_hidden) override;
    void lm_head_sparse_allowed(
        const float* h_final,
        const std::vector<int32_t>& allowed_ids,
        std::vector<float>& out_allowed_logits
    ) override;
    void lm_head_for_position(
        const float* h_final,
        const std::vector<int32_t>* allowed_ids,
        bool is_draft,
        bool force_exact_fp16,
        std::vector<int32_t>& out_cand_ids,
        std::vector<float>& out_logits,
        bool* out_used_sparse = nullptr,
        bool* out_used_mips_fallback = nullptr
    ) override;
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
    ) override;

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
    void forward_token_hidden(int32_t token_id, int32_t pos, float* h_out, bool use_draft = false);
    void forward_batch_hidden(const int32_t* token_ids, int BT, int32_t pos0, float* h_last_out,
                              const uint8_t* need_h_mask = nullptr, float* h_all_out = nullptr);
    void build_lut(const float* x, int K, float* lut_fp32, int16_t* lut_i16, float* lut_grp_scale, int8_t* lut_i8, float* lut_i8_scale) const;
    void gemv_packed(const CpuPackedProj& proj, const float* x, float* y, bool add_to_y, bool use_draft = false);
    void gemm_packed_batch(const CpuPackedProj& proj, const float* x_batch, float* y_batch, int BT, bool add_to_y);
    void lm_head_forward(const float* h_final, float* logits_out, int32_t* greedy_out);
    void lm_head_forward_exact_bf16(const float* h_final, float* logits_out, int32_t* greedy_out);
    void lm_head_mips_candidates(const float* h_final, std::vector<int32_t>& out_ids, std::vector<float>& out_scores);
    void attention_step(int layer_idx, int pos, const float* q, const float* k, const float* v, float* attn_out);
    void attention_step_kvhist20(int layer_idx, int pos, const float* q, const float* k_nobias, const float* v, float* attn_out);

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
    int gqa_rep_ = 1;
    int vocab_size_ = 0;
    int d_block_ = 8;
    int m_stages_ = 2;
    int group_size_ = 128;
    int mlp_fwht_block_ = 512;
    bool exact_k4_fwht_ = false;
    bool use_kvhist20_ = false;
    bool use_mips10_ = false;
    bool draft_use_mips10_ = false;
    int lut_mode_id_ = 0;  // 0=fp32 (exact), 1=i16 (VPERMI2W), 2=i8 (VPERMI2B)
    int d_draft_ = 0;
    int draft_layers_active_ = 0;
    std::vector<uint8_t> draft_layer_mask_;
    std::vector<float> draft_gammas_;

    int cur_pos_ = 0;
    int max_ctx_ = 4096;

    std::unique_ptr<SpinThreadPool> pool_;

    const float* shared_cb_ = nullptr;    // [128, d_block]
    std::vector<float> shared_gammas_;    // [m_stages]
    const float* signs_mlp_ = nullptr;    // [inter_size]
    const uint16_t* embed_bf16_ = nullptr;// [V, D]
    const uint16_t* lm_head_bf16_ = nullptr; // [V, D]
    const float* final_norm_ = nullptr;   // [D]

    std::vector<CpuLayer> layers_;
    CpuMipsIndex mips_;

    // KV-hist 2.0b metadata
    int kv_sink_tokens_ = 4;
    int kv_d_block_ = 8;
    int kv_m_stages_ = 2;
    const float* kv_cb_ = nullptr;        // [128, 8]
    std::vector<float> kv_gammas_;        // [2]

    // Precomputed RoPE tables [max_ctx, head_dim/2]
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // FP16 KV cache: [L, H_kv, max_ctx, head_dim]
    std::vector<uint16_t> k_cache_fp16_;
    std::vector<uint16_t> v_cache_fp16_;

    // kvhist20 KV cache:
    //   sink FP16: [L, H_kv, sink, d_h]
    //   quantized codes: [L, H_kv, max_ctx, d_h/8, 2] uint8
    //   quantized scales: [L, H_kv, max_ctx] uint16 (FP16)
    std::vector<uint16_t> k_sink_fp16_;
    std::vector<uint16_t> v_sink_fp16_;
    std::vector<uint8_t> k_codes_20_;
    std::vector<uint8_t> v_codes_20_;
    std::vector<uint16_t> k_scales_20_;
    std::vector<uint16_t> v_scales_20_;

    // Scratch activation buffers (aligned, zero per-token heap allocations!)
    std::vector<float> buf_h_;
    std::vector<float> buf_norm_;
    std::vector<float> buf_qkv_;
    std::vector<float> buf_attn_out_;
    std::vector<float> buf_gate_up_;
    std::vector<float> buf_mlp_mid_;
    std::vector<float> buf_lut_fp32_;      // [max_blocks, 256] (signed [+LUT, -LUT] for branchless lookup!)
    std::vector<int16_t> buf_lut_i16_;     // [max_blocks, 128]
    std::vector<float> buf_lut_i16_sc_;    // [max_grp]
    std::vector<int8_t> buf_lut_i8_;       // [max_blocks, 128]
    std::vector<float> buf_lut_i8_sc_;     // [max_grp]
    std::vector<float> buf_scores_;        // [H_q, max_ctx]
    std::vector<float> buf_mips_s1_;       // [V]

    // Lazy batched prefill buffers (BT <= 16 -> 16x weight DDR5 reuse, fits inside 9800X3D 96 MiB V-Cache!)
    static constexpr int kCpuBatchMax = 16;
    std::vector<float> b_h_;
    std::vector<float> b_norm_;
    std::vector<float> b_qkv_;
    std::vector<float> b_attn_out_;
    std::vector<float> b_gate_up_;
    std::vector<float> b_mlp_mid_;
    std::vector<float> b_lut_fp32_;
    std::vector<int16_t> b_lut_i16_;
    std::vector<float> b_lut_i16_sc_;
    std::vector<int8_t> b_lut_i8_;
    std::vector<float> b_lut_i8_sc_;

    EngineStats stats_;
};

}  // namespace slm
