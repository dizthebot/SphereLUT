#pragma once
// SphereLUT v2 (SpecGrammarLUT) Unified Exact F+D Self-Speculative + Grammar/CRANE Decoder
// & Architected Branch-1C Dual-Engine SpeculativePairEngine
//
// Strictly implements Spec Section 3.2 (F+D state machine, atomic KV rollback, dynamic-width
// sparse lm_head, locked sampling pipeline order) and Section 3.4 (SpeculativePairEngine with
// exact KV sync and active tokenizer vocab tail masking).

#include "bpe_tokenizer.hpp"
#include "grammar_engine.hpp"
#include "sampler.hpp"
#include "spherelut_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace slm {

// Zero-VRAM single-slot LCP prefix KV cache state (shared by --chat and opt-in --serve --prefix-cache)
struct PrefixKvCache {
    std::vector<int32_t> cached_tokens;
    void clear() { cached_tokens.clear(); }
};

// Step backwards from `max_bytes` to the nearest valid UTF-8 codepoint boundary so streaming
// holdback buffers never split a multi-byte UTF-8 character across SSE / stdout chunks.
inline size_t utf8_safe_prefix_len(std::string_view s, size_t max_bytes) {
    if (max_bytes >= s.size()) return s.size();
    size_t n = max_bytes;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0u) == 0x80u) {
        --n;
    }
    return n;
}

inline int32_t longest_common_prefix_len(
    const std::vector<int32_t>& a,
    const std::vector<int32_t>& b
) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int32_t>(i);
}

struct SpecDecodeConfig {
    int draft_k = 0;                       // 0 = non-speculative (grammar/Jump-Forward still works!)
    bool enable_jump_forward = true;       // |M(s)| == 1 zero-draft Jump-Forward
    bool enable_sparse_lm_head = true;     // v2 dynamic-width sparse BF16 lm_head (false = v1.1 baseline ablation)
    bool force_immediate_prefill = false;  // ablation toggle: always take Case A when L > 0
    bool ignore_eos = false;
    bool keep_kv_synced_on_exit = false;
    int32_t active_vocab_limit = 0;        // 0 = use tokenizer.vocab_size() if loaded else engine.vocab_size()

    // SphereLUT v2.1 stop sequences & zero-VRAM LCP prefix KV cache
    std::vector<std::string> stop_strings;
    PrefixKvCache* prefix_cache = nullptr;

    // Negative-control fault injection switches (MUST remain 0 / false outside negative tests!)
    int debug_rollback_offset = 0;
    bool debug_ratio_mismatch = false;
};

struct SpecDecodeStats {
    int tokens_generated = 0;
    int draft_tokens_proposed = 0;
    int draft_tokens_accepted = 0;
    int forced_tokens_jumped = 0;
    int target_forward_passes = 0;
    int draft_forward_passes = 0;
    int verify_tokens_total = 0;
    int sparse_lm_head_calls = 0;
    int full_lm_head_calls = 0;
    int mips_fallback_calls = 0;
    int immediate_prefill_events = 0;
    int fused_fd_events = 0;
    int crane_think_tokens = 0;
    int tool_calls_emitted = 0;
    int32_t kv_prefix_reused_tokens = 0;
    bool crane_forced_cutoff = false;
    bool hit_eos = false;
    bool hit_stop = false;

    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double draft_body_ms = 0.0;
    double verify_batch_ms = 0.0;
    double grammar_ms = 0.0;

    double mean_accept_len() const {
        int rounds = fused_fd_events;
        return (rounds > 0) ? (static_cast<double>(draft_tokens_accepted) / static_cast<double>(rounds)) : 0.0;
    }
    double acceptance_rate() const {
        return (draft_tokens_proposed > 0)
            ? (static_cast<double>(draft_tokens_accepted) / static_cast<double>(draft_tokens_proposed))
            : 0.0;
    }
};

struct SpecDecodeResult {
    std::vector<int32_t> generated_ids;
    std::string decoded_text;
    std::vector<std::string> completed_tool_jsons;
    bool truncated_mid_tool_call = false;
    SpecDecodeStats stats;
};

// Startup contract assertion for Branch-1C SpeculativePairEngine (Section 3.4)
inline void validate_speculative_pair_contract(
    const InferenceEngine& target_engine,
    const InferenceEngine& draft_engine,
    const BpeTokenizer* target_tok,
    const BpeTokenizer* draft_tok
) {
    if (target_tok && draft_tok) {
        if (target_tok->sha256_hex() != draft_tok->sha256_hex()) {
            throw std::runtime_error(
                "SpeculativePairEngine tokenizer SHA-256 mismatch: target=" + target_tok->sha256_hex()
                + " draft=" + draft_tok->sha256_hex());
        }
        if (target_tok->vocab_size() != draft_tok->vocab_size()) {
            throw std::runtime_error("SpeculativePairEngine tokenizer vocab_size mismatch");
        }
        if (target_tok->primary_eos_id() != draft_tok->primary_eos_id()) {
            throw std::runtime_error("SpeculativePairEngine EOS token ID mismatch");
        }
    }
    if (target_engine.vocab_size() <= 0 || draft_engine.vocab_size() <= 0) {
        throw std::runtime_error("SpeculativePairEngine invalid engine vocab_size");
    }
}

class SpecGrammarDecoder {
public:
    SpecGrammarDecoder(
        InferenceEngine& target_engine,
        InferenceEngine* draft_engine,          // nullptr = self-speculation (or non-spec if draft_k == 0)
        const BpeTokenizer* tokenizer,          // required if grammar != nullptr
        const CompiledGrammar* grammar,         // nullptr = unconstrained free-text decoding
        const SamplingParams& sampling,
        const SpecDecodeConfig& cfg
    )
        : target_(target_engine),
          draft_(draft_engine),
          tok_(tokenizer),
          grammar_(grammar),
          sampler_(sampling),
          cfg_(cfg) {
        if (draft_ != nullptr) {
            validate_speculative_pair_contract(target_, *draft_, tok_, tok_);
        }
        if (cfg_.active_vocab_limit > 0) {
            active_vocab_limit_ = cfg_.active_vocab_limit;
        } else if (tok_ && tok_->is_loaded()) {
            active_vocab_limit_ = std::min(tok_->vocab_size(), target_.vocab_size());
            if (draft_) active_vocab_limit_ = std::min(active_vocab_limit_, draft_->vocab_size());
        } else {
            active_vocab_limit_ = target_.vocab_size();
            if (draft_) active_vocab_limit_ = std::min(active_vocab_limit_, draft_->vocab_size());
        }
        if (tok_ && tok_->is_loaded()) {
            eos_ids_ = tok_->eos_ids();
        }
    }

    SpecDecodeResult generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        const std::function<void(int32_t)>& on_token = nullptr,
        const std::function<void(const std::string&)>& on_completed_tool = nullptr
    ) {
        SpecDecodeResult res;
        if (prompt_ids.empty()) throw GrammarCompileError("Empty prompt_ids in SpecGrammarDecoder");
        if (max_new_tokens <= 0) return res;

        const bool is_greedy = (sampler_.params().temperature <= 0.0f);
        const bool spec_active = (cfg_.draft_k > 0) && (draft_ != nullptr || target_.draft_stages() > 0);
        const int max_ctx = draft_ ? std::min(target_.max_context(), draft_->max_context()) : target_.max_context();
        if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
            throw GrammarCompileError(
                "Prompt length (" + std::to_string(prompt_ids.size())
                + ") exceeds max_context (" + std::to_string(max_ctx) + ")");
        }
        const int effective_max_new = std::min(max_new_tokens, max_ctx - static_cast<int>(prompt_ids.size()));
        if (effective_max_new <= 0) return res;

        // Zero-VRAM single-slot LCP prefix KV cache with pre-mutation truncation & RAII abort guard
        struct PrefixAbortGuard {
            PrefixKvCache* cache = nullptr;
            InferenceEngine* target = nullptr;
            InferenceEngine* draft = nullptr;
            bool committed = false;
            ~PrefixAbortGuard() {
                if (cache && !committed) {
                    cache->clear();
                    if (target) target->reset_kv();
                    if (draft) draft->reset_kv();
                }
            }
        } prefix_guard{cfg_.prefix_cache, &target_, draft_, false};

        int32_t common_prefix = 0;
        if (cfg_.prefix_cache != nullptr) {
            int32_t sync_pos = target_.current_pos();
            if (draft_) sync_pos = std::min(sync_pos, draft_->current_pos());
            sync_pos = std::min(sync_pos, static_cast<int32_t>(cfg_.prefix_cache->cached_tokens.size()));
            int32_t lcp = longest_common_prefix_len(cfg_.prefix_cache->cached_tokens, prompt_ids);
            int32_t max_reuse = std::max<int32_t>(0, static_cast<int32_t>(prompt_ids.size()) - 1);
            common_prefix = std::min({lcp, sync_pos, max_reuse});
            // Pre-mutation truncation guarantees aborted requests never leave stale prefix tokens
            cfg_.prefix_cache->cached_tokens.resize(static_cast<size_t>(common_prefix));
            if (common_prefix == 0) {
                target_.reset_kv();
                if (draft_) draft_->reset_kv();
            } else {
                target_.rollback_kv(common_prefix);
                if (draft_) draft_->rollback_kv(common_prefix);
            }
            res.stats.kv_prefix_reused_tokens = common_prefix;
        } else {
            target_.reset_kv();
            if (draft_) draft_->reset_kv();
        }
        std::vector<int32_t> prefill_slice(prompt_ids.begin() + common_prefix, prompt_ids.end());

        GrammarState gstate;
        if (grammar_) gstate = grammar_->initial_state();
        size_t notified_tools_count = 0;

        std::vector<int32_t> history = prompt_ids;
        res.generated_ids.reserve(static_cast<size_t>(effective_max_new));

        std::unique_ptr<BpeTokenizer::StreamDecoder> text_sdec;
        if (tok_ && tok_->is_loaded()) {
            text_sdec = std::make_unique<BpeTokenizer::StreamDecoder>(*tok_, true);
        }
        std::string emitted_text;
        size_t max_stop_len = 0;
        for (const auto& s : cfg_.stop_strings) max_stop_len = std::max(max_stop_len, s.size());
        bool stop_triggered = false;

        auto notify_new_tools = [&](const GrammarState& st) {
            while (notified_tools_count < st.completed_tool_jsons.size()) {
                if (on_completed_tool) on_completed_tool(st.completed_tool_jsons[notified_tools_count]);
                ++notified_tools_count;
            }
        };

        auto emit_token = [&](int32_t tid, CranePhase phase_before) -> bool {
            res.generated_ids.push_back(tid);
            history.push_back(tid);
            std::string piece;
            if (text_sdec) {
                piece = text_sdec->push(tid);
                emitted_text += piece;
            }
            const bool suppress_stop = (grammar_ != nullptr)
                && (phase_before == CranePhase::InToolCall || phase_before == CranePhase::InjectingTokens);
            if (!suppress_stop && !cfg_.stop_strings.empty() && !emitted_text.empty()) {
                size_t scan_start = (emitted_text.size() > max_stop_len + piece.size())
                    ? (emitted_text.size() - max_stop_len - piece.size())
                    : 0;
                size_t earliest = std::string::npos;
                for (const auto& st : cfg_.stop_strings) {
                    if (st.empty()) continue;
                    size_t p = emitted_text.find(st, scan_start);
                    if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                        earliest = p;
                    }
                }
                if (earliest != std::string::npos) {
                    emitted_text.resize(earliest);
                    res.stats.hit_stop = true;
                    stop_triggered = true;
                    return true;
                }
            }
            if (on_token) on_token(tid);
            return false;
        };

        auto finalize_result = [&](int32_t& pending_catchup_ref) {
            if (draft_ && pending_catchup_ref >= 0 && draft_->current_pos() < max_ctx) {
                draft_->prefill_tokens_only({pending_catchup_ref});
                pending_catchup_ref = -1;
            }
            if (text_sdec && !stop_triggered) {
                emitted_text += text_sdec->flush();
                if (!cfg_.stop_strings.empty() && !emitted_text.empty()) {
                    const bool suppress_stop = (grammar_ != nullptr)
                        && (gstate.phase == CranePhase::InToolCall || gstate.phase == CranePhase::InjectingTokens);
                    if (!suppress_stop) {
                        size_t earliest = std::string::npos;
                        for (const auto& st : cfg_.stop_strings) {
                            if (st.empty()) continue;
                            size_t p = emitted_text.find(st);
                            if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                                earliest = p;
                            }
                        }
                        if (earliest != std::string::npos) {
                            emitted_text.resize(earliest);
                            res.stats.hit_stop = true;
                        }
                    }
                }
            }
            res.decoded_text = emitted_text;
            if (grammar_) {
                notify_new_tools(gstate);
                res.completed_tool_jsons = gstate.completed_tool_jsons;
                res.stats.tool_calls_emitted = gstate.tool_calls_emitted;
                res.truncated_mid_tool_call =
                    (gstate.phase == CranePhase::InToolCall)
                    || (gstate.phase == CranePhase::InjectingTokens
                        && gstate.post_inject_phase == CranePhase::AfterToolCall);
            }
            if (cfg_.prefix_cache != nullptr) {
                int32_t end_sync = target_.current_pos();
                if (draft_) end_sync = std::min(end_sync, draft_->current_pos());
                end_sync = std::min(end_sync, static_cast<int32_t>(history.size()));
                if (end_sync < 0) end_sync = 0;
                target_.rollback_kv(end_sync);
                if (draft_) draft_->rollback_kv(end_sync);
                cfg_.prefix_cache->cached_tokens.assign(
                    history.begin(), history.begin() + static_cast<size_t>(end_sync));
                prefix_guard.committed = true;
            }
            res.stats.tokens_generated = static_cast<int>(res.generated_ids.size());
        };

        auto is_eos = [&](int32_t tid) -> bool {
            if (cfg_.ignore_eos) return false;
            return tok_ && tok_->is_loaded() && tok_->is_eos(tid);
        };

        auto build_forbid_vec = [&](const CompiledGrammar::MaskQuery& mq, std::vector<int32_t>& out) -> const std::vector<int32_t>* {
            out.clear();
            if (mq.forbid_eos) out.insert(out.end(), eos_ids_.begin(), eos_ids_.end());
            if (!mq.forbidden_ids.empty()) out.insert(out.end(), mq.forbidden_ids.begin(), mq.forbidden_ids.end());
            return out.empty() ? nullptr : &out;
        };

        // Helper: query grammar mask with timing
        auto query_mask = [&](const GrammarState& st, CompiledGrammar::MaskQuery& mq) {
            if (!grammar_) {
                mq.unconstrained = true;
                mq.forbid_eos = false;
                mq.wide_greedy_hint = false;
                mq.allowed.clear();
                mq.forbidden_ids.clear();
                return;
            }
            auto tg0 = std::chrono::steady_clock::now();
            grammar_->query_allowed(st, mq, /*greedy_fast_wide=*/is_greedy);
            res.stats.grammar_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
        };

        // Helper: select/sample token from a (logits, cand_ids) pair under MaskQuery & history.
        // If `out_dist != nullptr`, records the exact post-pipeline distribution (for Leviathan-Kalman).
        auto select_from_logits = [&](
            const GrammarState& st,
            const CompiledGrammar::MaskQuery& mq,
            const std::vector<float>& logits,
            const std::vector<int32_t>& cand_ids,
            const std::vector<int32_t>& hist,
            const float* fallback_hidden_if_needed,
            InferenceEngine& fallback_eng,
            SparseDist* out_dist,
            bool apply_ratio_mismatch_bug = false
        ) -> int32_t {
            std::vector<int32_t> forbid_buf;
            const std::vector<int32_t>* forbid = build_forbid_vec(mq, forbid_buf);
            if (is_greedy && mq.wide_greedy_hint && grammar_) {
                std::vector<float> work = logits;
                if (cand_ids.empty()) {
                    sampler_.apply_repeat_penalty_full(work.data(), static_cast<int>(work.size()), hist);
                } else {
                    sampler_.apply_repeat_penalty_sparse(cand_ids, work, hist);
                }
                int32_t best = grammar_->greedy_select_wide(st, work, cand_ids, active_vocab_limit_);
                if (best >= 0) {
                    if (out_dist) { out_dist->ids = {best}; out_dist->probs = {1.0f}; }
                    return best;
                }
                // mips10 top-512 missed wide M(s): materialize exact M(s) and run dynamic-width sparse BF16!
                CompiledGrammar::MaskQuery full_mq;
                grammar_->query_allowed(st, full_mq, /*greedy_fast_wide=*/false);
                if (full_mq.allowed.empty()) return -1;
                if (fallback_hidden_if_needed != nullptr) {
                    std::vector<float> sp_logits;
                    fallback_eng.lm_head_sparse_allowed(fallback_hidden_if_needed, full_mq.allowed, sp_logits);
                    res.stats.mips_fallback_calls += 1;
                    res.stats.sparse_lm_head_calls += 1;
                    auto dist = sampler_.build_distribution(sp_logits, full_mq.allowed, hist, nullptr, active_vocab_limit_, forbid);
                    if (dist.ids.empty()) return -1;
                    if (out_dist) *out_dist = dist;
                    return dist.ids[0];
                }
                return -1;
            }

            const std::vector<int32_t>* allow_ptr = (!mq.unconstrained && cand_ids.empty()) ? &mq.allowed : nullptr;
            auto dist = sampler_.build_distribution(logits, cand_ids, hist, allow_ptr, active_vocab_limit_, forbid);
            if (dist.ids.empty()) return -1;
            int32_t chosen = sampler_.sample_dist(dist);

            if (out_dist) {
                if (apply_ratio_mismatch_bug && !is_greedy && !mq.unconstrained && cand_ids.empty()) {
                    // NEGATIVE CONTROL ONLY: sample d ~ Q_masked, but record UNNORMALIZED Q_raw(d)
                    // (full-vocab softmax without renormalizing over M_j: Q_raw(d) = Z_M * Q_masked(d)!)
                    const int V = static_cast<int>(logits.size());
                    const int V_eff = (active_vocab_limit_ > 0 && active_vocab_limit_ < V) ? active_vocab_limit_ : V;
                    std::vector<float> work(logits.begin(), logits.begin() + V_eff);
                    sampler_.apply_repeat_penalty_full(work.data(), V_eff, hist);
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (int i = 0; i < V_eff; ++i) {
                        if (std::isfinite(work[i]) && work[i] > max_l) max_l = work[i];
                    }
                    const double inv_t = 1.0 / std::max<double>(sampler_.params().temperature, 1e-5);
                    double z_full = 0.0;
                    for (int i = 0; i < V_eff; ++i) {
                        if (std::isfinite(work[i])) z_full += std::exp(static_cast<double>(work[i] - max_l) * inv_t);
                    }
                    SparseDist bad = dist;
                    for (size_t i = 0; i < bad.ids.size(); ++i) {
                        int32_t tid = bad.ids[i];
                        double e = (tid >= 0 && tid < V_eff && std::isfinite(work[tid]))
                            ? std::exp(static_cast<double>(work[tid] - max_l) * inv_t)
                            : 0.0;
                        bad.probs[i] = static_cast<float>(std::max(e / std::max(z_full, 1e-30), 1e-12));
                    }
                    *out_dist = std::move(bad);
                } else {
                    *out_dist = std::move(dist);
                }
            }
            return chosen;
        };

        // --------------------------------------------------------------------
        // Step 0: Prefill prompt suffix (after LCP rollback) & produce initial `last_committed`
        // --------------------------------------------------------------------
        int32_t pending_draft_catchup = -1;
        auto t_pref0 = std::chrono::steady_clock::now();
        CompiledGrammar::MaskQuery mq0;
        query_mask(gstate, mq0);
        if (!mq0.unconstrained && !mq0.wide_greedy_hint && mq0.allowed.empty()) {
            res.stats.prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_pref0).count();
            finalize_result(pending_draft_catchup);
            return res;
        }

        int32_t last_committed = -1;
        if (grammar_ && cfg_.enable_jump_forward && !mq0.unconstrained && !mq0.wide_greedy_hint && mq0.allowed.size() == 1) {
            // Forced root token -> skip prefill lm_head completely!
            target_.prefill_tokens_only(prefill_slice);
            if (draft_) draft_->prefill_tokens_only(prefill_slice);
            res.stats.target_forward_passes += 1;
            last_committed = mq0.allowed[0];
            res.stats.forced_tokens_jumped += 1;
        } else {
            // Prefill prompt suffix identically to Jump-Forward path, then evaluate target lm_head under M(s_0).
            std::vector<float> h_prompt_last;
            target_.prefill_tokens_only(prefill_slice, &h_prompt_last);
            const std::vector<int32_t>* m0_ptr = (!mq0.unconstrained && !mq0.wide_greedy_hint) ? &mq0.allowed : nullptr;
            std::vector<int32_t> c0;
            std::vector<float> l0;
            bool used_sp = false, used_fb = false;
            target_.lm_head_for_position(
                h_prompt_last.data(), m0_ptr, /*is_draft=*/false, /*force_exact_fp16=*/false,
                c0, l0, &used_sp, &used_fb);
            res.stats.target_forward_passes += 1;
            if (used_sp) res.stats.sparse_lm_head_calls += 1;
            else res.stats.full_lm_head_calls += 1;
            if (used_fb) res.stats.mips_fallback_calls += 1;
            if (draft_) draft_->prefill_tokens_only(prefill_slice);

            last_committed = select_from_logits(
                gstate, mq0, l0, c0, history, h_prompt_last.data(), target_, nullptr, false);
        }
        res.stats.prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pref0).count();

        if (last_committed >= 0 && is_eos(last_committed) && grammar_ && gstate.phase == CranePhase::Thinking) {
            // Natural EOS during CRANE Thinking: close thinking via </think>\n without committing EOS to KV!
            int32_t rb = std::max<int32_t>(0, target_.current_pos() - 1);
            target_.rollback_kv(rb);
            if (draft_) draft_->rollback_kv(rb);
            pending_draft_catchup = -1;
            last_committed = prompt_ids.back();
            gstate = grammar_->enter_crane_cutoff_state(gstate);
            res.stats.crane_forced_cutoff = true;
        } else if (last_committed < 0 || is_eos(last_committed)) {
            if (last_committed >= 0 && is_eos(last_committed)) res.stats.hit_eos = true;
            finalize_result(pending_draft_catchup);
            return res;
        } else {
            if (grammar_ && gstate.phase == CranePhase::Thinking) res.stats.crane_think_tokens += 1;
            CranePhase ph0 = gstate.phase;
            if (emit_token(last_committed, ph0)) {
                finalize_result(pending_draft_catchup);
                return res;
            }
            if (grammar_) {
                gstate = grammar_->step(gstate, last_committed);
                notify_new_tools(gstate);
                if (ph0 == CranePhase::Thinking && gstate.phase == CranePhase::InjectingTokens && gstate.is_crane_cutoff_inject) {
                    res.stats.crane_forced_cutoff = true;
                }
            }
        }

        // --------------------------------------------------------------------
        // Main Outer Loop (Exact Section 3.2 Loop Invariant)
        // --------------------------------------------------------------------
        auto t_dec0 = std::chrono::steady_clock::now();
        std::vector<float> h_draft;
        std::vector<int32_t> d_cand_ids;
        std::vector<float> d_logits;

        while (static_cast<int>(res.generated_ids.size()) < effective_max_new) {
            const int32_t pos_start = target_.current_pos();
            if (pos_start >= max_ctx - 1) break;

            CompiledGrammar::MaskQuery mq_cur;
            query_mask(gstate, mq_cur);
            if (!mq_cur.unconstrained && !mq_cur.wide_greedy_hint && mq_cur.allowed.empty()) break;

            // 1. Zero-Draft Jump-Forward Phase (|M(s)| == 1)
            std::vector<int32_t> forced_F;
            std::vector<CranePhase> forced_phases;
            std::vector<GrammarState> forced_post_states;
            GrammarState s_L = gstate;
            CompiledGrammar::MaskQuery mq_L = mq_cur;
            bool forced_hit_terminal = false;
            bool forced_hit_eos = false;

            if (grammar_ && cfg_.enable_jump_forward) {
                const int rem_budget = effective_max_new - static_cast<int>(res.generated_ids.size());
                const int L_max = std::min({32, max_ctx - pos_start - 1, rem_budget});
                while (static_cast<int>(forced_F.size()) < L_max
                       && !mq_L.unconstrained && !mq_L.wide_greedy_hint && mq_L.allowed.size() == 1) {
                    int32_t ft = mq_L.allowed[0];
                    if (is_eos(ft)) {
                        forced_hit_eos = true;
                        forced_hit_terminal = true;
                        break;
                    }
                    forced_phases.push_back(s_L.phase);
                    forced_F.push_back(ft);
                    s_L = grammar_->step(s_L, ft);
                    forced_post_states.push_back(s_L);
                    query_mask(s_L, mq_L);
                    if (!mq_L.unconstrained && !mq_L.wide_greedy_hint && mq_L.allowed.empty()) {
                        forced_hit_terminal = true;
                        break;
                    }
                }
            }

            const int L = static_cast<int>(forced_F.size());
            res.stats.forced_tokens_jumped += L;

            // Terminal Check after Jump-Forward F
            if (forced_hit_terminal || static_cast<int>(res.generated_ids.size()) + L >= effective_max_new) {
                for (int fi = 0; fi < L; ++fi) {
                    if (emit_token(forced_F[static_cast<size_t>(fi)], forced_phases[static_cast<size_t>(fi)])) {
                        break;
                    }
                    gstate = forced_post_states[static_cast<size_t>(fi)];
                    notify_new_tools(gstate);
                }
                if (forced_hit_eos && !stop_triggered) res.stats.hit_eos = true;
                if ((cfg_.keep_kv_synced_on_exit || cfg_.prefix_cache != nullptr)
                    && !stop_triggered && pos_start + L + 1 <= max_ctx) {
                    std::vector<int32_t> flush_batch;
                    flush_batch.reserve(static_cast<size_t>(L + 1));
                    flush_batch.push_back(last_committed);
                    flush_batch.insert(flush_batch.end(), forced_F.begin(), forced_F.end());
                    target_.prefill_tokens_only(flush_batch);
                    if (draft_) {
                        if (pending_draft_catchup >= 0) {
                            std::vector<int32_t> d_flush;
                            d_flush.reserve(flush_batch.size() + 1);
                            d_flush.push_back(pending_draft_catchup);
                            d_flush.insert(d_flush.end(), flush_batch.begin(), flush_batch.end());
                            draft_->prefill_tokens_only(d_flush);
                            pending_draft_catchup = -1;
                        } else {
                            draft_->prefill_tokens_only(flush_batch);
                        }
                    }
                }
                break;
            }

            // 2. Mode Split: Immediate-Prefill F (Case A) vs Fused F + D (Case B)
            const int rem_after_F = effective_max_new - static_cast<int>(res.generated_ids.size()) - L;
            int K_cap = spec_active
                ? std::min({cfg_.draft_k, max_ctx - pos_start - L - 1, rem_after_F - 1})
                : 0;
            if (K_cap < 0) K_cap = 0;

            const bool use_case_A = (K_cap == 0)
                || (L > 0 && (L + K_cap + 1 > 8 || cfg_.force_immediate_prefill));

            if (use_case_A) {
                // Case A: Immediate-Prefill F (and single-step branching verify at f_{L-1})
                res.stats.immediate_prefill_events += 1;
                std::vector<int32_t> batch;
                batch.reserve(static_cast<size_t>(L + 1));
                batch.push_back(last_committed);
                batch.insert(batch.end(), forced_F.begin(), forced_F.end());

                for (int fi = 0; fi < L; ++fi) {
                    if (emit_token(forced_F[static_cast<size_t>(fi)], forced_phases[static_cast<size_t>(fi)])) {
                        break;
                    }
                    gstate = forced_post_states[static_cast<size_t>(fi)];
                    notify_new_tools(gstate);
                }
                if (stop_triggered) break;

                auto tv0 = std::chrono::steady_clock::now();
                std::vector<std::vector<float>> v_logits;
                std::vector<std::vector<int32_t>> v_cands;
                int sp_c = 0, full_c = 0, fb_c = 0;

                // Chunk into <=8-token tiles; only the very last token needs lm_head!
                const int total_n = static_cast<int>(batch.size());
                int off = 0;
                while (off + 8 < total_n) {
                    std::vector<int32_t> chunk(batch.begin() + off, batch.begin() + off + 8);
                    target_.prefill_tokens_only(chunk);
                    res.stats.target_forward_passes += 1;
                    res.stats.verify_tokens_total += 8;
                    off += 8;
                }
                std::vector<int32_t> tail(batch.begin() + off, batch.end());
                std::vector<uint8_t> need(tail.size(), 0);
                need.back() = 1;
                std::vector<const std::vector<int32_t>*> masks(tail.size(), nullptr);
                if (cfg_.enable_sparse_lm_head && !mq_L.unconstrained && !mq_L.wide_greedy_hint) masks.back() = &mq_L.allowed;
                const bool fast_gpu_greedy_a = is_greedy && !mq_L.forbid_eos && mq_L.forbidden_ids.empty()
                    && !mq_L.wide_greedy_hint && mq_L.unconstrained
                    && std::fabs(sampler_.params().repeat_penalty - 1.0f) < 1e-6f;
                std::vector<int32_t> v_greedy_a;
                target_.verify_batch_logits(
                    tail, need, masks, v_logits, v_cands, false, &sp_c, &full_c, &fb_c,
                    fast_gpu_greedy_a ? &v_greedy_a : nullptr, active_vocab_limit_);
                res.stats.verify_batch_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tv0).count();
                res.stats.target_forward_passes += 1;
                res.stats.verify_tokens_total += static_cast<int>(tail.size());
                res.stats.sparse_lm_head_calls += sp_c;
                res.stats.full_lm_head_calls += full_c;
                res.stats.mips_fallback_calls += fb_c;

                // Dual-Engine Rule (b): catch up draft_engine on [pending_draft_catchup?, last_committed, f_0..f_{L-1}]
                if (draft_) {
                    auto td0 = std::chrono::steady_clock::now();
                    if (pending_draft_catchup >= 0) {
                        std::vector<int32_t> d_batch;
                        d_batch.reserve(batch.size() + 1);
                        d_batch.push_back(pending_draft_catchup);
                        d_batch.insert(d_batch.end(), batch.begin(), batch.end());
                        draft_->prefill_tokens_only(d_batch);
                        pending_draft_catchup = -1;
                    } else {
                        draft_->prefill_tokens_only(batch);
                    }
                    res.stats.draft_body_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - td0).count();
                }

                // Target hidden fallback only needed if mips10 missed wide_greedy_hint
                int32_t t0 = (fast_gpu_greedy_a && !v_greedy_a.empty() && v_greedy_a.back() >= 0)
                    ? v_greedy_a.back()
                    : select_from_logits(
                        s_L, mq_L, v_logits.back(), v_cands.back(), history, nullptr, target_, nullptr, false);
                if (t0 < 0 && mq_L.wide_greedy_hint && grammar_) {
                    // Rare mips10 miss on wide state in Case A: re-run sparse BF16 via exact mask on last token
                    CompiledGrammar::MaskQuery exact_mq;
                    grammar_->query_allowed(s_L, exact_mq, false);
                    if (exact_mq.allowed.empty()) break;
                    target_.rollback_kv(target_.current_pos() - 1);
                    std::vector<int32_t> last1 = {tail.back()};
                    std::vector<uint8_t> need1 = {1};
                    std::vector<const std::vector<int32_t>*> masks1 = {&exact_mq.allowed};
                    std::vector<std::vector<float>> rl;
                    std::vector<std::vector<int32_t>> rc;
                    target_.verify_batch_logits(last1, need1, masks1, rl, rc, true, &sp_c, &full_c, &fb_c);
                    res.stats.mips_fallback_calls += 1;
                    t0 = select_from_logits(s_L, exact_mq, rl[0], rc[0], history, nullptr, target_, nullptr, false);
                }

                if (t0 >= 0 && is_eos(t0) && grammar_ && s_L.phase == CranePhase::Thinking) {
                    // Natural EOS during CRANE Thinking: roll back last_committed/tail.back and inject </think>\n!
                    int32_t rb = std::max<int32_t>(0, pos_start + L);
                    target_.rollback_kv(rb);
                    if (draft_) draft_->rollback_kv(rb);
                    pending_draft_catchup = -1;
                    if (L > 0) last_committed = forced_F.back();
                    gstate = grammar_->enter_crane_cutoff_state(s_L);
                    res.stats.crane_forced_cutoff = true;
                    continue;
                }
                if (t0 < 0 || is_eos(t0)) {
                    if (t0 >= 0 && is_eos(t0)) res.stats.hit_eos = true;
                    break;
                }
                if (grammar_ && s_L.phase == CranePhase::Thinking) res.stats.crane_think_tokens += 1;
                CranePhase prev_ph_a = s_L.phase;
                if (emit_token(t0, prev_ph_a)) break;
                last_committed = t0;
                if (grammar_) {
                    gstate = grammar_->step(s_L, t0);
                    notify_new_tools(gstate);
                    if (prev_ph_a == CranePhase::Thinking && gstate.phase == CranePhase::InjectingTokens && gstate.is_crane_cutoff_inject) {
                        res.stats.crane_forced_cutoff = true;
                    }
                }
                continue;
            }

            // ----------------------------------------------------------------
            // Case B: Fused F + D (strictly L + K_cap + 1 <= 8 and K_cap >= 1)
            // ----------------------------------------------------------------
            if (L + K_cap + 1 > 8) K_cap = std::max(1, 7 - L);
            res.stats.fused_fd_events += 1;

            InferenceEngine& draft_runner = (draft_ != nullptr) ? *draft_ : target_;

            // B.1 Draft Pass
            auto td0 = std::chrono::steady_clock::now();
            const bool fast_draft_capable = (draft_ != nullptr) && is_greedy
                && std::fabs(sampler_.params().repeat_penalty - 1.0f) < 1e-6f;
            const bool can_fast_j0 = fast_draft_capable && pending_draft_catchup < 0
                && L == 0 && (mq_L.unconstrained || mq_L.wide_greedy_hint);
            bool h_draft_ready = false;
            bool h_draft_gpu_only = false;
            int32_t prefetched_j0_tok = -1;
            int32_t pending_feed = last_committed;
            if (!can_fast_j0) {
                std::vector<int32_t> prefix_batch;
                prefix_batch.reserve(static_cast<size_t>(L + 2));
                if (draft_ != nullptr && pending_draft_catchup >= 0) {
                    prefix_batch.push_back(pending_draft_catchup);
                    pending_draft_catchup = -1;
                }
                prefix_batch.push_back(last_committed);
                prefix_batch.insert(prefix_batch.end(), forced_F.begin(), forced_F.end());
                if (fast_draft_capable && prefix_batch.size() >= 2 && prefix_batch.size() <= 8
                    && (mq_L.unconstrained || mq_L.wide_greedy_hint)) {
                    int32_t g_tok = draft_->prefill_prefix_greedy_fast(prefix_batch, active_vocab_limit_);
                    if (g_tok >= 0 || g_tok == -2) {
                        res.stats.draft_forward_passes += static_cast<int>(prefix_batch.size());
                        h_draft_ready = true;
                        h_draft_gpu_only = true;
                        if (g_tok >= 0) {
                            bool legal = mq_L.unconstrained
                                ? ((!mq_L.forbid_eos || !is_eos(g_tok))
                                   && (mq_L.forbidden_ids.empty() || (grammar_ != nullptr && grammar_->is_token_allowed_fast(s_L, g_tok))))
                                : (grammar_ != nullptr && grammar_->is_token_allowed_fast(s_L, g_tok));
                            if (legal) prefetched_j0_tok = g_tok;
                        }
                    } else {
                        draft_runner.prefill_prefix_body_only(prefix_batch, h_draft);
                        res.stats.draft_forward_passes += static_cast<int>(prefix_batch.size());
                        h_draft_ready = true;
                    }
                } else {
                    draft_runner.prefill_prefix_body_only(prefix_batch, h_draft);
                    res.stats.draft_forward_passes += static_cast<int>(prefix_batch.size());
                    h_draft_ready = true;
                }
            }

            std::vector<int32_t> draft_toks;
            std::vector<uint8_t> is_forced_d;
            std::vector<SparseDist> draft_dists;
            std::vector<GrammarState> draft_states;
            std::vector<CompiledGrammar::MaskQuery> draft_masks;
            draft_toks.reserve(K_cap);
            is_forced_d.reserve(K_cap);
            draft_dists.reserve(K_cap);
            draft_states.reserve(K_cap + 1);
            draft_masks.reserve(K_cap);

            std::vector<int32_t> draft_hist = history;
            draft_hist.insert(draft_hist.end(), forced_F.begin(), forced_F.end());

            GrammarState s_j = s_L;
            draft_states.push_back(s_j);

            for (int j = 0; j < K_cap; ++j) {
                CompiledGrammar::MaskQuery mq_j;
                if (j == 0) mq_j = mq_L;
                else query_mask(s_j, mq_j);

                if (!mq_j.unconstrained && !mq_j.wide_greedy_hint && mq_j.allowed.empty()) {
                    break;
                }

                int32_t dj = -1;
                uint8_t forced_flag = 0;
                SparseDist q_dist;
                bool fast_picked = false;

                if (j == 0 && prefetched_j0_tok >= 0) {
                    dj = prefetched_j0_tok;
                    res.stats.full_lm_head_calls += 1;
                    q_dist.ids = {dj};
                    q_dist.probs = {1.0f};
                    fast_picked = true;
                }

                if (!h_draft_ready) {
                    if (fast_draft_capable && (mq_j.unconstrained || mq_j.wide_greedy_hint)) {
                        int32_t g_tok = draft_->decode_step_greedy_fast(pending_feed, active_vocab_limit_);
                        if (g_tok >= 0) {
                            res.stats.draft_forward_passes += 1;
                            h_draft_ready = true;
                            h_draft_gpu_only = true;
                            bool legal = mq_j.unconstrained
                                ? ((!mq_j.forbid_eos || !is_eos(g_tok))
                                   && (mq_j.forbidden_ids.empty() || (grammar_ != nullptr && grammar_->is_token_allowed_fast(s_j, g_tok))))
                                : (grammar_ != nullptr && grammar_->is_token_allowed_fast(s_j, g_tok));
                            if (legal) {
                                dj = g_tok;
                                res.stats.full_lm_head_calls += 1;
                                q_dist.ids = {dj};
                                q_dist.probs = {1.0f};
                                fast_picked = true;
                            }
                        } else if (g_tok == -2) {
                            res.stats.draft_forward_passes += 1;
                            h_draft_ready = true;
                            h_draft_gpu_only = true;
                        } else {
                            draft_runner.decode_step_prefix_body(pending_feed, h_draft);
                            res.stats.draft_forward_passes += 1;
                            h_draft_ready = true;
                            h_draft_gpu_only = false;
                        }
                    } else {
                        draft_runner.decode_step_prefix_body(pending_feed, h_draft);
                        res.stats.draft_forward_passes += 1;
                        h_draft_ready = true;
                        h_draft_gpu_only = false;
                    }
                }

                if (!fast_picked) {
                    if (!mq_j.unconstrained && !mq_j.wide_greedy_hint && mq_j.allowed.size() == 1) {
                        // Mid-draft forced token (|M(s_j)| == 1): ZERO draft lm_head!
                        dj = mq_j.allowed[0];
                        forced_flag = 1;
                        q_dist.ids = {dj};
                        q_dist.probs = {1.0f};
                    } else {
                        const std::vector<int32_t>* allow_p =
                            (!mq_j.unconstrained && !mq_j.wide_greedy_hint) ? &mq_j.allowed : nullptr;
                        bool used_sp = false, used_fb = false;
                        // For negative-control debug_ratio_mismatch, need full-vocab raw logits to compute Q_raw
                        bool force_full = (cfg_.debug_ratio_mismatch && !is_greedy && !mq_j.unconstrained);
                        const float* h_ptr = h_draft_gpu_only ? nullptr : h_draft.data();
                        draft_runner.lm_head_for_position(
                            h_ptr,
                            force_full ? nullptr : allow_p,
                            /*is_draft=*/true,
                            /*force_exact_fp16=*/force_full,
                            d_cand_ids,
                            d_logits,
                            &used_sp,
                            &used_fb);
                        if (used_sp) res.stats.sparse_lm_head_calls += 1;
                        else res.stats.full_lm_head_calls += 1;
                        if (used_fb) res.stats.mips_fallback_calls += 1;

                        dj = select_from_logits(
                            s_j, mq_j, d_logits, d_cand_ids, draft_hist, h_ptr, draft_runner,
                            &q_dist, cfg_.debug_ratio_mismatch);
                        if (dj < 0) break;
                    }
                }

                draft_toks.push_back(dj);
                is_forced_d.push_back(forced_flag);
                draft_dists.push_back(std::move(q_dist));
                draft_masks.push_back(std::move(mq_j));
                draft_hist.push_back(dj);

                GrammarState s_next = grammar_ ? grammar_->step(s_j, dj) : s_j;
                draft_states.push_back(s_next);

                bool stop_draft = is_eos(dj);
                if (!stop_draft && grammar_) {
                    // Stop drafting cleanly before forced InjectingTokens sequences so the outer loop's
                    // |M| == 1 Jump-Forward executes InjectingTokens with 0 draft lm_head calls!
                    if (s_next.phase == CranePhase::InjectingTokens) {
                        stop_draft = true;
                    } else {
                        CompiledGrammar::MaskQuery mq_chk;
                        query_mask(s_next, mq_chk);
                        if (!mq_chk.unconstrained && !mq_chk.wide_greedy_hint && mq_chk.allowed.empty()) {
                            stop_draft = true;
                        }
                    }
                }
                s_j = s_next;
                if (stop_draft) break;

                if (j + 1 < K_cap) {
                    if (fast_draft_capable) {
                        pending_feed = dj;
                        h_draft_ready = false;
                        h_draft_gpu_only = false;
                    } else {
                        draft_runner.decode_step_prefix_body(dj, h_draft);
                        res.stats.draft_forward_passes += 1;
                        h_draft_ready = true;
                        h_draft_gpu_only = false;
                    }
                }
            }
            res.stats.draft_body_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - td0).count();

            const int K_eff = static_cast<int>(draft_toks.size());
            res.stats.draft_tokens_proposed += K_eff;

            // B.2 Single-Read Batched Full-Target Verify Pass (n_tok = L + K_eff + 1 <= 8)
            std::vector<int32_t> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(L + K_eff + 1));
            verify_tokens.push_back(last_committed);
            verify_tokens.insert(verify_tokens.end(), forced_F.begin(), forced_F.end());
            verify_tokens.insert(verify_tokens.end(), draft_toks.begin(), draft_toks.end());

            const int n_tok = static_cast<int>(verify_tokens.size());
            std::vector<uint8_t> need_logits(n_tok, 0);
            std::vector<const std::vector<int32_t>*> allowed_masks(n_tok, nullptr);

            // Interior forced positions [0 .. L - 1] stay 0 (skip lm_head!)
            for (int j = 0; j < K_eff; ++j) {
                if (is_forced_d[j]) {
                    need_logits[L + j] = 0;
                } else {
                    need_logits[L + j] = 1;
                    if (!draft_masks[j].unconstrained && !draft_masks[j].wide_greedy_hint) {
                        allowed_masks[L + j] = &draft_masks[j].allowed;
                    }
                }
            }

            // Bonus slot L + K_eff (after d_{K_eff - 1})
            CompiledGrammar::MaskQuery mq_bonus;
            const bool bonus_suppressed_eos = (K_eff > 0 && is_eos(draft_toks[K_eff - 1]));
            bool bonus_empty = false;
            bool bonus_forced = false;
            if (!bonus_suppressed_eos) {
                query_mask(draft_states[K_eff], mq_bonus);
                if (!mq_bonus.unconstrained && !mq_bonus.wide_greedy_hint) {
                    if (mq_bonus.allowed.empty()) bonus_empty = true;
                    else if (mq_bonus.allowed.size() == 1) bonus_forced = true;
                }
            }
            if (!bonus_suppressed_eos && !bonus_empty && !bonus_forced) {
                need_logits[L + K_eff] = 1;
                if (!mq_bonus.unconstrained && !mq_bonus.wide_greedy_hint) {
                    allowed_masks[L + K_eff] = &mq_bonus.allowed;
                }
            }

            // Self-speculation rolls target KV back to pos_start so verify overwrites ALL N_L layers atomically!
            if (draft_ == nullptr) {
                target_.rollback_kv(pos_start);
            }

            auto tv0 = std::chrono::steady_clock::now();
            std::vector<std::vector<float>> v_logits;
            std::vector<std::vector<int32_t>> v_cands;
            std::vector<int32_t> v_greedy_b;
            int sp_c = 0, full_c = 0, fb_c = 0;
            const bool fast_gpu_greedy_b = is_greedy
                && std::fabs(sampler_.params().repeat_penalty - 1.0f) < 1e-6f;
            target_.verify_batch_logits(
                verify_tokens, need_logits, allowed_masks, v_logits, v_cands, false, &sp_c, &full_c, &fb_c,
                fast_gpu_greedy_b ? &v_greedy_b : nullptr, active_vocab_limit_);
            res.stats.verify_batch_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            res.stats.target_forward_passes += 1;
            res.stats.verify_tokens_total += n_tok;
            res.stats.sparse_lm_head_calls += sp_c;
            res.stats.full_lm_head_calls += full_c;
            res.stats.mips_fallback_calls += fb_c;

            // B.3 Exact Acceptance (Greedy T == 0 OR Lossless Leviathan-Kalman T > 0)
            int n_acc = 0;
            int32_t t_next = -1;
            std::vector<int32_t> ver_hist = history;
            ver_hist.insert(ver_hist.end(), forced_F.begin(), forced_F.end());

            for (int j = 0; j < K_eff; ++j) {
                if (is_forced_d[j]) {
                    ++n_acc;
                    ver_hist.push_back(draft_toks[j]);
                    continue;
                }
                const int slot = L + j;
                const auto& mq_j = draft_masks[j];
                std::vector<int32_t> forbid_j_buf;
                const std::vector<int32_t>* forbid_j = build_forbid_vec(mq_j, forbid_j_buf);

                if (is_greedy) {
                    int32_t t_star = -1;
                    if (fast_gpu_greedy_b && slot < static_cast<int>(v_greedy_b.size()) && v_greedy_b[slot] >= 0) {
                        int32_t cand = v_greedy_b[slot];
                        if (mq_j.unconstrained) {
                            if ((!mq_j.forbid_eos || !is_eos(cand))
                                && (mq_j.forbidden_ids.empty() || (grammar_ != nullptr && grammar_->is_token_allowed_fast(draft_states[j], cand)))) {
                                t_star = cand;
                            }
                        } else if (mq_j.wide_greedy_hint && grammar_) {
                            if (grammar_->is_token_allowed_fast(draft_states[j], cand)) t_star = cand;
                        }
                    }
                    if (t_star < 0 && (!v_logits[slot].empty() || !v_cands[slot].empty())) {
                        t_star = select_from_logits(
                            draft_states[j], mq_j, v_logits[slot], v_cands[slot], ver_hist, nullptr, target_, nullptr, false);
                    }
                    if (t_star < 0 && (mq_j.wide_greedy_hint || (mq_j.unconstrained && (mq_j.forbid_eos || !mq_j.forbidden_ids.empty()))) && grammar_) {
                        // Fast zero-recompute path: fetch already-computed GPU full logits (0.1 ms D2H!)
                        std::vector<float> fb_l;
                        if (target_.fetch_cached_verify_logits(slot, fb_l)) {
                            std::vector<int32_t> empty_c;
                            t_star = select_from_logits(draft_states[j], mq_j, fb_l, empty_c, ver_hist, nullptr, target_, nullptr, false);
                        } else {
                            target_.rollback_kv(pos_start + slot);
                            std::vector<int32_t> one = {verify_tokens[slot]};
                            std::vector<uint8_t> nd1 = {1};
                            std::vector<const std::vector<int32_t>*> mk1 = {nullptr};
                            std::vector<std::vector<float>> rl;
                            std::vector<std::vector<int32_t>> rc;
                            target_.verify_batch_logits(one, nd1, mk1, rl, rc, true, &sp_c, &full_c, &fb_c);
                            res.stats.mips_fallback_calls += 1;
                            t_star = select_from_logits(draft_states[j], mq_j, rl[0], rc[0], ver_hist, nullptr, target_, nullptr, false);
                            if (t_star == draft_toks[j] && slot + 1 < n_tok) {
                                std::vector<int32_t> rem(verify_tokens.begin() + slot + 1, verify_tokens.end());
                                target_.prefill_tokens_only(rem);
                            }
                        }
                    }
                    if (t_star == draft_toks[j]) {
                        ++n_acc;
                        ver_hist.push_back(draft_toks[j]);
                    } else {
                        t_next = t_star;
                        break;
                    }
                } else {
                    const std::vector<int32_t>* allow_p =
                        (!mq_j.unconstrained && v_cands[slot].empty()) ? &mq_j.allowed : nullptr;
                    auto P_j = sampler_.build_distribution(
                        v_logits[slot], v_cands[slot], ver_hist, allow_p, active_vocab_limit_, forbid_j);
                    const int32_t dj = draft_toks[j];
                    const float p_d = P_j.prob_of(dj);
                    const float q_d = draft_dists[j].prob_of(dj);
                    bool accept = false;
                    if (q_d > 0.0f) {
                        if (p_d >= q_d) {
                            accept = true;
                        } else {
                            float u = sampler_.uniform01();
                            accept = (u * q_d < p_d);
                        }
                    }
                    if (accept) {
                        ++n_acc;
                        ver_hist.push_back(dj);
                    } else {
                        t_next = sampler_.sample_residual(P_j, draft_dists[j]);
                        break;
                    }
                }
            }

            res.stats.draft_tokens_accepted += n_acc;

            // Emit F and accepted draft prefix [d_0 .. d_{n_acc - 1}] with per-token stop check & exact KV rollback
            for (int fi = 0; fi < L; ++fi) {
                if (emit_token(forced_F[static_cast<size_t>(fi)], forced_phases[static_cast<size_t>(fi)])) {
                    int32_t stop_pos = std::max<int32_t>(0, pos_start + fi + 1);
                    target_.rollback_kv(stop_pos);
                    if (draft_) draft_->rollback_kv(stop_pos);
                    break;
                }
                gstate = forced_post_states[static_cast<size_t>(fi)];
                notify_new_tools(gstate);
            }
            if (stop_triggered) break;

            bool accepted_eos = false;
            bool accepted_crane_eos = false;
            int crane_eos_j = -1;
            for (int j = 0; j < n_acc; ++j) {
                if (is_eos(draft_toks[j])) {
                    if (grammar_ && draft_states[j].phase == CranePhase::Thinking) {
                        accepted_crane_eos = true;
                        crane_eos_j = j;
                    } else {
                        accepted_eos = true;
                    }
                    break;
                }
                if (grammar_ && draft_states[j].phase == CranePhase::Thinking) {
                    res.stats.crane_think_tokens += 1;
                }
                if (grammar_ && draft_states[j].phase == CranePhase::Thinking
                    && draft_states[j + 1].phase == CranePhase::InjectingTokens
                    && draft_states[j + 1].is_crane_cutoff_inject) {
                    res.stats.crane_forced_cutoff = true;
                }
                if (emit_token(draft_toks[j], draft_states[j].phase)) {
                    int32_t stop_pos = std::max<int32_t>(0, pos_start + L + j + 1);
                    target_.rollback_kv(stop_pos);
                    if (draft_) draft_->rollback_kv(stop_pos);
                    gstate = draft_states[j + 1];
                    notify_new_tools(gstate);
                    break;
                }
                gstate = draft_states[j + 1];
                notify_new_tools(gstate);
            }
            if (stop_triggered) break;
            if (accepted_crane_eos) {
                // Natural EOS accepted during CRANE Thinking: roll back EOS and transition cleanly to </think>\n!
                int32_t rb = std::max<int32_t>(0, pos_start + L + crane_eos_j);
                target_.rollback_kv(rb);
                if (draft_) draft_->rollback_kv(rb);
                pending_draft_catchup = -1;
                if (crane_eos_j > 0) last_committed = draft_toks[crane_eos_j - 1];
                else if (L > 0) last_committed = forced_F.back();
                gstate = grammar_->enter_crane_cutoff_state(draft_states[crane_eos_j]);
                res.stats.crane_forced_cutoff = true;
                continue;
            }

            // B.4 Commit & Atomic KV Rollback
            if (n_acc < K_eff) {
                int32_t new_pos = std::max<int32_t>(0, pos_start + L + n_acc + 1 + cfg_.debug_rollback_offset);
                target_.rollback_kv(new_pos);
                // SpeculativePairEngine Rule (Section 3.4): ONLY rollback draft_engine; NEVER prefill t_next!
                if (draft_) draft_->rollback_kv(new_pos);

                if (t_next >= 0 && is_eos(t_next) && grammar_ && draft_states[n_acc].phase == CranePhase::Thinking) {
                    int32_t rb = std::max<int32_t>(0, pos_start + L + n_acc + cfg_.debug_rollback_offset);
                    target_.rollback_kv(rb);
                    if (draft_) draft_->rollback_kv(rb);
                    pending_draft_catchup = -1;
                    if (n_acc > 0) last_committed = draft_toks[n_acc - 1];
                    else if (L > 0) last_committed = forced_F.back();
                    gstate = grammar_->enter_crane_cutoff_state(draft_states[n_acc]);
                    res.stats.crane_forced_cutoff = true;
                    continue;
                }
                if (t_next < 0 || is_eos(t_next) || static_cast<int>(res.generated_ids.size()) >= effective_max_new) {
                    if (t_next >= 0 && is_eos(t_next)) res.stats.hit_eos = true;
                    break;
                }
                if (grammar_ && draft_states[n_acc].phase == CranePhase::Thinking) {
                    res.stats.crane_think_tokens += 1;
                }
                CranePhase prev_ph_rej = draft_states[n_acc].phase;
                if (emit_token(t_next, prev_ph_rej)) break;
                last_committed = t_next;
                if (grammar_) {
                    gstate = grammar_->step(draft_states[n_acc], t_next);
                    notify_new_tools(gstate);
                    if (prev_ph_rej == CranePhase::Thinking && gstate.phase == CranePhase::InjectingTokens && gstate.is_crane_cutoff_inject) {
                        res.stats.crane_forced_cutoff = true;
                    }
                }
            } else {
                // All K_eff draft tokens accepted! Target KV is already at pos_start + L + K_eff + 1.
                if (cfg_.debug_rollback_offset != 0) {
                    target_.rollback_kv(std::max<int32_t>(0, pos_start + L + K_eff + 1 + cfg_.debug_rollback_offset));
                }
                if (accepted_eos || bonus_suppressed_eos || bonus_empty
                    || static_cast<int>(res.generated_ids.size()) >= effective_max_new) {
                    if (accepted_eos || bonus_suppressed_eos) res.stats.hit_eos = true;
                    break;
                }

                int32_t t_bonus = -1;
                if (bonus_forced) {
                    t_bonus = mq_bonus.allowed[0];
                    res.stats.forced_tokens_jumped += 1;
                } else {
                    const int slot = L + K_eff;
                    if (fast_gpu_greedy_b && slot < static_cast<int>(v_greedy_b.size()) && v_greedy_b[slot] >= 0) {
                        int32_t cand = v_greedy_b[slot];
                        if (mq_bonus.unconstrained) {
                            if ((!mq_bonus.forbid_eos || !is_eos(cand))
                                && (mq_bonus.forbidden_ids.empty() || (grammar_ != nullptr && grammar_->is_token_allowed_fast(draft_states[K_eff], cand)))) {
                                t_bonus = cand;
                            }
                        } else if (mq_bonus.wide_greedy_hint && grammar_) {
                            if (grammar_->is_token_allowed_fast(draft_states[K_eff], cand)) t_bonus = cand;
                        }
                    }
                    if (t_bonus < 0 && (!v_logits[slot].empty() || !v_cands[slot].empty())) {
                        t_bonus = select_from_logits(
                            draft_states[K_eff], mq_bonus, v_logits[slot], v_cands[slot], history,
                            nullptr, target_, nullptr, false);
                    }
                    if (t_bonus < 0 && (mq_bonus.wide_greedy_hint || (mq_bonus.unconstrained && (mq_bonus.forbid_eos || !mq_bonus.forbidden_ids.empty()))) && grammar_) {
                        std::vector<float> fb_l;
                        if (target_.fetch_cached_verify_logits(slot, fb_l)) {
                            std::vector<int32_t> empty_c;
                            t_bonus = select_from_logits(
                                draft_states[K_eff], mq_bonus, fb_l, empty_c, history, nullptr, target_, nullptr, false);
                        } else {
                            target_.rollback_kv(pos_start + slot);
                            std::vector<int32_t> one = {verify_tokens[slot]};
                            std::vector<uint8_t> nd1 = {1};
                            std::vector<const std::vector<int32_t>*> mk1 = {nullptr};
                            std::vector<std::vector<float>> rl;
                            std::vector<std::vector<int32_t>> rc;
                            target_.verify_batch_logits(one, nd1, mk1, rl, rc, true, &sp_c, &full_c, &fb_c);
                            res.stats.mips_fallback_calls += 1;
                            t_bonus = select_from_logits(
                                draft_states[K_eff], mq_bonus, rl[0], rc[0], history, nullptr, target_, nullptr, false);
                        }
                    }
                }

                // SpeculativePairEngine Rule (a): defer 1-token catchup (d_{K_eff - 1}) and fuse it
                // into the next round's batched draft prefill (saves ~0.6 ms every all-accepted round)!
                if (draft_ && K_eff > 0) {
                    pending_draft_catchup = draft_toks[K_eff - 1];
                }

                if (t_bonus >= 0 && is_eos(t_bonus) && grammar_ && draft_states[K_eff].phase == CranePhase::Thinking) {
                    int32_t rb = std::max<int32_t>(0, pos_start + L + K_eff + cfg_.debug_rollback_offset);
                    target_.rollback_kv(rb);
                    if (draft_) draft_->rollback_kv(rb);
                    pending_draft_catchup = -1;
                    if (K_eff > 0) last_committed = draft_toks[K_eff - 1];
                    else if (L > 0) last_committed = forced_F.back();
                    gstate = grammar_->enter_crane_cutoff_state(draft_states[K_eff]);
                    res.stats.crane_forced_cutoff = true;
                    continue;
                }
                if (t_bonus < 0 || is_eos(t_bonus)) {
                    if (t_bonus >= 0 && is_eos(t_bonus)) res.stats.hit_eos = true;
                    break;
                }
                if (grammar_ && draft_states[K_eff].phase == CranePhase::Thinking) {
                    res.stats.crane_think_tokens += 1;
                }
                CranePhase prev_ph_b = draft_states[K_eff].phase;
                if (emit_token(t_bonus, prev_ph_b)) break;
                last_committed = t_bonus;
                if (grammar_) {
                    gstate = grammar_->step(draft_states[K_eff], t_bonus);
                    notify_new_tools(gstate);
                    if (prev_ph_b == CranePhase::Thinking && gstate.phase == CranePhase::InjectingTokens && gstate.is_crane_cutoff_inject) {
                        res.stats.crane_forced_cutoff = true;
                    }
                }
            }
        }

        res.stats.decode_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dec0).count();
        finalize_result(pending_draft_catchup);
        return res;
    }

private:
    InferenceEngine& target_;
    InferenceEngine* draft_ = nullptr;
    const BpeTokenizer* tok_ = nullptr;
    const CompiledGrammar* grammar_ = nullptr;
    TokenSampler sampler_;
    SpecDecodeConfig cfg_;
    int32_t active_vocab_limit_ = 0;
    std::vector<int32_t> eos_ids_;
};

}  // namespace slm
