#pragma once
// Deterministic C++20 Token Sampler (Greedy / Temperature / Top-K / Top-P Nucleus / Repetition Penalty)
// Locked SphereLUT v2 sampling pipeline order (identical in Draft, Verify, and Unspeculated Reference):
//   repeat_penalty -> mask M_j (-inf outside M_j) -> divide by T -> softmax -> top_k -> top_p -> renormalize

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace slm {

struct SamplingParams {
    float temperature = 0.0f;       // 0.0 = exact greedy
    int top_k = 40;                 // <= 0 disables top-k
    float top_p = 0.95f;            // >= 1.0 disables top-p
    float repeat_penalty = 1.0f;    // 1.0 disables repetition penalty
    int repeat_last_n = 64;
    uint64_t seed = 42;

    bool is_pure_greedy() const {
        return temperature <= 0.0f && std::fabs(repeat_penalty - 1.0f) < 1e-6f;
    }
};

struct SparseDist {
    std::vector<int32_t> ids;       // sorted ascending by token ID (or compact active support)
    std::vector<float> probs;       // sum(probs) == 1.0 over active support (except debug_ratio_mismatch!)

    float prob_of(int32_t tid) const {
        auto it = std::lower_bound(ids.begin(), ids.end(), tid);
        if (it != ids.end() && *it == tid) {
            return probs[static_cast<size_t>(it - ids.begin())];
        }
        return 0.0f;
    }
};

class TokenSampler {
public:
    explicit TokenSampler(const SamplingParams& params) : p_(params), rng_(params.seed) {}

    const SamplingParams& params() const { return p_; }
    std::mt19937_64& rng() { return rng_; }

    float uniform01() {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        return dist(rng_);
    }

    // Apply sign-aware repetition penalty in-place on a full [V] logits buffer.
    void apply_repeat_penalty_full(float* logits, int V, const std::vector<int32_t>& recent_tokens) const {
        if (std::fabs(p_.repeat_penalty - 1.0f) < 1e-6f || recent_tokens.empty()) return;
        size_t start = (recent_tokens.size() > static_cast<size_t>(p_.repeat_last_n))
            ? (recent_tokens.size() - static_cast<size_t>(p_.repeat_last_n))
            : 0;
        for (size_t i = start; i < recent_tokens.size(); ++i) {
            int32_t tid = recent_tokens[i];
            if (tid >= 0 && tid < V) {
                float& lv = logits[tid];
                lv = (lv > 0.0f) ? (lv / p_.repeat_penalty) : (lv * p_.repeat_penalty);
            }
        }
    }

    // Apply sign-aware repetition penalty to sparse candidate logits (identical result to full!).
    void apply_repeat_penalty_sparse(
        const std::vector<int32_t>& cand_ids,
        std::vector<float>& cand_logits,
        const std::vector<int32_t>& recent_tokens
    ) const {
        if (std::fabs(p_.repeat_penalty - 1.0f) < 1e-6f || recent_tokens.empty()) return;
        size_t start = (recent_tokens.size() > static_cast<size_t>(p_.repeat_last_n))
            ? (recent_tokens.size() - static_cast<size_t>(p_.repeat_last_n))
            : 0;
        for (size_t c = 0; c < cand_ids.size(); ++c) {
            int32_t cid = cand_ids[c];
            for (size_t i = start; i < recent_tokens.size(); ++i) {
                if (recent_tokens[i] == cid) {
                    float& lv = cand_logits[c];
                    lv = (lv > 0.0f) ? (lv / p_.repeat_penalty) : (lv * p_.repeat_penalty);
                }
            }
        }
    }

    // Locked pipeline: repeat_penalty -> mask M_j -> / T -> softmax -> top_k -> top_p -> renormalize.
    // Works on either full-vocab logits (cand_ids empty, logits.size() == V) or sparse candidate logits.
    // `active_vocab_limit` masks padded tail rows [active_vocab_limit .. V-1] to -inf when > 0.
    // `forbid_ids` optionally masks out specific IDs (e.g. EOS during CRANE thinking phase).
    SparseDist build_distribution(
        const std::vector<float>& raw_logits,
        const std::vector<int32_t>& cand_ids,
        const std::vector<int32_t>& recent_tokens,
        const std::vector<int32_t>* allowed_mask = nullptr,
        int32_t active_vocab_limit = 0,
        const std::vector<int32_t>* forbid_ids = nullptr
    ) const {
        SparseDist out;
        std::vector<std::pair<float, int32_t>> active;

        if (cand_ids.empty()) {
            const int V = static_cast<int>(raw_logits.size());
            const int V_eff = (active_vocab_limit > 0 && active_vocab_limit < V) ? active_vocab_limit : V;
            if (V_eff <= 0) return out;
            std::vector<float> work(raw_logits.begin(), raw_logits.begin() + V_eff);
            apply_repeat_penalty_full(work.data(), V_eff, recent_tokens);
            if (forbid_ids) {
                for (int32_t fid : *forbid_ids) {
                    if (fid >= 0 && fid < V_eff) work[fid] = -std::numeric_limits<float>::infinity();
                }
            }
            if (allowed_mask != nullptr) {
                active.reserve(allowed_mask->size());
                for (int32_t tid : *allowed_mask) {
                    if (tid >= 0 && tid < V_eff && std::isfinite(work[tid])) {
                        active.emplace_back(work[tid], tid);
                    }
                }
            } else {
                active.reserve(V_eff);
                for (int i = 0; i < V_eff; ++i) {
                    if (std::isfinite(work[i])) active.emplace_back(work[i], i);
                }
            }
        } else {
            std::vector<float> work = raw_logits;
            apply_repeat_penalty_sparse(cand_ids, work, recent_tokens);
            active.reserve(cand_ids.size());
            for (size_t i = 0; i < cand_ids.size(); ++i) {
                int32_t tid = cand_ids[i];
                if (active_vocab_limit > 0 && tid >= active_vocab_limit) continue;
                if (forbid_ids && std::find(forbid_ids->begin(), forbid_ids->end(), tid) != forbid_ids->end()) continue;
                if (std::isfinite(work[i])) active.emplace_back(work[i], tid);
            }
        }

        if (active.empty()) return out;

        // Pure greedy (T <= 0): Dirac delta at deterministic argmax (smallest ID on tie)
        if (p_.temperature <= 0.0f) {
            auto best = active[0];
            for (size_t i = 1; i < active.size(); ++i) {
                if (active[i].first > best.first || (active[i].first == best.first && active[i].second < best.second)) {
                    best = active[i];
                }
            }
            out.ids = {best.second};
            out.probs = {1.0f};
            return out;
        }

        // 1. Divide by T and compute exact softmax over ALL legal tokens in M_j FIRST!
        float max_l = active[0].first;
        for (size_t i = 1; i < active.size(); ++i) {
            if (active[i].first > max_l) max_l = active[i].first;
        }
        const float inv_t = 1.0f / std::max(p_.temperature, 1e-5f);
        double sum_exp = 0.0;
        std::vector<std::pair<float, int32_t>> prob_pairs(active.size());
        for (size_t i = 0; i < active.size(); ++i) {
            double e = std::exp(static_cast<double>(active[i].first - max_l) * static_cast<double>(inv_t));
            prob_pairs[i] = {static_cast<float>(e), active[i].second};
            sum_exp += e;
        }
        const float inv_sum = static_cast<float>(1.0 / std::max(sum_exp, 1e-30));
        for (auto& kv : prob_pairs) kv.first *= inv_sum;

        // 2. Exact top-k / top-p nucleus truncation (bit-identical to full sort, O(V) fast path for top_p!)
        auto cmp_desc = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        const size_t n_all = prob_pairs.size();
        const size_t k_cap = (p_.top_k > 0 && static_cast<size_t>(p_.top_k) < n_all)
            ? static_cast<size_t>(p_.top_k)
            : n_all;
        if (k_cap < n_all) {
            std::partial_sort(prob_pairs.begin(), prob_pairs.begin() + k_cap, prob_pairs.end(), cmp_desc);
            prob_pairs.resize(k_cap);
        } else if (p_.top_p > 0.0f && p_.top_p < 1.0f && n_all > 512) {
            // Exact threshold filter: if sum_{p >= thresh} p >= top_p, then EVERY element in the
            // filtered subset strictly exceeds EVERY excluded element, so sorting only the filtered
            // subset produces the BIT-IDENTICAL top-p prefix of sorting all n_all elements!
            bool filtered_ok = false;
            std::vector<std::pair<float, int32_t>> filt;
            for (float thresh : {1e-3f, 1e-4f, 1e-5f}) {
                filt.clear();
                double fsum = 0.0;
                for (const auto& kv : prob_pairs) {
                    if (kv.first >= thresh) {
                        filt.push_back(kv);
                        fsum += static_cast<double>(kv.first);
                    }
                }
                if (fsum >= static_cast<double>(p_.top_p) && !filt.empty()) {
                    std::sort(filt.begin(), filt.end(), cmp_desc);
                    prob_pairs.swap(filt);
                    filtered_ok = true;
                    break;
                }
            }
            if (!filtered_ok) {
                std::sort(prob_pairs.begin(), prob_pairs.end(), cmp_desc);
            }
        } else {
            std::sort(prob_pairs.begin(), prob_pairs.end(), cmp_desc);
        }

        // 3. Top-P nucleus truncation (accumulating TRUE post-softmax probabilities!)
        size_t keep = prob_pairs.size();
        if (p_.top_p > 0.0f && p_.top_p < 1.0f) {
            double cum = 0.0;
            for (size_t i = 0; i < prob_pairs.size(); ++i) {
                cum += static_cast<double>(prob_pairs[i].first);
                if (cum >= static_cast<double>(p_.top_p)) {
                    keep = i + 1;
                    break;
                }
            }
        }
        prob_pairs.resize(std::max<size_t>(1, keep));

        // 4. Renormalize and sort by token ID ascending for O(log k) lookup
        double kept_sum = 0.0;
        for (const auto& kv : prob_pairs) kept_sum += static_cast<double>(kv.first);
        const float inv_kept = static_cast<float>(1.0 / std::max(kept_sum, 1e-30));
        for (auto& kv : prob_pairs) kv.first *= inv_kept;

        std::sort(prob_pairs.begin(), prob_pairs.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });
        out.ids.reserve(prob_pairs.size());
        out.probs.reserve(prob_pairs.size());
        for (const auto& kv : prob_pairs) {
            out.ids.push_back(kv.second);
            out.probs.push_back(kv.first);
        }
        return out;
    }

    int32_t sample_dist(const SparseDist& d) {
        if (d.ids.empty()) return 0;
        if (d.ids.size() == 1) return d.ids[0];
        double total = 0.0;
        for (float p : d.probs) total += static_cast<double>(p);
        std::uniform_real_distribution<double> udist(0.0, std::max(total, 1e-30));
        double r = udist(rng_);
        double acc = 0.0;
        for (size_t i = 0; i < d.ids.size(); ++i) {
            acc += static_cast<double>(d.probs[i]);
            if (r <= acc) return d.ids[i];
        }
        return d.ids.back();
    }

    // Exact Leviathan-Kalman residual distribution: norm(max(0, P - Q))
    int32_t sample_residual(const SparseDist& P, const SparseDist& Q) {
        if (P.ids.empty()) return 0;
        std::vector<float> res(P.ids.size(), 0.0f);
        double total = 0.0;
        for (size_t i = 0; i < P.ids.size(); ++i) {
            float diff = P.probs[i] - Q.prob_of(P.ids[i]);
            if (diff > 0.0f) {
                res[i] = diff;
                total += static_cast<double>(diff);
            }
        }
        if (total <= 1e-30) return sample_dist(P);
        std::uniform_real_distribution<double> udist(0.0, total);
        double r = udist(rng_);
        double acc = 0.0;
        for (size_t i = 0; i < P.ids.size(); ++i) {
            acc += static_cast<double>(res[i]);
            if (r <= acc) return P.ids[i];
        }
        return P.ids.back();
    }

    // Backward-compatible legacy entrypoint (follows exact locked sampling order!)
    int32_t sample(std::vector<float>& logits, const std::vector<int32_t>& recent_tokens) {
        static const std::vector<int32_t> kEmptyCand;
        auto dist = build_distribution(logits, kEmptyCand, recent_tokens);
        return sample_dist(dist);
    }

    int32_t sample_masked(
        const std::vector<float>& logits,
        const std::vector<int32_t>& cand_ids,
        const std::vector<int32_t>& recent_tokens,
        const std::vector<int32_t>* allowed_mask = nullptr,
        int32_t active_vocab_limit = 0,
        const std::vector<int32_t>* forbid_ids = nullptr
    ) {
        auto dist = build_distribution(logits, cand_ids, recent_tokens, allowed_mask, active_vocab_limit, forbid_ids);
        return sample_dist(dist);
    }

private:
    SamplingParams p_;
    std::mt19937_64 rng_;
};

}  // namespace slm
