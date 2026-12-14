#pragma once
// Deterministic C++20 Token Sampler (Greedy / Temperature / Top-K / Top-P Nucleus / Repetition Penalty)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace slm {

struct SamplingParams {
    float temperature = 0.0f;       // 0.0 = exact greedy (uses fast 4-byte GPU argmax!)
    int top_k = 40;                 // <= 0 disables top-k
    float top_p = 0.95f;            // >= 1.0 disables top-p
    float repeat_penalty = 1.0f;    // 1.0 disables repetition penalty
    int repeat_last_n = 64;
    uint64_t seed = 42;

    bool is_pure_greedy() const {
        return temperature <= 0.0f && std::fabs(repeat_penalty - 1.0f) < 1e-6f;
    }
};

class TokenSampler {
public:
    explicit TokenSampler(const SamplingParams& params) : p_(params), rng_(params.seed) {}

    int32_t sample(std::vector<float>& logits, const std::vector<int32_t>& recent_tokens) {
        const int V = static_cast<int>(logits.size());
        if (V <= 0) return 0;

        // 1. Apply repetition penalty on recent window (standard llama.cpp / HF sign-aware penalty)
        if (std::fabs(p_.repeat_penalty - 1.0f) >= 1e-6f && !recent_tokens.empty()) {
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

        // 2. Pure greedy after penalty
        if (p_.temperature <= 0.0f) {
            auto it = std::max_element(logits.begin(), logits.end());
            return static_cast<int32_t>(std::distance(logits.begin(), it));
        }

        // 3. Top-K selection
        int k = (p_.top_k > 0 && p_.top_k < V) ? p_.top_k : std::min(V, 256);
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(V);
        for (int i = 0; i < V; ++i) cand.emplace_back(logits[i], i);
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        cand.resize(k);

        // 4. Temperature-scaled softmax
        float inv_t = 1.0f / std::max(p_.temperature, 1e-5f);
        float max_l = cand[0].first;
        std::vector<float> probs(k);
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            float e = std::exp((cand[i].first - max_l) * inv_t);
            probs[i] = e;
            sum += e;
        }
        float inv_sum = 1.0f / std::max(sum, 1e-30f);
        for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

        // 5. Top-P nucleus truncation
        int keep = k;
        if (p_.top_p > 0.0f && p_.top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                if (cum >= p_.top_p) {
                    keep = i + 1;
                    break;
                }
            }
        }

        float kept_sum = 0.0f;
        for (int i = 0; i < keep; ++i) kept_sum += probs[i];
        std::uniform_real_distribution<float> dist(0.0f, kept_sum);
        float r = dist(rng_);
        float acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return cand[i].second;
        }
        return cand[keep - 1].second;
    }

private:
    SamplingParams p_;
    std::mt19937_64 rng_;
};

}  // namespace slm
