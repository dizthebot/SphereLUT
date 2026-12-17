#pragma once
// Zero-dependency C++20 HuggingFace tokenizer.json Byte-Level BPE Tokenizer (Qwen2 / Qwen2.5 / GPT-2)
// Exact Unicode \p{L}/\p{N}/\s pre-tokenizer + integer-keyed BPE merge table + UTF-8 streaming decoder.

#include "slm_format.hpp"
#include "unicode_tables.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slm {

namespace detail {

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Decode next UTF-8 codepoint starting at s[pos]; advances pos cleanly even on invalid bytes
inline uint32_t next_utf8_cp(std::string_view s, size_t& pos) {
    uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        ++pos;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            pos += 2;
            return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        }
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            pos += 3;
            return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            pos += 4;
            return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12)
                 | ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        }
    }
    ++pos;
    return 0xFFFDu;
}

// Fast streaming JSON cursor specifically tailored for large tokenizer.json files (zero heap DOM)
class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : s_(src) {}

    void skip_ws() {
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    char peek() {
        skip_ws();
        return (pos_ < s_.size()) ? s_[pos_] : '\0';
    }

    void expect(char ch) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != ch) {
            throw std::runtime_error(std::string("JSON parse error: expected '") + ch + "' at offset " + std::to_string(pos_));
        }
        ++pos_;
    }

    bool try_consume(char ch) {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    }

    uint16_t parse_u16_hex() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape in JSON");
        uint16_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(s_[pos_++]);
            if (h < 0) throw std::runtime_error("Invalid hex in \\uXXXX escape");
            v = static_cast<uint16_t>((v << 4) | static_cast<uint16_t>(h));
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) throw std::runtime_error("Truncated JSON escape");
            char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint16_t u1 = parse_u16_hex();
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu && pos_ + 6 <= s_.size()
                        && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        uint16_t u2 = parse_u16_hex();
                        if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                            uint32_t cp = 0x10000u + ((uint32_t)(u1 - 0xD800u) << 10) + (uint32_t)(u2 - 0xDC00u);
                            append_utf8(out, cp);
                        } else {
                            append_utf8(out, 0xFFFDu);
                        }
                    } else {
                        append_utf8(out, u1);
                    }
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (pos_ < s_.size() && s_[pos_] == '-') { neg = true; ++pos_; }
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
            throw std::runtime_error("Expected JSON integer at offset " + std::to_string(pos_));
        }
        int64_t v = 0;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            v = v * 10 + (s_[pos_++] - '0');
        }
        return neg ? -v : v;
    }

    double parse_number() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') ++pos_;
            else break;
        }
        return std::stod(std::string(s_.substr(start, pos_ - start)));
    }

    bool parse_bool() {
        skip_ws();
        if (s_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; return false; }
        throw std::runtime_error("Expected JSON boolean at offset " + std::to_string(pos_));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            if (try_consume('}')) return;
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                if (try_consume(',')) continue;
                expect('}');
                break;
            }
        } else if (c == '[') {
            ++pos_;
            if (try_consume(']')) return;
            while (true) {
                skip_value();
                if (try_consume(',')) continue;
                expect(']');
                break;
            }
        } else if (c == 't') {
            pos_ += 4;
        } else if (c == 'f') {
            pos_ += 5;
        } else if (c == 'n') {
            pos_ += 4;
        } else {
            // number
            while (pos_ < s_.size()) {
                char nc = s_[pos_];
                if ((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.' || nc == 'e' || nc == 'E') ++pos_;
                else break;
            }
        }
    }

private:
    std::string_view s_;
    size_t pos_ = 0;
};

}  // namespace detail

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
};

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json;  // validated compact JSON object string (e.g. {"x":1})
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<ToolCallSpec> tool_calls;
    std::string tool_call_id;
    std::string reasoning_content;
};

enum class ThinkingMode : uint8_t {
    Auto = 0,
    On = 1,
    Off = 2,
};

struct ChatTemplateOptions {
    bool is_qwen3 = false;
    bool enable_thinking = false;
};

struct Qwen3ThinkSplit {
    std::string reasoning;
    std::string content;
    bool has_think_block = false;
    bool saw_close_think = false;
};

inline std::string_view trim_edge_newlines_sv(std::string_view s) {
    while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    while (!s.empty() && s.back() == '\n') s.remove_suffix(1);
    return s;
}

inline std::string_view ltrim_newlines_sv(std::string_view s) {
    while (!s.empty() && s.front() == '\n') s.remove_prefix(1);
    return s;
}

// Losslessly split Qwen3 <think>...</think> output into (reasoning, content).
// When `assume_started_in_think` is true (e.g. CRANE thinking phase even without literal `<think>`),
// text before `</think>` (or all text if truncated before `</think>`) is classified as reasoning.
inline Qwen3ThinkSplit split_qwen3_think_block(std::string_view raw, bool assume_started_in_think = false) {
    Qwen3ThinkSplit out;
    static constexpr std::string_view kOpen = "<think>";
    static constexpr std::string_view kClose = "</think>";

    size_t close_pos = raw.find(kClose);
    if (close_pos != std::string_view::npos) {
        out.has_think_block = true;
        out.saw_close_think = true;
        std::string_view pre = raw.substr(0, close_pos);
        size_t open_pos = pre.find(kOpen);
        if (open_pos != std::string_view::npos) {
            pre = pre.substr(open_pos + kOpen.size());
        }
        out.reasoning = std::string(trim_edge_newlines_sv(pre));
        out.content = std::string(ltrim_newlines_sv(raw.substr(close_pos + kClose.size())));
        return out;
    }

    size_t open_pos = raw.find(kOpen);
    if (open_pos != std::string_view::npos) {
        // Check that only whitespace precedes <think> so prose mentioning <think> isn't misclassified
        bool only_ws_before = true;
        for (size_t i = 0; i < open_pos; ++i) {
            char c = raw[i];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                only_ws_before = false;
                break;
            }
        }
        if (only_ws_before) {
            out.has_think_block = true;
            out.saw_close_think = false;
            out.reasoning = std::string(ltrim_newlines_sv(raw.substr(open_pos + kOpen.size())));
            out.content.clear();
            return out;
        }
    }

    if (assume_started_in_think) {
        out.has_think_block = true;
        out.saw_close_think = false;
        out.reasoning = std::string(ltrim_newlines_sv(raw));
        out.content.clear();
        return out;
    }

    out.content = std::string(raw);
    return out;
}

class BpeTokenizer {
public:
    BpeTokenizer() { init_byte_tables(); }

    void load(const std::filesystem::path& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Failed to open tokenizer.json: " + path.string());
        size_t fsz = static_cast<size_t>(ifs.tellg());
        ifs.seekg(0);
        std::string content(fsz, '\0');
        ifs.read(content.data(), static_cast<std::streamsize>(fsz));
        load_from_json(content);
    }

    void load_from_json(std::string_view json_text) {
        vocab_.clear();
        merges_.clear();
        merge_tree_.clear();
        added_tokens_.clear();
        token_bytes_.clear();
        is_special_.clear();
        eos_ids_.clear();
        self_canonical_.clear();
        tok_flags_.clear();
        for (auto& v : tokens_by_first_byte_) v.clear();
        canonical_index_ready_ = false;
        im_start_id_ = -1;
        im_end_id_ = -1;
        endoftext_id_ = -1;
        tool_call_open_id_ = -1;
        tool_call_close_id_ = -1;
        think_open_id_ = -1;
        think_close_id_ = -1;

        {
            Sha256 sha;
            sha.update(reinterpret_cast<const uint8_t*>(json_text.data()), json_text.size());
            auto dig = sha.digest();
            sha256_hex_ = Sha256::to_hex(dig.data());
        }

        std::vector<std::pair<std::string, std::string>> raw_merges;
        raw_merges.reserve(160000);
        vocab_.reserve(160000);

        detail::JsonCursor cur(json_text);
        cur.expect('{');
        if (!cur.try_consume('}')) {
            while (true) {
                std::string key = cur.parse_string();
                cur.expect(':');
                if (key == "added_tokens") {
                    parse_added_tokens(cur);
                } else if (key == "model") {
                    parse_model(cur, raw_merges);
                } else {
                    cur.skip_value();
                }
                if (cur.try_consume(',')) continue;
                cur.expect('}');
                break;
            }
        }

        // Build reverse decode tables & special-token metadata
        int32_t max_id = -1;
        for (const auto& [tok, id] : vocab_) max_id = std::max(max_id, id);
        for (const auto& at : added_tokens_) max_id = std::max(max_id, at.id);
        if (max_id < 0) throw std::runtime_error("tokenizer.json contained empty vocabulary");

        vocab_size_ = max_id + 1;
        token_bytes_.assign(vocab_size_, std::string());
        is_special_.assign(vocab_size_, 0);

        for (const auto& [piece, id] : vocab_) {
            if (id >= 0 && id < vocab_size_) {
                token_bytes_[id] = byte_level_decode_piece(piece);
            }
        }
        for (const auto& at : added_tokens_) {
            if (at.id >= 0 && at.id < vocab_size_) {
                token_bytes_[at.id] = at.content;
                is_special_[at.id] = at.special ? 1 : 0;
                vocab_[at.content] = at.id;
                if (at.content == "<|im_start|>") im_start_id_ = at.id;
                else if (at.content == "<|im_end|>") { im_end_id_ = at.id; eos_ids_.push_back(at.id); }
                else if (at.content == "<|endoftext|>") { endoftext_id_ = at.id; eos_ids_.push_back(at.id); }
                else if (at.content == "<tool_call>") tool_call_open_id_ = at.id;
                else if (at.content == "</tool_call>") tool_call_close_id_ = at.id;
                else if (at.content == "<think>") think_open_id_ = at.id;
                else if (at.content == "</think>") think_close_id_ = at.id;
            }
        }

        // Map single byte 0..255 -> base vocab token ID
        byte_to_token_id_.fill(-1);
        for (int b = 0; b < 256; ++b) {
            std::string u;
            detail::append_utf8(u, byte_to_cp_[b]);
            auto it = vocab_.find(u);
            if (it != vocab_.end()) {
                byte_to_token_id_[b] = it->second;
            }
        }

        // Build integer-keyed merge table: (id_a << 32 | id_b) -> (rank, merged_id)
        // plus exact merge-tree (left, right, rank) for O(1) spine-interval canonical BPE verification.
        merges_.reserve(raw_merges.size() * 2);
        merge_tree_.assign(vocab_size_, MergeNode{-1, -1, UINT32_MAX});
        uint32_t rank = 0;
        for (const auto& [a, b] : raw_merges) {
            auto ia = vocab_.find(a);
            auto ib = vocab_.find(b);
            if (ia != vocab_.end() && ib != vocab_.end()) {
                std::string merged = a + b;
                auto im = vocab_.find(merged);
                if (im != vocab_.end()) {
                    uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32)
                               | static_cast<uint64_t>(static_cast<uint32_t>(ib->second));
                    merges_.emplace(k, MergeEntry{rank, im->second});
                    if (im->second >= 0 && im->second < vocab_size_ && merge_tree_[im->second].rank == UINT32_MAX) {
                        merge_tree_[im->second] = MergeNode{ia->second, ib->second, rank};
                    }
                }
            }
            ++rank;
        }

        // Sort added_tokens by descending length for deterministic longest-match splitting
        std::sort(added_tokens_.begin(), added_tokens_.end(), [](const AddedToken& x, const AddedToken& y) {
            if (x.content.size() != y.content.size()) return x.content.size() > y.content.size();
            return x.id < y.id;
        });

        loaded_ = true;
    }

    bool is_loaded() const { return loaded_; }
    int32_t vocab_size() const { return vocab_size_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t endoftext_id() const { return endoftext_id_; }
    int32_t tool_call_open_id() const { return tool_call_open_id_; }
    int32_t tool_call_close_id() const { return tool_call_close_id_; }
    int32_t think_open_id() const { return think_open_id_; }
    int32_t think_close_id() const { return think_close_id_; }
    bool has_native_think_tokens() const { return think_open_id_ >= 0 && think_close_id_ >= 0; }
    int32_t byte_token_id(uint8_t b) const { return byte_to_token_id_[b]; }
    const std::vector<int32_t>& eos_ids() const { return eos_ids_; }
    int32_t primary_eos_id() const {
        if (im_end_id_ >= 0) return im_end_id_;
        if (endoftext_id_ >= 0) return endoftext_id_;
        return eos_ids_.empty() ? -1 : eos_ids_[0];
    }
    const std::string& sha256_hex() const { return sha256_hex_; }

    bool is_eos(int32_t id) const {
        for (int32_t e : eos_ids_) {
            if (e == id) return true;
        }
        return false;
    }

    bool is_special_token(int32_t id) const {
        return (id >= 0 && id < vocab_size_) ? (is_special_[id] != 0) : false;
    }

    const std::string& raw_token_bytes(int32_t id) const {
        static const std::string kEmpty;
        if (id < 0 || id >= vocab_size_) return kEmpty;
        return token_bytes_[id];
    }

    // Lazily build canonical-BPE acceleration index (first-byte buckets, token char classes).
    void ensure_canonical_index() const {
        if (canonical_index_ready_) return;
        self_canonical_.assign(vocab_size_, 0);
        tok_flags_.assign(vocab_size_, 0);
        for (auto& v : tokens_by_first_byte_) v.clear();

        auto is_ascii_alpha = [](uint8_t c) -> bool {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        };
        auto is_ascii_digit = [](uint8_t c) -> bool {
            return (c >= '0' && c <= '9');
        };
        auto is_ascii_punct = [](uint8_t c) -> bool {
            return c < 0x80u && c != ' ' && c != '\t' && c != '\r' && c != '\n'
                && !((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'));
        };

        for (int32_t id = 0; id < vocab_size_; ++id) {
            if (is_special_[id]) continue;
            const std::string& b = token_bytes_[id];
            if (b.empty()) continue;
            uint8_t b0 = static_cast<uint8_t>(b.front());
            uint8_t blast = static_cast<uint8_t>(b.back());
            tokens_by_first_byte_[b0].push_back(id);

            uint8_t fl = 0;
            bool all_ascii_alpha = true;
            bool all_ascii_punct = true;
            bool all_ascii = true;
            for (char ch : b) {
                uint8_t u = static_cast<uint8_t>(ch);
                if (u >= 0x80u) { all_ascii = false; all_ascii_alpha = false; all_ascii_punct = false; break; }
                if (!is_ascii_alpha(u)) all_ascii_alpha = false;
                if (!is_ascii_punct(u)) all_ascii_punct = false;
            }
            if (all_ascii_alpha) fl |= kTokPureAsciiAlpha;
            if (all_ascii_punct) fl |= kTokPureAsciiPunct;
            if (all_ascii) fl |= kTokAllAscii;
            if (is_ascii_alpha(b0)) fl |= kTokStartsAsciiAlpha;
            if (is_ascii_alpha(blast)) fl |= kTokEndsAsciiAlpha;
            if (is_ascii_digit(blast)) fl |= kTokEndsAsciiDigit;
            if (b0 == ' ' || is_ascii_digit(b0)) fl |= kTokStartsSpaceOrDigit;
            tok_flags_[id] = fl;
        }
        canonical_index_ready_ = true;
    }

    const std::array<std::vector<int32_t>, 256>& tokens_by_first_byte() const {
        ensure_canonical_index();
        return tokens_by_first_byte_;
    }

    bool is_self_canonical(int32_t id) const {
        ensure_canonical_index();
        if (id < 0 || id >= vocab_size_ || is_special_[id] || token_bytes_[id].empty()) return false;
        uint8_t& cached = self_canonical_[id];
        if (cached != 0) return cached == 1;
        std::vector<int32_t> enc;
        encode_plain(token_bytes_[id], enc);
        cached = (enc.size() == 1 && enc[0] == id) ? 1 : 2;
        return cached == 1;
    }

    // Exact spine-interval BPE canonicality predicate within a single pre-tokenizer chunk:
    // Adjacent tokens (a, b) inside one chunk survive BPE unmerged iff no pair (u, v)
    // on right_spine(a) x left_spine(b) has a merge rank r satisfying:
    //   max(birth(u), birth(v)) < r && r < parent_a(u) && r <= parent_b(v).
    // (The r <= parent_b(v) inequality captures left-to-right stealing on triple runs u,v,v!)
    bool spine_allows(int32_t a, int32_t b) const {
        struct SpineItem { int32_t id; int64_t birth; int64_t parent; };
        constexpr int64_t kInf = 1LL << 40;
        std::array<SpineItem, 32> rs{};
        std::array<SpineItem, 32> ls{};
        int rn = 0, ln = 0;

        int32_t cur = a;
        int64_t pr = kInf;
        while (rn < 32 && cur >= 0 && cur < vocab_size_) {
            const auto& nd = merge_tree_[cur];
            if (nd.rank != UINT32_MAX) {
                rs[rn++] = {cur, static_cast<int64_t>(nd.rank), pr};
                pr = static_cast<int64_t>(nd.rank);
                cur = nd.right;
            } else {
                rs[rn++] = {cur, -1, pr};
                break;
            }
        }
        cur = b;
        pr = kInf;
        while (ln < 32 && cur >= 0 && cur < vocab_size_) {
            const auto& nd = merge_tree_[cur];
            if (nd.rank != UINT32_MAX) {
                ls[ln++] = {cur, static_cast<int64_t>(nd.rank), pr};
                pr = static_cast<int64_t>(nd.rank);
                cur = nd.left;
            } else {
                ls[ln++] = {cur, -1, pr};
                break;
            }
        }

        for (int i = 0; i < rn; ++i) {
            for (int j = 0; j < ln; ++j) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(rs[i].id)) << 32)
                             | static_cast<uint64_t>(static_cast<uint32_t>(ls[j].id));
                auto it = merges_.find(key);
                if (it != merges_.end()) {
                    int64_t r = static_cast<int64_t>(it->second.rank);
                    int64_t lo = std::max(rs[i].birth, ls[j].birth);
                    if (lo < r && r < rs[i].parent && r <= ls[j].parent) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Expose exact 7-branch Qwen2.5 pre-tokenizer byte spans [start, end)
    std::vector<std::pair<size_t, size_t>> pretokenize_spans(std::string_view text) const {
        std::vector<std::pair<size_t, size_t>> spans;
        if (text.empty()) return spans;
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(text.size());
        offs.reserve(text.size() + 1);
        size_t p = 0;
        while (p < text.size()) {
            offs.push_back(p);
            cps.push_back(detail::next_utf8_cp(text, p));
        }
        offs.push_back(text.size());

        const size_t n = cps.size();
        size_t i = 0;
        while (i < n) {
            size_t j = next_pretok_end(cps, i, n);
            spans.emplace_back(offs[i], offs[j]);
            i = j;
        }
        return spans;
    }

    // Exact cross-boundary canonical BPE extension predicate:
    // Returns true iff encode(decode(active_tok_window) + raw_token_bytes(next_tok), false)
    // equals active_tok_window + [next_tok], using O(1) chunk-independence & spine-interval fast paths!
    bool is_canonical_extension(const std::vector<int32_t>& active_tok_window, int32_t next_tok) const {
        ensure_canonical_index();
        if (next_tok < 0 || next_tok >= vocab_size_ || is_special_[next_tok]) return false;
        const std::string& nb = token_bytes_[next_tok];
        if (nb.empty()) return false;
        if (active_tok_window.empty()) {
            return is_self_canonical(next_tok);
        }

        const int32_t prev_tok = active_tok_window.back();
        if (prev_tok >= 0 && prev_tok < vocab_size_) {
            const uint8_t pf = tok_flags_[prev_tok];
            const uint8_t nf = tok_flags_[next_tok];
            const std::string& pb = token_bytes_[prev_tok];
            const uint8_t nb0 = static_cast<uint8_t>(nb[0]);

            // Fast Path 1: Previous token ended with an ASCII digit (\p{N} is always a 1-char standalone chunk!)
            if ((pf & kTokEndsAsciiDigit) != 0) {
                return is_self_canonical(next_tok);
            }
            // Fast Path 2: Previous token ended with ASCII letter (non-contraction check)
            if ((pf & kTokEndsAsciiAlpha) != 0 && (pf & kTokAllAscii) != 0) {
                bool maybe_contraction = (pb.size() <= 3 && pb.find('\'') != std::string::npos);
                if (!maybe_contraction) {
                    if (nb0 < 0x80u && (nf & kTokStartsAsciiAlpha) == 0) {
                        // Clean pre-tokenizer chunk boundary (letter followed by space/digit/punct/newline)
                        return is_self_canonical(next_tok);
                    }
                    if ((nf & kTokPureAsciiAlpha) != 0) {
                        // Guaranteed same Branch-2 letter chunk -> exact O(1) Spine-Interval check!
                        return is_self_canonical(next_tok) && spine_allows(prev_tok, next_tok);
                    }
                }
            }
            // Fast Path 3: Previous token is >= 2 pure ASCII punct chars (e.g. '{"', '":"', '":')
            // and next token starts with ASCII letter, digit, or space (cannot merge into Branch 4 or Branch 2!)
            if ((pf & kTokPureAsciiPunct) != 0 && pb.size() >= 2) {
                if ((nf & kTokStartsAsciiAlpha) != 0 || (nf & kTokStartsSpaceOrDigit) != 0) {
                    return is_self_canonical(next_tok);
                }
            }
        }

        // General exact fallback: re-encode concatenated window + next_tok and verify exact token ID equality
        std::string combined;
        size_t total_len = nb.size();
        for (int32_t tid : active_tok_window) {
            if (tid >= 0 && tid < vocab_size_) total_len += token_bytes_[tid].size();
        }
        combined.reserve(total_len);
        for (int32_t tid : active_tok_window) {
            if (tid >= 0 && tid < vocab_size_) combined += token_bytes_[tid];
        }
        combined += nb;

        std::vector<int32_t> re_enc;
        re_enc.reserve(active_tok_window.size() + 2);
        encode_plain(combined, re_enc);
        if (re_enc.size() != active_tok_window.size() + 1) return false;
        for (size_t i = 0; i < active_tok_window.size(); ++i) {
            if (re_enc[i] != active_tok_window[i]) return false;
        }
        return re_enc.back() == next_tok;
    }

    // Safely trim leading finalized pre-tokenizer chunks from active_tok_window,
    // retaining at least the last 2 chunks so no future byte can affect dropped tokens.
    void trim_canonical_window(std::vector<int32_t>& window) const {
        if (window.size() <= 4) return;
        std::string text;
        std::vector<size_t> tok_ends;
        tok_ends.reserve(window.size());
        for (int32_t tid : window) {
            if (tid >= 0 && tid < vocab_size_) text += token_bytes_[tid];
            tok_ends.push_back(text.size());
        }
        auto spans = pretokenize_spans(text);
        if (spans.size() <= 2) return;
        const size_t keep_from_byte = spans[spans.size() - 2].first;
        // Find the largest token index whose cumulative byte end == keep_from_byte
        size_t drop_count = 0;
        for (size_t i = 0; i < tok_ends.size(); ++i) {
            if (tok_ends[i] == keep_from_byte) {
                drop_count = i + 1;
                break;
            }
            if (tok_ends[i] > keep_from_byte) break;
        }
        if (drop_count > 0 && drop_count < window.size()) {
            window.erase(window.begin(), window.begin() + static_cast<std::ptrdiff_t>(drop_count));
        }
    }

    // Encode UTF-8 text into exact Qwen2.5 token IDs
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;
        out.reserve(text.size() / 3 + 8);

        if (!allow_special || added_tokens_.empty()) {
            encode_plain(text, out);
            return out;
        }

        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string_view::npos;
            const AddedToken* best_tok = nullptr;

            for (const auto& at : added_tokens_) {
                if (at.content.empty()) continue;
                size_t found = text.find(at.content, pos);
                if (found != std::string_view::npos) {
                    if (found < best_pos || (found == best_pos && best_tok && at.content.size() > best_tok->content.size())) {
                        best_pos = found;
                        best_tok = &at;
                    }
                }
            }

            if (!best_tok) {
                encode_plain(text.substr(pos), out);
                break;
            }
            if (best_pos > pos) {
                encode_plain(text.substr(pos, best_pos - pos), out);
            }
            out.push_back(best_tok->id);
            pos = best_pos + best_tok->content.size();
        }
        return out;
    }

    std::string decode_token_bytes(int32_t id, bool skip_special = true) const {
        if (id < 0 || id >= vocab_size_) return {};
        if (skip_special && is_special_[id]) return {};
        return token_bytes_[id];
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string out;
        out.reserve(ids.size() * 4);
        for (int32_t id : ids) {
            if (id < 0 || id >= vocab_size_) continue;
            if (skip_special && is_special_[id]) continue;
            out += token_bytes_[id];
        }
        return out;
    }

    // Escape a JSON string fragment (internal helper for ChatML tool_call serialization)
    static std::string escape_json_str(std::string_view s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (char ch : s) {
            unsigned char c = static_cast<unsigned char>(ch);
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(ch);
            }
        }
        return out;
    }

    // Format Qwen2.5 / Qwen3 ChatML prompt with full official multi-turn tool-calling & thinking template:
    // - Supports <tools> system injection, assistant tool_calls, and grouped consecutive role:"tool" -> <tool_response>
    // - On Qwen3 (`opts.is_qwen3 == true`): strips prior <think>...</think> blocks from assistant turns before the
    //   last user query, preserves `reasoning_content` inside intra-turn tool-call loops (after last user query),
    //   and prefills `<think>\n\n</think>\n\n` on generation prompts when `opts.enable_thinking == false`.
    std::string format_chatml_with_tools(
        const std::vector<ChatMessage>& messages,
        const std::vector<std::string>& tool_json_defs,
        bool add_generation_prompt = true,
        const ChatTemplateOptions& opts = {}
    ) const {
        const bool has_tools = !tool_json_defs.empty();
        std::string out;
        size_t start_idx = 0;

        // Official Qwen3 multi-turn rule: locate the last real user query (ignoring tool responses)
        int64_t last_query_index = -1;
        if (opts.is_qwen3) {
            for (size_t idx = 0; idx < messages.size(); ++idx) {
                const auto& m = messages[idx];
                if (m.role == "user") {
                    const bool is_raw_tool_resp =
                        m.content.size() >= 31
                        && m.content.compare(0, 15, "<tool_response>") == 0
                        && m.content.compare(m.content.size() - 16, 16, "</tool_response>") == 0;
                    if (!is_raw_tool_resp) {
                        last_query_index = static_cast<int64_t>(idx);
                    }
                }
            }
        }

        if (has_tools) {
            std::string sys_text = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
            if (!messages.empty() && messages[0].role == "system") {
                sys_text = messages[0].content;
                start_idx = 1;
            }
            out += "<|im_start|>system\n";
            out += sys_text;
            out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
            for (const auto& tdef : tool_json_defs) {
                out += "\n";
                out += tdef;
            }
            out += "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                   "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                   "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
        }

        for (size_t i = start_idx; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "tool") {
                // Group consecutive role == "tool" messages inside a single <|im_start|>user turn
                out += "<|im_start|>user\n";
                size_t j = i;
                while (j < messages.size() && messages[j].role == "tool") {
                    if (j > i) out += "\n";
                    out += "<tool_response>\n";
                    out += messages[j].content;
                    out += "\n</tool_response>";
                    ++j;
                }
                out += "<|im_end|>\n";
                i = j - 1;
                continue;
            }
            if (m.role == "assistant") {
                out += "<|im_start|>assistant\n";
                std::string asst_content = m.content;
                if (opts.is_qwen3) {
                    std::string asst_reasoning = m.reasoning_content;
                    if (asst_reasoning.empty() && asst_content.find("</think>") != std::string::npos) {
                        auto sp = split_qwen3_think_block(asst_content, false);
                        asst_reasoning = std::move(sp.reasoning);
                        asst_content = std::move(sp.content);
                    } else if (asst_content.find("</think>") != std::string::npos) {
                        auto sp = split_qwen3_think_block(asst_content, false);
                        asst_content = std::move(sp.content);
                    }
                    const bool keep_reasoning =
                        (static_cast<int64_t>(i) > last_query_index)
                        && !trim_edge_newlines_sv(asst_reasoning).empty();
                    if (keep_reasoning) {
                        out += "<think>\n";
                        out += std::string(trim_edge_newlines_sv(asst_reasoning));
                        out += "\n</think>\n\n";
                        out += std::string(ltrim_newlines_sv(asst_content));
                    } else {
                        out += asst_content;
                    }
                } else {
                    out += asst_content;
                }
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    if (ti > 0 || !asst_content.empty()) out += "\n";
                    out += "<tool_call>\n{\"name\": \"";
                    out += escape_json_str(m.tool_calls[ti].name);
                    out += "\", \"arguments\": ";
                    out += m.tool_calls[ti].arguments_json.empty() ? "{}" : m.tool_calls[ti].arguments_json;
                    out += "}\n</tool_call>";
                }
                out += "<|im_end|>\n";
                continue;
            }
            out += "<|im_start|>";
            out += m.role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            if (opts.is_qwen3 && !opts.enable_thinking) {
                out += "<think>\n\n</think>\n\n";
            }
        }
        return out;
    }

    // Format Qwen2.5 / Qwen3 ChatML prompt from message list
    std::string format_chatml(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        const ChatTemplateOptions& opts = {}
    ) const {
        if (opts.is_qwen3) {
            return format_chatml_with_tools(messages, {}, add_generation_prompt, opts);
        }
        for (const auto& m : messages) {
            if (m.role == "tool" || !m.tool_calls.empty()) {
                return format_chatml_with_tools(messages, {}, add_generation_prompt, opts);
            }
        }
        std::string out;
        for (const auto& m : messages) {
            out += "<|im_start|>";
            out += m.role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
        if (add_generation_prompt) {
            out += "<|im_start|>assistant\n";
        }
        return out;
    }

    // Auto-discover tokenizer.json next to model_path or in parent directory
    static std::filesystem::path discover_tokenizer_path(const std::filesystem::path& model_path) {
        auto dir = model_path.parent_path();
        std::vector<std::filesystem::path> cands = {
            dir / "tokenizer.json",
            dir.parent_path() / "tokenizer.json",
            std::filesystem::current_path() / "tokenizer.json",
        };
        for (const auto& p : cands) {
            if (!p.empty() && std::filesystem::exists(p)) return p;
        }
        return {};
    }

    // UTF-8 safe incremental streaming decoder (never splits multi-byte codepoints across chunks!)
    class StreamDecoder {
    public:
        explicit StreamDecoder(const BpeTokenizer& tok, bool skip_special = true)
            : tok_(tok), skip_special_(skip_special) {}

        std::string push(int32_t id) {
            pending_ += tok_.decode_token_bytes(id, skip_special_);
            return emit_complete_utf8();
        }

        std::string flush() {
            std::string out = std::move(pending_);
            pending_.clear();
            return out;
        }

    private:
        std::string emit_complete_utf8() {
            size_t n = pending_.size();
            if (n == 0) return {};
            // Walk back up to 3 bytes to check if tail is an incomplete UTF-8 lead/continuation sequence
            size_t safe_end = n;
            size_t check_start = (n > 3) ? (n - 3) : 0;
            for (size_t i = n; i > check_start; --i) {
                uint8_t b = static_cast<uint8_t>(pending_[i - 1]);
                if ((b & 0x80u) == 0u) {
                    // Complete ASCII byte at i-1 -> everything up to i is complete
                    break;
                }
                if ((b & 0xC0u) != 0x80u) {
                    // Found UTF-8 lead byte at i-1; check required sequence length
                    size_t req = 1;
                    if ((b & 0xE0u) == 0xC0u) req = 2;
                    else if ((b & 0xF0u) == 0xE0u) req = 3;
                    else if ((b & 0xF8u) == 0xF0u) req = 4;
                    size_t have = n - (i - 1);
                    if (have < req) safe_end = i - 1;
                    break;
                }
            }
            if (safe_end == 0) return {};
            std::string out = pending_.substr(0, safe_end);
            pending_.erase(0, safe_end);
            return out;
        }

        const BpeTokenizer& tok_;
        bool skip_special_ = true;
        std::string pending_;
    };

private:
    struct MergeEntry {
        uint32_t rank;
        int32_t merged_id;
    };

    struct MergeNode {
        int32_t left = -1;
        int32_t right = -1;
        uint32_t rank = UINT32_MAX;
    };

    static constexpr uint8_t kTokPureAsciiAlpha    = 1u << 0;
    static constexpr uint8_t kTokPureAsciiPunct    = 1u << 1;
    static constexpr uint8_t kTokAllAscii          = 1u << 2;
    static constexpr uint8_t kTokStartsAsciiAlpha  = 1u << 3;
    static constexpr uint8_t kTokEndsAsciiAlpha    = 1u << 4;
    static constexpr uint8_t kTokEndsAsciiDigit    = 1u << 5;
    static constexpr uint8_t kTokStartsSpaceOrDigit = 1u << 6;

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 256;
        cp_to_byte_.fill(-1);
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            byte_to_cp_[b] = cp;
            cp_to_byte_[cp] = static_cast<int16_t>(b);
        }
    }

    std::string byte_level_decode_piece(std::string_view piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t pos = 0;
        while (pos < piece.size()) {
            uint32_t cp = detail::next_utf8_cp(piece, pos);
            if (cp < cp_to_byte_.size() && cp_to_byte_[cp] >= 0) {
                out.push_back(static_cast<char>(cp_to_byte_[cp]));
            } else {
                detail::append_utf8(out, cp);
            }
        }
        return out;
    }

    void parse_added_tokens(detail::JsonCursor& cur) {
        cur.expect('[');
        if (cur.try_consume(']')) return;
        while (true) {
            AddedToken at;
            cur.expect('{');
            if (!cur.try_consume('}')) {
                while (true) {
                    std::string k = cur.parse_string();
                    cur.expect(':');
                    if (k == "id") at.id = static_cast<int32_t>(cur.parse_int());
                    else if (k == "content") at.content = cur.parse_string();
                    else if (k == "special") at.special = cur.parse_bool();
                    else cur.skip_value();
                    if (cur.try_consume(',')) continue;
                    cur.expect('}');
                    break;
                }
            }
            if (at.id >= 0 && !at.content.empty()) added_tokens_.push_back(std::move(at));
            if (cur.try_consume(',')) continue;
            cur.expect(']');
            break;
        }
    }

    void parse_model(detail::JsonCursor& cur, std::vector<std::pair<std::string, std::string>>& raw_merges) {
        cur.expect('{');
        if (cur.try_consume('}')) return;
        while (true) {
            std::string k = cur.parse_string();
            cur.expect(':');
            if (k == "vocab") {
                cur.expect('{');
                if (!cur.try_consume('}')) {
                    while (true) {
                        std::string tok = cur.parse_string();
                        cur.expect(':');
                        int32_t id = static_cast<int32_t>(cur.parse_int());
                        vocab_.emplace(std::move(tok), id);
                        if (cur.try_consume(',')) continue;
                        cur.expect('}');
                        break;
                    }
                }
            } else if (k == "merges") {
                cur.expect('[');
                if (!cur.try_consume(']')) {
                    while (true) {
                        if (cur.peek() == '[') {
                            // Newer HF tokenizers format: ["a", "b"]
                            cur.expect('[');
                            std::string a = cur.parse_string();
                            cur.expect(',');
                            std::string b = cur.parse_string();
                            cur.expect(']');
                            raw_merges.emplace_back(std::move(a), std::move(b));
                        } else {
                            // Classic HF tokenizers format: "a b"
                            std::string pair_str = cur.parse_string();
                            size_t sp = pair_str.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(pair_str.substr(0, sp), pair_str.substr(sp + 1));
                            }
                        }
                        if (cur.try_consume(',')) continue;
                        cur.expect(']');
                        break;
                    }
                }
            } else {
                cur.skip_value();
            }
            if (cur.try_consume(',')) continue;
            cur.expect('}');
            break;
        }
    }

    static inline uint32_t ascii_lower(uint32_t cp) {
        return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
    }

    // Exact 7-branch Qwen2.5 regex pre-tokenizer step:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    size_t next_pretok_end(const std::vector<uint32_t>& cps, size_t i, size_t n) const {
        size_t j = i;
        uint32_t c0 = cps[i];

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'') {
            if (i + 2 < n) {
                uint32_t c1 = ascii_lower(cps[i + 1]);
                uint32_t c2 = ascii_lower(cps[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    j = i + 3;
                }
            }
            if (j == i && i + 1 < n) {
                uint32_t c1 = ascii_lower(cps[i + 1]);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    j = i + 2;
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (j == i) {
            if (unicode::is_letter(c0)) {
                j = i + 1;
                while (j < n && unicode::is_letter(cps[j])) ++j;
            } else if (c0 != '\r' && c0 != '\n' && !unicode::is_number(c0)
                       && i + 1 < n && unicode::is_letter(cps[i + 1])) {
                j = i + 2;
                while (j < n && unicode::is_letter(cps[j])) ++j;
            }
        }

        // Branch 3: \p{N} (single digit)
        if (j == i && unicode::is_number(c0)) {
            j = i + 1;
        }

        // Branch 4: " ?[^\s\p{L}\p{N}]+[\r\n]*"
        if (j == i) {
            size_t k = i;
            if (c0 == ' ' && i + 1 < n && !unicode::is_space(cps[i + 1])
                && !unicode::is_letter(cps[i + 1]) && !unicode::is_number(cps[i + 1])) {
                k = i + 1;
            }
            if (!unicode::is_space(cps[k]) && !unicode::is_letter(cps[k]) && !unicode::is_number(cps[k])) {
                j = k + 1;
                while (j < n && !unicode::is_space(cps[j]) && !unicode::is_letter(cps[j]) && !unicode::is_number(cps[j])) {
                    ++j;
                }
                while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            }
        }

        // Branches 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (j == i && unicode::is_space(c0)) {
            size_t w_end = i + 1;
            while (w_end < n && unicode::is_space(cps[w_end])) ++w_end;

            // Branch 5: \s*[\r\n]+ (greedy up to the LAST \r or \n in the whitespace run)
            size_t last_nl = std::string_view::npos;
            for (size_t k = w_end; k > i; --k) {
                if (cps[k - 1] == '\r' || cps[k - 1] == '\n') {
                    last_nl = k - 1;
                    break;
                }
            }
            if (last_nl != std::string_view::npos) {
                j = last_nl + 1;
            } else if (w_end == n) {
                // Branch 6: \s+(?!\S) at EOF
                j = w_end;
            } else if (w_end - i >= 2) {
                // Branch 6: \s+(?!\S) before non-whitespace leaves final space for next token
                j = w_end - 1;
            } else {
                // Branch 7: single \s+ before non-whitespace
                j = i + 1;
            }
        }

        if (j == i) j = i + 1;  // safety guarantee
        return j;
    }

    void encode_plain(std::string_view text, std::vector<int32_t>& out) const {
        std::vector<uint32_t> cps;
        std::vector<size_t> offs;
        cps.reserve(text.size());
        offs.reserve(text.size() + 1);
        size_t p = 0;
        while (p < text.size()) {
            offs.push_back(p);
            cps.push_back(detail::next_utf8_cp(text, p));
        }
        offs.push_back(text.size());

        const size_t n = cps.size();
        size_t i = 0;
        while (i < n) {
            size_t j = next_pretok_end(cps, i, n);
            bpe_encode_chunk(text.substr(offs[i], offs[j] - offs[i]), out);
            i = j;
        }
    }

    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
        if (chunk.empty()) return;
        std::vector<int32_t> ids;
        ids.reserve(chunk.size());
        for (char ch : chunk) {
            int32_t tid = byte_to_token_id_[static_cast<uint8_t>(ch)];
            if (tid >= 0) ids.push_back(tid);
        }
        if (ids.size() <= 1) {
            for (int32_t id : ids) out.push_back(id);
            return;
        }

        while (ids.size() >= 2) {
            uint32_t best_rank = UINT32_MAX;
            int32_t best_a = -1, best_b = -1, best_m = -1;
            for (size_t k = 0; k + 1 < ids.size(); ++k) {
                uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[k])) << 32)
                             | static_cast<uint64_t>(static_cast<uint32_t>(ids[k + 1]));
                auto it = merges_.find(key);
                if (it != merges_.end() && it->second.rank < best_rank) {
                    best_rank = it->second.rank;
                    best_a = ids[k];
                    best_b = ids[k + 1];
                    best_m = it->second.merged_id;
                }
            }
            if (best_rank == UINT32_MAX) break;

            size_t write_idx = 0;
            size_t k = 0;
            while (k < ids.size()) {
                if (k + 1 < ids.size() && ids[k] == best_a && ids[k + 1] == best_b) {
                    ids[write_idx++] = best_m;
                    k += 2;
                } else {
                    ids[write_idx++] = ids[k++];
                }
            }
            ids.resize(write_idx);
        }

        for (int32_t id : ids) out.push_back(id);
    }

    bool loaded_ = false;
    int32_t vocab_size_ = 0;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;
    int32_t endoftext_id_ = -1;
    int32_t tool_call_open_id_ = -1;
    int32_t tool_call_close_id_ = -1;
    int32_t think_open_id_ = -1;
    int32_t think_close_id_ = -1;
    std::vector<int32_t> eos_ids_;

    std::array<uint32_t, 256> byte_to_cp_{};
    std::array<int16_t, 512> cp_to_byte_{};
    std::array<int32_t, 256> byte_to_token_id_{};

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<uint64_t, MergeEntry> merges_;
    std::vector<MergeNode> merge_tree_;
    std::vector<AddedToken> added_tokens_;
    std::vector<std::string> token_bytes_;
    std::vector<uint8_t> is_special_;
    std::string sha256_hex_;

    mutable bool canonical_index_ready_ = false;
    mutable std::vector<uint8_t> self_canonical_;
    mutable std::vector<uint8_t> tok_flags_;
    mutable std::array<std::vector<int32_t>, 256> tokens_by_first_byte_;
};

}  // namespace slm
