#pragma once
// Zero-dependency C++20 HuggingFace tokenizer.json Byte-Level BPE Tokenizer (Qwen2 / Qwen2.5 / GPT-2)
// Exact Unicode \p{L}/\p{N}/\s pre-tokenizer + integer-keyed BPE merge table + UTF-8 streaming decoder.

#include "unicode_tables.hpp"

#include <algorithm>
#include <array>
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

struct ChatMessage {
    std::string role;
    std::string content;
};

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
        added_tokens_.clear();
        token_bytes_.clear();
        is_special_.clear();
        eos_ids_.clear();
        im_start_id_ = -1;
        im_end_id_ = -1;
        endoftext_id_ = -1;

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
        merges_.reserve(raw_merges.size() * 2);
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

    bool is_eos(int32_t id) const {
        for (int32_t e : eos_ids_) {
            if (e == id) return true;
        }
        return false;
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

    // Format Qwen2.5 ChatML prompt from message list
    std::string format_chatml(const std::vector<ChatMessage>& messages, bool add_generation_prompt = true) const {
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

    // Exact 7-branch Qwen2.5 regex pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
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
    std::vector<int32_t> eos_ids_;

    std::array<uint32_t, 256> byte_to_cp_{};
    std::array<int16_t, 512> cp_to_byte_{};
    std::array<int32_t, 256> byte_to_token_id_{};

    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<uint64_t, MergeEntry> merges_;
    std::vector<AddedToken> added_tokens_;
    std::vector<std::string> token_bytes_;
    std::vector<uint8_t> is_special_;
};

}  // namespace slm
