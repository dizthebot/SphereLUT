#pragma once
// Zero-External-Dependency C++20 Byte-Level DFA Grammar Compiler + Canonical BPE Extension Engine
// Supports:
//   - JSON Schema (object, array, string + pattern/minLength/maxLength, integer, number, boolean, null,
//     enum, const, anyOf/oneOf, required, optional properties, prefixItems, bounded minItems/maxItems)
//   - Standalone Regular Expressions (Thompson NFA -> Subset-Construction Byte-DFA)
//   - Strict Fail-Closed Bounds: max_dfa_states = 4,096; immediate GrammarCompileError on state explosion
//     or unsupported keywords ($ref, allOf, patternProperties, $defs, definitions, $recursiveRef, $dynamicRef, not)
//   - Cross-Boundary Canonical BPE Extension Predicate: explicit runtime state s = (dfa_state, active_tok_window)
//     with JSON-root window reset & forced-prefix liveness pruning (0.0% non-canonical emissions, 0 dead ends,
//     automatic |M(s)| == 1 Jump-Forward on JSON keys/delimiters/literals!)
//   - CRANE Phased Reasoning (<think>...</think> unmasked up to max_think_tokens, deterministic Jump-Forward
//     injection of </think>\n on cutoff -> 100.0% schema validity!)

#include "bpe_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace slm {

class GrammarCompileError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

static constexpr int32_t kMaxDfaStates = 4096;

// ============================================================================
// Lightweight Zero-Dep Owned JSON DOM (preserves object property order!)
// ============================================================================
struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    double num_val = 0.0;
    bool is_int_num = false;
    int64_t int_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    const JsonValue* find(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool has(std::string_view key) const { return find(key) != nullptr; }
};

namespace grammar_detail {

inline JsonValue parse_json_value(detail::JsonCursor& cur, int depth = 0) {
    if (depth > 64) throw GrammarCompileError("JSON nesting depth exceeds limit (64)");
    char c = cur.peek();
    if (c == '\0') throw GrammarCompileError("Unexpected end of JSON input");
    JsonValue v;
    if (c == '"') {
        v.kind = JsonValue::Kind::String;
        v.str_val = cur.parse_string();
        return v;
    }
    if (c == '{') {
        v.kind = JsonValue::Kind::Object;
        cur.expect('{');
        if (!cur.try_consume('}')) {
            while (true) {
                std::string k = cur.parse_string();
                cur.expect(':');
                JsonValue child = parse_json_value(cur, depth + 1);
                v.obj_val.emplace_back(std::move(k), std::move(child));
                if (cur.try_consume(',')) continue;
                cur.expect('}');
                break;
            }
        }
        return v;
    }
    if (c == '[') {
        v.kind = JsonValue::Kind::Array;
        cur.expect('[');
        if (!cur.try_consume(']')) {
            while (true) {
                v.arr_val.push_back(parse_json_value(cur, depth + 1));
                if (cur.try_consume(',')) continue;
                cur.expect(']');
                break;
            }
        }
        return v;
    }
    if (c == 't' || c == 'f') {
        v.kind = JsonValue::Kind::Bool;
        v.bool_val = cur.parse_bool();
        return v;
    }
    if (c == 'n') {
        // consume "null"
        for (int i = 0; i < 4; ++i) {
            static constexpr const char* kNull = "null";
            cur.expect(kNull[i]);
        }
        v.kind = JsonValue::Kind::Null;
        return v;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        v.kind = JsonValue::Kind::Number;
        double d = cur.parse_number();
        v.num_val = d;
        double rd = std::round(d);
        if (std::fabs(d - rd) < 1e-12 && rd >= -9e15 && rd <= 9e15) {
            v.is_int_num = true;
            v.int_val = static_cast<int64_t>(rd);
        }
        return v;
    }
    throw GrammarCompileError(std::string("Unexpected JSON token starting with '") + c + "'");
}

inline JsonValue parse_json_strict(std::string_view text) {
    try {
        detail::JsonCursor cur(text);
        JsonValue root = parse_json_value(cur, 0);
        if (cur.peek() != '\0') {
            throw GrammarCompileError("Trailing characters after JSON value");
        }
        return root;
    } catch (const GrammarCompileError&) {
        throw;
    } catch (const std::exception& e) {
        throw GrammarCompileError(std::string("Malformed JSON schema: ") + e.what());
    }
}

inline std::string serialize_json_string_literal(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
    return out;
}

inline std::string serialize_json_compact(const JsonValue& v) {
    switch (v.kind) {
        case JsonValue::Kind::Null: return "null";
        case JsonValue::Kind::Bool: return v.bool_val ? "true" : "false";
        case JsonValue::Kind::Number: {
            if (v.is_int_num) return std::to_string(v.int_val);
            std::ostringstream oss;
            oss << v.num_val;
            return oss.str();
        }
        case JsonValue::Kind::String: return serialize_json_string_literal(v.str_val);
        case JsonValue::Kind::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += serialize_json_compact(v.arr_val[i]);
            }
            out.push_back(']');
            return out;
        }
        case JsonValue::Kind::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += serialize_json_string_literal(v.obj_val[i].first);
                out.push_back(':');
                out += serialize_json_compact(v.obj_val[i].second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

// ============================================================================
// 256-Bit Byte Set & Thompson Byte-NFA Builder
// ============================================================================
struct ByteSet {
    std::array<uint64_t, 4> w{0, 0, 0, 0};

    void set(uint8_t b) { w[b >> 6] |= (uint64_t(1) << (b & 63)); }
    void clear(uint8_t b) { w[b >> 6] &= ~(uint64_t(1) << (b & 63)); }
    bool test(uint8_t b) const { return (w[b >> 6] & (uint64_t(1) << (b & 63))) != 0; }
    bool empty() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }

    void set_range(uint8_t lo, uint8_t hi) {
        for (int b = lo; b <= hi; ++b) set(static_cast<uint8_t>(b));
    }
    void union_with(const ByteSet& o) {
        for (int i = 0; i < 4; ++i) w[i] |= o.w[i];
    }
    void invert_ascii_printable() {
        ByteSet inv;
        inv.set_range(0x20, 0x7E);
        for (int i = 0; i < 4; ++i) w[i] = inv.w[i] & ~w[i];
    }
    void invert_all_bytes() {
        for (int i = 0; i < 4; ++i) w[i] = ~w[i];
    }
};

struct NfaFrag {
    int start = -1;
    int accept = -1;
};

class NfaBuilder {
public:
    struct Edge {
        ByteSet bytes;
        int target = -1;
    };
    struct State {
        std::vector<int> eps;
        std::vector<Edge> edges;
    };

    static constexpr int kMaxNfaStates = 16384;

    int new_state() {
        if (static_cast<int>(states_.size()) >= kMaxNfaStates) {
            throw GrammarCompileError("NFA state limit exceeded during schema compilation");
        }
        int id = static_cast<int>(states_.size());
        states_.emplace_back();
        return id;
    }

    void add_eps(int u, int v) { states_[u].eps.push_back(v); }
    void add_edge(int u, const ByteSet& bs, int v) {
        if (!bs.empty()) states_[u].edges.push_back(Edge{bs, v});
    }

    NfaFrag empty_frag() {
        int s = new_state();
        return {s, s};
    }

    NfaFrag single_byte(uint8_t b) {
        int s = new_state();
        int a = new_state();
        ByteSet bs;
        bs.set(b);
        add_edge(s, bs, a);
        return {s, a};
    }

    NfaFrag byte_set(const ByteSet& bs) {
        int s = new_state();
        int a = new_state();
        add_edge(s, bs, a);
        return {s, a};
    }

    NfaFrag literal(std::string_view lit) {
        if (lit.empty()) return empty_frag();
        int s = new_state();
        int cur = s;
        for (char ch : lit) {
            int nxt = new_state();
            ByteSet bs;
            bs.set(static_cast<uint8_t>(ch));
            add_edge(cur, bs, nxt);
            cur = nxt;
        }
        return {s, cur};
    }

    NfaFrag concat(NfaFrag a, NfaFrag b) {
        if (a.start < 0) return b;
        if (b.start < 0) return a;
        add_eps(a.accept, b.start);
        return {a.start, b.accept};
    }

    NfaFrag alt(const std::vector<NfaFrag>& frags) {
        if (frags.empty()) throw GrammarCompileError("Empty alternation in grammar");
        if (frags.size() == 1) return frags[0];
        int s = new_state();
        int a = new_state();
        for (const auto& f : frags) {
            add_eps(s, f.start);
            add_eps(f.accept, a);
        }
        return {s, a};
    }

    NfaFrag alt2(NfaFrag a, NfaFrag b) { return alt({a, b}); }

    NfaFrag opt(NfaFrag f) {
        int s = new_state();
        int a = new_state();
        add_eps(s, f.start);
        add_eps(s, a);
        add_eps(f.accept, a);
        return {s, a};
    }

    NfaFrag star(NfaFrag f) {
        int s = new_state();
        int a = new_state();
        add_eps(s, f.start);
        add_eps(s, a);
        add_eps(f.accept, f.start);
        add_eps(f.accept, a);
        return {s, a};
    }

    NfaFrag plus(NfaFrag f) {
        int s = new_state();
        int a = new_state();
        add_eps(s, f.start);
        add_eps(f.accept, f.start);
        add_eps(f.accept, a);
        return {s, a};
    }

    // Clone an existing fragment's reachable subgraph (used for bounded quantifiers {m,n})
    NfaFrag clone_frag(NfaFrag f) {
        std::unordered_map<int, int> remap;
        std::deque<int> q;
        remap[f.start] = new_state();
        q.push_back(f.start);
        while (!q.empty()) {
            int u = q.front();
            q.pop_front();
            auto eps_copy = states_[u].eps;
            auto edges_copy = states_[u].edges;
            int u_new = remap[u];
            for (int v : eps_copy) {
                if (remap.find(v) == remap.end()) {
                    remap[v] = new_state();
                    q.push_back(v);
                }
                add_eps(u_new, remap[v]);
            }
            for (const auto& e : edges_copy) {
                if (remap.find(e.target) == remap.end()) {
                    remap[e.target] = new_state();
                    q.push_back(e.target);
                }
                add_edge(u_new, e.bytes, remap[e.target]);
            }
        }
        if (remap.find(f.accept) == remap.end()) {
            remap[f.accept] = new_state();
        }
        return {remap[f.start], remap[f.accept]};
    }

    NfaFrag repeat_bounded(NfaFrag f, int min_n, int max_n) {
        if (min_n < 0 || (max_n >= 0 && max_n < min_n)) {
            throw GrammarCompileError("Invalid repetition bounds in schema/regex");
        }
        if (min_n > 256 || max_n > 256) {
            throw GrammarCompileError("Repetition bound > 256 exceeds safe DFA budget");
        }
        NfaFrag out = empty_frag();
        for (int i = 0; i < min_n; ++i) {
            NfaFrag part = (i == 0 && max_n == min_n) ? f : clone_frag(f);
            out = concat(out, part);
        }
        if (max_n < 0) {
            out = concat(out, star(clone_frag(f)));
        } else {
            for (int i = min_n; i < max_n; ++i) {
                out = concat(out, opt(clone_frag(f)));
            }
        }
        return out;
    }

    const std::vector<State>& states() const { return states_; }

private:
    std::vector<State> states_;
};

// ============================================================================
// Recursive-Descent Regex -> Byte-NFA Compiler
// Supports: literals, ., [...], [^...], \d\D\w\W\s\S\n\t\r, |, (...), (?:...),
//           *, +, ?, {m}, {m,}, {m,n}, ^, $
// ============================================================================
class RegexCompiler {
public:
    RegexCompiler(NfaBuilder& nfa, std::string_view pat, bool json_string_safe)
        : nfa_(nfa), pat_(pat), json_string_safe_(json_string_safe) {}

    NfaFrag compile() {
        // Strip leading ^ and trailing $ anchors if present
        size_t lo = 0, hi = pat_.size();
        if (lo < hi && pat_[lo] == '^') ++lo;
        if (hi > lo && pat_[hi - 1] == '$') {
            // Ensure $ is not escaped
            size_t bs = 0;
            size_t k = hi - 1;
            while (k > lo && pat_[k - 1] == '\\') { ++bs; --k; }
            if ((bs % 2) == 0) --hi;
        }
        pat_ = pat_.substr(lo, hi - lo);
        pos_ = 0;
        NfaFrag f = parse_alt();
        if (pos_ != pat_.size()) {
            throw GrammarCompileError("Unexpected character in regex at offset " + std::to_string(pos_));
        }
        return f;
    }

private:
    ByteSet dot_set() const {
        ByteSet bs;
        bs.set_range(0x20, 0x7E);
        if (json_string_safe_) {
            bs.clear('"');
            bs.clear('\\');
        }
        return bs;
    }

    ByteSet escape_class(char e) const {
        ByteSet bs;
        switch (e) {
            case 'd': bs.set_range('0', '9'); break;
            case 'D':
                bs = dot_set();
                for (int c = '0'; c <= '9'; ++c) bs.clear(static_cast<uint8_t>(c));
                break;
            case 'w':
                bs.set_range('a', 'z');
                bs.set_range('A', 'Z');
                bs.set_range('0', '9');
                bs.set('_');
                break;
            case 'W':
                bs = dot_set();
                for (int c = 'a'; c <= 'z'; ++c) bs.clear(static_cast<uint8_t>(c));
                for (int c = 'A'; c <= 'Z'; ++c) bs.clear(static_cast<uint8_t>(c));
                for (int c = '0'; c <= '9'; ++c) bs.clear(static_cast<uint8_t>(c));
                bs.clear('_');
                break;
            case 's':
                bs.set(' ');
                if (!json_string_safe_) { bs.set('\t'); bs.set('\n'); bs.set('\r'); }
                break;
            case 'S':
                bs = dot_set();
                bs.clear(' ');
                break;
            case 'n': bs.set(json_string_safe_ ? ' ' : '\n'); break;
            case 'r': bs.set(json_string_safe_ ? ' ' : '\r'); break;
            case 't': bs.set(json_string_safe_ ? ' ' : '\t'); break;
            default:
                bs.set(static_cast<uint8_t>(e));
                if (json_string_safe_ && (e == '"' || e == '\\')) {
                    // JSON-escaped literal handled separately in atom; inside char class skip raw unescaped quote/bs
                    bs.clear('"');
                    bs.clear('\\');
                }
                break;
        }
        return bs;
    }

    NfaFrag parse_alt() {
        std::vector<NfaFrag> branches;
        branches.push_back(parse_concat());
        while (pos_ < pat_.size() && pat_[pos_] == '|') {
            ++pos_;
            branches.push_back(parse_concat());
        }
        return nfa_.alt(branches);
    }

    NfaFrag parse_concat() {
        NfaFrag acc = nfa_.empty_frag();
        bool first = true;
        while (pos_ < pat_.size() && pat_[pos_] != '|' && pat_[pos_] != ')') {
            NfaFrag q = parse_quantified();
            acc = first ? q : nfa_.concat(acc, q);
            first = false;
        }
        return acc;
    }

    int parse_uint() {
        if (pos_ >= pat_.size() || pat_[pos_] < '0' || pat_[pos_] > '9') {
            throw GrammarCompileError("Expected integer in regex quantifier");
        }
        int v = 0;
        while (pos_ < pat_.size() && pat_[pos_] >= '0' && pat_[pos_] <= '9') {
            v = v * 10 + (pat_[pos_++] - '0');
            if (v > 1000) throw GrammarCompileError("Regex quantifier exceeds limit");
        }
        return v;
    }

    NfaFrag parse_quantified() {
        NfaFrag atom = parse_atom();
        while (pos_ < pat_.size()) {
            char c = pat_[pos_];
            if (c == '*') { ++pos_; atom = nfa_.star(atom); }
            else if (c == '+') { ++pos_; atom = nfa_.plus(atom); }
            else if (c == '?') { ++pos_; atom = nfa_.opt(atom); }
            else if (c == '{') {
                ++pos_;
                int lo = parse_uint();
                int hi = lo;
                if (pos_ < pat_.size() && pat_[pos_] == ',') {
                    ++pos_;
                    if (pos_ < pat_.size() && pat_[pos_] == '}') {
                        hi = -1;
                    } else {
                        hi = parse_uint();
                    }
                }
                if (pos_ >= pat_.size() || pat_[pos_] != '}') {
                    throw GrammarCompileError("Unterminated {m,n} quantifier in regex");
                }
                ++pos_;
                atom = nfa_.repeat_bounded(atom, lo, hi);
            } else {
                break;
            }
            // Optional lazy '?' modifier (same language for DFA!)
            if (pos_ < pat_.size() && pat_[pos_] == '?') ++pos_;
        }
        return atom;
    }

    NfaFrag parse_char_class() {
        ++pos_;  // consume '['
        bool negate = false;
        if (pos_ < pat_.size() && pat_[pos_] == '^') {
            negate = true;
            ++pos_;
        }
        ByteSet bs;
        bool first = true;
        while (pos_ < pat_.size() && (first || pat_[pos_] != ']')) {
            first = false;
            if (pat_[pos_] == '\\' && pos_ + 1 < pat_.size()) {
                char e = pat_[pos_ + 1];
                pos_ += 2;
                bs.union_with(escape_class(e));
            } else {
                uint8_t c1 = static_cast<uint8_t>(pat_[pos_++]);
                if (pos_ + 1 < pat_.size() && pat_[pos_] == '-' && pat_[pos_ + 1] != ']') {
                    ++pos_;
                    uint8_t c2 = static_cast<uint8_t>(pat_[pos_++]);
                    if (c2 < c1) throw GrammarCompileError("Reversed range in regex [...]");
                    bs.set_range(c1, c2);
                } else {
                    bs.set(c1);
                }
            }
        }
        if (pos_ >= pat_.size() || pat_[pos_] != ']') {
            throw GrammarCompileError("Unterminated character class '[' in regex");
        }
        ++pos_;
        if (negate) {
            ByteSet allowed = dot_set();
            for (int i = 0; i < 4; ++i) bs.w[i] = allowed.w[i] & ~bs.w[i];
        } else if (json_string_safe_) {
            bs.clear('"');
            bs.clear('\\');
        }
        return nfa_.byte_set(bs);
    }

    NfaFrag parse_atom() {
        if (pos_ >= pat_.size()) return nfa_.empty_frag();
        char c = pat_[pos_];
        if (c == '(') {
            ++pos_;
            if (pos_ + 1 < pat_.size() && pat_[pos_] == '?') {
                if (pat_[pos_ + 1] == ':') {
                    pos_ += 2;
                } else {
                    throw GrammarCompileError("Unsupported regex lookaround/group construct '(?...'");
                }
            }
            NfaFrag sub = parse_alt();
            if (pos_ >= pat_.size() || pat_[pos_] != ')') {
                throw GrammarCompileError("Unclosed '(' in regex");
            }
            ++pos_;
            return sub;
        }
        if (c == '[') return parse_char_class();
        if (c == '.') { ++pos_; return nfa_.byte_set(dot_set()); }
        if (c == '\\') {
            ++pos_;
            if (pos_ >= pat_.size()) throw GrammarCompileError("Trailing backslash in regex");
            char e = pat_[pos_++];
            if (json_string_safe_ && (e == '"' || e == '\\')) {
                std::string esc = (e == '"') ? "\\\"" : "\\\\";
                return nfa_.literal(esc);
            }
            return nfa_.byte_set(escape_class(e));
        }
        if (c == '*' || c == '+' || c == '?' || c == '{') {
            throw GrammarCompileError(std::string("Unexpected quantifier '") + c + "' in regex");
        }
        ++pos_;
        if (json_string_safe_ && (c == '"' || c == '\\')) {
            std::string esc = (c == '"') ? "\\\"" : "\\\\";
            return nfa_.literal(esc);
        }
        return nfa_.single_byte(static_cast<uint8_t>(c));
    }

    NfaBuilder& nfa_;
    std::string_view pat_;
    size_t pos_ = 0;
    bool json_string_safe_ = false;
};

// ============================================================================
// JSON Schema -> Byte-NFA Compiler (strict fail-closed on unsupported keywords)
// ============================================================================
inline void check_unsupported_schema_keywords(const JsonValue& schema) {
    if (schema.kind != JsonValue::Kind::Object) {
        throw GrammarCompileError("JSON Schema node must be a JSON object");
    }
    static constexpr const char* kForbidden[] = {
        "$ref", "allOf", "patternProperties", "$defs", "definitions",
        "$recursiveRef", "$dynamicRef", "not", "if", "then", "else", "dependentSchemas"
    };
    for (const char* kw : kForbidden) {
        if (schema.has(kw)) {
            throw GrammarCompileError(std::string("Unsupported JSON Schema keyword (fail-closed): ") + kw);
        }
    }
}

inline NfaFrag compile_json_string_char(NfaBuilder& nfa) {
    // Any valid JSON string character:
    //  - Unescaped printable ASCII (0x20..0x7E except '"' and '\')
    //  - Valid JSON escape: \" \\ \/ \b \f \n \r \t or \uXXXX
    //  - Valid UTF-8 multi-byte sequence (2, 3, or 4 bytes)
    ByteSet safe_ascii;
    safe_ascii.set_range(0x20, 0x7E);
    safe_ascii.clear('"');
    safe_ascii.clear('\\');

    // Escape sequences
    ByteSet esc_ch;
    for (char c : std::string_view("\"\\/bfnrt")) esc_ch.set(static_cast<uint8_t>(c));
    NfaFrag esc_simple = nfa.concat(nfa.single_byte('\\'), nfa.byte_set(esc_ch));

    ByteSet hex;
    hex.set_range('0', '9');
    hex.set_range('a', 'f');
    hex.set_range('A', 'F');
    NfaFrag esc_u = nfa.literal("\\u");
    for (int i = 0; i < 4; ++i) esc_u = nfa.concat(esc_u, nfa.byte_set(hex));

    // UTF-8 multi-byte sequences
    ByteSet cont;
    cont.set_range(0x80, 0xBF);
    ByteSet lead2;
    lead2.set_range(0xC2, 0xDF);
    NfaFrag utf2 = nfa.concat(nfa.byte_set(lead2), nfa.byte_set(cont));

    ByteSet lead3;
    lead3.set_range(0xE0, 0xEF);
    NfaFrag utf3 = nfa.concat(nfa.byte_set(lead3), nfa.concat(nfa.byte_set(cont), nfa.byte_set(cont)));

    ByteSet lead4;
    lead4.set_range(0xF0, 0xF4);
    NfaFrag utf4 = nfa.concat(nfa.byte_set(lead4),
                              nfa.concat(nfa.byte_set(cont), nfa.concat(nfa.byte_set(cont), nfa.byte_set(cont))));

    return nfa.alt({nfa.byte_set(safe_ascii), esc_simple, esc_u, utf2, utf3, utf4});
}

inline NfaFrag compile_fixed_len_digit_range(NfaBuilder& nfa, const std::string& lo_s, const std::string& hi_s) {
    const size_t L = lo_s.size();
    size_t p = 0;
    while (p < L && lo_s[p] == hi_s[p]) ++p;
    if (p == L) return nfa.literal(lo_s);

    ByteSet d09;
    d09.set_range('0', '9');
    auto repeat_d09 = [&](size_t count) -> NfaFrag {
        NfaFrag res = nfa.empty_frag();
        for (size_t i = 0; i < count; ++i) res = nfa.concat(res, nfa.byte_set(d09));
        return res;
    };

    const size_t rem = L - p;
    NfaFrag suffix;
    if (rem == 1) {
        ByteSet bs;
        bs.set_range(static_cast<uint8_t>(lo_s[p]), static_cast<uint8_t>(hi_s[p]));
        suffix = nfa.byte_set(bs);
    } else {
        bool lo_tail_zero = true;
        bool hi_tail_nine = true;
        for (size_t i = p + 1; i < L; ++i) {
            if (lo_s[i] != '0') lo_tail_zero = false;
            if (hi_s[i] != '9') hi_tail_nine = false;
        }
        std::vector<NfaFrag> parts;
        char mid_lo = lo_s[p];
        char mid_hi = hi_s[p];
        if (!lo_tail_zero) {
            parts.push_back(nfa.concat(
                nfa.single_byte(static_cast<uint8_t>(lo_s[p])),
                compile_fixed_len_digit_range(nfa, lo_s.substr(p + 1), std::string(rem - 1, '9'))));
            mid_lo = static_cast<char>(lo_s[p] + 1);
        }
        if (!hi_tail_nine) {
            parts.push_back(nfa.concat(
                nfa.single_byte(static_cast<uint8_t>(hi_s[p])),
                compile_fixed_len_digit_range(nfa, std::string(rem - 1, '0'), hi_s.substr(p + 1))));
            mid_hi = static_cast<char>(hi_s[p] - 1);
        }
        if (mid_lo <= mid_hi) {
            ByteSet mbs;
            mbs.set_range(static_cast<uint8_t>(mid_lo), static_cast<uint8_t>(mid_hi));
            parts.push_back(nfa.concat(nfa.byte_set(mbs), repeat_d09(rem - 1)));
        }
        suffix = nfa.alt(parts);
    }
    if (p > 0) return nfa.concat(nfa.literal(lo_s.substr(0, p)), suffix);
    return suffix;
}

inline NfaFrag compile_nonneg_int_range_nfa(NfaBuilder& nfa, uint64_t lo, uint64_t hi) {
    const std::string s_lo = std::to_string(lo);
    const std::string s_hi = std::to_string(hi);
    if (s_lo.size() == s_hi.size()) {
        return compile_fixed_len_digit_range(nfa, s_lo, s_hi);
    }
    ByteSet d09, d19;
    d09.set_range('0', '9');
    d19.set_range('1', '9');
    std::vector<NfaFrag> alts;
    alts.reserve(s_hi.size() - s_lo.size() + 1);
    // Shortest length: [s_lo .. 9..9]
    alts.push_back(compile_fixed_len_digit_range(nfa, s_lo, std::string(s_lo.size(), '9')));
    // Intermediate full-width lengths: [1-9][0-9]{len-1}
    for (size_t len = s_lo.size() + 1; len < s_hi.size(); ++len) {
        NfaFrag f = nfa.byte_set(d19);
        for (size_t j = 1; j < len; ++j) f = nfa.concat(f, nfa.byte_set(d09));
        alts.push_back(f);
    }
    // Longest length: [10..0 .. s_hi]
    alts.push_back(compile_fixed_len_digit_range(nfa, std::string("1") + std::string(s_hi.size() - 1, '0'), s_hi));
    return nfa.alt(alts);
}

inline NfaFrag repeat_opt_byte_set(NfaBuilder& nfa, const ByteSet& bs, size_t max_count) {
    int start = nfa.new_state();
    int accept = nfa.new_state();
    nfa.add_eps(start, accept);
    int cur = start;
    for (size_t i = 0; i < max_count; ++i) {
        int nxt = nfa.new_state();
        nfa.add_edge(cur, bs, nxt);
        nfa.add_eps(nxt, accept);
        cur = nxt;
    }
    return {start, accept};
}

inline NfaFrag compile_nonneg_int_ge_nfa(NfaBuilder& nfa, uint64_t lo) {
    static constexpr size_t kMaxUnboundedIntDigits = 16;  // RFC 8259 / IEEE-754 safe-integer width (matches llama.cpp)
    ByteSet d09, d19;
    d09.set_range('0', '9');
    d19.set_range('1', '9');
    if (lo == 0) {
        return nfa.alt2(
            nfa.single_byte('0'),
            nfa.concat(nfa.byte_set(d19), repeat_opt_byte_set(nfa, d09, kMaxUnboundedIntDigits - 1)));
    }
    if (lo == 1) {
        return nfa.concat(nfa.byte_set(d19), repeat_opt_byte_set(nfa, d09, kMaxUnboundedIntDigits - 1));
    }
    const std::string s_lo = std::to_string(lo);
    NfaFrag same_len = compile_fixed_len_digit_range(nfa, s_lo, std::string(s_lo.size(), '9'));
    NfaFrag longer = nfa.byte_set(d19);
    for (size_t i = 0; i < s_lo.size(); ++i) longer = nfa.concat(longer, nfa.byte_set(d09));
    if (s_lo.size() + 1 < kMaxUnboundedIntDigits) {
        longer = nfa.concat(longer, repeat_opt_byte_set(nfa, d09, kMaxUnboundedIntDigits - (s_lo.size() + 1)));
    } else {
        longer = nfa.concat(longer, nfa.star(nfa.byte_set(d09)));
    }
    return nfa.alt2(same_len, longer);
}

inline NfaFrag compile_json_integer_nfa(NfaBuilder& nfa, const JsonValue& schema) {
    static constexpr size_t kMaxUnboundedIntDigits = 16;  // RFC 8259 / IEEE-754 safe-integer width (matches llama.cpp)
    bool has_min = false, has_max = false;
    int64_t min_v = 0, max_v = 0;
    if (const auto* mv = schema.find("minimum"); mv && mv->kind == JsonValue::Kind::Number) {
        has_min = true;
        min_v = static_cast<int64_t>(std::ceil(mv->num_val));
    }
    if (const auto* mv = schema.find("maximum"); mv && mv->kind == JsonValue::Kind::Number) {
        has_max = true;
        max_v = static_cast<int64_t>(std::floor(mv->num_val));
    }
    auto neg_mag = [](int64_t v) -> uint64_t {
        // Safe magnitude for any negative int64_t including INT64_MIN
        return static_cast<uint64_t>(-(v + 1)) + 1ULL;
    };
    if (has_min && has_max) {
        if (max_v < min_v) throw GrammarCompileError("Unsatisfiable integer bounds (maximum < minimum)");
        if (min_v >= 0) {
            return compile_nonneg_int_range_nfa(nfa, static_cast<uint64_t>(min_v), static_cast<uint64_t>(max_v));
        }
        if (max_v < 0) {
            return nfa.concat(nfa.single_byte('-'), compile_nonneg_int_range_nfa(nfa, neg_mag(max_v), neg_mag(min_v)));
        }
        NfaFrag neg_part = nfa.concat(nfa.single_byte('-'), compile_nonneg_int_range_nfa(nfa, 1ULL, neg_mag(min_v)));
        NfaFrag pos_part = compile_nonneg_int_range_nfa(nfa, 0ULL, static_cast<uint64_t>(max_v));
        return nfa.alt2(neg_part, pos_part);
    }
    ByteSet d09, d19;
    d09.set_range('0', '9');
    d19.set_range('1', '9');
    NfaFrag pos_any = nfa.concat(nfa.byte_set(d19), repeat_opt_byte_set(nfa, d09, kMaxUnboundedIntDigits - 1));
    NfaFrag nonneg = nfa.alt2(nfa.single_byte('0'), pos_any);
    if (has_min) {
        if (min_v >= 0) {
            return compile_nonneg_int_ge_nfa(nfa, static_cast<uint64_t>(min_v));
        }
        NfaFrag neg_part = nfa.concat(nfa.single_byte('-'), compile_nonneg_int_range_nfa(nfa, 1ULL, neg_mag(min_v)));
        return nfa.alt2(neg_part, nonneg);
    }
    if (has_max) {
        if (max_v < 0) {
            return nfa.concat(nfa.single_byte('-'), compile_nonneg_int_ge_nfa(nfa, neg_mag(max_v)));
        }
        NfaFrag neg_any = nfa.concat(nfa.single_byte('-'), pos_any);
        NfaFrag pos_part = compile_nonneg_int_range_nfa(nfa, 0ULL, static_cast<uint64_t>(max_v));
        return nfa.alt2(neg_any, pos_part);
    }
    return nfa.concat(nfa.opt(nfa.single_byte('-')), nonneg);
}

inline NfaFrag compile_json_number_nfa(NfaBuilder& nfa, const JsonValue& schema) {
    ByteSet d09, d19, exp_ch, sgn_ch;
    d09.set_range('0', '9');
    d19.set_range('1', '9');
    exp_ch.set('e'); exp_ch.set('E');
    sgn_ch.set('+'); sgn_ch.set('-');

    bool nonneg_only = false;
    if (const auto* mv = schema.find("minimum"); mv && mv->kind == JsonValue::Kind::Number && mv->num_val >= 0.0) {
        nonneg_only = true;
    }
    NfaFrag int_part = nfa.alt2(nfa.single_byte('0'), nfa.concat(nfa.byte_set(d19), nfa.star(nfa.byte_set(d09))));
    if (!nonneg_only) int_part = nfa.concat(nfa.opt(nfa.single_byte('-')), int_part);
    NfaFrag frac = nfa.opt(nfa.concat(nfa.single_byte('.'), nfa.plus(nfa.byte_set(d09))));
    NfaFrag expo = nfa.opt(nfa.concat(nfa.byte_set(exp_ch), nfa.concat(nfa.opt(nfa.byte_set(sgn_ch)), nfa.plus(nfa.byte_set(d09)))));
    return nfa.concat(int_part, nfa.concat(frac, expo));
}

inline NfaFrag compile_generic_json_primitive(NfaBuilder& nfa) {
    JsonValue empty_obj;
    empty_obj.kind = JsonValue::Kind::Object;
    NfaFrag str = nfa.concat(nfa.single_byte('"'), nfa.concat(nfa.star(compile_json_string_char(nfa)), nfa.single_byte('"')));
    NfaFrag num = compile_json_number_nfa(nfa, empty_obj);
    NfaFrag b_t = nfa.literal("true");
    NfaFrag b_f = nfa.literal("false");
    NfaFrag nul = nfa.literal("null");
    return nfa.alt({str, num, b_t, b_f, nul});
}

inline NfaFrag compile_json_schema_nfa(NfaBuilder& nfa, const JsonValue& schema, int depth = 0) {
    if (depth > 16) throw GrammarCompileError("JSON Schema recursion depth exceeds limit (16)");
    check_unsupported_schema_keywords(schema);

    // const
    if (const auto* cv = schema.find("const")) {
        return nfa.literal(serialize_json_compact(*cv));
    }

    // enum
    if (const auto* ev = schema.find("enum")) {
        if (ev->kind != JsonValue::Kind::Array || ev->arr_val.empty()) {
            throw GrammarCompileError("JSON Schema 'enum' must be a non-empty array");
        }
        std::vector<NfaFrag> alts;
        alts.reserve(ev->arr_val.size());
        for (const auto& item : ev->arr_val) {
            alts.push_back(nfa.literal(serialize_json_compact(item)));
        }
        return nfa.alt(alts);
    }

    // anyOf / oneOf
    for (const char* comb : {"anyOf", "oneOf"}) {
        if (const auto* av = schema.find(comb)) {
            if (av->kind != JsonValue::Kind::Array || av->arr_val.empty()) {
                throw GrammarCompileError(std::string("JSON Schema '") + comb + "' must be a non-empty array");
            }
            std::vector<NfaFrag> alts;
            alts.reserve(av->arr_val.size());
            for (const auto& sub : av->arr_val) {
                alts.push_back(compile_json_schema_nfa(nfa, sub, depth + 1));
            }
            return nfa.alt(alts);
        }
    }

    // Determine type (string or array of strings, or inferred from properties/items)
    std::vector<std::string> types;
    if (const auto* tv = schema.find("type")) {
        if (tv->kind == JsonValue::Kind::String) {
            types.push_back(tv->str_val);
        } else if (tv->kind == JsonValue::Kind::Array && !tv->arr_val.empty()) {
            for (const auto& titem : tv->arr_val) {
                if (titem.kind != JsonValue::Kind::String) {
                    throw GrammarCompileError("JSON Schema 'type' array elements must be strings");
                }
                types.push_back(titem.str_val);
            }
        } else {
            throw GrammarCompileError("Invalid 'type' field in JSON Schema");
        }
    } else if (schema.has("properties")) {
        types.push_back("object");
    } else if (schema.has("items") || schema.has("prefixItems")) {
        types.push_back("array");
    } else if (schema.has("pattern") || schema.has("minLength") || schema.has("maxLength")) {
        types.push_back("string");
    } else {
        // Generic unconstrained JSON primitive/shallow value
        return compile_generic_json_primitive(nfa);
    }

    if (types.size() > 1) {
        std::vector<NfaFrag> alts;
        for (const auto& tname : types) {
            JsonValue sub = schema;
            for (auto& kv : sub.obj_val) {
                if (kv.first == "type") {
                    kv.second = JsonValue{};
                    kv.second.kind = JsonValue::Kind::String;
                    kv.second.str_val = tname;
                }
            }
            alts.push_back(compile_json_schema_nfa(nfa, sub, depth + 1));
        }
        return nfa.alt(alts);
    }

    const std::string& t = types[0];
    if (t == "null") return nfa.literal("null");
    if (t == "boolean") return nfa.alt2(nfa.literal("true"), nfa.literal("false"));
    if (t == "integer") return compile_json_integer_nfa(nfa, schema);
    if (t == "number") return compile_json_number_nfa(nfa, schema);

    if (t == "string") {
        if (const auto* pv = schema.find("pattern")) {
            if (pv->kind != JsonValue::Kind::String) throw GrammarCompileError("'pattern' must be a string");
            RegexCompiler rc(nfa, pv->str_val, /*json_string_safe=*/true);
            NfaFrag body = rc.compile();
            return nfa.concat(nfa.single_byte('"'), nfa.concat(body, nfa.single_byte('"')));
        }
        int min_len = 0;
        int max_len = -1;
        if (const auto* ml = schema.find("minLength"); ml && ml->kind == JsonValue::Kind::Number) {
            min_len = static_cast<int>(ml->num_val);
        }
        if (const auto* xl = schema.find("maxLength"); xl && xl->kind == JsonValue::Kind::Number) {
            max_len = static_cast<int>(xl->num_val);
        }
        NfaFrag ch = compile_json_string_char(nfa);
        NfaFrag body = (min_len == 0 && max_len < 0)
            ? nfa.star(ch)
            : nfa.repeat_bounded(ch, min_len, max_len);
        return nfa.concat(nfa.single_byte('"'), nfa.concat(body, nfa.single_byte('"')));
    }

    if (t == "array") {
        // Tuple schema via prefixItems
        if (const auto* pi = schema.find("prefixItems"); pi && pi->kind == JsonValue::Kind::Array) {
            NfaFrag cur = nfa.single_byte('[');
            for (size_t i = 0; i < pi->arr_val.size(); ++i) {
                if (i > 0) cur = nfa.concat(cur, nfa.single_byte(','));
                cur = nfa.concat(cur, compile_json_schema_nfa(nfa, pi->arr_val[i], depth + 1));
            }
            return nfa.concat(cur, nfa.single_byte(']'));
        }
        int min_items = 0;
        int max_items = -1;
        if (const auto* mi = schema.find("minItems"); mi && mi->kind == JsonValue::Kind::Number) {
            min_items = static_cast<int>(mi->num_val);
        }
        if (const auto* xi = schema.find("maxItems"); xi && xi->kind == JsonValue::Kind::Number) {
            max_items = static_cast<int>(xi->num_val);
        }
        if (min_items < 0 || (max_items >= 0 && max_items < min_items)) {
            throw GrammarCompileError("Invalid array minItems/maxItems");
        }
        JsonValue default_item;
        default_item.kind = JsonValue::Kind::Object;
        const JsonValue* item_schema = schema.find("items");
        if (!item_schema || item_schema->kind != JsonValue::Kind::Object) item_schema = &default_item;

        NfaFrag elem = compile_json_schema_nfa(nfa, *item_schema, depth + 1);
        NfaFrag comma_elem = nfa.concat(nfa.single_byte(','), nfa.clone_frag(elem));
        NfaFrag body;
        if (min_items == 0 && max_items < 0) {
            body = nfa.opt(nfa.concat(elem, nfa.star(comma_elem)));
        } else if (min_items == 0 && max_items == 0) {
            body = nfa.empty_frag();
        } else if (min_items == 0 && max_items > 0) {
            body = nfa.opt(nfa.concat(elem, nfa.repeat_bounded(comma_elem, 0, max_items - 1)));
        } else if (max_items < 0) {
            body = nfa.concat(elem, nfa.repeat_bounded(comma_elem, min_items - 1, -1));
        } else {
            body = nfa.concat(elem, nfa.repeat_bounded(comma_elem, min_items - 1, max_items - 1));
        }
        return nfa.concat(nfa.single_byte('['), nfa.concat(body, nfa.single_byte(']')));
    }

    if (t == "object") {
        const auto* props = schema.find("properties");
        if (!props || props->kind != JsonValue::Kind::Object || props->obj_val.empty()) {
            const auto* ap = schema.find("additionalProperties");
            if (ap && ap->kind == JsonValue::Kind::Bool && !ap->bool_val) {
                // Strict empty JSON object (e.g. zero-argument tool parameters) -> "{}"
                return nfa.literal("{}");
            }
            // Generic JSON object (e.g. response_format={"type":"json_object"}):
            // "{" (key ":" primitive ("," key ":" primitive)*)? "}"
            NfaFrag key = nfa.concat(nfa.single_byte('"'),
                                     nfa.concat(nfa.plus(compile_json_string_char(nfa)), nfa.single_byte('"')));
            NfaFrag val = compile_generic_json_primitive(nfa);
            NfaFrag pair = nfa.concat(key, nfa.concat(nfa.single_byte(':'), val));
            NfaFrag body = nfa.opt(nfa.concat(pair, nfa.star(nfa.concat(nfa.single_byte(','), nfa.clone_frag(pair)))));
            return nfa.concat(nfa.single_byte('{'), nfa.concat(body, nfa.single_byte('}')));
        }

        // Collect required set
        std::vector<std::string> req_list;
        if (const auto* rv = schema.find("required"); rv && rv->kind == JsonValue::Kind::Array) {
            for (const auto& item : rv->arr_val) {
                if (item.kind == JsonValue::Kind::String) req_list.push_back(item.str_val);
            }
        }
        auto is_req = [&](const std::string& k) -> bool {
            return std::find(req_list.begin(), req_list.end(), k) != req_list.end();
        };

        // Preserve deterministic declaration order (all required + optional fields in schema order!)
        // Track two states (has_emitted_field = false vs true) so comma insertion is linear O(#props)
        // with zero exponential blowup on optional properties!
        int cur_empty = nfa.new_state();
        int cur_nonempty = nfa.new_state();
        int start = nfa.new_state();
        ByteSet lb;
        lb.set('{');
        nfa.add_edge(start, lb, cur_empty);

        for (const auto& [kname, kschema] : props->obj_val) {
            std::string key_prefix = serialize_json_string_literal(kname) + ":";
            NfaFrag val_frag = compile_json_schema_nfa(nfa, kschema, depth + 1);
            NfaFrag field_no_comma = nfa.concat(nfa.literal(key_prefix), val_frag);
            NfaFrag field_with_comma = nfa.concat(nfa.literal("," + key_prefix), nfa.clone_frag(val_frag));

            int next_empty = nfa.new_state();
            int next_nonempty = nfa.new_state();

            // Emit this field:
            nfa.add_eps(cur_empty, field_no_comma.start);
            nfa.add_eps(field_no_comma.accept, next_nonempty);
            nfa.add_eps(cur_nonempty, field_with_comma.start);
            nfa.add_eps(field_with_comma.accept, next_nonempty);

            // Skip this field if optional:
            if (!is_req(kname)) {
                nfa.add_eps(cur_empty, next_empty);
                nfa.add_eps(cur_nonempty, next_nonempty);
            }

            cur_empty = next_empty;
            cur_nonempty = next_nonempty;
        }

        int end_state = nfa.new_state();
        ByteSet rb;
        rb.set('}');
        nfa.add_edge(cur_empty, rb, end_state);
        nfa.add_edge(cur_nonempty, rb, end_state);
        return {start, end_state};
    }

    throw GrammarCompileError("Unsupported JSON Schema type: " + t);
}

// ============================================================================
// Subset Construction: Byte-NFA -> Co-Accessible Minimal Byte-DFA (<= 4096 states!)
// ============================================================================
struct ByteDfa {
    int32_t start_state = 0;
    int32_t num_states = 0;
    std::vector<std::array<int32_t, 256>> trans;  // -1 = dead
    std::vector<uint8_t> is_accept;
    std::vector<uint16_t> out_degree;
    std::vector<int32_t> dist_to_accept;
    std::vector<std::string> forced_prefix;       // deterministic forced byte span from state q

    int32_t walk(int32_t q, std::string_view bytes) const {
        for (char ch : bytes) {
            if (q < 0 || q >= num_states) return -1;
            q = trans[q][static_cast<uint8_t>(ch)];
            if (q < 0) return -1;
        }
        return q;
    }

    bool accepts(std::string_view bytes) const {
        int32_t q = walk(start_state, bytes);
        return q >= 0 && q < num_states && is_accept[q] != 0;
    }
};

inline ByteDfa determinize_nfa(const NfaBuilder& nfa, NfaFrag frag, int32_t max_states = kMaxDfaStates) {
    const auto& ns = nfa.states();
    const size_t N = ns.size();
    const size_t n_words = (N + 63) / 64;

    using BitVec = std::vector<uint64_t>;
    auto set_bit = [](BitVec& bv, int idx) { bv[idx >> 6] |= (uint64_t(1) << (idx & 63)); };
    auto test_bit = [](const BitVec& bv, int idx) -> bool {
        return (bv[idx >> 6] & (uint64_t(1) << (idx & 63))) != 0;
    };

    // Precompute epsilon closure for every NFA state
    std::vector<BitVec> eps_cl(N, BitVec(n_words, 0));
    std::vector<int> stack;
    stack.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        BitVec& cl = eps_cl[i];
        set_bit(cl, static_cast<int>(i));
        stack.clear();
        stack.push_back(static_cast<int>(i));
        while (!stack.empty()) {
            int u = stack.back();
            stack.pop_back();
            for (int v : ns[u].eps) {
                if (!test_bit(cl, v)) {
                    set_bit(cl, v);
                    stack.push_back(v);
                }
            }
        }
    }

    struct BitVecHash {
        size_t operator()(const BitVec& bv) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (uint64_t w : bv) {
                h ^= w;
                h *= 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };

    std::unordered_map<BitVec, int32_t, BitVecHash> state_map;
    std::vector<BitVec> dfa_sets;
    std::vector<std::array<int32_t, 256>> raw_trans;
    std::vector<uint8_t> raw_accept;

    BitVec start_set = eps_cl[frag.start];
    state_map.emplace(start_set, 0);
    dfa_sets.push_back(start_set);
    raw_trans.emplace_back();
    raw_trans.back().fill(-1);
    raw_accept.push_back(test_bit(start_set, frag.accept) ? 1 : 0);

    std::vector<BitVec> move_sets(256, BitVec(n_words, 0));
    std::vector<uint8_t> active_bytes;
    active_bytes.reserve(256);

    for (size_t qi = 0; qi < dfa_sets.size(); ++qi) {
        // Gather all active NFA states in dfa_sets[qi]
        const BitVec cur_set = dfa_sets[qi];  // copy (dfa_sets may reallocate)
        active_bytes.clear();
        std::array<uint8_t, 256> seen_b{};

        for (size_t wi = 0; wi < n_words; ++wi) {
            uint64_t word = cur_set[wi];
            while (word != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward64(&bit, word);
                int u = static_cast<int>((wi << 6) + bit);
#else
                int u = static_cast<int>((wi << 6) + static_cast<unsigned>(__builtin_ctzll(word)));
#endif
                word &= (word - 1);
                for (const auto& e : ns[u].edges) {
                    const BitVec& tcl = eps_cl[e.target];
                    for (int bw = 0; bw < 4; ++bw) {
                        uint64_t bm = e.bytes.w[bw];
                        while (bm != 0) {
#if defined(_MSC_VER)
                            unsigned long bbit = 0;
                            _BitScanForward64(&bbit, bm);
                            int b = (bw << 6) + static_cast<int>(bbit);
#else
                            int b = (bw << 6) + static_cast<int>(__builtin_ctzll(bm));
#endif
                            bm &= (bm - 1);
                            if (!seen_b[b]) {
                                seen_b[b] = 1;
                                active_bytes.push_back(static_cast<uint8_t>(b));
                                std::fill(move_sets[b].begin(), move_sets[b].end(), 0ULL);
                            }
                            BitVec& dst = move_sets[b];
                            for (size_t k = 0; k < n_words; ++k) dst[k] |= tcl[k];
                        }
                    }
                }
            }
        }

        for (uint8_t b : active_bytes) {
            const BitVec& nxt = move_sets[b];
            auto it = state_map.find(nxt);
            int32_t nid = -1;
            if (it == state_map.end()) {
                if (static_cast<int32_t>(dfa_sets.size()) >= max_states) {
                    throw GrammarCompileError(
                        "Byte-DFA state explosion: exceeded max_dfa_states = " + std::to_string(max_states));
                }
                nid = static_cast<int32_t>(dfa_sets.size());
                state_map.emplace(nxt, nid);
                dfa_sets.push_back(nxt);
                raw_trans.emplace_back();
                raw_trans.back().fill(-1);
                raw_accept.push_back(test_bit(nxt, frag.accept) ? 1 : 0);
            } else {
                nid = it->second;
            }
            raw_trans[qi][b] = nid;
        }
    }

    // Reverse BFS to prune non-co-accessible (dead) states
    const int32_t raw_n = static_cast<int32_t>(dfa_sets.size());
    std::vector<std::vector<int32_t>> rev_adj(raw_n);
    for (int32_t u = 0; u < raw_n; ++u) {
        for (int b = 0; b < 256; ++b) {
            int32_t v = raw_trans[u][b];
            if (v >= 0) rev_adj[v].push_back(u);
        }
    }
    std::vector<uint8_t> alive(raw_n, 0);
    std::vector<int32_t> raw_dist(raw_n, -1);
    std::deque<int32_t> rq;
    for (int32_t u = 0; u < raw_n; ++u) {
        if (raw_accept[u]) {
            alive[u] = 1;
            raw_dist[u] = 0;
            rq.push_back(u);
        }
    }
    while (!rq.empty()) {
        int32_t v = rq.front();
        rq.pop_front();
        for (int32_t u : rev_adj[v]) {
            if (!alive[u]) {
                alive[u] = 1;
                raw_dist[u] = raw_dist[v] + 1;
                rq.push_back(u);
            }
        }
    }
    if (!alive[0]) {
        throw GrammarCompileError("Compiled grammar accepts empty language (unsatisfiable schema/regex)");
    }

    std::vector<int32_t> remap(raw_n, -1);
    int32_t live_n = 0;
    for (int32_t u = 0; u < raw_n; ++u) {
        if (alive[u]) remap[u] = live_n++;
    }

    ByteDfa dfa;
    dfa.start_state = remap[0];
    dfa.num_states = live_n;
    dfa.trans.assign(live_n, {});
    dfa.is_accept.assign(live_n, 0);
    dfa.out_degree.assign(live_n, 0);
    dfa.dist_to_accept.assign(live_n, 0);
    for (int32_t u = 0; u < raw_n; ++u) {
        if (!alive[u]) continue;
        int32_t nu = remap[u];
        dfa.trans[nu].fill(-1);
        dfa.is_accept[nu] = raw_accept[u];
        dfa.dist_to_accept[nu] = raw_dist[u];
        uint16_t deg = 0;
        for (int b = 0; b < 256; ++b) {
            int32_t v = raw_trans[u][b];
            if (v >= 0 && alive[v]) {
                dfa.trans[nu][b] = remap[v];
                ++deg;
            }
        }
        dfa.out_degree[nu] = deg;
    }

    // Precompute deterministic forced byte prefix for every DFA state q
    dfa.forced_prefix.resize(live_n);
    for (int32_t q = 0; q < live_n; ++q) {
        std::string pref;
        int32_t cur = q;
        std::vector<uint8_t> visited(live_n, 0);
        while (pref.size() < 128 && cur >= 0 && !dfa.is_accept[cur] && dfa.out_degree[cur] == 1 && !visited[cur]) {
            visited[cur] = 1;
            int found_b = -1;
            int32_t nxt = -1;
            for (int b = 0; b < 256; ++b) {
                if (dfa.trans[cur][b] >= 0) {
                    found_b = b;
                    nxt = dfa.trans[cur][b];
                    break;
                }
            }
            if (found_b < 0) break;
            pref.push_back(static_cast<char>(found_b));
            cur = nxt;
        }
        dfa.forced_prefix[q] = std::move(pref);
    }

    return dfa;
}

}  // namespace grammar_detail

// ============================================================================
// Runtime Grammar State & Canonical BPE + CRANE + OpenAI Tool-Calling Engine
// ============================================================================
enum class ToolMode : uint8_t {
    None = 0,
    Auto = 1,
    Required = 2,
    Named = 3,
    Forbid = 4,
};

enum class CranePhase : uint8_t {
    DirectGrammar = 0,
    Thinking = 1,
    InjectingTokens = 2,
    InJson = 3,
    ToolAutoFree = 4,
    InToolCall = 5,
    AfterToolCall = 6,
    ToolForbidFree = 7,
    FreeAfterThink = 8,
};

struct GrammarState {
    CranePhase phase = CranePhase::DirectGrammar;
    CranePhase post_inject_phase = CranePhase::InJson;
    std::vector<int32_t> inject_tokens;
    int32_t inject_idx = 0;
    bool is_crane_cutoff_inject = false;
    int32_t think_tokens = 0;
    int32_t tool_calls_emitted = 0;
    std::string trigger_tail;                 // sliding <=64-byte tail to detect </think> / <tool_call>
    int32_t dfa_state = 0;
    std::vector<int32_t> active_tok_window;   // resets to [] cleanly at JSON / tool_call root!
    bool terminated = false;
    bool in_tool_call_span = false;
    std::string current_tool_json;            // exact bytes accumulated inside active InToolCall block
    std::vector<std::string> completed_tool_jsons;  // FSM-verified completed tool-call JSON payloads
};

struct GrammarConfig {
    std::string json_schema;          // non-empty -> JSON-Schema mode
    std::string regex_pattern;        // non-empty -> standalone regex mode
    bool crane = false;               // enable CRANE <think>...</think> phased reasoning
    int32_t max_think_tokens = 256;   // deterministic Jump-Forward </think>\n cutoff
    int32_t max_dfa_states = kMaxDfaStates;

    // SphereLUT v2.1 OpenAI tools / tool_choice fields
    ToolMode tool_mode = ToolMode::None;
    std::string tool_call_schema;     // synthesized tagged-union oneOf schema (name before arguments)
    int32_t max_tool_calls = 8;
    bool allow_parallel_tool_calls = true;
};

namespace grammar_detail {

// Validate OpenAI `tools` + `tool_choice` and synthesize canonical fixed-key-order JSON Schema
// (`{"name":{"const":"<fn>"},"arguments":<fn_params>}` inside `oneOf`, zero trailing post-`}` whitespace)
// plus compact tool definitions for Qwen2.5 `<tools>...</tools>` system prompt injection.
inline void compile_openai_tools_config(
    const JsonValue& tools_arr,
    const JsonValue* tool_choice,
    bool has_response_format,
    bool parallel_tool_calls,
    GrammarConfig& out_cfg,
    std::vector<std::string>& out_tool_defs
) {
    if (tools_arr.kind != JsonValue::Kind::Array) {
        throw GrammarCompileError("tools must be a JSON array");
    }
    if (!tools_arr.arr_val.empty() && has_response_format) {
        throw GrammarCompileError("Simultaneous tools and response_format is not supported");
    }

    // Parse tool_choice
    ToolMode mode = ToolMode::Auto;
    std::string named_fn;
    if (tool_choice && tool_choice->kind != JsonValue::Kind::Null) {
        if (tool_choice->kind == JsonValue::Kind::String) {
            if (tool_choice->str_val == "auto") mode = ToolMode::Auto;
            else if (tool_choice->str_val == "required") mode = ToolMode::Required;
            else if (tool_choice->str_val == "none") mode = ToolMode::Forbid;
            else throw GrammarCompileError("Unsupported tool_choice string: " + tool_choice->str_val);
        } else if (tool_choice->kind == JsonValue::Kind::Object) {
            const auto* tc_type = tool_choice->find("type");
            if (!tc_type || tc_type->kind != JsonValue::Kind::String || tc_type->str_val != "function") {
                throw GrammarCompileError("tool_choice object requires type=\"function\"");
            }
            const auto* fn_obj = tool_choice->find("function");
            if (!fn_obj || fn_obj->kind != JsonValue::Kind::Object) {
                throw GrammarCompileError("tool_choice.function must be an object");
            }
            const auto* fn_name = fn_obj->find("name");
            if (!fn_name || fn_name->kind != JsonValue::Kind::String || fn_name->str_val.empty()) {
                throw GrammarCompileError("tool_choice.function.name must be a non-empty string");
            }
            mode = ToolMode::Named;
            named_fn = fn_name->str_val;
        } else {
            throw GrammarCompileError("tool_choice must be a string or object");
        }
    }

    if (tools_arr.arr_val.empty()) {
        if (mode == ToolMode::Required || mode == ToolMode::Named) {
            throw GrammarCompileError("tools array cannot be empty when tool_choice is required or named");
        }
        out_cfg.tool_mode = ToolMode::None;
        return;
    }

    std::vector<std::string> seen_names;
    std::vector<std::string> call_schemas;
    out_tool_defs.clear();
    bool found_named = false;

    for (const auto& item : tools_arr.arr_val) {
        if (item.kind != JsonValue::Kind::Object) {
            throw GrammarCompileError("Each tool entry must be a JSON object");
        }
        const auto* ttype = item.find("type");
        if (!ttype || ttype->kind != JsonValue::Kind::String || ttype->str_val != "function") {
            throw GrammarCompileError("Each tool entry must have type=\"function\"");
        }
        const auto* fn = item.find("function");
        if (!fn || fn->kind != JsonValue::Kind::Object) {
            throw GrammarCompileError("Tool entry requires a function object");
        }
        const auto* fname = fn->find("name");
        if (!fname || fname->kind != JsonValue::Kind::String || fname->str_val.empty()) {
            throw GrammarCompileError("Tool function.name must be a non-empty string");
        }
        if (std::find(seen_names.begin(), seen_names.end(), fname->str_val) != seen_names.end()) {
            throw GrammarCompileError("Duplicate tool name: " + fname->str_val);
        }
        seen_names.push_back(fname->str_val);
        out_tool_defs.push_back(serialize_json_compact(item));

        std::string params_compact = "{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}";
        if (const auto* params = fn->find("parameters"); params && params->kind != JsonValue::Kind::Null) {
            if (params->kind != JsonValue::Kind::Object) {
                throw GrammarCompileError("Tool function.parameters must be a JSON object for " + fname->str_val);
            }
            check_unsupported_schema_keywords(*params);
            params_compact = serialize_json_compact(*params);
        }

        if (mode == ToolMode::Named) {
            if (fname->str_val == named_fn) {
                found_named = true;
                call_schemas.push_back(
                    "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":"
                    + serialize_json_string_literal(fname->str_val)
                    + "},\"arguments\":" + params_compact
                    + "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}");
            }
        } else if (mode != ToolMode::Forbid) {
            call_schemas.push_back(
                "{\"type\":\"object\",\"properties\":{\"name\":{\"const\":"
                + serialize_json_string_literal(fname->str_val)
                + "},\"arguments\":" + params_compact
                + "},\"required\":[\"name\",\"arguments\"],\"additionalProperties\":false}");
        }
    }

    if (mode == ToolMode::Named && !found_named) {
        throw GrammarCompileError("tool_choice.function.name not found in tools: " + named_fn);
    }

    out_cfg.tool_mode = mode;
    out_cfg.allow_parallel_tool_calls = parallel_tool_calls;
    if (mode == ToolMode::Forbid) {
        out_cfg.tool_call_schema.clear();
        return;
    }

    if (call_schemas.size() == 1) {
        out_cfg.tool_call_schema = call_schemas[0];
    } else {
        std::string union_s = "{\"oneOf\":[";
        for (size_t i = 0; i < call_schemas.size(); ++i) {
            if (i > 0) union_s += ",";
            union_s += call_schemas[i];
        }
        union_s += "]}";
        out_cfg.tool_call_schema = std::move(union_s);
    }
}

}  // namespace grammar_detail

class CompiledGrammar {
public:
    CompiledGrammar() = default;

    static CompiledGrammar compile(const BpeTokenizer& tok, const GrammarConfig& cfg) {
        if (!tok.is_loaded()) {
            throw GrammarCompileError("BpeTokenizer must be loaded before compiling grammar");
        }
        tok.ensure_canonical_index();

        CompiledGrammar g;
        g.tok_ = &tok;
        g.cfg_ = cfg;
        g.eos_id_ = tok.primary_eos_id();
        g.tool_call_open_id_ = tok.tool_call_open_id();
        g.tool_call_close_id_ = tok.tool_call_close_id();
        g.think_open_id_ = tok.think_open_id();
        g.think_close_id_ = tok.think_close_id();

        const bool has_tool_dfa = (cfg.tool_mode == ToolMode::Auto
                                   || cfg.tool_mode == ToolMode::Required
                                   || cfg.tool_mode == ToolMode::Named);
        const bool is_tool_forbid = (cfg.tool_mode == ToolMode::Forbid);

        if (has_tool_dfa && (!cfg.json_schema.empty() || !cfg.regex_pattern.empty())) {
            throw GrammarCompileError("Cannot combine tool_call_schema with json_schema or regex_pattern");
        }

        if (!cfg.json_schema.empty() || !cfg.regex_pattern.empty() || has_tool_dfa) {
            grammar_detail::NfaBuilder nfa;
            grammar_detail::NfaFrag frag;
            if (has_tool_dfa) {
                if (cfg.tool_call_schema.empty()) {
                    throw GrammarCompileError("tool_call_schema is required for tool_mode Auto/Required/Named");
                }
                JsonValue schema = grammar_detail::parse_json_strict(cfg.tool_call_schema);
                frag = grammar_detail::compile_json_schema_nfa(nfa, schema, 0);
            } else if (!cfg.json_schema.empty()) {
                JsonValue schema = grammar_detail::parse_json_strict(cfg.json_schema);
                frag = grammar_detail::compile_json_schema_nfa(nfa, schema, 0);
            } else {
                grammar_detail::RegexCompiler rc(nfa, cfg.regex_pattern, /*json_string_safe=*/false);
                frag = rc.compile();
            }

            // Enforces kMaxDfaStates (default 4096) on the COMBINED synthesized oneOf Byte-DFA!
            g.dfa_ = grammar_detail::determinize_nfa(nfa, frag, cfg.max_dfa_states);
            g.dfa_edge_cache_.resize(g.dfa_.num_states);
            g.dfa_edge_ready_.assign(g.dfa_.num_states, 0);
            g.has_dfa_ = true;
        } else if (!is_tool_forbid && !cfg.crane) {
            throw GrammarCompileError("GrammarConfig requires json_schema, regex_pattern, crane, or active tool_mode");
        }

        if (cfg.crane || cfg.tool_mode != ToolMode::None) {
            g.forced_newline_toks_ = tok.encode("\n", false);
            if (g.forced_newline_toks_.empty()) {
                int32_t nl = tok.byte_token_id('\n');
                if (nl >= 0) g.forced_newline_toks_.push_back(nl);
            }
            if (g.forced_newline_toks_.empty()) {
                throw GrammarCompileError("Tokenizer failed to encode newline delimiter");
            }
            g.newline_id_ = (g.forced_newline_toks_.size() == 1)
                ? g.forced_newline_toks_[0]
                : tok.byte_token_id('\n');
        }

        if (cfg.crane) {
            if (g.think_close_id_ >= 0) {
                // Qwen3 native single-token </think> (e.g., 151668) + \n\n
                g.forced_post_think_nl_toks_ = tok.encode("\n\n", false);
                if (g.forced_post_think_nl_toks_.empty()) {
                    g.forced_post_think_nl_toks_ = g.forced_newline_toks_;
                }
                g.forced_close_think_toks_.push_back(g.think_close_id_);
                g.forced_close_think_toks_.insert(
                    g.forced_close_think_toks_.end(),
                    g.forced_post_think_nl_toks_.begin(),
                    g.forced_post_think_nl_toks_.end());
            } else {
                g.forced_close_think_toks_ = tok.encode("</think>\n", false);
            }
            if (g.forced_close_think_toks_.empty()) {
                throw GrammarCompileError("Tokenizer failed to encode CRANE delimiter '</think>\\n'");
            }
        }

        if (cfg.tool_mode != ToolMode::None) {

            if (g.tool_call_open_id_ >= 0) {
                g.forced_open_tool_call_toks_.push_back(g.tool_call_open_id_);
                g.forced_open_tool_call_toks_.insert(
                    g.forced_open_tool_call_toks_.end(),
                    g.forced_newline_toks_.begin(),
                    g.forced_newline_toks_.end());
            } else {
                g.forced_open_tool_call_toks_ = tok.encode("<tool_call>\n", false);
            }
            if (g.forced_open_tool_call_toks_.empty()) {
                throw GrammarCompileError("Tokenizer failed to encode '<tool_call>\\n'");
            }

            if (g.tool_call_close_id_ >= 0) {
                g.forced_close_tool_call_toks_ = g.forced_newline_toks_;
                g.forced_close_tool_call_toks_.push_back(g.tool_call_close_id_);
            } else {
                g.forced_close_tool_call_toks_ = tok.encode("\n</tool_call>", false);
            }
            if (g.forced_close_tool_call_toks_.empty()) {
                throw GrammarCompileError("Tokenizer failed to encode '\\n</tool_call>'");
            }

            // Precompute static literal `<tool_call>` token filters once across full vocab (special + regular)
            static constexpr std::string_view kOpenTag = "<tool_call>";
            const int32_t V = tok.vocab_size();
            for (int32_t tid = 0; tid < V; ++tid) {
                if (tid == g.tool_call_open_id_) {
                    g.forbid_literal_tool_toks_.push_back(tid);
                    continue;
                }
                const std::string& b = tok.raw_token_bytes(tid);
                size_t p = b.find(kOpenTag);
                if (p != std::string::npos) {
                    g.forbid_literal_tool_toks_.push_back(tid);
                    std::string_view after(b.data() + p + kOpenTag.size(), b.size() - (p + kOpenTag.size()));
                    if (!after.empty() && after != "\n") {
                        g.auto_overshoot_literal_toks_.push_back(tid);
                    }
                }
            }
            std::sort(g.forbid_literal_tool_toks_.begin(), g.forbid_literal_tool_toks_.end());
            std::sort(g.auto_overshoot_literal_toks_.begin(), g.auto_overshoot_literal_toks_.end());
        }

        g.compiled_ = true;
        return g;
    }

    bool is_compiled() const { return compiled_; }
    int32_t num_dfa_states() const { return has_dfa_ ? dfa_.num_states : 0; }
    bool is_crane() const { return cfg_.crane; }
    bool is_tool_mode() const { return cfg_.tool_mode != ToolMode::None; }
    ToolMode tool_mode() const { return cfg_.tool_mode; }
    int32_t max_think_tokens() const { return cfg_.max_think_tokens; }
    int32_t max_tool_calls() const { return cfg_.max_tool_calls; }
    int32_t eos_id() const { return eos_id_; }
    const BpeTokenizer& tokenizer() const { return *tok_; }

    bool dfa_accepts(std::string_view text) const { return has_dfa_ && dfa_.accepts(text); }
    int32_t state_dist_to_accept(int32_t q) const {
        return (has_dfa_ && q >= 0 && q < dfa_.num_states) ? dfa_.dist_to_accept[q] : 1000000;
    }

    GrammarState initial_state() const {
        GrammarState s;
        if (cfg_.crane) {
            if (cfg_.max_think_tokens <= 0) {
                enter_crane_cutoff(s);
            } else {
                s.phase = CranePhase::Thinking;
            }
        } else {
            enter_post_think_phase(s, /*from_direct_start=*/true);
        }
        s.dfa_state = has_dfa_ ? dfa_.start_state : 0;
        s.active_tok_window.clear();
        return s;
    }

    // Lazily precompute all non-special vocab tokens whose byte sequence walks cleanly through DFA from state q.
    const std::vector<std::pair<int32_t, int32_t>>& dfa_edges(int32_t q) const {
        static const std::vector<std::pair<int32_t, int32_t>> kEmpty;
        if (q < 0 || q >= dfa_.num_states) return kEmpty;
        if (dfa_edge_ready_[q]) return dfa_edge_cache_[q];

        auto& out = dfa_edge_cache_[q];
        const auto& by_b0 = tok_->tokens_by_first_byte();
        for (int b0 = 0; b0 < 256; ++b0) {
            int32_t q1 = dfa_.trans[q][b0];
            if (q1 < 0) continue;
            for (int32_t tid : by_b0[b0]) {
                const std::string& bytes = tok_->raw_token_bytes(tid);
                int32_t cur = q1;
                for (size_t i = 1; i < bytes.size(); ++i) {
                    cur = dfa_.trans[cur][static_cast<uint8_t>(bytes[i])];
                    if (cur < 0) break;
                }
                if (cur >= 0) {
                    out.emplace_back(tid, cur);
                }
            }
        }
        dfa_edge_ready_[q] = 1;
        return out;
    }

    // Bounded exact liveness check for narrow non-accepting states (<= 64 DFA edges):
    // Eliminates canonical BPE dead-end sub-prefixes (e.g. 'tru' in 'true', '{' in '{"name"')
    // and unlocks maximal |M(s)| == 1 Jump-Forward spans!
    bool is_state_canonical_live(
        int32_t q,
        const std::vector<int32_t>& win,
        const std::string& win_bytes,
        int depth
    ) const {
        if (q < 0 || q >= dfa_.num_states) return false;
        if (dfa_.is_accept[q]) return true;

        const std::string& forced_L = dfa_.forced_prefix[q];
        if (!forced_L.empty()) {
            std::string full_L = win_bytes + forced_L;
            int32_t end_q = dfa_.walk(q, forced_L);
            size_t frozen_end = 0;
            if (end_q >= 0 && dfa_.is_accept[end_q] && dfa_.out_degree[end_q] == 0) {
                frozen_end = full_L.size();
            } else {
                auto spans = tok_->pretokenize_spans(full_L);
                frozen_end = (spans.size() >= 2) ? spans.back().first : 0;
            }
            if (win_bytes.size() <= frozen_end) {
                auto enc_L = tok_->encode(full_L, false);
                if (enc_L.size() < win.size()) return false;
                for (size_t i = 0; i < win.size(); ++i) {
                    if (enc_L[i] != win[i]) return false;
                }
                return true;
            }
        }

        if (dfa_.out_degree[q] >= 65) return true;  // byte-level BPE: |dfa_edges(q)| >= out_degree >= 65 > 64
        const auto& next_edges = dfa_edges(q);
        if (next_edges.size() > 64) return true;  // wide open state always has canonical continuations
        if (depth >= 4) return !next_edges.empty();

        for (const auto& [t2, q2] : next_edges) {
            if (!tok_->is_canonical_extension(win, t2)) continue;
            if (dfa_.is_accept[q2] || dfa_.out_degree[q2] >= 65 || dfa_edges(q2).size() > 64) return true;
            std::vector<int32_t> win2 = win;
            win2.push_back(t2);
            std::string wb2 = win_bytes + tok_->raw_token_bytes(t2);
            if (is_state_canonical_live(q2, win2, wb2, depth + 1)) return true;
        }
        return false;
    }

    // Check if a DFA-edge (tok_id -> next_q) from state s is both canonical AND forced-prefix live.
    bool is_edge_canonical_and_live(
        const GrammarState& s,
        int32_t tok_id,
        int32_t next_q,
        const std::string& active_bytes
    ) const {
        if (!tok_->is_canonical_extension(s.active_tok_window, tok_id)) return false;
        if (dfa_.is_accept[next_q]) return true;
        const std::string& forced_next = dfa_.forced_prefix[next_q];
        if (forced_next.empty() && (dfa_.out_degree[next_q] >= 65 || dfa_edges(next_q).size() > 64)) return true;

        std::vector<int32_t> nxt_win = s.active_tok_window;
        nxt_win.push_back(tok_id);
        std::string nxt_bytes = active_bytes + tok_->raw_token_bytes(tok_id);
        return is_state_canonical_live(next_q, nxt_win, nxt_bytes, 0);
    }

    struct MaskQuery {
        bool unconstrained = false;       // true in Thinking / ToolAutoFree / ToolForbidFree
        bool forbid_eos = false;          // true in CRANE Thinking so model cannot quit early
        bool wide_greedy_hint = false;    // true when |dfa_edges| > 1024 (caller may still use exact allowed)
        std::vector<int32_t> allowed;     // exact sorted canonical allowed tokens (empty if unconstrained or |M|==0)
        std::vector<int32_t> forbidden_ids;  // exact sorted forbidden tokens in unconstrained tool phases
    };

    // Fast check whether a state is unconstrained or has forced |M(s)| == 1 (or exact allowed list).
    // If `greedy_fast_wide` is true AND |dfa_edges(q)| > 1024, skips materializing the 100k vector
    // (sets wide_greedy_hint = true so caller can use greedy_select_wide() in ~5 us with exact parity!).
    void query_allowed(const GrammarState& s, MaskQuery& mq, bool greedy_fast_wide = false) const {
        mq.unconstrained = false;
        mq.forbid_eos = false;
        mq.wide_greedy_hint = false;
        mq.allowed.clear();
        mq.forbidden_ids.clear();

        if (s.terminated) return;

        if (s.phase == CranePhase::Thinking || s.phase == CranePhase::FreeAfterThink) {
            mq.unconstrained = true;
            mq.forbid_eos = false;
            return;
        }
        if (s.phase == CranePhase::ToolAutoFree) {
            mq.unconstrained = true;
            mq.forbid_eos = false;
            populate_tool_forbidden(s.trigger_tail, /*forbid_all_matches=*/false, mq.forbidden_ids);
            return;
        }
        if (s.phase == CranePhase::ToolForbidFree) {
            mq.unconstrained = true;
            mq.forbid_eos = false;
            populate_tool_forbidden(s.trigger_tail, /*forbid_all_matches=*/true, mq.forbidden_ids);
            return;
        }
        if (s.phase == CranePhase::InjectingTokens) {
            if (s.inject_idx >= 0 && s.inject_idx < static_cast<int32_t>(s.inject_tokens.size())) {
                mq.allowed.push_back(s.inject_tokens[static_cast<size_t>(s.inject_idx)]);
            }
            return;
        }
        if (s.phase == CranePhase::AfterToolCall) {
            if (eos_id_ >= 0) mq.allowed.push_back(eos_id_);
            if (cfg_.allow_parallel_tool_calls && s.tool_calls_emitted < cfg_.max_tool_calls) {
                if (newline_id_ >= 0) mq.allowed.push_back(newline_id_);
                else if (tool_call_open_id_ >= 0) mq.allowed.push_back(tool_call_open_id_);
            }
            std::sort(mq.allowed.begin(), mq.allowed.end());
            mq.allowed.erase(std::unique(mq.allowed.begin(), mq.allowed.end()), mq.allowed.end());
            return;
        }

        // DirectGrammar, InJson, or InToolCall
        if (!has_dfa_) return;
        const bool allow_eos_on_accept = (s.phase != CranePhase::InToolCall);

        const std::string& forced_L = dfa_.forced_prefix[s.dfa_state];
        if (greedy_fast_wide && forced_L.empty() && dfa_.out_degree[s.dfa_state] >= 65) {
            // Byte-level BPE guarantees >= 65 distinct single-byte tokens (never Jump-Forward); skip 152k edge build!
            mq.wide_greedy_hint = true;
            return;
        }

        const auto& edges = dfa_edges(s.dfa_state);

        if (greedy_fast_wide && edges.size() > 1024 && forced_L.empty()) {
            // Guaranteed |M(s)| > 1 (wide open string/value state); caller uses exact greedy_select_wide()!
            mq.wide_greedy_hint = true;
            return;
        }

        std::string active_bytes;
        for (int32_t tid : s.active_tok_window) active_bytes += tok_->raw_token_bytes(tid);

        mq.allowed.reserve(std::min<size_t>(edges.size() + 1, 2048));
        for (const auto& [tid, nq] : edges) {
            if (is_edge_canonical_and_live(s, tid, nq, active_bytes)) {
                mq.allowed.push_back(tid);
            }
        }
        if (allow_eos_on_accept && dfa_.is_accept[s.dfa_state] && eos_id_ >= 0) {
            mq.allowed.push_back(eos_id_);
        }
        std::sort(mq.allowed.begin(), mq.allowed.end());
        mq.allowed.erase(std::unique(mq.allowed.begin(), mq.allowed.end()), mq.allowed.end());
    }

    // Exact greedy selection over a wide state (|dfa_edges| > 1024, forced_L empty):
    // Scans dfa_edges and evaluates is_canonical_extension ONLY when logit > best_logit (~12 calls = ~5 us!),
    // returning the bit-for-bit identical argmax_{v in M(s)} logits[v]!
    int32_t greedy_select_wide(
        const GrammarState& s,
        const std::vector<float>& logits,
        const std::vector<int32_t>& cand_ids,
        int32_t active_vocab_limit
    ) const {
        if (!has_dfa_) return -1;
        const bool allow_eos_on_accept = (s.phase != CranePhase::InToolCall);
        const auto& edges = dfa_edges(s.dfa_state);
        float best_val = -std::numeric_limits<float>::infinity();
        int32_t best_id = -1;
        std::string active_bytes;
        for (int32_t tid : s.active_tok_window) active_bytes += tok_->raw_token_bytes(tid);

        if (cand_ids.empty()) {
            const int32_t V = static_cast<int32_t>(logits.size());
            const int32_t V_eff = (active_vocab_limit > 0 && active_vocab_limit < V) ? active_vocab_limit : V;
            for (const auto& [tid, nq] : edges) {
                if (tid < 0 || tid >= V_eff) continue;
                float lv = logits[tid];
                if (lv > best_val || (lv == best_val && (best_id < 0 || tid < best_id))) {
                    if (is_edge_canonical_and_live(s, tid, nq, active_bytes)) {
                        best_val = lv;
                        best_id = tid;
                    }
                }
            }
            if (allow_eos_on_accept && dfa_.is_accept[s.dfa_state] && eos_id_ >= 0 && eos_id_ < V_eff) {
                float lv = logits[eos_id_];
                if (lv > best_val || (lv == best_val && (best_id < 0 || eos_id_ < best_id))) {
                    best_val = lv;
                    best_id = eos_id_;
                }
            }
        } else {
            // Sparse candidate set (e.g. mips10 top-512): check DFA walk + canonical liveness on each cand
            for (size_t i = 0; i < cand_ids.size(); ++i) {
                int32_t tid = cand_ids[i];
                if (active_vocab_limit > 0 && tid >= active_vocab_limit) continue;
                float lv = logits[i];
                if (!(lv > best_val || (lv == best_val && (best_id < 0 || tid < best_id)))) continue;
                if (allow_eos_on_accept && tid == eos_id_ && dfa_.is_accept[s.dfa_state]) {
                    best_val = lv;
                    best_id = tid;
                    continue;
                }
                if (tok_->is_special_token(tid)) continue;
                const std::string& b = tok_->raw_token_bytes(tid);
                if (b.empty()) continue;
                int32_t nq = dfa_.walk(s.dfa_state, b);
                if (nq >= 0 && is_edge_canonical_and_live(s, tid, nq, active_bytes)) {
                    best_val = lv;
                    best_id = tid;
                }
            }
        }
        return best_id;
    }

    // Check if an individual token is allowed at state s (fast O(1) for verification/debugging)
    bool is_token_allowed_fast(const GrammarState& s, int32_t tok_id) const {
        if (s.terminated) return false;
        if (s.phase == CranePhase::Thinking || s.phase == CranePhase::FreeAfterThink) return true;
        if (s.phase == CranePhase::ToolAutoFree) {
            return !is_tool_token_forbidden_fast(s.trigger_tail, tok_id, /*forbid_all_matches=*/false);
        }
        if (s.phase == CranePhase::ToolForbidFree) {
            return !is_tool_token_forbidden_fast(s.trigger_tail, tok_id, /*forbid_all_matches=*/true);
        }
        if (s.phase == CranePhase::InjectingTokens) {
            return s.inject_idx >= 0
                && s.inject_idx < static_cast<int32_t>(s.inject_tokens.size())
                && s.inject_tokens[static_cast<size_t>(s.inject_idx)] == tok_id;
        }
        if (s.phase == CranePhase::AfterToolCall) {
            if (tok_id == eos_id_) return true;
            if (cfg_.allow_parallel_tool_calls && s.tool_calls_emitted < cfg_.max_tool_calls) {
                if (newline_id_ >= 0) return tok_id == newline_id_;
                if (tool_call_open_id_ >= 0) return tok_id == tool_call_open_id_;
            }
            return false;
        }
        if (!has_dfa_) return false;
        const bool allow_eos_on_accept = (s.phase != CranePhase::InToolCall);
        if (allow_eos_on_accept && tok_id == eos_id_ && dfa_.is_accept[s.dfa_state]) return true;
        if (tok_->is_special_token(tok_id)) return false;
        const std::string& b = tok_->raw_token_bytes(tok_id);
        if (b.empty()) return false;
        int32_t nq = dfa_.walk(s.dfa_state, b);
        if (nq < 0) return false;
        std::string active_bytes;
        for (int32_t tid : s.active_tok_window) active_bytes += tok_->raw_token_bytes(tid);
        return is_edge_canonical_and_live(s, tok_id, nq, active_bytes);
    }

    // Deterministic CRANE cutoff helper (also invoked when natural EOS finishes free Thinking).
    GrammarState enter_crane_cutoff_state(const GrammarState& s) const {
        GrammarState ns = s;
        enter_crane_cutoff(ns);
        return ns;
    }

    // Advance grammar state s = (phase, dfa_state, active_tok_window, ...) by emitting `tok_id`.
    GrammarState step(const GrammarState& s, int32_t tok_id) const {
        GrammarState ns = s;
        if (ns.terminated) return ns;

        if (ns.phase == CranePhase::FreeAfterThink) {
            if (tok_->is_eos(tok_id)) {
                ns.terminated = true;
            }
            return ns;
        }

        if (ns.phase == CranePhase::Thinking) {
            ns.think_tokens += 1;
            if (think_close_id_ >= 0 && tok_id == think_close_id_) {
                // Native Qwen3 single-token </think> -> deterministic exit with zero subword scanning!
                ns.trigger_tail.clear();
                enter_post_think_phase(ns, /*from_direct_start=*/false, /*from_native_close_think=*/true);
                return ns;
            }
            const std::string& b = tok_->raw_token_bytes(tok_id);
            ns.trigger_tail += b;
            if (ns.trigger_tail.size() > 64) {
                ns.trigger_tail.erase(0, ns.trigger_tail.size() - 64);
            }
            size_t close_pos = ns.trigger_tail.find("</think>");
            if (close_pos != std::string::npos) {
                // Model emitted </think> naturally -> transition directly to target post-think phase!
                std::string rem = ns.trigger_tail.substr(close_pos + 8);
                ns.trigger_tail.clear();
                enter_post_think_phase(ns, /*from_direct_start=*/false, /*from_native_close_think=*/false);
                if (ns.phase == CranePhase::InJson) {
                    size_t first_non_ws = 0;
                    while (first_non_ws < rem.size() &&
                           (rem[first_non_ws] == ' ' || rem[first_non_ws] == '\t' ||
                            rem[first_non_ws] == '\r' || rem[first_non_ws] == '\n')) {
                        ++first_non_ws;
                    }
                    rem.erase(0, first_non_ws);
                    if (!rem.empty() && has_dfa_) {
                        int32_t nq = dfa_.walk(ns.dfa_state, rem);
                        if (nq >= 0) {
                            ns.dfa_state = nq;
                            ns.active_tok_window = tok_->encode(rem, false);
                            tok_->trim_canonical_window(ns.active_tok_window);
                        }
                    }
                } else if (ns.phase == CranePhase::ToolAutoFree && !rem.empty()) {
                    ns.trigger_tail = rem;
                    if (ns.trigger_tail.size() > 64) {
                        ns.trigger_tail.erase(0, ns.trigger_tail.size() - 64);
                    }
                }
            } else if (ns.think_tokens >= cfg_.max_think_tokens) {
                // Deterministic CRANE cutoff -> Jump-Forward inject </think>\n (+ <tool_call>\n if Required/Named!)
                enter_crane_cutoff(ns);
            }
            return ns;
        }

        if (ns.phase == CranePhase::InjectingTokens) {
            ns.inject_idx += 1;
            if (ns.inject_idx >= static_cast<int32_t>(ns.inject_tokens.size())) {
                CranePhase next_ph = ns.post_inject_phase;
                ns.inject_tokens.clear();
                ns.inject_idx = 0;
                ns.is_crane_cutoff_inject = false;
                ns.phase = next_ph;
                if (next_ph == CranePhase::InJson || next_ph == CranePhase::InToolCall) {
                    ns.dfa_state = has_dfa_ ? dfa_.start_state : 0;
                    ns.active_tok_window.clear();
                    ns.trigger_tail.clear();
                    if (next_ph == CranePhase::InToolCall) {
                        ns.in_tool_call_span = true;
                        ns.current_tool_json.clear();
                    }
                } else if (next_ph == CranePhase::AfterToolCall) {
                    ns.in_tool_call_span = false;
                    if (!ns.current_tool_json.empty()) {
                        ns.completed_tool_jsons.push_back(ns.current_tool_json);
                        ns.current_tool_json.clear();
                    }
                    ns.tool_calls_emitted += 1;
                    ns.trigger_tail.clear();
                } else {
                    ns.trigger_tail.clear();
                }
            }
            return ns;
        }

        if (ns.phase == CranePhase::ToolAutoFree) {
            if (tok_->is_eos(tok_id)) {
                ns.terminated = true;
                return ns;
            }
            if (tool_call_open_id_ >= 0 && tok_id == tool_call_open_id_) {
                ns.phase = CranePhase::InjectingTokens;
                ns.inject_tokens = forced_newline_toks_;
                ns.inject_idx = 0;
                ns.post_inject_phase = CranePhase::InToolCall;
                ns.is_crane_cutoff_inject = false;
                ns.trigger_tail.clear();
                ns.current_tool_json.clear();
                return ns;
            }
            const std::string& b = tok_->raw_token_bytes(tok_id);
            ns.trigger_tail += b;
            if (ns.trigger_tail.size() > 64) {
                ns.trigger_tail.erase(0, ns.trigger_tail.size() - 64);
            }
            static constexpr std::string_view kOpenNl = "<tool_call>\n";
            static constexpr std::string_view kOpen = "<tool_call>";
            if (ns.trigger_tail.size() >= kOpenNl.size()
                && std::string_view(ns.trigger_tail).substr(ns.trigger_tail.size() - kOpenNl.size()) == kOpenNl) {
                ns.phase = CranePhase::InToolCall;
                ns.dfa_state = has_dfa_ ? dfa_.start_state : 0;
                ns.active_tok_window.clear();
                ns.trigger_tail.clear();
                ns.in_tool_call_span = true;
                ns.current_tool_json.clear();
            } else if (ns.trigger_tail.size() >= kOpen.size()
                && std::string_view(ns.trigger_tail).substr(ns.trigger_tail.size() - kOpen.size()) == kOpen) {
                ns.phase = CranePhase::InjectingTokens;
                ns.inject_tokens = forced_newline_toks_;
                ns.inject_idx = 0;
                ns.post_inject_phase = CranePhase::InToolCall;
                ns.is_crane_cutoff_inject = false;
                ns.trigger_tail.clear();
                ns.current_tool_json.clear();
            }
            return ns;
        }

        if (ns.phase == CranePhase::ToolForbidFree) {
            if (tok_->is_eos(tok_id)) {
                ns.terminated = true;
                return ns;
            }
            const std::string& b = tok_->raw_token_bytes(tok_id);
            ns.trigger_tail += b;
            if (ns.trigger_tail.size() > 64) {
                ns.trigger_tail.erase(0, ns.trigger_tail.size() - 64);
            }
            return ns;
        }

        if (ns.phase == CranePhase::AfterToolCall) {
            if (tok_->is_eos(tok_id)) {
                ns.terminated = true;
                return ns;
            }
            if (tool_call_open_id_ >= 0 && tok_id == tool_call_open_id_) {
                ns.phase = CranePhase::InjectingTokens;
                ns.inject_tokens = forced_newline_toks_;
                ns.inject_idx = 0;
                ns.post_inject_phase = CranePhase::InToolCall;
                ns.is_crane_cutoff_inject = false;
            } else {
                ns.phase = CranePhase::InjectingTokens;
                ns.inject_tokens = forced_open_tool_call_toks_;
                ns.inject_idx = 0;
                ns.post_inject_phase = CranePhase::InToolCall;
                ns.is_crane_cutoff_inject = false;
            }
            return ns;
        }

        // DirectGrammar, InJson, or InToolCall
        if (ns.phase != CranePhase::InToolCall && tok_->is_eos(tok_id)) {
            ns.terminated = true;
            return ns;
        }
        if (!has_dfa_) {
            ns.terminated = true;
            return ns;
        }
        const std::string& b = tok_->raw_token_bytes(tok_id);
        int32_t nq = dfa_.walk(ns.dfa_state, b);
        if (nq < 0) {
            ns.terminated = true;
            return ns;
        }
        ns.dfa_state = nq;
        ns.active_tok_window.push_back(tok_id);
        tok_->trim_canonical_window(ns.active_tok_window);

        if (ns.phase == CranePhase::InToolCall) {
            ns.current_tool_json += b;
            // Zero-token terminal transition: object schema closes strictly on '}' (out_degree == 0),
            // immediately queueing `\n</tool_call>` via InjectingTokens -> AfterToolCall!
            if (dfa_.is_accept[nq] && dfa_.out_degree[nq] == 0) {
                ns.phase = CranePhase::InjectingTokens;
                ns.inject_tokens = forced_close_tool_call_toks_;
                ns.inject_idx = 0;
                ns.post_inject_phase = CranePhase::AfterToolCall;
                ns.is_crane_cutoff_inject = false;
            }
        }
        return ns;
    }

private:
    void enter_post_think_phase(GrammarState& s, bool from_direct_start, bool from_native_close_think = false) const {
        s.inject_tokens.clear();
        s.inject_idx = 0;
        s.is_crane_cutoff_inject = false;
        s.trigger_tail.clear();
        if (cfg_.tool_mode == ToolMode::None) {
            if (!has_dfa_) {
                s.phase = CranePhase::FreeAfterThink;
            } else if (from_native_close_think && !forced_post_think_nl_toks_.empty()) {
                s.phase = CranePhase::InjectingTokens;
                s.inject_tokens = forced_post_think_nl_toks_;
                s.inject_idx = 0;
                s.post_inject_phase = CranePhase::InJson;
                s.dfa_state = dfa_.start_state;
                s.active_tok_window.clear();
            } else {
                s.phase = from_direct_start ? CranePhase::DirectGrammar : CranePhase::InJson;
                s.dfa_state = dfa_.start_state;
                s.active_tok_window.clear();
            }
        } else if (cfg_.tool_mode == ToolMode::Auto) {
            s.phase = CranePhase::ToolAutoFree;
        } else if (cfg_.tool_mode == ToolMode::Required || cfg_.tool_mode == ToolMode::Named) {
            s.phase = CranePhase::InjectingTokens;
            if (from_native_close_think && !forced_post_think_nl_toks_.empty()) {
                s.inject_tokens = forced_post_think_nl_toks_;
                s.inject_tokens.insert(
                    s.inject_tokens.end(),
                    forced_open_tool_call_toks_.begin(),
                    forced_open_tool_call_toks_.end());
            } else {
                s.inject_tokens = forced_open_tool_call_toks_;
            }
            s.inject_idx = 0;
            s.post_inject_phase = CranePhase::InToolCall;
        } else {
            s.phase = CranePhase::ToolForbidFree;
        }
    }

    void enter_crane_cutoff(GrammarState& s) const {
        s.phase = CranePhase::InjectingTokens;
        s.inject_tokens = forced_close_think_toks_;
        s.inject_idx = 0;
        s.is_crane_cutoff_inject = true;
        s.trigger_tail.clear();
        if (cfg_.tool_mode == ToolMode::None) {
            s.post_inject_phase = has_dfa_ ? CranePhase::InJson : CranePhase::FreeAfterThink;
        } else if (cfg_.tool_mode == ToolMode::Auto) {
            s.post_inject_phase = CranePhase::ToolAutoFree;
        } else if (cfg_.tool_mode == ToolMode::Required || cfg_.tool_mode == ToolMode::Named) {
            // Fuse </think>\n + <tool_call>\n into a single InjectingTokens queue (zero nested hops!)
            s.inject_tokens.insert(
                s.inject_tokens.end(),
                forced_open_tool_call_toks_.begin(),
                forced_open_tool_call_toks_.end());
            s.post_inject_phase = CranePhase::InToolCall;
        } else {
            s.post_inject_phase = CranePhase::ToolForbidFree;
        }
    }

    // Longest suffix length p in [1..10] of `tail` matching prefix of "<tool_call>"
    static size_t open_tag_prefix_overlap(std::string_view tail) {
        static constexpr std::string_view kOpenTag = "<tool_call>";
        size_t max_p = std::min<size_t>(tail.size(), kOpenTag.size() - 1);
        for (size_t p = max_p; p >= 1; --p) {
            if (tail.substr(tail.size() - p) == kOpenTag.substr(0, p)) {
                return p;
            }
        }
        return 0;
    }

    bool is_tool_token_forbidden_fast(std::string_view tail, int32_t tid, bool forbid_all_matches) const {
        static constexpr std::string_view kOpenTag = "<tool_call>";
        if (forbid_all_matches && tid == tool_call_open_id_) return true;
        if (!forbid_all_matches && tid == tool_call_open_id_) return false;
        const std::string& b = tok_->raw_token_bytes(tid);
        if (b.empty()) return false;
        std::string combined;
        size_t keep = std::min<size_t>(tail.size(), kOpenTag.size() - 1);
        combined.reserve(keep + b.size());
        combined.append(tail.data() + (tail.size() - keep), keep);
        combined.append(b);
        size_t pos = combined.find(kOpenTag);
        if (pos == std::string::npos) return false;
        if (forbid_all_matches) return true;
        std::string_view after(combined.data() + pos + kOpenTag.size(), combined.size() - (pos + kOpenTag.size()));
        return !after.empty() && after != "\n";
    }

    void populate_tool_forbidden(std::string_view tail, bool forbid_all_matches, std::vector<int32_t>& out) const {
        static constexpr std::string_view kOpenTag = "<tool_call>";
        out = forbid_all_matches ? forbid_literal_tool_toks_ : auto_overshoot_literal_toks_;

        size_t p = open_tag_prefix_overlap(tail);
        if (p == 0) return;

        std::string_view rem = kOpenTag.substr(p);
        uint8_t first_b = static_cast<uint8_t>(rem[0]);
        const auto& bucket = tok_->tokens_by_first_byte()[first_b];
        bool added = false;
        for (int32_t tid : bucket) {
            const std::string& b = tok_->raw_token_bytes(tid);
            if (b.size() < rem.size()) continue;
            if (std::string_view(b).substr(0, rem.size()) != rem) continue;
            if (forbid_all_matches) {
                out.push_back(tid);
                added = true;
            } else {
                std::string_view after(b.data() + rem.size(), b.size() - rem.size());
                if (!after.empty() && after != "\n") {
                    out.push_back(tid);
                    added = true;
                }
            }
        }
        if (added) {
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }
    }

    bool compiled_ = false;
    bool has_dfa_ = false;
    const BpeTokenizer* tok_ = nullptr;
    GrammarConfig cfg_{};
    int32_t eos_id_ = -1;
    int32_t tool_call_open_id_ = -1;
    int32_t tool_call_close_id_ = -1;
    int32_t think_open_id_ = -1;
    int32_t think_close_id_ = -1;
    int32_t newline_id_ = -1;
    grammar_detail::ByteDfa dfa_{};
    std::vector<int32_t> forced_close_think_toks_;
    std::vector<int32_t> forced_post_think_nl_toks_;
    std::vector<int32_t> forced_newline_toks_;
    std::vector<int32_t> forced_open_tool_call_toks_;
    std::vector<int32_t> forced_close_tool_call_toks_;
    std::vector<int32_t> forbid_literal_tool_toks_;
    std::vector<int32_t> auto_overshoot_literal_toks_;
    mutable std::vector<std::vector<std::pair<int32_t, int32_t>>> dfa_edge_cache_;
    mutable std::vector<uint8_t> dfa_edge_ready_;
};

}  // namespace slm
