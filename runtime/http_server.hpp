#pragma once
// Zero-External-Dependency Loopback OpenAI-Compatible HTTP/1.1 Server for SphereLUT
// Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions (JSON + SSE streaming)

#include "bpe_tokenizer.hpp"
#include "grammar_engine.hpp"
#include "sampler.hpp"
#include "spec_decoder.hpp"
#include "spherelut_engine.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
using SocketHandle = SOCKET;
static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketHandle = int;
static constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) { if (s >= 0) ::close(s); }
#endif

namespace slm {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "spherelut";
    std::string backend_name;
    std::string kv_mode;
    std::string head_mode;
    InferenceEngine* draft_engine = nullptr;  // optional Branch-1C SpeculativePairEngine
    int default_draft_k = 0;
    bool enable_jump_forward = true;
    bool enable_sparse_lm_head = true;
    bool enable_prefix_cache = false;         // opt-in zero-VRAM single-slot LCP prefix KV reuse

    // SphereLUT v2.2 Qwen3 thinking-mode & reasoning_content configuration
    bool is_qwen3 = false;
    ThinkingMode thinking_mode = ThinkingMode::Auto;
    int32_t default_max_think_tokens = 256;
    bool enforce_free_chat_think_budget = false;
};

namespace http_detail {

inline std::string json_esc(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            ++i;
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
                out.push_back(static_cast<char>(c));
            }
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n
                   && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u
                   && c >= 0xC2u) {
            out.append(s.data() + i, 2);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n
                   && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u
                   && (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
            out.append(s.data() + i, 3);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n
                   && c <= 0xF4u
                   && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u
                   && (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u
                   && (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
            out.append(s.data() + i, 4);
            i += 4;
        } else {
            // Replace orphaned/invalid non-UTF-8 byte with U+FFFD so JSON/SSE clients never choke
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
    }
    return out;
}

inline bool send_all(SocketHandle fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = static_cast<int>(::send(fd, data + sent, static_cast<int>(std::min<size_t>(len - sent, 65536)), 0));
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool send_str(SocketHandle fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

inline void send_json_response(SocketHandle fd, int status_code, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void)send_str(fd, oss.str());
}

inline bool send_sse_headers(SocketHandle fd) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}

struct CompletionReq {
    bool is_chat = false;
    std::string prompt;
    std::vector<ChatMessage> messages;
    int max_tokens = 128;
    SamplingParams sampling{};
    bool stream = false;

    // SphereLUT v2/v2.1/v2.2 OpenAI response_format + CRANE + regex + tools + stop + thinking fields
    bool has_grammar = false;
    bool has_response_format_constraint = false;
    bool parallel_tool_calls = true;
    bool has_enable_thinking = false;
    bool enable_thinking = false;
    bool has_explicit_crane = false;
    bool has_explicit_max_think_tokens = false;
    GrammarConfig grammar_cfg{};
    std::vector<std::string> tool_defs;
    std::vector<std::string> stop_strings;
};

struct SseDisconnect {};

inline const char* thinking_mode_str(ThinkingMode m) {
    switch (m) {
        case ThinkingMode::On: return "on";
        case ThinkingMode::Off: return "off";
        default: return "auto";
    }
}

// Incremental UTF-8-safe SSE splitter for Qwen3 <think>...</think> -> (reasoning_content, content).
// Guaranteed identical to non-streaming split_qwen3_think_block().
class Qwen3StreamThinkParser {
public:
    enum class State : uint8_t {
        Start = 0,
        InThinkLeadingNl = 1,
        InThink = 2,
        InPostThinkLeadingNl = 3,
        InContent = 4,
        Suppressed = 5,
    };

    Qwen3StreamThinkParser(
        bool assume_started_in_think,
        bool auto_tools,
        bool suppress_content_after_think,
        std::function<void(std::string_view)> emit_reasoning,
        std::function<void(std::string_view)> emit_content
    )
        : assume_started_in_think_(assume_started_in_think),
          auto_tools_(auto_tools),
          suppress_content_after_think_(suppress_content_after_think),
          emit_reasoning_(std::move(emit_reasoning)),
          emit_content_(std::move(emit_content)) {}

    bool saw_close_think() const { return saw_close_think_; }
    bool suppressed() const { return state_ == State::Suppressed; }

    void suppress_now() {
        if (state_ == State::Suppressed) return;
        if (state_ == State::InContent && !buf_.empty()) {
            size_t tc = buf_.find("<tool_call>");
            std::string_view pre = (tc != std::string::npos)
                ? std::string_view(buf_).substr(0, tc)
                : std::string_view(buf_);
            while (!pre.empty() && (pre.back() == '\n' || pre.back() == '\r' || pre.back() == ' ')) {
                pre.remove_suffix(1);
            }
            if (!pre.empty()) emit_content_(pre);
        }
        buf_.clear();
        state_ = State::Suppressed;
    }

    void push(std::string_view chunk) {
        if (state_ == State::Suppressed || chunk.empty()) return;
        buf_.append(chunk.data(), chunk.size());
        drain(false);
    }

    void finish() {
        if (state_ == State::Suppressed) return;
        drain(true);
    }

private:
    static constexpr std::string_view kOpen = "<think>";
    static constexpr std::string_view kClose = "</think>";
    static constexpr std::string_view kToolOpen = "<tool_call>";

    void drain(bool is_final) {
        while (state_ != State::Suppressed) {
            if (state_ == State::Start) {
                if (buf_.empty()) return;
                size_t cmp_n = std::min(buf_.size(), kOpen.size());
                if (std::string_view(buf_).substr(0, cmp_n) == kOpen.substr(0, cmp_n)) {
                    if (buf_.size() < kOpen.size()) {
                        if (!is_final) return;
                        state_ = assume_started_in_think_ ? State::InThink : State::InContent;
                        continue;
                    }
                    buf_.erase(0, kOpen.size());
                    state_ = State::InThinkLeadingNl;
                    continue;
                }
                state_ = assume_started_in_think_ ? State::InThink : State::InContent;
                continue;
            }
            if (state_ == State::InThinkLeadingNl) {
                size_t pos = 0;
                while (pos < buf_.size() && buf_[pos] == '\n') ++pos;
                buf_.erase(0, pos);
                if (buf_.empty()) return;
                state_ = State::InThink;
                continue;
            }
            if (state_ == State::InThink) {
                size_t ct = buf_.find(kClose);
                if (ct != std::string::npos) {
                    std::string_view pre(buf_.data(), ct);
                    while (!pre.empty() && pre.back() == '\n') pre.remove_suffix(1);
                    if (!pre.empty()) emit_reasoning_(pre);
                    buf_.erase(0, ct + kClose.size());
                    saw_close_think_ = true;
                    if (suppress_content_after_think_) {
                        buf_.clear();
                        state_ = State::Suppressed;
                        return;
                    }
                    state_ = State::InPostThinkLeadingNl;
                    continue;
                }
                if (is_final) {
                    if (!buf_.empty()) {
                        emit_reasoning_(buf_);
                        buf_.clear();
                    }
                    return;
                }
                constexpr size_t kCloseHold = 7;
                if (buf_.size() <= kCloseHold) return;
                size_t safe = buf_.size() - kCloseHold;
                while (safe > 0 && buf_[safe - 1] == '\n') --safe;
                safe = utf8_safe_prefix_len(buf_, safe);
                if (safe > 0) {
                    emit_reasoning_(std::string_view(buf_).substr(0, safe));
                    buf_.erase(0, safe);
                }
                return;
            }
            if (state_ == State::InPostThinkLeadingNl) {
                size_t pos = 0;
                while (pos < buf_.size() && buf_[pos] == '\n') ++pos;
                buf_.erase(0, pos);
                if (buf_.empty()) return;
                state_ = State::InContent;
                continue;
            }
            if (state_ == State::InContent) {
                if (auto_tools_) {
                    size_t tc = buf_.find(kToolOpen);
                    if (tc != std::string::npos) {
                        std::string_view pre(buf_.data(), tc);
                        if (!pre.empty()) emit_content_(pre);
                        buf_.clear();
                        state_ = State::Suppressed;
                        return;
                    }
                }
                if (is_final) {
                    if (!buf_.empty()) {
                        emit_content_(buf_);
                        buf_.clear();
                    }
                    return;
                }
                const size_t hold = auto_tools_ ? 10u : 0u;
                if (buf_.size() <= hold) return;
                size_t safe = utf8_safe_prefix_len(buf_, buf_.size() - hold);
                if (safe > 0) {
                    emit_content_(std::string_view(buf_).substr(0, safe));
                    buf_.erase(0, safe);
                }
                return;
            }
        }
    }

    bool assume_started_in_think_ = false;
    bool auto_tools_ = false;
    bool suppress_content_after_think_ = false;
    bool saw_close_think_ = false;
    State state_ = State::Start;
    std::string buf_;
    std::function<void(std::string_view)> emit_reasoning_;
    std::function<void(std::string_view)> emit_content_;
};

inline std::pair<std::string, std::string> parse_tool_call_name_and_args(std::string_view tool_json) {
    JsonValue obj = grammar_detail::parse_json_strict(tool_json);
    if (obj.kind != JsonValue::Kind::Object) {
        throw GrammarCompileError("Tool call payload is not a JSON object");
    }
    const auto* nv = obj.find("name");
    const auto* av = obj.find("arguments");
    std::string fn_name = (nv && nv->kind == JsonValue::Kind::String) ? nv->str_val : std::string();
    std::string fn_args = av ? grammar_detail::serialize_json_compact(*av) : std::string("{}");
    return {std::move(fn_name), std::move(fn_args)};
}

inline std::string strip_emitted_tool_call_suffix(std::string_view decoded_text, bool is_crane) {
    size_t search_from = 0;
    if (is_crane) {
        size_t close_think = decoded_text.find("</think>");
        if (close_think != std::string_view::npos) {
            search_from = close_think + 8;
        }
    }
    size_t tc_pos = decoded_text.find("<tool_call>", search_from);
    if (tc_pos == std::string_view::npos) return std::string(decoded_text);
    std::string prefix(decoded_text.substr(0, tc_pos));
    while (!prefix.empty() && (prefix.back() == '\n' || prefix.back() == '\r' || prefix.back() == ' ')) {
        prefix.pop_back();
    }
    return prefix;
}

inline CompletionReq parse_openai_request(std::string_view body, bool is_chat) {
    CompletionReq req;
    req.is_chat = is_chat;
    req.sampling.temperature = 0.0f;
    req.sampling.top_k = 40;
    req.sampling.top_p = 0.95f;
    req.sampling.repeat_penalty = 1.0f;
    req.sampling.seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());

    JsonValue root = grammar_detail::parse_json_strict(body);
    if (root.kind != JsonValue::Kind::Object) {
        throw GrammarCompileError("Request body must be a JSON object");
    }

    if (const auto* pv = root.find("prompt"); pv && pv->kind == JsonValue::Kind::String) {
        req.prompt = pv->str_val;
    }
    if (const auto* mv = root.find("messages"); mv && mv->kind == JsonValue::Kind::Array) {
        for (const auto& item : mv->arr_val) {
            if (item.kind != JsonValue::Kind::Object) continue;
            ChatMessage msg;
            if (const auto* rv = item.find("role"); rv && rv->kind == JsonValue::Kind::String) {
                msg.role = rv->str_val;
            }
            if (const auto* cv = item.find("content")) {
                if (cv->kind == JsonValue::Kind::String) {
                    msg.content = cv->str_val;
                } else if (cv->kind != JsonValue::Kind::Null) {
                    throw GrammarCompileError("messages[].content must be a string or null");
                }
            }
            if (const auto* rcv = item.find("reasoning_content")) {
                if (rcv->kind == JsonValue::Kind::String) {
                    msg.reasoning_content = rcv->str_val;
                } else if (rcv->kind != JsonValue::Kind::Null) {
                    throw GrammarCompileError("messages[].reasoning_content must be a string or null");
                }
            }
            if (const auto* tcid = item.find("tool_call_id"); tcid && tcid->kind == JsonValue::Kind::String) {
                msg.tool_call_id = tcid->str_val;
            }
            if (const auto* tcs = item.find("tool_calls"); tcs && tcs->kind != JsonValue::Kind::Null) {
                if (tcs->kind != JsonValue::Kind::Array) {
                    throw GrammarCompileError("messages[].tool_calls must be a JSON array");
                }
                for (const auto& tc : tcs->arr_val) {
                    if (tc.kind != JsonValue::Kind::Object) {
                        throw GrammarCompileError("Each element of tool_calls must be an object");
                    }
                    ToolCallSpec spec;
                    if (const auto* idv = tc.find("id"); idv && idv->kind == JsonValue::Kind::String) {
                        spec.id = idv->str_val;
                    }
                    const auto* fn = tc.find("function");
                    if (!fn || fn->kind != JsonValue::Kind::Object) {
                        throw GrammarCompileError("messages[].tool_calls[].function must be an object");
                    }
                    const auto* fn_name = fn->find("name");
                    if (!fn_name || fn_name->kind != JsonValue::Kind::String || fn_name->str_val.empty()) {
                        throw GrammarCompileError("messages[].tool_calls[].function.name must be a non-empty string");
                    }
                    spec.name = fn_name->str_val;
                    if (const auto* fn_args = fn->find("arguments")) {
                        if (fn_args->kind == JsonValue::Kind::String) {
                            JsonValue parsed_args = grammar_detail::parse_json_strict(fn_args->str_val);
                            if (parsed_args.kind != JsonValue::Kind::Object) {
                                throw GrammarCompileError("tool_calls[].function.arguments string must parse to a JSON object");
                            }
                            spec.arguments_json = grammar_detail::serialize_json_compact(parsed_args);
                        } else if (fn_args->kind == JsonValue::Kind::Object) {
                            spec.arguments_json = grammar_detail::serialize_json_compact(*fn_args);
                        } else {
                            throw GrammarCompileError("tool_calls[].function.arguments must be a JSON string or object");
                        }
                    } else {
                        spec.arguments_json = "{}";
                    }
                    msg.tool_calls.push_back(std::move(spec));
                }
            }
            req.messages.push_back(std::move(msg));
        }
    }
    if (const auto* mt = root.find("max_tokens"); mt && mt->kind == JsonValue::Kind::Number) {
        req.max_tokens = std::clamp<int>(static_cast<int>(mt->num_val), 1, 32768);
    }
    if (const auto* mt2 = root.find("max_completion_tokens"); mt2 && mt2->kind == JsonValue::Kind::Number) {
        req.max_tokens = std::clamp<int>(static_cast<int>(mt2->num_val), 1, 32768);
    }
    if (const auto* tv = root.find("temperature"); tv && tv->kind == JsonValue::Kind::Number) {
        req.sampling.temperature = static_cast<float>(tv->num_val);
    }
    if (const auto* tk = root.find("top_k"); tk && tk->kind == JsonValue::Kind::Number) {
        req.sampling.top_k = static_cast<int>(tk->num_val);
    }
    if (const auto* tp = root.find("top_p"); tp && tp->kind == JsonValue::Kind::Number) {
        req.sampling.top_p = static_cast<float>(tp->num_val);
    }
    if (const auto* rp = root.find("repeat_penalty"); rp && rp->kind == JsonValue::Kind::Number) {
        req.sampling.repeat_penalty = static_cast<float>(rp->num_val);
    }
    if (const auto* rp2 = root.find("repetition_penalty"); rp2 && rp2->kind == JsonValue::Kind::Number) {
        req.sampling.repeat_penalty = static_cast<float>(rp2->num_val);
    }
    if (const auto* sv = root.find("seed"); sv && sv->kind == JsonValue::Kind::Number) {
        req.sampling.seed = static_cast<uint64_t>(sv->int_val);
    }
    if (const auto* stv = root.find("stream"); stv && stv->kind == JsonValue::Kind::Bool) {
        req.stream = stv->bool_val;
    }
    if (const auto* et = root.find("enable_thinking"); et && et->kind != JsonValue::Kind::Null) {
        if (et->kind != JsonValue::Kind::Bool) {
            throw GrammarCompileError("enable_thinking must be a boolean");
        }
        req.has_enable_thinking = true;
        req.enable_thinking = et->bool_val;
    } else if (const auto* ctk = root.find("chat_template_kwargs"); ctk && ctk->kind == JsonValue::Kind::Object) {
        if (const auto* et2 = ctk->find("enable_thinking"); et2 && et2->kind != JsonValue::Kind::Null) {
            if (et2->kind != JsonValue::Kind::Bool) {
                throw GrammarCompileError("chat_template_kwargs.enable_thinking must be a boolean");
            }
            req.has_enable_thinking = true;
            req.enable_thinking = et2->bool_val;
        }
    }
    if (const auto* cr = root.find("crane"); cr && cr->kind == JsonValue::Kind::Bool) {
        req.has_explicit_crane = true;
        req.grammar_cfg.crane = cr->bool_val;
    }
    if (const auto* mtt = root.find("max_think_tokens"); mtt && mtt->kind == JsonValue::Kind::Number) {
        req.has_explicit_max_think_tokens = true;
        req.grammar_cfg.max_think_tokens = std::clamp<int32_t>(static_cast<int32_t>(mtt->num_val), 0, 16384);
    }
    if (const auto* ptc = root.find("parallel_tool_calls"); ptc && ptc->kind != JsonValue::Kind::Null) {
        if (ptc->kind != JsonValue::Kind::Bool) {
            throw GrammarCompileError("parallel_tool_calls must be a boolean");
        }
        req.parallel_tool_calls = ptc->bool_val;
    }
    if (const auto* stop_v = root.find("stop"); stop_v && stop_v->kind != JsonValue::Kind::Null) {
        if (stop_v->kind == JsonValue::Kind::String) {
            if (stop_v->str_val.empty()) {
                throw GrammarCompileError("stop string must be non-empty");
            }
            req.stop_strings.push_back(stop_v->str_val);
        } else if (stop_v->kind == JsonValue::Kind::Array) {
            if (stop_v->arr_val.size() > 4) {
                throw GrammarCompileError("stop array supports at most 4 sequences");
            }
            for (const auto& sitem : stop_v->arr_val) {
                if (sitem.kind != JsonValue::Kind::String || sitem.str_val.empty()) {
                    throw GrammarCompileError("stop array elements must be non-empty strings");
                }
                req.stop_strings.push_back(sitem.str_val);
            }
        } else {
            throw GrammarCompileError("stop must be a string or an array of strings");
        }
    }
    if (const auto* rx = root.find("regex"); rx && rx->kind == JsonValue::Kind::String && !rx->str_val.empty()) {
        req.has_grammar = true;
        req.has_response_format_constraint = true;
        req.grammar_cfg.regex_pattern = rx->str_val;
    }
    if (const auto* rf = root.find("response_format"); rf && rf->kind != JsonValue::Kind::Null) {
        if (rf->kind != JsonValue::Kind::Object) {
            throw GrammarCompileError("response_format must be a JSON object");
        }
        const auto* rft = rf->find("type");
        if (!rft || rft->kind != JsonValue::Kind::String) {
            throw GrammarCompileError("response_format.type must be a string");
        }
        if (rft->str_val == "json_schema") {
            const auto* jso = rf->find("json_schema");
            if (!jso || jso->kind != JsonValue::Kind::Object) {
                throw GrammarCompileError("response_format.json_schema must be an object");
            }
            const auto* sch = jso->find("schema");
            if (!sch) sch = jso;
            if (sch->kind != JsonValue::Kind::Object) {
                throw GrammarCompileError("response_format.json_schema.schema must be an object");
            }
            req.has_grammar = true;
            req.has_response_format_constraint = true;
            req.grammar_cfg.json_schema = grammar_detail::serialize_json_compact(*sch);
        } else if (rft->str_val == "json_object") {
            req.has_grammar = true;
            req.has_response_format_constraint = true;
            req.grammar_cfg.json_schema = "{\"type\":\"object\"}";
        } else if (rft->str_val == "text") {
            // Unconstrained text mode
        } else {
            throw GrammarCompileError("Unsupported response_format.type: " + rft->str_val);
        }
    }
    const auto* tools_v = root.find("tools");
    const auto* tc_v = root.find("tool_choice");
    if (tools_v && tools_v->kind != JsonValue::Kind::Null) {
        grammar_detail::compile_openai_tools_config(
            *tools_v, tc_v, req.has_response_format_constraint,
            req.parallel_tool_calls, req.grammar_cfg, req.tool_defs);
        if (req.grammar_cfg.tool_mode != ToolMode::None) {
            req.has_grammar = true;
        }
    } else if (tc_v && tc_v->kind != JsonValue::Kind::Null) {
        if (tc_v->kind == JsonValue::Kind::String && (tc_v->str_val == "none" || tc_v->str_val == "auto")) {
            if (tc_v->str_val == "none") {
                req.grammar_cfg.tool_mode = ToolMode::Forbid;
                req.has_grammar = true;
            }
        } else {
            throw GrammarCompileError("tool_choice requires a non-empty tools array");
        }
    }
    return req;
}

}  // namespace http_detail

inline void run_openai_http_server(
    InferenceEngine& engine,
    const BpeTokenizer& tokenizer,
    const HttpServerConfig& cfg
) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed");
    }
    struct WsaGuard { ~WsaGuard() { WSACleanup(); } } wsa_guard;
#endif

    SocketHandle srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSocket) throw std::runtime_error("Failed to create listening socket");

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        close_socket(srv);
        throw std::runtime_error("Invalid --host IPv4 address: " + cfg.host);
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(srv);
        throw std::runtime_error("Failed to bind " + cfg.host + ":" + std::to_string(cfg.port));
    }
    if (::listen(srv, 16) != 0) {
        close_socket(srv);
        throw std::runtime_error("Failed to listen on socket");
    }

    std::cerr << "[spherelut-server] Listening on http://" << cfg.host << ":" << cfg.port
              << " (model=" << cfg.model_id << ", backend=" << cfg.backend_name
              << ", kv=" << cfg.kv_mode << ", head=" << cfg.head_mode
              << ", prefix_cache=" << (cfg.enable_prefix_cache ? "on" : "off") << ")\n"
              << "[spherelut-server] Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n"
              << std::flush;

    std::mutex eng_mu;
    uint64_t req_counter = 0;
    PrefixKvCache server_prefix_cache;

    while (true) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        SocketHandle cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == kInvalidSocket) continue;

        try {
            // Read HTTP request header + Content-Length body (capped at 4 MiB)
            std::string raw;
            raw.reserve(4096);
            char buf[4096];
            size_t header_end = std::string::npos;
            size_t content_length = 0;
            constexpr size_t kMaxBodyBytes = 4 * 1024 * 1024;

            while (header_end == std::string::npos && raw.size() < 65536) {
                int n = static_cast<int>(::recv(cli, buf, sizeof(buf), 0));
                if (n <= 0) break;
                raw.append(buf, static_cast<size_t>(n));
                header_end = raw.find("\r\n\r\n");
            }
            if (header_end == std::string::npos) {
                http_detail::send_json_response(cli, 400, "Bad Request", "{\"error\":\"Malformed HTTP headers\"}");
                close_socket(cli);
                continue;
            }

            std::string headers = raw.substr(0, header_end);
            std::string body = raw.substr(header_end + 4);

            // Parse request line
            size_t line_end = headers.find("\r\n");
            std::string req_line = (line_end == std::string::npos) ? headers : headers.substr(0, line_end);
            std::istringstream rls(req_line);
            std::string method, path, proto;
            rls >> method >> path >> proto;

            // Extract Content-Length (case-insensitive)
            std::istringstream hss(headers);
            std::string hline;
            std::getline(hss, hline);  // skip request line
            while (std::getline(hss, hline)) {
                if (!hline.empty() && hline.back() == '\r') hline.pop_back();
                size_t col = hline.find(':');
                if (col == std::string::npos) continue;
                std::string k = hline.substr(0, col);
                for (char& ch : k) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
                if (k == "content-length") {
                    content_length = static_cast<size_t>(std::stoull(hline.substr(col + 1)));
                }
            }
            if (content_length > kMaxBodyBytes) {
                http_detail::send_json_response(cli, 413, "Payload Too Large", "{\"error\":\"Body exceeds 4 MiB\"}");
                close_socket(cli);
                continue;
            }
            while (body.size() < content_length) {
                int n = static_cast<int>(::recv(cli, buf, sizeof(buf), 0));
                if (n <= 0) break;
                body.append(buf, static_cast<size_t>(n));
            }
            if (body.size() > content_length && content_length > 0) body.resize(content_length);

            if (method == "OPTIONS") {
                http_detail::send_json_response(cli, 200, "OK", "{}");
                close_socket(cli);
                continue;
            }

            if (method == "GET" && path == "/health") {
                std::ostringstream js;
                js << "{\"status\":\"ok\",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                   << "\",\"backend\":\"" << http_detail::json_esc(cfg.backend_name)
                   << "\",\"kv_mode\":\"" << http_detail::json_esc(cfg.kv_mode)
                   << "\",\"head_mode\":\"" << http_detail::json_esc(cfg.head_mode)
                   << "\",\"prefix_cache\":" << (cfg.enable_prefix_cache ? "true" : "false")
                   << ",\"is_qwen3\":" << (cfg.is_qwen3 ? "true" : "false")
                   << ",\"thinking_mode\":\"" << http_detail::thinking_mode_str(cfg.thinking_mode) << "\"}";
                http_detail::send_json_response(cli, 200, "OK", js.str());
                close_socket(cli);
                continue;
            }

            if (method == "GET" && path == "/v1/models") {
                auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::ostringstream js;
                js << "{\"object\":\"list\",\"data\":[{\"id\":\"" << http_detail::json_esc(cfg.model_id)
                   << "\",\"object\":\"model\",\"created\":" << now_s
                   << ",\"owned_by\":\"spherelut\"}]}";
                http_detail::send_json_response(cli, 200, "OK", js.str());
                close_socket(cli);
                continue;
            }

            if (method == "POST" && (path == "/v1/completions" || path == "/v1/chat/completions")) {
                bool is_chat = (path == "/v1/chat/completions");
                http_detail::CompletionReq req;
                CompiledGrammar compiled_grammar;
                bool thinking_on = false;
                try {
                    req = http_detail::parse_openai_request(body, is_chat);
                    if (!req.has_explicit_max_think_tokens) {
                        req.grammar_cfg.max_think_tokens = cfg.default_max_think_tokens;
                    }
                    const bool has_tools_or_rf = req.has_response_format_constraint
                        || !req.tool_defs.empty()
                        || req.grammar_cfg.tool_mode != ToolMode::None;
                    if (is_chat && cfg.is_qwen3) {
                        if (req.has_enable_thinking) {
                            thinking_on = req.enable_thinking;
                        } else if (req.has_explicit_crane) {
                            thinking_on = req.grammar_cfg.crane;
                        } else if (cfg.thinking_mode == ThinkingMode::On) {
                            thinking_on = true;
                        } else if (cfg.thinking_mode == ThinkingMode::Off) {
                            thinking_on = false;
                        } else {
                            // ThinkingMode::Auto: thinking-ON for free chat, OFF for tools / response_format
                            thinking_on = !has_tools_or_rf;
                        }

                        if (thinking_on) {
                            if (has_tools_or_rf) {
                                req.grammar_cfg.crane = true;
                                req.has_grammar = true;
                            } else if ((req.has_explicit_crane && req.grammar_cfg.crane)
                                       || req.has_explicit_max_think_tokens
                                       || cfg.enforce_free_chat_think_budget) {
                                req.grammar_cfg.crane = true;
                                req.has_grammar = true;
                            }
                        } else {
                            req.grammar_cfg.crane = false;
                        }
                    } else if (req.has_explicit_crane && req.grammar_cfg.crane && !req.has_grammar) {
                        req.has_grammar = true;
                    }
                    if (req.has_grammar) {
                        compiled_grammar = CompiledGrammar::compile(tokenizer, req.grammar_cfg);
                    }
                } catch (const GrammarCompileError& ge) {
                    http_detail::send_json_response(
                        cli, 400, "Bad Request",
                        std::string("{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"")
                            + http_detail::json_esc(ge.what()) + "\"}}");
                    close_socket(cli);
                    continue;
                }

                std::string full_prompt;
                if (is_chat) {
                    ChatTemplateOptions ct_opts;
                    ct_opts.is_qwen3 = cfg.is_qwen3;
                    ct_opts.enable_thinking = thinking_on;
                    full_prompt = !req.tool_defs.empty()
                        ? tokenizer.format_chatml_with_tools(req.messages, req.tool_defs, true, ct_opts)
                        : tokenizer.format_chatml(req.messages, true, ct_opts);
                } else {
                    full_prompt = req.prompt;
                }
                std::vector<int32_t> prompt_ids = tokenizer.encode(full_prompt, true);
                if (prompt_ids.empty()) {
                    int32_t bos = (tokenizer.im_start_id() >= 0) ? tokenizer.im_start_id() : 0;
                    prompt_ids.push_back(bos);
                }
                const int max_ctx = cfg.draft_engine
                    ? std::min(engine.max_context(), cfg.draft_engine->max_context())
                    : engine.max_context();
                if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
                    http_detail::send_json_response(
                        cli, 400, "Bad Request",
                        std::string("{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt length (")
                            + std::to_string(prompt_ids.size()) + ") exceeds max_context ("
                            + std::to_string(max_ctx) + ")\"}}");
                    close_socket(cli);
                    continue;
                }

                std::lock_guard<std::mutex> lk(eng_mu);
                uint64_t cid = ++req_counter;
                auto created = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::string comp_id = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(cid);

                // Strictly isolate KV across requests unless opt-in --prefix-cache is enabled!
                if (!cfg.enable_prefix_cache) {
                    server_prefix_cache.clear();
                    engine.reset_kv();
                    if (cfg.draft_engine) cfg.draft_engine->reset_kv();
                }

                const bool use_v2_decoder = req.has_grammar || !req.stop_strings.empty()
                    || cfg.enable_prefix_cache || cfg.default_draft_k > 0 || cfg.draft_engine != nullptr;

                if (use_v2_decoder) {
                    SpecDecodeConfig scfg;
                    scfg.draft_k = cfg.default_draft_k;
                    scfg.enable_jump_forward = cfg.enable_jump_forward;
                    scfg.enable_sparse_lm_head = cfg.enable_sparse_lm_head;
                    scfg.ignore_eos = false;
                    scfg.stop_strings = req.stop_strings;
                    scfg.prefix_cache = cfg.enable_prefix_cache ? &server_prefix_cache : nullptr;
                    SpecGrammarDecoder decoder_v2(
                        engine, cfg.draft_engine, &tokenizer,
                        req.has_grammar ? &compiled_grammar : nullptr,
                        req.sampling, scfg);

                    BpeTokenizer::StreamDecoder sdec(tokenizer, true);
                    auto t0 = std::chrono::steady_clock::now();

                    if (req.stream) {
                        http_detail::send_sse_headers(cli);
                        size_t max_stop_len = 0;
                        for (const auto& s : req.stop_strings) max_stop_len = std::max(max_stop_len, s.size());
                        const size_t stop_holdback = (max_stop_len > 0) ? (max_stop_len - 1) : 0;
                        const bool auto_tools = req.has_grammar && (req.grammar_cfg.tool_mode == ToolMode::Auto);
                        const bool has_any_tools = req.has_grammar
                            && (req.grammar_cfg.tool_mode == ToolMode::Auto
                                || req.grammar_cfg.tool_mode == ToolMode::Required
                                || req.grammar_cfg.tool_mode == ToolMode::Named);
                        const bool immediate_tools = req.has_grammar
                            && (req.grammar_cfg.tool_mode == ToolMode::Required || req.grammar_cfg.tool_mode == ToolMode::Named)
                            && !req.grammar_cfg.crane;
                        const size_t trigger_holdback = (auto_tools || (req.grammar_cfg.crane && has_any_tools)) ? 10u : 0u;
                        const size_t holdback = std::max(stop_holdback, trigger_holdback);

                        std::string pending_buf;
                        size_t streamed_bytes = 0;
                        bool suppress_content_stream = immediate_tools;
                        bool saw_close_think = !req.grammar_cfg.crane;
                        int streamed_tool_idx = 0;

                        const bool qwen3_split_think = is_chat && cfg.is_qwen3 && thinking_on;

                        auto emit_sse_reasoning = [&](std::string_view piece) {
                            if (piece.empty()) return;
                            std::ostringstream ch;
                            ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                               << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                               << "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\""
                               << http_detail::json_esc(piece) << "\"},\"finish_reason\":null}]}\n\n";
                            if (!http_detail::send_str(cli, ch.str())) {
                                throw http_detail::SseDisconnect{};
                            }
                        };

                        auto emit_sse_content = [&](std::string_view piece) {
                            if (piece.empty()) return;
                            std::ostringstream ch;
                            if (is_chat) {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                   << http_detail::json_esc(piece) << "\"},\"finish_reason\":null}]}\n\n";
                            } else {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"text\":\""
                                   << http_detail::json_esc(piece) << "\",\"finish_reason\":null}]}\n\n";
                            }
                            if (!http_detail::send_str(cli, ch.str())) {
                                throw http_detail::SseDisconnect{};
                            }
                            streamed_bytes += piece.size();
                        };

                        const bool qwen3_suppress_after_think = req.has_grammar
                            && (req.grammar_cfg.tool_mode == ToolMode::Required
                                || req.grammar_cfg.tool_mode == ToolMode::Named);
                        http_detail::Qwen3StreamThinkParser q3_parser(
                            /*assume_started_in_think=*/req.grammar_cfg.crane,
                            /*auto_tools=*/auto_tools,
                            /*suppress_content_after_think=*/qwen3_suppress_after_think,
                            emit_sse_reasoning,
                            emit_sse_content);
                        std::string q3_stop_buf;
                        size_t q3_fed_raw_bytes = 0;

                        try {
                            auto res = decoder_v2.generate(
                                prompt_ids,
                                req.max_tokens,
                                [&](int32_t tid) {
                                    if (qwen3_split_think) {
                                        if (suppress_content_stream || q3_parser.suppressed()) return;
                                        if (req.has_grammar && req.grammar_cfg.tool_mode == ToolMode::Auto
                                            && tokenizer.tool_call_open_id() >= 0 && tid == tokenizer.tool_call_open_id()
                                            && q3_parser.saw_close_think()) {
                                            if (!q3_stop_buf.empty()) {
                                                q3_parser.push(q3_stop_buf);
                                                q3_fed_raw_bytes += q3_stop_buf.size();
                                                q3_stop_buf.clear();
                                            }
                                            q3_parser.suppress_now();
                                            suppress_content_stream = true;
                                            return;
                                        }
                                        std::string delta = sdec.push(tid);
                                        if (delta.empty()) return;
                                        if (stop_holdback == 0) {
                                            q3_parser.push(delta);
                                            q3_fed_raw_bytes += delta.size();
                                        } else {
                                            q3_stop_buf += delta;
                                            if (q3_stop_buf.size() > stop_holdback) {
                                                size_t safe_n = utf8_safe_prefix_len(
                                                    q3_stop_buf, q3_stop_buf.size() - stop_holdback);
                                                if (safe_n > 0) {
                                                    q3_parser.push(std::string_view(q3_stop_buf).substr(0, safe_n));
                                                    q3_fed_raw_bytes += safe_n;
                                                    q3_stop_buf.erase(0, safe_n);
                                                }
                                            }
                                        }
                                        if (q3_parser.suppressed()) suppress_content_stream = true;
                                        return;
                                    }
                                    if (suppress_content_stream) return;
                                    if (req.has_grammar && req.grammar_cfg.tool_mode == ToolMode::Auto
                                        && tokenizer.tool_call_open_id() >= 0 && tid == tokenizer.tool_call_open_id()
                                        && saw_close_think) {
                                        if (!pending_buf.empty()) {
                                            emit_sse_content(pending_buf);
                                            pending_buf.clear();
                                        }
                                        suppress_content_stream = true;
                                        return;
                                    }
                                    std::string delta = sdec.push(tid);
                                    if (delta.empty()) return;
                                    pending_buf += delta;
                                    if (!saw_close_think) {
                                        size_t ct = pending_buf.find("</think>");
                                        if (ct != std::string::npos) {
                                            saw_close_think = true;
                                            emit_sse_content(std::string_view(pending_buf).substr(0, ct + 8));
                                            pending_buf.erase(0, ct + 8);
                                            if (req.grammar_cfg.tool_mode == ToolMode::Required
                                                || req.grammar_cfg.tool_mode == ToolMode::Named) {
                                                pending_buf.clear();
                                                suppress_content_stream = true;
                                                return;
                                            }
                                        }
                                    }
                                    if (auto_tools && saw_close_think) {
                                        size_t tc = pending_buf.find("<tool_call>");
                                        if (tc != std::string::npos) {
                                            if (tc > 0) emit_sse_content(std::string_view(pending_buf).substr(0, tc));
                                            pending_buf.clear();
                                            suppress_content_stream = true;
                                            return;
                                        }
                                    }
                                    if (pending_buf.size() > holdback) {
                                        size_t safe_n = utf8_safe_prefix_len(pending_buf, pending_buf.size() - holdback);
                                        if (safe_n > 0) {
                                            emit_sse_content(std::string_view(pending_buf).substr(0, safe_n));
                                            pending_buf.erase(0, safe_n);
                                        }
                                    }
                                },
                                [&](const std::string& tool_json) {
                                    if (qwen3_split_think) {
                                        if (!suppress_content_stream && !q3_parser.suppressed()) {
                                            if (!q3_stop_buf.empty()) {
                                                q3_parser.push(q3_stop_buf);
                                                q3_fed_raw_bytes += q3_stop_buf.size();
                                                q3_stop_buf.clear();
                                            }
                                            q3_parser.suppress_now();
                                        }
                                        suppress_content_stream = true;
                                    } else {
                                        if (!suppress_content_stream && !pending_buf.empty()) {
                                            std::string pre = http_detail::strip_emitted_tool_call_suffix(
                                                pending_buf, req.grammar_cfg.crane && !saw_close_think);
                                            if (!pre.empty()) emit_sse_content(pre);
                                            pending_buf.clear();
                                        }
                                        suppress_content_stream = true;
                                    }
                                    auto [fn_name, fn_args] = http_detail::parse_tool_call_name_and_args(tool_json);
                                    std::string call_id = "call_" + std::to_string(cid) + "_" + std::to_string(streamed_tool_idx);
                                    std::ostringstream ch;
                                    ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                       << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                       << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":"
                                       << streamed_tool_idx << ",\"id\":\"" << call_id
                                       << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                       << http_detail::json_esc(fn_name) << "\",\"arguments\":\""
                                       << http_detail::json_esc(fn_args) << "\"}}]},\"finish_reason\":null}]}\n\n";
                                    ++streamed_tool_idx;
                                    if (!http_detail::send_str(cli, ch.str())) {
                                        throw http_detail::SseDisconnect{};
                                    }
                                });

                            if (qwen3_split_think) {
                                if (!suppress_content_stream && !q3_parser.suppressed()) {
                                    if (res.decoded_text.size() > q3_fed_raw_bytes) {
                                        q3_parser.push(std::string_view(res.decoded_text).substr(q3_fed_raw_bytes));
                                    }
                                    q3_parser.finish();
                                }
                            } else if (!suppress_content_stream && res.decoded_text.size() > streamed_bytes) {
                                emit_sse_content(std::string_view(res.decoded_text).substr(streamed_bytes));
                            }

                            std::string finish_reason = "length";
                            if (res.truncated_mid_tool_call) finish_reason = "length";
                            else if (!res.completed_tool_jsons.empty()) finish_reason = "tool_calls";
                            else if (res.stats.hit_eos || res.stats.hit_stop) finish_reason = "stop";

                            std::ostringstream done;
                            if (is_chat) {
                                done << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                     << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                     << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
                                     << "data: [DONE]\n\n";
                            } else {
                                done << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                                     << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                     << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
                                     << "data: [DONE]\n\n";
                            }
                            (void)http_detail::send_str(cli, done.str());
                        } catch (const http_detail::SseDisconnect&) {
                            // PrefixAbortGuard already cleared server_prefix_cache and reset target/draft KV!
                        }
                    } else {
                        auto res = decoder_v2.generate(prompt_ids, req.max_tokens);
                        double total_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        int generated_n = res.stats.tokens_generated;

                        std::string finish_reason = "length";
                        if (res.truncated_mid_tool_call) finish_reason = "length";
                        else if (!res.completed_tool_jsons.empty()) finish_reason = "tool_calls";
                        else if (res.stats.hit_eos || res.stats.hit_stop) finish_reason = "stop";

                        std::ostringstream js;
                        js << std::fixed << std::setprecision(2);
                        if (is_chat) {
                            const bool emit_tool_calls = !res.completed_tool_jsons.empty() && !res.truncated_mid_tool_call;
                            std::string msg_reasoning;
                            std::string msg_content;
                            if (cfg.is_qwen3 && thinking_on) {
                                auto sp = split_qwen3_think_block(res.decoded_text, req.grammar_cfg.crane);
                                msg_reasoning = std::move(sp.reasoning);
                                msg_content = emit_tool_calls
                                    ? http_detail::strip_emitted_tool_call_suffix(sp.content, false)
                                    : std::move(sp.content);
                            } else {
                                msg_content = emit_tool_calls
                                    ? http_detail::strip_emitted_tool_call_suffix(res.decoded_text, req.grammar_cfg.crane)
                                    : res.decoded_text;
                            }

                            js << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":" << created
                               << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                               << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
                            if (emit_tool_calls && msg_content.empty()) {
                                js << "null";
                            } else {
                                js << "\"" << http_detail::json_esc(msg_content) << "\"";
                            }
                            if (!msg_reasoning.empty()) {
                                js << ",\"reasoning_content\":\"" << http_detail::json_esc(msg_reasoning) << "\"";
                            }
                            if (emit_tool_calls) {
                                js << ",\"tool_calls\":[";
                                for (size_t ti = 0; ti < res.completed_tool_jsons.size(); ++ti) {
                                    if (ti > 0) js << ",";
                                    auto [fn_name, fn_args] = http_detail::parse_tool_call_name_and_args(
                                        res.completed_tool_jsons[ti]);
                                    js << "{\"id\":\"call_" << cid << "_" << ti
                                       << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                       << http_detail::json_esc(fn_name) << "\",\"arguments\":\""
                                       << http_detail::json_esc(fn_args) << "\"}}";
                                }
                                js << "]";
                            }
                            js << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                               << ",\"completion_tokens\":" << generated_n
                               << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                               << "\"timings\":{\"total_ms\":" << total_ms
                               << ",\"prefill_ms\":" << res.stats.prefill_ms
                               << ",\"decode_ms\":" << res.stats.decode_ms
                               << ",\"forced_jumped\":" << res.stats.forced_tokens_jumped
                               << ",\"draft_accepted\":" << res.stats.draft_tokens_accepted
                               << ",\"draft_proposed\":" << res.stats.draft_tokens_proposed
                               << ",\"kv_prefix_reused_tokens\":" << res.stats.kv_prefix_reused_tokens
                               << ",\"tool_calls_emitted\":" << res.stats.tool_calls_emitted
                               << ",\"crane_think_tokens\":" << res.stats.crane_think_tokens
                               << ",\"crane_forced_cutoff\":" << (res.stats.crane_forced_cutoff ? "true" : "false")
                               << ",\"thinking_enabled\":" << (thinking_on ? "true" : "false")
                               << "}}";
                        } else {
                            js << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":" << created
                               << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                               << "\"choices\":[{\"index\":0,\"text\":\"" << http_detail::json_esc(res.decoded_text)
                               << "\",\"finish_reason\":\"" << finish_reason << "\"}],"
                               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                               << ",\"completion_tokens\":" << generated_n
                               << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                               << "\"timings\":{\"total_ms\":" << total_ms
                               << ",\"prefill_ms\":" << res.stats.prefill_ms
                               << ",\"decode_ms\":" << res.stats.decode_ms
                               << ",\"forced_jumped\":" << res.stats.forced_tokens_jumped
                               << ",\"draft_accepted\":" << res.stats.draft_tokens_accepted
                               << ",\"draft_proposed\":" << res.stats.draft_tokens_proposed
                               << ",\"kv_prefix_reused_tokens\":" << res.stats.kv_prefix_reused_tokens << "}}";
                        }
                        http_detail::send_json_response(cli, 200, "OK", js.str());
                    }
                    close_socket(cli);
                    continue;
                }

                TokenSampler sampler(req.sampling);
                BpeTokenizer::StreamDecoder decoder(tokenizer, true);
                std::vector<int32_t> history = prompt_ids;
                std::vector<float> logits;

                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = 0;
                if (req.sampling.is_pure_greedy()) {
                    next_tok = engine.prefill_greedy(prompt_ids);
                } else {
                    engine.prefill(prompt_ids, logits);
                    next_tok = sampler.sample(logits, history);
                }

                if (req.stream) {
                    http_detail::send_sse_headers(cli);
                    std::string finish_reason = "length";
                    int generated_n = 0;
                    const bool qwen3_split_v1 = is_chat && cfg.is_qwen3 && thinking_on;
                    bool sse_disconnected = false;
                    auto emit_v1_reasoning = [&](std::string_view piece) {
                        if (piece.empty() || sse_disconnected) return;
                        std::ostringstream ch;
                        ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                           << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                           << "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\""
                           << http_detail::json_esc(piece) << "\"},\"finish_reason\":null}]}\n\n";
                        if (!http_detail::send_str(cli, ch.str())) sse_disconnected = true;
                    };
                    auto emit_v1_content = [&](std::string_view piece) {
                        if (piece.empty() || sse_disconnected) return;
                        std::ostringstream ch;
                        if (is_chat) {
                            ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                               << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                               << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                               << http_detail::json_esc(piece) << "\"},\"finish_reason\":null}]}\n\n";
                        } else {
                            ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                               << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                               << "\",\"choices\":[{\"index\":0,\"text\":\""
                               << http_detail::json_esc(piece) << "\",\"finish_reason\":null}]}\n\n";
                        }
                        if (!http_detail::send_str(cli, ch.str())) sse_disconnected = true;
                    };
                    http_detail::Qwen3StreamThinkParser q3_v1(
                        /*assume_started_in_think=*/false,
                        /*auto_tools=*/false,
                        /*suppress_content_after_think=*/false,
                        emit_v1_reasoning,
                        emit_v1_content);
                    for (int step = 0; step < req.max_tokens; ++step) {
                        if (step > 0) {
                            if (req.sampling.is_pure_greedy()) {
                                next_tok = engine.decode_step_greedy(next_tok);
                            } else {
                                engine.decode_step(next_tok, logits);
                                next_tok = sampler.sample(logits, history);
                            }
                        }
                        if (tokenizer.is_eos(next_tok)) {
                            finish_reason = "stop";
                            break;
                        }
                        ++generated_n;
                        history.push_back(next_tok);
                        std::string delta = decoder.push(next_tok);
                        if (!delta.empty()) {
                            if (qwen3_split_v1) {
                                q3_v1.push(delta);
                            } else {
                                emit_v1_content(delta);
                            }
                            if (sse_disconnected) break;
                        }
                    }
                    std::string rem = decoder.flush();
                    if (!sse_disconnected) {
                        if (qwen3_split_v1) {
                            if (!rem.empty()) q3_v1.push(rem);
                            q3_v1.finish();
                        } else if (!rem.empty()) {
                            emit_v1_content(rem);
                        }
                    }
                    std::ostringstream done;
                    if (is_chat) {
                        done << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                             << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                             << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
                             << "data: [DONE]\n\n";
                    } else {
                        done << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                             << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                             << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
                             << "data: [DONE]\n\n";
                    }
                    (void)http_detail::send_str(cli, done.str());
                    (void)generated_n;
                } else {
                    std::string out_text;
                    std::string finish_reason = "length";
                    int generated_n = 0;
                    for (int step = 0; step < req.max_tokens; ++step) {
                        if (step > 0) {
                            if (req.sampling.is_pure_greedy()) {
                                next_tok = engine.decode_step_greedy(next_tok);
                            } else {
                                engine.decode_step(next_tok, logits);
                                next_tok = sampler.sample(logits, history);
                            }
                        }
                        if (tokenizer.is_eos(next_tok)) {
                            finish_reason = "stop";
                            break;
                        }
                        ++generated_n;
                        history.push_back(next_tok);
                        out_text += decoder.push(next_tok);
                    }
                    out_text += decoder.flush();
                    double total_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();

                    std::ostringstream js;
                    js << std::fixed << std::setprecision(2);
                    if (is_chat) {
                        std::string msg_reasoning;
                        std::string msg_content = out_text;
                        if (cfg.is_qwen3 && thinking_on) {
                            auto sp = split_qwen3_think_block(out_text, false);
                            msg_reasoning = std::move(sp.reasoning);
                            msg_content = std::move(sp.content);
                        }
                        js << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":" << created
                           << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                           << http_detail::json_esc(msg_content) << "\"";
                        if (!msg_reasoning.empty()) {
                            js << ",\"reasoning_content\":\"" << http_detail::json_esc(msg_reasoning) << "\"";
                        }
                        js << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                           << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                           << ",\"completion_tokens\":" << generated_n
                           << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                           << "\"timings\":{\"total_ms\":" << total_ms
                           << ",\"kv_prefix_reused_tokens\":0,\"thinking_enabled\":"
                           << (thinking_on ? "true" : "false") << "}}";
                    } else {
                        js << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":" << created
                           << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"text\":\"" << http_detail::json_esc(out_text)
                           << "\",\"finish_reason\":\"" << finish_reason << "\"}],"
                           << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                           << ",\"completion_tokens\":" << generated_n
                           << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                           << "\"timings\":{\"total_ms\":" << total_ms << ",\"kv_prefix_reused_tokens\":0}}";
                    }
                    http_detail::send_json_response(cli, 200, "OK", js.str());
                }
                close_socket(cli);
                continue;
            }

            http_detail::send_json_response(cli, 404, "Not Found", "{\"error\":\"Endpoint not found\"}");
        } catch (const std::exception& e) {
            http_detail::send_json_response(
                cli, 500, "Internal Server Error",
                std::string("{\"error\":\"") + http_detail::json_esc(e.what()) + "\"}");
        }
        close_socket(cli);
    }
    close_socket(srv);
}

}  // namespace slm
