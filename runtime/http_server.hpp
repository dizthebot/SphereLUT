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

    // SphereLUT v2 OpenAI response_format + CRANE + regex fields
    bool has_grammar = false;
    GrammarConfig grammar_cfg{};
};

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
            if (const auto* rv = item.find("role"); rv && rv->kind == JsonValue::Kind::String) msg.role = rv->str_val;
            if (const auto* cv = item.find("content"); cv && cv->kind == JsonValue::Kind::String) msg.content = cv->str_val;
            req.messages.push_back(std::move(msg));
        }
    }
    if (const auto* mt = root.find("max_tokens"); mt && mt->kind == JsonValue::Kind::Number) {
        req.max_tokens = std::clamp<int>(static_cast<int>(mt->num_val), 1, 8192);
    }
    if (const auto* mt2 = root.find("max_completion_tokens"); mt2 && mt2->kind == JsonValue::Kind::Number) {
        req.max_tokens = std::clamp<int>(static_cast<int>(mt2->num_val), 1, 8192);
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
    if (const auto* cr = root.find("crane"); cr && cr->kind == JsonValue::Kind::Bool) {
        req.grammar_cfg.crane = cr->bool_val;
    }
    if (const auto* mtt = root.find("max_think_tokens"); mtt && mtt->kind == JsonValue::Kind::Number) {
        req.grammar_cfg.max_think_tokens = std::clamp<int32_t>(static_cast<int32_t>(mtt->num_val), 0, 4096);
    }
    if (const auto* rx = root.find("regex"); rx && rx->kind == JsonValue::Kind::String && !rx->str_val.empty()) {
        req.has_grammar = true;
        req.grammar_cfg.regex_pattern = rx->str_val;
    }
    if (const auto* rf = root.find("response_format")) {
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
            if (!sch) sch = jso;  // accept direct schema object if nested "schema" omitted
            if (sch->kind != JsonValue::Kind::Object) {
                throw GrammarCompileError("response_format.json_schema.schema must be an object");
            }
            req.has_grammar = true;
            req.grammar_cfg.json_schema = grammar_detail::serialize_json_compact(*sch);
        } else if (rft->str_val == "json_object") {
            req.has_grammar = true;
            req.grammar_cfg.json_schema = "{\"type\":\"object\"}";
        } else if (rft->str_val == "text") {
            // Unconstrained text mode
        } else {
            throw GrammarCompileError("Unsupported response_format.type: " + rft->str_val);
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
              << ", kv=" << cfg.kv_mode << ", head=" << cfg.head_mode << ")\n"
              << "[spherelut-server] Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n"
              << std::flush;

    std::mutex eng_mu;
    uint64_t req_counter = 0;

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
                   << "\",\"head_mode\":\"" << http_detail::json_esc(cfg.head_mode) << "\"}";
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
                try {
                    req = http_detail::parse_openai_request(body, is_chat);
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

                std::string full_prompt = is_chat
                    ? tokenizer.format_chatml(req.messages, true)
                    : req.prompt;
                std::vector<int32_t> prompt_ids = tokenizer.encode(full_prompt, true);
                if (prompt_ids.empty()) {
                    int32_t bos = (tokenizer.im_start_id() >= 0) ? tokenizer.im_start_id() : 0;
                    prompt_ids.push_back(bos);
                }

                std::lock_guard<std::mutex> lk(eng_mu);
                uint64_t cid = ++req_counter;
                auto created = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::string comp_id = (is_chat ? "chatcmpl-" : "cmpl-") + std::to_string(cid);

                // Strictly isolate KV across requests!
                engine.reset_kv();
                if (cfg.draft_engine) cfg.draft_engine->reset_kv();

                const bool use_v2_decoder = req.has_grammar || cfg.default_draft_k > 0 || cfg.draft_engine != nullptr;

                if (use_v2_decoder) {
                    SpecDecodeConfig scfg;
                    scfg.draft_k = cfg.default_draft_k;
                    scfg.enable_jump_forward = cfg.enable_jump_forward;
                    scfg.ignore_eos = false;
                    SpecGrammarDecoder decoder_v2(
                        engine, cfg.draft_engine, &tokenizer,
                        req.has_grammar ? &compiled_grammar : nullptr,
                        req.sampling, scfg);

                    BpeTokenizer::StreamDecoder sdec(tokenizer, true);
                    auto t0 = std::chrono::steady_clock::now();

                    if (req.stream) {
                        http_detail::send_sse_headers(cli);
                        auto res = decoder_v2.generate(prompt_ids, req.max_tokens, [&](int32_t tid) {
                            std::string delta = sdec.push(tid);
                            if (!delta.empty()) {
                                std::ostringstream ch;
                                if (is_chat) {
                                    ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                       << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                       << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                       << http_detail::json_esc(delta) << "\"},\"finish_reason\":null}]}\n\n";
                                } else {
                                    ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                                       << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                       << "\",\"choices\":[{\"index\":0,\"text\":\""
                                       << http_detail::json_esc(delta) << "\",\"finish_reason\":null}]}\n\n";
                                }
                                (void)http_detail::send_str(cli, ch.str());
                            }
                        });
                        std::string rem = sdec.flush();
                        if (!rem.empty()) {
                            std::ostringstream ch;
                            if (is_chat) {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                   << http_detail::json_esc(rem) << "\"},\"finish_reason\":null}]}\n\n";
                            } else {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"text\":\""
                                   << http_detail::json_esc(rem) << "\",\"finish_reason\":null}]}\n\n";
                            }
                            (void)http_detail::send_str(cli, ch.str());
                        }
                        std::string finish_reason = res.stats.hit_eos ? "stop" : "length";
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
                    } else {
                        std::string out_text;
                        auto res = decoder_v2.generate(prompt_ids, req.max_tokens, [&](int32_t tid) {
                            out_text += sdec.push(tid);
                        });
                        out_text += sdec.flush();
                        double total_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        std::string finish_reason = res.stats.hit_eos ? "stop" : "length";
                        int generated_n = res.stats.tokens_generated;

                        std::ostringstream js;
                        js << std::fixed << std::setprecision(2);
                        if (is_chat) {
                            js << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":" << created
                               << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                               << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                               << http_detail::json_esc(out_text) << "\"},\"finish_reason\":\"" << finish_reason << "\"}],"
                               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                               << ",\"completion_tokens\":" << generated_n
                               << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                               << "\"timings\":{\"total_ms\":" << total_ms
                               << ",\"prefill_ms\":" << res.stats.prefill_ms
                               << ",\"decode_ms\":" << res.stats.decode_ms
                               << ",\"forced_jumped\":" << res.stats.forced_tokens_jumped
                               << ",\"draft_accepted\":" << res.stats.draft_tokens_accepted
                               << ",\"draft_proposed\":" << res.stats.draft_tokens_proposed
                               << ",\"crane_forced_cutoff\":" << (res.stats.crane_forced_cutoff ? "true" : "false")
                               << "}}";
                        } else {
                            js << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":" << created
                               << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                               << "\"choices\":[{\"index\":0,\"text\":\"" << http_detail::json_esc(out_text)
                               << "\",\"finish_reason\":\"" << finish_reason << "\"}],"
                               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                               << ",\"completion_tokens\":" << generated_n
                               << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                               << "\"timings\":{\"total_ms\":" << total_ms
                               << ",\"prefill_ms\":" << res.stats.prefill_ms
                               << ",\"decode_ms\":" << res.stats.decode_ms
                               << ",\"forced_jumped\":" << res.stats.forced_tokens_jumped
                               << ",\"draft_accepted\":" << res.stats.draft_tokens_accepted
                               << ",\"draft_proposed\":" << res.stats.draft_tokens_proposed << "}}";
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
                            std::ostringstream ch;
                            if (is_chat) {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                                   << http_detail::json_esc(delta) << "\"},\"finish_reason\":null}]}\n\n";
                            } else {
                                ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                                   << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                                   << "\",\"choices\":[{\"index\":0,\"text\":\""
                                   << http_detail::json_esc(delta) << "\",\"finish_reason\":null}]}\n\n";
                            }
                            if (!http_detail::send_str(cli, ch.str())) break;
                        }
                    }
                    std::string rem = decoder.flush();
                    if (!rem.empty()) {
                        std::ostringstream ch;
                        if (is_chat) {
                            ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                               << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                               << "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                               << http_detail::json_esc(rem) << "\"},\"finish_reason\":null}]}\n\n";
                        } else {
                            ch << "data: {\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":"
                               << created << ",\"model\":\"" << http_detail::json_esc(cfg.model_id)
                               << "\",\"choices\":[{\"index\":0,\"text\":\""
                               << http_detail::json_esc(rem) << "\",\"finish_reason\":null}]}\n\n";
                        }
                        (void)http_detail::send_str(cli, ch.str());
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
                        js << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":" << created
                           << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                           << http_detail::json_esc(out_text) << "\"},\"finish_reason\":\"" << finish_reason << "\"}],"
                           << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                           << ",\"completion_tokens\":" << generated_n
                           << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                           << "\"timings\":{\"total_ms\":" << total_ms << "}}";
                    } else {
                        js << "{\"id\":\"" << comp_id << "\",\"object\":\"text_completion\",\"created\":" << created
                           << ",\"model\":\"" << http_detail::json_esc(cfg.model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"text\":\"" << http_detail::json_esc(out_text)
                           << "\",\"finish_reason\":\"" << finish_reason << "\"}],"
                           << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                           << ",\"completion_tokens\":" << generated_n
                           << ",\"total_tokens\":" << (prompt_ids.size() + generated_n) << "},"
                           << "\"timings\":{\"total_ms\":" << total_ms << "}}";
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
