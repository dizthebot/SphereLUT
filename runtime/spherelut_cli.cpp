#include "bpe_tokenizer.hpp"
#include "grammar_engine.hpp"
#include "http_server.hpp"
#include "sampler.hpp"
#include "slm_format.hpp"
#include "spec_decoder.hpp"
#include "spherelut_avx512_decode.hpp"
#include "spherelut_cuda_engine.hpp"
#include "spherelut_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

std::vector<int32_t> parse_int_list(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

std::filesystem::path get_exe_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH * 4]{};
    DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
    if (n > 0) return std::filesystem::path(buf).parent_path();
#elif defined(__linux__)
    char buf[4096]{};
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            return std::filesystem::path(buf.c_str()).parent_path();
        }
    }
#endif
    return std::filesystem::current_path();
}

std::filesystem::path resolve_cu_path(const std::string& explicit_path) {
    if (!explicit_path.empty()) return std::filesystem::path(explicit_path);
    auto exe_dir = get_exe_dir();
    std::vector<std::filesystem::path> candidates = {
        exe_dir / "spherelut_sm89_decode.cu",
        exe_dir.parent_path() / "spherelut_sm89_decode.cu",
        std::filesystem::current_path() / "runtime" / "spherelut_sm89_decode.cu",
        std::filesystem::current_path() / "spherelut_sm89_decode.cu",
    };
    for (const auto& p : candidates) {
        if (std::filesystem::exists(p)) return p;
    }
    return candidates[0];
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += c;
    }
    return out;
}

struct TimingSummary {
    double median_tok_s = 0.0;
    double mean_tok_s = 0.0;
    double std_tok_s = 0.0;
    double median_ms = 0.0;
    std::vector<double> samples_tok_s;
};

TimingSummary summarize_timings(const std::vector<double>& times_s, int n_tokens) {
    TimingSummary ts;
    if (times_s.empty()) return ts;
    std::vector<double> tps;
    tps.reserve(times_s.size());
    for (double t : times_s) tps.push_back(static_cast<double>(n_tokens) / std::max(t, 1e-9));
    ts.samples_tok_s = tps;

    std::vector<double> sorted_tps = tps;
    std::sort(sorted_tps.begin(), sorted_tps.end());
    size_t mid = sorted_tps.size() / 2;
    ts.median_tok_s = (sorted_tps.size() % 2 == 1)
        ? sorted_tps[mid]
        : 0.5 * (sorted_tps[mid - 1] + sorted_tps[mid]);

    std::vector<double> sorted_t = times_s;
    std::sort(sorted_t.begin(), sorted_t.end());
    ts.median_ms = 1000.0 * ((sorted_t.size() % 2 == 1)
        ? sorted_t[mid]
        : 0.5 * (sorted_t[mid - 1] + sorted_t[mid]));

    double sum = std::accumulate(tps.begin(), tps.end(), 0.0);
    ts.mean_tok_s = sum / static_cast<double>(tps.size());
    double var = 0.0;
    for (double x : tps) var += (x - ts.mean_tok_s) * (x - ts.mean_tok_s);
    ts.std_tok_s = (tps.size() > 1) ? std::sqrt(var / static_cast<double>(tps.size() - 1)) : 0.0;
    return ts;
}

void write_text_atomic(const std::filesystem::path& path, const std::string& content) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    auto tmp = path;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw std::runtime_error("Failed to open output file for write: " + tmp.string());
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path);
    }
}

std::string read_text_file_or_inline(const std::string& val) {
    if (!val.empty() && val[0] == '@') {
        std::filesystem::path p(val.substr(1));
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) throw std::runtime_error("Failed to open file: " + p.string());
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return ss.str();
    }
    return val;
}

void print_usage(const char* prog) {
    std::cerr
        << "SphereLUT / Dual-Bent K(4) Standalone Zero-Python C++20 Runtime\n"
        << "Usage: " << prog << " [options]\n"
        << "  --model <file.slm>          Path to .slm model binary\n"
        << "  --backend cuda|cpu          Execution backend (default: cpu)\n"
        << "  --tokenizer <tokenizer.json> HuggingFace tokenizer.json (auto-discovered next to --model)\n"
        << "  --prompt <text>             UTF-8 text prompt (streams decoded tokens to stdout)\n"
        << "  --system <text>             System prompt (enables Qwen2.5 ChatML template with --prompt/--chat)\n"
        << "  --chat-template             Wrap --prompt in Qwen2.5 ChatML (<|im_start|>...<|im_end|>)\n"
        << "  --chat                      Interactive multi-turn ChatML REPL (persistent KV cache)\n"
        << "  --serve                     Run loopback OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        << "  --prefix-cache              Enable zero-VRAM single-slot LCP prefix KV reuse in --serve (opt-in)\n"
        << "  --stop <text>               Stop sequence (repeatable up to 4 times; works in --prompt/--chat)\n"
        << "  --host <ip>                 Bind address for --serve (default: 127.0.0.1)\n"
        << "  --port <N>                  Bind port for --serve (default: 8080)\n"
        << "  --tokenize-only             Encode --prompt (or stdin lines with --tokenize-stdin) and exit\n"
        << "  --prompt-ids 151644,...     Comma-separated input token IDs (JSON benchmark/parity mode)\n"
        << "  --n-predict <N>             Number of tokens to generate (default: 16; 256 for --prompt/--chat)\n"
        << "  --temp <float>              Sampling temperature (default: 0.0 = exact greedy)\n"
        << "  --top-k <N>                 Top-K sampling cap (default: 40)\n"
        << "  --top-p <float>             Top-P nucleus probability (default: 0.95)\n"
        << "  --repeat-penalty <float>    Repetition penalty (default: 1.0)\n"
        << "  --seed <N>                  RNG seed for sampling (default: 42)\n"
        << "  --ignore-eos                Do not stop early on <|im_end|>/<|endoftext|> in --prompt mode\n"
        << "  --dump-logits <bin>         Write post-prefill FP32 [vocab_size] logits to binary file\n"
        << "  --kv-mode fp16|kvhist20     KV cache mode (default: fp16)\n"
        << "  --head-mode fp16|mips10     lm_head mode (default: fp16)\n"
        << "  --draft-head-mode auto|fp16|mips10 Draft lm_head mode (default: auto)\n"
        << "  --draft-stages <d>          2D self-speculation stage prefix d in [1..S-1] (0=off)\n"
        << "  --draft-layers <L>          2D self-speculation active draft layer count (0=all)\n"
        << "  --draft-k <K>               Speculative draft steps K per verify batch (0=off)\n"
        << "  --draft-kappa <rms|ones|F>  Prefix RMS rescaler mode or float value (default: rms)\n"
        << "  --draft-model <file.slm>    Optional separate draft .slm (SpeculativePairEngine)\n"
        << "  --json-schema <json|@file>  JSON-Schema constrained decoding (Byte-DFA + Canonical BPE)\n"
        << "  --regex <pattern>           Regular-expression constrained decoding\n"
        << "  --thinking auto|on|off      Qwen3 thinking mode (default: auto; ON free chat, OFF tools/JSON)\n"
        << "  --crane                     Enable CRANE <think>...</think> phased reasoning\n"
        << "  --max-think-tokens <N>      Deterministic Jump-Forward </think> cutoff (default: 256)\n"
        << "  --no-jump-forward           Disable |M(s)|==1 Jump-Forward (parity/ablation)\n"
        << "  --no-sparse-lm-head         Disable v2 sparse BF16 lm_head (v1.1 baseline ablation)\n"
        << "  --force-immediate-prefill   Force Case A Immediate-Prefill F over Fused F+D (ablation)\n"
        << "  --grammar-check             Compile grammar + run CPU canonical-BPE self-check and exit\n"
        << "  --verify-gemm-parity        Compare sequential GEMV vs batched verify GEMM logits\n"
        << "  --batch-prompts <file.jsonl> Evaluate JSONL batch of prompts reusing loaded engine\n"
        << "  --debug-perturb-gamma <F>   Negative-control: perturb stage-0 gamma by F\n"
        << "  --debug-rollback-offset <N> Negative-control: inject KV rollback offset N\n"
        << "  --debug-ratio-mismatch      Negative-control: unnormalized Q_raw ratio mismatch\n"
        << "  --lut-mode auto|fp32|i16|i8 CPU LUT mode (default: auto=i16 VPERMI2W)\n"
        << "  --prefill-mode auto|wmma|lut GPU prefill mode (default: auto=WMMA for BT>=32)\n"
        << "  --verify-sha256             Enforce SHA-256 verification on load (default: ON)\n"
        << "  --no-verify-sha256          Skip SHA-256 verification (dev only)\n"
        << "  --threads <N>               CPU thread count (default: 8)\n"
        << "  --max-context <N>           KV cache capacity (default: auto)\n"
        << "  --no-cuda-graph             Disable CUDA Graph capture on GPU\n"
        << "  --cu-path <path>            Explicit path to spherelut_sm89_decode.cu\n"
        << "  --compile-only              Compile sm_89 CUDA kernels via NVRTC on CPU (zero GPU) and exit\n"
        << "  --layer0-debug <proj>       Run Layer-0 single-projection debug (q|k|v|o|gate|up|down)\n"
        << "  --x-bin <in.bin>            Input FP32 vector for --layer0-debug\n"
        << "  --y-bin <out.bin>           Output FP32 vector for --layer0-debug\n"
        << "  --bench                     Run throughput benchmark suite\n"
        << "  --contexts 128,1024,...     Context lengths for --bench (default: 128,1024,4096)\n"
        << "  --tg <N>                    Generated tokens per bench trial (default: 128)\n"
        << "  --pp <N>                    Prompt prefill tokens per bench trial (default: 512)\n"
        << "  --repeats <N>               Timed repeats per config (default: 5)\n"
        << "  --json <out.json>           Write structured JSON report\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model_path;
        std::string backend = "cpu";
        std::string tokenizer_path;
        std::string prompt_text;
        std::string system_prompt;
        std::string prompt_ids_str;
        std::string dump_logits_path;
        std::string cu_path_str;
        std::string json_out_path;
        std::string layer0_proj;
        std::string x_bin_path;
        std::string y_bin_path;
        std::string contexts_str = "128,1024,4096";
        std::string serve_host = "127.0.0.1";
        int serve_port = 8080;
        std::string draft_model_path;
        std::string json_schema_arg;
        std::string regex_arg;
        std::string batch_prompts_path;
        bool crane_mode = false;
        int max_think_tokens = 256;
        bool explicit_max_think_tokens = false;
        slm::ThinkingMode thinking_mode = slm::ThinkingMode::Auto;
        bool grammar_check = false;
        bool verify_gemm_parity = false;

        slm::RunOptions opts;
        slm::SamplingParams sampling;
        slm::SpecDecodeConfig spec_cfg;
        int n_predict = 16;
        bool explicit_n_predict = false;
        bool has_prompt_text = false;
        bool chat_template = false;
        bool chat_repl = false;
        bool serve_mode = false;
        bool serve_prefix_cache = false;
        bool tokenize_only = false;
        bool tokenize_stdin = false;
        bool ignore_eos = false;
        bool verify_sha256 = true;
        bool compile_only = false;
#ifdef SPHERELUT_DEFAULT_BENCH
        bool bench_mode = true;
#else
        bool bench_mode = false;
#endif
        int bench_tg = 128;
        int bench_pp = 512;
        int bench_repeats = 5;
        bool explicit_max_ctx = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto need_val = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
                return argv[++i];
            };
            if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
            else if (arg == "--model") model_path = need_val("--model");
            else if (arg == "--backend") backend = need_val("--backend");
            else if (arg == "--tokenizer") tokenizer_path = need_val("--tokenizer");
            else if (arg == "--prompt") { prompt_text = need_val("--prompt"); has_prompt_text = true; }
            else if (arg == "--system") { system_prompt = need_val("--system"); chat_template = true; }
            else if (arg == "--chat-template") chat_template = true;
            else if (arg == "--chat") { chat_repl = true; chat_template = true; }
            else if (arg == "--serve") serve_mode = true;
            else if (arg == "--prefix-cache") serve_prefix_cache = true;
            else if (arg == "--stop") {
                std::string sv = need_val("--stop");
                if (sv.empty()) throw std::runtime_error("--stop requires a non-empty string");
                if (spec_cfg.stop_strings.size() >= 4) throw std::runtime_error("--stop supports at most 4 sequences");
                spec_cfg.stop_strings.push_back(std::move(sv));
            }
            else if (arg == "--host") serve_host = need_val("--host");
            else if (arg == "--port") serve_port = std::stoi(need_val("--port"));
            else if (arg == "--tokenize-only") tokenize_only = true;
            else if (arg == "--tokenize-stdin") { tokenize_only = true; tokenize_stdin = true; }
            else if (arg == "--prompt-ids") prompt_ids_str = need_val("--prompt-ids");
            else if (arg == "--n-predict") { n_predict = std::stoi(need_val("--n-predict")); explicit_n_predict = true; }
            else if (arg == "--temp") sampling.temperature = std::stof(need_val("--temp"));
            else if (arg == "--top-k") sampling.top_k = std::stoi(need_val("--top-k"));
            else if (arg == "--top-p") sampling.top_p = std::stof(need_val("--top-p"));
            else if (arg == "--repeat-penalty") sampling.repeat_penalty = std::stof(need_val("--repeat-penalty"));
            else if (arg == "--seed") sampling.seed = std::stoull(need_val("--seed"));
            else if (arg == "--ignore-eos") ignore_eos = true;
            else if (arg == "--dump-logits") dump_logits_path = need_val("--dump-logits");
            else if (arg == "--kv-mode") opts.kv_mode = need_val("--kv-mode");
            else if (arg == "--head-mode") opts.head_mode = need_val("--head-mode");
            else if (arg == "--draft-head-mode") opts.draft_head_mode = need_val("--draft-head-mode");
            else if (arg == "--draft-stages") opts.draft_stages = std::stoi(need_val("--draft-stages"));
            else if (arg == "--draft-layers") opts.draft_layers = std::stoi(need_val("--draft-layers"));
            else if (arg == "--draft-k") spec_cfg.draft_k = std::stoi(need_val("--draft-k"));
            else if (arg == "--draft-kappa") {
                std::string kv = need_val("--draft-kappa");
                if (kv == "rms" || kv == "ones") {
                    opts.draft_kappa_mode = kv;
                } else {
                    opts.draft_kappa_mode = "custom";
                    opts.draft_kappa_custom = std::stof(kv);
                }
            }
            else if (arg == "--draft-model") draft_model_path = need_val("--draft-model");
            else if (arg == "--json-schema") json_schema_arg = read_text_file_or_inline(need_val("--json-schema"));
            else if (arg == "--regex") regex_arg = need_val("--regex");
            else if (arg == "--thinking") {
                std::string tv = need_val("--thinking");
                if (tv == "auto") thinking_mode = slm::ThinkingMode::Auto;
                else if (tv == "on") thinking_mode = slm::ThinkingMode::On;
                else if (tv == "off") thinking_mode = slm::ThinkingMode::Off;
                else throw std::runtime_error("Unsupported --thinking mode: " + tv + " (expected auto, on, or off)");
            }
            else if (arg == "--crane") crane_mode = true;
            else if (arg == "--max-think-tokens") {
                max_think_tokens = std::stoi(need_val("--max-think-tokens"));
                explicit_max_think_tokens = true;
            }
            else if (arg == "--no-jump-forward") spec_cfg.enable_jump_forward = false;
            else if (arg == "--no-sparse-lm-head") spec_cfg.enable_sparse_lm_head = false;
            else if (arg == "--force-immediate-prefill") spec_cfg.force_immediate_prefill = true;
            else if (arg == "--grammar-check") grammar_check = true;
            else if (arg == "--verify-gemm-parity") verify_gemm_parity = true;
            else if (arg == "--batch-prompts") batch_prompts_path = need_val("--batch-prompts");
            else if (arg == "--debug-perturb-gamma") opts.debug_perturb_gamma = std::stof(need_val("--debug-perturb-gamma"));
            else if (arg == "--debug-rollback-offset") spec_cfg.debug_rollback_offset = std::stoi(need_val("--debug-rollback-offset"));
            else if (arg == "--debug-ratio-mismatch") spec_cfg.debug_ratio_mismatch = true;
            else if (arg == "--lut-mode") opts.lut_mode = need_val("--lut-mode");
            else if (arg == "--prefill-mode") opts.prefill_mode = need_val("--prefill-mode");
            else if (arg == "--verify-sha256") verify_sha256 = true;
            else if (arg == "--no-verify-sha256") verify_sha256 = false;
            else if (arg == "--threads") opts.num_threads = std::stoi(need_val("--threads"));
            else if (arg == "--max-context") { opts.max_context = std::stoi(need_val("--max-context")); explicit_max_ctx = true; }
            else if (arg == "--no-cuda-graph") opts.use_cuda_graphs = false;
            else if (arg == "--cu-path") cu_path_str = need_val("--cu-path");
            else if (arg == "--compile-only") compile_only = true;
            else if (arg == "--layer0-debug") layer0_proj = need_val("--layer0-debug");
            else if (arg == "--x-bin") x_bin_path = need_val("--x-bin");
            else if (arg == "--y-bin") y_bin_path = need_val("--y-bin");
            else if (arg == "--bench") bench_mode = true;
            else if (arg == "--contexts") contexts_str = need_val("--contexts");
            else if (arg == "--tg") bench_tg = std::stoi(need_val("--tg"));
            else if (arg == "--pp") bench_pp = std::stoi(need_val("--pp"));
            else if (arg == "--repeats") bench_repeats = std::stoi(need_val("--repeats"));
            else if (arg == "--json") json_out_path = need_val("--json");
            else if (arg == "--verbose") opts.verbose = true;
            else throw std::runtime_error("Unknown CLI argument: " + arg);
        }

        // Pure-CPU BPE Tokenizer verification mode (ZERO model or GPU needed!)
        if (tokenize_only) {
            if (tokenizer_path.empty()) throw std::runtime_error("--tokenize-only requires --tokenizer <tokenizer.json>");
            slm::BpeTokenizer tok;
            tok.load(std::filesystem::path(tokenizer_path));
            auto emit_one = [&](const std::string& text) {
                auto ids = tok.encode(text, true);
                auto dec = tok.decode(ids, false);
                std::cout << "{\"ids\":[";
                for (size_t k = 0; k < ids.size(); ++k) {
                    if (k > 0) std::cout << ",";
                    std::cout << ids[k];
                }
                std::cout << "],\"decoded\":\"" << slm::http_detail::json_esc(dec) << "\"}\n";
            };
            if (tokenize_stdin) {
                // Protocol: each line is a JSON-encoded string literal so newlines/tabs/unicode round-trip cleanly!
                std::string line;
                while (std::getline(std::cin, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.empty()) continue;
                    slm::detail::JsonCursor cur(line);
                    std::string s = cur.parse_string();
                    emit_one(s);
                }
            } else {
                emit_one(prompt_text);
            }
            return 0;
        }

        // Pure-CPU Grammar Compilation + Canonical BPE Self-Check mode (ZERO model or GPU needed!)
        if (grammar_check) {
            if (tokenizer_path.empty()) throw std::runtime_error("--grammar-check requires --tokenizer <tokenizer.json>");
            slm::BpeTokenizer tok;
            tok.load(std::filesystem::path(tokenizer_path));
            slm::GrammarConfig gcfg;
            gcfg.json_schema = json_schema_arg;
            gcfg.regex_pattern = regex_arg;
            gcfg.crane = crane_mode;
            gcfg.max_think_tokens = max_think_tokens;
            auto t0 = std::chrono::steady_clock::now();
            auto g = slm::CompiledGrammar::compile(tok, gcfg);
            double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // Compute initial Jump-Forward chain and optionally verify --prompt string acceptance & canonicality
            slm::GrammarState st = g.initial_state();
            std::vector<int32_t> init_forced;
            slm::CompiledGrammar::MaskQuery mq;
            g.query_allowed(st, mq, false);
            int init_allowed_cnt = mq.unconstrained ? -1 : static_cast<int>(mq.allowed.size());
            while (!mq.unconstrained && mq.allowed.size() == 1 && init_forced.size() < 64) {
                int32_t ft = mq.allowed[0];
                if (tok.is_eos(ft)) break;
                init_forced.push_back(ft);
                st = g.step(st, ft);
                g.query_allowed(st, mq, false);
            }

            // Deterministic seeded random walk over legal canonical tokens to prove 0 dead ends & 100% canonicality
            std::mt19937_64 walk_rng(sampling.seed);
            slm::GrammarState ws = g.initial_state();
            std::vector<int32_t> walk_ids;
            std::vector<int32_t> json_ids;
            bool walk_ok = false;
            bool walk_dead_end = false;
            int max_steps = explicit_n_predict ? n_predict : 96;
            for (int step = 0; step < max_steps; ++step) {
                slm::CompiledGrammar::MaskQuery wmq;
                g.query_allowed(ws, wmq, false);
                if (wmq.unconstrained) {
                    if (ws.phase == slm::CranePhase::FreeAfterThink && step >= 6 && g.eos_id() >= 0) {
                        walk_ok = true;
                        break;
                    }
                    int32_t pick = (step % 2 == 0) ? 9520 : 220;  // "step", " "
                    if (pick >= tok.vocab_size()) pick = 16;
                    walk_ids.push_back(pick);
                    ws = g.step(ws, pick);
                    continue;
                }
                if (wmq.allowed.empty()) { walk_dead_end = true; break; }
                // Explore randomly for first 6 JSON tokens, then steer strictly toward DFA accepting state
                // so unbounded schemas ({"type":"string"}, {"type":"array"}, {"type":"object"}) terminate cleanly!
                int32_t pick = wmq.allowed[walk_rng() % wmq.allowed.size()];
                if (step >= 6 && std::binary_search(wmq.allowed.begin(), wmq.allowed.end(), g.eos_id())) {
                    pick = g.eos_id();
                } else if (step >= 6 && wmq.allowed.size() > 1) {
                    int32_t best_d = 10000000;
                    int32_t best_t = pick;
                    for (int32_t cand : wmq.allowed) {
                        if (tok.is_eos(cand)) { best_d = -1; best_t = cand; break; }
                        auto ns_c = g.step(ws, cand);
                        int32_t d = g.state_dist_to_accept(ns_c.dfa_state);
                        if (d < best_d) { best_d = d; best_t = cand; }
                    }
                    pick = best_t;
                } else if (wmq.allowed.size() > 1 && pick == g.eos_id()) {
                    pick = wmq.allowed[0];
                }
                if (tok.is_eos(pick)) { walk_ok = true; break; }
                walk_ids.push_back(pick);
                if (ws.phase == slm::CranePhase::DirectGrammar || ws.phase == slm::CranePhase::InJson) {
                    json_ids.push_back(pick);
                }
                ws = g.step(ws, pick);
            }
            std::string walk_text = tok.decode(walk_ids, true);
            std::string json_text = tok.decode(json_ids, true);
            auto re_enc = tok.encode(json_text, false);
            bool canonical_exact = (re_enc == json_ids);
            bool dfa_valid = (g.num_dfa_states() > 0) ? g.dfa_accepts(json_text) : walk_ok;

            bool prompt_accepted = (has_prompt_text && g.num_dfa_states() > 0) ? g.dfa_accepts(prompt_text) : true;
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"status\":\"ok\",\"dfa_states\":" << g.num_dfa_states()
                      << ",\"compile_ms\":" << compile_ms
                      << ",\"init_allowed\":" << init_allowed_cnt
                      << ",\"init_forced_len\":" << init_forced.size()
                      << ",\"init_forced_text\":\"" << slm::http_detail::json_esc(tok.decode(init_forced, true)) << "\""
                      << ",\"walk_ok\":" << (walk_ok ? "true" : "false")
                      << ",\"walk_dead_end\":" << (walk_dead_end ? "true" : "false")
                      << ",\"walk_canonical_exact\":" << (canonical_exact ? "true" : "false")
                      << ",\"walk_dfa_valid\":" << (dfa_valid ? "true" : "false")
                      << ",\"walk_text\":\"" << slm::http_detail::json_esc(walk_text) << "\""
                      << ",\"walk_json\":\"" << slm::http_detail::json_esc(json_text) << "\""
                      << ",\"prompt_accepted\":" << (prompt_accepted ? "true" : "false")
                      << "}\n";
            return 0;
        }

        // Pure-CPU NVRTC 13.0 sm_89 compilation verification (ZERO GPU allocation!)
        if (compile_only) {
            auto cu_p = resolve_cu_path(cu_path_str);
            auto t0 = std::chrono::steady_clock::now();
            std::string log;
            auto cubin = slm::compile_sm89_cubin_nvrtc(cu_p, &log);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "{\"status\":\"ok\",\"cu_path\":\"" << json_escape(cu_p.string())
                      << "\",\"cubin_bytes\":" << cubin.size()
                      << ",\"compile_ms\":" << std::fixed << std::setprecision(2) << ms << "}\n";
            if (!log.empty() && log.find_first_not_of(" \r\n\t\0") != std::string::npos) {
                std::cerr << "[nvrtc log]\n" << log << "\n";
            }
            return 0;
        }

        if (model_path.empty()) {
            print_usage(argv[0]);
            throw std::runtime_error("--model <file.slm> is required");
        }

        // Open and SHA-256 verify .slm model
        auto t_open0 = std::chrono::steady_clock::now();
        slm::SlmFile slm_file;
        slm_file.open(std::filesystem::path(model_path), verify_sha256);
        double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open0).count();
        const auto& hdr = slm_file.header();

        // Optional BPE tokenizer load for --prompt, --chat, --serve, --json-schema, --regex, --batch-prompts
        const bool has_structured_grammar_cli = !json_schema_arg.empty() || !regex_arg.empty();
        const bool need_tokenizer = has_prompt_text || chat_repl || serve_mode || has_structured_grammar_cli
                                 || crane_mode || !batch_prompts_path.empty() || !tokenizer_path.empty();
        slm::BpeTokenizer tokenizer;
        if (need_tokenizer) {
            std::filesystem::path tp = tokenizer_path.empty()
                ? slm::BpeTokenizer::discover_tokenizer_path(std::filesystem::path(model_path))
                : std::filesystem::path(tokenizer_path);
            if (tp.empty()) {
                throw std::runtime_error(
                    "Could not locate tokenizer.json next to --model. Download Qwen2.5/Qwen3 tokenizer.json and pass --tokenizer <path>");
            }
            tokenizer.load(tp);
#ifdef _WIN32
            SetConsoleOutputCP(CP_UTF8);
#endif
        }

        const bool is_qwen3 = slm_file.is_qwen3()
            || (tokenizer.is_loaded() && tokenizer.has_native_think_tokens());

        auto resolve_cli_thinking = [&](bool has_structured_constraint, bool req_crane) -> bool {
            if (!is_qwen3) return false;
            if (req_crane) return true;
            if (thinking_mode == slm::ThinkingMode::On) return true;
            if (thinking_mode == slm::ThinkingMode::Off) return false;
            return !has_structured_constraint;
        };

        const bool cli_thinking_on = resolve_cli_thinking(has_structured_grammar_cli, crane_mode);
        const bool cli_free_think_budget = !has_structured_grammar_cli
            && (crane_mode || (is_qwen3 && cli_thinking_on && explicit_max_think_tokens));
        const bool has_grammar_cli = has_structured_grammar_cli || cli_free_think_budget;

        // Compile CLI grammar BEFORE loading weights so invalid schemas fail fast!
        slm::CompiledGrammar cli_grammar;
        if (has_grammar_cli) {
            slm::GrammarConfig gcfg;
            gcfg.json_schema = json_schema_arg;
            gcfg.regex_pattern = regex_arg;
            gcfg.crane = has_structured_grammar_cli ? (crane_mode || cli_thinking_on) : true;
            gcfg.max_think_tokens = max_think_tokens;
            cli_grammar = slm::CompiledGrammar::compile(tokenizer, gcfg);
        }

        if ((has_prompt_text || chat_repl) && !explicit_n_predict) {
            n_predict = 256;
        }

        // Determine max_context cleanly
        std::vector<int32_t> bench_contexts;
        std::vector<int32_t> prompt_ids;
        if (bench_mode) {
            bench_contexts = parse_int_list(contexts_str);
            int max_c = std::max(bench_pp + bench_tg + 64, 512);
            for (int c : bench_contexts) max_c = std::max(max_c, c + bench_tg + 64);
            if (!explicit_max_ctx) opts.max_context = max_c;
        } else if (!layer0_proj.empty()) {
            if (!explicit_max_ctx) opts.max_context = 64;
        } else if (chat_repl || serve_mode) {
            if (!explicit_max_ctx) opts.max_context = 4096;
        } else if (!batch_prompts_path.empty()) {
            if (!explicit_max_ctx) opts.max_context = 2048;
        } else if (has_prompt_text) {
            std::string formatted = prompt_text;
            if (chat_template) {
                std::vector<slm::ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, {}, "", ""});
                else msgs.push_back({"system", "You are a helpful assistant.", {}, "", ""});
                msgs.push_back({"user", prompt_text, {}, "", ""});
                slm::ChatTemplateOptions ct_opts{is_qwen3, cli_thinking_on};
                formatted = tokenizer.format_chatml(msgs, true, ct_opts);
            }
            prompt_ids = tokenizer.encode(formatted, true);
            if (prompt_ids.empty()) prompt_ids.push_back(151644 % static_cast<int>(hdr.vocab_size));
            if (!explicit_max_ctx) {
                opts.max_context = std::max(512, static_cast<int>(prompt_ids.size()) + n_predict + 64);
            }
        } else {
            prompt_ids = prompt_ids_str.empty() ? std::vector<int32_t>{151644 % static_cast<int>(hdr.vocab_size)} : parse_int_list(prompt_ids_str);
            if (!explicit_max_ctx) {
                opts.max_context = std::max(256, static_cast<int>(prompt_ids.size()) + n_predict + 64);
            }
        }

        slm::RunOptions target_opts = opts;
        if (!draft_model_path.empty() && opts.draft_stages == 0) {
            // Separate --draft-model owns --draft-head-mode; target only verifies with its own head_mode.
            target_opts.draft_head_mode = "auto";
        }
        std::unique_ptr<slm::InferenceEngine> engine;
        if (backend == "cpu") {
            engine = std::make_unique<slm::CpuAvx512Engine>(slm_file, target_opts);
        } else if (backend == "cuda") {
            auto cu_p = resolve_cu_path(cu_path_str);
            engine = std::make_unique<slm::CudaSm89Engine>(slm_file, target_opts, cu_p);
        } else {
            throw std::runtime_error("Unsupported --backend: " + backend + " (expected cpu or cuda)");
        }

        // Optional Branch-1C SpeculativePairEngine separate draft .slm
        slm::SlmFile draft_slm_file;
        std::unique_ptr<slm::InferenceEngine> draft_engine;
        if (!draft_model_path.empty()) {
            draft_slm_file.open(std::filesystem::path(draft_model_path), verify_sha256);
            slm::RunOptions draft_opts = opts;
            draft_opts.draft_stages = 0;  // draft engine runs unsplit full-stage lightweight model!
            draft_opts.draft_layers = 0;
            draft_opts.debug_perturb_gamma = 0.0f;
            if (opts.draft_head_mode != "auto") {
                draft_opts.head_mode = opts.draft_head_mode;
            }
            if (draft_opts.kv_mode == "kvhist20" &&
                (draft_slm_file.header().head_dim != 128 || !(draft_slm_file.header().flags & slm::kFlagHasKvHist))) {
                draft_opts.kv_mode = "fp16";
            }
            if (backend == "cpu") {
                draft_engine = std::make_unique<slm::CpuAvx512Engine>(draft_slm_file, draft_opts);
            } else {
                auto cu_p = resolve_cu_path(cu_path_str);
                draft_engine = std::make_unique<slm::CudaSm89Engine>(draft_slm_file, draft_opts, cu_p);
            }
            slm::validate_speculative_pair_contract(*engine, *draft_engine,
                tokenizer.is_loaded() ? &tokenizer : nullptr,
                tokenizer.is_loaded() ? &tokenizer : nullptr);
        }

        auto st = engine->stats();
        if (draft_engine) {
            auto dst = draft_engine->stats();
            st.active_mem_gib += dst.active_mem_gib;
            st.peak_vram_gib += dst.peak_vram_gib;
            st.kv_mem_mib += dst.kv_mem_mib;
        }

        // Mode A2: GEMV vs Batched Verify GEMM Logit Parity Check
        if (verify_gemm_parity) {
            if (prompt_ids.size() < 2) {
                throw std::runtime_error("--verify-gemm-parity requires >= 2 --prompt-ids");
            }
            // Sequential single-step decode (GEMV) reference
            engine->reset_kv();
            std::vector<std::vector<float>> ref_logits(prompt_ids.size());
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                engine->decode_step(prompt_ids[i], ref_logits[i]);
            }
            // Batched verify_batch_logits (GEMM)
            engine->reset_kv();
            std::vector<uint8_t> need_all(prompt_ids.size(), 1);
            std::vector<const std::vector<int32_t>*> no_masks(prompt_ids.size(), nullptr);
            std::vector<std::vector<float>> batch_logits;
            std::vector<std::vector<int32_t>> batch_cands;
            engine->verify_batch_logits(prompt_ids, need_all, no_masks, batch_logits, batch_cands, true);

            double max_abs_diff = 0.0;
            int argmax_mismatches = 0;
            std::vector<double> per_tok_diff(prompt_ids.size(), 0.0);
            for (size_t i = 0; i < prompt_ids.size(); ++i) {
                int32_t r_id = 0, b_id = 0;
                float r_max = -1e30f, b_max = -1e30f;
                for (size_t v = 0; v < ref_logits[i].size(); ++v) {
                    double d = std::fabs(static_cast<double>(ref_logits[i][v]) - static_cast<double>(batch_logits[i][v]));
                    if (d > per_tok_diff[i]) per_tok_diff[i] = d;
                    if (d > max_abs_diff) max_abs_diff = d;
                    if (ref_logits[i][v] > r_max) { r_max = ref_logits[i][v]; r_id = static_cast<int32_t>(v); }
                    if (batch_logits[i][v] > b_max) { b_max = batch_logits[i][v]; b_id = static_cast<int32_t>(v); }
                }
                if (r_id != b_id) ++argmax_mismatches;
            }
            std::cout << std::scientific << std::setprecision(6)
                      << "{\"status\":\"ok\",\"n_tokens\":" << prompt_ids.size()
                      << ",\"max_abs_logit_diff\":" << max_abs_diff
                      << ",\"argmax_mismatches\":" << argmax_mismatches
                      << ",\"per_tok_diff\":[";
            for (size_t i = 0; i < per_tok_diff.size(); ++i) {
                if (i > 0) std::cout << ",";
                std::cout << per_tok_diff[i];
            }
            std::cout << "],\"peak_vram_gib\":" << std::fixed << std::setprecision(4) << st.peak_vram_gib
                      << "}\n";
            return 0;
        }

        // Mode A3: Batch JSONL Prompt Runner (reuses loaded model across N prompts with clean reset_kv()!)
        if (!batch_prompts_path.empty()) {
            std::ifstream ifs(batch_prompts_path);
            if (!ifs) throw std::runtime_error("Failed to open --batch-prompts: " + batch_prompts_path);
            std::ostringstream out_lines;
            std::string line;
            int row_idx = 0;
            while (std::getline(ifs, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                auto jrow = slm::grammar_detail::parse_json_strict(line);
                if (jrow.kind != slm::JsonValue::Kind::Object) continue;

                slm::CompiledGrammar row_g;
                const slm::CompiledGrammar* gptr = has_grammar_cli ? &cli_grammar : nullptr;
                slm::GrammarConfig rgcfg;
                bool has_rg = false;
                if (const auto* js = jrow.find("json_schema")) {
                    if (js->kind == slm::JsonValue::Kind::String && !js->str_val.empty()) {
                        rgcfg.json_schema = js->str_val;
                        has_rg = true;
                    } else if (js->kind == slm::JsonValue::Kind::Object) {
                        rgcfg.json_schema = slm::grammar_detail::serialize_json_compact(*js);
                        has_rg = true;
                    }
                }
                if (const auto* rx = jrow.find("regex"); rx && rx->kind == slm::JsonValue::Kind::String && !rx->str_val.empty()) {
                    rgcfg.regex_pattern = rx->str_val;
                    has_rg = true;
                }
                if (const auto* cr = jrow.find("crane"); cr && cr->kind == slm::JsonValue::Kind::Bool) {
                    rgcfg.crane = cr->bool_val;
                    if (rgcfg.crane) has_rg = true;
                }
                if (const auto* mt = jrow.find("max_think_tokens"); mt && mt->kind == slm::JsonValue::Kind::Number) {
                    rgcfg.max_think_tokens = static_cast<int32_t>(mt->num_val);
                }
                bool row_thinking = resolve_cli_thinking(
                    !rgcfg.json_schema.empty() || !rgcfg.regex_pattern.empty(), rgcfg.crane);
                if (const auto* et = jrow.find("enable_thinking"); et && et->kind == slm::JsonValue::Kind::Bool) {
                    row_thinking = et->bool_val;
                }
                if (is_qwen3 && row_thinking && (!rgcfg.json_schema.empty() || !rgcfg.regex_pattern.empty())) {
                    rgcfg.crane = true;
                    has_rg = true;
                } else if (is_qwen3 && row_thinking && jrow.find("max_think_tokens") != nullptr) {
                    rgcfg.crane = true;
                    has_rg = true;
                } else if (is_qwen3 && !row_thinking) {
                    rgcfg.crane = false;
                }
                if (has_rg) {
                    row_g = slm::CompiledGrammar::compile(tokenizer, rgcfg);
                    gptr = &row_g;
                }

                std::vector<int32_t> pids;
                if (const auto* iv = jrow.find("prompt_ids"); iv && iv->kind == slm::JsonValue::Kind::Array) {
                    for (const auto& x : iv->arr_val) pids.push_back(static_cast<int32_t>(x.int_val));
                } else if (const auto* pv = jrow.find("prompt"); pv && pv->kind == slm::JsonValue::Kind::String) {
                    std::string ptxt = pv->str_val;
                    if (const auto* ct = jrow.find("chat_template"); ct && ct->kind == slm::JsonValue::Kind::Bool && ct->bool_val) {
                        std::string sys = "You are a helpful assistant.";
                        if (const auto* sv = jrow.find("system"); sv && sv->kind == slm::JsonValue::Kind::String) sys = sv->str_val;
                        slm::ChatTemplateOptions ct_opts{is_qwen3, row_thinking};
                        ptxt = tokenizer.format_chatml(
                            {{"system", sys, {}, "", ""}, {"user", ptxt, {}, "", ""}}, true, ct_opts);
                    }
                    pids = tokenizer.encode(ptxt, true);
                }
                if (pids.empty()) pids.push_back(151644 % static_cast<int>(hdr.vocab_size));

                int row_npred = n_predict;
                if (const auto* np = jrow.find("n_predict"); np && np->kind == slm::JsonValue::Kind::Number) {
                    row_npred = static_cast<int>(np->num_val);
                }
                slm::SamplingParams row_samp = sampling;
                if (const auto* tv = jrow.find("temp"); tv && tv->kind == slm::JsonValue::Kind::Number) row_samp.temperature = static_cast<float>(tv->num_val);
                if (const auto* tk = jrow.find("top_k"); tk && tk->kind == slm::JsonValue::Kind::Number) row_samp.top_k = static_cast<int>(tk->num_val);
                if (const auto* tp = jrow.find("top_p"); tp && tp->kind == slm::JsonValue::Kind::Number) row_samp.top_p = static_cast<float>(tp->num_val);
                if (const auto* rp = jrow.find("repeat_penalty"); rp && rp->kind == slm::JsonValue::Kind::Number) row_samp.repeat_penalty = static_cast<float>(rp->num_val);
                if (const auto* sd = jrow.find("seed"); sd && sd->kind == slm::JsonValue::Kind::Number) row_samp.seed = static_cast<uint64_t>(sd->int_val);

                slm::SpecDecodeConfig row_scfg = spec_cfg;
                row_scfg.ignore_eos = ignore_eos;
                if (const auto* ie = jrow.find("ignore_eos"); ie && ie->kind == slm::JsonValue::Kind::Bool) row_scfg.ignore_eos = ie->bool_val;
                if (const auto* dk = jrow.find("draft_k"); dk && dk->kind == slm::JsonValue::Kind::Number) row_scfg.draft_k = static_cast<int>(dk->num_val);
                if (const auto* jf = jrow.find("enable_jump_forward"); jf && jf->kind == slm::JsonValue::Kind::Bool) row_scfg.enable_jump_forward = jf->bool_val;
                if (const auto* slh = jrow.find("enable_sparse_lm_head"); slh && slh->kind == slm::JsonValue::Kind::Bool) row_scfg.enable_sparse_lm_head = slh->bool_val;
                if (const auto* fip = jrow.find("force_immediate_prefill"); fip && fip->kind == slm::JsonValue::Kind::Bool) row_scfg.force_immediate_prefill = fip->bool_val;
                if (const auto* drm = jrow.find("debug_ratio_mismatch"); drm && drm->kind == slm::JsonValue::Kind::Bool) row_scfg.debug_ratio_mismatch = drm->bool_val;

                slm::SpecGrammarDecoder dec(
                    *engine, draft_engine.get(),
                    tokenizer.is_loaded() ? &tokenizer : nullptr,
                    gptr, row_samp, row_scfg);
                auto res = dec.generate(pids, row_npred);
                std::string gtxt = tokenizer.is_loaded() ? tokenizer.decode(res.generated_ids, true) : std::string();

                std::ostringstream rj;
                rj << std::fixed << std::setprecision(4)
                   << "{\"row\":" << row_idx
                   << ",\"prompt_tokens\":" << pids.size()
                   << ",\"n_predict\":" << res.generated_ids.size()
                   << ",\"prefill_ms\":" << res.stats.prefill_ms
                   << ",\"decode_ms\":" << res.stats.decode_ms
                   << ",\"draft_body_ms\":" << res.stats.draft_body_ms
                   << ",\"verify_batch_ms\":" << res.stats.verify_batch_ms
                   << ",\"grammar_ms\":" << res.stats.grammar_ms
                   << ",\"draft_proposed\":" << res.stats.draft_tokens_proposed
                   << ",\"draft_accepted\":" << res.stats.draft_tokens_accepted
                   << ",\"forced_jumped\":" << res.stats.forced_tokens_jumped
                   << ",\"target_passes\":" << res.stats.target_forward_passes
                   << ",\"draft_passes\":" << res.stats.draft_forward_passes
                   << ",\"sparse_lm_head_calls\":" << res.stats.sparse_lm_head_calls
                   << ",\"full_lm_head_calls\":" << res.stats.full_lm_head_calls
                   << ",\"mips_fallback_calls\":" << res.stats.mips_fallback_calls
                   << ",\"immediate_prefill_events\":" << res.stats.immediate_prefill_events
                   << ",\"fused_fd_events\":" << res.stats.fused_fd_events
                   << ",\"crane_think_tokens\":" << res.stats.crane_think_tokens
                   << ",\"crane_forced_cutoff\":" << (res.stats.crane_forced_cutoff ? "true" : "false")
                   << ",\"hit_eos\":" << (res.stats.hit_eos ? "true" : "false")
                   << ",\"peak_vram_gib\":" << st.peak_vram_gib
                   << ",\"active_mem_gib\":" << st.active_mem_gib
                   << ",\"generated_text\":\"" << slm::http_detail::json_esc(gtxt) << "\""
                   << ",\"generated_ids\":[";
                for (size_t k = 0; k < res.generated_ids.size(); ++k) {
                    if (k > 0) rj << ",";
                    rj << res.generated_ids[k];
                }
                rj << "]}\n";
                out_lines << rj.str();
                ++row_idx;
            }
            std::string all_out = out_lines.str();
            if (!json_out_path.empty()) write_text_atomic(std::filesystem::path(json_out_path), all_out);
            std::cout << all_out;
            return 0;
        }

        // Mode A: Layer-0 Single-Projection Exact Parity Debug
        if (!layer0_proj.empty()) {
            if (x_bin_path.empty() || y_bin_path.empty()) {
                throw std::runtime_error("--layer0-debug requires --x-bin and --y-bin");
            }
            std::ifstream ifs(x_bin_path, std::ios::binary | std::ios::ate);
            if (!ifs) throw std::runtime_error("Failed to open --x-bin: " + x_bin_path);
            size_t x_bytes = static_cast<size_t>(ifs.tellg());
            ifs.seekg(0);
            std::vector<float> x_in(x_bytes / sizeof(float));
            ifs.read(reinterpret_cast<char*>(x_in.data()), static_cast<std::streamsize>(x_bytes));

            int out_dim = static_cast<int>(hdr.hidden_size);
            if (layer0_proj == "q") out_dim = static_cast<int>(hdr.num_q_heads * hdr.head_dim);
            else if (layer0_proj == "k" || layer0_proj == "v") out_dim = static_cast<int>(hdr.num_kv_heads * hdr.head_dim);
            else if (layer0_proj == "gate" || layer0_proj == "up") out_dim = static_cast<int>(hdr.intermediate_size);

            std::vector<float> y_out(out_dim, 0.0f);
            engine->layer0_linear_debug(layer0_proj, x_in.data(), y_out.data());

            std::ofstream ofs(y_bin_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open --y-bin: " + y_bin_path);
            ofs.write(reinterpret_cast<const char*>(y_out.data()), static_cast<std::streamsize>(y_out.size() * sizeof(float)));
            std::cout << "{\"status\":\"ok\",\"proj\":\"" << layer0_proj << "\",\"out_dim\":" << out_dim
                      << ",\"backend\":\"" << json_escape(st.backend_name) << "\"}\n";
            return 0;
        }

        // Mode B: Benchmark Suite
        if (bench_mode) {
            std::ostringstream js;
            js << std::fixed << std::setprecision(4);
            js << "{\n";
            js << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
            js << "  \"file_gib\": " << (static_cast<double>(slm_file.file_size()) / (1024.0 * 1024.0 * 1024.0)) << ",\n";
            js << "  \"sha256\": \"" << slm_file.sha256_hex() << "\",\n";
            js << "  \"sha256_verified\": " << (slm_file.sha256_verified() ? "true" : "false") << ",\n";
            js << "  \"backend\": \"" << json_escape(st.backend_name) << "\",\n";
            js << "  \"kernel_info\": \"" << json_escape(st.kernel_info) << "\",\n";
            js << "  \"kv_mode\": \"" << opts.kv_mode << "\",\n";
            js << "  \"head_mode\": \"" << opts.head_mode << "\",\n";
            js << "  \"lut_mode\": \"" << opts.lut_mode << "\",\n";
            js << "  \"d_block\": " << hdr.d_block << ",\n";
            js << "  \"m_stages\": " << hdr.m_stages << ",\n";
            js << "  \"bpd_eff\": " << hdr.bpd_eff << ",\n";
            js << "  \"num_layers\": " << hdr.num_layers << ",\n";
            js << "  \"hidden_size\": " << hdr.hidden_size << ",\n";
            js << "  \"open_sha_ms\": " << open_ms << ",\n";
            js << "  \"load_ms\": " << st.load_ms << ",\n";
            js << "  \"repack_ms\": " << st.repack_ms << ",\n";
            js << "  \"active_mem_gib\": " << st.active_mem_gib << ",\n";
            js << "  \"peak_vram_gib\": " << st.peak_vram_gib << ",\n";
            js << "  \"kv_mem_mib\": " << st.kv_mem_mib << ",\n";
            js << "  \"pp_tokens\": " << bench_pp << ",\n";
            js << "  \"tg_tokens\": " << bench_tg << ",\n";
            js << "  \"repeats\": " << bench_repeats << ",\n";

            // Warmup (4 decode steps)
            const int vsz = std::max(1, static_cast<int>(hdr.vocab_size));
            engine->reset_kv();
            int32_t wtok = engine->prefill_greedy({151644 % vsz, 8948 % vsz, 198 % vsz, 2610 % vsz});
            for (int w = 0; w < 4; ++w) wtok = engine->decode_step_greedy(wtok);

            // 1. Real Prefill benchmark (pp512)
            if (bench_pp > 0) {
                std::vector<int32_t> pp_toks(bench_pp);
                for (int i = 0; i < bench_pp; ++i) pp_toks[i] = (151644 + (i * 31)) % static_cast<int>(hdr.vocab_size);
                std::vector<double> pp_times;
                for (int r = 0; r < bench_repeats; ++r) {
                    engine->reset_kv();
                    auto t0 = std::chrono::steady_clock::now();
                    volatile int32_t sink = engine->prefill_greedy(pp_toks);
                    (void)sink;
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    pp_times.push_back(dt);
                }
                auto pp_s = summarize_timings(pp_times, bench_pp);
                js << "  \"pp\": {\"tokens\": " << bench_pp
                   << ", \"median_tok_s\": " << pp_s.median_tok_s
                   << ", \"mean_tok_s\": " << pp_s.mean_tok_s
                   << ", \"std_tok_s\": " << pp_s.std_tok_s
                   << ", \"median_ms\": " << pp_s.median_ms << "},\n";
            }

            // 2. Clean tg128 (starting from S=0 / 1-token seed, apples-to-apples with llama-bench -n 128!)
            {
                std::vector<double> tg0_times;
                for (int r = 0; r < bench_repeats; ++r) {
                    engine->reset_kv();
                    int32_t tok = engine->prefill_greedy({151644 % vsz});
                    auto t0 = std::chrono::steady_clock::now();
                    for (int g = 0; g < bench_tg; ++g) {
                        tok = engine->decode_step_greedy(tok);
                    }
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    tg0_times.push_back(dt);
                }
                auto tg0_s = summarize_timings(tg0_times, bench_tg);
                js << "  \"tg_s0\": {\"tokens\": " << bench_tg
                   << ", \"median_tok_s\": " << tg0_s.median_tok_s
                   << ", \"mean_tok_s\": " << tg0_s.mean_tok_s
                   << ", \"std_tok_s\": " << tg0_s.std_tok_s
                   << ", \"median_ms\": " << tg0_s.median_ms << "},\n";
            }

            // 3. Context-swept tg@S (128, 1024, 4096, 16384, ...)
            js << "  \"tg_by_context\": {\n";
            for (size_t ci = 0; ci < bench_contexts.size(); ++ci) {
                int ctx = bench_contexts[ci];
                std::vector<double> tg_times;
                for (int r = 0; r < bench_repeats; ++r) {
                    engine->seed_kv_for_bench(ctx);
                    int32_t tok = 151644 % vsz;
                    auto t0 = std::chrono::steady_clock::now();
                    for (int g = 0; g < bench_tg; ++g) {
                        tok = engine->decode_step_greedy(tok);
                    }
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    tg_times.push_back(dt);
                }
                auto tgs = summarize_timings(tg_times, bench_tg);
                js << "    \"" << ctx << "\": {\"context\": " << ctx
                   << ", \"tokens\": " << bench_tg
                   << ", \"median_tok_s\": " << tgs.median_tok_s
                   << ", \"mean_tok_s\": " << tgs.mean_tok_s
                   << ", \"std_tok_s\": " << tgs.std_tok_s
                   << ", \"median_ms\": " << tgs.median_ms << "}";
                if (ci + 1 < bench_contexts.size()) js << ",";
                js << "\n";
            }
            js << "  }\n";
            js << "}\n";

            std::string out_json = js.str();
            if (!json_out_path.empty()) {
                write_text_atomic(std::filesystem::path(json_out_path), out_json);
            }
            std::cout << out_json;
            return 0;
        }

        // Mode B2: OpenAI-Compatible Loopback HTTP Server
        if (serve_mode) {
            slm::HttpServerConfig scfg;
            scfg.host = serve_host;
            scfg.port = serve_port;
            scfg.model_id = std::filesystem::path(model_path).stem().string();
            scfg.backend_name = st.backend_name;
            scfg.kv_mode = opts.kv_mode;
            scfg.head_mode = opts.head_mode;
            scfg.draft_engine = draft_engine.get();
            scfg.default_draft_k = spec_cfg.draft_k;
            scfg.enable_jump_forward = spec_cfg.enable_jump_forward;
            scfg.enable_sparse_lm_head = spec_cfg.enable_sparse_lm_head;
            scfg.enable_prefix_cache = serve_prefix_cache;
            scfg.is_qwen3 = is_qwen3;
            scfg.thinking_mode = thinking_mode;
            scfg.default_max_think_tokens = max_think_tokens;
            scfg.enforce_free_chat_think_budget = explicit_max_think_tokens || crane_mode;
            slm::run_openai_http_server(*engine, tokenizer, scfg);
            return 0;
        }

        // Mode B3: Interactive Multi-Turn Speculative ChatML REPL (always-on zero-VRAM LCP PrefixKvCache!)
        if (chat_repl) {
            std::cerr << "[spherelut-chat] Loaded " << std::filesystem::path(model_path).filename().string()
                      << " (" << st.backend_name << ", kv=" << opts.kv_mode << ", head=" << opts.head_mode
                      << ", max_ctx=" << opts.max_context
                      << ", draft_k=" << spec_cfg.draft_k
                      << (draft_engine ? ", draft_pair=on" : "") << ")\n"
                      << "[spherelut-chat] Type your message (/reset clears KV cache, /quit exits).\n";
            std::string sys_text = system_prompt.empty() ? "You are a helpful assistant." : system_prompt;
            std::vector<slm::ChatMessage> messages;
            messages.push_back({"system", sys_text, {}, ""});
            slm::PrefixKvCache chat_prefix_cache;
            engine->reset_kv();
            if (draft_engine) draft_engine->reset_kv();

            const int chat_max_ctx = draft_engine
                ? std::min(engine->max_context(), draft_engine->max_context())
                : engine->max_context();
            size_t max_stop_len = 0;
            for (const auto& sv : spec_cfg.stop_strings) max_stop_len = std::max(max_stop_len, sv.size());
            const size_t stop_holdback = (max_stop_len > 0) ? (max_stop_len - 1) : 0;

            while (true) {
                std::cout << "\n> " << std::flush;
                std::string user_line;
                if (!std::getline(std::cin, user_line)) break;
                if (!user_line.empty() && user_line.back() == '\r') user_line.pop_back();
                if (user_line == "/quit" || user_line == "/exit") break;
                if (user_line == "/reset") {
                    engine->reset_kv();
                    if (draft_engine) draft_engine->reset_kv();
                    chat_prefix_cache.clear();
                    messages.clear();
                    messages.push_back({"system", sys_text, {}, ""});
                    std::cerr << "[spherelut-chat] KV cache cleared.\n";
                    continue;
                }
                if (user_line.empty()) continue;

                slm::ChatTemplateOptions chat_ct_opts{is_qwen3, cli_thinking_on};
                messages.push_back({"user", user_line, {}, "", ""});
                std::string full_prompt = tokenizer.format_chatml(messages, true, chat_ct_opts);
                auto turn_prompt_ids = tokenizer.encode(full_prompt, true);

                // Drop oldest (user, assistant) pairs while preserving system message if approaching max_context
                while (static_cast<int>(turn_prompt_ids.size()) + 64 >= chat_max_ctx && messages.size() > 2) {
                    messages.erase(messages.begin() + 1);
                    if (messages.size() > 2 && messages[1].role == "assistant") {
                        messages.erase(messages.begin() + 1);
                    }
                    full_prompt = tokenizer.format_chatml(messages, true, chat_ct_opts);
                    turn_prompt_ids = tokenizer.encode(full_prompt, true);
                }
                if (static_cast<int>(turn_prompt_ids.size()) >= chat_max_ctx) {
                    std::cerr << "[spherelut-chat] Turn exceeds max_context (" << chat_max_ctx << "); skipping.\n";
                    messages.pop_back();
                    continue;
                }

                slm::SpecDecodeConfig turn_scfg = spec_cfg;
                turn_scfg.ignore_eos = false;
                turn_scfg.prefix_cache = &chat_prefix_cache;
                slm::SpecGrammarDecoder dec(
                    *engine, draft_engine.get(), &tokenizer,
                    has_grammar_cli ? &cli_grammar : nullptr,
                    sampling, turn_scfg);

                slm::BpeTokenizer::StreamDecoder sdec(tokenizer, true);
                std::string pending_buf;
                size_t streamed_bytes = 0;
                auto res = dec.generate(turn_prompt_ids, n_predict, [&](int32_t tid) {
                    std::string chunk = sdec.push(tid);
                    if (chunk.empty()) return;
                    pending_buf += chunk;
                    if (pending_buf.size() > stop_holdback) {
                        size_t safe_n = slm::utf8_safe_prefix_len(pending_buf, pending_buf.size() - stop_holdback);
                        if (safe_n > 0) {
                            std::cout.write(pending_buf.data(), static_cast<std::streamsize>(safe_n));
                            std::cout << std::flush;
                            pending_buf.erase(0, safe_n);
                            streamed_bytes += safe_n;
                        }
                    }
                });
                if (res.decoded_text.size() > streamed_bytes) {
                    std::cout.write(
                        res.decoded_text.data() + streamed_bytes,
                        static_cast<std::streamsize>(res.decoded_text.size() - streamed_bytes));
                }
                std::cout << "\n" << std::flush;

                messages.push_back({"assistant", res.decoded_text, {}, "", ""});

                int gen_n = res.stats.tokens_generated;
                double g_tps = (gen_n > 1 && res.stats.decode_ms > 0.0)
                    ? ((gen_n - 1) / (res.stats.decode_ms * 1e-3)) : 0.0;
                int prefill_new = static_cast<int>(turn_prompt_ids.size()) - res.stats.kv_prefix_reused_tokens;
                std::cerr << std::fixed << std::setprecision(1)
                          << "[prefill +" << prefill_new << " tok (reused " << res.stats.kv_prefix_reused_tokens
                          << ") in " << res.stats.prefill_ms << " ms | gen "
                          << gen_n << " tok @ " << g_tps << " tok/s | acc "
                          << res.stats.draft_tokens_accepted << "/" << res.stats.draft_tokens_proposed
                          << " | ctx=" << engine->current_pos() << "]\n";
            }
            return 0;
        }

        // Mode C: Standard CLI Inference (+ v2 SpecGrammarDecoder when grammar, stop, or speculation is active!)
        const bool use_v2_cli = has_grammar_cli || !spec_cfg.stop_strings.empty()
                             || spec_cfg.draft_k > 0 || draft_engine != nullptr
                             || spec_cfg.debug_rollback_offset != 0 || spec_cfg.debug_ratio_mismatch;
        if (use_v2_cli && dump_logits_path.empty()) {
            spec_cfg.ignore_eos = ignore_eos || !has_prompt_text;
            slm::SpecGrammarDecoder dec(
                *engine, draft_engine.get(),
                tokenizer.is_loaded() ? &tokenizer : nullptr,
                has_grammar_cli ? &cli_grammar : nullptr,
                sampling, spec_cfg);
            std::string generated_text;
            std::unique_ptr<slm::BpeTokenizer::StreamDecoder> sdec;
            size_t max_stop_cli = 0;
            for (const auto& sv : spec_cfg.stop_strings) max_stop_cli = std::max(max_stop_cli, sv.size());
            const size_t stop_hold_cli = (max_stop_cli > 0) ? (max_stop_cli - 1) : 0;
            std::string pending_cli;
            size_t streamed_cli_bytes = 0;
            if (has_prompt_text && tokenizer.is_loaded()) {
                sdec = std::make_unique<slm::BpeTokenizer::StreamDecoder>(tokenizer, true);
            }
            auto res = dec.generate(prompt_ids, n_predict, [&](int32_t tid) {
                if (sdec) {
                    std::string ch = sdec->push(tid);
                    if (!ch.empty()) {
                        pending_cli += ch;
                        if (pending_cli.size() > stop_hold_cli) {
                            size_t safe_n = slm::utf8_safe_prefix_len(pending_cli, pending_cli.size() - stop_hold_cli);
                            if (safe_n > 0) {
                                std::cout.write(pending_cli.data(), static_cast<std::streamsize>(safe_n));
                                std::cout << std::flush;
                                pending_cli.erase(0, safe_n);
                                streamed_cli_bytes += safe_n;
                            }
                        }
                    }
                }
            });
            if (sdec) {
                if (res.decoded_text.size() > streamed_cli_bytes) {
                    std::cout.write(
                        res.decoded_text.data() + streamed_cli_bytes,
                        static_cast<std::streamsize>(res.decoded_text.size() - streamed_cli_bytes));
                }
                std::cout << "\n" << std::flush;
                generated_text = res.decoded_text;
            } else if (tokenizer.is_loaded()) {
                generated_text = res.decoded_text;
            }
            double gen_tok_s = (res.generated_ids.size() > 1 && res.stats.decode_ms > 0.0)
                ? (static_cast<double>(res.generated_ids.size() - 1) / (res.stats.decode_ms * 1e-3))
                : 0.0;
            std::ostringstream js;
            js << std::fixed << std::setprecision(4);
            js << "{\n";
            js << "  \"status\": \"ok\",\n";
            js << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
            js << "  \"sha256_verified\": " << (slm_file.sha256_verified() ? "true" : "false") << ",\n";
            js << "  \"backend\": \"" << json_escape(st.backend_name) << "\",\n";
            js << "  \"kernel_info\": \"" << json_escape(st.kernel_info) << "\",\n";
            js << "  \"kv_mode\": \"" << opts.kv_mode << "\",\n";
            js << "  \"head_mode\": \"" << opts.head_mode << "\",\n";
            js << "  \"lut_mode\": \"" << opts.lut_mode << "\",\n";
            js << "  \"draft_stages\": " << engine->draft_stages() << ",\n";
            js << "  \"draft_layers\": " << engine->draft_layers() << ",\n";
            js << "  \"draft_k\": " << spec_cfg.draft_k << ",\n";
            js << "  \"load_ms\": " << st.load_ms << ",\n";
            js << "  \"active_mem_gib\": " << st.active_mem_gib << ",\n";
            js << "  \"peak_vram_gib\": " << st.peak_vram_gib << ",\n";
            js << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
            js << "  \"prefill_ms\": " << res.stats.prefill_ms << ",\n";
            js << "  \"n_predict\": " << res.generated_ids.size() << ",\n";
            js << "  \"gen_ms\": " << res.stats.decode_ms << ",\n";
            js << "  \"gen_tok_s\": " << gen_tok_s << ",\n";
            js << "  \"draft_body_ms\": " << res.stats.draft_body_ms << ",\n";
            js << "  \"verify_batch_ms\": " << res.stats.verify_batch_ms << ",\n";
            js << "  \"grammar_ms\": " << res.stats.grammar_ms << ",\n";
            js << "  \"draft_proposed\": " << res.stats.draft_tokens_proposed << ",\n";
            js << "  \"draft_accepted\": " << res.stats.draft_tokens_accepted << ",\n";
            js << "  \"mean_accept_len\": " << res.stats.mean_accept_len() << ",\n";
            js << "  \"acceptance_rate\": " << res.stats.acceptance_rate() << ",\n";
            js << "  \"forced_jumped\": " << res.stats.forced_tokens_jumped << ",\n";
            js << "  \"target_passes\": " << res.stats.target_forward_passes << ",\n";
            js << "  \"draft_passes\": " << res.stats.draft_forward_passes << ",\n";
            js << "  \"sparse_lm_head_calls\": " << res.stats.sparse_lm_head_calls << ",\n";
            js << "  \"full_lm_head_calls\": " << res.stats.full_lm_head_calls << ",\n";
            js << "  \"mips_fallback_calls\": " << res.stats.mips_fallback_calls << ",\n";
            js << "  \"immediate_prefill_events\": " << res.stats.immediate_prefill_events << ",\n";
            js << "  \"fused_fd_events\": " << res.stats.fused_fd_events << ",\n";
            js << "  \"crane_think_tokens\": " << res.stats.crane_think_tokens << ",\n";
            js << "  \"crane_forced_cutoff\": " << (res.stats.crane_forced_cutoff ? "true" : "false") << ",\n";
            js << "  \"hit_eos\": " << (res.stats.hit_eos ? "true" : "false") << ",\n";
            if (!generated_text.empty() || has_prompt_text) {
                js << "  \"generated_text\": \"" << slm::http_detail::json_esc(generated_text) << "\",\n";
            }
            js << "  \"generated_ids\": [";
            for (size_t i = 0; i < res.generated_ids.size(); ++i) {
                if (i > 0) js << ",";
                js << res.generated_ids[i];
            }
            js << "]\n}\n";
            std::string out_json = js.str();
            if (!json_out_path.empty()) write_text_atomic(std::filesystem::path(json_out_path), out_json);
            if (has_prompt_text) {
                std::cerr << std::fixed << std::setprecision(2)
                          << "[spherelut-v2] prefill=" << prompt_ids.size() << " tok (" << res.stats.prefill_ms
                          << " ms) | gen=" << res.generated_ids.size() << " tok (" << gen_tok_s
                          << " tok/s, jumped=" << res.stats.forced_tokens_jumped
                          << ", acc=" << res.stats.draft_tokens_accepted << "/" << res.stats.draft_tokens_proposed << ")\n";
            } else {
                std::cout << out_json;
            }
            return 0;
        }

        // Standard v1.1 CLI Inference (+ optional --dump-logits)
        engine->reset_kv();
        std::vector<int32_t> generated;
        generated.reserve(n_predict);
        std::vector<int32_t> history = prompt_ids;
        slm::TokenSampler sampler(sampling);
        std::vector<float> logits;

        auto t_pref0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        if (!dump_logits_path.empty()) {
            engine->prefill(prompt_ids, logits);
            std::ofstream ofs(dump_logits_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open --dump-logits: " + dump_logits_path);
            ofs.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
            next_tok = sampling.is_pure_greedy()
                ? static_cast<int32_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())))
                : sampler.sample(logits, history);
        } else if (sampling.is_pure_greedy()) {
            next_tok = engine->prefill_greedy(prompt_ids);
        } else {
            engine->prefill(prompt_ids, logits);
            next_tok = sampler.sample(logits, history);
        }
        double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pref0).count();

        std::string generated_text;
        auto t_gen0 = std::chrono::steady_clock::now();
        if (has_prompt_text && tokenizer.is_loaded()) {
            slm::BpeTokenizer::StreamDecoder dec(tokenizer, true);
            for (int step = 0; step < n_predict; ++step) {
                if (step > 0) {
                    if (sampling.is_pure_greedy()) next_tok = engine->decode_step_greedy(next_tok);
                    else { engine->decode_step(next_tok, logits); next_tok = sampler.sample(logits, history); }
                }
                if (!ignore_eos && tokenizer.is_eos(next_tok)) break;
                generated.push_back(next_tok);
                history.push_back(next_tok);
                std::string chunk = dec.push(next_tok);
                if (!chunk.empty()) {
                    generated_text += chunk;
                    std::cout << chunk << std::flush;
                }
            }
            std::string tail = dec.flush();
            if (!tail.empty()) {
                generated_text += tail;
                std::cout << tail << std::flush;
            }
            std::cout << "\n" << std::flush;
        } else {
            if (n_predict > 0) {
                generated.push_back(next_tok);
                history.push_back(next_tok);
                for (int step = 1; step < n_predict; ++step) {
                    if (sampling.is_pure_greedy()) next_tok = engine->decode_step_greedy(next_tok);
                    else { engine->decode_step(next_tok, logits); next_tok = sampler.sample(logits, history); }
                    generated.push_back(next_tok);
                    history.push_back(next_tok);
                }
            }
        }
        double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
        double gen_tok_s = (generated.size() > 1 && gen_ms > 0.0)
            ? (static_cast<double>(generated.size() - 1) / (gen_ms * 1e-3))
            : 0.0;

        std::ostringstream js;
        js << std::fixed << std::setprecision(4);
        js << "{\n";
        js << "  \"status\": \"ok\",\n";
        js << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
        js << "  \"sha256_verified\": " << (slm_file.sha256_verified() ? "true" : "false") << ",\n";
        js << "  \"backend\": \"" << json_escape(st.backend_name) << "\",\n";
        js << "  \"kernel_info\": \"" << json_escape(st.kernel_info) << "\",\n";
        js << "  \"kv_mode\": \"" << opts.kv_mode << "\",\n";
        js << "  \"head_mode\": \"" << opts.head_mode << "\",\n";
        js << "  \"lut_mode\": \"" << opts.lut_mode << "\",\n";
        js << "  \"load_ms\": " << st.load_ms << ",\n";
        js << "  \"active_mem_gib\": " << st.active_mem_gib << ",\n";
        js << "  \"peak_vram_gib\": " << st.peak_vram_gib << ",\n";
        js << "  \"prompt_tokens\": " << prompt_ids.size() << ",\n";
        js << "  \"prefill_ms\": " << prefill_ms << ",\n";
        js << "  \"n_predict\": " << generated.size() << ",\n";
        js << "  \"gen_ms\": " << gen_ms << ",\n";
        js << "  \"gen_tok_s\": " << gen_tok_s << ",\n";
        if (has_prompt_text) {
            js << "  \"generated_text\": \"" << slm::http_detail::json_esc(generated_text) << "\",\n";
        }
        js << "  \"generated_ids\": [";
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) js << ",";
            js << generated[i];
        }
        js << "]\n}\n";

        std::string out_json = js.str();
        if (!json_out_path.empty()) write_text_atomic(std::filesystem::path(json_out_path), out_json);
        if (has_prompt_text) {
            std::cerr << std::fixed << std::setprecision(2)
                      << "[spherelut] prefill=" << prompt_ids.size() << " tok (" << prefill_ms
                      << " ms, " << (prompt_ids.size() / std::max(prefill_ms * 1e-3, 1e-9))
                      << " tok/s) | gen=" << generated.size() << " tok (" << gen_tok_s << " tok/s)\n";
        } else {
            std::cout << out_json;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
