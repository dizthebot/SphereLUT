#include "bpe_tokenizer.hpp"
#include "http_server.hpp"
#include "sampler.hpp"
#include "slm_format.hpp"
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

        slm::RunOptions opts;
        slm::SamplingParams sampling;
        int n_predict = 16;
        bool explicit_n_predict = false;
        bool has_prompt_text = false;
        bool chat_template = false;
        bool chat_repl = false;
        bool serve_mode = false;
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

        // Optional BPE tokenizer load for --prompt, --chat, or --serve
        const bool need_tokenizer = has_prompt_text || chat_repl || serve_mode || !tokenizer_path.empty();
        slm::BpeTokenizer tokenizer;
        if (need_tokenizer) {
            std::filesystem::path tp = tokenizer_path.empty()
                ? slm::BpeTokenizer::discover_tokenizer_path(std::filesystem::path(model_path))
                : std::filesystem::path(tokenizer_path);
            if (tp.empty()) {
                throw std::runtime_error(
                    "Could not locate tokenizer.json next to --model. Download Qwen2.5 tokenizer.json and pass --tokenizer <path>");
            }
            tokenizer.load(tp);
#ifdef _WIN32
            SetConsoleOutputCP(CP_UTF8);
#endif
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
        } else if (has_prompt_text) {
            std::string formatted = prompt_text;
            if (chat_template) {
                std::vector<slm::ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
                else msgs.push_back({"system", "You are a helpful assistant."});
                msgs.push_back({"user", prompt_text});
                formatted = tokenizer.format_chatml(msgs, true);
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

        std::unique_ptr<slm::InferenceEngine> engine;
        if (backend == "cpu") {
            engine = std::make_unique<slm::CpuAvx512Engine>(slm_file, opts);
        } else if (backend == "cuda") {
            auto cu_p = resolve_cu_path(cu_path_str);
            engine = std::make_unique<slm::CudaSm89Engine>(slm_file, opts, cu_p);
        } else {
            throw std::runtime_error("Unsupported --backend: " + backend + " (expected cpu or cuda)");
        }

        auto st = engine->stats();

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
            if (layer0_proj == "k" || layer0_proj == "v") out_dim = static_cast<int>(hdr.num_kv_heads * hdr.head_dim);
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
            slm::run_openai_http_server(*engine, tokenizer, scfg);
            return 0;
        }

        // Mode B3: Interactive Multi-Turn ChatML REPL (persistent KV cache!)
        if (chat_repl) {
            std::cerr << "[spherelut-chat] Loaded " << std::filesystem::path(model_path).filename().string()
                      << " (" << st.backend_name << ", kv=" << opts.kv_mode << ", head=" << opts.head_mode
                      << ", max_ctx=" << opts.max_context << ")\n"
                      << "[spherelut-chat] Type your message (/reset clears KV cache, /quit exits).\n";
            std::string sys_text = system_prompt.empty() ? "You are a helpful assistant." : system_prompt;
            slm::TokenSampler sampler(sampling);
            std::vector<int32_t> history;
            bool first_turn = true;
            engine->reset_kv();

            while (true) {
                std::cout << "\n> " << std::flush;
                std::string user_line;
                if (!std::getline(std::cin, user_line)) break;
                if (!user_line.empty() && user_line.back() == '\r') user_line.pop_back();
                if (user_line == "/quit" || user_line == "/exit") break;
                if (user_line == "/reset") {
                    engine->reset_kv();
                    history.clear();
                    first_turn = true;
                    std::cerr << "[spherelut-chat] KV cache cleared.\n";
                    continue;
                }
                if (user_line.empty()) continue;

                std::string turn_str;
                if (first_turn) {
                    turn_str = "<|im_start|>system\n" + sys_text + "<|im_end|>\n";
                    first_turn = false;
                }
                turn_str += "<|im_start|>user\n" + user_line + "<|im_end|>\n<|im_start|>assistant\n";
                auto turn_ids = tokenizer.encode(turn_str, true);
                if (engine->current_pos() + static_cast<int>(turn_ids.size()) + n_predict >= opts.max_context) {
                    std::cerr << "[spherelut-chat] Context limit reached; resetting KV cache.\n";
                    engine->reset_kv();
                    history.clear();
                    turn_str = "<|im_start|>system\n" + sys_text + "<|im_end|>\n<|im_start|>user\n"
                             + user_line + "<|im_end|>\n<|im_start|>assistant\n";
                    turn_ids = tokenizer.encode(turn_str, true);
                }

                history.insert(history.end(), turn_ids.begin(), turn_ids.end());
                std::vector<float> logits;
                auto t_p0 = std::chrono::steady_clock::now();
                int32_t next_tok = 0;
                if (sampling.is_pure_greedy()) {
                    next_tok = engine->prefill_greedy(turn_ids);
                } else {
                    engine->prefill(turn_ids, logits);
                    next_tok = sampler.sample(logits, history);
                }
                double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_p0).count();

                slm::BpeTokenizer::StreamDecoder dec(tokenizer, true);
                auto t_g0 = std::chrono::steady_clock::now();
                int gen_n = 0;
                for (int step = 0; step < n_predict; ++step) {
                    if (step > 0) {
                        if (sampling.is_pure_greedy()) next_tok = engine->decode_step_greedy(next_tok);
                        else { engine->decode_step(next_tok, logits); next_tok = sampler.sample(logits, history); }
                    }
                    if (tokenizer.is_eos(next_tok)) break;
                    ++gen_n;
                    history.push_back(next_tok);
                    std::string chunk = dec.push(next_tok);
                    if (!chunk.empty()) std::cout << chunk << std::flush;
                }
                std::cout << dec.flush() << "\n" << std::flush;
                double g_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_g0).count();
                // Feed <|im_end|>\n into KV cache so multi-turn boundaries stay clean
                auto end_ids = tokenizer.encode("<|im_end|>\n", true);
                if (!end_ids.empty() && engine->current_pos() + static_cast<int>(end_ids.size()) < opts.max_context) {
                    (void)engine->prefill_greedy(end_ids);
                    history.insert(history.end(), end_ids.begin(), end_ids.end());
                }
                double g_tps = (gen_n > 1 && g_ms > 0.0) ? ((gen_n - 1) / (g_ms * 1e-3)) : 0.0;
                std::cerr << std::fixed << std::setprecision(1)
                          << "[prefill " << turn_ids.size() << " tok in " << p_ms << " ms | gen "
                          << gen_n << " tok @ " << g_tps << " tok/s | ctx=" << engine->current_pos() << "]\n";
            }
            return 0;
        }

        // Mode C: Standard CLI Inference (+ optional --prompt text streaming OR --prompt-ids JSON parity)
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
