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
        << "  --prompt-ids 151644,...     Comma-separated input token IDs\n"
        << "  --n-predict <N>             Number of greedy tokens to generate (default: 16)\n"
        << "  --dump-logits <bin>         Write post-prefill FP32 [vocab_size] logits to binary file\n"
        << "  --kv-mode fp16|kvhist20     KV cache mode (default: fp16)\n"
        << "  --head-mode fp16|mips10     lm_head mode (default: fp16)\n"
        << "  --lut-mode auto|fp32|i16|i8 CPU LUT mode (default: auto=i16 VPERMI2W)\n"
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
        std::string prompt_ids_str;
        std::string dump_logits_path;
        std::string cu_path_str;
        std::string json_out_path;
        std::string layer0_proj;
        std::string x_bin_path;
        std::string y_bin_path;
        std::string contexts_str = "128,1024,4096";

        slm::RunOptions opts;
        int n_predict = 16;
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
            else if (arg == "--prompt-ids") prompt_ids_str = need_val("--prompt-ids");
            else if (arg == "--n-predict") n_predict = std::stoi(need_val("--n-predict"));
            else if (arg == "--dump-logits") dump_logits_path = need_val("--dump-logits");
            else if (arg == "--kv-mode") opts.kv_mode = need_val("--kv-mode");
            else if (arg == "--head-mode") opts.head_mode = need_val("--head-mode");
            else if (arg == "--lut-mode") opts.lut_mode = need_val("--lut-mode");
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
        } else {
            prompt_ids = prompt_ids_str.empty() ? std::vector<int32_t>{151644} : parse_int_list(prompt_ids_str);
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
            engine->reset_kv();
            int32_t wtok = engine->prefill_greedy({151644, 8948, 198, 2610});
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
                    int32_t tok = engine->prefill_greedy({151644});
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
                    int32_t tok = 151644;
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

        // Mode C: Standard CLI Inference (+ optional --dump-logits)
        engine->reset_kv();
        std::vector<int32_t> generated;
        generated.reserve(n_predict);

        auto t_pref0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        if (!dump_logits_path.empty()) {
            std::vector<float> logits;
            engine->prefill(prompt_ids, logits);
            std::ofstream ofs(dump_logits_path, std::ios::binary | std::ios::trunc);
            if (!ofs) throw std::runtime_error("Failed to open --dump-logits: " + dump_logits_path);
            ofs.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
            auto it = std::max_element(logits.begin(), logits.end());
            next_tok = static_cast<int32_t>(std::distance(logits.begin(), it));
        } else {
            next_tok = engine->prefill_greedy(prompt_ids);
        }
        double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pref0).count();

        auto t_gen0 = std::chrono::steady_clock::now();
        if (n_predict > 0) {
            generated.push_back(next_tok);
            for (int step = 1; step < n_predict; ++step) {
                next_tok = engine->decode_step_greedy(next_tok);
                generated.push_back(next_tok);
            }
        }
        double gen_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0).count();
        double gen_tok_s = (n_predict > 1 && gen_ms > 0.0)
            ? (static_cast<double>(n_predict - 1) / (gen_ms * 1e-3))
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
        js << "  \"n_predict\": " << n_predict << ",\n";
        js << "  \"gen_ms\": " << gen_ms << ",\n";
        js << "  \"gen_tok_s\": " << gen_tok_s << ",\n";
        js << "  \"generated_ids\": [";
        for (size_t i = 0; i < generated.size(); ++i) {
            if (i > 0) js << ",";
            js << generated[i];
        }
        js << "]\n}\n";

        std::string out_json = js.str();
        if (!json_out_path.empty()) write_text_atomic(std::filesystem::path(json_out_path), out_json);
        std::cout << out_json;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
