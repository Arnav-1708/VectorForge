#include "brute_force.hpp"
#include "fvecs_loader.hpp"
#include "ivf_index.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Config {
    std::string base_path;
    std::string query_path;
    std::string csv_path;
    bool synthetic = false;

    size_t max_base = 0;      // 0 = all vectors in file (defaults to 10000 in synthetic mode)
    size_t max_queries = 100; // 0 = all queries in file
    int synth_dim = 128;

    vf::MetricType metric = vf::MetricType::EUCLIDEAN;
    int k = 10;
    int nlist = 0; // 0 = auto sqrt(N)
    std::vector<int> nprobes = {1, 2, 4, 8, 16, 32, 64};
    int max_iters = 20;
    uint32_t seed = 42;
};

struct LatencyStats {
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double qps = 0.0;
};

struct BenchmarkRow {
    std::string index_name;
    size_t num_vectors = 0;
    int dim = 0;
    int k = 0;
    std::string params;
    double build_ms = 0.0;
    double memory_mb = 0.0;
    double recall = 0.0;
    LatencyStats latency;
    double speedup = 1.0;
};

int parse_positive_int(const std::string& s, const std::string& flag_name) {
    size_t pos = 0;
    long long val = 0;
    try {
        val = std::stoll(s, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer for " + flag_name + ": " + s);
    }
    if (pos != s.size() || val <= 0 || val > 1000000000LL) {
        throw std::invalid_argument(flag_name + " must be a positive integer: " + s);
    }
    return static_cast<int>(val);
}

size_t parse_nonneg_size(const std::string& s, const std::string& flag_name) {
    size_t pos = 0;
    long long val = 0;
    try {
        val = std::stoll(s, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid number for " + flag_name + ": " + s);
    }
    if (pos != s.size() || val < 0) {
        throw std::invalid_argument(flag_name + " must be non-negative: " + s);
    }
    return static_cast<size_t>(val);
}

std::vector<int> parse_int_list(const std::string& s, const std::string& flag_name) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
            out.push_back(parse_positive_int(token, flag_name));
        }
    }
    if (out.empty()) {
        throw std::invalid_argument(flag_name + " cannot be empty");
    }
    return out;
}

vf::MetricType parse_metric(const std::string& s) {
    if (s == "euclidean" || s == "l2") return vf::MetricType::EUCLIDEAN;
    if (s == "cosine") return vf::MetricType::COSINE;
    if (s == "dot") return vf::MetricType::DOT_PRODUCT;
    throw std::invalid_argument("Unknown metric '" + s + "' (use euclidean, cosine, or dot)");
}

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "  --base <file.fvecs>      Path to base vectors (.fvecs)\n"
        << "  --query <file.fvecs>     Path to query vectors (.fvecs)\n"
        << "  --synthetic              Generate synthetic clustered dataset (offline mode)\n"
        << "  --max-base <N>           Cap number of base vectors (default: all, or 10000 synthetic)\n"
        << "  --max-queries <Q>        Cap number of query vectors (default: 100)\n"
        << "  --dim <D>                Vector dimension in synthetic mode (default: 128)\n"
        << "  --metric <type>          euclidean | cosine | dot (default: euclidean)\n"
        << "  --k <K>                  Top-K neighbors to retrieve (default: 10)\n"
        << "  --nlist <L>              IVF cluster count (default: auto sqrt(N))\n"
        << "  --nprobes <a,b,c>        Comma-separated nprobe sweep (default: 1,2,4,8,16,32,64)\n"
        << "  --max-iters <I>          K-Means max iterations (default: 20)\n"
        << "  --seed <S>               RNG seed (default: 42)\n"
        << "  --csv <path.csv>         Optional path to write CSV results\n"
        << "  --help                   Show this help message\n";
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + flag);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--base") {
            cfg.base_path = need_value(arg);
        } else if (arg == "--query") {
            cfg.query_path = need_value(arg);
        } else if (arg == "--synthetic") {
            cfg.synthetic = true;
        } else if (arg == "--max-base") {
            cfg.max_base = parse_nonneg_size(need_value(arg), arg);
        } else if (arg == "--max-queries") {
            cfg.max_queries = parse_nonneg_size(need_value(arg), arg);
        } else if (arg == "--dim") {
            cfg.synth_dim = parse_positive_int(need_value(arg), arg);
        } else if (arg == "--metric") {
            cfg.metric = parse_metric(need_value(arg));
        } else if (arg == "--k") {
            cfg.k = parse_positive_int(need_value(arg), arg);
        } else if (arg == "--nlist") {
            cfg.nlist = parse_positive_int(need_value(arg), arg);
        } else if (arg == "--nprobes") {
            cfg.nprobes = parse_int_list(need_value(arg), arg);
        } else if (arg == "--max-iters") {
            cfg.max_iters = parse_positive_int(need_value(arg), arg);
        } else if (arg == "--seed") {
            cfg.seed = static_cast<uint32_t>(parse_nonneg_size(need_value(arg), arg));
        } else if (arg == "--csv") {
            cfg.csv_path = need_value(arg);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (!cfg.synthetic && (cfg.base_path.empty() || cfg.query_path.empty())) {
        throw std::invalid_argument(
            "Provide both --base and --query (.fvecs files), or pass --synthetic");
    }
    return cfg;
}

void generate_synthetic_datasets(size_t n_base, size_t n_queries, int dim, uint32_t seed,
                                 vf::FvecsDataset& base, vf::FvecsDataset& queries) {
    const int num_clusters = std::max(10, static_cast<int>(std::sqrt(static_cast<double>(n_base))));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_dist(-5.0f, 5.0f);
    std::normal_distribution<float> noise_dist(0.0f, 1.5f);

    std::vector<float> centers(static_cast<size_t>(num_clusters) * dim);
    for (float& v : centers) v = center_dist(rng);

    auto fill_vectors = [&](vf::FvecsDataset& ds, size_t count) {
        ds.dim = dim;
        ds.count = count;
        ds.data.resize(count * static_cast<size_t>(dim));
        std::uniform_int_distribution<int> cluster_pick(0, num_clusters - 1);
        for (size_t i = 0; i < count; ++i) {
            int c = cluster_pick(rng);
            const float* center = centers.data() + static_cast<size_t>(c) * dim;
            float* dst = ds.data.data() + i * static_cast<size_t>(dim);
            for (int d = 0; d < dim; ++d) {
                dst[d] = center[d] + noise_dist(rng);
            }
        }
    };

    fill_vectors(base, n_base);
    fill_vectors(queries, n_queries);
}

double percentile(std::vector<double> sorted_vals, double p) {
    if (sorted_vals.empty()) return 0.0;
    std::sort(sorted_vals.begin(), sorted_vals.end());
    size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(sorted_vals.size())));
    if (idx == 0) idx = 1;
    if (idx > sorted_vals.size()) idx = sorted_vals.size();
    return sorted_vals[idx - 1];
}

// Runs warm-up queries, then times every query individually and returns all results.
LatencyStats run_timed_queries(const vf::Index& index,
                               const vf::FvecsDataset& queries,
                               int k,
                               std::vector<std::vector<vf::SearchResult>>& out_results) {
    const size_t nq = queries.count;
    const size_t dim_sz = static_cast<size_t>(queries.dim);

    // Warm up CPU caches & branch predictors before timing
    const size_t warmup = std::min<size_t>(nq, 5);
    for (size_t q = 0; q < warmup; ++q) {
        auto ignored = index.search(queries.data.data() + q * dim_sz, k);
        (void)ignored;
    }

    out_results.clear();
    out_results.resize(nq);
    std::vector<double> latencies_ms(nq);

    for (size_t q = 0; q < nq; ++q) {
        const float* q_ptr = queries.data.data() + q * dim_sz;
        auto t0 = Clock::now();
        out_results[q] = index.search(q_ptr, k);
        auto t1 = Clock::now();
        latencies_ms[q] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double total_ms = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    LatencyStats stats;
    stats.avg_ms = total_ms / static_cast<double>(nq);
    stats.p50_ms = percentile(latencies_ms, 0.50);
    stats.p95_ms = percentile(latencies_ms, 0.95);
    stats.qps = (stats.avg_ms > 0.0) ? (1000.0 / stats.avg_ms) : 0.0;
    return stats;
}

// Exact formula from VectorForge spec: |Exact Top-K ∩ Approx Top-K| / K
double compute_mean_recall(const std::vector<std::vector<vf::SearchResult>>& exact,
                           const std::vector<std::vector<vf::SearchResult>>& approx) {
    if (exact.empty()) return 0.0;
    double recall_sum = 0.0;
    for (size_t q = 0; q < exact.size(); ++q) {
        if (exact[q].empty()) {
            recall_sum += 1.0;
            continue;
        }
        std::unordered_set<uint64_t> exact_ids;
        exact_ids.reserve(exact[q].size());
        for (const auto& r : exact[q]) {
            exact_ids.insert(r.id);
        }
        size_t hits = 0;
        for (const auto& r : approx[q]) {
            if (exact_ids.count(r.id) > 0) {
                hits++;
            }
        }
        recall_sum += static_cast<double>(hits) / static_cast<double>(exact[q].size());
    }
    return recall_sum / static_cast<double>(exact.size());
}

void print_table(const std::vector<BenchmarkRow>& rows) {
    std::cout << "\n"
              << std::left << std::setw(12) << "Index"
              << std::setw(22) << "Params"
              << std::right << std::setw(10) << "Recall@K"
              << std::setw(11) << "Avg(ms)"
              << std::setw(11) << "p50(ms)"
              << std::setw(11) << "p95(ms)"
              << std::setw(10) << "Speedup"
              << std::setw(11) << "Build(ms)"
              << std::setw(10) << "Mem(MB)"
              << "\n"
              << std::string(108, '-') << "\n";

    std::cout << std::fixed;
    for (const auto& r : rows) {
        std::cout << std::left << std::setw(12) << r.index_name
                  << std::setw(22) << r.params
                  << std::right << std::setw(10) << std::setprecision(4) << r.recall
                  << std::setw(11) << std::setprecision(3) << r.latency.avg_ms
                  << std::setw(11) << std::setprecision(3) << r.latency.p50_ms
                  << std::setw(11) << std::setprecision(3) << r.latency.p95_ms
                  << std::setw(9) << std::setprecision(2) << r.speedup << "x"
                  << std::setw(11) << std::setprecision(1) << r.build_ms
                  << std::setw(10) << std::setprecision(2) << r.memory_mb
                  << "\n";
    }
    std::cout << "\n";
}

void write_csv(const std::string& path, const std::vector<BenchmarkRow>& rows) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open CSV file for writing: " + path);
    }
    out << "index,num_vectors,dim,k,params,recall_at_k,avg_latency_ms,p50_latency_ms,"
           "p95_latency_ms,qps,speedup,build_time_ms,memory_mb\n";
    out << std::fixed;
    for (const auto& r : rows) {
        out << r.index_name << ","
            << r.num_vectors << ","
            << r.dim << ","
            << r.k << ","
            << "\"" << r.params << "\","
            << std::setprecision(6) << r.recall << ","
            << std::setprecision(4) << r.latency.avg_ms << ","
            << std::setprecision(4) << r.latency.p50_ms << ","
            << std::setprecision(4) << r.latency.p95_ms << ","
            << std::setprecision(2) << r.latency.qps << ","
            << std::setprecision(3) << r.speedup << ","
            << std::setprecision(2) << r.build_ms << ","
            << std::setprecision(3) << r.memory_mb << "\n";
    }
    std::cout << "Saved CSV results to: " << path << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);

        // 1. Load or generate datasets
        vf::FvecsDataset base;
        vf::FvecsDataset queries;
        if (cfg.synthetic) {
            size_t n_base = (cfg.max_base > 0) ? cfg.max_base : 10000;
            size_t n_queries = (cfg.max_queries > 0) ? cfg.max_queries : 100;
            std::cout << "Generating synthetic dataset: N=" << n_base
                      << ", Q=" << n_queries << ", D=" << cfg.synth_dim << "...\n";
            generate_synthetic_datasets(n_base, n_queries, cfg.synth_dim, cfg.seed, base, queries);
        } else {
            std::cout << "Loading base vectors from " << cfg.base_path << "...\n";
            base = vf::load_fvecs(cfg.base_path, cfg.max_base);
            std::cout << "Loading query vectors from " << cfg.query_path << "...\n";
            queries = vf::load_fvecs(cfg.query_path, cfg.max_queries);
        }

        if (base.count == 0 || queries.count == 0) {
            throw std::runtime_error("Base and query datasets must both be non-empty");
        }
        if (base.dim != queries.dim) {
            throw std::runtime_error("Dimension mismatch between base (" +
                                     std::to_string(base.dim) + ") and query (" +
                                     std::to_string(queries.dim) + ")");
        }

        const int dim = base.dim;
        const size_t n = base.count;
        const int nlist = (cfg.nlist > 0)
                              ? cfg.nlist
                              : std::max(1, static_cast<int>(std::round(std::sqrt(static_cast<double>(n)))));

        std::cout << "Dataset ready: N=" << n << ", Q=" << queries.count
                  << ", D=" << dim << ", K=" << cfg.k << ", nlist=" << nlist << "\n";

        std::vector<uint64_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0ULL);

        std::vector<BenchmarkRow> rows;

        // 2. Benchmark Brute-Force (exact baseline)
        vf::BruteForceIndex bf(dim, cfg.metric);
        auto bf_t0 = Clock::now();
        bf.add_batch(ids.data(), base.data.data(), n);
        bf.build();
        auto bf_t1 = Clock::now();
        double bf_build_ms = std::chrono::duration<double, std::milli>(bf_t1 - bf_t0).count();

        std::vector<std::vector<vf::SearchResult>> exact_results;
        LatencyStats bf_lat = run_timed_queries(bf, queries, cfg.k, exact_results);

        rows.push_back({
            "BruteForce",
            n,
            dim,
            cfg.k,
            "exact",
            bf_build_ms,
            static_cast<double>(bf.memory_bytes()) / (1024.0 * 1024.0),
            1.0,
            bf_lat,
            1.0
        });

        // 3. Build IVF once, then sweep across nprobe values
        vf::IVFIndex ivf(dim, cfg.metric, nlist, 1, cfg.max_iters, cfg.seed);
        auto ivf_t0 = Clock::now();
        ivf.add_batch(ids.data(), base.data.data(), n);
        ivf.build();
        auto ivf_t1 = Clock::now();
        double ivf_build_ms = std::chrono::duration<double, std::milli>(ivf_t1 - ivf_t0).count();
        double ivf_mem_mb = static_cast<double>(ivf.memory_bytes()) / (1024.0 * 1024.0);

        // Normalize nprobes: clamp to actual_nlist and remove duplicates
        std::vector<int> effective_nprobes;
        for (int p : cfg.nprobes) {
            int clamped = std::min(p, static_cast<int>(ivf.actual_nlist()));
            if (clamped > 0 &&
                std::find(effective_nprobes.begin(), effective_nprobes.end(), clamped) ==
                    effective_nprobes.end()) {
                effective_nprobes.push_back(clamped);
            }
        }
        std::sort(effective_nprobes.begin(), effective_nprobes.end());

        std::vector<std::vector<vf::SearchResult>> ivf_results;
        for (int p : effective_nprobes) {
            ivf.set_nprobe(p);
            LatencyStats lat = run_timed_queries(ivf, queries, cfg.k, ivf_results);
            double recall = compute_mean_recall(exact_results, ivf_results);
            double speedup = (lat.avg_ms > 0.0) ? (bf_lat.avg_ms / lat.avg_ms) : 0.0;

            std::string param_str =
                "nlist=" + std::to_string(ivf.actual_nlist()) + ",nprobe=" + std::to_string(p);

            rows.push_back({
                "IVF",
                n,
                dim,
                cfg.k,
                param_str,
                ivf_build_ms,
                ivf_mem_mb,
                recall,
                lat,
                speedup
            });
        }

        print_table(rows);

        if (!cfg.csv_path.empty()) {
            write_csv(cfg.csv_path, rows);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}