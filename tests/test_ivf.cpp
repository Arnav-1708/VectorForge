#include "brute_force.hpp"
#include "ivf_index.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__     \
                      << " -> " << #cond << "\n";                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

bool approx_equal(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) < eps;
}

float compute_recall(const std::vector<vf::SearchResult>& exact,
                     const std::vector<vf::SearchResult>& approx) {
    if (exact.empty()) return 1.0f;
    std::unordered_set<uint64_t> exact_ids;
    for (const auto& r : exact) {
        exact_ids.insert(r.id);
    }
    size_t hits = 0;
    for (const auto& r : approx) {
        if (exact_ids.count(r.id) > 0) {
            hits++;
        }
    }
    return static_cast<float>(hits) / static_cast<float>(exact.size());
}

// Helper to generate clustered synthetic vectors (realistic structure for ANN)
void generate_clustered_data(size_t n, int dim, int num_clusters, uint32_t seed,
                             std::vector<uint64_t>& ids, std::vector<float>& vecs) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_dist(-10.0f, 10.0f);
    std::normal_distribution<float> noise_dist(0.0f, 0.5f);

    std::vector<float> centers(static_cast<size_t>(num_clusters) * dim);
    for (float& v : centers) v = center_dist(rng);

    ids.resize(n);
    vecs.resize(n * static_cast<size_t>(dim));
    for (size_t i = 0; i < n; ++i) {
        ids[i] = 1000 + i;
        size_t c = i % static_cast<size_t>(num_clusters);
        for (int d = 0; d < dim; ++d) {
            vecs[i * dim + d] = centers[c * dim + d] + noise_dist(rng);
        }
    }
}

void test_exact_match_when_probing_all_clusters() {
    const int dim = 16;
    const size_t n = 400;
    std::vector<uint64_t> ids;
    std::vector<float> vecs;
    generate_clustered_data(n, dim, 10, 123, ids, vecs);

    std::vector<float> query(dim);
    std::mt19937 qrng(999);
    std::uniform_real_distribution<float> qdist(-10.0f, 10.0f);
    for (float& v : query) v = qdist(qrng);

    // When nprobe == nlist, IVF must match BruteForce 100% on every metric
    for (vf::MetricType m : {vf::MetricType::EUCLIDEAN,
                             vf::MetricType::COSINE,
                             vf::MetricType::DOT_PRODUCT}) {
        vf::BruteForceIndex bf(dim, m);
        vf::IVFIndex ivf(dim, m, /*nlist=*/16, /*nprobe=*/16);

        bf.add_batch(ids.data(), vecs.data(), n);
        ivf.add_batch(ids.data(), vecs.data(), n);
        ivf.build();

        auto exact = bf.search(query.data(), 10);
        auto approx = ivf.search(query.data(), 10);

        CHECK(exact.size() == 10 && approx.size() == 10);
        for (size_t i = 0; i < 10; ++i) {
            CHECK(exact[i].id == approx[i].id);
            CHECK(approx_equal(exact[i].distance, approx[i].distance));
        }
    }
}

void test_recall_improves_with_nprobe() {
    const int dim = 32;
    const size_t n = 1000;
    std::vector<uint64_t> ids;
    std::vector<float> vecs;
    generate_clustered_data(n, dim, 20, 77, ids, vecs);

    vf::BruteForceIndex bf(dim, vf::MetricType::EUCLIDEAN);
    vf::IVFIndex ivf(dim, vf::MetricType::EUCLIDEAN, /*nlist=*/25, /*nprobe=*/1);

    bf.add_batch(ids.data(), vecs.data(), n);
    ivf.add_batch(ids.data(), vecs.data(), n);
    ivf.build();

    std::mt19937 qrng(2026);
    std::uniform_real_distribution<float> qdist(-10.0f, 10.0f);
    const int num_queries = 30;
    std::vector<std::vector<float>> queries(num_queries, std::vector<float>(dim));
    for (auto& q : queries) {
        for (float& v : q) v = qdist(qrng);
    }

    auto avg_recall = [&](int nprobe) {
        ivf.set_nprobe(nprobe);
        float sum = 0.0f;
        for (const auto& q : queries) {
            sum += compute_recall(bf.search(q.data(), 10), ivf.search(q.data(), 10));
        }
        return sum / static_cast<float>(num_queries);
    };

    float r1 = avg_recall(1);
    float r5 = avg_recall(5);
    float r25 = avg_recall(25);

    CHECK(r5 >= r1);
    CHECK(r5 >= 0.85f); // On clustered data, 5/25 clusters should give high recall
    CHECK(approx_equal(r25, 1.0f));
}

void test_edge_cases_and_dynamic_insert() {
    vf::IVFIndex ivf(4, vf::MetricType::EUCLIDEAN, /*nlist=*/20, /*nprobe=*/4);
    std::vector<float> v1 = {1, 0, 0, 0};
    std::vector<float> v2 = {0, 1, 0, 0};
    std::vector<float> v3 = {1, 0.1f, 0, 0};

    // Searching empty index returns empty safely
    CHECK(ivf.search(v1.data(), 5).empty());

    // Atomic batch failure leaves 0 vectors inserted
    std::vector<uint64_t> bad_ids = {1, 2, 1};
    std::vector<float> bad_vecs = {1,0,0,0,  0,1,0,0,  0,0,1,0};
    bool threw_dup = false;
    try {
        ivf.add_batch(bad_ids.data(), bad_vecs.data(), bad_ids.size());
    } catch (const std::invalid_argument&) {
        threw_dup = true;
    }
    CHECK(threw_dup);
    CHECK(ivf.size() == 0);

    // Search before build() must throw runtime_error
    ivf.add(1, v1.data());
    ivf.add(2, v2.data());
    bool threw_unbuilt = false;
    try {
        (void)ivf.search(v1.data(), 1);
    } catch (const std::runtime_error&) {
        threw_unbuilt = true;
    }
    CHECK(threw_unbuilt);

    // Build with n < nlist clamps actual_nlist to n (2 instead of 20)
    ivf.build();
    CHECK(ivf.is_built());
    CHECK(ivf.actual_nlist() == 2);

    // Dynamic insert after build() routes directly into an inverted list
    ivf.add(3, v3.data());
    CHECK(ivf.size() == 3);
    auto res = ivf.search(v3.data(), 2);
    CHECK(res.size() == 2);
    CHECK(res[0].id == 3 && approx_equal(res[0].distance, 0.0f));
    CHECK(res[1].id == 1);
}

void test_save_load_and_corruption() {
    const std::string path = "test_ivf_temp.idx";

    const int dim = 8;
    std::vector<uint64_t> ids;
    std::vector<float> vecs;
    generate_clustered_data(200, dim, 8, 55, ids, vecs);

    vf::IVFIndex original(dim, vf::MetricType::COSINE, /*nlist=*/8, /*nprobe=*/3);
    original.add_batch(ids.data(), vecs.data(), ids.size());
    original.build();
    original.save(path);

    vf::IVFIndex loaded(1, vf::MetricType::EUCLIDEAN, 2, 1);
    loaded.load(path);

    CHECK(loaded.dim() == dim);
    CHECK(loaded.metric() == vf::MetricType::COSINE);
    CHECK(loaded.size() == 200);
    CHECK(loaded.nlist() == 8);
    CHECK(loaded.nprobe() == 3);
    CHECK(loaded.actual_nlist() == 8);
    CHECK(loaded.is_built());
    CHECK(loaded.memory_bytes() > 200 * dim * sizeof(float));

    std::vector<float> query(vecs.begin(), vecs.begin() + dim);
    auto r1 = original.search(query.data(), 5);
    auto r2 = loaded.search(query.data(), 5);
    CHECK(r1.size() == r2.size());
    for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].id == r2[i].id);
        CHECK(approx_equal(r1[i].distance, r2[i].distance));
    }
    std::remove(path.c_str());

    // Header claiming 1 billion vectors must throw runtime_error (not bad_alloc)
    const std::string bad_path = "test_ivf_corrupt.idx";
    {
        std::ofstream out(bad_path, std::ios::binary);
        uint32_t magic = 0x56464956;
        int32_t dim_val = 8, metric_val = 0, nlist_val = 8, nprobe_val = 3, max_iters = 20;
        uint32_t seed = 42;
        uint8_t built = 1;
        uint64_t huge_count = 1000000000ULL;
        uint64_t clusters = 8;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&dim_val), sizeof(dim_val));
        out.write(reinterpret_cast<const char*>(&metric_val), sizeof(metric_val));
        out.write(reinterpret_cast<const char*>(&nlist_val), sizeof(nlist_val));
        out.write(reinterpret_cast<const char*>(&nprobe_val), sizeof(nprobe_val));
        out.write(reinterpret_cast<const char*>(&max_iters), sizeof(max_iters));
        out.write(reinterpret_cast<const char*>(&seed), sizeof(seed));
        out.write(reinterpret_cast<const char*>(&built), sizeof(built));
        out.write(reinterpret_cast<const char*>(&huge_count), sizeof(huge_count));
        out.write(reinterpret_cast<const char*>(&clusters), sizeof(clusters));
    }

    bool threw_runtime = false;
    try {
        loaded.load(bad_path);
    } catch (const std::runtime_error&) {
        threw_runtime = true;
    }
    CHECK(threw_runtime);
    CHECK(loaded.size() == 200); // Previous loaded index stays untouched
    std::remove(bad_path.c_str());
}

int main() {
    test_exact_match_when_probing_all_clusters();
    test_recall_improves_with_nprobe();
    test_edge_cases_and_dynamic_insert();
    test_save_load_and_corruption();

    std::cout << "All IVF tests passed!\n";
    return 0;
}