#include "brute_force.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Like assert, but still runs when NDEBUG is defined.
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__     \
                      << " -> " << #cond << "\n";                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

bool approx_equal(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

void test_euclidean_search() {
    vf::BruteForceIndex index(2, vf::MetricType::EUCLIDEAN);

    // the comments give each point's distance from the query (1, 1)
    std::vector<uint64_t> ids = {10, 20, 30, 40};
    std::vector<float> vecs = {
        0.0f, 0.0f,    // 10: sqrt(2)
        1.0f, 2.0f,    // 20: 1
        10.0f, 10.0f,  // 30: sqrt(162)
        1.0f, 1.5f     // 40: 0.5
    };
    index.add_batch(ids.data(), vecs.data(), ids.size());
    CHECK(index.size() == 4);

    std::vector<float> query = {1.0f, 1.0f};
    auto res = index.search(query.data(), 2);

    CHECK(res.size() == 2);
    CHECK(res[0].id == 40 && approx_equal(res[0].distance, 0.5f));
    CHECK(res[1].id == 20 && approx_equal(res[1].distance, 1.0f));
}

void test_cosine_search() {
    vf::BruteForceIndex index(2, vf::MetricType::COSINE);

    // v1 is deliberately long, since length shouldn't matter for cosine
    std::vector<float> v1 = {100.0f, 0.0f};
    std::vector<float> v2 = {1.0f, 1.0f};
    std::vector<float> v3 = {-1.0f, 0.0f};

    index.add(1, v1.data());
    index.add(2, v2.data());
    index.add(3, v3.data());

    std::vector<float> query = {1.0f, 0.0f};
    auto res = index.search(query.data(), 3);

    // same direction, then 45 degrees, then opposite
    CHECK(res.size() == 3);
    CHECK(res[0].id == 1 && approx_equal(res[0].distance, 0.0f));
    CHECK(res[1].id == 2 && approx_equal(res[1].distance, 1.0f - std::sqrt(0.5f)));
    CHECK(res[2].id == 3 && approx_equal(res[2].distance, 2.0f));
}

void test_dot_product_search() {
    vf::BruteForceIndex index(2, vf::MetricType::DOT_PRODUCT);

    std::vector<float> v1 = {1.0f, 2.0f};
    std::vector<float> v2 = {5.0f, 5.0f};
    index.add(1, v1.data());
    index.add(2, v2.data());

    std::vector<float> query = {2.0f, 3.0f};
    auto res = index.search(query.data(), 2);

    // distance is the negated dot product, so the bigger dot comes first
    CHECK(res[0].id == 2 && approx_equal(res[0].distance, -25.0f));
    CHECK(res[1].id == 1 && approx_equal(res[1].distance, -8.0f));
}

void test_edge_cases_and_atomic_batch() {
    vf::BruteForceIndex index(3, vf::MetricType::EUCLIDEAN);
    std::vector<float> q = {1.0f, 2.0f, 3.0f};

    // nothing in the index yet
    CHECK(index.search(q.data(), 5).empty());

    // ID 1 appears twice, so none of the batch should go in
    std::vector<uint64_t> bad_ids = {1, 2, 1};
    std::vector<float> bad_vecs = {1, 0, 0,  0, 1, 0,  0, 0, 1};
    bool threw_internal_dup = false;
    try {
        index.add_batch(bad_ids.data(), bad_vecs.data(), bad_ids.size());
    } catch (const std::invalid_argument&) {
        threw_internal_dup = true;
    }
    CHECK(threw_internal_dup);
    CHECK(index.size() == 0);

    index.add(7, q.data());
    CHECK(index.search(q.data(), 0).empty());

    // same idea, but now the clash is with an ID already stored
    std::vector<uint64_t> colliding_ids = {8, 7};
    std::vector<float> colliding_vecs = {0, 0, 0,  1, 1, 1};
    bool threw_existing_dup = false;
    try {
        index.add_batch(colliding_ids.data(), colliding_vecs.data(), colliding_ids.size());
    } catch (const std::invalid_argument&) {
        threw_existing_dup = true;
    }
    CHECK(threw_existing_dup);
    CHECK(index.size() == 1);

    // asking for more than we have just returns everything
    auto all = index.search(q.data(), 10);
    CHECK(all.size() == 1 && all[0].id == 7);

    // should count at least the vector and its ID
    CHECK(index.memory_bytes() >= 3 * sizeof(float) + sizeof(uint64_t));
}

void test_save_load_and_corrupted_file() {
    const std::string path = "test_bf_temp.idx";

    vf::BruteForceIndex original(3, vf::MetricType::COSINE);
    std::vector<uint64_t> ids = {100, 200, 300};
    std::vector<float> vecs = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        1.0f, 1.0f, 0.0f
    };
    original.add_batch(ids.data(), vecs.data(), ids.size());
    original.save(path);

    // different dim and metric on purpose, load() has to overwrite both
    vf::BruteForceIndex loaded(1, vf::MetricType::EUCLIDEAN);
    loaded.load(path);

    CHECK(loaded.dim() == 3);
    CHECK(loaded.metric() == vf::MetricType::COSINE);
    CHECK(loaded.size() == 3);

    std::vector<float> query = {0.9f, 0.8f, 0.0f};
    auto r1 = original.search(query.data(), 3);
    auto r2 = loaded.search(query.data(), 3);

    CHECK(r1.size() == r2.size());
    for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].id == r2[i].id);
        CHECK(approx_equal(r1[i].distance, r2[i].distance));
    }
    std::remove(path.c_str());

    // A header claiming a billion vectors with no data behind it.
    // We want runtime_error, not bad_alloc.
    const std::string bad_path = "test_bf_corrupt.idx";
    {
        std::ofstream out(bad_path, std::ios::binary);
        uint32_t magic = 0x56464246;
        int32_t dim_val = 3;
        int32_t metric_val = 0;
        uint64_t huge_count = 1000000000ULL;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&dim_val), sizeof(dim_val));
        out.write(reinterpret_cast<const char*>(&metric_val), sizeof(metric_val));
        out.write(reinterpret_cast<const char*>(&huge_count), sizeof(huge_count));
    }

    bool threw_runtime = false;
    try {
        loaded.load(bad_path);
    } catch (const std::runtime_error&) {
        threw_runtime = true;
    }
    CHECK(threw_runtime);
    CHECK(loaded.size() == 3);  // a failed load must not wipe what we had
    std::remove(bad_path.c_str());
}

int main() {
    test_euclidean_search();
    test_cosine_search();
    test_dot_product_search();
    test_edge_cases_and_atomic_batch();
    test_save_load_and_corrupted_file();

    std::cout << "All brute-force tests passed!\n";
    return 0;
}