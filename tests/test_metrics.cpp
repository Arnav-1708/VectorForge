#include "metrics.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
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

int main() {
    std::vector<float> a        = {1.0f, 2.0f, 3.0f};
    std::vector<float> b        = {4.0f, 5.0f, 6.0f};
    std::vector<float> scaled_a = {2.0f, 4.0f, 6.0f};   // same direction as a
    std::vector<float> x        = {1.0f, 0.0f};
    std::vector<float> y        = {0.0f, 1.0f};
    std::vector<float> neg_x    = {-1.0f, 0.0f};
    std::vector<float> zero     = {0.0f, 0.0f};

    // every component is off by 3, so 9 + 9 + 9
    CHECK(approx_equal(vf::l2_squared(a.data(), b.data(), 3), 27.0f));
    CHECK(approx_equal(vf::euclidean_distance(a.data(), b.data(), 3), std::sqrt(27.0f)));

    // 4 + 10 + 18
    CHECK(approx_equal(vf::dot_product(a.data(), b.data(), 3), 32.0f));

    CHECK(approx_equal(vf::cosine_similarity(a.data(), scaled_a.data(), 3), 1.0f));
    CHECK(approx_equal(vf::cosine_similarity(x.data(), y.data(), 2), 0.0f));
    CHECK(approx_equal(vf::cosine_similarity(x.data(), neg_x.data(), 2), -1.0f));
    CHECK(approx_equal(vf::cosine_similarity(zero.data(), x.data(), 2), 0.0f));

    // normalize copies, so a and b stay as they were
    std::vector<float> na = a;
    std::vector<float> nb = b;
    vf::normalize_vector(na.data(), 3);
    vf::normalize_vector(nb.data(), 3);

    // unit length, and a plain dot product now gives the cosine
    CHECK(approx_equal(vf::dot_product(na.data(), na.data(), 3), 1.0f));
    CHECK(approx_equal(vf::dot_product(na.data(), nb.data(), 3),
                       vf::cosine_similarity(a.data(), b.data(), 3)));

    // a zero vector has to stay zero, not become NaN
    std::vector<float> nzero = zero;
    vf::normalize_vector(nzero.data(), 2);
    CHECK(nzero[0] == 0.0f && nzero[1] == 0.0f);

    // ranking_distance: smaller means closer
    CHECK(approx_equal(
        vf::ranking_distance(a.data(), b.data(), 3, vf::MetricType::EUCLIDEAN),
        27.0f));   // squared, no sqrt
    CHECK(approx_equal(
        vf::ranking_distance(na.data(), nb.data(), 3, vf::MetricType::COSINE, true),
        1.0f - vf::cosine_similarity(a.data(), b.data(), 3)));
    CHECK(approx_equal(
        vf::ranking_distance(a.data(), b.data(), 3, vf::MetricType::DOT_PRODUCT),
        -32.0f));

    std::cout << "All metrics tests passed!\n";
    return 0;
}