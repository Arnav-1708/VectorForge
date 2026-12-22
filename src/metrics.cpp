#include "metrics.hpp"
#include <cmath>
#include <stdexcept>

namespace vf {

float l2_squared(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float euclidean_distance(const float* a, const float* b, int dim) {
    return std::sqrt(l2_squared(a, b, dim));
}

float dot_product(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float cosine_similarity(const float* a, const float* b, int dim) {
    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (int i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }

    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

void normalize_vector(float* vec, int dim) {
    float norm_sq = 0.0f;
    for (int i = 0; i < dim; ++i) {
        norm_sq += vec[i] * vec[i];
    }
    if (norm_sq == 0.0f) {
        return;
    }
    float inv_norm = 1.0f / std::sqrt(norm_sq);
    for (int i = 0; i < dim; ++i) {
        vec[i] *= inv_norm;
    }
}

float ranking_distance(const float* a, const float* b, int dim,
                       MetricType metric, bool is_normalized) {
    switch (metric) {
        case MetricType::EUCLIDEAN:
            return l2_squared(a, b, dim);
        case MetricType::COSINE:
            return is_normalized ? (1.0f - dot_product(a, b, dim))
                                 : (1.0f - cosine_similarity(a, b, dim));
        case MetricType::DOT_PRODUCT:
            return -dot_product(a, b, dim);
        default:
            throw std::invalid_argument("Unknown metric type");
    }
}

} // namespace vf