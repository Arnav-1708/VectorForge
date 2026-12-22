#pragma once

namespace vf {

enum class MetricType {
    EUCLIDEAN,
    COSINE,
    DOT_PRODUCT
};

float l2_squared(const float* a, const float* b, int dim);
float euclidean_distance(const float* a, const float* b, int dim);
float dot_product(const float* a, const float* b, int dim);
float cosine_similarity(const float* a, const float* b, int dim);

// Scales vec to unit length, in place. Zero vectors are left alone.
void normalize_vector(float* vec, int dim);

// Score for ranking results: smaller is always closer.
//   EUCLIDEAN    squared L2 (same ordering, no sqrt needed)
//   COSINE       1 - similarity (just 1 - dot if is_normalized)
//   DOT_PRODUCT  -dot
float ranking_distance(const float* a, const float* b, int dim,
                       MetricType metric, bool is_normalized = false);

} // namespace vf