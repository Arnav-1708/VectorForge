#pragma once

#include "index.hpp"

#include <unordered_set>

namespace vf {

// Exact search: compares the query against every stored vector.
class BruteForceIndex : public Index {
public:
    explicit BruteForceIndex(int dim, MetricType metric = MetricType::EUCLIDEAN);

    void add(uint64_t id, const float* vec) override;
    void add_batch(const uint64_t* ids, const float* vectors, size_t count) override;
    std::vector<SearchResult> search(const float* query, int k) const override;

    void save(const std::string& filepath) const override;
    void load(const std::string& filepath) override;

    size_t size() const override { return ids_.size(); }
    int dim() const override { return dim_; }
    MetricType metric() const override { return metric_; }
    size_t memory_bytes() const override;

private:
    int dim_;
    MetricType metric_;

    std::vector<float> data_;             // all vectors back to back, dim_ floats each
    std::vector<uint64_t> ids_;           // ids_[i] belongs to the i-th vector
    std::unordered_set<uint64_t> id_set_; // quick duplicate check
};

} // namespace vf