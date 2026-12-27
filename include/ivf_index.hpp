#pragma once

#include "index.hpp"
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace vf {

// Inverted file index: k-means the vectors into nlist clusters,
// then only scan the nprobe closest ones for each query.
class IVFIndex : public Index {
public:
    IVFIndex(int dim, MetricType metric = MetricType::EUCLIDEAN,
             int nlist = 16, int nprobe = 4,
             int max_iters = 20,   // k-means iteration cap
             uint32_t seed = 42);  // fixed so runs are repeatable

    void add(uint64_t id, const float* vec) override;
    void add_batch(const uint64_t* ids, const float* vectors, size_t count) override;
    void build() override;
    std::vector<SearchResult> search(const float* query, int k) const override;

    void save(const std::string& filepath) const override;
    void load(const std::string& filepath) override;

    size_t size() const override { return ids_.size(); }
    int dim() const override { return dim_; }
    MetricType metric() const override { return metric_; }
    size_t memory_bytes() const override;

    // can be changed without rebuilding, handy for recall vs latency runs
    void set_nprobe(int nprobe);
    int nprobe() const { return nprobe_; }
    int nlist() const { return nlist_; }
    size_t actual_nlist() const { return actual_nlist_; }
    bool is_built() const { return is_built_; }

private:
    float kmeans_distance(const float* vec, const float* centroid) const;
    uint32_t find_nearest_centroid(const float* vec) const;

    // k-means++ spreads the starting points out, fewer empty clusters
    void init_centroids_kmeans_pp(size_t k_clusters);

    int dim_;
    MetricType metric_;
    int nlist_;
    int nprobe_;
    int max_iters_;
    uint32_t seed_;

    bool is_built_ = false;
    size_t actual_nlist_ = 0;  // can be < nlist_ if there are few vectors

    std::vector<float> data_;  // N * dim_
    std::vector<uint64_t> ids_;
    std::unordered_set<uint64_t> id_set_;
    std::vector<float> centroids_;  // actual_nlist_ * dim_
    std::vector<std::vector<uint32_t>> inverted_lists_;  // indices into ids_, per cluster
};

} // namespace vf