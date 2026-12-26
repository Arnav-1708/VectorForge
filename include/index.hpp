#pragma once

#include "metrics.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vf {

struct SearchResult {
    uint64_t id;
    float distance;   // smaller is closer
};

// Common interface for the index types.
class Index {
public:
    virtual ~Index() = default;

    // vec holds dim() floats, and id must not already be in the index
    virtual void add(uint64_t id, const float* vec) = 0;

    // same, for count vectors laid out back to back (count * dim() floats)
    virtual void add_batch(const uint64_t* ids, const float* vectors, size_t count) = 0;

    // Brute force has nothing to do here; IVF trains its clusters.
    virtual void build() {}

    // up to k neighbours, closest first
    virtual std::vector<SearchResult> search(const float* query, int k) const = 0;

    // binary file
    virtual void save(const std::string& filepath) const = 0;
    virtual void load(const std::string& filepath) = 0;

    // mostly for tests and benchmarks
    virtual size_t size() const = 0;
    virtual int dim() const = 0;
    virtual MetricType metric() const = 0;
    virtual size_t memory_bytes() const = 0;
};

} // namespace vf