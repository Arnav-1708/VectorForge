#include "brute_force.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf {

namespace {
// "VFBF" (VectorForge BruteForce), marks our files
constexpr uint32_t kBruteForceMagic = 0x56464246;
} // namespace

BruteForceIndex::BruteForceIndex(int dim, MetricType metric)
    : dim_(dim), metric_(metric) {
    if (dim_ <= 0) {
        throw std::invalid_argument("Vector dimension must be positive");
    }
}

void BruteForceIndex::add(uint64_t id, const float* vec) {
    if (vec == nullptr) {
        throw std::invalid_argument("Input vector pointer cannot be null");
    }
    if (id_set_.count(id) > 0) {
        throw std::invalid_argument("Duplicate vector ID: " + std::to_string(id));
    }

    size_t offset = data_.size();
    data_.insert(data_.end(), vec, vec + dim_);

    // normalize now, so cosine search is just a dot product later
    if (metric_ == MetricType::COSINE) {
        normalize_vector(data_.data() + offset, dim_);
    }

    ids_.push_back(id);
    id_set_.insert(id);
}

void BruteForceIndex::add_batch(const uint64_t* ids, const float* vectors, size_t count) {
    if (count == 0) {
        return;
    }
    if (ids == nullptr || vectors == nullptr) {
        throw std::invalid_argument("Batch IDs or vectors pointer cannot be null");
    }

    // check every ID first, so a duplicate can't leave half a batch inserted
    std::unordered_set<uint64_t> batch_ids;
    batch_ids.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (id_set_.count(ids[i]) > 0 || !batch_ids.insert(ids[i]).second) {
            throw std::invalid_argument("Duplicate vector ID: " + std::to_string(ids[i]));
        }
    }

    // at least double when growing, otherwise lots of small batches
    // would reallocate over and over
    size_t new_total = ids_.size() + count;
    if (new_total > ids_.capacity()) {
        size_t target = std::max(new_total, ids_.capacity() * 2);
        data_.reserve(target * static_cast<size_t>(dim_));
        ids_.reserve(target);
    }

    for (size_t i = 0; i < count; ++i) {
        add(ids[i], vectors + i * static_cast<size_t>(dim_));
    }
}

std::vector<SearchResult> BruteForceIndex::search(const float* query, int k) const {
    if (query == nullptr) {
        throw std::invalid_argument("Query vector pointer cannot be null");
    }
    if (k <= 0 || ids_.empty()) {
        return {};
    }

    size_t top_k = std::min(static_cast<size_t>(k), ids_.size());

    // cosine needs a normalized copy of the query, other metrics use it as is
    std::vector<float> normalized_query;
    const float* q_ptr = query;
    bool use_normalized = false;

    if (metric_ == MetricType::COSINE) {
        normalized_query.assign(query, query + dim_);
        normalize_vector(normalized_query.data(), dim_);
        q_ptr = normalized_query.data();
        use_normalized = true;
    }

    // max-heap: the worst of the current best k sits on top
    using Candidate = std::pair<float, uint64_t>;
    std::priority_queue<Candidate> max_heap;

    const size_t n = ids_.size();
    for (size_t i = 0; i < n; ++i) {
        const float* vec_ptr = data_.data() + i * static_cast<size_t>(dim_);
        float dist = ranking_distance(q_ptr, vec_ptr, dim_, metric_, use_normalized);

        if (max_heap.size() < top_k) {
            max_heap.push({dist, ids_[i]});
        } else if (dist < max_heap.top().first) {
            max_heap.pop();
            max_heap.push({dist, ids_[i]});
        }
    }

    // the heap gives worst first, so fill from the back
    std::vector<SearchResult> results(max_heap.size());
    for (int i = static_cast<int>(results.size()) - 1; i >= 0; --i) {
        float dist = max_heap.top().first;
        uint64_t id = max_heap.top().second;
        max_heap.pop();

        // sqrt only for the results we actually return
        if (metric_ == MetricType::EUCLIDEAN) {
            dist = std::sqrt(std::max(0.0f, dist));
        }

        results[i] = {id, dist};
    }

    return results;
}

void BruteForceIndex::save(const std::string& filepath) const {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file for saving: " + filepath);
    }

    // layout: magic, dim, metric, count, then all IDs, then all floats
    int32_t dim_val = static_cast<int32_t>(dim_);
    int32_t metric_val = static_cast<int32_t>(metric_);
    uint64_t count = static_cast<uint64_t>(ids_.size());

    out.write(reinterpret_cast<const char*>(&kBruteForceMagic), sizeof(kBruteForceMagic));
    out.write(reinterpret_cast<const char*>(&dim_val), sizeof(dim_val));
    out.write(reinterpret_cast<const char*>(&metric_val), sizeof(metric_val));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    if (count > 0) {
        out.write(reinterpret_cast<const char*>(ids_.data()),
                  static_cast<std::streamsize>(count * sizeof(uint64_t)));
        out.write(reinterpret_cast<const char*>(data_.data()),
                  static_cast<std::streamsize>(data_.size() * sizeof(float)));
    }

    if (!out) {
        throw std::runtime_error("Error occurred while writing index to: " + filepath);
    }
}

void BruteForceIndex::load(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file for loading: " + filepath);
    }

    uint32_t magic = 0;
    int32_t dim_val = 0;
    int32_t metric_val = 0;
    uint64_t count = 0;

    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&dim_val), sizeof(dim_val));
    in.read(reinterpret_cast<char*>(&metric_val), sizeof(metric_val));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));

    if (!in || magic != kBruteForceMagic) {
        throw std::runtime_error("Invalid or corrupted BruteForceIndex file: " + filepath);
    }
    if (dim_val <= 0 || metric_val < 0 || metric_val > 2) {
        throw std::runtime_error("Invalid index metadata in file: " + filepath);
    }

    // don't trust count: check the file is big enough before allocating
    const std::streampos data_start = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streampos file_end = in.tellg();
    const std::streamoff remaining_off = file_end - data_start;
    if (data_start == std::streampos(-1) || file_end == std::streampos(-1) || remaining_off < 0) {
        throw std::runtime_error("Failed to determine size of index file: " + filepath);
    }
    in.seekg(data_start);
    if (!in) {
        throw std::runtime_error("Failed to seek in index file: " + filepath);
    }

    const uint64_t remaining = static_cast<uint64_t>(remaining_off);
    const uint64_t per_vector =
        sizeof(uint64_t) + static_cast<uint64_t>(dim_val) * sizeof(float);
    if (count > remaining / per_vector) {
        throw std::runtime_error("Truncated or corrupted index file: " + filepath);
    }

    std::vector<uint64_t> new_ids(count);
    std::vector<float> new_data(count * static_cast<size_t>(dim_val));

    if (count > 0) {
        in.read(reinterpret_cast<char*>(new_ids.data()),
                static_cast<std::streamsize>(count * sizeof(uint64_t)));
        in.read(reinterpret_cast<char*>(new_data.data()),
                static_cast<std::streamsize>(new_data.size() * sizeof(float)));
    }

    if (!in) {
        throw std::runtime_error("Truncated or unreadable index file: " + filepath);
    }

    std::unordered_set<uint64_t> new_id_set;
    new_id_set.reserve(count);
    for (uint64_t id : new_ids) {
        if (!new_id_set.insert(id).second) {
            throw std::runtime_error("Corrupted index file contains duplicate IDs");
        }
    }

    // everything checked out, safe to replace the current contents
    dim_ = static_cast<int>(dim_val);
    metric_ = static_cast<MetricType>(metric_val);
    ids_ = std::move(new_ids);
    data_ = std::move(new_data);
    id_set_ = std::move(new_id_set);
}

size_t BruteForceIndex::memory_bytes() const {
    size_t vec_bytes = data_.capacity() * sizeof(float)
                     + ids_.capacity() * sizeof(uint64_t);
    // rough guess for the hash set: buckets, plus a node (pointer + key) per ID
    size_t set_bytes = id_set_.bucket_count() * sizeof(void*)
                     + id_set_.size() * (sizeof(void*) + sizeof(uint64_t));
    return vec_bytes + set_bytes;
}

} // namespace vf