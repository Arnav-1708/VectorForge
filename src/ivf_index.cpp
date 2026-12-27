#include "ivf_index.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace vf {

namespace {
// 4-byte file signature: ASCII "VFIV" (VectorForge IVF)
constexpr uint32_t kIVFMagic = 0x56464956;
} // namespace

IVFIndex::IVFIndex(int dim,
                   MetricType metric,
                   int nlist,
                   int nprobe,
                   int max_iters,
                   uint32_t seed)
    : dim_(dim),
      metric_(metric),
      nlist_(nlist),
      nprobe_(nprobe),
      max_iters_(max_iters),
      seed_(seed) {
    if (dim_ <= 0) {
        throw std::invalid_argument("Vector dimension must be positive");
    }
    if (nlist_ <= 0) {
        throw std::invalid_argument("nlist must be positive");
    }
    if (nprobe_ <= 0) {
        throw std::invalid_argument("nprobe must be positive");
    }
    if (max_iters_ <= 0) {
        throw std::invalid_argument("max_iters must be positive");
    }
}

void IVFIndex::set_nprobe(int nprobe) {
    if (nprobe <= 0) {
        throw std::invalid_argument("nprobe must be positive");
    }
    nprobe_ = nprobe;
}

float IVFIndex::kmeans_distance(const float* vec, const float* centroid) const {
    // For EUCLIDEAN and DOT_PRODUCT, group nearby points using squared L2 so
    // cluster means minimize within-cluster variance.
    // For COSINE, both stored vectors and centroids are unit-normalized, so
    // squared L2 (2 - 2*dot) is strictly non-negative and gives the exact same
    // nearest centroid as cosine distance (1 - dot).
    return l2_squared(vec, centroid, dim_);
}

uint32_t IVFIndex::find_nearest_centroid(const float* vec) const {
    uint32_t best_c = 0;
    float best_dist = std::numeric_limits<float>::infinity();

    for (size_t c = 0; c < actual_nlist_; ++c) {
        const float* centroid_ptr = centroids_.data() + c * static_cast<size_t>(dim_);
        float dist = kmeans_distance(vec, centroid_ptr);
        if (dist < best_dist) {
            best_dist = dist;
            best_c = static_cast<uint32_t>(c);
        }
    }
    return best_c;
}

void IVFIndex::add(uint64_t id, const float* vec) {
    if (vec == nullptr) {
        throw std::invalid_argument("Input vector pointer cannot be null");
    }
    if (id_set_.count(id) > 0) {
        throw std::invalid_argument("Duplicate vector ID: " + std::to_string(id));
    }
    if (ids_.size() >= std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("IVFIndex reached maximum supported vector count");
    }

    size_t offset = data_.size();
    uint32_t internal_idx = static_cast<uint32_t>(ids_.size());

    data_.insert(data_.end(), vec, vec + dim_);
    if (metric_ == MetricType::COSINE) {
        normalize_vector(data_.data() + offset, dim_);
    }

    ids_.push_back(id);
    id_set_.insert(id);

    // If centroids are already trained, route this new vector straight into its
    // nearest bucket. If build() ran while empty (0 centroids), require a rebuild.
    if (is_built_) {
        if (actual_nlist_ > 0) {
            uint32_t cluster = find_nearest_centroid(data_.data() + offset);
            inverted_lists_[cluster].push_back(internal_idx);
        } else {
            is_built_ = false;
        }
    }
}

void IVFIndex::add_batch(const uint64_t* ids, const float* vectors, size_t count) {
    if (count == 0) {
        return;
    }
    if (ids == nullptr || vectors == nullptr) {
        throw std::invalid_argument("Batch IDs or vectors pointer cannot be null");
    }
    if (count > std::numeric_limits<uint32_t>::max() - ids_.size()) {
        throw std::runtime_error("Batch exceeds maximum supported vector count");
    }

    // Validate all IDs upfront so a duplicate never leaves a partial insert
    std::unordered_set<uint64_t> batch_ids;
    batch_ids.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (id_set_.count(ids[i]) > 0 || !batch_ids.insert(ids[i]).second) {
            throw std::invalid_argument("Duplicate vector ID: " + std::to_string(ids[i]));
        }
    }

    // Geometric growth keeps repeated small batches O(N) while reserving in one
    // shot for large bulk loads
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

void IVFIndex::init_centroids_kmeans_pp(size_t k_clusters) {
    const size_t n = ids_.size();
    const size_t dim_sz = static_cast<size_t>(dim_);

    centroids_.assign(k_clusters * dim_sz, 0.0f);
    std::mt19937 rng(seed_);

    // Pick the first centroid uniformly at random from the dataset
    std::uniform_int_distribution<size_t> uniform_idx(0, n - 1);
    size_t first = uniform_idx(rng);
    std::copy_n(data_.data() + first * dim_sz, dim_sz, centroids_.data());

    // Track each vector's squared distance to its nearest chosen centroid so far
    std::vector<double> min_dist_sq(n, std::numeric_limits<double>::infinity());

    for (size_t c = 1; c < k_clusters; ++c) {
        const float* prev_centroid = centroids_.data() + (c - 1) * dim_sz;
        double total_weight = 0.0;

        for (size_t i = 0; i < n; ++i) {
            const float* vec_ptr = data_.data() + i * dim_sz;
            double d = static_cast<double>(kmeans_distance(vec_ptr, prev_centroid));
            if (d < min_dist_sq[i]) {
                min_dist_sq[i] = d;
            }
            total_weight += min_dist_sq[i];
        }

        // Sample the next centroid with probability proportional to min_dist_sq
        size_t chosen = n - 1;
        if (total_weight <= 0.0) {
            chosen = uniform_idx(rng);
        } else {
            std::uniform_real_distribution<double> pick(0.0, total_weight);
            double target = pick(rng);
            double running = 0.0;
            for (size_t i = 0; i < n; ++i) {
                running += min_dist_sq[i];
                if (running >= target) {
                    chosen = i;
                    break;
                }
            }
        }

        std::copy_n(data_.data() + chosen * dim_sz, dim_sz, centroids_.data() + c * dim_sz);
    }
}

void IVFIndex::build() {
    const size_t n = ids_.size();
    const size_t dim_sz = static_cast<size_t>(dim_);

    if (n == 0) {
        centroids_.clear();
        inverted_lists_.clear();
        actual_nlist_ = 0;
        is_built_ = true;
        return;
    }

    // Clamp cluster count if fewer vectors were inserted than nlist_
    actual_nlist_ = std::min(static_cast<size_t>(nlist_), n);

    // Step 1: Pick well-spread starting centroids via K-Means++
    init_centroids_kmeans_pp(actual_nlist_);

    // Step 2: Run Lloyd's K-Means iterations
    std::vector<uint32_t> assignments(n, std::numeric_limits<uint32_t>::max());
    std::vector<double> sums(actual_nlist_ * dim_sz, 0.0);
    std::vector<size_t> counts(actual_nlist_, 0);
    std::mt19937 rng(seed_ + 1);
    std::uniform_int_distribution<size_t> uniform_idx(0, n - 1);

    bool converged = false;
    for (int iter = 0; iter < max_iters_; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        bool changed = false;

        // E-step: assign every vector to its nearest centroid
        for (size_t i = 0; i < n; ++i) {
            const float* vec_ptr = data_.data() + i * dim_sz;
            uint32_t best_c = find_nearest_centroid(vec_ptr);

            if (best_c != assignments[i]) {
                assignments[i] = best_c;
                changed = true;
            }

            counts[best_c]++;
            double* sum_ptr = sums.data() + static_cast<size_t>(best_c) * dim_sz;
            for (size_t d = 0; d < dim_sz; ++d) {
                sum_ptr[d] += static_cast<double>(vec_ptr[d]);
            }
        }

        if (!changed) {
            converged = true;
            break;
        }

        // M-step: recompute each centroid as the mean of its assigned vectors
        for (size_t c = 0; c < actual_nlist_; ++c) {
            float* centroid_ptr = centroids_.data() + c * dim_sz;

            if (counts[c] > 0) {
                double inv_count = 1.0 / static_cast<double>(counts[c]);
                const double* sum_ptr = sums.data() + c * dim_sz;
                for (size_t d = 0; d < dim_sz; ++d) {
                    centroid_ptr[d] = static_cast<float>(sum_ptr[d] * inv_count);
                }
                // Keep centroids unit-length for Spherical K-Means (Cosine)
                if (metric_ == MetricType::COSINE) {
                    normalize_vector(centroid_ptr, dim_);
                }
            } else {
                // Rescue empty cluster by re-seeding to an existing vector
                size_t fallback = uniform_idx(rng);
                std::copy_n(data_.data() + fallback * dim_sz, dim_sz, centroid_ptr);
            }
        }
    }

    // Step 3: Populate inverted lists using the final centroids
    inverted_lists_.assign(actual_nlist_, {});
    for (size_t i = 0; i < n; ++i) {
        uint32_t bucket = converged
                              ? assignments[i]
                              : find_nearest_centroid(data_.data() + i * dim_sz);
        inverted_lists_[bucket].push_back(static_cast<uint32_t>(i));
    }

    is_built_ = true;
}

std::vector<SearchResult> IVFIndex::search(const float* query, int k) const {
    if (query == nullptr) {
        throw std::invalid_argument("Query vector pointer cannot be null");
    }
    if (k <= 0 || ids_.empty()) {
        return {};
    }
    if (!is_built_ || actual_nlist_ == 0) {
        throw std::runtime_error("IVFIndex must be built before searching; call build() first");
    }

    const size_t dim_sz = static_cast<size_t>(dim_);
    const size_t top_k = std::min(static_cast<size_t>(k), ids_.size());
    const size_t probes = std::min(static_cast<size_t>(nprobe_), actual_nlist_);

    std::vector<float> normalized_query;
    const float* q_ptr = query;
    bool use_normalized = false;

    if (metric_ == MetricType::COSINE) {
        normalized_query.assign(query, query + dim_);
        normalize_vector(normalized_query.data(), dim_);
        q_ptr = normalized_query.data();
        use_normalized = true;
    }

    // Stage 1: Find the `probes` closest centroids using a max-heap
    using ClusterCandidate = std::pair<float, uint32_t>;
    std::priority_queue<ClusterCandidate> cluster_heap;

    for (size_t c = 0; c < actual_nlist_; ++c) {
        const float* centroid_ptr = centroids_.data() + c * dim_sz;
        float dist = ranking_distance(q_ptr, centroid_ptr, dim_, metric_, use_normalized);

        if (cluster_heap.size() < probes) {
            cluster_heap.push({dist, static_cast<uint32_t>(c)});
        } else if (dist < cluster_heap.top().first) {
            cluster_heap.pop();
            cluster_heap.push({dist, static_cast<uint32_t>(c)});
        }
    }

    // Stage 2: Scan only the vectors inside the selected `probes` buckets
    using VecCandidate = std::pair<float, uint64_t>;
    std::priority_queue<VecCandidate> top_heap;

    while (!cluster_heap.empty()) {
        uint32_t cluster_id = cluster_heap.top().second;
        cluster_heap.pop();

        for (uint32_t idx : inverted_lists_[cluster_id]) {
            const float* vec_ptr = data_.data() + static_cast<size_t>(idx) * dim_sz;
            float dist = ranking_distance(q_ptr, vec_ptr, dim_, metric_, use_normalized);

            if (top_heap.size() < top_k) {
                top_heap.push({dist, ids_[idx]});
            } else if (dist < top_heap.top().first) {
                top_heap.pop();
                top_heap.push({dist, ids_[idx]});
            }
        }
    }

    // Pop back-to-front so results are sorted closest-first
    std::vector<SearchResult> results(top_heap.size());
    for (int i = static_cast<int>(results.size()) - 1; i >= 0; --i) {
        float dist = top_heap.top().first;
        uint64_t id = top_heap.top().second;
        top_heap.pop();

        if (metric_ == MetricType::EUCLIDEAN) {
            dist = std::sqrt(std::max(0.0f, dist));
        }

        results[i] = {id, dist};
    }

    return results;
}

void IVFIndex::save(const std::string& filepath) const {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file for saving: " + filepath);
    }

    int32_t dim_val = static_cast<int32_t>(dim_);
    int32_t metric_val = static_cast<int32_t>(metric_);
    int32_t nlist_val = static_cast<int32_t>(nlist_);
    int32_t nprobe_val = static_cast<int32_t>(nprobe_);
    int32_t max_iters_val = static_cast<int32_t>(max_iters_);
    uint32_t seed_val = seed_;
    uint8_t built_val = is_built_ ? 1 : 0;
    uint64_t count = static_cast<uint64_t>(ids_.size());
    uint64_t trained_clusters = static_cast<uint64_t>(actual_nlist_);

    out.write(reinterpret_cast<const char*>(&kIVFMagic), sizeof(kIVFMagic));
    out.write(reinterpret_cast<const char*>(&dim_val), sizeof(dim_val));
    out.write(reinterpret_cast<const char*>(&metric_val), sizeof(metric_val));
    out.write(reinterpret_cast<const char*>(&nlist_val), sizeof(nlist_val));
    out.write(reinterpret_cast<const char*>(&nprobe_val), sizeof(nprobe_val));
    out.write(reinterpret_cast<const char*>(&max_iters_val), sizeof(max_iters_val));
    out.write(reinterpret_cast<const char*>(&seed_val), sizeof(seed_val));
    out.write(reinterpret_cast<const char*>(&built_val), sizeof(built_val));
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(reinterpret_cast<const char*>(&trained_clusters), sizeof(trained_clusters));

    if (count > 0) {
        out.write(reinterpret_cast<const char*>(ids_.data()),
                  static_cast<std::streamsize>(count * sizeof(uint64_t)));
        out.write(reinterpret_cast<const char*>(data_.data()),
                  static_cast<std::streamsize>(data_.size() * sizeof(float)));
    }

    if (trained_clusters > 0) {
        out.write(reinterpret_cast<const char*>(centroids_.data()),
                  static_cast<std::streamsize>(centroids_.size() * sizeof(float)));
        for (size_t c = 0; c < actual_nlist_; ++c) {
            uint64_t list_sz = static_cast<uint64_t>(inverted_lists_[c].size());
            out.write(reinterpret_cast<const char*>(&list_sz), sizeof(list_sz));
            if (list_sz > 0) {
                out.write(reinterpret_cast<const char*>(inverted_lists_[c].data()),
                          static_cast<std::streamsize>(list_sz * sizeof(uint32_t)));
            }
        }
    }

    if (!out) {
        throw std::runtime_error("Error occurred while writing IVFIndex to: " + filepath);
    }
}

void IVFIndex::load(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file for loading: " + filepath);
    }

    uint32_t magic = 0;
    int32_t dim_val = 0;
    int32_t metric_val = 0;
    int32_t nlist_val = 0;
    int32_t nprobe_val = 0;
    int32_t max_iters_val = 0;
    uint32_t seed_val = 0;
    uint8_t built_val = 0;
    uint64_t count = 0;
    uint64_t trained_clusters = 0;

    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&dim_val), sizeof(dim_val));
    in.read(reinterpret_cast<char*>(&metric_val), sizeof(metric_val));
    in.read(reinterpret_cast<char*>(&nlist_val), sizeof(nlist_val));
    in.read(reinterpret_cast<char*>(&nprobe_val), sizeof(nprobe_val));
    in.read(reinterpret_cast<char*>(&max_iters_val), sizeof(max_iters_val));
    in.read(reinterpret_cast<char*>(&seed_val), sizeof(seed_val));
    in.read(reinterpret_cast<char*>(&built_val), sizeof(built_val));
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    in.read(reinterpret_cast<char*>(&trained_clusters), sizeof(trained_clusters));

    if (!in || magic != kIVFMagic) {
        throw std::runtime_error("Invalid or corrupted IVFIndex file: " + filepath);
    }
    if (dim_val <= 0 || metric_val < 0 || metric_val > 2 ||
        nlist_val <= 0 || nprobe_val <= 0 || max_iters_val <= 0 || built_val > 1) {
        throw std::runtime_error("Invalid IVFIndex metadata in file: " + filepath);
    }
    if (count > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("Vector count exceeds supported limit in file: " + filepath);
    }
    if ((built_val == 0 && trained_clusters != 0) ||
        (built_val == 1 && count == 0 && trained_clusters != 0) ||
        (built_val == 1 && count > 0 && (trained_clusters == 0 || trained_clusters > count))) {
        throw std::runtime_error("Inconsistent build state in IVFIndex file: " + filepath);
    }

    // Measure remaining bytes before allocating to protect against corrupted headers
    const std::streampos data_start = in.tellg();
    in.seekg(0, std::ios::end);
    const std::streampos file_end = in.tellg();
    const std::streamoff remaining_off = file_end - data_start;
    if (data_start == std::streampos(-1) || file_end == std::streampos(-1) || remaining_off < 0) {
        throw std::runtime_error("Failed to determine size of IVFIndex file: " + filepath);
    }
    in.seekg(data_start);
    if (!in) {
        throw std::runtime_error("Failed to seek in IVFIndex file: " + filepath);
    }

    uint64_t remaining = static_cast<uint64_t>(remaining_off);
    const uint64_t dim_u64 = static_cast<uint64_t>(dim_val);
    const uint64_t per_vector = sizeof(uint64_t) + dim_u64 * sizeof(float);
    if (count > remaining / per_vector) {
        throw std::runtime_error("Truncated IVFIndex vector payload: " + filepath);
    }
    remaining -= count * per_vector;

    const uint64_t per_cluster_min = dim_u64 * sizeof(float) + sizeof(uint64_t);
    if (trained_clusters > remaining / per_cluster_min) {
        throw std::runtime_error("Truncated IVFIndex cluster payload: " + filepath);
    }
    remaining -= trained_clusters * dim_u64 * sizeof(float);

    std::vector<uint64_t> new_ids(count);
    std::vector<float> new_data(count * static_cast<size_t>(dim_val));
    if (count > 0) {
        in.read(reinterpret_cast<char*>(new_ids.data()),
                static_cast<std::streamsize>(count * sizeof(uint64_t)));
        in.read(reinterpret_cast<char*>(new_data.data()),
                static_cast<std::streamsize>(new_data.size() * sizeof(float)));
    }

    std::vector<float> new_centroids;
    std::vector<std::vector<uint32_t>> new_lists;
    if (trained_clusters > 0) {
        new_centroids.resize(trained_clusters * static_cast<size_t>(dim_val));
        in.read(reinterpret_cast<char*>(new_centroids.data()),
                static_cast<std::streamsize>(new_centroids.size() * sizeof(float)));

        new_lists.resize(trained_clusters);
        std::vector<uint8_t> seen(count, 0);
        uint64_t total_entries = 0;

        for (size_t c = 0; c < trained_clusters; ++c) {
            if (remaining < sizeof(uint64_t)) {
                throw std::runtime_error("Truncated inverted list header in: " + filepath);
            }
            uint64_t list_sz = 0;
            in.read(reinterpret_cast<char*>(&list_sz), sizeof(list_sz));
            remaining -= sizeof(uint64_t);

            if (!in || list_sz > remaining / sizeof(uint32_t) || list_sz > count - total_entries) {
                throw std::runtime_error("Invalid or truncated inverted list in: " + filepath);
            }

            new_lists[c].resize(list_sz);
            if (list_sz > 0) {
                in.read(reinterpret_cast<char*>(new_lists[c].data()),
                        static_cast<std::streamsize>(list_sz * sizeof(uint32_t)));
                remaining -= list_sz * sizeof(uint32_t);
            }
            if (!in) {
                throw std::runtime_error("Error reading inverted list in: " + filepath);
            }

            for (uint32_t idx : new_lists[c]) {
                if (idx >= count || seen[idx]) {
                    throw std::runtime_error("Corrupted inverted list index in: " + filepath);
                }
                seen[idx] = 1;
            }
            total_entries += list_sz;
        }

        if (total_entries != count) {
            throw std::runtime_error("Inverted list entries do not match vector count in: " + filepath);
        }
    }

    if (!in) {
        throw std::runtime_error("Error reading IVFIndex file: " + filepath);
    }

    std::unordered_set<uint64_t> new_id_set;
    new_id_set.reserve(count);
    for (uint64_t id : new_ids) {
        if (!new_id_set.insert(id).second) {
            throw std::runtime_error("Corrupted IVFIndex file contains duplicate IDs");
        }
    }

    // Commit loaded state only after all validation succeeds
    dim_ = static_cast<int>(dim_val);
    metric_ = static_cast<MetricType>(metric_val);
    nlist_ = static_cast<int>(nlist_val);
    nprobe_ = static_cast<int>(nprobe_val);
    max_iters_ = static_cast<int>(max_iters_val);
    seed_ = seed_val;
    is_built_ = (built_val == 1);
    actual_nlist_ = static_cast<size_t>(trained_clusters);
    ids_ = std::move(new_ids);
    data_ = std::move(new_data);
    id_set_ = std::move(new_id_set);
    centroids_ = std::move(new_centroids);
    inverted_lists_ = std::move(new_lists);
}

size_t IVFIndex::memory_bytes() const {
    size_t bytes = data_.capacity() * sizeof(float)
                 + ids_.capacity() * sizeof(uint64_t)
                 + id_set_.bucket_count() * sizeof(void*)
                 + id_set_.size() * (sizeof(void*) + sizeof(uint64_t))
                 + centroids_.capacity() * sizeof(float)
                 + inverted_lists_.capacity() * sizeof(std::vector<uint32_t>);

    for (const auto& list : inverted_lists_) {
        bytes += list.capacity() * sizeof(uint32_t);
    }
    return bytes;
}

} // namespace vf