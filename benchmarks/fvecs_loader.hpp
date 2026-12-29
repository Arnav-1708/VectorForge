#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vf {

struct FvecsDataset {
    int dim = 0;
    size_t count = 0;
    std::vector<float> data; // Flat N * dim storage
};

// Loads a standard TEXMEX .fvecs binary file:
// repeated records of [int32_t dim][float x dim].
// If max_vectors > 0, loads at most max_vectors vectors.
inline FvecsDataset load_fvecs(const std::string& filepath, size_t max_vectors = 0) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open .fvecs file: " + filepath);
    }

    const std::streampos end_pos = in.tellg();
    if (end_pos == std::streampos(-1) || end_pos < static_cast<std::streamoff>(sizeof(int32_t))) {
        throw std::runtime_error("Empty or unreadable .fvecs file: " + filepath);
    }
    const uint64_t file_bytes = static_cast<uint64_t>(end_pos);

    in.seekg(0, std::ios::beg);
    int32_t first_dim = 0;
    in.read(reinterpret_cast<char*>(&first_dim), sizeof(first_dim));
    if (!in || first_dim <= 0) {
        throw std::runtime_error("Invalid dimension header in .fvecs file: " + filepath);
    }

    const uint64_t dim_u64 = static_cast<uint64_t>(first_dim);
    const uint64_t record_bytes = sizeof(int32_t) + dim_u64 * sizeof(float);
    if (file_bytes % record_bytes != 0) {
        throw std::runtime_error("Truncated or misaligned .fvecs file: " + filepath);
    }

    const uint64_t total_vectors = file_bytes / record_bytes;
    const size_t to_read = (max_vectors > 0 && max_vectors < total_vectors)
                               ? max_vectors
                               : static_cast<size_t>(total_vectors);

    FvecsDataset dataset;
    dataset.dim = static_cast<int>(first_dim);
    dataset.count = to_read;
    dataset.data.resize(to_read * static_cast<size_t>(first_dim));

    in.seekg(0, std::ios::beg);
    const std::streamsize vec_bytes =
        static_cast<std::streamsize>(dim_u64 * sizeof(float));

    for (size_t i = 0; i < to_read; ++i) {
        int32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (!in || d != first_dim) {
            throw std::runtime_error("Inconsistent vector dimension at record " +
                                     std::to_string(i) + " in: " + filepath);
        }

        float* dest = dataset.data.data() + i * static_cast<size_t>(first_dim);
        in.read(reinterpret_cast<char*>(dest), vec_bytes);
        if (!in) {
            throw std::runtime_error("Unexpected EOF while reading record " +
                                     std::to_string(i) + " in: " + filepath);
        }
    }

    return dataset;
}

} // namespace vf