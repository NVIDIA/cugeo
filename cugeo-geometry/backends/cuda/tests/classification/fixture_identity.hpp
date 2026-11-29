// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <istream>
#include <stdexcept>

namespace cugeo_geometry_cuda_fixture {

enum class Kind { classification, proximity, rows };
struct Schema {
    std::array<char, 8> magic;
    std::array<unsigned char, 32> identity;
};
struct Frozen {
    Kind kind;
    const char* bytes;
    std::size_t size;
};
extern const Schema schemas[3];
extern const Frozen frozen[];
extern const std::size_t frozen_count;

// Leave the stream at the payload only after accepting the current schema or
// comparing every byte with an independently pinned historical fixture.
inline void read_header(std::istream& input, Kind kind) {
    const auto reject = [] {
        throw std::runtime_error("fixture schema identity is missing, unknown or mismatched");
    };
    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    if (!input) reject();
    const auto& schema = schemas[static_cast<std::size_t>(kind)];
    if (magic == schema.magic) {
        std::array<unsigned char, 32> identity{};
        input.read(reinterpret_cast<char*>(identity.data()), identity.size());
        if (!input || identity != schema.identity) reject();
        return;
    }
    input.seekg(0, std::ios::end);
    const auto size = input.tellg();
    if (!input || size < 0) reject();
    for (std::size_t i = 0; i < frozen_count; ++i) {
        const auto& candidate = frozen[i];
        if (candidate.kind != kind || static_cast<std::size_t>(size) != candidate.size) continue;
        input.clear();
        input.seekg(0);
        std::array<char, 4096> block{};
        std::size_t offset = 0;
        while (offset < candidate.size) {
            const auto count = std::min(block.size(), candidate.size - offset);
            input.read(block.data(), count);
            if (!input || std::memcmp(block.data(), candidate.bytes + offset, count)) break;
            offset += count;
        }
        if (offset == candidate.size) {
            input.clear();
            input.seekg(magic.size());
            return;
        }
    }
    reject();
}

}  // namespace cugeo_geometry_cuda_fixture
