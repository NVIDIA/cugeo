// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "shapefile_index.hpp"

#include <cstring>

namespace cugeo_geometry_cuda::shapefile {
namespace {
uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
int32_t le32(const uint8_t* p) {
    return int32_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
}
// A big-endian signed word count as bytes. Negative counts become values no
// file can contain, so the device bounds check rejects the record.
uint64_t words_to_bytes(uint32_t raw) {
    const auto words = int32_t(raw);
    return words < 0 ? UINT64_MAX / 2 : uint64_t(words) * 2;
}
} // namespace

int base_type(int32_t type) {
    switch (type) {
    case kNull: return 0;
    case kPoint: case kPointZ: case kPointM: return 1;
    case kPolyLine: case kPolyLineZ: case kPolyLineM: return 3;
    case kPolygon: case kPolygonZ: case kPolygonM: return 5;
    case kMultiPoint: case kMultiPointZ: case kMultiPointM: return 8;
    default: return -1;
    }
}
bool has_z(int32_t type) { return type == kPointZ || type == kPolyLineZ || type == kPolygonZ || type == kMultiPointZ; }
bool is_m(int32_t type) { return type == kPointM || type == kPolyLineM || type == kPolygonM || type == kMultiPointM; }

Rejection parse_header(const uint8_t* bytes, uint64_t actual, Header& out, std::string& message) {
    if (!bytes || actual < 100) { message = "file is shorter than the 100-byte Shapefile header"; return Rejection::kMalformed; }
    if (be32(bytes) != 9994) { message = "file code is not 9994"; return Rejection::kMalformed; }
    if (le32(bytes + 28) != 1000) { message = "Shapefile version is not 1000"; return Rejection::kMalformed; }
    const auto type = le32(bytes + 32);
    if (type == kMultiPatch) { message = "MultiPatch shape type is not supported"; return Rejection::kUnsupported; }
    if (base_type(type) < 0) { message = "unknown shape type " + std::to_string(type); return Rejection::kMalformed; }
    const auto length = words_to_bytes(be32(bytes + 24));
    if (length != actual) {
        message = "header file length " + std::to_string(length) + " differs from the " + std::to_string(actual) +
                  "-byte file (truncated or trailing bytes)";
        return Rejection::kMalformed;
    }
    out.shape_type = type;
    out.file_bytes = length;
    std::memcpy(out.bbox, bytes + 36, sizeof(out.bbox));
    return Rejection::kNone;
}

Rejection parse_index(const uint8_t* shx, uint64_t bytes, Header& header, std::vector<Entry>& entries,
                      std::string& message) {
    const auto rejection = parse_header(shx, bytes, header, message);
    if (rejection != Rejection::kNone) { message = ".shx " + message; return rejection; }
    if ((bytes - 100) % 8) { message = ".shx record area is not a whole number of 8-byte entries"; return Rejection::kMalformed; }
    const uint64_t n = (bytes - 100) / 8;
    entries.resize(n);
    for (uint64_t i = 0; i < n; ++i) {
        const auto* p = shx + 100 + 8 * i;
        entries[i] = {words_to_bytes(be32(p)), words_to_bytes(be32(p + 4))};
    }
    return Rejection::kNone;
}

} // namespace cugeo_geometry_cuda::shapefile
