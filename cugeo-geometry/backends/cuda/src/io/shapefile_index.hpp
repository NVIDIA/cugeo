// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Host-side ESRI Shapefile header and .shx index parsing. Dependency-free so
// the rules are unit-testable without a device.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cugeo_geometry_cuda::shapefile {

enum ShapeType : int32_t {
    kNull = 0, kPoint = 1, kPolyLine = 3, kPolygon = 5, kMultiPoint = 8,
    kPointZ = 11, kPolyLineZ = 13, kPolygonZ = 15, kMultiPointZ = 18,
    kPointM = 21, kPolyLineM = 23, kPolygonM = 25, kMultiPointM = 28,
    kMultiPatch = 31
};

enum class Rejection { kNone, kMalformed, kUnsupported };

struct Header {
    int32_t shape_type = 0;
    uint64_t file_bytes = 0; // header file length in bytes
    double bbox[4] = {0, 0, 0, 0};
};

// Base family of a shape type: 0, 1, 3, 5 or 8. Z/M variants map to their
// base; returns -1 for codes that are not Shapefile shape types.
int base_type(int32_t shape_type);
bool has_z(int32_t shape_type);
bool is_m(int32_t shape_type);

// Parses and checks a 100-byte main file header (.shp or .shx share it): file
// code 9994, version 1000, a known shape type, and a file length equal to
// actual_bytes. MultiPatch is kUnsupported; everything else kMalformed.
Rejection parse_header(const uint8_t* bytes, uint64_t actual_bytes, Header& out, std::string& message);

// One record of the index: byte offset of the record header in the .shp and
// the content length in bytes, both from big-endian 16-bit-word counts. A
// negative word count maps outside every file so the device rejects it.
struct Entry {
    uint64_t offset = 0;
    uint64_t content_bytes = 0;
};

// Parses a complete .shx: the header, then (bytes - 100) / 8 entries.
Rejection parse_index(const uint8_t* shx, uint64_t bytes, Header& header,
                      std::vector<Entry>& entries, std::string& message);

} // namespace cugeo_geometry_cuda::shapefile
