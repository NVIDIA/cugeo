// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "../geometry/exact_distance_reference.hpp"
#include "region_members_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace distance_test {

inline void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

inline void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

inline cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value, std::int32_t srid) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = value + 1;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = srid;
    return result;
}

using cugeo::geometry::cuda::test_support::Device;

template <class T>
Device device_copy(const std::vector<T>& host) {
    Device out(host.size() * sizeof(T));
    if (host.empty()) return out;
    cuda(cudaMemcpy(out.pointer, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
         "upload");
    // A pageable upload may return before its DMA lands, and the legacy
    // stream it runs on does not order the non-blocking producer stream:
    // the bytes are ready only once the device drains.
    cuda(cudaDeviceSynchronize(), "upload");
    return out;
}

template <class T>
std::vector<T> download(const void* pointer, std::size_t count) {
    std::vector<T> host(count);
    if (count)
        cuda(cudaMemcpy(host.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost),
             "download");
    return host;
}

struct Geometry {
    cugeo_geometry_cuda_geometry* value{};
    Geometry() = default;
    Geometry(Geometry&& other) noexcept : value(other.value) { other.value = nullptr; }
    Geometry& operator=(Geometry&& other) noexcept {
        std::swap(value, other.value);
        return *this;
    }
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

// One request in host terms. An absent map makes that side a constant row.
struct Pairs {
    std::uint32_t operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    cugeo_geometry_cuda_distance_mode distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    std::uint64_t count = 0;
    std::optional<std::vector<std::uint64_t>> left_rows, right_rows;
    std::uint64_t left_row = 0, right_row = 0;
    double radius = 0;
    std::optional<std::vector<double>> radii;
    std::optional<std::vector<std::uint8_t>> radii_valid;
    std::optional<std::vector<std::uint8_t>> modes;
};

struct Outcome {
    cugeo_geometry_cuda_status status{};
    std::string message;
    std::vector<double> distances;
    std::vector<std::uint8_t> booleans, valid;
    cugeo_geometry_cuda_stats stats{};
};

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context{};
    CUcontext native{};
    std::int32_t ordinal{};
    cudaStream_t stream{};

    // `output_rows` bounds every result of the context (and so a cursor's
    // batches).
    explicit Fixture(std::uint64_t output_rows = UINT64_C(1) << 20,
                     std::uint64_t point_tile = 128, std::uint64_t* limit = nullptr) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(512) * 1024 * 1024;

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        if (limit) {
            options.owned_device_limit_state = limit;
            options.owned_device_limit = [](void* state, std::uint64_t) {
                return *static_cast<std::uint64_t*>(state);
            };
        }
        options.output_rows = output_rows;
        options.point_tile = point_tile;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &diagnostic), diagnostic);
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    }
    ~Fixture() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
    Fixture(const Fixture&) = delete;

    // A WKT column (nullopt = NULL) decoded as `kind`; `version` names its
    // identity (by default one per SRID).
    Geometry decode(const std::vector<std::optional<std::string>>& rows,
                    std::uint32_t kind = CUGEO_GEOMETRY_CUDA_ANY, std::int32_t srid = 4326,
                    std::uint64_t version = 0) {
        std::string chars;
        std::vector<std::int32_t> offsets{0};
        std::vector<std::uint8_t> validity((rows.size() + 7) / 8, 0);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (rows[i]) {
                chars += *rows[i];
                validity[i / 8] |= std::uint8_t(1u << (i % 8));
            }
            offsets.push_back(std::int32_t(chars.size()));
        }
        std::vector<char> bytes(chars.begin(), chars.end());
        Device d_chars = device_copy(bytes), d_offsets = device_copy(offsets),
               d_validity = device_copy(validity);
        auto input = descriptor<cugeo_geometry_cuda_cuda_wkt_column_desc>();
        input.kind = kind;
        input.rows = rows.size();
        input.chars = static_cast<const std::uint8_t*>(d_chars.pointer);
        input.chars_bytes = chars.size();
        input.offsets = d_offsets.pointer;
        input.offsets_bytes = offsets.size() * 4;
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
        input.validity = static_cast<const std::uint8_t*>(d_validity.pointer);
        input.validity_bytes = validity.size();
        input.identity = identity(version ? version : 100 + std::uint64_t(srid), srid);
        input.cuda_context = native;
        input.device_ordinal = ordinal;
        input.producer_stream = reinterpret_cast<CUstream>(stream);
        Geometry out;
        cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_decode_wkt_device(context, &input, &out.value, &stats, &diagnostic),
              diagnostic);
        return out;
    }

    // A region column of `rows` filled through cugeo_geometry_cuda_geometry_fill_device;
    // `version` names its identity (by default one per SRID).
    Geometry fill(const std::vector<region_members::Row>& rows, std::int32_t srid = 4326,
                  std::uint64_t version = 0) {
        const region_members::Layout layout(rows);
        Geometry out;
        cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
        check(region_members::fill(context, native, ordinal, reinterpret_cast<CUstream>(stream),
                                   layout.desc(identity(version ? version : 100 + std::uint64_t(srid),
                                                        srid)),
                                   &out.value, &stats, &diagnostic),
              diagnostic);
        return out;
    }

    Geometry upload(const cugeo_geometry_cuda_geometry_desc& desc) {
        Geometry out;
        check(cugeo_geometry_cuda_geometry_upload(context, &desc, &out.value, &diagnostic), diagnostic);
        return out;
    }

    Outcome run(cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const Pairs& pairs) {
        const bool dwithin = pairs.operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        const std::size_t width = dwithin ? 1 : 8;
        const std::vector<std::uint64_t> none;
        Device d_left = device_copy(pairs.left_rows ? *pairs.left_rows : none);
        Device d_right = device_copy(pairs.right_rows ? *pairs.right_rows : none);
        Device d_radii = device_copy(pairs.radii ? *pairs.radii : std::vector<double>{});
        Device d_radii_valid =
            device_copy(pairs.radii_valid ? *pairs.radii_valid : std::vector<std::uint8_t>{});
        Device d_modes = device_copy(pairs.modes ? *pairs.modes : std::vector<std::uint8_t>{});
        Device d_values(pairs.count * width), d_valid(pairs.count);
        auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
        request.operation = pairs.operation;
        request.distance_mode = pairs.distance_mode;
        request.count = pairs.count;
        if (pairs.left_rows) {
            request.left_rows = static_cast<const std::uint64_t*>(d_left.pointer);
            request.left_rows_bytes = pairs.left_rows->size() * 8;
        }
        if (pairs.right_rows) {
            request.right_rows = static_cast<const std::uint64_t*>(d_right.pointer);
            request.right_rows_bytes = pairs.right_rows->size() * 8;
        }
        request.left_row = pairs.left_row;
        request.right_row = pairs.right_row;
        request.radius = pairs.radius;
        if (pairs.radii) {
            request.radii = static_cast<const double*>(d_radii.pointer);
            request.radii_bytes = pairs.radii->size() * 8;
        }
        if (pairs.radii_valid) {
            request.radii_valid = static_cast<const std::uint8_t*>(d_radii_valid.pointer);
            request.radii_valid_bytes = pairs.radii_valid->size();
        }
        if (pairs.modes) {
            request.modes = static_cast<const std::uint8_t*>(d_modes.pointer);
            request.modes_bytes = pairs.modes->size();
        }
        request.values = d_values.pointer;
        request.values_bytes = pairs.count * width;
        request.valid = static_cast<std::uint8_t*>(d_valid.pointer);
        request.valid_bytes = pairs.count;
        request.cuda_context = native;
        request.device_ordinal = ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(stream);
        Outcome out;
        out.stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        out.status = cugeo_geometry_cuda_measure_distance_pairs_device(context, left, right, &request,
                                                         &out.stats, &diagnostic);
        out.message = diagnostic.message;
        if (out.status != CUGEO_GEOMETRY_CUDA_SUCCESS) return out;
        if (dwithin) out.booleans = download<std::uint8_t>(d_values.pointer, pairs.count);
        else out.distances = download<double>(d_values.pointer, pairs.count);
        out.valid = download<std::uint8_t>(d_valid.pointer, pairs.count);
        return out;
    }
};

struct Radius {
    double value;
    std::uint8_t expected[2];  // ST_DWithin(a, b, r), ST_DWithin(b, a, r)
};

struct Reference {
    std::string left, right;
    double scale;
    std::optional<double> distance[2];  // ST_Distance(a, b), ST_Distance(b, a)
    std::vector<Radius> radii;
};

inline std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream in(line);
    std::string field;
    while (std::getline(in, field, '\t')) fields.push_back(field);
    return fields;
}

inline double number(const std::string& text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    expect(end && *end == '\0' && !text.empty(), "malformed reference number " + text);
    return value;
}

inline std::vector<Reference> references(const char* path) {
    std::ifstream in(path);
    expect(bool(in), std::string("cannot open ") + path);
    std::vector<Reference> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const auto fields = split(line);
        expect(fields.size() >= 7, "short reference row " + line.substr(0, 40));
        Reference r;
        r.left = fields[1];
        r.right = fields[2];
        expect(fields[3] == "b" || fields[3] == "f" || fields[3] == "x",
               "unknown reference path " + fields[3]);
        r.scale = number(fields[4]);
        for (int k = 0; k < 2; ++k)
            if (fields[5 + k] != "NULL") r.distance[k] = number(fields[5 + k]);
        for (std::size_t k = 7; k < fields.size(); ++k) {
            const auto first = fields[k].find(':'), second = fields[k].rfind(':');
            Radius radius{number(fields[k].substr(0, first)),
                          {std::uint8_t(fields[k][first + 1] == '1'),
                           std::uint8_t(fields[k][second + 1] == '1')}};
            r.radii.push_back(radius);
        }
        out.push_back(std::move(r));
    }
    expect(out.size() > 200, "reference corpus too small");
    return out;
}

inline std::vector<std::uint64_t> iota(std::uint64_t count) {
    std::vector<std::uint64_t> rows(count);
    for (std::uint64_t i = 0; i < count; ++i) rows[i] = i;
    return rows;
}

inline std::uint64_t bits(double value) {
    std::uint64_t out;
    std::memcpy(&out, &value, 8);
    return out;
}

using ExactRow = std::vector<exact_distance::Part>;

// Every row of `geometry` as oracle parts, read back from its storage: a
// Point-layout row is one point part; a region row one part per non-EMPTY
// member. NULL and EMPTY rows hold no part.
inline std::vector<ExactRow> exact_rows(Fixture& f, cugeo_geometry_cuda_geometry* geometry) {
    const auto host = region_members::host_storage(geometry, reinterpret_cast<CUstream>(f.stream));
    const auto& d = host.desc;
    const std::uint64_t stride = d.coordinate_stride_bytes / sizeof(double);
    const auto xy = [&](std::uint64_t v) {
        return exact_distance::Point{d.coordinates[stride * v], d.coordinates[stride * v + 1]};
    };
    std::vector<ExactRow> rows(d.rows);
    for (std::uint64_t r = 0; r < d.rows; ++r) {
        if (d.states[r] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        if (d.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            rows[r].push_back({exact_distance::Part::point, {{xy(r)}}});
            continue;
        }
        const std::uint8_t family = d.families[r];
        const auto kind = family == 1 || family == 4   ? exact_distance::Part::point
                          : family == 2 || family == 5 ? exact_distance::Part::line
                                                       : exact_distance::Part::polygon;
        for (std::uint64_t p = d.row_parts[r]; p < d.row_parts[r + 1]; ++p) {
            exact_distance::Part part{kind, {}};
            for (std::uint64_t g = d.part_rings[p]; g < d.part_rings[p + 1]; ++g) {
                std::vector<exact_distance::Point> sequence;
                for (std::uint64_t v = d.ring_coordinates[g]; v < d.ring_coordinates[g + 1]; ++v)
                    sequence.push_back(xy(v));
                part.rings.push_back(std::move(sequence));
            }
            if (!part.rings.empty() && !part.rings[0].empty()) rows[r].push_back(std::move(part));
        }
    }
    return rows;
}

// The largest coordinate magnitude of two rows, and whether every coordinate
// is finite.
inline std::pair<double, bool> magnitude(const ExactRow& a, const ExactRow& b) {
    double largest = 0;
    bool finite = true;
    for (const ExactRow* row : {&a, &b})
        for (const auto& part : *row)
            for (const auto& sequence : part.rings)
                for (const auto& v : sequence)
                    for (double c : {v.x, v.y}) {
                        if (std::isfinite(c)) largest = std::fmax(largest, std::fabs(c));
                        else finite = false;
                    }
    return {largest, finite};
}

// Counts of one replay's comparisons: values equal bit for bit or within the
// band; DWithin answers compared outside the band, accepted inside it, and
// decided by the exact oracle at radius 0 (with how many stored radius-0
// answers the oracle overrules); radii placed twice the band from the stored
// distance.
struct Tally {
    std::size_t identical = 0, in_band = 0, out_of_band = 0, either = 0, radius_zero = 0,
                overruled = 0, placed = 0;

    void print(const std::string& what) const {
        std::cout << what << ": " << identical << " values bit-identical and " << in_band
                  << " within the band; " << out_of_band << " DWithin answers outside the band, "
                  << either << " inside it, " << radius_zero << " at radius 0 decided exactly ("
                  << overruled << " stored answers overruled), " << placed
                  << " at radii two bands from the stored distance\n";
    }
    void require_coverage(const std::string& what) const {
        expect(radius_zero != 0, what + ": no radius-0 comparison");
        expect(out_of_band + placed != 0, what + ": no comparison outside the band");
    }
};

}  // namespace distance_test
