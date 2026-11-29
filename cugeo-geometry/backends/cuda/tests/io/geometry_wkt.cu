// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Captured ST_AsText/ST_AsEWKT answers are in geometry_wkt_oracle.hpp.
// Negative maxdecimaldigits means zero; NULL rows are null strings.
#include "geometry_wkt_oracle.hpp"
#include "wkb_rows_fixture.hpp"
#include "../sdk/wkb_result_fixture.hpp"
#include "../sdk/geometry_spans.hpp"

#include <algorithm>
#include "cugeo/geometry/cuda/api.hpp"
#include <iostream>
#include <optional>

using namespace geoarrow_fixture;
using namespace wkb_rows;
namespace {
using Texts = std::vector<std::optional<std::string>>;

// The text of rows [first, first + count) (nullopt for a NULL row).
Texts texts(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, const wkt_oracle::Variant& variant, bool narrow,
            uint64_t first, uint64_t count) {
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT;
    desc.flags = (narrow ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS : 0u) |
                 (variant.extended ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT : 0u);
    desc.decimal_digits = uint32_t(std::max(variant.digits, 0));
    desc.first_row = first; desc.row_count = count;
    ArrowSchema schema{}; ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, &info, &stats, &d), d);
    expect(std::string(schema.format) == (narrow ? "u" : "U"), "WKT format");
    expect(std::string(schema.name ? schema.name : "") == "wkt", "WKT field name");
    expect(schema.metadata == nullptr, "WKT carries no extension metadata");
    expect(stats.h2d_bytes == 0, "WKT export copied through the host");
    const auto& a = array.array;
    expect(uint64_t(a.length) == count && a.n_buffers == 3 && a.offset == 0, "WKT array shape");
    std::vector<int64_t> offsets(count + 1);
    if (narrow) {
        const auto o = download<int32_t>(a.buffers[1], count + 1);
        std::copy(o.begin(), o.end(), offsets.begin());
    } else {
        offsets = download<int64_t>(a.buffers[1], count + 1);
    }
    expect(offsets[0] == 0 && uint64_t(offsets[count]) == info.payload_bytes, "WKT payload extent");
    const auto payload = download<char>(a.buffers[2], info.payload_bytes);
    std::vector<uint8_t> bits;
    if (a.buffers[0]) bits = download<uint8_t>(a.buffers[0], (count + 7) / 8);
    Texts out;
    int64_t nulls = 0;
    for (uint64_t i = 0; i < count; ++i) {
        expect(offsets[i] <= offsets[i + 1], "WKT offsets monotone");
        const bool valid = bits.empty() || ((bits[i / 8] >> (i % 8)) & 1);
        if (!valid) {
            expect(offsets[i] == offsets[i + 1], "NULL WKT row has bytes");
            ++nulls;
            out.emplace_back();
        } else {
            out.emplace_back(std::string(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]));
        }
    }
    expect(nulls == a.null_count && uint64_t(nulls) == info.null_count, "WKT null count");
    schema.release(&schema);
    a.release(const_cast<ArrowArray*>(&a));
    return out;
}

std::string label(const wkt_oracle::Set& set, std::size_t v, const char* path) {
    const auto& variant = set.variant[v];
    return std::string(set.name) + " (" + path + ", " + (variant.extended ? "ST_AsEWKT" : "ST_AsText") +
           (variant.default_digits ? "" : ", " + std::to_string(variant.digits)) + ")";
}

void compare(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, const wkt_oracle::Set& set, const char* path) {
    for (std::size_t v = 0; v < set.variants; ++v) {
        const auto& variant = set.variant[v];
        const auto wide = texts(context, g, variant, false, 0, set.rows);
        for (std::size_t i = 0; i < set.rows; ++i) {
            const char* expected = set.text[i * set.variants + v];
            if (bool(wide[i]) != bool(expected) || (expected && *wide[i] != expected))
                throw std::runtime_error(label(set, v, path) + ": row " + std::to_string(i) + " (" + set.wkb[i] +
                                         ") is " + (wide[i] ? '"' + *wide[i] + '"' : std::string("NULL")) +
                                         ", PostGIS " + (expected ? '"' + std::string(expected) + '"' : "NULL"));
        }
        expect(texts(context, g, variant, true, 0, set.rows) == wide, label(set, v, path) + ": narrow offsets");
        const uint64_t first = set.rows / 3, count = set.rows - first - set.rows / 5;
        const auto range = texts(context, g, variant, true, first, count);
        expect(std::equal(range.begin(), range.end(), wide.begin() + first), label(set, v, path) + ": row range");
        expect(texts(context, g, variant, false, first, 0).empty(), label(set, v, path) + ": empty range");
    }
}

// SDK-owned record storage of the oracle rows, with alternating byte orders.
cugeo_geometry_cuda_geometry* records(cugeo_geometry_cuda_context* context, const wkt_oracle::Set& set, uint64_t version) {
    std::vector<uint8_t> payload, states, dimensions, families;
    std::vector<int64_t> offsets{0};
    uint64_t parts = 0, rings = 0, vertices = 0;
    const auto nan = [](uint64_t bits) { double value; std::memcpy(&value, &bits, 8); return std::isnan(value); };
    for (std::size_t i = 0; i < set.rows; ++i) {
        if (!*set.wkb[i]) {
            states.push_back(CUGEO_GEOMETRY_CUDA_NULL); dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY); families.push_back(0);
        } else {
            const auto tree = *wkb_result_fixture::decode(set.wkb[i]);
            bool nonempty = false;
            wkb_result_fixture::visit(tree, [&](const auto&, const auto& leaf) {
                if (leaf.family > 3) return;
                ++parts;
                if (leaf.family == 3) rings += leaf.rings.size();
                for (const auto& ring : leaf.rings) {
                    const bool empty_point = leaf.family == 1 && nan(ring[0][0]) &&
                                             nan(ring[0][1]);
                    if (!empty_point) { vertices += ring.size(); nonempty = nonempty || !ring.empty(); }
                }
            });
            const auto wire = wkb_result_fixture::encode(tree, i % 2 == 0, i % 3 == 0, false);
            const auto bytes = unhex(wire.c_str());
            payload.insert(payload.end(), bytes.begin(), bytes.end());
            states.push_back(nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY);
            dimensions.push_back(tree.axes); families.push_back(tree.family);
        }
        offsets.push_back(payload.size());
    }
    auto source = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    source.kind = CUGEO_GEOMETRY_CUDA_WKB; source.rows = set.rows; source.parts = parts;
    source.rings = rings; source.vertices = vertices;
    source.states = states.data(); source.states_bytes = states.size();
    source.dimensions = dimensions.data(); source.dimensions_bytes = dimensions.size();
    source.families = families.data(); source.families_bytes = families.size();
    source.wkb_offsets = offsets.data(); source.wkb_offsets_bytes = offsets.size() * sizeof(int64_t);
    source.wkb_payload = payload.data(); source.wkb_payload_bytes = payload.size();
    source.identity = {version, version + 7, version, version + 7, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, set.srid};
    CUcontext native = nullptr; int32_t ordinal = -1;
    auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &d), d);
    CUcontext previous = nullptr;
    driver(cuCtxGetCurrent(&previous), "current context");
    driver(cuCtxSetCurrent(native), "record context");
    CUstream stream = nullptr;
    driver(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "record producer stream");
    const auto shape = cugeo::geometry::cuda::sdk_test::fill_shape(
        source, cugeo::geometry::cuda::sdk_test::row_evidence(source, stream), native, stream, ordinal);
    cugeo_geometry_cuda_geometry* g = nullptr;
    const auto status = cugeo_geometry_cuda_geometry_fill_device(context, &shape, cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                                   &source, &g, nullptr, &d);
    driver(cuStreamDestroy(stream), "record producer stream release");
    driver(cuCtxSetCurrent(previous), "restore context");
    check(status, d);
    return g;
}

void run(cugeo_geometry_cuda_context* context, const wkt_oracle::Set& set, uint64_t version, bool records_only) {
    auto* stored = records(context, set, version);
    compare(context, stored, set, "WKB storage");
    cugeo_geometry_cuda_geometry_release(stored);
    bool collection = false;
    for (std::size_t i = 0; i < set.rows; ++i)
        if (*set.wkb[i]) collection = collection || wkb_result_fixture::decode(set.wkb[i])->family == 7;
    if (records_only || collection) return;
    const Rows rows{set.name, set.srid, set.rows, set.wkb};
    cugeo_geometry_cuda_geometry* g = decode(context, rows, version);
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, g, &info, &d), d);
    compare(context, g, set, info.kind == CUGEO_GEOMETRY_CUDA_POINT ? "decoded Point layout" : "decoded");
    cugeo_geometry_cuda_geometry_release(g);
    uint64_t ringless = 0;
    g = fill(context, rows, version + 8, &ringless);
    compare(context, g, set, "filled");
    cugeo_geometry_cuda_geometry_release(g);
    std::cout << "  " << set.name << " (" << set.rows << " rows, " << set.variants << " variants, "
              << (info.kind == CUGEO_GEOMETRY_CUDA_POINT ? "Point" : "region") << " layout decoded, " << ringless
              << " EMPTY members, SRID " << set.srid << ") PASS\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--wkb-storage"))
            throw std::runtime_error("expected no argument or --wkb-storage");
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 256ull << 20;
        options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &d), d);
        uint64_t version = 2300;
        for (const auto& set : wkt_oracle::kSets) run(context, set, version += 16, argc == 2 && std::string(argv[1]) == "--wkb-storage");
        cugeo_geometry_cuda_context_release(context);
        std::cout << "geometry WKT PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
