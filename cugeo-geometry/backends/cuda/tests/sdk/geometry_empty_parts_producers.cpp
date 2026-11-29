// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A page-locked stack makes copies into stack variables asynchronous.
// Usage: cugeo_geometry_cuda_sdk_geometry_empty_parts_producers <fixture.tsv>

#include "empty_members_fixture.hpp"
#include "row_ordinal_index.hpp"

#include "../io/flatgeobuf_fixture.hpp"
#include "../io/geoarrow_fixture.hpp"

#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <pthread.h>

#include <atomic>
#include <exception>
#include <iostream>
#include <memory>
#include <set>
#include <tuple>
#include <type_traits>

namespace {

using namespace empty_members_fixture;

const std::vector<std::string> kProducers{
    "upload",         "fill",           "gather",          "wkb decode",
    "wkb states",     "geoarrow import", "wkt decode",     "geojson decode",
    "flatgeobuf decode", "shapefile decode", "envelope",   "buffer",
    "overlay",        "index",          "selected index"};
const std::vector<std::string> kRingless{"upload",  "fill",  "gather",
                                         "overlay", "index", "selected index"};

std::map<std::string, std::uint64_t> covered;  // producer -> ringless parts seen

struct Recount {
    std::uint64_t empty_parts = 0;
    std::vector<std::uint8_t> states;
    cugeo_geometry_cuda_stats stats{};  // the producer call's, when it reported them
};

// The stats of the producer call whose geometry recount() checks next.
cugeo_geometry_cuda_stats produced{};

std::map<std::string, Recount> recounted;  // "producer, what" -> its recount

template <class T>
std::vector<T> words(const std::vector<std::uint8_t>& bytes) {
    std::vector<T> out(bytes.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
    return out;
}

// Recounts `geometry`'s ringless parts and row states from its published
// spans and checks them against its info.
Recount recount(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::string& producer,
                const std::string& what) {
    const auto label = producer + ", " + what + ": ";
    const auto info = f.info(geometry);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_REGION, label + "not a region geometry");
    Spans spans;
    (void)f.storage(geometry, &spans);
    Recount out;
    out.states = spans[1];
    const auto row_parts = words<std::uint64_t>(spans[4]);
    const auto part_rings = words<std::uint64_t>(spans[5]);
    const auto ring_coordinates = words<std::uint64_t>(spans[6]);
    expect(out.states.size() == info.rows && row_parts.size() == info.rows + 1 &&
               part_rings.size() == info.parts + 1 && ring_coordinates.size() == info.rings + 1,
           label + "span sizes");
    for (std::uint64_t p = 0; p < info.parts; ++p) out.empty_parts += part_rings[p] == part_rings[p + 1];
    for (std::uint64_t row = 0; row < info.rows; ++row) {
        const auto first = ring_coordinates[part_rings[row_parts[row]]];
        const auto last = ring_coordinates[part_rings[row_parts[row + 1]]];
        const auto state = out.states[row];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) {
            expect(row_parts[row] == row_parts[row + 1], label + "NULL row " + std::to_string(row) + " holds a part");
            continue;
        }
        expect(state == (last != first ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY),
               label + "row " + std::to_string(row) + " state " + std::to_string(state) +
                   " differs from its vertex occupancy " + std::to_string(last - first));
    }
    expect(info.empty_parts == out.empty_parts,
           label + "empty_parts " + std::to_string(info.empty_parts) + ", recount " +
               std::to_string(out.empty_parts));
    covered[producer] += out.empty_parts;
    out.stats = produced;
    produced = {};
    recounted[producer + ", " + what] = out;
    std::cout << producer << ", " << what << ": rows=" << info.rows << " parts=" << info.parts
              << " empty_parts=" << out.empty_parts << " scalar_reads=" << out.stats.scalar_reads
              << " d2h_bytes=" << out.stats.d2h_bytes << " kernel_launches=" << out.stats.kernel_launches
              << '\n';
    return out;
}

// A batch whose output holds parts reads back no more than one whose output
// holds none: one host read per batch carries its totals, failures and
// empty-part count (cugeo_geometry_cuda_stats scalar_reads and d2h_bytes, api.h).
void same_reads(const Recount& parts, const Recount& none, const std::string& producer) {
    expect(parts.stats.struct_size && none.stats.struct_size, producer + ": no stats");
    expect(parts.stats.scalar_reads == none.stats.scalar_reads &&
               parts.stats.d2h_bytes == none.stats.d2h_bytes,
           producer + ": scalar_reads " + std::to_string(parts.stats.scalar_reads) + " and " +
               std::to_string(none.stats.scalar_reads) + ", d2h_bytes " +
               std::to_string(parts.stats.d2h_bytes) + " and " + std::to_string(none.stats.d2h_bytes) +
               " with and without parts");
}

void expect_reference_states(const Recount& counted, const std::vector<Row>& rows,
                             const std::vector<bool>& decoded, const std::string& what) {
    expect(counted.states.size() == rows.size(), what + ": row count");
    for (std::size_t row = 0; row < rows.size(); ++row)
        if (decoded[row])
            expect(counted.states[row] == rows[row].state,
                   what + ": row " + std::to_string(row) + " state differs from PostGIS");
}

struct DeviceBytes {
    CUdeviceptr address{};
    DeviceBytes(const void* host, std::uint64_t bytes, CUstream stream) {
        driver(cuMemAlloc(&address, bytes ? bytes : 1), "allocate input");
        if (bytes) driver(cuMemcpyHtoDAsync(address, host, bytes, stream), "upload input");
    }
    DeviceBytes(const DeviceBytes&) = delete;
    ~DeviceBytes() { cuMemFree(address); }
    template <class T>
    T* get() const { return reinterpret_cast<T*>(address); }
};

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t version, std::int32_t srid = 0) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = version;
    out.lo = 866;
    out.srid = srid;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    return out;
}

std::vector<std::uint8_t> unhex(const std::string& text) {
    expect(text.size() % 2 == 0, "odd hex length");
    std::vector<std::uint8_t> out;
    for (std::size_t at = 0; at < text.size(); at += 2)
        out.push_back(std::uint8_t(std::stoul(text.substr(at, 2), nullptr, 16)));
    return out;
}

const std::vector<std::string> kMultipolygons{"multipolygon-first", "multipolygon-middle",
                                              "multipolygon-last", "multipolygon-every",
                                              "multipolygon-none"};

// The MultiPolygon cases, a Polygon, an EMPTY Polygon and a NULL row.
std::vector<Row> region_rows(const std::map<std::string, Row>& cases) {
    std::vector<Row> rows;
    for (const auto& name : kMultipolygons) rows.push_back(cases.at(name));
    rows.push_back(cases.at("polygon"));
    rows.push_back(cases.at("polygon-empty"));
    rows.push_back(Row{});
    return rows;
}

struct WkbColumn {
    std::vector<std::uint8_t> payload, validity;
    std::vector<std::int32_t> offsets{0};
    std::unique_ptr<DeviceBytes> device_payload, device_offsets, device_validity;
    cugeo_geometry_cuda_cuda_wkb_column_desc desc = descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();

    WkbColumn(Fixture& f, const std::vector<Row>& rows, cugeo_geometry_cuda_geometry_kind kind)
        : validity((rows.size() + 7) / 8) {
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto bytes = unhex(rows[row].ewkb);
            payload.insert(payload.end(), bytes.begin(), bytes.end());
            offsets.push_back(std::int32_t(payload.size()));
            if (rows[row].state != CUGEO_GEOMETRY_CUDA_NULL) validity[row / 8] |= std::uint8_t(1u << (row % 8));
        }
        device_payload = std::make_unique<DeviceBytes>(payload.data(), payload.size(), f.stream);
        device_offsets = std::make_unique<DeviceBytes>(offsets.data(), offsets.size() * 4, f.stream);
        device_validity = std::make_unique<DeviceBytes>(validity.data(), validity.size(), f.stream);
        desc.kind = kind;
        desc.rows = rows.size();
        desc.payload_bytes = payload.size();
        desc.payload = device_payload->get<const std::uint8_t>();
        desc.offsets = device_offsets->get<const std::int32_t>();
        desc.offsets_bytes = offsets.size() * 4;
        desc.validity = device_validity->get<const std::uint8_t>();
        desc.validity_bytes = validity.size();
        desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        desc.identity = identity(1);
        desc.cuda_context = f.native;
        desc.producer_stream = f.stream;
        desc.device_ordinal = f.ordinal;
    }
};

Recount wkb_decode(Fixture& f, const std::vector<Row>& rows, const std::string& what) {
    const WkbColumn column(f, rows, CUGEO_GEOMETRY_CUDA_REGION);
    Geometry decoded;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_decode_wkb_device(f.context, &column.desc, &decoded.value, &stats, &f.diagnostic),
          f.diagnostic);
    produced = stats;
    const auto counted = recount(f, decoded.value, "wkb decode", what);
    expect_reference_states(counted, rows, std::vector<bool>(rows.size(), true), "wkb decode");
    return counted;
}

void wkb(Fixture& f, const std::map<std::string, Row>& cases) {
    std::vector<Row> rows, every;
    for (const auto& [name, row] : cases) {
        every.push_back(row);
        if (row.family != 1 && row.family != 4) rows.push_back(row);
    }
    rows.push_back(Row{});
    every.push_back(Row{});
    const auto decoded = wkb_decode(f, rows, "PostGIS EWKB");
    same_reads(decoded, wkb_decode(f, {Row{}}, "a NULL row"), "wkb decode");

    const WkbColumn column(f, every, CUGEO_GEOMETRY_CUDA_ANY);
    CUdeviceptr out_states{};
    driver(cuMemAlloc(&out_states, every.size()), "allocate states");
    auto out = descriptor<cugeo_geometry_cuda_cuda_wkb_states_desc>();
    out.row_states = reinterpret_cast<cugeo_geometry_cuda_row_state*>(out_states);
    out.row_states_bytes = every.size();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto status = cugeo_geometry_cuda_geometry_wkb_states_device(f.context, &column.desc, &out, &stats,
                                                         &f.diagnostic);
    std::vector<std::uint8_t> published(every.size());
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS)
        driver(cuMemcpyDtoH(published.data(), out_states, published.size()), "download states");
    cuMemFree(out_states);
    check(status, f.diagnostic);
    for (std::size_t row = 0; row < every.size(); ++row)
        expect(published[row] == every[row].state,
               "wkb states: row " + std::to_string(row) + " state differs from PostGIS");
    covered["wkb states"] += 0;
    std::cout << "wkb states, PostGIS EWKB: rows=" << every.size() << '\n';
}

// WKT or GeoJSON text of the region cases, with rejected rows admitted as NULL.
template <class Desc>
void text(Fixture& f, const std::vector<Row>& rows) {
    constexpr bool geojson = std::is_same_v<Desc, cugeo_geometry_cuda_cuda_geojson_column_desc>;
    std::string chars;
    std::vector<std::int32_t> offsets{0};
    std::vector<std::uint8_t> validity((rows.size() + 7) / 8);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        chars += geojson ? rows[row].geojson : rows[row].wkt;
        offsets.push_back(std::int32_t(chars.size()));
        if (rows[row].state != CUGEO_GEOMETRY_CUDA_NULL) validity[row / 8] |= std::uint8_t(1u << (row % 8));
    }
    const DeviceBytes device_chars(chars.data(), chars.size(), f.stream);
    const DeviceBytes device_offsets(offsets.data(), offsets.size() * 4, f.stream);
    const DeviceBytes device_validity(validity.data(), validity.size(), f.stream);
    CUdeviceptr status_bytes{};
    driver(cuMemAlloc(&status_bytes, rows.size()), "allocate row status");
    auto column = descriptor<Desc>();
    column.kind = CUGEO_GEOMETRY_CUDA_REGION;
    column.flags = geojson ? std::uint32_t(CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL)
                           : std::uint32_t(CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL);
    column.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    column.rows = rows.size();
    column.chars_bytes = chars.size();
    column.chars = device_chars.get<const std::uint8_t>();
    column.offsets = device_offsets.get<const void>();
    column.offsets_bytes = offsets.size() * 4;
    column.validity = device_validity.get<const std::uint8_t>();
    column.validity_bytes = validity.size();
    column.row_status = reinterpret_cast<decltype(column.row_status)>(status_bytes);
    column.row_status_bytes = rows.size();
    column.identity = identity(2, geojson ? 4326 : 0);
    column.cuda_context = f.native;
    column.producer_stream = f.stream;
    column.device_ordinal = f.ordinal;
    Geometry decoded;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_status status;
    if constexpr (std::is_same_v<Desc, cugeo_geometry_cuda_cuda_geojson_column_desc>)
        status = cugeo_geometry_cuda_geometry_decode_geojson_device(f.context, &column, &decoded.value, &stats,
                                                      &f.diagnostic);
    else
        status = cugeo_geometry_cuda_geometry_decode_wkt_device(f.context, &column, &decoded.value, &stats,
                                                  &f.diagnostic);
    std::vector<std::uint8_t> row_status(rows.size());
    if (status == CUGEO_GEOMETRY_CUDA_SUCCESS)
        driver(cuMemcpyDtoH(row_status.data(), status_bytes, row_status.size()), "download status");
    cuMemFree(status_bytes);
    check(status, f.diagnostic);
    const auto producer = geojson ? "geojson decode" : "wkt decode";
    produced = stats;
    const auto counted = recount(f, decoded.value, producer, geojson ? "PostGIS GeoJSON" : "PostGIS WKT");
    std::vector<bool> admitted(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) admitted[row] = row_status[row] < 16;
    expect_reference_states(counted, rows, admitted, producer);
}

// GeoArrow MultiPolygon and MultiLineString columns with zero-ring polygons
// and zero-vertex lines as members, first, in the middle, last and as every
// member, and a NULL row; and a column of no part.
void geoarrow(Fixture& f) {
    namespace ga = geoarrow_fixture;
    const auto box = [](double x) { return ga::Poly{ga::square(x, 0, 2)}; };
    const auto run = [](double x) { return ga::line({{x, 0}, {x + 1, 1}}); };
    const std::vector<std::pair<std::uint32_t, std::vector<ga::Row>>> columns{
        {6,
         {ga::polys_row({ga::Poly{}, box(0), box(10)}), ga::polys_row({box(0), ga::Poly{}, box(10)}),
          ga::polys_row({box(0), box(10), ga::Poly{}}), ga::polys_row({ga::Poly{}, ga::Poly{}}),
          ga::polys_row({}), ga::null_row()}},
        {5,
         {ga::seqs_row({ga::Seq{}, run(0), run(5)}), ga::seqs_row({run(0), ga::Seq{}, run(5)}),
          ga::seqs_row({run(0), run(5), ga::Seq{}}), ga::seqs_row({ga::Seq{}, ga::Seq{}}),
          ga::seqs_row({}), ga::null_row()}},
        {6, {ga::polys_row({}), ga::null_row()}}};
    std::vector<Recount> imports;
    for (const auto& [family, rows] : columns) {
        ga::Options options;
        options.family = family;
        auto column = ga::build(rows, options);
        auto desc = descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
        desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
        desc.schema = column->schema;
        desc.array = &column->device_array;
        desc.identity = identity(3 + family);
        Geometry imported;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_import_arrow_device(f.context, &desc, &imported.value, &stats, &f.diagnostic),
              f.diagnostic);
        produced = stats;
        imports.push_back(recount(f, imported.value, "geoarrow import", ga::extension_of(family)));
    }
    same_reads(imports[0], imports[2], "geoarrow import");
}

// FlatGeobuf MultiPolygon features whose parts include Polygons without
// coordinates, and a feature without geometry; and a file of only that one.
void flatgeobuf(Fixture& f) {
    namespace fgb = fgb_fixture;
    const auto multi = [](std::vector<fgb::Geom> parts) {
        fgb::Feature feature;
        feature.g.parts = std::move(parts);
        return feature;
    };
    const fgb::Geom none;
    const auto box = [](double x) { return fgb::polygon(x, 0, 4, 0, CUGEO_GEOMETRY_CUDA_XY); };
    fgb::Feature null_feature;
    null_feature.geometry = false;
    const auto decode = [&](const std::vector<fgb::Feature>& features, const std::string& what) {
        fgb::Buffer buffer;
        for (const auto& feature : features) buffer.add(feature);
        const DeviceBytes data(buffer.data.data(), buffer.data.size(), f.stream);
        const DeviceBytes offsets(buffer.offsets.data(), buffer.offsets.size() * 8, f.stream);
        auto desc = descriptor<cugeo_geometry_cuda_cuda_flatgeobuf_desc>();
        desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
        desc.features = data.get<const std::uint8_t>();
        desc.features_bytes = buffer.data.size();
        desc.feature_offsets = offsets.get<const std::uint64_t>();
        desc.rows = buffer.offsets.size();
        desc.geometry_type = 6;
        desc.dimension = CUGEO_GEOMETRY_CUDA_XY;
        desc.identity = identity(10);
        desc.cuda_context = f.native;
        desc.producer_stream = f.stream;
        desc.device_ordinal = f.ordinal;
        Geometry decoded;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(f.context, &desc, &decoded.value, &stats,
                                                      &f.diagnostic),
              f.diagnostic);
        produced = stats;
        return recount(f, decoded.value, "flatgeobuf decode", what);
    };
    const auto features = decode({multi({none, box(0), box(10)}), multi({box(0), none, box(10)}),
                                  multi({box(0), box(10), none}), multi({none, none}), null_feature},
                                 "MultiPolygon features");
    same_reads(features, decode({null_feature}, "a feature without geometry"), "flatgeobuf decode");
}

// A Shapefile cannot spell an EMPTY member: a Polygon file's records of one
// shell, two shells with a hole, and a Null record; and a file of only a Null
// record.
void shapefile(Fixture& f) {
    namespace shp = shapefile_fixture;
    const auto decode = [&](const std::vector<shp::Record>& records, const std::string& what) {
        const auto files = shp::build(5, records);
        const DeviceBytes data(files.shp.data(), files.shp.size(), f.stream);
        auto desc = descriptor<cugeo_geometry_cuda_cuda_shapefile_desc>();
        desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
        desc.shp = data.get<const std::uint8_t>();
        desc.shp_bytes = files.shp.size();
        desc.shx = files.shx.data();
        desc.shx_bytes = files.shx.size();
        desc.identity = identity(11);
        desc.cuda_context = f.native;
        desc.producer_stream = f.stream;
        desc.device_ordinal = f.ordinal;
        Geometry decoded;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_decode_shapefile_device(f.context, &desc, &decoded.value, &stats,
                                                     &f.diagnostic),
              f.diagnostic);
        produced = stats;
        return recount(f, decoded.value, "shapefile decode", what);
    };
    shp::Record one{5, {shp::cw_square(0, 0, 4)}};
    shp::Record two{5, {shp::cw_square(0, 0, 4), shp::ccw_square(1, 1, 1), shp::cw_square(10, 0, 2)}};
    const auto records = decode({one, shp::Record{}, two}, "Polygon records");
    same_reads(records, decode({shp::Record{}}, "a Null record"), "shapefile decode");
}

Geometry gather(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::vector<std::uint64_t>& selected) {
    const DeviceBytes rows(selected.data(), selected.size() * 8, f.stream);
    auto selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    selection.count = selected.size();
    selection.rows = rows.get<const std::uint64_t>();
    selection.rows_bytes = selected.size() * 8;
    selection.identity = identity(20);
    selection.cuda_context = f.native;
    selection.producer_stream = f.stream;
    selection.device_ordinal = f.ordinal;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto status = cugeo_geometry_cuda_geometry_gather_device(f.context, &geometry, 1, &selection, &out.value,
                                                     &stats, &f.diagnostic);
    driver(cuStreamSynchronize(f.stream), "gather");
    check(status, f.diagnostic);
    produced = stats;
    return out;
}

Geometry derive(Fixture& f, cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cuda_geometry_derive operation) {
    auto desc = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    desc.operation = operation;
    if (operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER) {
        desc.distance = 1;
        desc.quadrant_segments = 8;
    }
    desc.identity = identity(30 + operation);
    desc.cuda_context = f.native;
    desc.producer_stream = f.stream;
    desc.device_ordinal = f.ordinal;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_derive_device(f.context, geometry, &desc, &out.value, &stats, &f.diagnostic),
          f.diagnostic);
    produced = stats;
    return out;
}

Geometry overlay(Fixture& f, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
                 cugeo_geometry_cuda_geometry_overlay operation, std::uint64_t rows) {
    auto desc = descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
    desc.operation = operation;
    desc.count = rows;
    desc.identity = identity(40 + operation);
    desc.cuda_context = f.native;
    desc.producer_stream = f.stream;
    desc.device_ordinal = f.ordinal;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_geometry_overlay_device(f.context, left, right, &desc, &out.value, &stats, &f.diagnostic),
          f.diagnostic);
    produced = stats;
    return out;
}

Row box_row(double x, double y, double size) {
    Row row;
    row.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    row.members.push_back(
        {Sequence{{x, y}, {x + size, y}, {x + size, y + size}, {x, y + size}, {x, y}}});
    return row;
}

Row empty_polygon() {
    Row row;
    row.state = CUGEO_GEOMETRY_CUDA_EMPTY;
    return row;
}

std::uint64_t index_empty_parts(cugeo_geometry_cuda_index* index, Fixture& f) {
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index, &info, &f.diagnostic), f.diagnostic);
    return info.empty_parts;
}

// Group keys of `rows` rows by row ordinal.
struct Keys {
    cugeo_geometry_cuda_group_keys desc;
    explicit Keys(std::size_t rows) : desc(row_ordinal_index::keys(rows)) {}
};

struct Selected {
    std::uint64_t empty_parts = 0;
    cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
    std::uint64_t copied_bytes = 0, copies = 0;  // the SDK's device-to-host copies
};

// The selected index of `chosen` rows of `geometry`: its published
// empty_parts and the stats of its preparation.
Selected select_rows(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const Keys& keys,
                     const std::vector<std::uint64_t>& chosen) {
    const DeviceBytes chosen_rows(chosen.data(), chosen.size() * 8, f.stream);
    auto rows_desc = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    rows_desc.count = chosen.size();
    rows_desc.rows = chosen_rows.get<const std::uint64_t>();
    rows_desc.rows_bytes = chosen.size() * 8;
    rows_desc.cuda_context = f.native;
    rows_desc.producer_stream = f.stream;
    rows_desc.device_ordinal = f.ordinal;
    cugeo_geometry_cuda_result* mask{};
    check(cugeo_geometry_cuda_region_selection_create_device(f.context, geometry, &rows_desc, &mask, nullptr,
                                               &f.diagnostic),
          f.diagnostic);
    cugeo_geometry_cuda_index* index{};
    Selected out;
    const auto before = cugeo::geometry::cuda::test_support::device_to_host_copies();
    const auto status = cugeo_geometry_cuda_index_prepare_selected(f.context, geometry, mask, &keys.desc, &index,
                                                     nullptr, &out.stats, &f.diagnostic);
    const auto copied = cugeo::geometry::cuda::test_support::device_to_host_copies() - before;
    out.copied_bytes = copied.bytes;
    out.copies = copied.copies;
    cugeo_geometry_cuda_result_release(mask);
    check(status, f.diagnostic);
    out.empty_parts = index_empty_parts(index, f);
    cugeo_geometry_cuda_index_release(index);
    return out;
}

// The selected index of `chosen` rows of `geometry`, whose rows are `rows`,
// reports their EMPTY members as empty_parts.
void selected_empty_parts(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::vector<Row>& rows,
                          const Keys& keys, const std::vector<std::uint64_t>& chosen,
                          const std::string& what) {
    const auto published = select_rows(f, geometry, keys, chosen).empty_parts;
    std::uint64_t expected = 0;
    for (const auto row : std::set<std::uint64_t>(chosen.begin(), chosen.end()))
        expected += empty_members(rows[row]);
    expect(published == expected, "selected index, " + what + ": empty_parts " +
                                      std::to_string(published) + ", recount " +
                                      std::to_string(expected));
    covered["selected index"] += published;
    std::cout << "selected index, " << what << ": empty_parts=" << published << '\n';
}

// DIFFERENCE of each row of `geometry` (`rows` rows) with POLYGON EMPTY:
// each row verbatim.
Geometry difference_with_empty(Fixture& f, cugeo_geometry_cuda_geometry* geometry, std::size_t rows,
                               std::uint64_t version) {
    auto [status, right] =
        f.upload(Layout(std::vector<Row>(rows, empty_polygon())).desc(identity(version)));
    check(status, f.diagnostic);
    return overlay(f, geometry, right.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE, rows);
}

// Upload, fill, gather, envelope, buffer, overlay, index and selected index
// of region rows with ringless parts.
void derived(Fixture& f, const std::map<std::string, Row>& cases) {
    const auto rows = region_rows(cases);
    auto [status, uploaded] = f.upload(Layout(rows).desc(identity(50)));
    check(status, f.diagnostic);
    const auto source = recount(f, uploaded.value, "upload", "MultiPolygon cases");

    std::vector<Row> every;
    for (const auto& [name, row] : cases) every.push_back(row);
    every.push_back(Row{});
    auto [fill_status, filled] = f.fill(Layout(every).desc(identity(51)));
    check(fill_status, f.diagnostic);
    recount(f, filled.value, "fill", "every case");

    std::vector<std::uint64_t> selected;
    for (auto row = rows.size(); row-- > 0;) selected.push_back(row);
    selected.push_back(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW);
    recount(f, gather(f, uploaded.value, selected).value, "gather", "reversed with a NULL row");
    recount(f, gather(f, filled.value, {0, 3, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0}).value, "gather", "filled rows");

    recount(f, derive(f, uploaded.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE).value, "envelope",
            "MultiPolygon cases");
    recount(f, derive(f, uploaded.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER).value, "buffer",
            "MultiPolygon cases");

    // DIFFERENCE with an EMPTY operand and UNION with a box apart from every
    // row are each operand verbatim; INTERSECTION meets only the Polygon row.
    std::vector<Row> empties(rows.size(), empty_polygon()), apart(rows.size(), box_row(100, 100, 1)),
        meeting = apart;
    for (std::size_t row = 0; row < rows.size(); ++row)
        if (rows[row].family == 3 && rows[row].state == CUGEO_GEOMETRY_CUDA_NONEMPTY) meeting[row] = box_row(2, 2, 4);
    for (const auto& [name, right_rows, operation] :
         std::vector<std::tuple<std::string, std::vector<Row>, cugeo_geometry_cuda_geometry_overlay>>{
             {"DIFFERENCE with EMPTY", empties, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE},
             {"UNION apart", apart, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION},
             {"SYM_DIFFERENCE apart", apart, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE},
             {"INTERSECTION", meeting, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION}}) {
        auto [right_status, right] = f.upload(Layout(right_rows).desc(identity(60 + operation)));
        check(right_status, f.diagnostic);
        recount(f, overlay(f, uploaded.value, right.value, operation, rows.size()).value, "overlay", name);
    }
    // Copies must retain EMPTY-part metadata so later disjoint UNIONs drop
    // the same members as they would from the original operand.
    const auto copy = difference_with_empty(f, uploaded.value, rows.size(), 66);
    const auto copied = recount(f, copy.value, "overlay", "DIFFERENCE with EMPTY, then overlaid");
    expect(copied.empty_parts == source.empty_parts,
           "overlay copy: empty_parts " + std::to_string(copied.empty_parts) + ", operand's " +
               std::to_string(source.empty_parts));
    auto [apart_status, far] = f.upload(Layout(apart).desc(identity(67)));
    check(apart_status, f.diagnostic);
    const auto chained = overlay(f, copy.value, far.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION, rows.size());
    recount(f, chained.value, "overlay", "UNION apart of that copy");
    const auto direct = overlay(f, uploaded.value, far.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION, rows.size());
    produced = {};
    Spans chained_spans, direct_spans;
    (void)f.storage(chained.value, &chained_spans);
    (void)f.storage(direct.value, &direct_spans);
    expect(chained_spans == direct_spans, "UNION apart of the overlay copy differs from that of its operand");

    const Keys keys(rows.size());
    cugeo_geometry_cuda_index* index{};
    check(cugeo_geometry_cuda_index_prepare(f.context, uploaded.value, &keys.desc, &index, nullptr, &f.diagnostic),
          f.diagnostic);
    const auto prepared = index_empty_parts(index, f);
    cugeo_geometry_cuda_index_release(index);
    expect(prepared == source.empty_parts, "index: empty_parts " + std::to_string(prepared) +
                                               ", recount " + std::to_string(source.empty_parts));
    covered["index"] += prepared;
    std::cout << "index, MultiPolygon cases: empty_parts=" << prepared << '\n';

    // Rows 1 and 3 (an EMPTY member in the middle and as every member) and
    // the Polygon row; the recount is of those rows of the uploaded spans.
    selected_empty_parts(f, uploaded.value, rows, keys, {5, 1, 3, 1}, "rows 1, 3 and 5");
}

// The launches a plain index of `geometry` takes to prepare, the same
// preparation the selected index of all its rows runs.
std::uint64_t prepare_launches(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const Keys& keys) {
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    cugeo_geometry_cuda_index* index{};
    check(cugeo_geometry_cuda_index_prepare(f.context, geometry, &keys.desc, &index, &stats, &f.diagnostic),
          f.diagnostic);
    cugeo_geometry_cuda_index_release(index);
    return stats.kernel_launches;
}

// Two selections of all rows, whose rows differ only in holding ringless
// parts with no ring or vertex either way, make the same reads: the count
// rides the materialization's one read (cugeo_geometry_cuda_stats scalar_reads and
// d2h_bytes, api.h). Their preparations differ, so each selection's
// launches (kernel_launches: direct custom launches) are taken beyond a
// plain index's of the same rows; the remainders, the selection's analysis
// and materialization, are equal too.
void selected_count_stats(Fixture& f, const std::map<std::string, Row>& cases) {
    const std::vector<Row> ringless(2, cases.at("multipolygon-every")),
        none(2, cases.at("multipolygon-none"));
    auto [ringless_status, with_parts] = f.upload(Layout(ringless).desc(identity(76)));
    check(ringless_status, f.diagnostic);
    auto [none_status, without_parts] = f.upload(Layout(none).desc(identity(77)));
    check(none_status, f.diagnostic);
    const Keys keys(2);
    const auto counted = select_rows(f, with_parts.value, keys, {0, 1});
    const auto uncounted = select_rows(f, without_parts.value, keys, {0, 1});
    expect(counted.empty_parts == 4 && uncounted.empty_parts == 0, "selected index stats: empty_parts");
    const auto& a = counted.stats;
    const auto& b = uncounted.stats;
    // cugeo_geometry_cuda_stats d2h_bytes (api.h) includes control readbacks; these selections'
    // reported bytes must match the recorder's observed copies.
    for (const auto* selection : {&counted, &uncounted}) {
        expect(selection->copies != 0, "selected index stats: no device-to-host copy was seen");
        expect(selection->stats.d2h_bytes == selection->copied_bytes,
               "selected index stats: d2h_bytes " + std::to_string(selection->stats.d2h_bytes) +
                   ", copied " + std::to_string(selection->copied_bytes) + " in " +
                   std::to_string(selection->copies) + " copies");
    }
    const auto prepared_a = prepare_launches(f, with_parts.value, keys);
    const auto prepared_b = prepare_launches(f, without_parts.value, keys);
    std::cout << "selected index stats: scalar_reads=" << a.scalar_reads << " and " << b.scalar_reads
              << " d2h_bytes=" << a.d2h_bytes << " and " << b.d2h_bytes << " kernel_launches="
              << a.kernel_launches << " and " << b.kernel_launches << ", plain index " << prepared_a
              << " and " << prepared_b << '\n';
    expect(a.scalar_reads == b.scalar_reads && a.d2h_bytes == b.d2h_bytes,
           "selected index stats: scalar_reads " + std::to_string(a.scalar_reads) + " and " +
               std::to_string(b.scalar_reads) + ", d2h_bytes " + std::to_string(a.d2h_bytes) +
               " and " + std::to_string(b.d2h_bytes));
    expect(a.kernel_launches >= prepared_a && b.kernel_launches >= prepared_b &&
               a.kernel_launches - prepared_a == b.kernel_launches - prepared_b,
           "selected index stats: kernel_launches " + std::to_string(a.kernel_launches) + " and " +
               std::to_string(b.kernel_launches) + ", plain index " + std::to_string(prepared_a) +
               " and " + std::to_string(prepared_b));
}

// Runs `body` on a thread whose stack is page-locked host memory, where a
// device-to-host copy into a stack variable completes asynchronously, as into
// any pinned destination: a producer that reads such a variable before its
// stream fence publishes a stale value.
template <class Body>
void on_pinned_stack(Fixture& f, Body body) {
    constexpr std::size_t bytes = std::size_t(16) << 20;
    void* stack{};
    driver(cuMemAllocHost(&stack, bytes), "page-locked stack");
    struct Run {
        CUcontext context;
        Body* body;
        std::exception_ptr error;
    } run{f.native, &body, nullptr};
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstack(&attributes, stack, bytes);
    pthread_t thread{};
    const int created = pthread_create(
        &thread, &attributes,
        [](void* state) -> void* {
            auto* r = static_cast<Run*>(state);
            try {
                driver(cuCtxSetCurrent(r->context), "bind context");
                (*r->body)();
            } catch (...) {
                r->error = std::current_exception();
            }
            return nullptr;
        },
        &run);
    pthread_attr_destroy(&attributes);
    if (created == 0) pthread_join(thread, nullptr);
    cuMemFreeHost(stack);
    expect(created == 0, "page-locked stack thread");
    if (run.error) std::rethrow_exception(run.error);
}

// Outputs at the count's boundaries: no part at all, every part ringless
// with no ring, and a row of 1200001 parts, more than the threads the count
// keeps resident on the gate's GPUs, so its threads stride and its warps
// combine.
void boundaries(Fixture& f, const std::map<std::string, Row>& cases) {
    const std::vector<Row> none{cases.at("multipolygon-none"), cases.at("polygon-empty"), Row{}};
    auto [status, empty] = f.upload(Layout(none).desc(identity(70)));
    check(status, f.diagnostic);
    recount(f, empty.value, "upload", "no part");
    recount(f, derive(f, empty.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE).value, "envelope", "no part");
    recount(f, derive(f, empty.value, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER).value, "buffer", "no part");
    recount(f, difference_with_empty(f, empty.value, none.size(), 71).value, "overlay", "no part");
    wkb_decode(f, none, "no part");
    selected_empty_parts(f, empty.value, none, Keys(none.size()), {0, 1}, "no part");

    const std::vector<Row> ringless{cases.at("multipolygon-every")};
    auto [ringless_status, every] = f.upload(Layout(ringless).desc(identity(72)));
    check(ringless_status, f.diagnostic);
    recount(f, difference_with_empty(f, every.value, ringless.size(), 73).value, "overlay",
            "every part ringless, no ring");
    selected_empty_parts(f, every.value, ringless, Keys(ringless.size()), {0},
                         "every part ringless, no ring");

    Row many = box_row(0, 0, 1);
    many.family = 6;
    many.members.resize(1200001);
    const std::vector<Row> large{many, Row{}};
    auto [large_status, big] = f.upload(Layout(large).desc(identity(74)));
    check(large_status, f.diagnostic);
    recount(f, difference_with_empty(f, big.value, large.size(), 75).value, "overlay", "1200001 parts");
    selected_empty_parts(f, big.value, large, Keys(large.size()), {0}, "1200001 parts");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 2, "usage: cugeo_geometry_cuda_sdk_geometry_empty_parts_producers <fixture.tsv>");
        const auto cases = read_cases(argv[1]);
        Fixture f;
        on_pinned_stack(f, [&] {
            derived(f, cases);
            boundaries(f, cases);
            selected_count_stats(f, cases);
            wkb(f, cases);
            const auto rows = region_rows(cases);
            text<cugeo_geometry_cuda_cuda_wkt_column_desc>(f, rows);
            text<cugeo_geometry_cuda_cuda_geojson_column_desc>(f, rows);
            geoarrow(f);
            flatgeobuf(f);
            shapefile(f);
            same_reads(recounted.at("overlay, DIFFERENCE with EMPTY"), recounted.at("overlay, no part"),
                       "overlay");
        });
        for (const auto& producer : kProducers)
            expect(covered.count(producer), producer + " has no case");
        expect(covered.size() == kProducers.size(), "a case names a producer outside kProducers");
        for (const auto& producer : kRingless)
            expect(covered.at(producer) > 0, producer + " has no case with a ringless part");
        std::cout << "geometry empty parts producers: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "geometry empty parts producers: FAIL: " << error.what() << '\n';
        return 1;
    }
}
