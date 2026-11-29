// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "row_ordinal_index.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/lease.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "tests/geometry/exact_area.hpp"
#include "tests/geometry/overlay_tolerance.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using cugeo::geometry::cuda::test_support::OwnedLease;

template <class T>
T descriptor() {
    T value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(T);
    return value;
}

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(diagnostic.message);
}

void driver_check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    fail(std::string(operation) + ": " + (message ? message : "CUDA failure"));
}

uint64_t bits(double value) {
    uint64_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

struct Context {
    cugeo_geometry_cuda_context* value = nullptr;
    Context() = default;
    Context(const Context&) = delete;
    Context(Context&& other) noexcept : value(other.value) { other.value = nullptr; }
    ~Context() { cugeo_geometry_cuda_context_release(value); }
};

struct Geometry {
    cugeo_geometry_cuda_geometry* value = nullptr;
    Geometry() = default;
    Geometry(const Geometry&) = delete;
    Geometry(Geometry&& other) noexcept : value(other.value) { other.value = nullptr; }
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

struct Index {
    cugeo_geometry_cuda_index* value = nullptr;
    Index() = default;
    Index(const Index&) = delete;
    ~Index() { cugeo_geometry_cuda_index_release(value); }
};

struct Cursor {
    cugeo_geometry_cuda_region_pair_cursor* value = nullptr;
    Cursor() = default;
    Cursor(const Cursor&) = delete;
    ~Cursor() { cugeo_geometry_cuda_region_pair_cursor_release(value); }
};

struct Result {
    cugeo_geometry_cuda_result* value = nullptr;
    Result() = default;
    Result(const Result&) = delete;
    ~Result() { cugeo_geometry_cuda_result_release(value); }
};

struct Point {
    double x;
    double y;
};

using Ring = std::vector<Point>;
using Part = std::vector<Ring>;

struct Row {
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    uint8_t family = 3;
    uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY;
    std::vector<Part> parts;
};

Ring rectangle(double xmin, double ymin, double xmax, double ymax) {
    return {{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}, {xmin, ymin}};
}

Ring clockwise_rectangle(double xmin, double ymin, double xmax, double ymax) {
    return {{xmin, ymin}, {xmin, ymax}, {xmax, ymax}, {xmax, ymin}, {xmin, ymin}};
}

Row polygon(Ring shell, std::vector<Ring> holes = {}, uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY) {
    Part part;
    part.push_back(std::move(shell));
    for (auto& hole : holes) part.push_back(std::move(hole));
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, dimension, {{std::move(part)}}};
}

Row multipolygon(std::vector<Ring> shells) {
    Row row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, CUGEO_GEOMETRY_CUDA_XY, {}};
    for (auto& shell : shells) row.parts.push_back(Part{std::move(shell)});
    return row;
}

Row linestring(Ring coordinates, uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY) {
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 2, dimension, {Part{std::move(coordinates)}}};
}

Row line_state_row(uint8_t state) { return {state, 2, CUGEO_GEOMETRY_CUDA_XY, {}}; }

Row state_row(uint8_t state) { return {state, 3, CUGEO_GEOMETRY_CUDA_XY, {}}; }

Context context(uint64_t output_rows = 128,
                uint64_t owned_device_bytes = UINT64_C(64) << 20) {
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = owned_device_bytes;

    options.host_output_bytes = UINT64_C(8) << 20;
    options.output_rows = output_rows;
    options.point_tile = 8;
    options.work_per_launch = 64;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Context result;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &result.value, &diagnostic), diagnostic);
    return result;
}

Geometry regions(cugeo_geometry_cuda_context* owner, const std::vector<Row>& rows,
                 int32_t srid = 4326, uint64_t version = 41) {
    std::vector<double> coordinates;
    std::vector<uint64_t> row_parts{0};
    std::vector<uint64_t> part_rings{0};
    std::vector<uint64_t> ring_coordinates{0};
    std::vector<uint8_t> states;
    std::vector<uint8_t> families;
    std::vector<uint8_t> dimensions;
    for (const auto& row : rows) {
        states.push_back(row.state);
        families.push_back(row.family);
        dimensions.push_back(row.dimension);
        for (const auto& part : row.parts) {
            for (const auto& ring : part) {
                for (const auto& point : ring) {
                    coordinates.insert(coordinates.end(),
                                       {point.x, point.y, 123.0, 456.0});
                }
                ring_coordinates.push_back(coordinates.size() / 4);
            }
            part_rings.push_back(ring_coordinates.size() - 1);
        }
        row_parts.push_back(part_rings.size() - 1);
    }

    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_REGION;
    input.rows = rows.size();
    input.parts = part_rings.size() - 1;
    input.rings = ring_coordinates.size() - 1;
    input.vertices = coordinates.size() / 4;
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.empty() ? nullptr : coordinates.data();
    input.coordinates_bytes = coordinates.size() * sizeof(double);
    input.states = states.data();
    input.states_bytes = states.size();
    input.families = families.data();
    input.families_bytes = families.size();
    input.dimensions = dimensions.data();
    input.dimensions_bytes = dimensions.size();
    input.row_parts = row_parts.data();
    input.row_parts_bytes = row_parts.size() * sizeof(uint64_t);
    input.part_rings = part_rings.data();
    input.part_rings_bytes = part_rings.size() * sizeof(uint64_t);
    input.ring_coordinates = ring_coordinates.data();
    input.ring_coordinates_bytes = ring_coordinates.size() * sizeof(uint64_t);
    input.identity.hi = input.identity.assurance_hi = version;
    input.identity.lo = input.identity.assurance_lo = version + 1;
    input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    input.identity.srid = srid;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Geometry result;
    check(cugeo_geometry_cuda_geometry_upload(owner, &input, &result.value, &diagnostic), diagnostic);
    return result;
}

struct DriverState {
    CUcontext native = nullptr;
    CUcontext previous = nullptr;
    int32_t ordinal = -1;
    CUstream producer = nullptr;
    CUstream consumer = nullptr;
    CUdeviceptr left = 0;
    CUdeviceptr right = 0;

    DriverState(cugeo_geometry_cuda_context* owner, const std::vector<uint64_t>& left_rows,
                const std::vector<uint64_t>& right_rows) {
        expect(left_rows.size() == right_rows.size(), "pair vector size mismatch");
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(owner, &native, &ordinal, &diagnostic),
              diagnostic);
        driver_check(cuCtxGetCurrent(&previous), "read current context");
        driver_check(cuCtxSetCurrent(native), "bind provider context");
        driver_check(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING),
                     "create producer stream");
        driver_check(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING),
                     "create consumer stream");
        const auto bytes = left_rows.size() * sizeof(uint64_t);
        driver_check(cuMemAlloc(&left, bytes ? bytes : sizeof(uint64_t)),
                     "allocate left rows");
        driver_check(cuMemAlloc(&right, bytes ? bytes : sizeof(uint64_t)),
                     "allocate right rows");
        if (bytes) {
            driver_check(cuMemcpyHtoDAsync(left, left_rows.data(), bytes, producer),
                         "upload left rows");
            driver_check(cuMemcpyHtoDAsync(right, right_rows.data(), bytes, producer),
                         "upload right rows");
        }
    }

    DriverState(const DriverState&) = delete;
    ~DriverState() {
        if (!native) return;
        cuCtxSetCurrent(native);
        if (left) cuMemFree(left);
        if (right) cuMemFree(right);
        if (producer) cuStreamDestroy(producer);
        if (consumer) cuStreamDestroy(consumer);
        cuCtxSetCurrent(previous);
    }
};

cugeo_geometry_cuda_cuda_region_pair_selection_desc selection(const DriverState& driver,
                                                  uint64_t count) {
    auto result = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    result.count = count;
    result.left_rows = reinterpret_cast<const uint64_t*>(driver.left);
    result.right_rows = reinterpret_cast<const uint64_t*>(driver.right);
    result.left_rows_bytes = count * sizeof(uint64_t);
    result.right_rows_bytes = count * sizeof(uint64_t);
    result.cuda_context = driver.native;
    result.producer_stream = driver.producer;
    result.device_ordinal = driver.ordinal;
    return result;
}

struct HostResult {
    std::vector<uint64_t> left;
    std::vector<uint64_t> right;
    std::vector<double> area1;
    std::vector<double> area2;
    std::vector<double> overlap;
    std::vector<uint8_t> area1_valid;
    std::vector<uint8_t> area2_valid;
    std::vector<uint8_t> overlap_valid;

    explicit HostResult(uint64_t count)
        : left(count),
          right(count),
          area1(count),
          area2(count),
          overlap(count),
          area1_valid(count),
          area2_valid(count),
          overlap_valid(count) {}
};

HostResult copy_result(cugeo_geometry_cuda_result* result, uint64_t count) {
    HostResult output(count);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_copy_region_pair_areas_host(
              result, output.left.data(), output.right.data(), output.area1.data(),
              output.area2.data(), output.overlap.data(), output.area1_valid.data(),
              output.area2_valid.data(), output.overlap_valid.data(), count,
              &diagnostic),
          diagnostic);
    return output;
}

void copy_device(CUstream stream, void* destination, const void* source,
                 uint64_t bytes) {
    if (!bytes) return;
    driver_check(cuMemcpyDtoHAsync(destination,
                                  reinterpret_cast<CUdeviceptr>(source), bytes,
                                  stream),
                 "copy borrowed result");
}

HostResult borrow_after_result_release(Result& result, DriverState& driver,
                                       uint64_t count) {
    auto view = descriptor<cugeo_geometry_cuda_cuda_region_pair_area_result_view>();
    OwnedLease lease;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_result_borrow_region_pair_areas_device(
              result.value, driver.consumer, &view, lease.out(), &diagnostic),
          diagnostic);
    expect(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS && view.length == count,
           "borrowed result metadata");
    cugeo_geometry_cuda_result_release(result.value);
    result.value = nullptr;

    HostResult output(count);
    const uint64_t value_bytes = count * sizeof(uint64_t);
    copy_device(driver.consumer, output.left.data(), view.left_rows, value_bytes);
    copy_device(driver.consumer, output.right.data(), view.right_rows, value_bytes);
    copy_device(driver.consumer, output.area1.data(), view.area1, value_bytes);
    copy_device(driver.consumer, output.area2.data(), view.area2, value_bytes);
    copy_device(driver.consumer, output.overlap.data(), view.overlap, value_bytes);
    copy_device(driver.consumer, output.area1_valid.data(), view.area1_validity,
                count);
    copy_device(driver.consumer, output.area2_valid.data(), view.area2_validity,
                count);
    copy_device(driver.consumer, output.overlap_valid.data(), view.overlap_validity,
                count);
    driver_check(cuStreamSynchronize(driver.consumer), "sync borrowed result");
    check(lease.release(&diagnostic), diagnostic);
    return output;
}

void expect_same(const HostResult& left, const HostResult& right,
                 const std::string& label) {
    expect(left.left == right.left && left.right == right.right &&
               left.area1_valid == right.area1_valid &&
               left.area2_valid == right.area2_valid &&
               left.overlap_valid == right.overlap_valid,
           label + " metadata mismatch");
    for (size_t index = 0; index < left.area1.size(); ++index) {
        expect(bits(left.area1[index]) == bits(right.area1[index]) &&
                   bits(left.area2[index]) == bits(right.area2[index]) &&
                   bits(left.overlap[index]) == bits(right.overlap[index]),
               label + " value mismatch at " + std::to_string(index));
    }
}

std::vector<std::string> split(const std::string& text, char delimiter) {
    std::vector<std::string> fields;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, delimiter)) fields.push_back(field);
    return fields;
}

uint8_t hex_nibble(char value) {
    if (value >= '0' && value <= '9') return static_cast<uint8_t>(value - '0');
    if (value >= 'a' && value <= 'f') return static_cast<uint8_t>(value - 'a' + 10);
    if (value >= 'A' && value <= 'F') return static_cast<uint8_t>(value - 'A' + 10);
    fail("invalid hex digit");
}

std::vector<uint8_t> decode_hex(const std::string& text) {
    expect(text.size() % 2 == 0, "hex fixture has partial byte");
    std::vector<uint8_t> bytes(text.size() / 2);
    for (size_t index = 0; index < bytes.size(); ++index) {
        bytes[index] = static_cast<uint8_t>(
            (hex_nibble(text[2 * index]) << 4) | hex_nibble(text[2 * index + 1]));
    }
    return bytes;
}

template <class T>
T read_little_endian(const std::vector<uint8_t>& bytes, size_t& offset) {
    expect(offset + sizeof(T) <= bytes.size(), "truncated WKB fixture");
    T value{};
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    offset += sizeof(T);
    return value;
}

Row polygon_from_wkb(const std::string& text) {
    const auto bytes_value = decode_hex(text);
    size_t offset = 0;
    expect(read_little_endian<uint8_t>(bytes_value, offset) == 1,
           "fixture WKB byte order");
    expect(read_little_endian<uint32_t>(bytes_value, offset) == 3,
           "fixture WKB polygon type");
    const uint32_t ring_count =
        read_little_endian<uint32_t>(bytes_value, offset);
    expect(ring_count > 0, "fixture polygon shell");
    Part part;
    for (uint32_t ring_index = 0; ring_index < ring_count; ++ring_index) {
        const uint32_t point_count =
            read_little_endian<uint32_t>(bytes_value, offset);
        Ring ring;
        ring.reserve(point_count);
        for (uint32_t point = 0; point < point_count; ++point) {
            ring.push_back({read_little_endian<double>(bytes_value, offset),
                            read_little_endian<double>(bytes_value, offset)});
        }
        part.push_back(std::move(ring));
    }
    expect(offset == bytes_value.size(), "unexpected WKB suffix");
    return {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3, CUGEO_GEOMETRY_CUDA_XY, {{std::move(part)}}};
}

uint64_t little_endian_bits(const std::string& text) {
    const auto bytes_value = decode_hex(text);
    expect(bytes_value.size() == sizeof(uint64_t), "binary64 fixture width");
    uint64_t result = 0;
    std::memcpy(&result, bytes_value.data(), sizeof(result));
    return result;
}

// The largest coordinate magnitude of a row's rings.
double scale(const Row& row) {
    double s = 0.0;
    for (const auto& part : row.parts)
        for (const auto& ring : part)
            for (const auto& p : ring) s = std::max({s, std::fabs(p.x), std::fabs(p.y)});
    return s;
}

// Keys and order exact; each area within 8 eps x S^2 of the reference's
// (contracts/geometry-overlay.md, "Numerics"), S the pair's largest
// coordinate magnitude.
void all_spatialbench_sf1_areas_through_public_exports() {
    const std::string source_dir = CUGEO_GEOMETRY_CUDA_SOURCE_DIR;
    std::ifstream overlay_fixture(
        source_dir + "/tests/geometry/fixtures/spatialbench-q9-sf1.tsv");
    std::ifstream result_fixture(
        source_dir + "/../../crates/execution/tests/fixtures/"
                     "spatialbench-q9/sf1-expected.tsv");
    expect(overlay_fixture.good() && result_fixture.good(),
           "open Q9 SF1 source and overlap fixtures");
    std::string overlay_line;
    std::string result_line;
    expect(static_cast<bool>(std::getline(overlay_fixture, overlay_line)) &&
               static_cast<bool>(std::getline(result_fixture, result_line)),
           "read Q9 fixture headers");

    std::vector<Row> rows;
    std::vector<uint64_t> left_rows;
    std::vector<uint64_t> right_rows;
    std::vector<double> expected_area1;
    std::vector<double> expected_area2;
    std::vector<double> expected_overlap;
    while (std::getline(overlay_fixture, overlay_line)) {
        expect(static_cast<bool>(std::getline(result_fixture, result_line)),
               "Q9 result fixture row count");
        if (overlay_line.empty()) continue;
        const auto overlay_fields = split(overlay_line, '\t');
        const auto result_fields = split(result_line, '\t');
        expect(overlay_fields.size() == 5 && result_fields.size() == 6,
               "Q9 fixture field count");
        expect(overlay_fields[0] == result_fields[0] &&
                   overlay_fields[1] == result_fields[1],
               "Q9 fixture pair alignment");
        left_rows.push_back(rows.size());
        rows.push_back(polygon_from_wkb(overlay_fields[3]));
        right_rows.push_back(rows.size());
        rows.push_back(polygon_from_wkb(overlay_fields[4]));
        expected_area1.push_back(std::stod(result_fields[2]));
        expected_area2.push_back(std::stod(result_fields[3]));
        const uint64_t overlap_bits = little_endian_bits(overlay_fields[2]);
        double overlap = 0.0;
        std::memcpy(&overlap, &overlap_bits, sizeof(overlap));
        expected_overlap.push_back(overlap);
    }
    expect(left_rows.size() == 37, "Q9 fixture must contain all 37 SF1 pairs");
    expect(!std::getline(result_fixture, result_line),
           "Q9 source/result fixture cardinality equality");

    auto owner = context(64);
    auto geometry = regions(owner.value, rows, 4326, 501);
    DriverState driver(owner.value, left_rows, right_rows);
    const auto input = selection(driver, left_rows.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    Result result;
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, geometry.value, geometry.value, &input, &result.value,
              &stats, &diagnostic),
          diagnostic);
    // Scratch shares the context's pages with the result, so a batch this
    // small may commit no scratch page of its own.
    expect(stats.candidate_pairs == 37 && stats.output_count == 37 &&
               stats.kernel_launches >= 3,
           "Q9 engine telemetry");

    auto copied = copy_result(result.value, 37);
    expect(copied.left == left_rows && copied.right == right_rows,
           "Q9 public result preserves submitted row IDs and order");
    for (size_t index = 0; index < left_rows.size(); ++index) {
        expect(copied.area1_valid[index] == 1 && copied.area2_valid[index] == 1 &&
                   copied.overlap_valid[index] == 1,
               "Q9 SF1 validity at " + std::to_string(index));
        const double s = std::max(scale(rows[left_rows[index]]), scale(rows[right_rows[index]]));
        const double tolerance = overlay_tolerance::kAreaUlps * DBL_EPSILON * s * s;
        const auto within = [&](double got, double expected) {
            return std::isfinite(got) && std::fabs(got - expected) <= tolerance;
        };
        expect(within(copied.area1[index], expected_area1[index]),
               "Q9 SF1 area1 at " + std::to_string(index));
        expect(within(copied.area2[index], expected_area2[index]),
               "Q9 SF1 area2 at " + std::to_string(index));
        expect(within(copied.overlap[index], expected_overlap[index]),
               "Q9 SF1 overlap at " + std::to_string(index));
    }
    auto borrowed = borrow_after_result_release(result, driver, 37);
    expect_same(copied, borrowed, "Q9 borrowed-after-result-release");
}

void mixed_topology_nullability_order_and_duplicates() {
    Ring concave{{0, 0}, {4, 0}, {4, 1}, {1, 1}, {1, 4}, {0, 4}, {0, 0}};
    std::vector<Row> rows{
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(2, 0, 3, 2)),
        polygon(rectangle(2, 2, 3, 3)),
        polygon(rectangle(5, 5, 6, 6)),
        polygon(std::move(concave)),
        polygon(rectangle(0.5, 0.5, 3, 3)),
        polygon(rectangle(0, 0, 10, 10),
                {clockwise_rectangle(3, 3, 7, 7)}),
        polygon(rectangle(5, -1, 11, 11)),
        multipolygon({rectangle(0, 0, 2, 2), rectangle(4, 0, 6, 2)}),
        polygon(rectangle(1, -1, 5, 3)),
        state_row(CUGEO_GEOMETRY_CUDA_EMPTY),
        state_row(CUGEO_GEOMETRY_CUDA_NULL),
        polygon(rectangle(0, 0, 2, 2), {}, CUGEO_GEOMETRY_CUDA_XYZM),
        polygon(rectangle(1e12, 1e12, 1e12 + 3, 1e12 + 2))};
    const std::vector<uint64_t> left{0, 0, 0, 0, 5, 7, 9, 11, 12, 13, 0, 14};
    const std::vector<uint64_t> right{1, 2, 3, 4, 6, 8, 10, 0, 0, 1, 1, 11};
    auto owner = context();
    auto geometry = regions(owner.value, rows, 4326, 701);
    DriverState driver(owner.value, left, right);
    const auto input = selection(driver, left.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Result result;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, geometry.value, geometry.value, &input, &result.value,
              &stats, &diagnostic),
          diagnostic);
    auto output = copy_result(result.value, left.size());
    expect(output.left == left && output.right == right,
           "mixed page row order and duplicates");
    expect(output.overlap[0] == 4.0 && output.overlap[1] == 0.0 &&
               output.overlap[2] == 0.0 && output.overlap[3] == 0.0,
           "identity, edge touch, point touch, and disjoint semantics");
    expect(output.area1[4] == 7.0 && output.area2[4] == 6.25 &&
               output.overlap[4] == 2.25,
           "concave overlap semantics");
    expect(output.area1[5] == 84.0 && output.area2[5] == 72.0 &&
               output.overlap[5] == 42.0,
           "hole overlap semantics");
    expect(output.area1[6] == 8.0 && output.area2[6] == 16.0 &&
               output.overlap[6] == 4.0,
           "multipart overlap semantics");
    expect(output.area1_valid[7] == 1 && output.area2_valid[7] == 1 &&
               output.overlap_valid[7] == 1 && bits(output.area1[7]) == 0 &&
               bits(output.overlap[7]) == 0,
           "typed EMPTY semantics");
    expect(output.area1_valid[8] == 0 && output.area2_valid[8] == 1 &&
               output.overlap_valid[8] == 0 && bits(output.area1[8]) == 0 &&
               bits(output.overlap[8]) == 0,
           "strict NULL semantics");
    expect(output.area1[9] == 4.0 && output.area2[9] == 4.0 &&
               output.overlap[9] == 4.0,
           "XY-only calculation ignores Z/M coordinate slots");
    expect(bits(output.overlap[10]) == bits(output.overlap[0]),
           "duplicate selected pair preserves duplicate result");
    expect(output.area1[11] == 6.0 && output.overlap[11] == 0.0,
           "large-offset centered source area");
    expect(stats.kernel_launches >= 3 && stats.output_count == left.size(),
           "mixed page engine telemetry");

    auto capacity_diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_result_copy_region_pair_areas_host(
               result.value, output.left.data(), output.right.data(),
               output.area1.data(), output.area2.data(), output.overlap.data(),
               output.area1_valid.data(), output.area2_valid.data(),
               output.overlap_valid.data(), left.size() - 1,
               &capacity_diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "host export capacity guard");
}

void lineal_and_mixed_pairs_are_exact_positive_zero() {
    std::vector<Row> rows{
        linestring({{0, 0}, {10, 10}}, CUGEO_GEOMETRY_CUDA_XYZM),
        linestring({{0, 10}, {10, 0}}),
        polygon(rectangle(0, 0, 10, 10)),
        linestring({{3, 4}, {4, 4}}),
        line_state_row(CUGEO_GEOMETRY_CUDA_NULL),
        line_state_row(CUGEO_GEOMETRY_CUDA_EMPTY),
    };
    const std::vector<uint64_t> left{0, 0, 1, 3, 4, 5, 0};
    const std::vector<uint64_t> right{1, 2, 2, 2, 2, 2, 1};
    auto owner = context();
    auto geometry = regions(owner.value, rows, 4326, 751);
    DriverState driver(owner.value, left, right);
    const auto input = selection(driver, left.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Result result;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, geometry.value, geometry.value, &input, &result.value,
              &stats, &diagnostic),
          diagnostic);
    const auto output = copy_result(result.value, left.size());
    expect(output.left == left && output.right == right,
           "lineal pair order and duplicates");
    for (size_t index : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{5},
                         size_t{6}}) {
        expect(output.area1_valid[index] == 1 &&
                   output.area2_valid[index] == 1 &&
                   output.overlap_valid[index] == 1,
               "lineal/empty pair validity at " + std::to_string(index));
        expect(bits(output.area1[index]) == 0,
               "lineal/empty source area is not positive zero at " +
                   std::to_string(index));
        expect(bits(output.overlap[index]) == 0,
               "lineal intersection area is not positive zero at " +
                   std::to_string(index));
    }
    expect(bits(output.area2[0]) == 0 && output.area2[1] == 100.0 &&
               output.area2[2] == 100.0 && output.area2[3] == 100.0,
           "mixed lineal/areal source areas");
    expect(output.area1_valid[4] == 0 && output.area2_valid[4] == 1 &&
               output.overlap_valid[4] == 0 && bits(output.area1[4]) == 0 &&
               bits(output.overlap[4]) == 0,
           "NULL LineString area semantics");
    expect(bits(output.area1[0]) == bits(output.area1[6]) &&
               bits(output.overlap[0]) == bits(output.overlap[6]),
           "duplicate line pair did not preserve exact bits");
    expect(stats.kernel_launches >= 3 && stats.output_count == left.size(),
           "lineal pair telemetry");
}

// A row's area by the exact model and the tolerance B
// (tests/geometry/exact_area.hpp); +0 and eta for NULL and EMPTY rows.
double model_area(const Row& row) { return exact_area::of(row.parts); }
long double model_bound(const Row& row) { return exact_area::bound(row.parts); }

// More distinct source rows than the 65,536 warps of the row measure's capped
// grid: its grid-stride continuation measures the rest, each area within B
// of the exact model's.
void more_distinct_rows_than_the_grid_cap() {
    constexpr uint64_t n = 70000;
    uint64_t seed = 12345;
    auto next = [&] {
        seed = seed * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
        return seed >> 33;
    };
    auto ring = [&](uint64_t vertices) {
        Ring result;
        for (uint64_t i = 0; i < vertices; ++i)
            result.push_back({double(next() % 2000003) / 997.0 - 1000.0,
                              double(next() % 2000003) / 997.0 - 1000.0});
        result.push_back(result.front());
        return result;
    };
    auto rows_of = [&](uint64_t count) {
        std::vector<Row> rows;
        for (uint64_t i = 0; i < count; ++i) {
            if (i % 1009 == 0) rows.push_back(state_row(CUGEO_GEOMETRY_CUDA_NULL));
            else if (i % 1013 == 0) rows.push_back(state_row(CUGEO_GEOMETRY_CUDA_EMPTY));
            else if (i % 5 == 0) rows.push_back(polygon(ring(3 + next() % 6), {ring(3)}));
            else rows.push_back(polygon(ring(3 + next() % 6)));
        }
        return rows;
    };
    const auto left_rows = rows_of(n), right_rows = rows_of(n);
    std::vector<uint64_t> left(n), right(n);
    for (uint64_t i = 0; i < n; ++i) {
        left[i] = i;
        right[i] = (i * 40503 + 17) % n;
    }
    auto owner = context(n, UINT64_C(1) << 30);
    auto left_geometry = regions(owner.value, left_rows, 4326, 801);
    auto right_geometry = regions(owner.value, right_rows, 4326, 802);
    DriverState driver(owner.value, left, right);
    auto input = selection(driver, n);
    input.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
    Result result;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(owner.value, left_geometry.value,
                                                 right_geometry.value, &input, &result.value,
                                                 nullptr, &diagnostic),
          diagnostic);
    const auto output = copy_result(result.value, n);
    uint64_t wrong = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const Row& a = left_rows[left[i]];
        const Row& b = right_rows[right[i]];
        wrong += output.left[i] != left[i] || output.right[i] != right[i] ||
                 !(std::fabs((long double)output.area1[i] - model_area(a)) <= model_bound(a)) ||
                 !(std::fabs((long double)output.area2[i] - model_area(b)) <= model_bound(b)) ||
                 output.area1_valid[i] != (a.state != CUGEO_GEOMETRY_CUDA_NULL) ||
                 output.area2_valid[i] != (b.state != CUGEO_GEOMETRY_CUDA_NULL) ||
                 output.overlap_valid[i] != 0 || bits(output.overlap[i]) != 0;
    }
    expect(wrong == 0, std::to_string(wrong) + " of " + std::to_string(n) +
                           " pairs differ from the model past the grid cap");
}

// Two geometries whose row numbers coincide measure each side's own row, and
// a large geometry with few selected rows measures only those rows.
void distinct_sides_and_sparse_selection() {
    std::vector<Row> left_rows{polygon(rectangle(0, 0, 1, 1)),
                               polygon(rectangle(0, 0, 2, 2)),
                               polygon(rectangle(0, 0, 3, 3))};
    for (int i = 0; i < 4000; ++i)
        left_rows.push_back(polygon(rectangle(100 + i, 0, 100.5 + i, 0.5)));
    std::vector<Row> right_rows{polygon(rectangle(0, 0, 5, 5)),
                                polygon(rectangle(0, 0, 1, 2)),
                                polygon(rectangle(10, 10, 11, 11))};
    const std::vector<uint64_t> pattern_left{0, 1, 2, 2, 0, 3999, 1};
    const std::vector<uint64_t> pattern_right{0, 1, 2, 0, 1, 0, 1};
    const std::vector<double> area1{1, 4, 9, 9, 1, 0.25, 4};
    const std::vector<double> area2{25, 2, 1, 25, 2, 25, 2};
    const std::vector<double> overlap{1, 2, 0, 9, 1, 0, 2};
    auto owner = context(8192);
    auto left_geometry = regions(owner.value, left_rows, 4326, 761);
    auto right_geometry = regions(owner.value, right_rows, 4326, 762);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    // Once: few pairs in a large geometry (sorted keys). 600 times: more
    // keys than rows (a slot per row).
    for (const size_t repeats : {size_t{1}, size_t{600}}) {
        std::vector<uint64_t> left, right;
        for (size_t r = 0; r < repeats; ++r) {
            left.insert(left.end(), pattern_left.begin(), pattern_left.end());
            right.insert(right.end(), pattern_right.begin(), pattern_right.end());
        }
        DriverState driver(owner.value, left, right);
        const auto input = selection(driver, left.size());
        Result result;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(
                  owner.value, left_geometry.value, right_geometry.value, &input,
                  &result.value, &stats, &diagnostic),
              diagnostic);
        const auto output = copy_result(result.value, left.size());
        expect(output.left == left && output.right == right,
               "distinct-side pair order");
        for (size_t index = 0; index < left.size(); ++index) {
            const auto at = index % pattern_left.size();
            const auto where = std::to_string(repeats) + "x at " + std::to_string(index);
            expect(output.area1_valid[index] == 1 && output.area2_valid[index] == 1 &&
                       output.overlap_valid[index] == 1,
                   "distinct-side validity " + where);
            expect(output.area1[index] == area1[at] && output.area2[index] == area2[at] &&
                       output.overlap[index] == overlap[at],
                   "distinct-side areas " + where);
        }
    }

    // Thousands of distinct out-of-range rows on the smaller side: the first
    // position's fault is reported, and they share one cache key.
    std::vector<uint64_t> many_left(4000), many_right(4000);
    for (uint64_t i = 0; i < many_left.size(); ++i) {
        many_left[i] = i;
        many_right[i] = right_rows.size() + i;
    }
    DriverState invalid_driver(owner.value, many_left, many_right);
    const auto invalid_input = selection(invalid_driver, many_left.size());
    cugeo_geometry_cuda_result* rejected = nullptr;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto invalid_status = cugeo_geometry_cuda_measure_region_pair_areas_device(
        owner.value, left_geometry.value, right_geometry.value, &invalid_input,
        &rejected, nullptr, &diagnostic);
    expect(invalid_status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && rejected == nullptr,
           "out-of-range right rows must fail closed: " +
               std::to_string(invalid_status) + " " + diagnostic.message);
    expect(std::strstr(diagnostic.message, "right region row 3 at position 0") != nullptr,
           std::string{"first out-of-range right row diagnostic: "} + diagnostic.message);
}

void crs_domain_owner_and_external_empty_guards() {
    std::vector<Row> rows{state_row(CUGEO_GEOMETRY_CUDA_NULL), state_row(CUGEO_GEOMETRY_CUDA_EMPTY),
                          polygon(rectangle(0, 0, 2, 2))};
    auto owner = context(2);
    auto same = regions(owner.value, rows, 4326, 801);
    auto foreign_srid = regions(owner.value, rows, 3857, 811);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();

    std::vector<uint64_t> null_left{0};
    std::vector<uint64_t> null_right{2};
    DriverState null_driver(owner.value, null_left, null_right);
    auto null_input = selection(null_driver, 1);
    Result null_result;
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, same.value, foreign_srid.value, &null_input,
              &null_result.value, nullptr, &diagnostic),
          diagnostic);
    expect(copy_result(null_result.value, 1).overlap_valid[0] == 0,
           "NULL suppresses CRS mismatch");

    std::vector<uint64_t> empty_left{1};
    std::vector<uint64_t> empty_right{1};
    DriverState empty_driver(owner.value, empty_left, empty_right);
    auto empty_input = selection(empty_driver, 1);
    cugeo_geometry_cuda_result* rejected = nullptr;
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, foreign_srid.value, &empty_input,
               &rejected, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               rejected == nullptr,
           "present EMPTY enforces CRS");

    std::vector<uint64_t> bad_left{3};
    std::vector<uint64_t> bad_right{0};
    DriverState bad_driver(owner.value, bad_left, bad_right);
    auto bad_input = selection(bad_driver, 1);
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, same.value, &bad_input, &rejected,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               rejected == nullptr,
           "row domain guard");
    auto wrong_extent = bad_input;
    wrong_extent.left_rows_bytes = 0;
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, same.value, &wrong_extent, &rejected,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "pair span extent guard");
    auto wrong_device = bad_input;
    ++wrong_device.device_ordinal;
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, same.value, &wrong_device, &rejected,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
           "selection device owner guard");

    auto other_owner = context();
    auto other_geometry = regions(other_owner.value, rows, 4326, 821);
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, other_geometry.value, &null_input,
               &rejected, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
           "geometry context owner guard");

    std::vector<uint64_t> too_many_left{2, 2, 2};
    std::vector<uint64_t> too_many_right{2, 2, 2};
    DriverState too_many_driver(owner.value, too_many_left, too_many_right);
    auto too_many = selection(too_many_driver, 3);
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, same.value, same.value, &too_many, &rejected,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY,
           "retained output row budget guard");

    std::vector<uint64_t> external_left{0, 1};
    std::vector<uint64_t> external_right{1, 0};
    DriverState external_driver(owner.value, external_left, external_right);
    // A zero-vertex geoarrow.polygon column (NULL, EMPTY) written on the
    // producer stream and imported after its sync event.
    std::array<uint8_t, 24> host{};
    const int32_t geometry_offsets[3]{0, 0, 0};
    const int32_t ring_offsets[1]{0};
    std::memcpy(host.data(), geometry_offsets, sizeof(geometry_offsets));
    std::memcpy(host.data() + 12, ring_offsets, sizeof(ring_offsets));
    host[16] = 0x2;  // row 0 NULL, row 1 valid
    CUdeviceptr storage = 0;
    driver_check(cuMemAlloc(&storage, host.size()), "allocate external geometry");
    driver_check(cuMemcpyHtoDAsync(storage, host.data(), host.size(),
                                  external_driver.producer),
                 "upload external geometry");
    CUevent ready = nullptr;
    driver_check(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING), "create readiness event");
    driver_check(cuEventRecord(ready, external_driver.producer), "record readiness event");
    const auto release_schema = [](ArrowSchema* value) { value->release = nullptr; };
    const auto release_array = [](ArrowArray* value) { value->release = nullptr; };
    std::string metadata;
    const auto put = [&](const std::string& text) {
        const auto size = static_cast<int32_t>(text.size());
        metadata.append(reinterpret_cast<const char*>(&size), 4);
        metadata += text;
    };
    const int32_t entries = 1;
    metadata.append(reinterpret_cast<const char*>(&entries), 4);
    put("ARROW:extension:name");
    put("geoarrow.polygon");
    ArrowSchema sx{}, sy{}, coordinates{}, rings{}, polygons{};
    ArrowSchema* coordinate_schemas[2]{&sx, &sy};
    ArrowSchema* ring_schema[1]{&coordinates};
    ArrowSchema* polygon_schema[1]{&rings};
    sx.format = sy.format = "g";
    sx.name = "x";
    sy.name = "y";
    coordinates.format = "+s";
    coordinates.n_children = 2;
    coordinates.children = coordinate_schemas;
    rings.format = polygons.format = "+l";
    rings.n_children = polygons.n_children = 1;
    rings.children = ring_schema;
    polygons.children = polygon_schema;
    polygons.name = "geometry";
    polygons.flags = ARROW_FLAG_NULLABLE;
    polygons.metadata = metadata.data();
    for (auto* value : {&sx, &sy, &coordinates, &rings, &polygons}) value->release = release_schema;
    const void* ordinate_buffers[2]{};
    const void* coordinate_buffers[1]{};
    const void* ring_buffers[2]{nullptr, reinterpret_cast<const void*>(storage + 12)};
    const void* polygon_buffers[2]{reinterpret_cast<const void*>(storage + 16),
                                   reinterpret_cast<const void*>(storage)};
    ArrowArray ax{}, ay{}, coordinate_array{}, ring_array{}, polygon_array{};
    ArrowArray* coordinate_children[2]{&ax, &ay};
    ArrowArray* ring_children[1]{&coordinate_array};
    ArrowArray* polygon_children[1]{&ring_array};
    ax.n_buffers = ay.n_buffers = 2;
    ax.buffers = ay.buffers = ordinate_buffers;
    coordinate_array.n_buffers = 1;
    coordinate_array.buffers = coordinate_buffers;
    coordinate_array.n_children = 2;
    coordinate_array.children = coordinate_children;
    ring_array.n_buffers = 2;
    ring_array.buffers = ring_buffers;
    ring_array.n_children = 1;
    ring_array.children = ring_children;
    polygon_array.length = 2;
    polygon_array.null_count = 1;
    polygon_array.n_buffers = 2;
    polygon_array.buffers = polygon_buffers;
    polygon_array.n_children = 1;
    polygon_array.children = polygon_children;
    for (auto* value : {&ax, &ay, &coordinate_array, &ring_array, &polygon_array}) value->release = release_array;
    ArrowDeviceArray device{};
    device.array = polygon_array;
    device.device_type = ARROW_DEVICE_CUDA;
    device.device_id = external_driver.ordinal;
    device.sync_event = &ready;
    auto imported_input = descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
    imported_input.kind = CUGEO_GEOMETRY_CUDA_REGION;
    imported_input.schema = &polygons;
    imported_input.array = &device;
    imported_input.identity.hi = imported_input.identity.assurance_hi = 831;
    imported_input.identity.lo = imported_input.identity.assurance_lo = 832;
    imported_input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    imported_input.identity.srid = 4326;
    Geometry owned_geometry;
    check(cugeo_geometry_cuda_geometry_import_arrow_device(owner.value, &imported_input,
                                             &owned_geometry.value, nullptr,
                                             &diagnostic),
          diagnostic);
    driver_check(cuEventDestroy(ready), "destroy readiness event");
    auto external_pairs = selection(external_driver, 2);
    Result external_result;
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, owned_geometry.value, owned_geometry.value,
              &external_pairs, &external_result.value, nullptr, &diagnostic),
          diagnostic);
    auto external_output = copy_result(external_result.value, 2);
    expect(external_output.area1_valid == std::vector<uint8_t>({0, 1}) &&
               external_output.area2_valid == std::vector<uint8_t>({1, 0}) &&
               external_output.overlap_valid == std::vector<uint8_t>({0, 0}),
           "zero-vertex imported NULL/EMPTY semantics");
    cugeo_geometry_cuda_result_release(external_result.value);
    external_result.value = nullptr;
    cugeo_geometry_cuda_geometry_release(owned_geometry.value);
    owned_geometry.value = nullptr;
    driver_check(cuMemFree(storage), "retire external geometry");

    // The same NULL/EMPTY rows filled into provider storage
    // (cugeo_geometry_cuda_geometry_fill_device) with no coordinate span at all.
    std::array<uint8_t, 48> fill_host{};
    const uint64_t row_parts[3]{0, 0, 0};
    const uint64_t zero = 0;
    std::memcpy(fill_host.data(), row_parts, sizeof(row_parts));
    std::memcpy(fill_host.data() + 24, &zero, sizeof(zero));
    std::memcpy(fill_host.data() + 32, &zero, sizeof(zero));
    fill_host[40] = CUGEO_GEOMETRY_CUDA_NULL;
    fill_host[41] = CUGEO_GEOMETRY_CUDA_EMPTY;
    fill_host[42] = fill_host[43] = 3;
    fill_host[44] = fill_host[45] = CUGEO_GEOMETRY_CUDA_XY;
    CUdeviceptr fill_storage = 0;
    driver_check(cuMemAlloc(&fill_storage, fill_host.size()),
                 "allocate fill source");
    driver_check(cuMemcpyHtoDAsync(fill_storage, fill_host.data(),
                                   fill_host.size(), external_driver.producer),
                 "upload fill source");
    auto fill_shape = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    auto& geometry = fill_shape.geometry;
    geometry = descriptor<cugeo_geometry_cuda_geometry_desc>();
    geometry.kind = CUGEO_GEOMETRY_CUDA_REGION;
    geometry.rows = 2;
    geometry.coordinate_stride_bytes = 32;
    geometry.states_bytes = 2;
    geometry.families_bytes = 2;
    geometry.dimensions_bytes = 2;
    geometry.row_parts_bytes = 24;
    geometry.part_rings_bytes = 8;
    geometry.ring_coordinates_bytes = 8;
    geometry.identity.hi = geometry.identity.assurance_hi = 833;
    geometry.identity.lo = geometry.identity.assurance_lo = 834;
    geometry.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    geometry.identity.srid = 4326;
    fill_shape.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
    fill_shape.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
    fill_shape.cuda_context = external_driver.native;
    fill_shape.producer_stream = external_driver.producer;
    fill_shape.device_ordinal = external_driver.ordinal;
    struct Source {
        CUdeviceptr storage;
        CUstream stream;
    } source{fill_storage, external_driver.producer};
    // Copies each span from its offset in the source block.
    auto const fill = [](void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) -> int {
        auto const& from = *static_cast<Source*>(state);
        auto const& to = storage->geometry;
        auto const copy = [&](const void* target, uint64_t offset, uint64_t bytes) {
            return cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(target), from.storage + offset,
                                     bytes, from.stream) == CUDA_SUCCESS;
        };
        return copy(to.row_parts, 0, 24) && copy(to.part_rings, 24, 8) &&
                       copy(to.ring_coordinates, 32, 8) && copy(to.states, 40, 2) &&
                       copy(to.families, 42, 2) && copy(to.dimensions, 44, 2)
                   ? 0
                   : 1;
    };
    check(cugeo_geometry_cuda_geometry_fill_device(owner.value, &fill_shape, fill, &source,
                                     &owned_geometry.value, nullptr, &diagnostic),
          diagnostic);
    external_pairs = selection(external_driver, 2);
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, owned_geometry.value, owned_geometry.value,
              &external_pairs, &external_result.value, nullptr, &diagnostic),
          diagnostic);
    external_output = copy_result(external_result.value, 2);
    expect(external_output.area1_valid == std::vector<uint8_t>({0, 1}) &&
               external_output.area2_valid == std::vector<uint8_t>({1, 0}) &&
               external_output.overlap_valid == std::vector<uint8_t>({0, 0}),
           "zero-vertex filled NULL/EMPTY semantics");
    cugeo_geometry_cuda_result_release(external_result.value);
    external_result.value = nullptr;
    cugeo_geometry_cuda_geometry_release(owned_geometry.value);
    owned_geometry.value = nullptr;
    driver_check(cuMemFree(fill_storage), "retire fill source");
}

Ring regular_polygon(uint64_t vertices, double radius, double offset) {
    Ring ring;
    ring.reserve(vertices + 1);
    constexpr double pi = 3.141592653589793238462643383279502884;
    for (uint64_t index = 0; index < vertices; ++index) {
        const double angle = 2.0 * pi * static_cast<double>(index) /
                             static_cast<double>(vertices);
        ring.push_back({offset + radius * std::cos(angle),
                        offset + radius * std::sin(angle)});
    }
    ring.push_back(ring.front());
    return ring;
}

// Two interleaved combs: every bar of one side properly crosses every bar of
// the other, so the noded edges grow with the product of the bar counts. This
// is the shape whose engine workspace exceeds a small budget, and it must
// reject rather than allocate or approximate.
Row comb(uint64_t bars, bool vertical) {
    std::vector<Ring> shells;
    const double span = 2.0 * static_cast<double>(bars) + 1.0;
    for (uint64_t index = 0; index < bars; ++index) {
        const double low = 2.0 * static_cast<double>(index);
        shells.push_back(vertical ? rectangle(low, -1.0, low + 1.0, span)
                                  : rectangle(-1.0, low, span, low + 1.0));
    }
    return multipolygon(std::move(shells));
}

using cugeo::geometry::cuda::test_support::memory;

void capacity_numeric_failure_cleanup_and_retry() {
    {
        auto owner = context(4, UINT64_C(8) << 20);
        std::vector<Row> rows{
            comb(80, true),
            comb(80, false),
            polygon(rectangle(0, 0, 2, 2)),
            polygon(rectangle(1, 1, 3, 3))};
        auto geometry = regions(owner.value, rows, 4326, 901);
        std::vector<uint64_t> large_left{0};
        std::vector<uint64_t> large_right{1};
        DriverState large_driver(owner.value, large_left, large_right);
        auto large_input = selection(large_driver, 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto before = memory(owner.value);
        cugeo_geometry_cuda_result* rejected = nullptr;
        expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
                   owner.value, geometry.value, geometry.value, &large_input,
                   &rejected, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY &&
                   rejected == nullptr,
               "an over-budget pair rejects");
        const auto after = memory(owner.value);
        expect(after.owned_device_bytes == before.owned_device_bytes &&
                   after.host_reserved_bytes == before.host_reserved_bytes,
               "workspace capacity rejection rolls back all unpublished storage");

        std::vector<uint64_t> retry_left{2};
        std::vector<uint64_t> retry_right{3};
        DriverState retry_driver(owner.value, retry_left, retry_right);
        auto retry_input = selection(retry_driver, 1);
        Result retry_result;
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(
                  owner.value, geometry.value, geometry.value, &retry_input,
                  &retry_result.value, nullptr, &diagnostic),
              diagnostic);
        expect(copy_result(retry_result.value, 1).overlap[0] == 1.0,
               "capacity rejection is immediately retryable");
    }

    {
        auto owner = context();
        std::vector<Row> rows{
            polygon(rectangle(0, 0, 2, 2)),
            polygon(rectangle(1, 1, 3, 3)),
            // Ordinates at least 2^1023: no snap-rounding grid holds them
            // (a pair at 1e300 is answered snap-rounded).
            polygon(rectangle(-1.7e308, -1.7e308, 1.7e308, 1.7e308)),
            polygon(rectangle(-8.5e307, -8.5e307, 1.7e308, 1.7e308))};
        auto geometry = regions(owner.value, rows, 4326, 921);
        std::vector<uint64_t> left{0, 2};
        std::vector<uint64_t> right{1, 3};
        DriverState driver(owner.value, left, right);
        auto input = selection(driver, 2);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto before = memory(owner.value);
        cugeo_geometry_cuda_result* rejected = nullptr;
        expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
                   owner.value, geometry.value, geometry.value, &input, &rejected,
                   nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION &&
                   rejected == nullptr,
               "numeric failure after an earlier successful pair fails closed");
        expect(std::strstr(diagnostic.message, "numeric domain") != nullptr,
               "numeric failure diagnostic");
        const auto after = memory(owner.value);
        expect(after.owned_device_bytes == before.owned_device_bytes &&
                   after.host_reserved_bytes == before.host_reserved_bytes,
               "numeric failure releases partial outputs and workspace");

        std::vector<uint64_t> retry_left{0};
        std::vector<uint64_t> retry_right{1};
        DriverState retry_driver(owner.value, retry_left, retry_right);
        auto retry_input = selection(retry_driver, 1);
        Result retry_result;
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(
                  owner.value, geometry.value, geometry.value, &retry_input,
                  &retry_result.value, nullptr, &diagnostic),
              diagnostic);
        expect(copy_result(retry_result.value, 1).overlap[0] == 1.0,
               "numeric failure is immediately retryable");
    }

    {
        auto owner = context();
        Ring bow_tie{{0, 0}, {2, 2}, {0, 2}, {2, 0}, {0, 0}};
        std::vector<Row> rows{polygon(std::move(bow_tie)),
                              polygon(rectangle(-1, -1, 3, 3))};
        auto geometry = regions(owner.value, rows, 4326, 941);
        std::vector<uint64_t> left{0};
        std::vector<uint64_t> right{1};
        DriverState driver(owner.value, left, right);
        auto input = selection(driver, 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto before = memory(owner.value);
        cugeo_geometry_cuda_result* rejected = nullptr;
        expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
                   owner.value, geometry.value, geometry.value, &input, &rejected,
                   nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   rejected == nullptr,
               "a self-crossing source is refused as unsupported");
        const auto after = memory(owner.value);
        expect(after.owned_device_bytes == before.owned_device_bytes &&
                   after.host_reserved_bytes == before.host_reserved_bytes,
               "invalid topology failure cleanup");

        // Areas only: ST_Area has no topology precondition, so the same pair
        // (both orders) measures both sources and leaves the overlap NULL.
        std::vector<uint64_t> both_left{0, 1};
        std::vector<uint64_t> both_right{1, 0};
        DriverState areas_driver(owner.value, both_left, both_right);
        auto areas_input = selection(areas_driver, 2);
        areas_input.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
        Result areas;
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(
                  owner.value, geometry.value, geometry.value, &areas_input,
                  &areas.value, nullptr, &diagnostic),
              diagnostic);
        const auto measured = copy_result(areas.value, 2);
        expect(measured.left == both_left && measured.right == both_right,
               "areas-only row identity");
        expect(measured.area1[0] == 0.0 && measured.area2[0] == 16.0 &&
                   measured.area1[1] == 16.0 && measured.area2[1] == 0.0,
               "areas-only source areas of a self-crossing polygon");
        for (std::size_t row = 0; row < 2; ++row) {
            expect(measured.area1_valid[row] == 1 && measured.area2_valid[row] == 1 &&
                       measured.overlap_valid[row] == 0 && measured.overlap[row] == 0.0,
                   "areas-only validity: sources valid, overlap not measured");
        }

        auto unknown = selection(areas_driver, 2);
        unknown.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY << 1;
        cugeo_geometry_cuda_result* refused = nullptr;
        expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
                   owner.value, geometry.value, geometry.value, &unknown, &refused,
                   nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   refused == nullptr,
               "unknown region pair area flag");
    }

    {
        // An overlay over its workspace budget is not needed for areas only.
        auto owner = context(4, UINT64_C(8) << 20);
        std::vector<Row> rows{comb(80, true), comb(80, false)};
        auto geometry = regions(owner.value, rows, 4326, 961);
        std::vector<uint64_t> left{0};
        std::vector<uint64_t> right{1};
        DriverState driver(owner.value, left, right);
        auto input = selection(driver, 1);
        input.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        Result areas;
        check(cugeo_geometry_cuda_measure_region_pair_areas_device(
                  owner.value, geometry.value, geometry.value, &input,
                  &areas.value, nullptr, &diagnostic),
              diagnostic);
        const auto measured = copy_result(areas.value, 1);
        expect(measured.area1_valid[0] == 1 && measured.area2_valid[0] == 1 &&
                   measured.area1[0] > 0.0 && measured.area2[0] > 0.0 &&
                   measured.overlap_valid[0] == 0,
               "areas-only mode needs no overlay workspace");
    }
}

// The engine's workspace follows the realized intersections, not the square
// of the segment count, so a pair of ordinary detailed boundaries runs inside
// a modest budget.
void detailed_boundaries_fit_a_modest_budget() {
    auto owner = context(4, UINT64_C(32) << 20);
    std::vector<Row> rows{polygon(regular_polygon(500, 10.0, 0.0)),
                          polygon(regular_polygon(500, 10.0, 0.25))};
    auto geometry = regions(owner.value, rows, 4326, 961);
    std::vector<uint64_t> left{0};
    std::vector<uint64_t> right{1};
    DriverState driver(owner.value, left, right);
    auto input = selection(driver, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    Result result;
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, geometry.value, geometry.value, &input,
              &result.value, &stats, &diagnostic),
          diagnostic);
    const auto copied = copy_result(result.value, 1);
    expect(copied.overlap_valid[0] == 1 && copied.overlap[0] > 0.0 &&
               copied.overlap[0] < copied.area1[0] &&
               copied.overlap[0] < copied.area2[0],
           "8000-segment pair yields a proper positive overlap");
    expect(stats.scratch_bytes < (UINT64_C(64) << 20),
           "exact bound keeps an 8000-segment pair inside a 64 MiB budget");
}

void direct_cursor_page_composition_and_context_guard() {
    const std::vector<Row> source_rows{
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(1, 1, 3, 3))};
    auto prepare_cursor = [&](Context& owner, Geometry& geometry, Index& index,
                              Cursor& cursor) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(row_ordinal_index::prepare(owner.value, geometry.value, &index.value, nullptr,
                                         &diagnostic),
              diagnostic);
        auto info = descriptor<cugeo_geometry_cuda_index_info>();
        check(cugeo_geometry_cuda_index_get_info(index.value, &info, &diagnostic), diagnostic);
        auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
        request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
        request.left_count = source_rows.size();
        request.expected_left_identity = info.region_identity;
        request.expected_right_identity = info.region_identity;
        request.expected_key_version_hi = info.key_version_hi;
        request.expected_key_version_lo = info.key_version_lo;
        check(cugeo_geometry_cuda_region_pair_cursor_create(
                  owner.value, index.value, index.value, &request, &cursor.value, nullptr,
                  &diagnostic),
              diagnostic);
    };

    auto owner = context();
    auto geometry = regions(owner.value, source_rows, 4326, 1101);
    Index index;
    Cursor cursor;
    prepare_cursor(owner, geometry, index, cursor);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* page = nullptr;
    check(cugeo_geometry_cuda_region_pair_cursor_next(cursor.value, 1, &page, nullptr,
                                        &diagnostic),
          diagnostic);
    auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic);
    expect(page_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && page_info.length == 1,
           "direct composition fixture must emit one cursor pair");

    CUcontext native = nullptr;
    CUcontext previous = nullptr;
    int32_t ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(owner.value, &native, &ordinal,
                                      &diagnostic),
          diagnostic);
    driver_check(cuCtxGetCurrent(&previous), "read direct-composition context");
    driver_check(cuCtxSetCurrent(native), "bind direct-composition context");
    CUstream consumer = nullptr;
    driver_check(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING),
                 "create direct-composition stream");
    auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
    OwnedLease lease;
    check(cugeo_geometry_cuda_result_borrow_rows_device(page, consumer, &view, lease.out(),
                                          &diagnostic),
          diagnostic);
    cugeo_geometry_cuda_result_release(page);
    page = nullptr;
    cugeo_geometry_cuda_region_pair_cursor_release(cursor.value);
    cursor.value = nullptr;

    auto input = descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    input.count = view.length;
    input.left_rows = view.left_rows;
    input.right_rows = view.right_rows;
    input.left_rows_bytes = view.length * sizeof(uint64_t);
    input.right_rows_bytes = view.length * sizeof(uint64_t);
    input.cuda_context = view.cuda_context;
    input.producer_stream = consumer;
    input.device_ordinal = view.device_ordinal;
    Result areas;
    check(cugeo_geometry_cuda_measure_region_pair_areas_device(
              owner.value, geometry.value, geometry.value, &input,
              &areas.value, nullptr, &diagnostic),
          diagnostic);
    const auto output = copy_result(areas.value, 1);
    expect(output.left == std::vector<uint64_t>({0}) &&
               output.right == std::vector<uint64_t>({1}) &&
               output.area1[0] == 4.0 && output.area2[0] == 4.0 &&
               output.overlap[0] == 1.0,
           "provider cursor page composes directly into exact pair area");
    check(lease.release(&diagnostic), diagnostic);

    cugeo_geometry_cuda_result* retired_rejected =
        reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto retired_status = cugeo_geometry_cuda_measure_region_pair_areas_device(
        owner.value, geometry.value, geometry.value, &input,
        &retired_rejected, nullptr, &diagnostic);
    expect((retired_status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR ||
            retired_status == CUGEO_GEOMETRY_CUDA_WRONG_OWNER) &&
               retired_rejected == nullptr,
           "retired cursor-page VMM span must not remain composable");

    auto foreign_owner = context();
    auto foreign_geometry =
        regions(foreign_owner.value, source_rows, 4326, 1201);
    Index foreign_index;
    Cursor foreign_cursor;
    prepare_cursor(foreign_owner, foreign_geometry, foreign_index,
                   foreign_cursor);
    cugeo_geometry_cuda_result* foreign_page = nullptr;
    check(cugeo_geometry_cuda_region_pair_cursor_next(foreign_cursor.value, 1, &foreign_page,
                                        nullptr, &diagnostic),
          diagnostic);
    CUcontext foreign_native = nullptr;
    int32_t foreign_ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(foreign_owner.value, &foreign_native,
                                      &foreign_ordinal, &diagnostic),
          diagnostic);
    driver_check(cuCtxSetCurrent(foreign_native), "bind foreign page context");
    CUstream foreign_consumer = nullptr;
    driver_check(cuStreamCreate(&foreign_consumer, CU_STREAM_NON_BLOCKING),
                 "create foreign page stream");
    auto foreign_view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
    OwnedLease foreign_lease;
    check(cugeo_geometry_cuda_result_borrow_rows_device(
              foreign_page, foreign_consumer, &foreign_view,
              foreign_lease.out(), &diagnostic),
          diagnostic);
    cugeo_geometry_cuda_result_release(foreign_page);
    foreign_page = nullptr;
    cugeo_geometry_cuda_region_pair_cursor_release(foreign_cursor.value);
    foreign_cursor.value = nullptr;

    // Falsify the descriptor identity so validation must inspect the actual
    // provider allocation rather than relying only on caller metadata.
    auto foreign_input = input;
    foreign_input.left_rows = foreign_view.left_rows;
    foreign_input.right_rows = foreign_view.right_rows;
    cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_measure_region_pair_areas_device(
               owner.value, geometry.value, geometry.value, &foreign_input,
               &rejected, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER &&
               rejected == nullptr,
           "foreign provider VMM cursor page must fail ownership validation");

    check(foreign_lease.release(&diagnostic), diagnostic);
    driver_check(cuCtxSetCurrent(foreign_native),
                 "rebind foreign stream context");
    driver_check(cuStreamDestroy(foreign_consumer),
                 "destroy foreign page stream");
    driver_check(cuCtxSetCurrent(native), "rebind direct-composition context");
    driver_check(cuStreamDestroy(consumer),
                 "destroy direct-composition stream");
    driver_check(cuCtxSetCurrent(previous),
                 "restore direct-composition context");
}

}  // namespace

int main() {
    try {
        all_spatialbench_sf1_areas_through_public_exports();
        mixed_topology_nullability_order_and_duplicates();
        lineal_and_mixed_pairs_are_exact_positive_zero();
        distinct_sides_and_sparse_selection();
        more_distinct_rows_than_the_grid_cap();
        crs_domain_owner_and_external_empty_guards();
        capacity_numeric_failure_cleanup_and_retry();
        detailed_boundaries_fit_a_modest_budget();
        direct_cursor_page_composition_and_context_guard();
        std::cout << "region pair source and exact overlay area contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
