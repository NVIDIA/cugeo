// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A CUDA runtime failure inside an SDK call reaches the caller as its own
// status: device memory exhaustion (cudaErrorMemoryAllocation) as
// CUGEO_GEOMETRY_CUDA_CAPACITY and any other runtime failure as CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, never
// as a resource limit. For each operation below the test counts the runtime
// calls the SDK makes (cugeo_geometry_cuda_runtime_faults, preloaded), then fails
// each of them in turn, once with memory exhaustion and once with a
// different error, and checks the status of the call. A failure the SDK
// absorbs and still succeeds is accepted; any other status is a defect.
// Operations: context readiness, pure reservations, GeoJSON framing (scratch size queries),
// GeoJSON geometry decode (emission scratch), grouped Point hull (compaction sizing), region overlay
// (readback block) for each operation, and region-pair areas.
// Usage: preload cugeo_geometry_cuda_runtime_faults; cugeo_geometry_cuda_sdk_cuda_status_faults
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "tests/sdk/overlay_fixture.hpp"
#include "tests/sdk/runtime_faults.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using cugeo::geometry::cuda::test::kDeviceGetAttribute;
using cugeo::geometry::cuda::test::kFuncGetAttributes;
using cugeo::geometry::cuda::test::kGetDevice;
using Faults = cugeo::geometry::cuda::test::RuntimeFaults;
// The runtime calls this sweep fails, the seam's first five.
constexpr int kSweptApis = kFuncGetAttributes + 1;
using cugeo::geometry::cuda::test::kApiNames;
const auto load_faults = cugeo::geometry::cuda::test::load_runtime_faults;

void expect(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& d) {
    if (status) throw std::runtime_error(std::to_string(status) + ": " + d.message);
}

// One SDK call under test. prepare() builds the inputs outside the counted
// window and returns the call, which reports its status and diagnostic.
struct Outcome {
    cugeo_geometry_cuda_status status;
    std::string message;
};
using Call = std::function<Outcome()>;
struct Scenario {
    const char* name;
    std::function<Call()> prepare;
    bool reservation = false;
    bool context_readiness = false;
};

template <class T>
T* device_copy(const std::vector<T>& host, cudaStream_t stream) {
    T* out = nullptr;
    cuda(cudaMalloc(&out, std::max<size_t>(host.size(), 1) * sizeof(T)));
    if (!host.empty()) cuda(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    cuda(cudaStreamSynchronize(stream));
    return out;
}

cugeo_geometry_cuda_context_options context_options() {
    cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = 512ull << 20;

    options.host_output_bytes = 16ull << 20;
    options.output_rows = 1024;
    options.point_tile = 128;
    options.work_per_launch = 1024;
    return options;
}

Call context_creation() {
    return [] {
        auto options = context_options();
        cugeo_geometry_cuda_context* raw = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &raw, &d);
        std::unique_ptr<cugeo_geometry_cuda_context, decltype(&cugeo_geometry_cuda_context_release)> owner(raw, cugeo_geometry_cuda_context_release);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS ? raw != nullptr : raw == nullptr,
               "context readiness must publish only a successful context");
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
            cugeo_geometry_cuda_diagnostic retry = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
            check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &raw, &retry), retry);
            owner.reset(raw);
            expect(raw != nullptr, "context readiness must recover after a one-shot CUDA failure");
        }
        return Outcome{status, d.message};
    };
}

struct Session {
    cugeo_geometry_cuda_context* context{};
    cudaStream_t stream{};
    CUcontext native{};
    int32_t ordinal{};
    Session() {
        cuda(cudaSetDevice(0));
        auto options = context_options();
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        check(cugeo_geometry_cuda_context_cuda_identity(context, &native, &ordinal, &d), d);
        cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Session() {
        cudaStreamDestroy(stream);
        cugeo_geometry_cuda_context_release(context);
    }
};
Session* session = nullptr;

cugeo_geometry_cuda_geometry_identity identity(uint64_t version, int32_t srid = 4326) {
    cugeo_geometry_cuda_geometry_identity out{};
    out.hi = out.assurance_hi = version;
    out.lo = out.assurance_lo = version + 1;
    out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    out.srid = srid;
    return out;
}


Call geometry_reservation() {
    return [] {
        const double coordinates[4] = {1.0, 2.0, 0.0, 0.0};
        const uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY, dimension = CUGEO_GEOMETRY_CUDA_XY;
        cugeo_geometry_cuda_geometry_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
        input.kind = CUGEO_GEOMETRY_CUDA_POINT;
        input.rows = input.vertices = 1;
        input.coordinate_stride_bytes = sizeof(coordinates);
        input.coordinates = coordinates;
        input.coordinates_bytes = sizeof(coordinates);
        input.states = &state;
        input.dimensions = &dimension;
        input.states_bytes = input.dimensions_bytes = 1;
        input.identity = identity(991);
        cugeo_geometry_cuda_geometry* raw = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = cugeo_geometry_cuda_geometry_upload(session->context, &input, &raw, &d);
        std::unique_ptr<cugeo_geometry_cuda_geometry, decltype(&cugeo_geometry_cuda_geometry_release)> owner(raw, cugeo_geometry_cuda_geometry_release);
        expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS ? raw != nullptr : raw == nullptr,
               "host upload publishes its reserved storage only on success");
        return Outcome{status, d.message};
    };
}

// A GeoJSON FeatureCollection of one Point Feature with two property members,
// so framing runs both its scratch queries.
struct Document {
    std::string text;
    uint8_t* chars{};
    uint64_t* spans[4]{};
    uint64_t capacity;
    explicit Document(uint64_t cap) : capacity(cap) {
        text =
            "{\"type\":\"FeatureCollection\",\"features\":[{\"type\":\"Feature\",\"properties\":{\"a\":1,\"b\":2},"
            "\"geometry\":{\"type\":\"Point\",\"coordinates\":[1,2]}}]}";
        chars = device_copy(std::vector<uint8_t>(text.begin(), text.end()), session->stream);
        if (capacity)
            for (auto& span : spans) cuda(cudaMalloc(&span, capacity * 16));
    }
    ~Document() {
        cudaFree(chars);
        for (auto* span : spans) cudaFree(span);
    }
    cugeo_geometry_cuda_cuda_geojson_frame_desc frame() const {
        cugeo_geometry_cuda_cuda_geojson_frame_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_frame_desc);
        input.mode = CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION;
        input.chars = chars;
        input.chars_bytes = text.size();
        input.capacity = capacity;
        input.feature_spans = spans[0];
        input.geometry_spans = spans[1];
        input.properties_spans = spans[2];
        input.id_spans = spans[3];
        input.cuda_context = session->native;
        input.device_ordinal = session->ordinal;
        input.producer_stream = session->stream;
        return input;
    }
    Document(const Document&) = delete;
    Document& operator=(const Document&) = delete;
};

Outcome geojson_frame_call(const std::shared_ptr<Document>& doc) {
    const auto input = doc->frame();
    cugeo_geometry_cuda_geojson_frame_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    const auto status = cugeo_geometry_cuda_geojson_frame_device(session->context, &input, &report, &stats, &d);
    return {status, d.message};
}

Call geojson_frame() {
    auto doc = std::make_shared<Document>(1);
    return [doc] { return geojson_frame_call(doc); };
}

Call geojson_decode() {
    auto doc = std::make_shared<Document>(1);
    const auto framed = geojson_frame_call(doc);
    expect(framed.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "framing the decode document: " + framed.message);
    auto row_status = std::make_shared<uint8_t*>(nullptr);
    cuda(cudaMalloc(row_status.get(), 1));
    return [doc, row_status] {
        cugeo_geometry_cuda_cuda_geojson_column_desc input = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_column_desc);
        input.kind = CUGEO_GEOMETRY_CUDA_ANY;
        input.flags = CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS;
        input.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
        input.rows = 1;
        input.chars = doc->chars;
        input.chars_bytes = doc->text.size();
        input.offsets = doc->spans[1];
        input.offsets_bytes = 16;
        input.row_status = *row_status;
        input.row_status_bytes = 1;
        input.identity = identity(1);
        input.cuda_context = session->native;
        input.device_ordinal = session->ordinal;
        input.producer_stream = session->stream;
        cugeo_geometry_cuda_geometry* out = nullptr;
        cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = cugeo_geometry_cuda_geometry_decode_geojson_device(session->context, &input, &out, &stats, &d);
        cugeo_geometry_cuda_geometry_release(out);
        return Outcome{status, d.message};
    };
}

using HullCall = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,
                                  cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
Call grouped_point_hull(HullCall compute) {
    struct State {
        cugeo_geometry_cuda_geometry* points{};
        uint64_t* rows{};
        uint64_t* offsets{};
        ~State() {
            cugeo_geometry_cuda_geometry_release(points);
            cudaFree(rows);
            cudaFree(offsets);
        }
    };
    auto state = std::make_shared<State>();
    const double xy[][2] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 2}};
    std::vector<double> coordinates;
    for (const auto& point : xy) coordinates.insert(coordinates.end(), {point[0], point[1], 0.0, 0.0});
    std::vector<uint8_t> states(5, CUGEO_GEOMETRY_CUDA_NONEMPTY), dimensions(5, CUGEO_GEOMETRY_CUDA_XYZM);
    cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
    desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    desc.rows = desc.vertices = 5;
    desc.coordinate_stride_bytes = 32;
    desc.coordinates = coordinates.data();
    desc.coordinates_bytes = coordinates.size() * sizeof(double);
    desc.states = states.data();
    desc.states_bytes = 5;
    desc.dimensions = dimensions.data();
    desc.dimensions_bytes = 5;
    desc.identity = identity(101, 2263);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_upload(session->context, &desc, &state->points, &d), d);
    state->rows = device_copy(std::vector<uint64_t>{0, 1, 2, 3, 4}, session->stream);
    state->offsets = device_copy(std::vector<uint64_t>{0, 5}, session->stream);
    return [state, compute] {
        cugeo_geometry_cuda_cuda_grouped_point_rows_desc groups = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_grouped_point_rows_desc);
        groups.member_count = 5;
        groups.point_rows = state->rows;
        groups.point_rows_bytes = 40;
        groups.group_count = 1;
        groups.group_offsets = state->offsets;
        groups.group_offsets_bytes = 16;
        groups.expected_point_identity = identity(101, 2263);
        groups.cuda_context = session->native;
        groups.producer_stream = session->stream;
        groups.device_ordinal = session->ordinal;
        cugeo_geometry_cuda_result* result = nullptr;
        cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = compute(session->context, state->points, &groups, &result, nullptr, &diagnostic);
        cugeo_geometry_cuda_result_release(result);
        return Outcome{status, diagnostic.message};
    };
}

// Little-endian XY WKB hex of the square [x, x + 2] x [0, 2].
std::string square(double x) {
    static const char* digits = "0123456789abcdef";
    std::string hex = "010300000001000000" "05000000";
    const double ring[5][2] = {{x, 0}, {x + 2, 0}, {x + 2, 2}, {x, 2}, {x, 0}};
    for (const auto& point : ring)
        for (double value : point) {
            uint8_t bytes[8];
            std::memcpy(bytes, &value, 8);
            for (uint8_t b : bytes) hex += {digits[b >> 4], digits[b & 15]};
        }
    return hex;
}

struct Overlay {
    overlay_fixture::Fixture fixture;
    overlay_fixture::Handle left, right;
    Overlay() : left(fixture.upload({square(0), square(10)})), right(fixture.upload({square(1), square(11)})) {}
};

Call overlay(uint32_t operation) {
    auto state = std::make_shared<Overlay>();
    return [state, operation] {
        overlay_fixture::Handle out;
        const auto status =
            state->fixture.overlay(state->left.value, state->right.value, operation, nullptr, nullptr, 2, nullptr, out);
        return Outcome{status, state->fixture.diagnostic.message};
    };
}

Call pair_areas() {
    struct State : Overlay {
        uint64_t* rows{};
        State() : rows(device_copy(std::vector<uint64_t>{0, 1}, fixture.stream)) {}
        ~State() { cudaFree(rows); }
    };
    auto state = std::make_shared<State>();
    return [state] {
        cugeo_geometry_cuda_cuda_region_pair_selection_desc request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_region_pair_selection_desc);
        request.count = 2;
        request.left_rows = request.right_rows = state->rows;
        request.left_rows_bytes = request.right_rows_bytes = 16;
        request.cuda_context = state->fixture.native;
        request.device_ordinal = state->fixture.ordinal;
        request.producer_stream = reinterpret_cast<CUstream>(state->fixture.stream);
        cugeo_geometry_cuda_result* result = nullptr;
        cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        const auto status = cugeo_geometry_cuda_measure_region_pair_areas_device(state->fixture.context, state->left.value,
                                                                   state->right.value, &request, &result, nullptr, &d);
        cugeo_geometry_cuda_result_release(result);
        return Outcome{status, d.message};
    };
}

struct Violation {
    std::string text;
    std::vector<uint64_t> calls;
};

// Fails the nth call of `api` made by `call` with `code`; returns the call's
// outcome and whether the injected failure was reached.
Outcome run_armed(const Faults& faults, const Scenario& scenario, int api, uint64_t nth, int code, bool& reached) {
    const auto call = scenario.prepare();
    faults.reset();
    faults.arm(api, nth, code);
    const auto outcome = call();
    reached = faults.fired() != 0;
    faults.disarm();
    return outcome;
}

}  // namespace

int main() {
    try {
        const Faults faults = load_faults();
        Session owner;
        session = &owner;
        const std::vector<Scenario> scenarios = {
            {"context_creation", context_creation, false, true},
            {"geometry_reservation", geometry_reservation, true},
            {"geojson_frame", geojson_frame},
            {"geojson_decode", geojson_decode},
            {"grouped_point_hull_areas", [] { return grouped_point_hull(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device); }},
            {"grouped_point_hull_vertices",
             [] { return grouped_point_hull(cugeo_geometry_cuda_select_grouped_point_hull_vertices_device); }},
            {"overlay_intersection", [] { return overlay(CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION); }},
            {"overlay_difference", [] { return overlay(CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE); }},
            {"overlay_union", [] { return overlay(CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION); }},
            {"overlay_symdifference", [] { return overlay(CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE); }},
            {"region_pair_areas", pair_areas}};
        std::vector<Violation> violations;
        uint64_t injected = 0, absorbed = 0;
        for (const auto& scenario : scenarios) {
            const auto call = scenario.prepare();
            faults.reset();
            const auto baseline = call();
            expect(baseline.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   std::string(scenario.name) + " baseline: " + std::to_string(baseline.status) + " " + baseline.message);
            uint64_t counts[kSweptApis];
            for (int api = 0; api < kSweptApis; ++api) counts[api] = faults.calls(api);
            const bool context_readiness = scenario.context_readiness;
            uint64_t readiness_reached = 0;
            if (context_readiness)
                expect(counts[kFuncGetAttributes] != 0, "context kernel readiness must reach its CUDA boundary");
            // contracts/allocation-accounting.md: pure reservations query no compute-kernel attributes.
            if (scenario.reservation) {
                expect(counts[kFuncGetAttributes] == 0,
                       std::string(scenario.name) + " must reserve storage without compute readiness queries");
                std::cout << scenario.name << " compute-kernel attribute queries=" << counts[kFuncGetAttributes] << '\n';
            }
            for (int api = 0; api < kSweptApis; ++api)
                for (const int code : {int(cudaErrorMemoryAllocation), int(cudaErrorInvalidDevice)}) {
                    const bool exhaustion = code == int(cudaErrorMemoryAllocation);
                    if (exhaustion && (api == kGetDevice || api == kDeviceGetAttribute)) continue;
                    for (uint64_t nth = 1; nth <= counts[api]; ++nth) {
                        bool reached = false;
                        const auto outcome = run_armed(faults, scenario, api, nth, code, reached);
                        if (!reached) continue;
                        ++injected;
                        const bool required_readiness = context_readiness && api == kFuncGetAttributes;
                        if (required_readiness) ++readiness_reached;
                        if (outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS && !required_readiness) {
                            ++absorbed;
                            continue;
                        }
                        const cugeo_geometry_cuda_status want = exhaustion ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
                        if (outcome.status == want) continue;
                        const std::string text = std::string(scenario.name) + ": " + kApiNames[api] +
                                                 (exhaustion ? " memory exhaustion" : " other error") +
                                                 " gave status " + std::to_string(outcome.status) + " (" +
                                                 outcome.message + "), expected " + std::to_string(want);
                        if (violations.empty() || violations.back().text != text) violations.push_back({text, {}});
                        violations.back().calls.push_back(nth);
                    }
                }
            if (context_readiness)
                expect(readiness_reached != 0, "context readiness fault must execute before publication");
        }
        for (const auto& violation : violations) {
            std::cerr << "FAIL: " << violation.text << " at call";
            for (const auto nth : violation.calls) std::cerr << ' ' << nth;
            std::cerr << "\n";
        }
        expect(violations.empty(), std::to_string(violations.size()) + " runtime failures changed class");
        expect(injected > 0, "no runtime call was injected");
        std::cout << "cuda status faults injected=" << injected << " absorbed=" << absorbed << " PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
