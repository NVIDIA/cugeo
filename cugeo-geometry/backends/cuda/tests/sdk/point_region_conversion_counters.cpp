// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A Point geometry used as the regions of an index preparation or a paired
// evaluation is converted to a region view first. cugeo_geometry_cuda_stats counts that
// work with the rest of the call (api.h: kernel_launches counts direct custom
// launches; d2h_bytes and scalar_reads count the host reads).
//
// The model of each path is the same call over a Region geometry holding the
// view's rows (one Point-family part, ring and vertex per NONEMPTY row): the
// two calls differ only in the conversion, so their counters differ by the
// conversion's. Each device-to-host copy the SDK makes is counted in front of
// the CUDA entry points libcugeo_geometry_cuda imports (copy_recorder.hpp), which
// gives the conversion's bytes and reads independently of cugeo_geometry_cuda_stats.

#include "cugeo/geometry/cuda/cuda_interop.h"

#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "row_ordinal_index.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

void driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) throw std::runtime_error(std::string("CUDA driver: ") + what);
}

template <class Handle, void (*Release)(Handle*)>
struct Owner {
    Handle* value{};
    Owner() = default;
    Owner(const Owner&) = delete;
    ~Owner() { Release(value); }
};
using ContextOwner = Owner<cugeo_geometry_cuda_context, cugeo_geometry_cuda_context_release>;
using GeometryOwner = Owner<cugeo_geometry_cuda_geometry, cugeo_geometry_cuda_geometry_release>;
using ResultOwner = Owner<cugeo_geometry_cuda_result, cugeo_geometry_cuda_result_release>;
using IndexOwner = Owner<cugeo_geometry_cuda_index, cugeo_geometry_cuda_index_release>;

// Rows 0, 1, 3 and 4 are NONEMPTY Points; row 2 is EMPTY and row 5 NULL.
constexpr std::uint64_t kRows = 6;
constexpr std::array<std::uint8_t, kRows> kStates{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY,
                                                  CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL};

struct Rows {
    std::array<double, 4 * kRows> point_xy{};
    std::array<double, 4 * kRows> region_xy{};
    std::array<std::uint8_t, kRows> dimensions{}, families{};
    std::array<std::uint64_t, kRows + 1> row_parts{}, part_rings{}, ring_coordinates{};
    std::uint64_t nonempty = 0;
    Rows() {
        for (std::uint64_t row = 0; row < kRows; ++row) {
            point_xy[4 * row] = 10.0 * row + 0.5;
            point_xy[4 * row + 1] = 10.0 * row + 1.0;
            row_parts[row + 1] = row_parts[row];
            if (kStates[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            region_xy[4 * nonempty] = point_xy[4 * row];
            region_xy[4 * nonempty + 1] = point_xy[4 * row + 1];
            ++nonempty;
            row_parts[row + 1] = nonempty;
        }
        for (std::uint64_t i = 0; i <= nonempty; ++i) part_rings[i] = ring_coordinates[i] = i;
        families.fill(1);
    }
    cugeo_geometry_cuda_geometry_desc point_desc(std::uint64_t identity) const {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = CUGEO_GEOMETRY_CUDA_POINT;
        d.rows = d.vertices = kRows;
        d.coordinate_stride_bytes = 4 * sizeof(double);
        d.coordinates = point_xy.data();
        d.coordinates_bytes = sizeof(point_xy);
        d.states = kStates.data();
        d.dimensions = dimensions.data();
        d.states_bytes = d.dimensions_bytes = kRows;
        d.identity.hi = d.identity.assurance_hi = identity;
        d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
        d.identity.srid = 3857;
        return d;
    }
    cugeo_geometry_cuda_geometry_desc region_desc(std::uint64_t identity) const {
        auto d = point_desc(identity);
        d.kind = CUGEO_GEOMETRY_CUDA_REGION;
        d.parts = d.rings = d.vertices = nonempty;
        d.coordinates = region_xy.data();
        d.coordinates_bytes = nonempty * 4 * sizeof(double);
        d.families = families.data();
        d.families_bytes = kRows;
        d.row_parts = row_parts.data();
        d.part_rings = part_rings.data();
        d.ring_coordinates = ring_coordinates.data();
        d.row_parts_bytes = sizeof(row_parts);
        d.part_rings_bytes = d.ring_coordinates_bytes = (nonempty + 1) * sizeof(std::uint64_t);
        return d;
    }
};

struct Run {
    cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
    std::uint64_t copies = 0, bytes = 0;
    std::vector<std::uint8_t> values;
};

Run measured(const std::function<void(Run&)>& call) {
    Run run;
    const auto before = cugeo::geometry::cuda::test_support::device_to_host_copies();
    call(run);
    const auto copied = cugeo::geometry::cuda::test_support::device_to_host_copies() - before;
    run.copies = copied.copies;
    run.bytes = copied.bytes;
    return run;
}

// The Point call's counters exceed the Region call's by the conversion's own:
// at least one launch, and the reads the SDK made, in bytes and in copies.
void includes_conversion(const std::string& path, const Run& point, const Run& region) {
    std::cout << path << ": kernel_launches " << point.stats.kernel_launches << " vs "
              << region.stats.kernel_launches << ", scalar_reads " << point.stats.scalar_reads << " vs "
              << region.stats.scalar_reads << ", d2h_bytes " << point.stats.d2h_bytes << " vs "
              << region.stats.d2h_bytes << " (copied " << point.bytes << " vs " << region.bytes << ", "
              << point.copies << " vs " << region.copies << " copies)\n";
    expect(point.copies > region.copies && point.bytes > region.bytes,
           path + ": the conversion made no device-to-host copy");
    std::string omitted;
    if (point.stats.kernel_launches <= region.stats.kernel_launches) omitted += " kernel_launches";
    if (point.stats.scalar_reads != region.stats.scalar_reads + (point.copies - region.copies))
        omitted += " scalar_reads";
    if (point.stats.d2h_bytes != region.stats.d2h_bytes + (point.bytes - region.bytes)) omitted += " d2h_bytes";
    expect(omitted.empty(), path + ": omit the conversion's" + omitted);
}

struct Fixture {
    cugeo_geometry_cuda_diagnostic diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    ContextOwner context;
    Rows rows;
    GeometryOwner points, as_regions, region_view;
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    CUstream producer{};
    CUdeviceptr device_rows{};
    std::array<std::uint64_t, kRows> identity_rows{};

    Fixture() {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = UINT64_C(256) * 1024 * 1024;
        options.host_output_bytes = 1024 * 1024;
        options.output_rows = 1024;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context.value, &diagnostic), diagnostic);
        for (const auto& [owner, desc] :
             {std::pair{&points, rows.point_desc(1)}, std::pair{&as_regions, rows.point_desc(2)},
              std::pair{&region_view, rows.region_desc(3)}}) {
            auto d = desc;
            check(cugeo_geometry_cuda_geometry_upload(context.value, &d, &owner->value, &diagnostic), diagnostic);
        }
        for (std::uint64_t row = 0; row < kRows; ++row) identity_rows[row] = row;
        check(cugeo_geometry_cuda_context_cuda_identity(context.value, &native, &ordinal, &diagnostic), diagnostic);
        driver(cuCtxGetCurrent(&previous), "current context");
        driver(cuCtxSetCurrent(native), "bind context");
        driver(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING), "producer stream");
        driver(cuMemAlloc(&device_rows, sizeof(identity_rows)), "row alloc");
        driver(cuMemcpyHtoDAsync(device_rows, identity_rows.data(), sizeof(identity_rows), producer), "row upload");
        driver(cuStreamSynchronize(producer), "row upload sync");
    }
    ~Fixture() {
        cuCtxSetCurrent(native);
        if (device_rows) cuMemFree(device_rows);
        if (producer) cuStreamDestroy(producer);
        cuCtxSetCurrent(previous);
    }


    std::vector<std::uint8_t> booleans(cugeo_geometry_cuda_result* result) {
        std::vector<std::uint8_t> values(kRows), validity(kRows);
        check(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), kRows, &diagnostic),
              diagnostic);
        for (std::uint64_t row = 0; row < kRows; ++row)
            if (!validity[row]) values[row] = 2;
        return values;
    }

    // `regions` is the Point geometry or its Region view; the target of Point
    // row p is region row p.
    Run point_region(cugeo_geometry_cuda_geometry* regions) {
        return measured([&](Run& run) {
            auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.targets = identity_rows.data();
            request.target_count = kRows;
            ResultOwner result;
            check(cugeo_geometry_cuda_evaluate_point_region(context.value, points.value, regions, &request, &result.value,
                                              &run.stats, &diagnostic),
                  diagnostic);
            run.values = booleans(result.value);
        });
    }
    Run pairing(cugeo_geometry_cuda_geometry* regions) {
        return measured([&](Run& run) {
            auto request = descriptor<cugeo_geometry_cuda_pairing_request>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.mode = CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED;
            request.pair_count = kRows;
            ResultOwner result;
            check(cugeo_geometry_cuda_evaluate_pairing(context.value, points.value, regions, &request, &result.value, &run.stats,
                                         &diagnostic),
                  diagnostic);
            run.values = booleans(result.value);
        });
    }
    Run pairing_device(cugeo_geometry_cuda_geometry* regions) {
        return measured([&](Run& run) {
            auto request = descriptor<cugeo_geometry_cuda_cuda_pairing_desc>();
            request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
            request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
            request.pair_count = kRows;
            request.point_rows = request.region_rows = reinterpret_cast<const std::uint64_t*>(device_rows);
            request.point_rows_bytes = request.region_rows_bytes = sizeof(identity_rows);
            request.cuda_context = native;
            request.producer_stream = producer;
            request.device_ordinal = ordinal;
            ResultOwner result;
            check(cugeo_geometry_cuda_evaluate_pairing_device(context.value, points.value, regions, &request, &result.value,
                                                &run.stats, &diagnostic),
                  diagnostic);
            run.values = booleans(result.value);
        });
    }
    Run index_prepare(cugeo_geometry_cuda_geometry* regions) {
        return measured([&](Run& run) {
            const auto group = row_ordinal_index::keys(kRows);
            IndexOwner index;
            check(cugeo_geometry_cuda_index_prepare(context.value, regions, &group, &index.value, &run.stats, &diagnostic),
                  diagnostic);
        });
    }
    // Selected rows 1, 3 and 4, every one of them NONEMPTY.
    Run index_prepare_selected(cugeo_geometry_cuda_geometry* regions) {
        const std::array<std::uint64_t, 3> selected{1, 3, 4};
        driver(cuMemcpyHtoDAsync(device_rows, selected.data(), sizeof(selected), producer), "selection upload");
        auto selection = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        selection.count = selected.size();
        selection.rows = reinterpret_cast<const std::uint64_t*>(device_rows);
        selection.rows_bytes = sizeof(selected);
        selection.cuda_context = native;
        selection.producer_stream = producer;
        selection.device_ordinal = ordinal;
        ResultOwner mask;
        check(cugeo_geometry_cuda_region_selection_create_device(context.value, regions, &selection, &mask.value, nullptr,
                                                   &diagnostic),
              diagnostic);
        driver(cuStreamSynchronize(producer), "selection sync");
        auto run = measured([&](Run& run) {
            const auto group = row_ordinal_index::keys(kRows);
            IndexOwner index;
            check(cugeo_geometry_cuda_index_prepare_selected(context.value, regions, mask.value, &group, &index.value, nullptr,
                                               &run.stats, &diagnostic),
                  diagnostic);
        });
        driver(cuMemcpyHtoDAsync(device_rows, identity_rows.data(), sizeof(identity_rows), producer), "row restore");
        driver(cuStreamSynchronize(producer), "row restore sync");
        return run;
    }
};

void run_path(const std::string& path, Fixture& f, Run (Fixture::*call)(cugeo_geometry_cuda_geometry*)) {
    const auto point = (f.*call)(f.as_regions.value);
    const auto region = (f.*call)(f.region_view.value);
    expect(point.values == region.values, path + ": the Region view and the Point geometry disagree");
    includes_conversion(path, point, region);
}

}  // namespace

int main() {
    try {
        Fixture f;
        bool failed = false;
        const auto run = [&](const std::string& path, Run (Fixture::*call)(cugeo_geometry_cuda_geometry*)) {
            try {
                run_path(path, f, call);
            } catch (const std::exception& error) {
                std::cerr << "FAIL: " << error.what() << '\n';
                failed = true;
            }
        };
        run("index_prepare", &Fixture::index_prepare);
        run("index_prepare_selected", &Fixture::index_prepare_selected);
        run("evaluate_point_region", &Fixture::point_region);
        run("evaluate_pairing", &Fixture::pairing);
        run("evaluate_pairing_device", &Fixture::pairing_device);
        if (failed) return 1;
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
