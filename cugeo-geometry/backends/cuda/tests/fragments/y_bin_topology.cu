// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/point_region.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::PointRegionYDirectory;
using cugeo_geometry_cuda::geometry::RegionView;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template <class T>
T* upload(const std::vector<T>& values) {
    T* out = nullptr;
    check(cudaMalloc(&out, std::max<size_t>(values.size() * sizeof(T), 1)));
    if (!values.empty()) {
        check(cudaMemcpy(out, values.data(), values.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
    }
    return out;
}

void rectangle(std::vector<double>& xy, double xmin, double ymin, double xmax,
               double ymax, unsigned segments) {
    const auto point = [&](double x, double y) {
        xy.push_back(x);
        xy.push_back(y);
    };
    point(xmin, ymin);
    for (unsigned i = 1; i <= segments; ++i)
        point(xmin + (xmax - xmin) * i / segments, ymin);
    for (unsigned i = 1; i <= segments; ++i)
        point(xmax, ymin + (ymax - ymin) * i / segments);
    for (unsigned i = 1; i <= segments; ++i)
        point(xmax - (xmax - xmin) * i / segments, ymax);
    for (unsigned i = 1; i <= segments; ++i)
        point(xmin, ymax - (ymax - ymin) * i / segments);
}

float down(double value) {
    value = std::min(std::max(value, -double(FLT_MAX)), double(FLT_MAX));
    float result = static_cast<float>(value);
    if (double(result) > value) result = std::nextafterf(result, -INFINITY);
    return result;
}

float up(double value) {
    value = std::min(std::max(value, -double(FLT_MAX)), double(FLT_MAX));
    float result = static_cast<float>(value);
    if (double(result) < value) result = std::nextafterf(result, INFINITY);
    return result;
}

std::vector<EdgeBounds> edge_bounds(const std::vector<double>& xy) {
    const auto vertices = xy.size() / 2;
    std::vector<EdgeBounds> result(
        (vertices + cugeo_geometry_cuda::geometry::edge_block_size - 1) /
        cugeo_geometry_cuda::geometry::edge_block_size);
    for (uint64_t block = 0; block < result.size(); ++block) {
        EdgeBounds bounds{INFINITY, -INFINITY};
        const auto begin = block * cugeo_geometry_cuda::geometry::edge_block_size;
        const auto end = std::min<uint64_t>(
            begin + cugeo_geometry_cuda::geometry::edge_block_size, vertices - 1);
        for (auto vertex = begin; vertex <= end; ++vertex) {
            bounds.ymin = std::min(bounds.ymin, down(xy[2 * vertex + 1]));
            bounds.ymax = std::max(bounds.ymax, up(xy[2 * vertex + 1]));
        }
        result[block] = bounds;
    }
    return result;
}

struct HostDirectory {
    uint32_t bins;
    std::vector<double> ymin, ymax;
    std::vector<uint8_t> safe;
    std::vector<uint32_t> part_bins;
    std::vector<uint64_t> part_slots;
    std::vector<uint64_t> offsets, entries;
};

// This intentionally mirrors only the directory's conservative membership
// contract. The test does not reimplement topology: entries remain original
// global edge starts in ring/source order and geometry::directory_step owns all
// exact boundary and winding decisions.
HostDirectory make_directory(const std::vector<double>& xy,
                             const std::vector<uint64_t>& parts,
                             const std::vector<uint64_t>& rings, uint32_t bins,
                             const std::vector<uint8_t>& force_unsafe) {
    const auto part_count = parts.size() - 1;
    HostDirectory result{bins, std::vector<double>(part_count),
                         std::vector<double>(part_count),
                         std::vector<uint8_t>(part_count, 1), {}, {}, {0}, {}};
    for (uint64_t part = 0; part < part_count; ++part) {
        double minimum = INFINITY, maximum = -INFINITY;
        for (uint64_t ring = parts[part]; ring < parts[part + 1]; ++ring) {
            for (uint64_t vertex = rings[ring]; vertex < rings[ring + 1];
                 ++vertex) {
                const auto y = xy[2 * vertex + 1];
                minimum = std::min(minimum, y);
                maximum = std::max(maximum, y);
            }
        }
        result.ymin[part] = minimum;
        result.ymax[part] = maximum;
        result.safe[part] = !force_unsafe[part] && std::isfinite(minimum) &&
                            std::isfinite(maximum) && maximum > minimum;
        // Per-part layout: an unsafe part owns no slots and keeps fixed ranges.
        result.part_slots.push_back(result.offsets.size() - 1);
        result.part_bins.push_back(result.safe[part] ? bins : 0);
        for (uint32_t bin = 0; result.safe[part] && bin < bins; ++bin) {
            {
                const auto lower = minimum + (maximum - minimum) *
                                                  double(bin) / double(bins);
                const auto upper = minimum + (maximum - minimum) *
                                                  double(bin + 1) / double(bins);
                for (uint64_t ring = parts[part]; ring < parts[part + 1];
                     ++ring) {
                    for (uint64_t edge = rings[ring]; edge + 1 < rings[ring + 1];
                         ++edge) {
                        const auto ay = xy[2 * edge + 1];
                        const auto by = xy[2 * (edge + 1) + 1];
                        // Closed overlap deliberately keeps bin-boundary edges
                        // in both adjacent segments.  It is conservative for
                        // profile-rounded point boxes.
                        if (std::min(ay, by) <= upper &&
                            std::max(ay, by) >= lower) {
                            result.entries.push_back(edge);
                        }
                    }
                }
            }
            result.offsets.push_back(result.entries.size());
        }
    }
    return result;
}

struct DeviceDirectory {
    PointRegionYDirectory view{};
    double *ymin = nullptr, *ymax = nullptr;
    uint32_t* part_bins = nullptr;
    uint64_t *part_slots = nullptr, *offsets = nullptr, *entries = nullptr;

    explicit DeviceDirectory(const HostDirectory& host) {
        ymin = upload(host.ymin);
        ymax = upload(host.ymax);
        part_bins = upload(host.part_bins);
        part_slots = upload(host.part_slots);
        offsets = upload(host.offsets);
        entries = upload(host.entries);
        view.bins = host.bins;
        view.slots = host.offsets.size() - 1;
        view.memberships = host.entries.size();
        view.part_ymin = ymin;
        view.part_ymax = ymax;
        view.part_bins = part_bins;
        view.part_slots = part_slots;
        view.offsets = offsets;
        view.entries = entries;
    }
    ~DeviceDirectory() {
        if (entries) cudaFree(entries);
        if (offsets) cudaFree(offsets);
        if (part_slots) cudaFree(part_slots);
        if (part_bins) cudaFree(part_bins);
        if (ymax) cudaFree(ymax);
        if (ymin) cudaFree(ymin);
    }
    DeviceDirectory(const DeviceDirectory&) = delete;
    DeviceDirectory& operator=(const DeviceDirectory&) = delete;
};

struct Probe {
    double x, y;
    uint64_t zone;
    int expected;
};

struct Classification {
    int location;
    uint64_t steps;
    uint64_t edge_visits;
    uint64_t edge_skips;
};

struct Outcome {
    int unpruned, fixed, directory, fallback, batched_schedules_match;
    uint64_t unpruned_steps, fixed_steps, directory_steps, fallback_steps;
};

template <class Skip>
__device__ Classification classify(RegionView regions, const Probe& probe,
                                   Skip skip) {
    cugeo_geometry_cuda::geometry::State state{};
    state.zone = probe.zone;
    state.part = regions.row_parts[probe.zone];
    state.ring = UINT64_MAX;
    int result = -1;
    uint64_t steps = 0;
    uint64_t edge_visits = 0, edge_skips = 0;
    while (result < 0 && steps < 100000) {
        result = cugeo_geometry_cuda::geometry::step(state, regions, probe.x, probe.y, skip,
                                       nullptr, &edge_visits, &edge_skips);
        ++steps;
    }
    return {result, steps, edge_visits, edge_skips};
}

__device__ Classification classify_directory(
    RegionView regions, const Probe& probe, PointRegionYDirectory directory,
    cugeo_geometry_cuda::geometry::EdgeRangeSkip fallback) {
    cugeo_geometry_cuda::geometry::State state{};
    state.zone = probe.zone;
    state.part = regions.row_parts[probe.zone];
    state.ring = UINT64_MAX;
    state.directory_position = UINT64_MAX;
    int result = -1;
    uint64_t steps = 0;
    uint64_t edge_visits = 0, edge_skips = 0;
    while (result < 0 && steps < 100000) {
        result = cugeo_geometry_cuda::geometry::directory_step(state, regions, probe.x, probe.y,
                                                  directory, fallback, nullptr,
                                                  &edge_visits, &edge_skips);
        ++steps;
    }
    return {result, steps, edge_visits, edge_skips};
}

__device__ Classification classify_directory_batched(
    RegionView regions, const Probe& probe, PointRegionYDirectory directory,
    cugeo_geometry_cuda::geometry::EdgeRangeSkip fallback, uint64_t work_per_launch) {
    cugeo_geometry_cuda::geometry::State state{};
    state.zone = probe.zone;
    state.part = regions.row_parts[probe.zone];
    state.ring = UINT64_MAX;
    state.directory_position = UINT64_MAX;
    int result = -1;
    uint64_t steps = 0;
    uint64_t edge_visits = 0, edge_skips = 0;
    while (result < 0 && steps < 100000) {
        uint64_t launch_work = 0;
        while (result < 0 && launch_work < work_per_launch) {
            const auto outcome = cugeo_geometry_cuda::geometry::directory_step_bounded(
                state, regions, probe.x, probe.y, directory, fallback,
                work_per_launch - launch_work, nullptr, &edge_visits,
                &edge_skips);
            result = outcome.location;
            launch_work += outcome.consumed_work;
            steps += outcome.consumed_work;
        }
    }
    return {result, steps, edge_visits, edge_skips};
}

__global__ void compare(RegionView regions, const EdgeBounds* bounds,
                        const Probe* probes, uint64_t count,
                        PointRegionYDirectory directory, Outcome* outcomes) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto probe = probes[i];
        const auto point = cugeo_geometry_cuda::geometry::point_box(probe.x, probe.y);
        const auto fixed_skip = cugeo_geometry_cuda::geometry::EdgeRangeSkip{bounds, point};
        const auto baseline = classify(regions, probe, cugeo_geometry_cuda::geometry::NoSkip{});
        const auto fixed = classify(regions, probe, fixed_skip);
        const auto binned = classify_directory(regions, probe, directory, fixed_skip);
        auto unavailable = directory;
        unavailable.part_bins = nullptr;
        const auto fallback =
            classify_directory(regions, probe, unavailable, fixed_skip);
        int batched_schedules_match = 1;
        constexpr uint64_t work_schedules[] = {1, 2, 31, 32, 33};
        for (uint32_t schedule = 0;
             schedule < sizeof(work_schedules) / sizeof(work_schedules[0]);
             ++schedule) {
            const auto work = work_schedules[schedule];
            const auto batched = classify_directory_batched(
                regions, probe, directory, fixed_skip, work);
            const auto batched_fallback = classify_directory_batched(
                regions, probe, unavailable, fixed_skip, work);
            batched_schedules_match &=
                batched.location == binned.location &&
                batched.steps == binned.steps &&
                batched.edge_visits == binned.edge_visits &&
                batched.edge_skips == binned.edge_skips &&
                batched_fallback.location == fallback.location &&
                batched_fallback.steps == fallback.steps &&
                batched_fallback.edge_visits == fallback.edge_visits &&
                batched_fallback.edge_skips == fallback.edge_skips;
        }
        outcomes[i] = {baseline.location, fixed.location, binned.location,
                       fallback.location, batched_schedules_match,
                       baseline.steps, fixed.steps, binned.steps,
                       fallback.steps};
    }
}

void run_tier(RegionView regions, const EdgeBounds* bounds, const Probe* probes,
              const std::vector<Probe>& host_probes, const HostDirectory& host,
              uint64_t* directory_steps_out) {
    DeviceDirectory directory(host);
    Outcome* outcomes = nullptr;
    try {
        check(cudaMalloc(&outcomes, host_probes.size() * sizeof(Outcome)));
        compare<<<1, 64>>>(regions, bounds, probes, host_probes.size(),
                           directory.view, outcomes);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        std::vector<Outcome> observed(host_probes.size());
        check(cudaMemcpy(observed.data(), outcomes, observed.size() * sizeof(Outcome),
                         cudaMemcpyDeviceToHost));
        uint64_t unpruned_steps = 0, fixed_steps = 0, directory_steps = 0;
        for (size_t i = 0; i < observed.size(); ++i) {
            const auto& value = observed[i];
            expect(value.unpruned == value.fixed,
                   "fixed 32-edge and unpruned topology locations differ");
            expect(value.unpruned == value.directory,
                   "Y-bin directory and unpruned topology locations differ");
            expect(value.unpruned == value.fallback,
                   "unavailable Y-bin directory does not fall back exactly");
            if (host_probes[i].expected >= 0) {
                expect(value.directory == host_probes[i].expected,
                       "Y-bin adversarial topology location differs");
            }
            expect(value.fixed_steps <= value.unpruned_steps,
                   "fixed 32-edge range increased logical traversal work");
            expect(value.directory_steps <= value.unpruned_steps,
                   "Y-bin directory increased logical traversal work");
            expect(value.fallback_steps == value.fixed_steps,
                   "unavailable Y-bin directory bypassed fixed fallback");
            expect(value.batched_schedules_match,
                   "bounded Y-bin schedule changed result or work accounting");
            unpruned_steps += value.unpruned_steps;
            fixed_steps += value.fixed_steps;
            directory_steps += value.directory_steps;
        }
        expect(directory_steps < fixed_steps,
               "Y-bin directory did not prune beyond fixed 32-edge ranges");
        std::cout << "tier " << host.bins << " agrees with unpruned and fixed paths; steps "
                  << unpruned_steps << " -> " << fixed_steps << " -> "
                  << directory_steps << '\n';
        *directory_steps_out = directory_steps;
        cudaFree(outcomes);
    } catch (...) {
        if (outcomes) cudaFree(outcomes);
        throw;
    }
}
}  // namespace

int main() {
    double* coordinates = nullptr;
    uint64_t *row_parts = nullptr, *part_rings = nullptr, *ring_coordinates = nullptr;
    EdgeBounds* bounds = nullptr;
    Probe* probes = nullptr;
    try {
        check(cudaSetDevice(0));
        check(cudaFree(nullptr));
        std::vector<double> xy;
        std::vector<uint64_t> rings{0};
        rectangle(xy, 0, 0, 100, 100, 64);
        rings.push_back(xy.size() / 2);
        rectangle(xy, 40, 40, 60, 60, 9);
        rings.push_back(xy.size() / 2);
        // Repeated corner vertices make duplicate directed edges explicit.
        rectangle(xy, 200, 0, 220, 20, 5);
        rings.push_back(xy.size() / 2);
        const double base = 1e300, delta = 1e290;
        rectangle(xy, base, base, base + delta, base + delta, 1);
        rings.push_back(xy.size() / 2);

        // Row 0 is a multipart polygon whose first part contains a hole; row 1
        // is deliberately unsafe at extreme magnitude; row 2 is empty.
        const std::vector<uint64_t> rows{0, 2, 3, 4};
        const std::vector<uint64_t> parts{0, 2, 3, 4, 4};
        const std::vector<uint8_t> unsafe{0, 0, 1, 1};
        const auto host_bounds = edge_bounds(xy);
        const std::vector<Probe> host_probes{
            {20, 50, 0, cugeo_geometry_cuda::geometry::Interior},
            {50, 50, 0, cugeo_geometry_cuda::geometry::Outside},
            {40, 50, 0, cugeo_geometry_cuda::geometry::Boundary},
            {20, 0, 0, cugeo_geometry_cuda::geometry::Boundary},
            {0, 0, 0, cugeo_geometry_cuda::geometry::Boundary},
            {100, 50, 0, cugeo_geometry_cuda::geometry::Boundary},
            {150, 50, 0, cugeo_geometry_cuda::geometry::Outside},
            {20, 1e300, 0, cugeo_geometry_cuda::geometry::Outside},
            {20, -1e300, 0, cugeo_geometry_cuda::geometry::Outside},
            {210, 10, 0, cugeo_geometry_cuda::geometry::Interior},
            {220, 10, 0, cugeo_geometry_cuda::geometry::Boundary},
            {200, 0, 0, cugeo_geometry_cuda::geometry::Boundary},
            {20, 50, 0, cugeo_geometry_cuda::geometry::Interior},
            {base + delta * .5, base + delta * .5, 1, -1},
            {base - delta, base, 1, -1},
            {0, 0, 2, cugeo_geometry_cuda::geometry::Outside},
        };

        coordinates = upload(xy);
        row_parts = upload(rows);
        part_rings = upload(parts);
        ring_coordinates = upload(rings);
        bounds = upload(host_bounds);
        probes = upload(host_probes);
        RegionView regions;
        regions.rows = 3;
        regions.parts = 4;
        regions.rings = 4;
        regions.vertices = xy.size() / 2;
        regions.coordinates = coordinates;
        regions.coordinate_stride = 2;
        regions.row_parts = row_parts;
        regions.part_rings = part_rings;
        regions.ring_coordinates = ring_coordinates;

        for (const uint32_t bins : {64u, 32u, 16u, 8u}) {
            const auto directory = make_directory(xy, parts, rings, bins, unsafe);
            uint64_t directory_steps = 0;
            run_tier(regions, bounds, probes, host_probes, directory,
                     &directory_steps);
        }

        cudaFree(probes);
        cudaFree(bounds);
        cudaFree(ring_coordinates);
        cudaFree(part_rings);
        cudaFree(row_parts);
        cudaFree(coordinates);
        return 0;
    } catch (const std::exception& error) {
        if (probes) cudaFree(probes);
        if (bounds) cudaFree(bounds);
        if (ring_coordinates) cudaFree(ring_coordinates);
        if (part_rings) cudaFree(part_rings);
        if (row_parts) cudaFree(row_parts);
        if (coordinates) cudaFree(coordinates);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
