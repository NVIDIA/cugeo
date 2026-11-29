// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "runtime.h"
#include "device_free_memory.hpp"
#include "cugeo/geometry/cuda/device_arena.hpp"
#include "../preparation/group_domain.h"
#include "../geometry/zones_view.h"
#include "../geometry/profile_bounds.cuh"
#include "../geometry/point_region.cuh"
#include "../geometry/point_region_y_directory.h"
#include "../geometry/point_region_coverage.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>

/** Internals of query.cu shared with the proof clients that link its objects
 * (cugeo_geometry_cuda_query_objects), and the session and cancel-token layouts they
 * read. Not installed; the functions and variables of cugeo_geometry_cuda::runtime have
 * hidden visibility, so none reaches the SDK's dynamic symbol table.
 *
 * A RunScope binds a RunContext to the calling thread for its lifetime and
 * restores the previous binding on exit; run is null outside every scope, and
 * then transfers use the default stream and host memory. upload and download
 * copy n elements on run_stream() and charge their bytes to the stats (host
 * copies) or to run->d2d_bytes (device-resident input or output). upload
 * checks cancellation first; a host download and every scalar download wait
 * for the stream. Drain synchronizes run_stream() when it leaves scope.
 */
struct cugeo_geometry_cuda_rt_cancel_token { std::atomic<bool> requested{false}; std::atomic<uint64_t> submissions{0}; };
namespace cugeo_geometry_cuda { namespace __attribute__((visibility("hidden"))) runtime {
struct RunContext {
    cudaStream_t stream=nullptr;
    cugeo_geometry_cuda_rt_cancel_token* cancel=nullptr;
    bool device_input=false,device_output=false,dense_group_output=false;
    uint64_t d2d_bytes=0;
    uint64_t* device_count=nullptr;
    const cugeo_geometry_cuda_cpp_point_windows* point_windows=nullptr;
    const cugeo_geometry_cuda_group_dictionary::Dictionary* group_dictionary=nullptr;
    bool increasing_group_keys=false;
    const uint64_t* region_source_rows=nullptr;
};
extern thread_local RunContext* run;
cudaStream_t run_stream();
// Throws Failure 7 once the bound run's cancellation token is requested.
void cancelled();
// Declare after arenas: drain all users BEFORE any arena destructor unmaps them,
// including a launch error or cancellation between bounded submissions.
struct Drain { ~Drain() { cudaStreamSynchronize(run_stream()); } };
struct RunScope {
    RunContext* previous;
    explicit RunScope(RunContext& context):previous(run) { run=&context; }
    ~RunScope() { run=previous; }
};
template<class T> void upload(T* dst,const T* src,uint64_t n,cugeo_geometry_cuda_rt_query_stats& s) {
    if (n) {
        cancelled(); const auto bytes=sx::mul(n,sizeof(T));
        sx::check(cudaMemcpyAsync(dst,src,bytes,run && run->device_input ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,run_stream()));
        if (run && run->device_input) run->d2d_bytes=sx::add(run->d2d_bytes,bytes); else s.h2d_bytes=sx::add(s.h2d_bytes,bytes);
    }
}
template<class T> void download(T* dst,const T* src,uint64_t n,cugeo_geometry_cuda_rt_query_stats& s,bool scalar=false) {
    if (n) {
        const auto bytes=sx::mul(n,sizeof(T)); const bool device=run && run->device_output && !scalar;
        sx::check(cudaMemcpyAsync(dst,src,bytes,device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost,run_stream()));
        if (device) run->d2d_bytes=sx::add(run->d2d_bytes,bytes);
        else { sx::check(cudaStreamSynchronize(run_stream())); s.d2h_bytes=sx::add(s.d2h_bytes,bytes); s.scalar_reads+=scalar; }
    }
}
// Reserves bytes for arena on the bound device, from the calling SDK
// context's allocator when it has one, else as a VMM mapping; throws Failure 2
// when the rounded physical bytes exceed cap.
void reserve(sx::DeviceArena& arena,uint64_t bytes,uint64_t cap);
// The least power of two not below n (1 for 0); throws Failure 2 on overflow.
uint64_t power2(uint64_t n);
// Records device-wide residency in s.observed_peak; diagnostic only.
void observe(cugeo_geometry_cuda_rt_query_stats& s);
// The sources this thread's free-memory readings take: the real ones unless
// a test injects others.
extern thread_local const FreeMemorySources* free_memory_sources;
// Device memory a new arena may still take: the allocatable figure on the VMM
// path; UINT64_MAX with a host allocator, whose pool can hold reserve the
// device does not report free and which the caller's cap already counts.
uint64_t runtime_free_bytes();
// The room of an operation under cap on the bound device: the least of cap
// and, on the VMM path, the allocatable figure, rounded down to the
// granularity. Records the driver's residency in s.runtime_baseline and
// s.observed_peak.
uint64_t allocation_room(uint64_t cap,cugeo_geometry_cuda_rt_query_stats& s);
// Scratch bytes of the row bounds pass (preparation/region_bounds.cuh), with
// part bounds when part_bounds_kept, and CUB scratch
// bytes of the rows' box facts (device/region_pair_facts.h) and of the
// coverage-grid scan at density; zero for empty input.
uint64_t region_bounds_bytes(const geometry::RegionView& z,bool part_bounds_kept);
uint64_t box_facts_bytes(uint64_t rows);
uint64_t coverage_scan_bytes(const geometry::RegionView& z,double density);
// Per-part admission floor of the per-part Y directory. Proof clients lower it
// to exercise the builder on small adversarial parts.
extern thread_local uint64_t point_region_y_minimum_part_edges;
// Cells per region vertex of the coverage grids. Each row's grid scales
// continuously with its vertex count. Admission halves the density while the
// retained input/index and build scratch do not fit, and builds none (every
// Point walks edges) only below the sparsest density; coverage never makes
// a preparation fail. Proof clients may change the density (0: none).
extern thread_local double coverage_cells_per_vertex;
} }
struct cugeo_geometry_cuda_region_pair_box_facts;
struct cugeo_geometry_cuda_rt_query_session {
    sx::DeviceArena arena;
    sx::DeviceArena point_region_y_arena;
    cugeo_geometry_cuda::geometry::ZonesView z{};
    uint64_t n=0,groups=0;
    cugeo_geometry_cuda::geometry::Box *bounds=nullptr,*tree=nullptr;
    cugeo_geometry_cuda::geometry::EdgeBounds* edges=nullptr;
    cugeo_geometry_cuda::geometry::EdgeBounds* edge_superblocks=nullptr;
    cugeo_geometry_cuda::geometry::Box* part_bounds=nullptr;
    cugeo_geometry_cuda::geometry::Box* part_superblocks=nullptr;
    cugeo_geometry_cuda::geometry::PointRegionYDirectory point_region_y{};
    cugeo_geometry_cuda::geometry::PointRegionCoverage coverage{};
    uint64_t coverage_rows=0;
    uint64_t preparation_capacity=0;
    uint64_t max_ring_edges=UINT64_MAX;
    uint64_t *order=nullptr,*codes=nullptr;
    uint64_t* source_rows=nullptr;
    int64_t* group_keys=nullptr;
    uint8_t* group_valid=nullptr;
    // The candidate-selection facts of the present rows, which also bound
    // the leaf keys; null without rows.
    const cugeo_geometry_cuda_region_pair_box_facts* box_facts=nullptr;
    CUcontext context=nullptr;
};
